"""Fixed seed0 Stage A: integration gate, clean objective, train/val only.

No resume, seed sweep, method module, test entry point or validation selection.
Run as a module with the project's configured interpreter. Fails closed.
"""

import builtins
from collections import Counter
from functools import partial
import copy
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torchvision
import pytorch_lightning as pl
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_distances
from torch.utils.data import DataLoader, Dataset, Subset
import yaml

from clean_baseline.audit_inputs import sha256, inventory
from clean_baseline.construction import construct_clean_model
from clean_baseline.cub import CleanCUBDataset, load_clean_train_validation, labeled_concept_imbalance
from clean_baseline.sscbm import CleanSSCBM, normalized_pseudo_concepts
from clean_baseline.stagea_metrics import TaskCounts, ConceptCounts
from clean_baseline.unit_checks import CleanBaselineChecks, OBSERVATIONS
from clean_baseline.pretrained_verification import verify_pretrained_state
from clean_baseline.run_context import IntegrationContext, array_digest
from clean_baseline.verified_knn_cache import certified_cache_loader
from data import cub_loader as legacy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "clean_baseline/runs/stagea_seed0_numeric_repair"
PROV = ROOT / "SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_PROVENANCE.json"
CURVES = ROOT / "SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_CURVES.csv"
REPORT = ROOT / "SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_RESULTS.md"
WEIGHTS = {
    "resnet34": Path.home()/".cache/torch/hub/checkpoints/resnet34-b627a593.pth",
    "resnet50": Path.home()/".cache/torch/hub/checkpoints/resnet50-0676ba61.pth",
}



def json_metadata(data):
    # Scheduler initializes its best/min values to +/-inf. Preserve those exact
    # metadata sentinels as strings; loss/gradient finiteness is checked separately.
    if isinstance(data,float) and not math.isfinite(data):
        return {"nonfinite_metadata_float":str(data)}
    if isinstance(data,dict): return {k:json_metadata(v) for k,v in data.items()}
    if isinstance(data,(list,tuple)): return [json_metadata(v) for v in data]
    return data


def save_json(path, data):
    path.write_text(json.dumps(json_metadata(data), ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def state_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode()); digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def publish(context):
    context.state["context_sources"] = context.sources
    context.state["access_audit"] = {k: dict(v) if isinstance(v, Counter) else v for k, v in context.trace.items()}
    save_json(PROV, context.state)


def checked_open(context, file, *args, **kwargs):
    if isinstance(file, (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(file)).resolve()
        if path.name.lower() == "test.pkl":
            context.trace["test_access_attempts"].append(str(path))
            raise RuntimeError("STOP: attempted test.pkl access")
        if path.suffix == ".pkl" and "/data/" in str(path):
            assert path.name in ("train.pkl", "val.pkl"), "Unexpected dataset pickle"
            context.trace["dataset_opens"][str(path.relative_to(ROOT))] += 1
    return ORIGINAL_OPEN(file, *args, **kwargs)


def checked_io_open(context, file, *args, **kwargs):
    if isinstance(file, (str, bytes, os.PathLike)) and Path(os.fsdecode(file)).name.lower() == "test.pkl":
        context.trace["test_access_attempts"].append(str(file))
        raise RuntimeError("STOP: attempted test.pkl access")
    return ORIGINAL_IO_OPEN(file, *args, **kwargs)


def checked_os_open(context, file, *args, **kwargs):
    if isinstance(file, (str, bytes, os.PathLike)) and Path(os.fsdecode(file)).name.lower() == "test.pkl":
        context.trace["test_access_attempts"].append(str(file))
        raise RuntimeError("STOP: attempted test.pkl access")
    return ORIGINAL_OS_OPEN(file, *args, **kwargs)


def checked_torch_load(context, file, *args, **kwargs):
    path = Path(file).resolve() if isinstance(file, (str, os.PathLike)) else None
    if path not in WEIGHTS.values():
        context.trace["historical_load_attempts"].append(str(file))
        raise RuntimeError("STOP: only the two declared ImageNet files may initialize models")
    context.trace["torch_loads"].append(str(path))
    return ORIGINAL_TORCH_LOAD(file, *args, **kwargs)


def assert_safe(context):
    assert not context.trace["test_access_attempts"] and not context.trace["historical_load_attempts"]
    assert not any(n.startswith(("step3_balance_training", "train.training", "train.evaluate",
                                  "phase_rc", "models.dcgfs")) for n in sys.modules)


class AuditedNeighbors(NearestNeighbors):
    def fit(self, x, y=None):
        self.context.record_fit(x)
        return super().fit(x, y)

    def kneighbors(self, x=None, n_neighbors=None, return_distance=True):
        result = super().kneighbors(x, n_neighbors, return_distance)
        self.context.record_query(x, *result)
        return result


def audited_neighbors(context, **kwargs):
    neighbors = AuditedNeighbors(**kwargs)
    neighbors.context = context
    return neighbors


class IndexedDataset(Dataset):
    def __init__(self, source): self.source = source
    def __len__(self): return len(self.source)
    def __getitem__(self, i): return (*self.source[i], torch.tensor(i))


class ObservedSSCBM(CleanSSCBM):
    """Instrumentation only: optimization remains CleanSSCBM._run_step."""
    def _forward(self, x, c=None, y=None, l=None, train=False, **kwargs):
        self.permission = l if train else None
        self.active_training = train
        outputs = super()._forward(x, c=c, y=y, l=l, train=train, **kwargs)
        self.observed = tuple(t.detach() for t in (outputs[0], outputs[2], outputs[3]))
        return outputs

    def _after_interventions(self, *args, **kwargs):
        if self.active_training:
            c = kwargs["c_true"]; mask = kwargs["intervention_idxs"]
            assert not torch.count_nonzero(c[~self.permission])
            assert mask is not None and not torch.count_nonzero(mask[~self.permission])
            self.effective_intervention_mask = mask.detach()
        return super()._after_interventions(*args, **kwargs)

    def _run_step(self, batch, batch_idx, train=False, **kwargs):
        self.clean_run_step_calls = getattr(self, "clean_run_step_calls", 0) + 1
        self.last_call_path = "ObservedSSCBM._run_step -> CleanSSCBM._run_step -> CleanSSCBM._forward -> SSCBM._forward"
        return super()._run_step(batch, batch_idx, train=train, **kwargs)


def fresh_model(context, config, imbalance, device):
    pl.seed_everything(0, workers=True)
    model = construct_clean_model(112, 200, config, imbalance=imbalance)
    assert type(model) is CleanSSCBM
    pretrained = checked_torch_load(context, WEIGHTS["resnet34"], map_location="cpu", weights_only=True)
    verification = verify_pretrained_state(model.pre_concept_model,pretrained)
    verification.update(model="resnet34",file_sha256=sha256(WEIGHTS["resnet34"]))
    context.state.setdefault("pretrained_verifications",[]).append(verification)
    model.__class__ = ObservedSSCBM
    assert all(p.requires_grad for p in model.parameters())
    assert model.emb_size == 32 and model.training_intervention_prob == .25
    assert (model.concept_loss_weight_labeled, model.concept_loss_weight_unlabeled) == (1, .1)
    return model.to(device)


ORIGINAL_RESNET50 = legacy.resnet50


def verified_resnet50(*args, context, **kwargs):
    model = ORIGINAL_RESNET50(*args,**kwargs)
    raw = checked_torch_load(context, WEIGHTS["resnet50"],map_location="cpu",weights_only=True)
    verification = verify_pretrained_state(model,raw)
    verification.update(model="resnet50",file_sha256=sha256(WEIGHTS["resnet50"]))
    context.state.setdefault("pretrained_verifications",[]).append(verification)
    context.encoder.update(model=model,initial_state_hash=state_digest(model.state_dict()),calls=[])
    def record(module,args,output):
        assert not module.training and not torch.is_grad_enabled()
        context.encoder["calls"].append(dict(input=list(args[0].shape),output=list(output.shape),eval=True,no_grad=True))
    model.register_forward_hook(record)
    return model


def bn_state(model):
    buffers = {k:v for k,v in model.named_buffers() if "running_" in k or "num_batches_tracked" in k}
    counters = {k:int(v) for k,v in buffers.items() if "num_batches_tracked" in k}
    assert all(torch.isfinite(v).all() for v in buffers.values())
    return dict(hash=state_digest(buffers), counters=counters,
                all_bn_training=all(m.training for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)))


def finite_gradients(model):
    groups = Counter(); square = 0.
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Nonfinite/missing gradient: {name}"
        value = float(p.grad.detach().double().square().sum())
        groups[name.split(".")[0]] += value; square += value
    return square**.5, {k:v**.5 for k,v in groups.items()}


def device_batch(batch, device):
    return tuple(t.to(device) for t in batch[:6])


def all_training_pseudo_check(context,dataset,device):
    indices=np.stack([n["indices"] for n in dataset.neighbor])
    weights=np.stack([n["weights"] for n in dataset.neighbor])
    assert np.isin(indices,dataset.labeled_global_indices).all()
    concepts=np.asarray([[dataset.data[int(i)]["attribute_label"] for i in row] for row in indices])
    assert concepts.shape==(4796,3,112) and np.isfinite(concepts).all()
    raw_numpy=(concepts*weights[:,:,None]).astype(np.float32).sum(1,dtype=np.float32)
    assert np.isfinite(raw_numpy).all() and raw_numpy.min()>=-1e-6 and raw_numpy.max()<=1+1e-6
    expected=json.loads((ROOT/"SSCBM_CLEAN_STAGEA_SEED0_EXECUTION_PROVENANCE.json").read_text())["post_stop_numeric_diagnostic"]
    above=int((raw_numpy>1).sum()); below=int((raw_numpy<0).sum())
    assert above==expected["above_one_entries"]==1985 and below==expected["below_zero_entries"]==0
    permission=np.array([dataset.l_choice[i] for i in range(len(dataset))])
    numpy_result=dict(raw_min=float(raw_numpy.min()),raw_max=float(raw_numpy.max()),above_one=above,below_zero=below,
        above_one_U=int((raw_numpy[~permission]>1).sum()),above_one_L=int((raw_numpy[permission]>1).sum()),
        independent_previous_1985_verified=True,arithmetic="NumPy float32; current cached weights and only legal L concepts")
    cpu_audit={}; gpu_audit={}
    c,w=torch.from_numpy(concepts),torch.from_numpy(weights)
    with torch.no_grad():
        cpu=normalized_pseudo_concepts(c,w,diagnostics=cpu_audit)
        gpu=normalized_pseudo_concepts(c.to(device),w.to(device),diagnostics=gpu_audit).cpu()
    result=dict(status="PASS",samples=4796,K=3,concept_slots=4796*112,legal_L_reference_only=True,
        U_GT_concepts_used=False,numpy=numpy_result,torch_CPU=cpu_audit,torch_GPU=gpu_audit,
        CPU_GPU_corrected_bitwise_equal=bool(torch.equal(cpu,gpu)),
        CPU_GPU_corrected_max_abs_difference=float((cpu-gpu).abs().max()),
        prior_failed_GPU_tensor_reproduced=False,
        interpretation="New full-data GPU/CPU checks; independent NumPy reproduction of the saved-cache 1985 slots. Old failed GPU batch was not captured.")
    np.savez_compressed(context.output/"all_training_pseudo_corrected.npz",cpu=cpu.numpy(),gpu=gpu.numpy())
    save_json(context.output/"all_training_pseudo_numeric.json",result)
    return result


def integration(context, train, val, config, imbalance, device):
    report = dict(status="RUNNING", optimizer_steps=0)
    context.state["integration"] = report
    assert type(train.dataset) is CleanCUBDataset and type(val.dataset) is CleanCUBDataset
    ds = train.dataset
    assert len(ds) == 4796 and len(val.dataset) == 1198 and len(train) == 74
    reference = np.array(ds.labeled_global_indices)
    global_indices = np.stack([n["indices"] for n in ds.neighbor])
    weights = np.stack([n["weights"] for n in ds.neighbor])
    assert len(reference) == 600 and global_indices.shape == (4796, 3)
    from clean_baseline.integration_recovery import check_knn
    knn_result = check_knn(context,reference,global_indices,np.array([ds.l_choice[i] for i in range(len(ds))],dtype=bool),k=3)
    assert np.isin(global_indices, reference).all() and np.allclose(weights.sum(1), 1)
    context.sources.update(train_image_order_sha256=hashlib.sha256(json.dumps(
        [row["img_path"] for row in ds.data],ensure_ascii=False).encode()).hexdigest(),
        reference_membership_sha256=array_digest(reference),
        knn_preprocessing="legacy nearest_neighbors_resnet: Resize(256), CenterCrop(224), ToTensor, ImageNet Normalize; eval/no_grad")
    np.savez_compressed(context.output/"knn_provenance.npz", **context.knn, normalized_weights=weights)
    save_json(context.output/"knn_sources.json",context.sources)
    report["knn"] = dict(**knn_result,features_shape=list(context.knn["features"].shape),
        file_sha256=sha256(context.output/"knn_provenance.npz"),sources_file_sha256=sha256(context.output/"knn_sources.json"))
    assert all(not np.any(row["attribute_label"]) for i,row in enumerate(ds.data) if not ds.l_choice[i])
    baseline_weights = np.array(imbalance)
    originals = [ds.data[i]["attribute_label"] for i in range(len(ds))]
    try:
        for i,row in enumerate(ds.data):
            if not ds.l_choice[i]: row["attribute_label"] = [float("nan")]*112
        assert np.array_equal(labeled_concept_imbalance(ds), baseline_weights)
        # Dataset-level permission probe: actual getitem keeps neighbor concepts finite.
        u_index = next(i for i in range(len(ds)) if not ds.l_choice[i])
        item = ds[u_index]
        assert torch.isnan(item[2]).all() and torch.isfinite(item[4]).all()
    finally:
        for row, values in zip(ds.data, originals): row["attribute_label"] = values
    report["all_training_pseudo"] = all_training_pseudo_check(context,ds,device)
    model = fresh_model(context, config, imbalance, device)
    model.train(); initial_bn = bn_state(model)
    batch = device_batch(next(iter(train)), device)
    x,y,c,l,nc,nw = batch
    assert l.any() and (~l).any()
    report["actual_batch"] = dict(shapes=[list(t.shape) for t in batch], L=int(l.sum()), U=int((~l).sum()))
    loss, pieces = model._run_step(batch, 0, train=True)
    assert torch.isfinite(loss)
    expected = pieces["task_loss"] + pieces["c_loss_labeled"] + .1*pieces["c_loss_unlabeled"]
    torch.testing.assert_close(loss.detach(), expected)
    report["call_path"] = model.last_call_path
    report["losses"] = {k:float(pieces[k]) for k in ("task_loss", "c_loss_labeled", "c_loss_unlabeled", "loss")}
    report["first_batch_pseudo_numeric"] = dict(model.last_pseudo_numeric)
    loss.backward(); total_norm, groups = finite_gradients(model)
    assert all(value > 0 for value in groups.values())
    report["gradient_norm"] = total_norm; report["gradient_groups"] = groups
    report["BN_train"] = dict(before=initial_bn, after=bn_state(model))
    model.zero_grad(set_to_none=True)
    assert all(report["BN_train"]["after"]["counters"][key]-initial_bn["counters"][key]==2 for key in initial_bn["counters"])
    # With identical RNG, poison only U concept values. No optimizer update.
    rng = torch.get_rng_state(); cuda_rng = torch.cuda.get_rng_state_all()
    baseline_loss, _ = model._run_step(batch, 0, train=True)
    baseline_value = baseline_loss.detach().clone()
    baseline_outputs = tuple(t.clone() for t in model.observed)
    baseline_mask = model.effective_intervention_mask.clone()
    baseline_loss.backward(); finite_gradients(model)
    baseline_gradients = {n:p.grad.detach().cpu().clone() for n,p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    del baseline_loss
    torch.set_rng_state(rng); torch.cuda.set_rng_state_all(cuda_rng)
    poisoned = list(batch); poisoned[2] = c.clone(); poisoned[2][~l] = float("nan")
    poisoned[2].requires_grad_(True)
    poison_loss, _ = model._run_step(tuple(poisoned), 0, train=True)
    torch.testing.assert_close(baseline_value, poison_loss)
    for a,b in zip(baseline_outputs, model.observed): torch.testing.assert_close(a,b)
    torch.testing.assert_close(baseline_mask, model.effective_intervention_mask)
    concept_input_grad, = torch.autograd.grad(poison_loss, poisoned[2],retain_graph=True)
    assert not torch.count_nonzero(concept_input_grad[~l]) and torch.isfinite(concept_input_grad).all()
    poison_loss.backward(); finite_gradients(model)
    gradient_max_difference=0.
    for name,parameter in model.named_parameters():
        actual=parameter.grad.detach().cpu()
        torch.testing.assert_close(actual,baseline_gradients[name],rtol=1e-5,atol=1e-7)
        gradient_max_difference=max(gradient_max_difference,float((actual-baseline_gradients[name]).abs().max()))
    model.zero_grad(set_to_none=True)
    del baseline_gradients
    report["U_permission"] = dict(parameter_gradients_invariant=True,parameter_gradient_max_abs_difference=gradient_max_difference,
                                  parameter_gradient_rtol=1e-5,parameter_gradient_atol=1e-7,
                                  loss_invariant=True, predictions_invariant=True, intervention_invariant=True,
                                  input_GT_U_gradient_zero=True, BCE_weights_invariant=True, dataset_poison_checked=True)
    del poison_loss, concept_input_grad, baseline_outputs, poisoned
    # Independently verify each existing loss route reaches the intended parameter.
    route_norms = {}
    handles = []
    routes = {"task":(model.loss_task, model.c2y_model[0].weight),
              "native_L":(model.loss_concept_labeled, model.concept_prob_generators[0].weight),
              "spatial_U":(model.loss_concept_unlabeled, model.fc.weight)}
    for name,(module,param) in routes.items():
        handles.append(module.register_forward_hook(lambda m,a,o,n=name: route_norms.__setitem__(n,o)))
    loss, _ = model._run_step(batch, 0, train=True)
    route_gradient_report = {}
    parameters = list(model.named_parameters())
    for name,(_,parameter) in routes.items():
        assert torch.isfinite(route_norms[name])
        gradients = torch.autograd.grad(route_norms[name], [p for _,p in parameters],retain_graph=True,allow_unused=True)
        selected = dict(zip((n for n,_ in parameters),gradients))
        connected = {n:g for n,g in selected.items() if g is not None}
        assert connected and all(torch.isfinite(g).all() for g in connected.values())
        parameter_name = next(n for n,p in parameters if p is parameter)
        gradient = connected[parameter_name]
        assert torch.count_nonzero(gradient)
        route_gradient_report[name] = dict(connected_parameters=len(connected),all_connected_gradients_finite=True,
            norm=float(sum(g.double().square().sum() for g in connected.values()).sqrt()),
            required_parameter=parameter_name,required_gradient_norm=float(gradient.norm()))
        route_norms[name] = float(gradient.norm())
        del gradient, gradients, selected, connected
    for h in handles: h.remove()
    report["independent_loss_route_gradient_norms"] = route_norms
    report["independent_loss_gradient_coverage"] = route_gradient_report
    del loss, parameters
    report["empty_subsets"] = []
    for allowed in (True, False):
        indices = [i for i in range(len(ds)) if ds.l_choice[i] == allowed][:64]
        real_batch = device_batch(next(iter(DataLoader(Subset(ds, indices), batch_size=64, num_workers=0))), device)
        empty_loss, empty_result = model._run_step(real_batch, 0, train=True)
        assert torch.isfinite(empty_loss)
        empty_loss.backward(); norm,_ = finite_gradients(model); model.zero_grad(set_to_none=True)
        assert float(empty_result["c_loss_unlabeled" if allowed else "c_loss_labeled"]) == 0
        report["empty_subsets"].append(dict(L=int(real_batch[3].sum()), U=int((~real_batch[3]).sum()),
                                            finite_loss=True, finite_gradients=True, gradient_norm=norm))
    model.eval(); before = bn_state(model)
    vbatch = device_batch(next(iter(val)), device)
    with torch.no_grad():
        outputs = model(vbatch[0])
        changed = model(vbatch[0], c=torch.full_like(vbatch[2], float("nan")),
                        y=(vbatch[1]+1)%200, l=~vbatch[3])
    for a,b in zip(outputs, changed): torch.testing.assert_close(a,b)
    assert before["hash"] == bn_state(model)["hash"]
    report["validation"] = dict(shapes=[list(t.shape) for t in vbatch], GT_independent=True, BN_unchanged=True)
    configured = model.configure_optimizers(); optimizer = configured["optimizer"]
    assert type(optimizer) is torch.optim.SGD
    assert (optimizer.defaults["lr"], optimizer.defaults["momentum"], optimizer.defaults["weight_decay"]) == (.01,.9,5e-6)
    assert type(configured["lr_scheduler"]) is torch.optim.lr_scheduler.ReduceLROnPlateau
    assert configured["monitor"] == "loss"
    assert [type(t).__name__ for t in ds.transform.transforms] == ["ColorJitter", "RandomResizedCrop", "RandomHorizontalFlip", "ToTensor", "Normalize"]
    assert [type(t).__name__ for t in val.dataset.transform.transforms] == ["CenterCrop", "ToTensor", "Normalize"]
    assert train.batch_size == 64 and train.drop_last and type(train.sampler).__name__ == "RandomSampler"
    report["configuration"] = dict(optimizer=optimizer.defaults, scheduler=configured["lr_scheduler"].state_dict(),
                                   train_transform=repr(ds.transform), val_transform=repr(val.dataset.transform),
                                   pretrained_backbone_verified=True, precision="float32", all_parameters_trainable=True)
    report["status"] = "PASS"; assert_safe(context)
    save_json(context.output/"integration_checks.json", report)
    del model, optimizer, configured
    torch.cuda.empty_cache()
    return report


def overlap_diagnosis(context, dataset):
    features = context.knn["features"]
    distances = cosine_distances(features)
    indices = np.arange(len(features))
    ids = np.array([row["id"] for row in dataset.data])
    labels = np.array([row["class_label"] for row in dataset.data])
    neighbors = []
    for i,row in enumerate(distances):
        ordered = np.lexsort((indices,row))
        neighbors.append(ordered[ids[ordered] != ids[i]][:5])
    neighbors = np.stack(neighbors)
    risks = [float((labels[neighbors[labels == c]] != c).mean()) for c in range(200)]
    targets = sorted(range(200), key=lambda c:(-risks[c],c))[:5]
    pairs = []
    for t in targets:
        sources = np.flatnonzero(labels == t)
        counts = Counter(int(labels[j]) for i in sources for j in neighbors[i] if labels[j] not in targets)
        eligible = [c for c in counts if sum(np.any(labels[neighbors[i]] == c) for i in sources) >= 2]
        b = min(eligible, key=lambda c:(-counts[c],c)) if eligible else None
        pairs.append(dict(target=t, base=b, overlap=risks[t], source_support=len(sources)))
    result = dict(rule="train-only frozen-feature NN5 class overlap; exclude identical physical IDs; distance/index tie break",
                  interpretation="Visual confusion difficulty, not class-frequency imbalance; natural CUB is not declared a strict long tail",
                  pairs=pairs, per_class=[dict(class_id=c, train_images=int((labels==c).sum()), overlap=risks[c]) for c in range(200)],
                  validation_used=False, concept_GT_used=False)
    save_json(context.output/"train_only_overlap_candidates.json", result)
    np.savez_compressed(context.output/"overlap_neighbors.npz", neighbors=neighbors, train_image_ids=ids)
    return result


def append_csv(path, rows):
    rows = list(rows)
    if not rows: return
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if not exists: writer.writeheader()
        writer.writerows(rows)


def evaluate(context, model, loader, device, epoch, domain):
    model.eval(); before = bn_state(model)
    task = TaskCounts(); native = ConceptCounts(); spatial = ConceptCounts()
    losses = Counter(); support = 0
    with torch.no_grad():
        for batch in loader:
            x,y,c,l,nc,nw = device_batch(batch, device)
            p,_,q,logits = model(x)[:4]  # No GT at the prediction boundary.
            assert all(torch.isfinite(t).all() for t in (p,q,logits))
            task.update(logits,y); native.update(p,c); spatial.update(q,c)
            n = len(x); support += n
            losses["task_loss"] += float(model.loss_task(logits,y))*n
            losses["labeled_concept_loss"] += float(model.loss_concept_labeled(p,c))*n
            if domain == "train_labeled_matched_eval":
                losses["spatial_pseudo_loss"] += float(model.loss_concept_unlabeled(q,normalized_pseudo_concepts(nc,nw)))*n
    assert bn_state(model)["hash"] == before["hash"]
    task_result,classes = task.result(); native_result,nrows = native.result(); spatial_result,srows = spatial.result()
    append_csv(context.output/"class_accuracy.csv", [dict(epoch=epoch, domain=domain, **r) for r in classes])
    append_csv(context.output/"concept_metrics.csv", [dict(epoch=epoch, domain=domain, route=route, **r)
               for route,rows in (("native",nrows),("spatial",srows)) for r in rows])
    return dict(task=task_result, native=native_result, spatial=spatial_result,
                losses={k:v/support for k,v in losses.items()}, images=support,
                unlabeled_pseudo_loss=None if domain == "validation" else losses.get("spatial_pseudo_loss",0)/support,
                BN_eval_hash=before["hash"])


def make_report(context):
    status = context.state["status"]
    content = ["# Clean SSCBM Stage A — Seed 0 Pseudo Numerical Repair Results", "", f"状态：**{status}**。", "",
               "仅 seed0 Stage A；无 Stage B、无新增 D-CGFS 模块、无 test。固定 final epoch，不根据 validation 选择模型。", "",
               f"已完成 epochs：{context.state['completed_epochs']}/100；optimizer steps：{context.state['optimizer_steps']}/7400；训练曝光：{context.state['training_image_exposures']}/473600。", ""]
    if "error" in context.state: content += [f"停止原因：`{context.state['error']}`", ""]
    numeric=context.state.get("integration",{}).get("all_training_pseudo")
    if numeric:
        content += ["全部4796张训练图 pseudo 数值复核：`all_training_pseudo_numeric.json`；"
                    "GPU/CPU/NumPy 分别记录，不冒充上一轮失败GPU tensor逐项复现。", ""]
    cpu = context.state.get("unit_checks",{})
    content += ["数值修复只作用于独立 clean normalized_pseudo_concepts：概念严格[0,1]、权重有限非负，"
                "权重和绝对容差1e-6/rtol=0；raw必须finite，边界误差超过1e-6即停止。仅对已确认的小误差clamp，"
                "合法区间内部逐项不变，BCE之前再次检查[0,1]。没有额外除K、label smoothing、epsilon bias或改loss。", ""]
    content += [f"CPU 检查：{cpu.get('count',0)} 项，PASS={cpu.get('passed',False)}；"
                f"真实 gate PASS={context.state.get('integration_gate_passed',False)}。", "",
                "runner 修复：新增 IntegrationContext，显式传递 KNN、来源 hash、encoder、STATE、访问 TRACE 和 gate EVENTS。"
                "recovery 接收当前 runner 对象，不重新按包名导入 runner。保持原 python -m 启动路径；无算法或训练配置变更。", "",
                "本轮源码 diff：`clean_baseline/patches/stagea_pseudo_numeric_repair.patch`；"
                "修复前源码与全部旧产物 hash：新目录的 `source_before/` 和 `before_attempt.json`。", ""]
    for check in context.state.get("pretrained_verifications",[]):
        content += [f"{check['model']} 严格校验：{check['status']}；原始 tensor "
                    f"{check['exact_original_tensors_verified']} 个全部精确匹配；允许的零 BN counters "
                    f"{check['additional_BN_counter_count']} 个；checkpoint SHA256 `{check['file_sha256']}`。", ""]
    if not any(v['model']=='resnet34' for v in context.state.get('pretrained_verifications',[])):
        content += ["实际 ResNet34 校验：尚未执行；不以 CPU 合成回归代替真实权重验证。", ""]
    content += ["独立输出目录：`clean_baseline/runs/stagea_seed0_numeric_repair/`。真实集成证据：`integration_checks.json` 与 `checks/real_integration/recovery_execution.json`；逐batch路径、shape、权限和梯度：`batch_receipts.csv`；全部200类结果：`class_accuracy.csv`；逐概念计数：`concept_metrics.csv`。", "",
                "训练 online task 指标使用训练时 L-only intervention 与随机增强。train-labeled generalization gap 另用 epoch 结束后的同权重、eval BN、与 val 一样的 transform、无 GT intervention 的 600 张 L 推理计算；不将 online 指标混为该 gap。", "",
                "validation 没有 U 训练分区，unlabeled pseudo loss 是 N/A，不使用 validation GT 构造 pseudo target；spatial 对 GT 的指标与 native 分开。", "",
                "scheduler 由原 configure_optimizers 创建。原 Lightning training_step 默认只按 step 记录 loss；epoch 调度使用最后一个 training batch 的 loss，不使用 val 或伪造 epoch mean 的 monitor。CSV 同时记录 epoch loss均值与实际 scheduler monitor。", "",
                "BN按原网络训练模式更新；两个 backbone 路径每训练batch更新两次；eval不更新BN。所有参数可训练，float32，无新增冻结策略、AMP、梯度裁剪或 augmentation。", "",
                "候选 target/base 来自冻结 train-only NN5 feature overlap，表示视觉混淆难度；全部200类 train样本数单独列出，当前自然CUB不称为严格长尾。", ""]
    if "last_epoch" in context.state:
        e = context.state["last_epoch"]
        content += ["最后已完成轮的监测结果：", "", "| 域 | Overall | Macro-F1 | Balanced | Worst class |", "| --- | ---: | ---: | ---: | ---: |"]
        for domain in ("train_online", "validation"):
            r = e[domain]["task"]
            content.append(f"| {domain} | {100*r['overall_acc']:.3f}% | {100*r['macro_f1']:.3f}% | {100*r['balanced_acc']:.3f}% | {100*r['worst_class_acc']:.3f}% |")
        content += ["", f"native matched train-L − validation accuracy gap：{100*e['native_generalization_gap']:.3f} percentage points。", ""]
        content += ["| 域 | native recall | native FNR | native FPR | spatial recall | spatial FNR | spatial FPR |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for domain in ("train_labeled_matched_eval","validation"):
            data=e[domain]
            values=[data[route][metric] for route in ('native','spatial') for metric in ('recall','fnr','fpr')]
            content.append('| '+domain+' | '+' | '.join('N/A' if v is None else f'{v:.6f}' for v in values)+' |')
        content += ["", f"最后完成轮梯度 norm mean/max：{e['gradient_norm_mean']:.6f}/{e['gradient_norm_max']:.6f}；"
                    f"L/U exposures：{e['L_exposures']}/{e['U_exposures']}。", ""]
    if "final_checkpoint" in context.state: content += [f"独立 final checkpoint：`{context.state['final_checkpoint']['path']}`，SHA256 `{context.state['final_checkpoint']['sha256']}`。", ""]
    content += ["完整hash、严格预训练tensor校验、初始化、预算、数据权限和文件访问记录见 `SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_PROVENANCE.json`；epoch curves见 `SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_CURVES.csv`。未执行轮次不填数值；若没有final checkpoint，则训练尚未完成。", "",
                "该结果不与历史非clean分数直接作方法优势比较。完成seed0后停止，等待下一步确认。", ""]
    content += [f"test 访问尝试：{len(context.trace['test_access_attempts'])+len(context.events['test_access_attempts'])}；"
                f"历史 checkpoint 加载/访问尝试：{len(context.trace['historical_load_attempts'])+len(context.events['historical_checkpoint_access_attempts'])}。", ""]
    REPORT.write_text("\n".join(content))


def train_stage_a(context, train, val, config, imbalance, device):
    model = fresh_model(context, config, imbalance, device)
    context.state["initial_state_hash"] = state_digest(model.state_dict())
    configured = model.configure_optimizers(); optimizer = configured["optimizer"]; scheduler = configured["lr_scheduler"]
    context.state["optimizer"] = optimizer.defaults; context.state["scheduler_initial"] = scheduler.state_dict()
    context.state["scheduler_monitor"] = "last training batch loss; original training_step on_step=True/on_epoch=False"
    context.state["initial_BN"] = bn_state(model)
    ds = train.dataset
    indexed = DataLoader(IndexedDataset(ds), batch_size=64, shuffle=True, drop_last=True, num_workers=4)
    eval_ds = copy.copy(ds); eval_ds.transform = val.dataset.transform
    labeled_eval = DataLoader(Subset(eval_ds, ds.labeled_global_indices), batch_size=64, shuffle=False, num_workers=4)
    counts = np.zeros(len(ds), dtype=np.int64)
    context.state["status"] = "TRAINING"; publish(context); make_report(context)
    for epoch in range(1,101):
        context.state["current_epoch"] = epoch
        started = time.monotonic(); model.train(); before_bn = bn_state(model)
        task = TaskCounts(); native = ConceptCounts(); spatial_l = ConceptCounts(); spatial_u_pseudo = ConceptCounts()
        losses = Counter(); l_exposures = 0; u_exposures = 0; norms = []; rows = []
        lr = optimizer.param_groups[0]["lr"]
        for step, raw in enumerate(indexed):
            context.state["current_step_in_epoch"] = step+1
            assert_safe(context)
            x,y,c,l,nc,nw = batch = device_batch(raw,device)
            assert not torch.count_nonzero(c[~l])
            optimizer.zero_grad(set_to_none=True)
            loss,result = model._run_step(batch,step,train=True)
            assert model.last_call_path.startswith("ObservedSSCBM._run_step -> CleanSSCBM._run_step")
            assert torch.isfinite(loss), "STOP: nonfinite loss"
            for key in ("task_loss","c_loss_labeled","c_loss_unlabeled"):
                assert torch.isfinite(result[key]), f"STOP: nonfinite {key}"
                losses[key] += float(result[key])
            losses["loss"] += float(loss.detach())
            loss.backward(); norm,group_norms = finite_gradients(model)
            optimizer.step(); context.state["optimizer_steps"] += 1; context.state["training_image_exposures"] += 64
            assert all(torch.isfinite(p).all() for p in model.parameters()), "STOP: nonfinite parameters after optimizer step"
            indices = raw[6].numpy(); counts[indices] += 1
            p,q,logits = model.observed; task.update(logits,y)
            native.update(p[l],c[l]); spatial_l.update(q[l],c[l])
            spatial_u_pseudo.update(q[~l],normalized_pseudo_concepts(nc,nw)[~l])
            n_l,n_u = int(l.sum()),int((~l).sum()); l_exposures += n_l; u_exposures += n_u; norms.append(norm)
            last_loss = float(loss.detach())
            rows.append(dict(epoch=epoch,step=step+1,global_step=context.state["optimizer_steps"],L=n_l,U=n_u,
                              concept_GT_supervision_images=n_l,pseudo_supervision_images=n_u,
                              pseudo_numeric=json.dumps(model.last_pseudo_numeric,sort_keys=True),
                              x_shape=str(list(x.shape)),native_shape=str(list(p.shape)),spatial_shape=str(list(q.shape)),
                              neighbor_shape=str(list(nc.shape)),clean_call_path=model.last_call_path,
                              intervention_U_slots=int(torch.count_nonzero(model.effective_intervention_mask[~l])),
                              task_loss=float(result["task_loss"]),labeled_loss=float(result["c_loss_labeled"]),
                              pseudo_loss=float(result["c_loss_unlabeled"]),gradient_norm=norm,
                              gradient_group_norms=json.dumps(group_norms,sort_keys=True),image_global_indices=json.dumps(indices.tolist())))
            append_csv(context.output/"batch_receipts.csv",[rows[-1]])
            if (step+1)%10 == 0: print(f"epoch={epoch} step={step+1}/74 loss={last_loss:.6f} L={n_l} U={n_u}",flush=True)
        assert len(rows) == 74 and context.state["optimizer_steps"] == epoch*74 and l_exposures+u_exposures == 4736
        after_bn = bn_state(model)
        assert all(after_bn["counters"][k]-before_bn["counters"][k] == 148 for k in before_bn["counters"])
        scheduler.step(last_loss)  # Train-only; matches original Lightning step logging.
        train_task,classes = task.result(); native_online,_ = native.result(); spatial_online,_ = spatial_l.result(); upseudo,_ = spatial_u_pseudo.result()
        append_csv(context.output/"class_accuracy.csv", [dict(epoch=epoch,domain="train_online",**r) for r in classes])
        validation = evaluate(context, model,val,device,epoch,"validation")
        train_l = evaluate(context, model,labeled_eval,device,epoch,"train_labeled_matched_eval")
        gap = train_l["native"]["accuracy"]-validation["native"]["accuracy"]
        summary = dict(epoch=epoch,train_online=dict(task=train_task,native_L=native_online,spatial_L=spatial_online,
                                                    spatial_U_pseudo=upseudo,losses={k:v/74 for k,v in losses.items()}),
                       validation=validation,train_labeled_matched_eval=train_l,native_generalization_gap=gap,
                       spatial_generalization_gap=train_l["spatial"]["accuracy"]-validation["spatial"]["accuracy"],
                       L_exposures=l_exposures,U_exposures=u_exposures,gradient_norm_mean=float(np.mean(norms)),
                       gradient_norm_max=float(np.max(norms)),BN_before=before_bn,BN_after=after_bn,
                       lr=lr,next_lr=optimizer.param_groups[0]["lr"],scheduler_monitor=last_loss,elapsed_seconds=time.monotonic()-started)
        save_json(context.output/f"epoch_{epoch:03d}.json", summary)
        flat = dict(epoch=epoch,optimizer_steps=context.state["optimizer_steps"],train_exposures=context.state["training_image_exposures"],
                    L_exposures=l_exposures,U_exposures=u_exposures,lr=lr,next_lr=summary["next_lr"],
                    gradient_norm_mean=summary["gradient_norm_mean"],gradient_norm_max=summary["gradient_norm_max"],
                    scheduler_monitor_last_train_loss=last_loss,BN_hash=after_bn["hash"],native_generalization_gap=gap,
                    spatial_generalization_gap=summary["spatial_generalization_gap"],test_accessed=False)
        for domain,data in (("train",summary["train_online"]),("validation",validation)):
            flat.update({f"{domain}_{k}":v for k,v in data["task"].items()})
            flat.update({f"{domain}_{k}":v for k,v in data["losses"].items()})
        for label,data in (("train_native_L_online",native_online),("train_spatial_L_online",spatial_online),
                           ("train_spatial_U_pseudo",upseudo),("train_L_native_eval",train_l["native"]),
                           ("train_L_spatial_eval",train_l["spatial"]),("validation_native",validation["native"]),
                           ("validation_spatial",validation["spatial"])):
            flat.update({f"{label}_{k}":v for k,v in data.items()})
        flat["validation_unlabeled_pseudo_loss"] = None
        append_csv(CURVES,[flat])
        context.state["completed_epochs"] = epoch; context.state["last_epoch"] = summary
        np.save(context.output/"physical_image_exposure_counts.npy",counts)
        publish(context); make_report(context)
        print(f"EPOCH_COMPLETE {epoch}/100 steps={context.state['optimizer_steps']} val_acc={validation['task']['overall_acc']:.6f} gap={gap:.6f} seconds={summary['elapsed_seconds']:.1f}",flush=True)
    assert context.state["optimizer_steps"] == 7400 and context.state["training_image_exposures"] == 473600
    checkpoint = context.output/"clean_sscbm_seed0_final_epoch100.pt"
    torch.save(dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                    epoch=100,global_step=7400,protocol=context.state["protocol"],initial_state_hash=context.state["initial_state_hash"]),checkpoint)
    context.state["final_checkpoint"] = dict(path=str(checkpoint.relative_to(ROOT)),sha256=sha256(checkpoint))
    context.state["status"] = "COMPLETE"; context.state["final_BN"] = bn_state(model)


ORIGINAL_OPEN,ORIGINAL_IO_OPEN,ORIGINAL_OS_OPEN = builtins.open,io.open,os.open
ORIGINAL_TORCH_LOAD = torch.load


def main():
    context = IntegrationContext(OUT)
    context.state.update(protocol="clean-sscbm-stagea-seed0-v1",seed=0,status="PREPARING",
        completed_epochs=0,optimizer_steps=0,training_image_exposures=0,
        historical_checkpoint_loaded=False,test_accessed=False,run_id=context.run_id,
        authorization="User authorizes repaired runner seed0 after every strict integration gate passes",
        checkpoint_selection="fixed epoch 100 only; no validation selection")
    if sys.argv[1:] == ["--context-regression-only"]:
        from clean_baseline.runner_state_checks import module_probe
        print(json.dumps(module_probe(sys.modules[__name__],context)),flush=True)
        return
    if sys.argv[1:]:
        raise ValueError("Unknown runner arguments")
    if (OUT/"execution_started.json").exists() or PROV.exists() or CURVES.exists() or REPORT.exists():
        raise RuntimeError("Refuse overwrite/resume: a Stage A seed0 output already exists")
    OUT.mkdir(parents=True,exist_ok=True)
    save_json(OUT/"execution_started.json",dict(seed=0,protocol=context.state["protocol"]))
    from clean_baseline.import_regression_checks import FreshImportChecks
    from clean_baseline.pretrained_verification_checks import PretrainedVerificationChecks
    from clean_baseline.runner_state_checks import RunnerStateChecks
    from clean_baseline.pseudo_numeric_checks import PseudoNumericChecks
    from clean_baseline import integration_recovery as recovery
    before = json.loads((OUT/"before_attempt.json").read_text())["sha256"]
    authorized_changes = {"clean_baseline/stagea_seed0.py",
                          "clean_baseline/import_regression_checks.py","clean_baseline/runner_state_checks.py","clean_baseline/sscbm.py"}
    protected_old = {k:v for k,v in before.items() if k not in authorized_changes}
    context.state["protected_old_artifact_hashes"] = protected_old
    context.state["authorized_source_changes"] = {k:dict(before=before[k],after=sha256(ROOT/k)) for k in authorized_changes}
    context.state["source_hashes"] = {str(p.relative_to(ROOT)):sha256(p) for p in sorted((ROOT/"clean_baseline").glob("*.py"))}
    context.state["accepted_patch_sha256"] = sha256(ROOT/"clean_baseline/patches/sscbm_clean_baseline.patch")
    context.state["numeric_repair_patch_sha256"] = sha256(ROOT/"clean_baseline/patches/stagea_pseudo_numeric_repair.patch")
    context.state["numeric_policy"] = dict(boundary_absolute_tolerance=1e-6,weight_sum_atol=1e-6,
        weight_sum_rtol=0,illegal_neighbor_concepts_rejected=True,nonfinite_raw_rejected=True,
        legal_interior_values_unchanged=True,only_verified_boundary_drift_clamped=True)
    with patch("builtins.open",partial(checked_open,context)),patch("io.open",partial(checked_io_open,context)),patch("os.open",partial(checked_os_open,context)),patch("torch.load",partial(checked_torch_load,context)):
        try:
            old = json.loads((ROOT/"clean_baseline/evidence/input_provenance.json").read_text())
            protected = {k:v for k,v in old["sha256"].items() if k.startswith(("models/","data/","configs/","train/","utils.py","cem/"))}
            assert all(sha256(ROOT/p) == expected for p,expected in protected.items())
            context.state["input_hashes"] = protected
            context.sources["input_sha256"] = {k:v for k,v in protected.items() if k.startswith("data/")}
            historical_inventory = inventory()
            context.state["historical_stat_inventory_hash"] = hashlib.sha256(json.dumps(historical_inventory,sort_keys=True).encode()).hexdigest()
            context.state["pretrained_weights"] = {k:dict(path=str(p),sha256=sha256(p)) for k,p in WEIGHTS.items()}
            context.sources["pretrained_weights"] = context.state["pretrained_weights"]
            context.state["versions"] = dict(python=sys.version,torch=torch.__version__,torchvision=torchvision.__version__,
                                      lightning=pl.__version__,numpy=np.__version__)
            torch.set_num_threads(4)
            assert all(sha256(ROOT/k)==v for k,v in protected_old.items())
            suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                      for cls in (CleanBaselineChecks,FreshImportChecks,PretrainedVerificationChecks,RunnerStateChecks,PseudoNumericChecks))
            expected_checks = suite.countTestCases()
            with (OUT/"checks/cpu_checks.log").open("w") as log,patch("torch.cuda.is_available",return_value=False):
                tests = unittest.TextTestRunner(stream=log,verbosity=2,failfast=True).run(suite)
            context.state["unit_checks"] = dict(passed=tests.wasSuccessful(),count=tests.testsRun,failures=len(tests.failures),errors=len(tests.errors))
            assert tests.wasSuccessful() and tests.testsRun == expected_checks == 59, "STOP: CPU unit checks failed"
            save_json(OUT/"checks/cpu_checks.json",context.state["unit_checks"])
            assert torch.cuda.is_available(), "CUDA is required; no silent CPU fallback"
            context.state["device"] = torch.cuda.get_device_name(0)
            # Match Lightning's historical default benchmark=False, non-deterministic allowed.
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = False
            base_config = yaml.safe_load((ROOT/"configs/CUB-200-2011.yaml").read_text())
            config = {k:v for k,v in base_config.items() if k not in ("dataset_config","runs","intervention_config")}
            config.update(base_config["runs"][0])
            assert config.get("model_pretrain_path") is None
            context.state["config"] = config; context.state["dataset_config"] = base_config["dataset_config"]
            context.protected_paths.update(ROOT/k for k in protected_old)
            access_audit = recovery.IntegrationAudit(context,sys.modules[__name__])
            sys.addaudithook(access_audit.audit)
            publish(context)
            context.state["phase"] = "real_loader_and_pretrained_verification"
            with patch.object(torch.optim.SGD,"step",access_audit.forbidden_optimizer_step), \
                 patch.object(torch.optim.Adam,"step",access_audit.forbidden_optimizer_step), \
                 patch.object(torch.optim.Optimizer,"step",access_audit.forbidden_optimizer_step):
                # Freshly verify the actual ResNet50 state even when reusing its
                # certified features. No GPU image extraction or cache mutation.
                encoder = verified_resnet50(pretrained=True,context=context)
                encoder.eval()
                assert state_digest(encoder.state_dict()) == context.encoder["initial_state_hash"]
                context.state["KNN_encoder"] = dict(weights_and_BN_unchanged=True,
                    verification_mode="fresh exact state verification; certified prior feature cache",forward_records=[])
                context.encoder.clear(); del encoder
                cached_neighbors = certified_cache_loader(context,ROOT,WEIGHTS)
                with patch.object(legacy.CUBDataset,"nearest_neighbors_resnet",cached_neighbors):
                    train,val,imbalance,_ = load_clean_train_validation(base_config["dataset_config"],labeled_ratio=.1,seed=0)
                torch.cuda.empty_cache()
            context.state["L_membership"] = train.dataset.labeled_global_indices
            context.state["BCE_element_weights"] = imbalance
            context.state["phase"] = "real_model_integration_no_optimizer_steps"
            context.state["instrumented_integration"] = recovery.run_instrumented_checks(context,sys.modules[__name__],train,val,config,imbalance,"cuda:0")
            context.state["integration_gate_passed"] = True
            context.state["overlap_diagnosis"] = overlap_diagnosis(context, train.dataset)
            print("INTEGRATION_GATE_PASS; starting fixed Stage A seed0 only",flush=True)
            context.state["phase"] = "formal_training"
            train_stage_a(context, train,val,config,imbalance,"cuda:0")
            assert inventory() == historical_inventory, "Historical artifact inventory changed"
            assert all(sha256(ROOT/p) == expected for p,expected in protected.items())
            assert all(sha256(ROOT/p) == expected for p,expected in context.state["source_hashes"].items())
            assert all(sha256(ROOT/p)==expected for p,expected in protected_old.items())
            assert all(sha256(p)==context.state["pretrained_weights"][name]["sha256"] for name,p in WEIGHTS.items())
            assert_safe(context); context.state["inputs_and_code_unchanged"] = True
            context.state["protected_old_artifacts_unchanged"] = True
        except BaseException as error:
            context.state["status"] = "STOPPED"; context.state["error"] = f"{type(error).__name__}: {error}"
            if context.state.get("integration", {}).get("status") == "RUNNING":
                context.state["integration"].update(status="FAIL", error=context.state["error"])
                save_json(OUT/"integration_checks.json",context.state["integration"])
            (OUT/"failure_traceback.txt").write_text(traceback.format_exc())
            raise
        finally:
            if not CURVES.exists():
                CURVES.write_text("epoch,optimizer_steps,status\n")
            context.state["integration_access_audit"] = context.events
            publish(context); make_report(context)


if __name__ == "__main__":
    main()
