"""Owner-only fixed CEM preflight, disposable TRAIN check, and epoch100 training."""
import sys
sys.dont_write_bytecode = True
import argparse
from collections import Counter
import csv
import json
import time

from .common import (PROTOCOL, settings, Guard, register, train_inputs, require, sha,
                     json_new, csv_new, stable_json, failure)


def numeric(device_name):
    import random
    import numpy as np
    import torch
    require(torch.cuda.is_available(), "CUDA required; no fallback")
    device = torch.device(device_name)
    require(device.type == "cuda", "CUDA required")
    device = torch.device("cuda", 0 if device.index is None else device.index)
    torch.cuda.set_device(device)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    return device


def gradients(model, values=None):
    import math
    import torch
    named = list(model.named_parameters())
    values = [p.grad for _, p in named] if values is None else values
    groups = Counter()
    for (name, parameter), grad in zip(named, values):
        require(parameter.requires_grad and grad is not None and torch.isfinite(grad).all(),
                "missing/nonfinite gradient: " + name)
        groups[name.split(".")[0]] += float(grad.detach().double().square().sum())
    result = {name: math.sqrt(value) for name, value in groups.items()}
    require(all(result.get(name, 0) > 0 for name in ("pre_concept_model", "concept_context_generators",
                "concept_prob_generators", "c2y_model")), "expected CEM gradient route is ineffective")
    return result


def preflight(p, c, out, guard):
    import numpy as np
    rows, labels, legal, targets, names = train_inputs(p, c, out, guard)
    # Only a label-weight calculation; no model/data-loader construction.
    positive = targets[legal].astype(np.float64).sum(0)
    require((positive > 0).all(), "zero-positive concept; stop before any model")
    weights = (600 / positive - 1).astype(np.float32)
    stable_json(out / "TRAIN_PREFLIGHT.json", dict(status="READY_NOT_NUMERICALLY_CHECKED",
        protocol=PROTOCOL, RUN_sha256=sha(out / "RUN.json"),
        TRAIN_manifest_sha256=sha(out / "TRAIN_manifest.csv"), L600_only=True,
        concept_elements_available=600 * 112, class_counts={str(y): int((labels == y).sum()) for y in range(200)},
        concept_element_weights=weights.tolist(), U_concept_GT_extracted=0,
        pseudo_loss=False, DINO=False, VAL_opened=False, TEST_opened=False))
    return rows, labels, legal, targets, names, weights


def technical_check(p, c, out, guard, data, device_name):
    import numpy as np
    import torch
    from rced.method import environment
    from torch.utils.data import DataLoader, Subset
    from concept_consistent_reweight.audit import state_sha
    from .method import TrainImages, fresh_model, objective, native
    require(not (out / "TECHNICAL_PASS.json").exists(), "technical PASS exists; do not overwrite")
    rows, labels, legal, targets, _, weights = data
    device = numeric(device_name)
    dataset = TrainImages(rows, labels, legal, targets)
    # Exercise the actual four-worker tensor transport before loading a real model.
    loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True, num_workers=4, timeout=30)
    iterator = None
    try:
        iterator = iter(loader)
        pids = [worker.pid for worker in iterator._workers]
        require(len(set(pids)) == 4, "four actual workers were not started")
        for _ in range(4):
            batch = next(iterator)
            require(batch[0].shape == (64, 3, 299, 299) and all(torch.isfinite(v).all() for v in batch),
                    "invalid actual CPU transport batch")
            np.testing.assert_array_equal(batch[1].numpy(), labels[batch[4].numpy()])
            np.testing.assert_array_equal(batch[3].numpy(), legal[batch[4].numpy()])
            require(not torch.count_nonzero(batch[2][~batch[3]]), "U GT escaped TRAIN dataset sanitization")
    finally:
        if iterator is not None:
            iterator._shutdown_workers()
        del iterator, loader
    # Discarded transport RNG; formal initialization uses a separate fresh process/reset.
    numeric(device_name)
    model = fresh_model(p, weights, device)
    initial_hash = state_sha(model.state_dict())
    indices = np.concatenate((np.flatnonzero(legal)[:32], np.flatnonzero(~legal)[:32]))
    require(len(indices) == 64, "technical check needs 32 certified L plus 32 U")
    batch = next(iter(DataLoader(Subset(dataset, indices.tolist()), batch_size=64, shuffle=False, num_workers=0)))
    np.testing.assert_array_equal(batch[4].numpy(), indices)
    x, y, concepts, permission = (v.to(device) for v in batch[:4])
    require(int(permission.sum()) == 32 and int((~permission).sum()) == 32, "mixed check permissions changed")
    saved = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    started = time.perf_counter()
    model.train()
    loss, terms, outputs, mask = objective(model, x, y, concepts, permission)
    torch.testing.assert_close(loss, terms["CE"] + terms["ConceptBCE_L"])
    ce_routes = gradients(model, torch.autograd.grad(terms["CE"], tuple(model.parameters()), retain_graph=True))
    bce_head = torch.autograd.grad(terms["ConceptBCE_L"], tuple(model.c2y_model.parameters()),
                                   retain_graph=True, allow_unused=True)
    require(all(value is None for value in bce_head), "concept BCE unexpectedly updates the task head")
    loss.backward()
    routes = gradients(model)
    reference_gradients = {name: value.grad.detach().cpu().clone() for name, value in model.named_parameters()}
    reference_outputs = [value.detach().clone() for value in outputs]
    reference_loss, reference_mask = loss.detach().clone(), mask.clone()
    model.zero_grad(set_to_none=True)
    model.load_state_dict(saved, strict=True)
    torch.set_rng_state(rng)
    torch.cuda.set_rng_state_all(cuda_rng)
    poisoned = concepts.clone()
    poisoned[~permission] = float("nan")
    new_loss, _, new_outputs, new_mask = objective(model, x, y, poisoned, permission)
    torch.testing.assert_close(new_loss.detach(), reference_loss, atol=0, rtol=0)
    require(torch.equal(new_mask, reference_mask) and not new_mask[~permission].any(), "U intervention or RNG drift")
    for a, b in zip(reference_outputs, new_outputs):
        torch.testing.assert_close(a, b.detach(), atol=0, rtol=0)
    new_loss.backward()
    gradients(model)
    max_error = 0.
    for name, value in model.named_parameters():
        torch.testing.assert_close(value.grad.cpu(), reference_gradients[name], atol=1e-7, rtol=1e-5)
        max_error = max(max_error, float((value.grad.cpu() - reference_gradients[name]).abs().max()))
    model.zero_grad(set_to_none=True)
    model.load_state_dict(saved, strict=True)
    all_u = torch.zeros_like(permission)
    u_loss, u_terms, _, u_mask = objective(model, x, y, torch.full_like(concepts, float("nan")), all_u)
    require(float(u_terms["ConceptBCE_L"]) == 0 and not u_mask.any(), "empty L batch was not safely skipped")
    u_loss.backward()
    gradients(model)
    model.zero_grad(set_to_none=True)
    model.load_state_dict(saved, strict=True)
    model.eval()
    before = state_sha(model.state_dict())
    with torch.no_grad():
        probability, logits = native(model, x)
        native_outputs = model._forward(x, train=False)
        torch.testing.assert_close(probability, native_outputs[0], atol=0, rtol=0)
        torch.testing.assert_close(logits, native_outputs[2], atol=0, rtol=0)
    require(state_sha(model.state_dict()) == before == initial_hash, "disposable check/native replay changed initial state")
    torch.cuda.synchronize(device)
    guard.clean()
    register(p, c, out, guard)
    json_new(out / "TECHNICAL_PASS.json", dict(status="PASS_TRAIN_ONLY_ZERO_UPDATES",
        protocol=PROTOCOL, RUN_sha256=sha(out / "RUN.json"), initial_state_sha256=initial_hash,
        environment=environment(device),
        TRAIN_manifest_sha256=sha(out / "TRAIN_manifest.csv"), optimizer_updates=0,
        actual_transport_workers=pids, actual_transport_batches=4, check_batch_L=32, check_batch_U=32,
        U_NaN_loss_output_mask_gradient_invariant=True, max_U_poison_gradient_error=max_error,
        empty_L_batch_safe=True, ordinary_native_reconstruction=True,
        CE_gradient_groups=ce_routes, total_gradient_groups=routes, concept_BCE_head_gradients_absent=True,
        parameters=sum(v.numel() for v in model.parameters()), trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),
        implementation_check_seconds=time.perf_counter() - started, model_discarded_after_check=True,
        VAL_opened=False, TEST_opened=False, performance_evidence=False))
    print("CEM_TECHNICAL_PASS optimizer_updates=0 no VAL/TEST; training waits for owner review", out, flush=True)


def train(p, c, out, guard, data, device_name):
    import numpy as np
    import torch
    from rced.method import environment
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.audit import state_sha, torch_new, npz_new
    from .method import TrainImages, fresh_model, objective
    gate = read_gate(out)
    require(gate["RUN_sha256"] == sha(out / "RUN.json")
            and gate["TRAIN_manifest_sha256"] == sha(out / "TRAIN_manifest.csv"), "technical gate/source/data changed")
    rows, labels, legal, targets, _, weights = data
    directory = out / "training"
    directory.mkdir(exist_ok=False)
    device = numeric(device_name)
    require(environment(device) == gate["environment"], "numeric environment differs from technical gate")
    model = fresh_model(p, weights, device)
    initial_hash = state_sha(model.state_dict())
    require(initial_hash == gate["initial_state_sha256"], "training initialization differs from technical check")
    optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9, weight_decay=5e-6)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.1, patience=10, min_lr=0)
    loader = DataLoader(TrainImages(rows, labels, legal, targets), batch_size=64, shuffle=True, drop_last=True, num_workers=4)
    exposure = np.zeros(4796, dtype=np.int64)
    curves, total = [], 0
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    fields = ("epoch", "step", "global_step", "indices", "L_images", "U_images", "loss", "CE",
              "ConceptBCE_L", "intervened_L_slots", "gradient_groups", "lr")
    with (directory / "batch_receipts.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        stream.flush()
        for epoch in range(1, 101):
            t0, sums, steps, legal_images = time.perf_counter(), Counter(), 0, 0
            model.train()
            lr = optimizer.param_groups[0]["lr"]
            for raw in loader:
                x, y, concepts, permission = (v.to(device) for v in raw[:4])
                optimizer.zero_grad(set_to_none=True)
                loss, terms, _, mask = objective(model, x, y, concepts, permission)
                loss.backward()
                groups = gradients(model)
                optimizer.step()
                require(all(torch.isfinite(v).all() for v in model.parameters()), "nonfinite parameter; stop")
                indices = raw[4].numpy()
                exposure[indices] += 1
                steps += 1
                total += 1
                legal_images += int(permission.sum())
                last_loss = float(loss.detach())
                sums["loss"] += last_loss
                for key, value in terms.items():
                    sums[key] += float(value.detach())
                writer.writerow(dict(epoch=epoch, step=steps, global_step=total, indices=json.dumps(indices.tolist()),
                    L_images=int(permission.sum()), U_images=int((~permission).sum()), loss=last_loss,
                    CE=float(terms["CE"].detach()), ConceptBCE_L=float(terms["ConceptBCE_L"].detach()),
                    intervened_L_slots=int(mask.sum()), gradient_groups=json.dumps(groups, sort_keys=True), lr=lr))
                stream.flush()
            require(steps == 74 and total == epoch * 74, "fixed update budget changed")
            scheduler.step(last_loss)
            torch.cuda.synchronize(device)
            curves.append(dict(epoch=epoch, optimizer_updates=total, images=4736, L_images=legal_images,
                lr=lr, next_lr=optimizer.param_groups[0]["lr"], seconds=time.perf_counter() - t0,
                **{key: value / 74 for key, value in sums.items()}))
            print("CEM", epoch, "/100 updates", total, "VAL/TEST unopened", flush=True)
    require(total == 7400 and int(exposure.sum()) == 473600, "incomplete CEM budget")
    guard.clean()
    register(p, c, out, guard)
    checkpoint = directory / "cem_seed0_final_epoch100.pt"
    torch_new(checkpoint, dict(protocol=PROTOCOL, architecture="cem.models.cem.ConceptEmbeddingModel",
        seed=0, epoch=100, global_step=7400, initial_state_sha256=initial_hash,
        source_sha256=register(p, c, out, guard)["source_sha256"],
        state_dict={name: value.detach().cpu().clone() for name, value in model.state_dict().items()}))
    csv_new(directory / "epoch_curves.csv", curves)
    npz_new(directory / "TRAIN_exposure_counts.npz", counts=exposure)
    json_new(directory / "TRAINING_COMPLETE.json", dict(status="COMPLETE", protocol=PROTOCOL, seed=0,
        epoch=100, optimizer_updates=7400, RUN_sha256=sha(out / "RUN.json"), initial_state_sha256=initial_hash,
        checkpoint=checkpoint.relative_to(out).as_posix(), checkpoint_sha256=sha(checkpoint),
        final_state_sha256=state_sha(model.state_dict()), parameters=sum(v.numel() for v in model.parameters()),
        trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),
        all_backbone_FC_and_BN_trainable=True, BN_training_policy="train", historical_student_checkpoint_loaded=False,
        environment=environment(device),
        ImageNet_only=True, DINO=False, KNN=False, pseudo_loss=False, TRAIN_U_concept_GT_used=0,
        TRAIN_manifest_sha256=sha(out / "TRAIN_manifest.csv"), elapsed_seconds=time.perf_counter() - started,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)), VAL_opened=False, TEST_opened=False))
    print("CEM_TRAINING_COMPLETE fixed epoch100; no VAL/TEST", checkpoint, flush=True)


def read_gate(out):
    from .common import read_json
    gate = read_json(out / "TECHNICAL_PASS.json")
    require(gate["status"] == "PASS_TRAIN_ONLY_ZERO_UPDATES" and gate["optimizer_updates"] == 0
            and gate["TEST_opened"] is False and gate["VAL_opened"] is False, "valid TRAIN-only technical PASS required")
    return gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "check", "train"), default="preflight")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    p, c, out = settings()
    guard = Guard(p, c, out)
    try:
        register(p, c, out, guard)
        data = preflight(p, c, out, guard)
        if args.stage == "preflight":
            print("CEM_METADATA_READY no model/CUDA calls; awaiting owner review", out, flush=True)
        elif args.stage == "check":
            technical_check(p, c, out, guard, data, args.device)
        else:
            train(p, c, out, guard, data, args.device)
        guard.clean()
    except BaseException as error:
        failure(out, args.stage, error)
        raise


if __name__ == "__main__":
    main()
