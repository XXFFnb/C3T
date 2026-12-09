"""Owner-only independent clean StageA1. Fixed100 epochs; no intermediate VAL/TEST."""
import sys
sys.dont_write_bytecode = True
import argparse
from collections import Counter
import csv
import json
import time
from unittest.mock import patch

from .common import (ROOT, PROTOCOL, STAGEA_PROTOCOL, settings, Guard, initialize, train_inputs,
                     knn_cache, pretrained_files, require, sha, read_json, json_new, csv_new,
                     npz_new, stable_json, owner_device, fail)


def dataset_and_config(p, c, rows, legal, targets):
    import numpy as np
    import yaml
    from data import cub_loader as legacy
    from clean_baseline.cub import load_clean_data, labeled_concept_imbalance
    arrays, receipt = knn_cache(p, c, rows, legal)

    def cached_neighbors(dataset, k=3):
        require(dataset.clean_training and k == 3, "unregistered KNN request")
        np.testing.assert_array_equal(dataset.labeled_global_indices, np.flatnonzero(legal))
        return [dict(indices=i.copy(), weights=w.copy())
                for i, w in zip(arrays["local_indices"], arrays["normalized_weights"])]

    # CleanCUBDataset retains its original U sanitization and local->global remapping.
    with patch.object(legacy.CUBDataset, "nearest_neighbors_resnet", cached_neighbors):
        loader = load_clean_data([str(ROOT / c["train"])], batch_size=64, labeled_ratio=.1,
            training=True, seed=1, root_dir=str(ROOT / "data/CUB_200_2011"), num_workers=4)
    ds = loader.dataset
    require(len(ds) == 4796 and len(loader) == 74 and loader.drop_last, "StageA TRAIN budget changed")
    np.testing.assert_array_equal([str(r["id"]) for r in ds.data], [r["image_id"] for r in rows])
    np.testing.assert_array_equal([r["class_label"] for r in ds.data], [r["label"] for r in rows])
    np.testing.assert_array_equal(ds.labeled_global_indices, np.flatnonzero(legal))
    for i, r in enumerate(ds.data):
        if legal[i]:
            np.testing.assert_array_equal(np.asarray(r["attribute_label"], np.float32), targets[i])
        else:
            require(not np.any(r["attribute_label"]), "StageA U GT survived sanitization")
        np.testing.assert_array_equal(ds.neighbor[i]["indices"], arrays["global_indices"][i])
        np.testing.assert_array_equal(ds.neighbor[i]["weights"], arrays["normalized_weights"][i])
    imbalance = labeled_concept_imbalance(ds)
    raw = yaml.safe_load((ROOT / "configs/CUB-200-2011.yaml").read_text(encoding="utf-8"))
    cfg = {k: v for k, v in raw.items() if k not in {"dataset_config", "runs", "intervention_config"}}
    cfg.update(raw["runs"][0])
    require(cfg["architecture"] == "SemiSupervisedConceptEmbeddingModel"
            and cfg["c_extractor_arch"] == "resnet34" and cfg["max_epochs"] == 100
            and cfg.get("model_pretrain_path") is None,
            "unregistered StageA construction")
    require((cfg["learning_rate"], cfg["weight_decay"], cfg["momentum"]) == (.01, 5e-6, .9)
            and (cfg["concept_loss_weight_labeled"], cfg["concept_loss_weight_unlabeled"],
                 cfg["training_intervention_prob"]) == (1, .1, .25), "StageA objective changed")
    return ds, cfg, imbalance, receipt


def fresh_model(p, cfg, imbalance, device):
    import torch
    import pytorch_lightning as pl
    from torchvision.models import resnet34
    from clean_baseline.construction import construct_clean_model
    from clean_baseline.pretrained_verification import verify_pretrained_state
    from clean_baseline.sscbm import CleanSSCBM
    from clean_baseline.stagea_seed0 import ObservedSSCBM, state_digest
    pl.seed_everything(1, workers=True)
    weights = pretrained_files()["resnet34"]
    expected = "b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f"
    require(sha(weights) == expected, "original ImageNet ResNet34 file absent/changed")
    raw = torch.load(weights, map_location="cpu", weights_only=True)

    def local_resnet34(pretrained=True):
        require(pretrained is True, "unexpected torchvision wrapper call")
        model = resnet34(weights=None)
        incompatible = model.load_state_dict(raw, strict=True)
        require(not incompatible.missing_keys and not incompatible.unexpected_keys, "pretrained strict load failed")
        verify_pretrained_state(model, raw)
        return model

    actual = dict(cfg, c_extractor_arch=local_resnet34)
    model = construct_clean_model(112, 200, actual, imbalance=imbalance)
    require(type(model) is CleanSSCBM and all(t.requires_grad for t in model.parameters()),
            "StageA original all-parameter scope changed")
    verify_pretrained_state(model.pre_concept_model, raw)
    model.__class__ = ObservedSSCBM
    require(len(model.state_dict()) == 450 and model.pre_concept_model.fc.weight.shape == (1000, 512)
            and model.c2y_model[0].weight.shape == (200, 3584), "strict native layout differs")
    initial_hash = state_digest(model.state_dict())
    require(initial_hash != p["pins"]["stagea0_initial_state_sha256"], "seed0 initial state was reused")
    return model.to(device), initial_hash


def technical_check(p, c, out, ds, cfg, imbalance, knn, device):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from clean_baseline.stagea_seed0 import IndexedDataset, device_batch, finite_gradients, bn_state
    from concept_consistent_reweight.native import native_forward, check_original_path
    model, initial_hash = fresh_model(p, cfg, imbalance, device)
    # ds membership was bound to the certified TRAIN-L mask in dataset_and_config.
    # This deterministic mixture is for the disposable technical check only.
    legal = np.asarray([bool(ds.l_choice[i]) for i in range(len(ds))], dtype=bool)
    np.testing.assert_array_equal(np.flatnonzero(legal), ds.labeled_global_indices)
    labeled = np.flatnonzero(legal)[:32]
    unlabeled = np.flatnonzero(~legal)[:32]
    require(len(labeled) == 32 and len(unlabeled) == 32, "technical check needs 32 certified L and 32 U")
    check_indices = np.concatenate((labeled, unlabeled))
    raw = next(iter(DataLoader(Subset(IndexedDataset(ds), check_indices.tolist()),
                              batch_size=64, shuffle=False, num_workers=0)))
    np.testing.assert_array_equal(raw[6].numpy(), check_indices)
    np.testing.assert_array_equal(raw[3].numpy(), legal[check_indices])
    batch = device_batch(raw, device)
    require(bool(batch[3].any()) and bool((~batch[3]).any()), "technical TRAIN batch needs both L/U")
    saved = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.train()
    rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    loss, terms = model._run_step(batch, 0, train=True)
    expected = terms["task_loss"] + terms["c_loss_labeled"] + .1 * terms["c_loss_unlabeled"]
    torch.testing.assert_close(loss.detach(), expected)
    loss.backward()
    norm, groups = finite_gradients(model)
    gradients = {k: v.grad.detach().cpu().clone() for k, v in model.named_parameters()}
    normal_outputs = tuple(v.clone() for v in model.observed)
    normal_mask = model.effective_intervention_mask.clone()
    normal_value = loss.detach().clone()
    model.zero_grad(set_to_none=True)
    model.load_state_dict(saved, strict=True)
    torch.set_rng_state(rng)
    torch.cuda.set_rng_state_all(cuda_rng)
    poisoned = list(batch)
    poisoned[2] = batch[2].clone()
    poisoned[2][~batch[3]] = float("nan")
    poisoned_loss, _ = model._run_step(tuple(poisoned), 0, train=True)
    torch.testing.assert_close(poisoned_loss.detach(), normal_value, atol=0, rtol=0)
    for a, b in zip(normal_outputs, model.observed):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.testing.assert_close(normal_mask, model.effective_intervention_mask, atol=0, rtol=0)
    poisoned_loss.backward()
    finite_gradients(model)
    max_grad_error = 0.
    for name, value in model.named_parameters():
        torch.testing.assert_close(value.grad.cpu(), gradients[name], atol=1e-7, rtol=1e-5)
        max_grad_error = max(max_grad_error, float((value.grad.cpu() - gradients[name]).abs().max()))
    model.zero_grad(set_to_none=True)
    model.load_state_dict(saved, strict=True)
    model.eval()
    before = bn_state(model)
    with torch.no_grad():
        native = native_forward(model, batch[0])
        replay_error = check_original_path(model, batch[0], native, c)
    require(bn_state(model)["hash"] == before["hash"], "technical native replay changed BN")
    opt = model.configure_optimizers()
    require(type(opt["optimizer"]) is torch.optim.SGD
            and type(opt["lr_scheduler"]) is torch.optim.lr_scheduler.ReduceLROnPlateau
            and opt["monitor"] == "loss", "StageA original optimizer/scheduler changed")
    defaults = opt["optimizer"].defaults
    require((defaults["lr"], defaults["momentum"], defaults["weight_decay"]) == (.01, .9, 5e-6),
            "actual SGD settings differ")
    gate = dict(status="PASS_TRAIN_ONLY_TECHNICAL", protocol=PROTOCOL,
        RUN_sha256=sha(out / "RUN.json"), TRAIN_manifest_sha256=sha(out / "TRAIN_manifest.csv"),
        initial_state_hash=initial_hash, state_tensors=450, seed=1, optimizer_updates=0,
        U_nan_permission_and_gradient_invariance=True, max_U_poison_gradient_error=max_grad_error,
        gradient_norm=norm, gradient_groups=groups, native_replay_error=replay_error, knn=knn,
        VAL_opened=False, TEST_opened=False, disposable_check_model_not_reused_for_training=True)
    stable_json(out / "STAGEA_TECHNICAL_PASS.json", gate)
    del model, opt, saved, gradients
    torch.cuda.empty_cache()
    print("STAGEA1_TECHNICAL_PASS optimizer_updates=0 VAL/TEST unopened", flush=True)


def train(p, c, out, ds, cfg, imbalance, knn, device):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from clean_baseline.stagea_seed0 import (IndexedDataset, device_batch, finite_gradients,
                                             bn_state, state_digest)
    from concept_consistent_reweight.audit import torch_new
    gate = read_json(out / "STAGEA_TECHNICAL_PASS.json")
    require(gate["status"] == "PASS_TRAIN_ONLY_TECHNICAL" and gate["RUN_sha256"] == sha(out / "RUN.json")
            and gate["TRAIN_manifest_sha256"] == sha(out / "TRAIN_manifest.csv")
            and gate["optimizer_updates"] == 0, "valid StageA technical gate required")
    directory = out / "stagea"
    directory.mkdir(exist_ok=False)
    started = time.perf_counter()
    model, initial_hash = fresh_model(p, cfg, imbalance, device)
    require(initial_hash == gate["initial_state_hash"], "training initialization differs from technical gate")
    settings_ = model.configure_optimizers()
    optimizer, scheduler = settings_["optimizer"], settings_["lr_scheduler"]
    indexed = DataLoader(IndexedDataset(ds), batch_size=64, shuffle=True, drop_last=True, num_workers=4)
    exposure = np.zeros(4796, np.int64)
    initial_bn = bn_state(model)
    curves = []
    total = 0
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    with (directory / "batch_receipts.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = None
        for epoch in range(1, 101):
            t0 = time.perf_counter()
            model.train()
            before = bn_state(model)
            sums, n_l, n_u, steps = Counter(), 0, 0, 0
            lr = optimizer.param_groups[0]["lr"]
            for step, raw in enumerate(indexed):
                batch = device_batch(raw, device)
                x, y, concepts, legal, nc, nw = batch
                require(not torch.count_nonzero(concepts[~legal]), "StageA U GT not sanitized")
                optimizer.zero_grad(set_to_none=True)
                loss, terms = model._run_step(batch, step, train=True)
                require(torch.isfinite(loss), "nonfinite StageA objective; no numeric auto repair")
                for key in ("task_loss", "c_loss_labeled", "c_loss_unlabeled"):
                    require(torch.isfinite(terms[key]), "nonfinite StageA loss term")
                    sums[key] += float(terms[key])
                torch.testing.assert_close(loss.detach(),
                    terms["task_loss"] + terms["c_loss_labeled"] + .1 * terms["c_loss_unlabeled"])
                loss.backward()
                norm, groups = finite_gradients(model)
                optimizer.step()
                require(all(torch.isfinite(v).all() for v in model.parameters()), "nonfinite StageA parameter")
                indices = raw[6].numpy()
                exposure[indices] += 1
                total += 1
                n_l += int(legal.sum())
                n_u += int((~legal).sum())
                steps += 1
                last_loss = float(loss.detach())
                sums["loss"] += last_loss
                record = dict(epoch=epoch, step=step + 1, global_step=total,
                    image_global_indices=json.dumps(indices.tolist()), images=64,
                    L_images=int(legal.sum()), U_images=int((~legal).sum()),
                    intervention_U_slots=int(torch.count_nonzero(model.effective_intervention_mask[~legal])),
                    loss=last_loss, task_CE=float(terms["task_loss"]), concept_L=float(terms["c_loss_labeled"]),
                    concept_U_pseudo=float(terms["c_loss_unlabeled"]), gradient_norm=norm,
                    gradient_groups=json.dumps(groups, sort_keys=True),
                    pseudo_numeric=json.dumps(model.last_pseudo_numeric, sort_keys=True), lr=lr)
                require(record["intervention_U_slots"] == 0, "U GT intervention detected")
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
                del loss
            require(steps == 74 and total == epoch * 74 and n_l + n_u == 4736, "StageA update budget differs")
            after = bn_state(model)
            require(all(after["counters"][k] - before["counters"][k] == 148 for k in before["counters"]),
                    "StageA BN did not follow both original backbone calls")
            scheduler.step(last_loss)
            torch.cuda.synchronize(device)
            curves.append(dict(epoch=epoch, optimizer_updates=total, images=4736, L_images=n_l, U_images=n_u,
                lr=lr, next_lr=optimizer.param_groups[0]["lr"], scheduler_monitor_last_TRAIN_loss=last_loss,
                BN_hash=after["hash"], seconds=time.perf_counter() - t0,
                **{key: value / 74 for key, value in sums.items()}))
            stream.flush()
            print("STAGEA1", epoch, "/100 updates", total, "VAL unopened", flush=True)
    require(total == 7400 and int(exposure.sum()) == 473600, "independent StageA incomplete")
    checkpoint = directory / "clean_sscbm_seed1_final_epoch100.pt"
    final_state_hash = state_digest(model.state_dict())
    require(final_state_hash != p["pins"]["stagea0_final_state_sha256"], "StageA0 final state was relabelled")
    torch_new(checkpoint, dict(state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), epoch=100, global_step=7400,
        protocol=STAGEA_PROTOCOL, seed=1, initial_state_hash=initial_hash))
    csv_new(directory / "epoch_curves.csv", curves)
    npz_new(directory / "TRAIN_exposure_counts.npz", counts=exposure)
    provenance = dict(protocol=STAGEA_PROTOCOL, seed=1, status="COMPLETE", completed_epochs=100,
        optimizer_steps=7400, training_image_exposures=473600, historical_checkpoint_loaded=False,
        test_accessed=False, VAL_opened_during_training=False, independent_training=True,
        initial_state_hash=initial_hash, final_state_hash=final_state_hash,
        L_membership=list(map(int, ds.labeled_global_indices)), knn=knn, initial_BN=initial_bn,
        final_BN=bn_state(model), final_checkpoint=dict(path=checkpoint.relative_to(ROOT).as_posix(), sha256=sha(checkpoint)),
        training_source_sha256=read_json(out / "RUN.json")["source_sha256"],
        scheduler_monitor="last TRAIN batch loss; no VAL", final_epoch_only=True,
        monitoring_difference="Seed0 evaluated VAL/train-L every epoch; this run suppresses both intermediate evaluations",
        seconds=time.perf_counter() - started,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))
    json_new(directory / "PROVENANCE.json", provenance)
    del model, optimizer
    torch.cuda.empty_cache()
    print("INDEPENDENT_STAGEA1_COMPLETE", checkpoint, "no VAL/TEST read", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "check", "train"), default="preflight")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    p, c, out = settings()
    guard = Guard(p, c, out)
    try:
        initialize(p, c, out, guard)
        rows, labels, legal, targets, _ = train_inputs(p, c, out, guard)
        ds, cfg, imbalance, knn = dataset_and_config(p, c, rows, legal, targets)
        stable_json(out / "STAGEA_INPUTS.json", dict(
            status="PASS_METADATA", train_sha256=c["train_sha256"], concept_L=600, seed=1, knn=knn,
            original_stagea_config=cfg, BCE_element_weights=imbalance, VAL_opened=False, TEST_opened=False))
        if args.stage == "preflight":
            print("STAGEA1_METADATA_READY no model/CUDA calls; formal training not started", out, flush=True)
        else:
            device = owner_device(args.device, 1)
            if args.stage == "check":
                technical_check(p, c, out, ds, cfg, imbalance, knn, device)
            else:
                train(p, c, out, ds, cfg, imbalance, knn, device)
                initialize(p, c, out, guard)
        guard.clean()
    except BaseException as error:
        fail(out, "stagea", error)
        raise


if __name__ == "__main__":
    main()
