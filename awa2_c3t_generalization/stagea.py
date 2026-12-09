"""Owner GPU actions: TRAIN-only KNN, StageA native zero-update gate, fixed StageA100.

Codex must not invoke these GPU actions. Run stagea_cpu first; then the owner
runs --stage knn, --stage native, and --stage train in the same immutable run.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import time

from .common import PACKAGE, json_new, read_json, require, resource_path, sha
from .prepare_v2 import approved_protocol
from .stagea_runtime import (CPU_REPORT, DEFAULT_RUN, PREPARED, array_digest, fail, guard_for,
                            initialize_run, npz_new, owner_device, source_pins, stable_json,
                            tensor_digest, torch_new, train_inputs)


def load_knn(out, contract):
    import numpy as np
    audit = read_json(out / "KNN_AUDIT.json")
    require(audit["status"] == "COMPLETE_TRAIN_ONLY_FROZEN_RESNET50_KNN"
            and audit["RUN_sha256"] == sha(out / "RUN.json")
            and audit["cache_sha256"] == sha(out / "STAGEA_KNN.npz"), "KNN identity changed")
    with np.load(out / "STAGEA_KNN.npz", allow_pickle=False) as source:
        arrays = {key: source[key].copy() for key in source.files}
    for name, expected in audit["array_sha256"].items():
        require(array_digest(arrays[name]) == expected, "KNN array changed: " + name)
    reference = np.flatnonzero(contract["legal"])
    require(arrays["features"].shape == (29773, 1000) and arrays["global_indices"].shape == (29773, 3), "KNN dimensions changed")
    np.testing.assert_array_equal(arrays["reference_indices"], reference)
    np.testing.assert_array_equal(arrays["global_indices"], reference[arrays["local_indices"]])
    require(contract["legal"][arrays["global_indices"]].all() and np.isfinite(arrays["normalized_weights"]).all()
            and np.allclose(arrays["normalized_weights"].sum(1), 1, atol=1e-6, rtol=0), "KNN permission/weight error")
    return arrays, audit


def prepare_knn(p, out, rows, contract, device):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from torchvision.models import resnet50
    from clean_baseline.pretrained_verification import verify_pretrained_state
    from .stagea_model import TrainImages, knn_from_features
    if (out / "KNN_AUDIT.json").exists():
        load_knn(out, contract)
        print("REUSE_COMPLETE_TRAIN_KNN additional_optimizer_updates=0", flush=True)
        return
    require(not (out / "STAGEA_KNN.npz").exists(), "Partial KNN cache; preserve failed run")
    spec = p["resources"]["resnet50_stagea_knn"]
    path = resource_path(spec["path"])
    require(sha(path) == spec["sha256"], "Official ImageNet ResNet50 changed")
    raw = torch.load(path, map_location="cpu", weights_only=True)
    model = resnet50(weights=None)
    model.load_state_dict(raw, strict=True)
    verify_pretrained_state(model, raw)
    model.requires_grad_(False).eval().to(device)
    initial = tensor_digest(model.state_dict())
    loader = DataLoader(TrainImages(rows, contract, "knn"), batch_size=64, shuffle=False,
                        num_workers=0, generator=torch.Generator().manual_seed(0))
    values = []
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for step, (indices, images) in enumerate(loader):
            require(indices.tolist() == list(range(step*64, step*64 + len(indices))), "TRAIN KNN image order drift")
            features = model(images.to(device))
            require(features.shape == (len(indices), 1000) and torch.isfinite(features).all(), "Invalid KNN visual features")
            values.append(features.cpu().numpy())
            if (step+1) % 10 == 0 or step+1 == len(loader):
                print("AWA2_TRAIN_KNN", min((step+1)*64, len(rows)), "/", len(rows), "updates=0 VAL/TEST unopened", flush=True)
    require(tensor_digest(model.state_dict()) == initial, "KNN encoder/BN changed")
    features = np.concatenate(values).astype(np.float32, copy=False)
    arrays = dict(features=features, **knn_from_features(features, contract["legal"]))
    npz_new(out / "STAGEA_KNN.npz", **arrays)
    torch.cuda.synchronize(device)
    json_new(out / "KNN_AUDIT.json", dict(status="COMPLETE_TRAIN_ONLY_FROZEN_RESNET50_KNN",
        RUN_sha256=sha(out / "RUN.json"), cache_sha256=sha(out / "STAGEA_KNN.npz"),
        array_sha256={name: array_digest(value) for name, value in arrays.items()},
        official_resnet50_sha256=spec["sha256"], visual_state_unchanged=True, queries=29773,
        reference_TRAIN_L_images=150, K=3, tie_rule="ascending_legal_TRAIN_index", class_labels_used_for_neighbors=False,
        preprocessing=p["stagea"]["pseudo_feature"], normalization=p["stagea"]["pseudo_normalization"],
        optimizer_updates=0, VAL_opened=False, TEST_opened=False, seconds=time.perf_counter()-start,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device))))
    print("AWA2_TRAIN_KNN_COMPLETE optimizer_updates=0", flush=True)


def optimizer_settings(model):
    import torch
    settings = model.configure_optimizers()
    optimizer, scheduler = settings["optimizer"], settings["lr_scheduler"]
    require(type(optimizer) is torch.optim.SGD and type(scheduler) is torch.optim.lr_scheduler.ReduceLROnPlateau
            and settings["monitor"] == "loss", "Wrong StageA optimizer/scheduler")
    require((optimizer.defaults["lr"], optimizer.defaults["momentum"], optimizer.defaults["weight_decay"]) == (.01, .9, 5e-6)
            and scheduler.factor == .1 and scheduler.patience == 10, "StageA optimizer hyperparameters changed")
    return optimizer, scheduler


def native_check(p, out, rows, contract, device):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from .stagea_model import TrainImages, batch_to_device, fresh_model, permission_probe
    arrays, cache_audit = load_knn(out, contract)
    model, initial = fresh_model(p, contract["stagea_concept_weights"], device)
    dataset = TrainImages(rows, contract, "stagea", arrays, epoch=1)
    indices = np.concatenate((np.flatnonzero(contract["legal"])[:32], np.flatnonzero(~contract["legal"])[:32]))
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=64, shuffle=False, num_workers=0,
                        generator=torch.Generator().manual_seed(0))
    raw = next(iter(loader))
    np.testing.assert_array_equal(raw[6].numpy(), indices)
    batch = batch_to_device(raw, device)
    require(int(batch[3].sum()) == 32 and torch.isnan(batch[2][~batch[3]]).all(), "Native batch must be 32 authorized L / 32 sanitized U")
    probe = permission_probe(model, batch)
    optimizer_settings(model)  # Construct only; no optimizer.step(), including in probes.
    require(tensor_digest(model.state_dict()) == initial, "Technical model changed without updates")
    value = dict(status="PASS_AWA2_STAGEA_GPU_NATIVE_ZERO_UPDATES", protocol=p["protocol"],
        RUN_sha256=sha(out / "RUN.json"), KNN_sha256=cache_audit["cache_sha256"], initial_state_sha256=initial,
        probe=probe, optimizer_updates=0, model_discarded_before_training=True,
        initialization="official_ImageNet_ResNet34_plus_fresh_85x32_and_50_class_modules_seed0",
        CUB_or_historical_AwA2_checkpoint_loaded=False, VAL_opened=False, TEST_opened=False)
    stable_json(out / "STAGEA_NATIVE_PASS.json", value)
    print("AWA2_STAGEA_NATIVE_PASS optimizer_updates=0; VAL/TEST unopened", flush=True)


def train(p, out, rows, contract, device):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from .stagea_model import TrainImages, assert_scope, batch_to_device, fresh_model, gradients
    arrays, cache_audit = load_knn(out, contract)
    gate = read_json(out / "STAGEA_NATIVE_PASS.json")
    require(gate["status"] == "PASS_AWA2_STAGEA_GPU_NATIVE_ZERO_UPDATES" and gate["optimizer_updates"] == 0
            and gate["RUN_sha256"] == sha(out / "RUN.json") and gate["KNN_sha256"] == cache_audit["cache_sha256"],
            "Owner native zero-update PASS required before StageA100")
    directory = out / "stagea"
    if (directory / "TRAINING_COMPLETE.json").exists():
        audit = read_json(directory / "TRAINING_COMPLETE.json")
        require(audit["optimizer_updates"] == 46500 and audit["completed_epoch"] == 100
                and audit["checkpoint_sha256"] == sha(directory / "AwA2_stagea0_epoch100.pt")
                and audit["RUN_sha256"] == sha(out / "RUN.json"), "Completed StageA identity changed")
        print("REUSE_COMPLETE_AWA2_STAGEA additional_optimizer_updates=0", flush=True)
        return
    directory.mkdir(exist_ok=False)
    model, initial = fresh_model(p, contract["stagea_concept_weights"], device)
    require(initial == gate["initial_state_sha256"], "Training initialization differs from disposable native check")
    optimizer, scheduler = optimizer_settings(model)
    visual_initial = tensor_digest(model.pre_concept_model.state_dict())
    generator = torch.Generator().manual_seed(0)
    schedule = torch.stack([torch.randperm(len(rows), generator=generator) for _ in range(100)]).numpy()
    npz_new(directory / "TRAIN_schedule.npz", permutations=schedule)
    exposure = np.zeros(len(rows), dtype=np.int32)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    total = 0
    epoch_rows = []
    with (directory / "batch_receipts.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = None
        for epoch in range(1, 101):
            epoch_start = time.perf_counter()
            model.train()
            scope = assert_scope(model)
            dataset = TrainImages(rows, contract, "stagea", arrays, epoch=epoch)
            loader = DataLoader(Subset(dataset, schedule[epoch-1].tolist()), batch_size=64, shuffle=False,
                drop_last=True, num_workers=0, generator=torch.Generator().manual_seed(epoch))
            sums = {name: 0. for name in ("loss", "task_CE", "concept_L", "spatial_U")}
            l_count = 0
            lr = optimizer.param_groups[0]["lr"]
            for step, raw in enumerate(loader, 1):
                batch = batch_to_device(raw, device)
                require(torch.isnan(batch[2][~batch[3]]).all(), "U concept targets survived sanitization")
                optimizer.zero_grad(set_to_none=True)
                loss, terms = model._run_step(batch, step-1, train=True)
                require(torch.isfinite(loss), "Nonfinite StageA objective; no clipping/weight repair")
                loss.backward()
                norms = gradients(model)
                require(not torch.count_nonzero(model.effective_intervention_mask[~batch[3]]), "Unauthorized U intervention")
                optimizer.step()
                total += 1
                indices = raw[6].numpy()
                exposure[indices] += 1
                l_count += int(batch[3].sum())
                values = dict(loss=float(loss.detach()), task_CE=float(terms["task_loss"]),
                              concept_L=float(terms["c_loss_labeled"]), spatial_U=float(terms["c_loss_unlabeled"]))
                for name, value in values.items():
                    sums[name] += value
                receipt = dict(epoch=epoch, step=step, optimizer_updates=total,
                    TRAIN_indices=json.dumps(indices.tolist()), view_seeds_sha256=array_digest(raw[7].numpy()),
                    augmented_pixels_sha256=array_digest(raw[0].numpy()), L_images=int(batch[3].sum()),
                    U_intervention_slots=0, lr=lr, gradient_groups=json.dumps(norms, sort_keys=True),
                    pseudo_numeric=json.dumps(model.last_pseudo_numeric, sort_keys=True), **values)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(receipt))
                    writer.writeheader()
                writer.writerow(receipt)
                last_loss = values["loss"]
                if step % 25 == 0 or step == len(loader):
                    print("AWA2_STAGEA seed0 epoch", epoch, "/100 step", step, "/465 updates", total,
                          "loss", round(last_loss, 6), "VAL/TEST unopened", flush=True)
            require(step == 465 and total == epoch*465, "StageA epoch/update budget changed")
            require(tensor_digest(model.pre_concept_model.state_dict()) == visual_initial, "Frozen ResNet34/FC/BN changed")
            require(all(torch.isfinite(v).all() for v in model.parameters()), "Nonfinite StageA parameters")
            scheduler.step(last_loss)  # Original last TRAIN batch metric; no validation selection.
            torch.cuda.synchronize(device)
            epoch_rows.append(dict(epoch=epoch, optimizer_updates=total, image_exposures=29760, L_images=l_count,
                **{name: value/465 for name, value in sums.items()}, lr=lr, next_lr=optimizer.param_groups[0]["lr"],
                scheduler_metric_last_TRAIN_loss=last_loss, seconds=time.perf_counter()-epoch_start))
            stream.flush()
    require(total == 46500 and int(exposure.sum()) == 2976000, "Incomplete StageA100 budget")
    final_hash = tensor_digest(model.state_dict())
    require(final_hash != initial, "StageA100 did not change trainable state")
    checkpoint = directory / "AwA2_stagea0_epoch100.pt"
    torch_new(checkpoint, dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), protocol=p["protocol"],
        stagea_seed=0, epoch=100, optimizer_updates=46500, initial_state_sha256=initial,
        final_state_sha256=final_hash, RUN_sha256=sha(out / "RUN.json")))
    from .common import csv_new
    csv_new(directory / "epoch_curves.csv", epoch_rows, list(epoch_rows[0]))
    npz_new(directory / "TRAIN_exposure_counts.npz", exposure=exposure, legal=contract["legal"])
    require(source_pins() == read_json(out / "RUN.json")["source_sha256"], "Frozen StageA implementation changed")
    json_new(directory / "TRAINING_COMPLETE.json", dict(status="COMPLETE_FIXED_AWA2_STAGEA100", completed_epoch=100,
        optimizer_updates=46500, image_exposures=int(exposure.sum()), trainable_scope=scope,
        initial_state_sha256=initial, final_state_sha256=final_hash, checkpoint_sha256=sha(checkpoint),
        schedule_sha256=sha(directory / "TRAIN_schedule.npz"), RUN_sha256=sha(out / "RUN.json"),
        KNN_sha256=cache_audit["cache_sha256"], frozen_resnet_fc_BN_unchanged=True,
        TRAIN_L_source_count=150, TRAIN_U_concept_GT_used=0, VAL_opened=False, TEST_opened=False,
        CUB_or_historical_AwA2_checkpoint_loaded=False, fixed_final_epoch_only=True,
        seconds=time.perf_counter()-start, peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device))))
    print("AWA2_STAGEA100_COMPLETE", checkpoint, "46500 updates; VAL/TEST unopened", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("knn", "native", "train"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    out = args.run_dir.resolve()
    require(out.is_relative_to(PACKAGE / "runs"), "StageA output must be inside the isolated AwA2 runs directory")
    out.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(out / "runtime_cache" / "matplotlib")
    temporary = out / "runtime_cache" / "tmp"
    temporary.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(temporary)
    try:
        guard = guard_for(out, "stagea_" + args.stage)
        with guard:
            initialize_run(out)
            device = owner_device(args.device, out)
            rows, contract = train_inputs(guard)
            p = approved_protocol()
            {"knn": prepare_knn, "native": native_check, "train": train}[args.stage](p, out, rows, contract, device)
    except BaseException as error:
        fail(out, error)
        raise


if __name__ == "__main__":
    main()
