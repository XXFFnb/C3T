"""User entry point: the single Concept-Faithful NACR protocol repair; no search or TEST."""
import sys
sys.dont_write_bytecode = True

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback
import zipfile

from .audit import (ROOT, PACKAGE, TRAINABLE_PREFIXES, require, sha, json_new, csv_new,
                    npz_new, torch_new, array_sha, tensor_sha, state_sha, verify_state,
                    source_hashes, static_checks, AccessGuard)


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, value):
        self.terminal.write(value); self.log.write(value)
        return len(value)

    def flush(self):
        self.terminal.flush(); self.log.flush()

    def isatty(self):
        return False


def configure_numeric(seed):
    import numpy as np
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    # Historical C0 inference backend; identical for every arm. No mixed precision.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True


def train_arm(arm, config, source, seed, teacher, original, train_rows, labels, permission,
              concepts, frozen, output, device, frozen_hash, initial_hash, expected_receipts=None):
    import numpy as np
    import torch
    from .data import TrainViews, training_loader, view_seed
    from .native import (restore_clean, configure_student, native_forward, assert_frozen_modes,
                         base_objective, rival_contrast, group_gradient_norms, matched_mask_probe)

    started = time.perf_counter()
    arm_dir = output / arm
    arm_dir.mkdir(exist_ok=False)
    configure_numeric(seed)
    model, restored = restore_clean(config, source, seed, device)
    require(state_sha(restored) == initial_hash, "different arm initialization")
    del restored
    named = configure_student(model)
    manifest = [dict(name=name, shape=list(param.shape), numel=param.numel(),
                     lr=config["head_lr"] if name.startswith("c2y_model.") else config["native_lr"])
                for name, param in named]
    groups = [dict(params=[p for name, p in named if not name.startswith("c2y_model.")],
                   lr=config["native_lr"], name="native_context_and_probability"),
              dict(params=[p for name, p in named if name.startswith("c2y_model.")],
                   lr=config["head_lr"], name="original_c2y_head")]
    optimizer = torch.optim.Adam(groups, betas=tuple(config["betas"]), eps=config["eps"], weight_decay=0.)
    dataset = TrainViews(train_rows, labels, permission, concepts, config, seed)
    prototypes = torch.from_numpy(frozen["native_prototypes"]).to(device).requires_grad_(False)
    masks = {key: torch.from_numpy(frozen[key]).to(device) for key in ("fn_mask", "fr_mask", "rivals")}
    steps_per_epoch = math.ceil(len(labels) / config["batch_size"])
    total_steps = steps_per_epoch * config["epochs"]
    require(steps_per_epoch == 75 and total_steps == 1500, "full TRAIN budget changed")
    json_new(arm_dir / "initialization_and_scope.json", dict(arm=arm, seed=seed,
        initial_state_sha256=initial_hash, strict=True, trainable_parameters=manifest,
        trainable_count=sum(p.numel() for _, p in named),
        frozen_prefixes=["pre_concept_model.", "fc.", "all BN buffers", "loss buffers"],
        optimizer="Adam", optimizer_steps=total_steps, physical_images_per_epoch=4796,
        views_per_image=2, initialized_from=source["checkpoint"],
        contrast_weight=0. if arm == "F0" else config["rival_weight"],
        concept_selection="none" if arm == "F0" else ("fixed_random" if arm == "FR" else "TRAIN_L_absolute_prototype_gap")))
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(device)
    loop_started = time.perf_counter()
    exposure = np.zeros(len(labels), dtype=np.int64)
    curves, probes, receipts = [], [], []
    completed_steps = 0
    min_native_gradient = {"context": float("inf"), "probability": float("inf"), "secondary_z": float("inf")}
    all_finite_checks = 0
    batch_path = arm_dir / "batch_receipts.csv"
    import csv
    with batch_path.open("x", newline="", encoding="utf-8") as batch_file:
        writer = None
        for epoch in range(1, config["epochs"] + 1):
            epoch_started = time.perf_counter()
            require(sha(output / "frozen_train_plan.npz") == frozen_hash, "frozen TRAIN plan changed")
            assert_frozen_modes(model); assert_frozen_modes(teacher, teacher=True)
            loader = training_loader(dataset, frozen["schedule"][epoch - 1], epoch, config)
            epoch_counts = np.zeros_like(exposure)
            epoch_digest = hashlib.sha256()
            epoch_losses, epoch_L, actual_batches = Counter(), 0, 0
            first_views = None
            for step, batch in enumerate(loader, start=1):
                indices = batch["index"].numpy()
                n = len(indices)
                expected_order = frozen["schedule"][epoch - 1][(step - 1) * 64:(step - 1) * 64 + n]
                require(np.array_equal(indices, expected_order), "actual TRAIN order differs from frozen schedule")
                seeds = batch["view_seeds"].numpy()
                expected_seeds = np.asarray([[view_seed(seed, epoch, int(i), v, config) for v in (0, 1)] for i in indices], dtype=np.int64)
                require(np.array_equal(seeds, expected_seeds), "augmentation seed drift")
                epoch_digest.update(indices.tobytes()); epoch_digest.update(seeds.tobytes())
                if step == 1:
                    first_views = dict(primary=tensor_sha(batch["primary"]), secondary=tensor_sha(batch["secondary"]))
                    identical = (batch["primary"] == batch["secondary"]).flatten(1).all(1)
                    flipped = (batch["primary"].flip(-1) == batch["secondary"]).flatten(1).all(1)
                    require(bool((identical | flipped).all()), "secondary view changed more than horizontal orientation")
                images = torch.cat([batch["primary"], batch["secondary"]], dim=0).to(device)
                y, concept_L, target = batch["y"].to(device), batch["L"].to(device), batch["c"].to(device)
                require(np.array_equal(batch["y"].numpy(), labels[indices]), "task label/order mismatch")
                require(np.array_equal(batch["L"].numpy(), permission[indices]) and torch.isnan(target[~concept_L]).all(),
                        "TRAIN concept permissions changed/U concepts supplied")
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    _, _, teacher_logits = native_forward(teacher, images)
                p, z, logits = native_forward(model, images)
                require(p.requires_grad and z.requires_grad and logits.requires_grad, "native student graph is detached")
                require(all(torch.isfinite(v).all() for v in (p, z, logits, teacher_logits)), "nonfinite native forward")
                p.retain_grad(); z.retain_grad()
                loss, terms = base_objective(p, logits, teacher_logits, y, target, concept_L, config)
                idx = torch.from_numpy(indices).to(device)
                rivals = masks["rivals"][idx]
                if step == 1:
                    probe = matched_mask_probe(z, p, y, rivals, masks["fn_mask"][idx], masks["fr_mask"][idx],
                                               prototypes, named, config)
                    for row in probe:
                        # The preserved probe implementation calls the second view 'strong'.
                        if row["group"] == "strong_native_z":
                            row["group"] = "secondary_native_z"
                        probes.append(dict(arm=arm, epoch=epoch, contrast_view="secondary_flip_only", **row))
                # FR and FN differ ONLY in this frozen concept-index lookup.
                contrast_stats = dict(positive_similarity=0., negative_similarity_mean=0., negative_similarity_max=0.,
                    positive_minus_hardest_negative=0., effective_negative_count=0., negative_slots=0,
                    concept_slots=0, prototype_retrieval_accuracy=0.)
                contrast_z_gradient = contrast_p_gradient = 0.
                contrast_value = 0.
                if arm != "F0":
                    selected = masks["fr_mask" if arm == "FR" else "fn_mask"][idx]
                    contrast, contrast_stats = rival_contrast(z[n:], y, rivals, selected, prototypes, config["contrast_temperature"])
                    dz, dp = torch.autograd.grad(contrast, (z, p), retain_graph=True)
                    contrast_z_gradient, contrast_p_gradient = float(dz[n:].norm()), float(dp[n:].norm())
                    require(contrast_z_gradient > 0 and contrast_p_gradient > 0
                            and torch.isfinite(dz).all() and torch.isfinite(dp).all(), "RivalContrast has no finite native z/p gradient")
                    require(torch.count_nonzero(dz[:n]) == 0 and torch.count_nonzero(dp[:n]) == 0,
                            "RivalContrast must use the secondary view only")
                    contrast_value = float(contrast)
                    loss = loss + config["rival_weight"] * contrast
                    del dz, dp
                require(torch.isfinite(loss), "nonfinite objective")
                # retain_grad hooks also fire during diagnostic autograd.grad calls.
                # Clear ONLY these non-leaf receipts before the actual objective backward.
                p.grad = None; z.grad = None
                loss.backward()
                require(all(param.grad is not None for _, param in named), "trainable module is outside native computation graph")
                norms = group_gradient_norms(named, [param.grad for _, param in named])
                require(all(value > 0 for value in norms.values()), "zero native/head objective gradient")
                require(z.grad is not None and p.grad is not None and torch.isfinite(z.grad).all()
                        and torch.isfinite(p.grad).all(), "native representation gradient missing/nonfinite")
                secondary_z_gradient = float(z.grad[n:].norm())
                require(secondary_z_gradient > 0, "secondary native embedding has zero objective gradient")
                min_native_gradient["context"] = min(min_native_gradient["context"], norms["concept_context_generators"])
                min_native_gradient["probability"] = min(min_native_gradient["probability"], norms["concept_prob_generators"])
                min_native_gradient["secondary_z"] = min(min_native_gradient["secondary_z"], secondary_z_gradient)
                assert_frozen_modes(model); assert_frozen_modes(teacher, teacher=True)
                optimizer.step()
                require(all(torch.isfinite(param).all() for _, param in named), "nonfinite trainable parameter after Adam step")
                completed_steps += 1; all_finite_checks += 1; actual_batches += 1
                exposure[indices] += 1; epoch_counts[indices] += 1
                epoch_L += int(concept_L.sum())
                scalars = dict(**terms, RivalContrast=contrast_value, loss=float(loss),
                    context_gradient=norms["concept_context_generators"], probability_gradient=norms["concept_prob_generators"],
                    head_gradient=norms["c2y_model"], secondary_z_gradient=secondary_z_gradient,
                    contrast_z_gradient=contrast_z_gradient, contrast_probability_gradient=contrast_p_gradient,
                    **contrast_stats)
                for key, value in scalars.items():
                    epoch_losses[key] += float(value) * n
                row = dict(arm=arm, epoch=epoch, step=step, global_step=completed_steps, images=n,
                    L_images=int(concept_L.sum()), U_images=int((~concept_L).sum()),
                    primary_BCE_images=int(concept_L.sum()), secondary_BCE_images=0,
                    indices=json.dumps(indices.tolist()), indices_sha256=array_sha(indices), view_seeds_sha256=array_sha(seeds),
                    head_lr=optimizer.param_groups[1]["lr"], native_lr=optimizer.param_groups[0]["lr"],
                    contrast_weight=0. if arm == "F0" else config["rival_weight"], **scalars)
                if writer is None:
                    writer = csv.DictWriter(batch_file, fieldnames=list(row)); writer.writeheader()
                writer.writerow(row)
                if step % 10 == 0 or step == len(loader):
                    batch_file.flush()
                    print(f"{arm} epoch={epoch}/20 step={step}/{len(loader)} loss={float(loss):.6f} "
                          f"RC={contrast_value:.6f} native_grad={norms['concept_context_generators']:.6g}", flush=True)
                del images, teacher_logits, p, z, logits, loss
                if arm != "F0":
                    del contrast
            require(actual_batches == 75 and np.all(epoch_counts == 1) and np.all(exposure == epoch)
                    and epoch_L == 600 and completed_steps == epoch * 75, "unequal/incomplete TRAIN exposure")
            verify_state(model, original, frozen_only=True); verify_state(teacher, original)
            receipt = dict(epoch=epoch, actual_sample_and_seed_sha256=epoch_digest.hexdigest(),
                first_batch_augmented_tensor_sha256=first_views, physical_images=4796, view_images=9592,
                concept_L_images=600, primary_BCE_images=600, secondary_BCE_images=0,
                primary_randomness=False, secondary_flip_p=.5, all_200_classes_seen=True, optimizer_steps=75)
            if expected_receipts is not None:
                require(receipt == expected_receipts[epoch - 1], "arms received different samples/augmentations/budgets")
            receipts.append(receipt)
            torch.cuda.synchronize()
            curve = dict(arm=arm, epoch=epoch, global_step=completed_steps, physical_images=int(epoch_counts.sum()),
                view_images=int(epoch_counts.sum()) * 2, L_images=epoch_L,
                native_lr=config["native_lr"], head_lr=config["head_lr"],
                elapsed_seconds=time.perf_counter() - epoch_started,
                peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
                peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)),
                **{key: value / len(labels) for key, value in epoch_losses.items()})
            curves.append(curve)
            json_new(arm_dir / f"epoch{epoch:02d}_receipt.json", dict(**receipt, metrics=curve,
                teacher_exactly_unchanged=True, backbone_and_BN_exactly_unchanged=True,
                native_modules_have_nonzero_gradients=True, VAL_accessed=False, TEST_accessed=False))
            print(f"{arm} EPOCH_COMPLETE {epoch}/20 images=4796 optimizer_steps={completed_steps} "
                  f"seconds={curve['elapsed_seconds']:.1f}; VAL not accessed", flush=True)
    torch.cuda.synchronize()
    loop_seconds = time.perf_counter() - loop_started
    require(completed_steps == 1500 and np.all(exposure == 20), "final TRAIN budget mismatch")
    adam_steps = [int(optimizer.state[param]["step"].item()) for _, param in named]
    require(len(optimizer.state) == len(named) and set(adam_steps) == {1500},
            "Adam per-parameter optimizer step budget mismatch")
    verify_state(model, original, frozen_only=True); verify_state(teacher, original)
    changed = {}
    for prefix in TRAINABLE_PREFIXES:
        changed[prefix] = sum(not torch.equal(value.detach().cpu(), original[name])
                              for name, value in model.state_dict().items() if name.startswith(prefix))
        require(changed[prefix] > 0, "native trainable group did not actually update: " + prefix)
    csv_new(arm_dir / "epoch_curves.csv", curves)
    csv_new(arm_dir / "matched_mask_gradient_probes.csv", probes)
    npz_new(arm_dir / "image_exposure_counts.npz", counts=exposure, labels=labels)
    torch_new(arm_dir / "model_epoch20.pt", dict(state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        arm=arm, seed=seed, protocol=config["protocol"], epoch=20, global_step=1500,
        initial_checkpoint_sha256=source["checkpoint_sha256"], frozen_train_plan_sha256=frozen_hash,
        checkpoint_selection="fixed epoch20; no VAL access during training", trainable_scope=manifest))
    budget = dict(arm=arm, initial_state_sha256=initial_hash, trainable_count=sum(p.numel() for _, p in named),
        trainable_scope_sha256=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        epochs=20, optimizer_steps=completed_steps, physical_image_exposures=int(exposure.sum()),
        augmented_view_exposures=int(exposure.sum()) * 2, L_exposures=12000,
        all_classes_each_epoch=200, mask_slots=10 if arm != "F0" else 0, negative_slots=5 if arm != "F0" else 0,
        matched_probe_batches=20, training_loop_seconds=loop_seconds,
        total_arm_seconds=time.perf_counter() - started,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)), nonfinite_steps=0,
        checked_finite_steps=all_finite_checks, min_native_gradient=min_native_gradient,
        Adam_parameters_with_1500_steps=len(adam_steps), Adam_min_steps=min(adam_steps), Adam_max_steps=max(adam_steps),
        changed_state_tensors_by_trainable_prefix=changed, teacher_exactly_unchanged=True,
        backbone_BN_and_unused_spatial_fc_exactly_unchanged=True, receipts=receipts)
    json_new(arm_dir / "training_audit.json", budget)
    del optimizer, model, prototypes, masks
    torch.cuda.empty_cache()
    return budget


def archive_report(output, seed):
    destination = output / f"ConceptFaithful_NACR_CUB_seed{seed}_fixed_results.zip"
    # Full new models stay in this run; historical TRAIN native arrays are never modified.
    paths = [path for path in sorted(output.rglob("*")) if path.is_file()
             and path != destination and ".cache" not in path.relative_to(output).parts
             and path.name not in ("model_epoch20.pt", "teacher_train_native.npz")]
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(output).as_posix())
    return destination


def execute(seed, output):
    import numpy as np
    import torch
    import torchvision
    from .data import load_protocol, load_train, reuse_frozen_train_plan
    from .native import restore_clean, assert_frozen_modes
    config, source = load_protocol(seed)
    static = static_checks()
    json_new(output / "static_checks.json", static)
    guard = AccessGuard(config, source, output)
    require(torch.cuda.is_available(), "CUDA required; no silent CPU training fallback")
    device = torch.device("cuda:0")
    configure_numeric(seed)
    started = time.perf_counter()
    hashes = source_hashes()
    for name in hashes:
        destination = output / "sources" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    json_new(output / "resolved_protocol.json", dict(config=config, seed=seed, source=source,
        formula="mean_primary_secondary(CE) + 0.2*secondary_RivalContrast + 0.05*mean_same_view_TeacherKL + 0.1*primary_native_BCE_L",
        primary_view="exact C0 CenterCrop299/ToTensor/Normalize; no random transforms",
        secondary_view="same CenterCrop pixels; RandomHorizontalFlip(p=0.5) only; same ToTensor/Normalize",
        historical_model_continuation=False, primary_seed_slot_reserved_but_not_consumed=True,
        F0_rival_weight=0., FR_FN_only_difference="frozen concept indices", user_execution=True))
    versions = dict(python=sys.version, torch=torch.__version__, torchvision=torchvision.__version__, numpy=np.__version__,
        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), GPU=torch.cuda.get_device_name(device),
        cudnn_benchmark=False, cudnn_deterministic=False, matmul_tf32=False, cudnn_tf32=True,
        AMP=False, torch_num_threads=4, executable=sys.executable)
    json_new(output / "environment.json", versions)
    rows, labels, permission, concepts, names = load_train(config, source, seed, guard)
    json_new(output / "train_manifest.json", dict(rows=rows, class_names=names,
        authorized_L_global_indices=np.flatnonzero(permission).tolist(), U_GT_not_extracted=True))
    teacher, original = restore_clean(config, source, seed, device)
    initial_hash = state_sha(original)
    assert_frozen_modes(teacher, teacher=True)
    # Check checkpoint BCE buffer against authorized TRAIN-L; the NACR BCE itself is unweighted, as declared.
    positive = concepts[permission].astype(np.float64).sum(0)
    require((positive > 0).all(), "missing legal concept-positive support")
    np.testing.assert_allclose(original["loss_concept_labeled.weight"].numpy(), 600 / positive - 1, atol=1e-6, rtol=1e-6)
    anchor_started = time.perf_counter()
    frozen, history = reuse_frozen_train_plan(config, source, seed, rows, labels, permission, concepts, initial_hash, output)
    frozen_hash = sha(output / "frozen_train_plan.npz")
    verify_state(teacher, original)
    preparation_seconds = time.perf_counter() - anchor_started
    json_new(output / "preparation_audit.json", dict(status="PASS", native_teacher_state_sha256=initial_hash,
        strict_tensor_count=len(original), frozen_train_plan_sha256=frozen_hash,
        historical_anchor_import_seconds=preparation_seconds, anchor_rebuild=False,
        historical_plan_reused_byte_identically=True,
        native_teacher_parameters_and_BN_unchanged=True, VAL_accessed=False, TEST_accessed=False,
        provenance_sha256=sha(ROOT / source["provenance"]), checkpoint_sha256=source["checkpoint_sha256"],
        image_reference_sha256=sha(ROOT / config["image_reference"])))
    budgets = []
    for arm in config["arms"]:
        budget = train_arm(arm, config, source, seed, teacher, original, rows, labels, permission,
            concepts, frozen, output, device, frozen_hash, initial_hash,
            expected_receipts=None if not budgets else budgets[0]["receipts"])
        budgets.append(budget)
    for key in ("initial_state_sha256", "trainable_count", "trainable_scope_sha256", "epochs", "optimizer_steps",
                "physical_image_exposures", "augmented_view_exposures", "L_exposures", "receipts", "matched_probe_batches"):
        require(all(b[key] == budgets[0][key] for b in budgets), "unmatched training arms: " + key)
    require(budgets[1]["mask_slots"] == budgets[2]["mask_slots"] == 10
            and budgets[1]["negative_slots"] == budgets[2]["negative_slots"] == 5, "FR/FN mask/negative budget mismatch")
    require(sha(output / "frozen_train_plan.npz") == frozen_hash, "TRAIN anchors mutated")
    for name, digest in history["historical_input_sha256"].items():
        require(sha(ROOT / name) == digest, "historical TRAIN artifact changed: " + name)
    verify_state(teacher, original)
    json_new(output / "matched_training_budgets.json", dict(status="PASS", arms=budgets,
        FR_FN_only_algorithmic_difference="frozen Top10 concept indices: absolute-gap vs fixed random",
        no_validation_access_before_this_receipt=True, fixed_epoch20_checkpoints_written=True))
    # This is the sole transition permitting VAL metadata, images, labels, concepts or historical predictions.
    guard.phase = "EVALUATION_ONLY"
    from .evaluation import evaluate_all
    result = evaluate_all(config, source, seed, teacher, original, rows, names, output, device, guard)
    require(source_hashes() == hashes, "source/config changed while experiment was running")
    for path, digest in ((config["train"], config["train_sha256"]), (config["val"], config["val_sha256"]),
                         (source["checkpoint"], source["checkpoint_sha256"])):
        require(sha(ROOT / path) == digest, "input changed during experiment: " + path)
    for name, digest in history["historical_input_sha256"].items():
        require(sha(ROOT / name) == digest, "historical TRAIN artifact changed: " + name)
    verify_state(teacher, original); guard.clean()
    result.update(total_experiment_seconds=time.perf_counter() - started,
        historical_anchor_import_seconds=preparation_seconds, historical_TRAIN_anchor_reuse=history,
        training_budgets=[{k: v for k, v in b.items() if k != "receipts"} for b in budgets],
        seed=seed, protocol=config["protocol"], source_sha256=hashes, access_violations=dict(guard.events),
        teacher_frozen=True, backbone_and_BN_frozen=True, numerical_nonfinite_steps=0,
        checkpoint_selection="fixed20", TEST_accessed=False, no_followup_hyperparameter_search=True,
        final_authorized_NACR_protocol_repair=True, no_further_NACR_modification_if_failed=True)
    json_new(output / "results_summary.json", result)
    from .evaluation import write_brief
    write_brief(output, result)
    files = {str(p.relative_to(output)): sha(p) for p in output.rglob("*") if p.is_file()
             and ".cache" not in p.relative_to(output).parts and p.name != "execution.log"}
    json_new(output / "artifact_sha256.json", files)
    print(f"CONCEPT_FAITHFUL_NACR_COMPLETE seed={seed} verdict={result['verdict']} seconds={result['total_experiment_seconds']:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="must have its own registered clean checkpoint/provenance")
    parser.add_argument("--static-only", action="store_true", help="user-invoked file-only AST checks; no training/import torch")
    args = parser.parse_args()
    require(args.seed >= 0, "seed must be nonnegative")
    if args.static_only:
        print(json.dumps(static_checks(), ensure_ascii=False, indent=2))
        return
    output = PACKAGE / "runs" / f"seed{args.seed}"
    output.mkdir(parents=True, exist_ok=False)  # Never overwrite/resume any past run.
    for key, subdir in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"),
                        ("XDG_CACHE_HOME", "xdg"), ("TORCHINDUCTOR_CACHE_DIR", "inductor")):
        directory = output / ".cache" / subdir
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(directory)
    old_stdout, old_stderr = sys.stdout, sys.stderr
    failed = False
    with (output / "execution.log").open("x", encoding="utf-8", buffering=1) as log:
        sys.stdout, sys.stderr = Tee(old_stdout, log), Tee(old_stderr, log)
        try:
            print(f"CONCEPT_FAITHFUL_NACR_START seed={args.seed} output={output}; independent clean initialization", flush=True)
            execute(args.seed, output)
        except BaseException as error:
            failed = True
            traceback.print_exc()
            json_new(output / "failure.json", dict(status="STOPPED", error=repr(error),
                traceback=traceback.format_exc(), seed=args.seed, no_auto_retry=True,
                no_hyperparameter_search=True, result_is_not_a_success=True))
        finally:
            sys.stdout.flush(); sys.stderr.flush()
            archive = archive_report(output, args.seed)
            print("RETURN_FILE", archive, flush=True)
            sys.stdout, sys.stderr = old_stdout, old_stderr
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
