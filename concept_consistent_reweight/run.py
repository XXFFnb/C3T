"""User-only fixed F0/RW/CW Concept-Consistent Reweighting experiment."""
import sys
sys.dont_write_bytecode = True

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
import random
import shutil
import time
import traceback
import zipfile

from .audit import (ROOT, PACKAGE, TRAINABLE_PREFIXES, require, sha, json_new, csv_new, npz_new,
                    torch_new, tensor_sha, array_sha, state_sha, verify_state, source_hashes, static_checks, AccessGuard)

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


def audit_normalized_weights(normalized, raw, planned_raw):
    """Read-only cross-device audit; never modify the weights used by CE.

    A float64 CPU reference avoids treating a second float32 implementation as
    exact truth. Four dtype epsilons cover mean/division roundoff, relative to
    strictly positive reference weights (all normalized weights are in [.5,2]).
    """
    import numpy as np
    actual_raw = raw.cpu().numpy()
    actual = normalized.cpu().numpy()
    np.testing.assert_array_equal(actual_raw, planned_raw)
    require(actual.dtype == planned_raw.dtype == np.dtype("float32"), "weight audit requires the fixed fp32 protocol")
    require(actual.shape == planned_raw.shape and np.isfinite(actual).all(), "invalid normalized weights")
    reference_raw = planned_raw.astype(np.float64)
    reference = reference_raw / reference_raw.mean()
    eps = float(np.finfo(actual.dtype).eps)
    rtol = 4 * eps
    np.testing.assert_allclose(actual.astype(np.float64), reference, rtol=rtol, atol=0)
    absolute = np.abs(actual.astype(np.float64) - reference)
    relative = absolute / np.abs(reference)
    return actual, dict(normalization_audit_max_abs_error=float(absolute.max()),
        normalization_audit_max_relative_error=float(relative.max()),
        normalization_audit_max_epsilon_units=float((relative / eps).max()), normalization_audit_rtol=rtol)


def train_arm(arm, config, source, seed, teacher, original, rows, labels, permission, concepts,
              plan, output, device, plan_hash, teacher_cache_hash, initial_hash, expected_receipts=None):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from .data import TrainViews, training_loader, view_seed
    from .native import restore_clean, configure_student, native_forward, assert_frozen_modes, base_objective, group_gradient_norms
    start_arm = time.perf_counter()
    directory = output / arm
    directory.mkdir(exist_ok=False)
    configure_numeric(seed)
    model, restored = restore_clean(config, source, seed, device)
    require(state_sha(restored) == initial_hash, "arm initialization differs from original StageA")
    del restored
    named = configure_student(model)
    scope = [dict(name=name, shape=list(p.shape), numel=p.numel(),
                  lr=config["head_lr"] if name.startswith("c2y_model.") else config["native_lr"]) for name, p in named]
    optimizer = torch.optim.Adam([
        dict(params=[p for name, p in named if not name.startswith("c2y_model.")], lr=config["native_lr"], name="native_context_probability"),
        dict(params=[p for name, p in named if name.startswith("c2y_model.")], lr=config["head_lr"], name="original_c2y")],
        betas=tuple(config["betas"]), eps=config["eps"], weight_decay=config["weight_decay"])
    raw_plan = plan["weights_" + arm.lower()]
    all_weights = torch.from_numpy(raw_plan).to(device).requires_grad_(False)
    expected_selected = np.bincount(labels[raw_plan == 2], minlength=200)
    dataset = TrainViews(rows, labels, permission, concepts, config, seed)
    json_new(directory / "initialization_and_scope.json", dict(arm=arm, seed=seed, strict=True,
        initial_state_sha256=initial_hash, clean_checkpoint=source["checkpoint"], trainable_scope=scope,
        frozen_backbone_and_BN=True, no_trained_historical_checkpoint=True, only_arm_difference="task_CE_sample_weights"))
    exposure = np.zeros(len(labels), np.int64)
    normalized_exposure = np.zeros(len(labels), np.float64)
    curves, class_weight_rows, receipts = [], [], []
    total_steps = 0
    min_grad = {key: float("inf") for key in ("context", "probability", "secondary_z")}
    max_normalization_error = dict(absolute=0., relative=0., epsilon_units=0.)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(device)
    start_loop = time.perf_counter()
    with (directory / "batch_receipts.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = None
        for epoch in range(1, 21):
            start_epoch = time.perf_counter()
            require(sha(output / "frozen_train_weights.npz") == plan_hash
                    and sha(output / "teacher_train_native.npz") == teacher_cache_hash, "frozen training plan/cache changed")
            assert_frozen_modes(model); assert_frozen_modes(teacher, teacher=True)
            loader = training_loader(dataset, plan["schedule"][epoch - 1], epoch, config)
            seen = np.zeros_like(exposure)
            norm_sum = np.zeros(len(labels), np.float64)
            weighted_counts = np.zeros(200, np.int64)
            losses = Counter()
            digest = hashlib.sha256()
            l_seen = batches = 0
            first_views = None
            for step, batch in enumerate(loader, start=1):
                indices = batch["index"].numpy()
                n = len(indices)
                expected = plan["schedule"][epoch - 1][(step - 1) * 64:(step - 1) * 64 + n]
                np.testing.assert_array_equal(indices, expected)
                seeds = batch["view_seeds"].numpy()
                np.testing.assert_array_equal(seeds,
                    np.asarray([[view_seed(seed, epoch, int(i), v, config) for v in (0, 1)] for i in indices], dtype=np.int64))
                digest.update(indices.tobytes()); digest.update(seeds.tobytes())
                if step == 1:
                    first_views = dict(primary=tensor_sha(batch["primary"]), secondary=tensor_sha(batch["secondary"]))
                    identical = (batch["primary"] == batch["secondary"]).flatten(1).all(1)
                    flipped = (batch["primary"].flip(-1) == batch["secondary"]).flatten(1).all(1)
                    require(bool((identical | flipped).all()), "Concept-Faithful secondary changed beyond flip")
                np.testing.assert_array_equal(batch["y"].numpy(), labels[indices])
                np.testing.assert_array_equal(batch["L"].numpy(), permission[indices])
                images = torch.cat([batch["primary"], batch["secondary"]], dim=0).to(device)
                y, legal, targets = batch["y"].to(device), batch["L"].to(device), batch["c"].to(device)
                require(torch.isnan(targets[~legal]).all(), "concept-U truth supplied to training")
                raw = all_weights[torch.from_numpy(indices).to(device)]
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    _, _, teacher_logits = native_forward(teacher, images)
                p, z, logits = native_forward(model, images)
                require(p.requires_grad and z.requires_grad and logits.requires_grad, "detached native graph")
                require(all(torch.isfinite(v).all() for v in (p, z, logits, teacher_logits)), "nonfinite native forward")
                p.retain_grad(); z.retain_grad()
                loss, terms, normalized = base_objective(p, logits, teacher_logits, y, targets, legal, raw, config)
                # Audit before applying Adam, so an audit failure cannot advance
                # an optimizer step which has no corresponding batch receipt.
                actual_norm, normalization_audit = audit_normalized_weights(normalized, raw, raw_plan[indices])
                for key, field in (("absolute", "normalization_audit_max_abs_error"),
                                   ("relative", "normalization_audit_max_relative_error"),
                                   ("epsilon_units", "normalization_audit_max_epsilon_units")):
                    max_normalization_error[key] = max(max_normalization_error[key], normalization_audit[field])
                if step == 1:
                    # All arms verify unit weights reproduce the original Concept-Faithful CE,
                    # with no additional image exposure or optimizer step.
                    with torch.no_grad():
                        _, unit_terms, _ = base_objective(p, logits, teacher_logits, y, targets, legal, torch.ones_like(raw), config)
                        plain_ce = (F.cross_entropy(logits[:n], y) + F.cross_entropy(logits[n:], y)) / 2
                        require(abs(unit_terms["CE"] - float(plain_ce)) <= 1e-5, "unit-weight CE differs from F0")
                        require(abs(unit_terms["TeacherKL"] - terms["TeacherKL"]) <= 1e-7
                                and abs(unit_terms["ConceptBCE_L"] - terms["ConceptBCE_L"]) <= 1e-7, "weights leaked into KL/BCE")
                require(torch.isfinite(loss), "nonfinite objective")
                loss.backward()
                require(all(param.grad is not None for _, param in named), "trainable module outside native graph")
                norms = group_gradient_norms(named, [param.grad for _, param in named])
                require(all(value > 0 for value in norms.values()) and z.grad is not None and p.grad is not None
                        and torch.isfinite(z.grad).all() and torch.isfinite(p.grad).all(), "missing/nonfinite native gradients")
                secondary_z = float(z.grad[n:].norm())
                require(secondary_z > 0, "zero secondary native representation gradient")
                min_grad["context"] = min(min_grad["context"], norms["concept_context_generators"])
                min_grad["probability"] = min(min_grad["probability"], norms["concept_prob_generators"])
                min_grad["secondary_z"] = min(min_grad["secondary_z"], secondary_z)
                assert_frozen_modes(model); assert_frozen_modes(teacher, teacher=True)
                optimizer.step()
                require(all(torch.isfinite(param).all() for _, param in named), "nonfinite parameters after Adam")
                exposure[indices] += 1; seen[indices] += 1
                norm_sum[indices] += actual_norm; normalized_exposure[indices] += actual_norm
                weighted_counts += np.bincount(labels[indices][raw_plan[indices] == 2], minlength=200)
                total_steps += 1; batches += 1; l_seen += int(legal.sum())
                scalars = dict(**terms, loss=loss.detach().item(), context_gradient=norms["concept_context_generators"],
                    probability_gradient=norms["concept_prob_generators"], head_gradient=norms["c2y_model"], secondary_z_gradient=secondary_z,
                    **normalization_audit)
                for key, value in scalars.items():
                    losses[key] += float(value) * n
                record = dict(arm=arm, epoch=epoch, step=step, global_step=total_steps, images=n, L_images=int(legal.sum()),
                    primary_BCE_images=int(legal.sum()), secondary_BCE_images=0,
                    raw_weight2_images=int((raw == 2).sum()), raw_weights_sha256=tensor_sha(raw),
                    normalized_weights_sha256=tensor_sha(normalized), indices=json.dumps(indices.tolist()),
                    indices_sha256=array_sha(indices), view_seeds_sha256=array_sha(seeds),
                    native_lr=optimizer.param_groups[0]["lr"], head_lr=optimizer.param_groups[1]["lr"], **scalars)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record)); writer.writeheader()
                writer.writerow(record)
                if step % 10 == 0 or step == len(loader):
                    stream.flush()
                    print(f"{arm} epoch={epoch}/20 step={step}/75 loss={scalars['loss']:.6f} weight2={record['raw_weight2_images']} native_grad={norms['concept_context_generators']:.6g}", flush=True)
                del images, teacher_logits, p, z, logits, loss, normalized
            require(batches == 75 and total_steps == epoch * 75 and np.all(seen == 1) and np.all(exposure == epoch)
                    and l_seen == 600, "unequal/incomplete real TRAIN exposure")
            np.testing.assert_array_equal(weighted_counts, expected_selected)
            verify_state(model, original, frozen_only=True); verify_state(teacher, original)
            receipt = dict(epoch=epoch, sample_and_seed_sha256=digest.hexdigest(), first_batch_tensor_sha256=first_views,
                physical_images=4796, view_images=9592, concept_L_images=600, primary_BCE_images=600,
                secondary_BCE_images=0, optimizer_steps=75, classes_seen=200)
            if expected_receipts is not None:
                require(receipt == expected_receipts[epoch - 1], "arms received different data/views/budgets")
            receipts.append(receipt)
            for y in range(200):
                cls = labels == y
                selected = cls & (raw_plan == 2)
                class_weight_rows.append(dict(arm=arm, epoch=epoch, class_id=y, images=int(cls.sum()),
                    raw_weight2_images=int(weighted_counts[y]), raw_weight2_coverage=float(selected.sum() / cls.sum()),
                    normalized_weight_sum=float(norm_sum[cls].sum()), normalized_weight_mean=float(norm_sum[cls].mean()),
                    selected_normalized_weight_mean=float(norm_sum[selected].mean()) if selected.any() else None))
            torch.cuda.synchronize()
            curve = dict(arm=arm, epoch=epoch, optimizer_steps=total_steps, physical_images=4796, augmented_views=9592,
                actual_upweighted_images=int(weighted_counts.sum()), elapsed_seconds=time.perf_counter() - start_epoch,
                peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)), peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)),
                **{key: value / len(labels) for key, value in losses.items()})
            curves.append(curve)
            json_new(directory / f"epoch{epoch:02d}_receipt.json", dict(data=receipt, metrics=curve,
                actual_per_class_upweighted_counts=weighted_counts.tolist(), teacher_bitwise_unchanged=True,
                backbone_BN_and_unused_modules_bitwise_unchanged=True, native_gradients_nonzero=True, VAL_accessed=False))
            print(f"{arm} EPOCH_COMPLETE {epoch}/20 steps={total_steps} seconds={curve['elapsed_seconds']:.1f}; VAL unopened", flush=True)
    torch.cuda.synchronize()
    training_seconds = time.perf_counter() - start_loop
    require(total_steps == 1500 and np.all(exposure == 20), "final optimizer/exposure budget mismatch")
    adam_steps = [int(optimizer.state[p]["step"].item()) for _, p in named]
    require(len(optimizer.state) == len(named) and set(adam_steps) == {1500}, "Adam per-parameter updates differ")
    verify_state(model, original, frozen_only=True); verify_state(teacher, original)
    changed = {prefix: sum(not torch.equal(value.detach().cpu(), original[name]) for name, value in model.state_dict().items()
                           if name.startswith(prefix)) for prefix in TRAINABLE_PREFIXES}
    require(all(value > 0 for value in changed.values()), "native trainable group did not update")
    csv_new(directory / "epoch_curves.csv", curves)
    csv_new(directory / "TRAIN_actual_200_class_weight_exposures.csv", class_weight_rows)
    npz_new(directory / "image_exposure_counts.npz", counts=exposure, raw_weights=raw_plan,
        normalized_weight_sum=normalized_exposure, labels=labels)
    torch_new(directory / "model_epoch20.pt", dict(state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        protocol=config["protocol"], seed=seed, arm=arm, epoch=20, global_step=1500,
        initial_checkpoint_sha256=source["checkpoint_sha256"], frozen_train_weights_sha256=plan_hash, trainable_scope=scope))
    budget = dict(arm=arm, initial_state_sha256=initial_hash, trainable_count=sum(p.numel() for _, p in named),
        scope_sha256=hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest(),
        epochs=20, optimizer_steps=1500, physical_image_exposures=int(exposure.sum()), augmented_view_exposures=int(exposure.sum()) * 2,
        legal_L_BCE_exposures=12000, actual_weight2_exposures=int((raw_plan == 2).sum()) * 20,
        actual_weight2_counts_per_epoch=expected_selected.tolist(), min_native_gradient=min_grad,
        Adam_min_steps=min(adam_steps), Adam_max_steps=max(adam_steps), changed_native_state_tensors=changed,
        teacher_bitwise_unchanged=True, frozen_backbone_and_BN_bitwise_unchanged=True, nonfinite_steps=0,
        training_loop_seconds=training_seconds, total_arm_seconds=time.perf_counter() - start_arm,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)), peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)),
        normalization_audit_max_observed_error=max_normalization_error,
        data_receipts=receipts)
    json_new(directory / "training_audit.json", budget)
    del optimizer, model, all_weights, named
    torch.cuda.empty_cache()
    return budget


def execute(seed, output):
    import numpy as np
    import torch
    import torchvision
    from .data import load_protocol, load_train, cache_train_teacher
    from .native import restore_clean, assert_frozen_modes
    from .weights import build_weight_plan
    config, source = load_protocol(seed)
    json_new(output / "static_checks.json", static_checks())
    guard = AccessGuard(config, source, output)
    json_new(output / "normalization_audit_policy.json", dict(version="fp32-cross-device-audit-repair-v1",
        reference="CPU float64 raw weights divided by float64 batch mean", rtol=4 * float(np.finfo(np.float32).eps), atol=0,
        raw_weights_checked_exactly=True, actual_CE_weights_modified=False, audit_before_Adam_step=True,
        loss_and_hyperparameters_changed=False, restart_policy="all three arms independently restart from clean StageA; no partial optimizer resume"))
    require(torch.cuda.is_available(), "CUDA required; no CPU training fallback")
    device = torch.device("cuda:0")
    configure_numeric(seed)
    started = time.perf_counter()
    sources = source_hashes()
    for name in sources:
        target = output / "sources" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    json_new(output / "resolved_protocol.json", dict(config=config, seed=seed, source=source,
        task_CE="mean_i(normalized_weight_i * (CE_primary_i + CE_secondary_i)/2)",
        normalized_weight="raw_weight / batch_mean(raw_weight)",
        unchanged_terms="0.05 * same_view_TeacherKL + 0.1 * primary_legal_L_BCE",
        only_arm_difference="fixed task CE sample weights", historical_trained_weights_loaded=False))
    json_new(output / "environment.json", dict(python=sys.version, torch=torch.__version__, torchvision=torchvision.__version__,
        numpy=np.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), GPU=torch.cuda.get_device_name(device),
        cudnn_benchmark=False, cudnn_deterministic=False, matmul_tf32=False, cudnn_tf32=True, AMP=False,
        executable=sys.executable, CPU_threads=4))
    rows, labels, permission, concepts, names = load_train(config, source, seed, guard)
    json_new(output / "train_manifest.json", dict(rows=rows, class_names=names,
        authorized_L_global_indices=np.flatnonzero(permission).tolist(), concept_U_GT_not_extracted=True))
    teacher, original = restore_clean(config, source, seed, device)
    initial_hash = state_sha(original)
    assert_frozen_modes(teacher, teacher=True)
    positive = concepts[permission].astype(np.float64).sum(0)
    require((positive > 0).all(), "invalid original legal-L concept support")
    np.testing.assert_allclose(original["loss_concept_labeled.weight"].numpy(), 600 / positive - 1, atol=1e-6, rtol=1e-6)
    plan_started = time.perf_counter()
    cache = cache_train_teacher(teacher, rows, config, output, device)
    verify_state(teacher, original)
    plan, mechanism = build_weight_plan(rows, labels, permission, concepts, cache, config, seed, output)
    del cache
    plan_hash = sha(output / "frozen_train_weights.npz")
    cache_hash = sha(output / "teacher_train_native.npz")
    plan_seconds = time.perf_counter() - plan_started
    json_new(output / "preparation_audit.json", dict(status="PASS", strict_state_tensors=len(original),
        original_clean_teacher_state_sha256=initial_hash, frozen_train_weights_sha256=plan_hash,
        teacher_train_native_sha256=cache_hash, teacher_parameters_and_BN_bitwise_unchanged=True,
        TRAIN_concept_U_GT_consumed=0, VAL_accessed=False, TEST_accessed=False,
        teacher_and_weight_plan_seconds=plan_seconds, mechanism_status=mechanism["status"],
        checkpoint_sha256=source["checkpoint_sha256"], clean_provenance_sha256=sha(ROOT / source["provenance"])))
    print(f"FIXED_WEIGHTS_READY selected={mechanism['selected_images']} CW_RW_different={mechanism['CW_RW_different_image_assignments']}; no tuning", flush=True)
    budgets = []
    for arm in config["arms"]:
        budgets.append(train_arm(arm, config, source, seed, teacher, original, rows, labels, permission, concepts,
            plan, output, device, plan_hash, cache_hash, initial_hash,
            expected_receipts=None if not budgets else budgets[0]["data_receipts"]))
    for key in ("initial_state_sha256", "trainable_count", "scope_sha256", "epochs", "optimizer_steps",
                "physical_image_exposures", "augmented_view_exposures", "legal_L_BCE_exposures", "data_receipts"):
        require(all(b[key] == budgets[0][key] for b in budgets), "three-arm matching failed: " + key)
    require(budgets[1]["actual_weight2_counts_per_epoch"] == budgets[2]["actual_weight2_counts_per_epoch"]
            and budgets[1]["actual_weight2_exposures"] == budgets[2]["actual_weight2_exposures"], "CW/RW class/count training budget differs")
    require(sha(output / "frozen_train_weights.npz") == plan_hash
            and sha(output / "teacher_train_native.npz") == cache_hash, "frozen weights/Teacher cache changed")
    verify_state(teacher, original)
    json_new(output / "matched_training_budgets.json", dict(status="PASS", arms=budgets,
        sample_views_initialization_scope_optimizer_budget_equal=True, CW_RW_per_class_upweights_equal=True,
        only_difference="task_CE_sample_weights", all_epoch20_checkpoints_written_before_any_VAL_access=True))
    guard.phase = "EVALUATION_ONLY"
    from .evaluation import evaluate_all, write_brief
    result = evaluate_all(config, source, seed, teacher, original, rows, names, output, device, guard)
    require(source_hashes() == sources, "source/config changed during execution")
    for path, expected in ((config["train"], config["train_sha256"]), (config["val"], config["val_sha256"]),
                           (source["checkpoint"], source["checkpoint_sha256"])):
        require(sha(ROOT / path) == expected, "original input changed: " + path)
    verify_state(teacher, original); guard.clean()
    result.update(protocol=config["protocol"], seed=seed, total_experiment_seconds=time.perf_counter() - started,
        teacher_and_plan_seconds=plan_seconds, weight_mechanism=mechanism,
        training_budgets=[{k: v for k, v in b.items() if k != "data_receipts"} for b in budgets],
        source_sha256=sources, access_violations=dict(guard.events), TEST_accessed=False,
        teacher_backbone_and_BN_frozen=True, no_contrastive_mechanism=True, numerical_nonfinite_steps=0,
        fixed_epoch20_only=True, no_hyperparameter_search_or_auto_retry=True,
        normalization_audit_version="fp32-cross-device-audit-repair-v1", run_directory=str(output.relative_to(ROOT)),
        failure_policy="If CW has no clear advantage over F0 and RW, report method unsupported; no tuning or new modules")
    json_new(output / "results_summary.json", result)
    write_brief(output, result)
    artifacts = {str(path.relative_to(output)): sha(path) for path in output.rglob("*") if path.is_file()
                 and ".cache" not in path.relative_to(output).parts and path.name != "execution.log"}
    json_new(output / "artifact_sha256.json", artifacts)
    print(f"CCRW_COMPLETE seed={seed} verdict={result['verdict']} seconds={result['total_experiment_seconds']:.1f}", flush=True)


def archive_report(output, seed):
    target = output / f"ConceptConsistent_Reweight_CUB_seed{seed}_fixed_results.zip"
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output.rglob("*")):
            if path.is_file() and path != target and ".cache" not in path.relative_to(output).parts and path.name != "model_epoch20.pt":
                archive.write(path, path.relative_to(output).as_posix())
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="requires a registered independent clean StageA seed")
    parser.add_argument("--static-only", action="store_true", help="user-run file-only gates; no model/data inference")
    parser.add_argument("--run-tag", help="output directory suffix only; never changes the fixed protocol or resumes training")
    args = parser.parse_args()
    require(args.seed >= 0, "seed must be nonnegative")
    if args.run_tag is not None:
        require(0 < len(args.run_tag) <= 64 and all(ch.isascii() and (ch.isalnum() or ch in "_-") for ch in args.run_tag),
                "run-tag may contain only ASCII letters/digits/underscore/hyphen")
    if args.static_only:
        print(json.dumps(static_checks(), ensure_ascii=False, indent=2))
        return
    folder = f"seed{args.seed}" + ("_" + args.run_tag if args.run_tag is not None else "")
    output = PACKAGE / "runs" / folder
    output.mkdir(parents=True, exist_ok=False)
    for name, subdir in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"),
                         ("XDG_CACHE_HOME", "xdg"), ("TORCHINDUCTOR_CACHE_DIR", "inductor")):
        cache = output / ".cache" / subdir
        cache.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(cache)
    previous_out, previous_error = sys.stdout, sys.stderr
    failed = False
    with (output / "execution.log").open("x", encoding="utf-8", buffering=1) as log:
        sys.stdout, sys.stderr = Tee(previous_out, log), Tee(previous_error, log)
        try:
            print(f"CCRW_START seed={args.seed} output={output}; F0/RW/CW only", flush=True)
            execute(args.seed, output)
        except BaseException as error:
            failed = True
            traceback.print_exc()
            json_new(output / "failure.json", dict(status="STOPPED", seed=args.seed, error=repr(error),
                traceback=traceback.format_exc(), no_auto_retry=True, no_tuning=True,
                method_not_supported_if_degenerate="METHOD_NOT_SUPPORTED" in str(error)))
        finally:
            sys.stdout.flush(); sys.stderr.flush()
            result_file = archive_report(output, args.seed)
            print("RETURN_FILE", result_file, flush=True)
            sys.stdout, sys.stderr = previous_out, previous_error
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

