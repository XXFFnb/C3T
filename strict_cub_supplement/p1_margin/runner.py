"""Owner-run P1 Top-3 margin controls with an exact-history reuse gate."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import random
import time
import traceback
from pathlib import Path

import numpy as np

from .objectives import margin_losses


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parents[1]
MULTI_RUN = ROOT / "multi_competitor_c3t/runs/stagea0_ft0123"
PROTOCOL = "cvpr27-p1-margin-controls-v1"
SEEDS = (0, 1, 2, 3)
NEW_ARMS = ("Margin-Native", "Margin-Detached")
ALL_ARMS = ("B", "C", "C3T-Top3", *NEW_ARMS)
EXTRA_WEIGHT = 0.1
UPDATES = 1500


def require(condition, message):
    if not bool(condition):
        raise RuntimeError("P1 STOP: " + message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path, rows, fields=None):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def output_directory(run_tag):
    require(run_tag and all(ch.isascii() and (ch.isalnum() or ch in "_-") for ch in run_tag),
            "run tag must contain only ASCII letters, digits, underscore or hyphen")
    output = PACKAGE / "P1/runs" / run_tag
    output.mkdir(parents=True, exist_ok=True)
    for variable, name in (("TORCH_HOME", "torch"), ("MPLCONFIGDIR", "matplotlib"),
                           ("XDG_CACHE_HOME", "xdg"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                           ("TMPDIR", "tmp")):
        cache = output / ".cache" / name
        cache.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(cache)
    return output


def initialize_run(output, p, c, source):
    dependencies = [
        "strict_cub_supplement/p1_margin/objectives.py",
        "strict_cub_supplement/p1_margin/runner.py",
        "multi_competitor_c3t/method.py", "multi_competitor_c3t/objective.py",
        "multi_competitor_c3t/train.py", "multi_competitor_c3t/protocol.json",
        "c3t_finetune_seeds/method.py", "c3t_finetune_seeds/train.py",
        "c3t_finetune_seeds/protocol.json", "bp1_finetune_seeds/protocol.json",
        "dino_sscbe/method.py", "dino_sscbe/train.py", "dino_sscbe/protocol.json",
        "concept_consistent_reweight/native.py", "concept_consistent_reweight/data.py",
        "concept_consistent_reweight/run.py",
    ]
    sources = {name: sha(ROOT / name) for name in dependencies}
    record = dict(protocol=PROTOCOL, sources_sha256=sources,
        history_source="verified B/C/C3T-Top3 epoch-20 runs; Margin arms are new",
        StageA_checkpoint_sha256=source["checkpoint_sha256"],
        fixed_protocol=dict(seeds=list(SEEDS), arms=list(ALL_ARMS), top_k=3,
            coefficient=EXTRA_WEIGHT, epochs=20, updates=UPDATES,
            no_VAL_selection=True, TEST_opened=False))
    path = output / "RUN.json"
    if path.exists():
        old = read_json(path)
        require(old == record, "registered P1 source/protocol changed; preserve this run and use a new tag")
        return old
    require(all(item.name == ".cache" for item in output.iterdir()),
            "unregistered partial P1 output; preserve it and use a new run tag")
    write_json(path, record)
    return record


def history_paths(repeat, multi_protocol, seed):
    if seed == 0:
        b_directory = ROOT / repeat["original_B_run"] / "B"
        c_directory = ROOT / repeat["historical_C3T_run"] / "C"
    else:
        b_directory = ROOT / repeat["B_seeds"][str(seed)]["directory"] / "B"
        c_directory = ROOT / "c3t_finetune_seeds/runs/stagea0_ft123" / f"finetune_seed{seed}" / "C"
    m_directory = MULTI_RUN / f"finetune_seed{seed}" / "M"
    return {"B": b_directory, "C": c_directory, "C3T-Top3": m_directory}


def verify_history(output, repeat, multi_protocol, inputs):
    """Reuse only the fixed historical B/C/M endpoints after full protocol receipt matching."""
    def comparable_value(record, key):
        if key == "cache_sha256":
            return record.get("cache_sha256") or record.get("cache_audit", {}).get("CLS_sha256")
        return record[key]

    metric_files = {
        "B": ROOT / "c3t_finetune_seeds/runs/stagea0_ft123/evaluation/metrics.csv",
        "C": ROOT / "c3t_finetune_seeds/runs/stagea0_ft123/evaluation/metrics.csv",
        "C3T-Top3": MULTI_RUN / "summary/VAL_metrics.csv",
    }
    metric_rows = {}
    for arm, path in metric_files.items():
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                seed = int(row.get("finetune_seed", row.get("seed", -1)))
                stored_arm = row.get("arm", row.get("model", ""))
                wanted = {"B": "B", "C": "C", "C3T-Top3": "M"}[arm]
                if stored_arm == wanted:
                    metric_rows[(arm, seed)] = row

    references = []
    for seed in SEEDS:
        schedule, schedule_audit, baseline = inputs[seed]
        require(baseline["status"] == "COMPLETE" and baseline["epoch"] == 20
                and baseline["optimizer_updates"] == UPDATES,
                f"historical B endpoint incomplete for FT{seed}")
        paths = history_paths(repeat, multi_protocol, seed)
        records = {}
        for arm, directory in paths.items():
            audit_path = directory / "training_audit.json"
            checkpoint = directory / "model_epoch20.pt"
            require(audit_path.is_file() and checkpoint.is_file(),
                    f"missing historical {arm}/FT{seed} endpoint")
            audit = read_json(audit_path)
            require(audit["status"] == "COMPLETE" and audit["epoch"] == 20
                    and audit["optimizer_updates"] == UPDATES
                    and audit["initial_checkpoint_sha256"] == multi_protocol["initialization"]["checkpoint_sha256"]
                    and audit["TRAIN_U_concept_GT_used"] == 0
                    and sha(checkpoint) == audit["checkpoint_sha256"],
                    f"historical {arm}/FT{seed} checkpoint/protocol mismatch")
            for key in ("initial_state_sha256", "adapter_initial_sha256", "native_scope_sha256",
                        "scope_sha256", "trainable_count", "adapter_trainable_count", "cache_sha256",
                        "schedule_sha256", "data_receipts", "legal_L_BCE_exposures"):
                require(comparable_value(audit, key) == comparable_value(baseline, key),
                        f"historical {arm}/FT{seed} differs from B on {key}")
            records[arm] = audit
            metric = metric_rows.get((arm, seed))
            require(metric is not None and int(metric["epoch"]) == 20
                    and int(metric["optimizer_updates"]) == UPDATES,
                    f"historical fixed VAL metric missing for {arm}/FT{seed}")
            references.append(dict(arm=arm, seed=seed, epoch=20, updates=UPDATES,
                checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=sha(checkpoint),
                training_audit_sha256=sha(audit_path), batch_receipts_sha256=sha(directory / "batch_receipts.csv"),
                schedule_sha256=audit["schedule_sha256"], cache_sha256=comparable_value(audit, "cache_sha256"),
                val_metrics={key: metric[key] for key in ("Overall", "Macro_F1", "Balanced", "Worst")},
                class_level_concept_accuracy=metric["ClassLevel_concept_accuracy"],
                class_level_concept_macro_f1=metric["ClassLevel_concept_macro_F1"],
                reused_read_only=True, historical_VAL_already_opened=True))
        for arm in ("C", "C3T-Top3"):
            require(records[arm]["data_receipts"] == records["B"]["data_receipts"],
                    f"{arm}/FT{seed} did not receive B's exact TRAIN samples/views")
        np.testing.assert_array_equal(np.sort(schedule[0]), np.arange(4796))

    write_json(output / "HISTORY_REUSE_AUDIT.json", dict(status="PASS_EXACT_MATCH",
        stagea_seed=0, independent_StageA_runs=1, endpoint_count=12,
        compared_fields=["StageA0 hash", "initial model and adapter", "trainable scope", "DINO cache",
            "all 1500 batch receipts", "optimizer budget", "epoch-20 checkpoint hash", "VAL transform/metrics"],
        all_three_historical_arms_match_same_seed_B=True, endpoints=references,
        historical_VAL_previously_opened=True, TEST_opened=False))
    write_csv(output / "REUSED_BASE_ARMS.csv", references)
    return references


def fixed_batch_support(output, c, source, repeat, p, device):
    """TRAIN-only zero-update support and route check before any new P1 optimizer step."""
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import TrainViews, training_loader
    from concept_consistent_reweight.native import restore_clean, native_forward
    from multi_competitor_c3t.method import make_student, flip_mask
    from multi_competitor_c3t.objective import evidence, route_gate

    guard = __import__("multi_competitor_c3t.method", fromlist=["Guard"]).Guard(c, source, output, repeat, p)
    rows, labels, legal, targets, names, attribute, metadata, cache, cache_audit, inputs = \
        __import__("multi_competitor_c3t.method", fromlist=["data_bundle"]).data_bundle(
            output, c, source, repeat, p, guard)
    teacher, original = restore_clean(c, source, 0, device)
    model, _ = make_student(c, source, "B", device)
    schedule, _, _ = inputs[0]
    dataset = TrainViews(rows, labels, legal, targets, c, 0)
    attr = {key: torch.from_numpy(value).to(device) for key, value in attribute.items()}
    named = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    total_triples = 0
    rank_counts = np.zeros(3, dtype=np.int64)
    route = None
    margins_checked = False
    from concept_consistent_reweight.native import base_objective
    for batch in training_loader(dataset, schedule[0], 1, c):
        indices = batch["index"].numpy()
        n = len(indices)
        flips = flip_mask(batch, c)
        index_device = torch.as_tensor(indices, dtype=torch.long, device=device)
        dino_primary = torch.from_numpy(cache["primary"]).to(device)
        dino_flipped = torch.from_numpy(cache["flipped"]).to(device)
        dino_views = torch.cat((dino_primary[index_device], torch.where(
            flips.to(device)[:, None], dino_flipped[index_device], dino_primary[index_device])), 0)
        images = torch.cat((batch["primary"], batch["secondary"]), 0).to(device)
        y = batch["y"].to(device)
        permission = batch["L"].to(device)
        concept = batch["c"].to(device)
        output_values = model(images, dino_views)
        bundle = evidence(model, output_values, y, concept, permission, attr, k=3)
        total_triples += int(bundle["count"])
        rank_counts += bundle["mask"].sum((0, 2)).detach().cpu().numpy()
        if margins_checked or bundle["count"] == 0:
            continue
        with torch.no_grad():
            _, _, teacher_logits = native_forward(teacher, images)
        base, _, _ = base_objective(output_values["p"], output_values["logits"], teacher_logits,
            y, concept, permission, torch.ones(n, device=device), c)
        route = route_gate(model, output_values, y, bundle, named, "M")
        margin_bundle = dict(bundle, mask=bundle["mask"].transpose(1, 2))
        losses = margin_losses(model, output_values, y, margin_bundle)
        torch.testing.assert_close(losses["Margin-Native"], losses["Margin-Detached"], atol=1e-7, rtol=1e-6)
        for arm in NEW_ARMS:
            grads = torch.autograd.grad(losses[arm], [value for _, value in named],
                                        retain_graph=True, allow_unused=True)
            require(all(g is None or torch.isfinite(g).all() for g in grads),
                    f"nonfinite {arm} zero-update gradient")
            if arm == "Margin-Detached":
                require(all(gradient is None for (name, _), gradient in zip(named, grads)
                            if name.startswith(("core.c2y_model.", "core.concept_prob_generators."))),
                        "Margin-Detached leaked direct gradients to head/probability generators")
                require(any(gradient is not None and bool((gradient != 0).any())
                            for (name, _), gradient in zip(named, grads)
                            if name.startswith("core.concept_context_generators.")),
                        "Margin-Detached did not reach supported concept Context")
            else:
                require(any(gradient is not None and bool((gradient != 0).any())
                            for (name, _), gradient in zip(named, grads)
                            if name.startswith(("core.c2y_model.", "core.concept_prob_generators."))),
                        "Margin-Native did not reach ordinary native classification paths")
        margins_checked = True
    require(total_triples > 0 and margins_checked,
            "fixed Top-3 C3T support is zero across the complete original TRAIN schedule")
    require(all(parameter.grad is None for parameter in model.parameters()),
            "zero-update VJP check accumulated parameter .grad")
    from concept_consistent_reweight.audit import state_sha
    result = dict(status="PASS_TRAIN_ONLY_ZERO_UPDATES", protocol=PROTOCOL,
        valid_top3_triples=total_triples, valid_triples_by_rank=rank_counts.tolist(), C3T_route=route,
        margin_forward_values_equal=True, native_and_detached_gradient_paths_checked=True,
        optimizer_updates=0, initial_state_sha256=state_sha(model.core.state_dict()),
        VAL_opened=False, TEST_opened=False)
    write_json(output / "TECHNICAL_CHECK_COMPLETE.json", result)
    guard.clean()
    del teacher, model
    torch.cuda.empty_cache()
    return result


def capture_rng(device):
    import torch
    state = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def parameter_gradient_audit(losses, named, bundle, base):
    import math
    import torch

    parameters = [parameter for _, parameter in named]
    c3t_gradients = torch.autograd.grad(bundle["M"], parameters, retain_graph=True, allow_unused=True)
    base_gradients = torch.autograd.grad(base, parameters, retain_graph=True, allow_unused=True)
    result = {}
    for arm in NEW_ARMS:
        gradients = torch.autograd.grad(losses[arm], parameters, retain_graph=True, allow_unused=True)
        groups = {name: dict(norm=0.0, tensors=0, elements=0) for name in
                  ("context", "probability", "head", "adapter")}
        cosine_c3t_dot = cosine_c3t_left = cosine_c3t_right = 0.0
        cosine_base_dot = cosine_base_left = cosine_base_right = 0.0
        for (parameter_name, _parameter), gradient, c3t_gradient, base_gradient in zip(
                named, gradients, c3t_gradients, base_gradients):
            group = ("context" if parameter_name.startswith("core.concept_context_generators.") else
                     "probability" if parameter_name.startswith("core.concept_prob_generators.") else
                     "head" if parameter_name.startswith("core.c2y_model.") else "adapter")
            if gradient is not None:
                require(torch.isfinite(gradient).all(), "nonfinite auxiliary gradient")
                groups[group]["norm"] += float(gradient.detach().double().square().sum())
                groups[group]["tensors"] += int(bool((gradient != 0).any()))
                groups[group]["elements"] += int((gradient != 0).sum())
            if gradient is not None:
                left = gradient.detach().double()
                cosine_c3t_left += float(left.square().sum())
                cosine_base_left += float(left.square().sum())
            if c3t_gradient is not None:
                right = c3t_gradient.detach().double()
                cosine_c3t_right += float(right.square().sum())
                if gradient is not None:
                    cosine_c3t_dot += float((gradient.detach().double() * right).sum())
            if base_gradient is not None:
                base_value = base_gradient.detach().double()
                cosine_base_right += float(base_value.square().sum())
                if gradient is not None:
                    cosine_base_dot += float((gradient.detach().double() * base_value).sum())
        group_norms = {name: math.sqrt(value["norm"]) for name, value in groups.items()}
        c3t_denominator = math.sqrt(cosine_c3t_left * cosine_c3t_right)
        base_denominator = math.sqrt(cosine_base_left * cosine_base_right)
        total_norm = math.sqrt(sum(value["norm"] for value in groups.values()))
        result[arm] = dict(total_norm=math.sqrt(sum(value["norm"] for value in groups.values())),
            parameter_group_norms=group_norms,
            coefficient_scaled_total_norm=EXTRA_WEIGHT * total_norm,
            coefficient_scaled_parameter_group_norms={
                name: EXTRA_WEIGHT * value for name, value in group_norms.items()},
            active_parameter_tensors={name: value["tensors"] for name, value in groups.items()},
            nonzero_gradient_elements={name: value["elements"] for name, value in groups.items()},
            cosine_to_same_state_C3T=cosine_c3t_dot / c3t_denominator if c3t_denominator else None,
            cosine_to_same_state_base=cosine_base_dot / base_denominator if base_denominator else None,
            coefficient=EXTRA_WEIGHT, coefficient_is_not_gradient_scale_matching=True,
            supported_triples=int(bundle["mask"].sum()),
            supported_image_concept_slots=int(bundle["mask"].any(1).sum()),
            active_concept_context_slots=int(bundle["mask"].any((0, 1)).sum()))
    return result


def train_margin_arm(output, seed, arm, c, source, repeat, p, data, device):
    import torch
    from concept_consistent_reweight.audit import state_sha
    from concept_consistent_reweight.data import TrainViews, training_loader, view_seed
    from concept_consistent_reweight.audit import array_sha, tensor_sha
    from concept_consistent_reweight.native import native_forward, base_objective
    from concept_consistent_reweight.run import configure_numeric
    from multi_competitor_c3t.method import make_student, flip_mask
    from multi_competitor_c3t.objective import evidence
    from .objectives import margin_losses

    rows, labels, legal, targets, attribute, cache, inputs = data
    schedule, schedule_audit, baseline = inputs[seed]
    directory = output / f"finetune_seed{seed}" / arm
    directory.mkdir(parents=True, exist_ok=True)
    complete_path = directory / "training_audit.json"
    endpoint = directory / "model_epoch20.pt"
    if complete_path.exists():
        audit = read_json(complete_path)
        require(audit["status"] == "COMPLETE" and audit["updates"] == UPDATES
                and sha(endpoint) == audit["checkpoint_sha256"], "completed P1 margin endpoint changed")
        return audit

    configure_numeric(seed)
    model, original = make_student(c, source, "B", device)
    teacher, teacher_state = __import__("concept_consistent_reweight.native", fromlist=["restore_clean"]).restore_clean(
        c, source, 0, device)
    require(state_sha(original) == state_sha(teacher_state), "margin model and teacher StageA0 differ")
    named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam([
        dict(params=[value for name, value in named if name.startswith("core.")
                    and not name.startswith("core.c2y_model.")], lr=c["native_lr"]),
        dict(params=[value for name, value in named if name.startswith("core.c2y_model.")], lr=c["head_lr"]),
        dict(params=list(model.adapter.parameters()), lr=c["adapter_lr"])],
        betas=tuple(c["betas"]), eps=c["eps"], weight_decay=c["weight_decay"])
    dataset = TrainViews(rows, labels, legal, targets, c, seed)
    dino_primary = torch.from_numpy(cache["primary"]).to(device)
    dino_flipped = torch.from_numpy(cache["flipped"]).to(device)
    attr = {key: torch.from_numpy(value).to(device) for key, value in attribute.items()}
    input_identity = dict(protocol=PROTOCOL, seed=seed, arm=arm,
        StageA_checkpoint_sha256=source["checkpoint_sha256"],
        baseline_schedule_sha256=schedule_audit["sha256"],
        DINO_cache_sha256=read_json(output / "TRAIN_INPUTS.json")["cache_sha256"],
        class_attribute_sha256=read_json(output / "TRAIN_INPUTS.json")["attributes_sha256"],
        coefficient=EXTRA_WEIGHT, epochs=20, updates=UPDATES)
    identity_path = directory / "INPUT_IDENTITY.json"
    if identity_path.exists():
        require(read_json(identity_path) == input_identity, "P1 margin endpoint input identity changed")
    else:
        write_json(identity_path, input_identity)

    latest = directory / "checkpoint_latest.pt"
    initial_hash = state_sha(model.state_dict())
    start_epoch, updates = 1, 0
    receipts, curves, gradients, exposure = [], [], [], np.zeros(4796, dtype=np.int64)
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        require(saved["input_identity"] == input_identity and saved["initial_hash"] == initial_hash
                and saved["updates"] == (saved["epoch"] - 1) * 75,
                "P1 margin recovery cursor/source mismatch")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch, updates = saved["epoch"], saved["updates"]
        receipts, curves, gradients, exposure = (saved["receipts"], saved["curves"],
            saved["gradients"], saved["exposure"])
        restore_rng(saved["rng"])

    reference_dir = history_paths(repeat, p, seed)["B"]
    with (reference_dir / "batch_receipts.csv").open(newline="", encoding="utf-8") as stream:
        reference_rows = list(csv.DictReader(stream))
    require(len(reference_rows) == UPDATES, f"B reference has incomplete batch receipts for FT{seed}")

    for epoch in range(start_epoch, 21):
        loader = training_loader(dataset, schedule[epoch - 1], epoch, c)
        epoch_receipts, epoch_losses, epoch_masks = [], [], 0
        for step, batch in enumerate(loader, 1):
            indices = batch["index"].numpy()
            n = len(indices)
            np.testing.assert_array_equal(indices, schedule[epoch - 1][(step - 1) * 64:(step - 1) * 64 + n])
            seeds = batch["view_seeds"].numpy()
            expected = np.asarray([[view_seed(seed, epoch, int(index), view, c)
                                    for view in (0, 1)] for index in indices], dtype=np.int64)
            np.testing.assert_array_equal(seeds, expected)
            if step == 1:
                require(sha(ROOT / repeat["original_B_run"] / "TRAIN_schedule.npz")
                        == repeat["seed0_reference_B"]["schedule_sha256"] if seed == 0 else True,
                        "seed-0 fixed B schedule changed")
            flips = flip_mask(batch, c)
            index_device = torch.as_tensor(indices, dtype=torch.long, device=device)
            flip_device = flips.to(device)
            dino_views = torch.cat((dino_primary[index_device],
                torch.where(flip_device[:, None], dino_flipped[index_device], dino_primary[index_device])), 0)
            images = torch.cat((batch["primary"], batch["secondary"]), 0).to(device)
            y, permission, concept = batch["y"].to(device), batch["L"].to(device), batch["c"].to(device)
            require(torch.isnan(concept[~permission]).all(), "P1 TRAIN-U concept values entered the objective")
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                _, _, teacher_logits = native_forward(teacher, images)
            outputs = model(images, dino_views)
            reference = reference_rows[(epoch - 1) * 75 + step - 1]
            matched = {
                "epoch": str(epoch), "step": str(step), "global_step": str(updates + 1),
                "images": str(n), "L_images": str(int(permission.sum())),
                "indices_sha256": array_sha(indices),
                "view_seeds_sha256": array_sha(seeds),
                "primary_pixels_sha256": tensor_sha(batch["primary"]),
                "secondary_pixels_sha256": tensor_sha(batch["secondary"]),
                "flip_mask_sha256": tensor_sha(flips),
                "DINO_actual_two_view_features_sha256": tensor_sha(dino_views),
            }
            for key, value in matched.items():
                require(reference[key] == value,
                        f"P1 {arm}/FT{seed} TRAIN stream differs from B at epoch{epoch}/step{step}: {key}")
            base, _, _ = base_objective(outputs["p"], outputs["logits"], teacher_logits,
                y, concept, permission, torch.ones(n, device=device), c)
            support = evidence(model, outputs, y, concept, permission, attr, k=3)
            margin_support = dict(support, mask=support["mask"].transpose(1, 2))
            losses = margin_losses(model, outputs, y, margin_support)
            c3t = support["M"]
            auxiliary = losses[arm]
            if step == 1:
                gradients.append(dict(epoch=epoch, step=step,
                    **parameter_gradient_audit(losses, named, support, base)))
            total = base + EXTRA_WEIGHT * auxiliary
            require(torch.isfinite(total), "nonfinite P1 margin objective")
            total.backward()
            for name, parameter in named:
                require(parameter.grad is None or torch.isfinite(parameter.grad).all(),
                        "nonfinite P1 optimizer gradient " + name)
            optimizer.step()
            updates += 1
            exposure[indices] += 1
            active = support["mask"]
            epoch_masks += int(active.sum())
            epoch_losses.append(float(total.detach()))
            digest = hashlib.sha256(indices.tobytes() + seeds.tobytes()).hexdigest()
            epoch_receipts.append(dict(seed=seed, arm=arm, epoch=epoch, step=step,
                global_step=updates, images=n, legal_L=int(permission.sum()),
                valid_C3T_triples=int(active.sum()), rank1=int(active[:, 0].sum()),
                rank2=int(active[:, 1].sum()), rank3=int(active[:, 2].sum()),
                indices_view_seeds_sha256=digest,
                primary_pixels_sha256=hashlib.sha256(batch["primary"].contiguous().numpy().tobytes()).hexdigest(),
                secondary_pixels_sha256=hashlib.sha256(batch["secondary"].contiguous().numpy().tobytes()).hexdigest(),
                base_loss=float(base.detach()), C3T_diagnostic_loss=float(c3t.detach()),
                auxiliary_margin_loss=float(auxiliary.detach()), coefficient=EXTRA_WEIGHT,
                total_loss=float(total.detach())))
        require(len(loader) == 75 and updates == epoch * 75 and np.all(exposure == epoch),
                "P1 fixed training schedule/exposure mismatch")
        receipts.extend(epoch_receipts)
        curves.append(dict(seed=seed, arm=arm, epoch=epoch, updates=updates,
            supported_top3_triples=epoch_masks, mean_total_loss=float(np.mean(epoch_losses))))
        torch.save(dict(input_identity=input_identity, initial_hash=initial_hash,
            model={key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
            optimizer=optimizer.state_dict(), epoch=epoch + 1, updates=updates,
            receipts=receipts, curves=curves, gradients=gradients, exposure=exposure,
            rng=capture_rng(device)), latest)
        write_csv(directory / "batch_receipts.csv", receipts)
        write_csv(directory / "epoch_curves.csv", curves)
        write_json(directory / "gradient_audit.json", dict(records=gradients,
            coefficient=EXTRA_WEIGHT, coefficient_is_not_gradient_scale_matching=True,
            valid_top3_triples_seen=epoch_masks))
        print("P1_MARGIN", seed, arm, "epoch", epoch, "/20", "updates", updates,
              "VAL unopened", flush=True)

    require(updates == UPDATES and np.all(exposure == 20), "P1 endpoint must be epoch20/update1500")
    require(sum(int(row["valid_C3T_triples"]) for row in receipts) > 0,
            "C3T support was empty for the full P1 run; report STOP without tuning")
    endpoint_payload = dict(state_dict={key: value.detach().cpu().clone()
        for key, value in model.core.state_dict().items()},
        adapter_state_dict={key: value.detach().cpu().clone()
        for key, value in model.adapter.state_dict().items()}, protocol=PROTOCOL,
        arm=arm, seed=seed, stagea_seed=0, epoch=20, global_step=updates,
        initial_checkpoint_sha256=source["checkpoint_sha256"],
        schedule_sha256=schedule_audit["sha256"], auxiliary=arm,
        coefficient=EXTRA_WEIGHT, training_receipts_sha256=sha(directory / "batch_receipts.csv"))
    temporary = endpoint.with_name(endpoint.name + ".tmp")
    torch.save(endpoint_payload, temporary)
    os.replace(temporary, endpoint)
    audit = dict(status="COMPLETE", protocol=PROTOCOL, arm=arm, seed=seed, stagea_seed=0,
        epoch=20, updates=updates, coefficient=EXTRA_WEIGHT,
        coefficient_is_not_gradient_scale_matching=True,
        initial_checkpoint_sha256=source["checkpoint_sha256"], initial_state_sha256=initial_hash,
        schedule_sha256=schedule_audit["sha256"], cache_sha256=input_identity["DINO_cache_sha256"],
        class_attribute_sha256=input_identity["class_attribute_sha256"],
        checkpoint_sha256=sha(endpoint), batch_receipts_sha256=sha(directory / "batch_receipts.csv"),
        valid_top3_triples=sum(int(row["valid_C3T_triples"]) for row in receipts),
        TRAIN_U_concept_GT_used=0, VAL_opened=False, TEST_opened=False)
    write_json(complete_path, audit)
    del model, teacher
    torch.cuda.empty_cache()
    return audit


def metric_values(labels, logits, concept_probabilities, concept_truth):
    predicted = logits.argmax(1)
    confusion = np.zeros((200, 200), dtype=np.int64)
    np.add.at(confusion, (labels, predicted), 1)
    support, prediction_support = confusion.sum(1), confusion.sum(0)
    true_positive = confusion.diagonal()
    recall = np.divide(true_positive, support, out=np.zeros(200, float), where=support > 0)
    f1 = np.divide(2 * true_positive, support + prediction_support,
                   out=np.zeros(200, float), where=(support + prediction_support) > 0)
    concept_prediction = concept_probabilities >= .5
    per_concept_f1 = []
    for concept in range(112):
        truth = concept_truth[:, concept].astype(bool)
        pred = concept_prediction[:, concept]
        tp = int((truth & pred).sum())
        fp = int((~truth & pred).sum())
        fn = int((truth & ~pred).sum())
        per_concept_f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.)
    return dict(Overall=float(true_positive.sum() / support.sum()), Macro_F1=float(f1.mean()),
        Balanced=float(recall.mean()), Worst=float(recall.min()),
        Concept_Accuracy=float((concept_prediction == concept_truth).mean()),
        Concept_Macro_F1=float(np.mean(per_concept_f1)), images=int(support.sum()),
        correct=int(true_positive.sum()), Concept_level="historical class-level proxy attributes")


def evaluate_margins(output, c, source, repeat, p, device, data):
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import load_val_for_evaluation, EvalImages
    from multi_competitor_c3t.method import make_student
    from multi_competitor_c3t.method import Guard

    require(all((output / f"finetune_seed{seed}" / arm / "training_audit.json").is_file()
                for seed in SEEDS for arm in NEW_ARMS), "all new P1 endpoints must finish before VAL")
    guard = Guard(c, source, output, repeat, p)
    train_rows, _, _, _, names, _, _, _, _, _ = data
    guard.final.add((ROOT / c["val"]).resolve())
    guard.phase = "EVALUATION_ONLY"
    rows, truth, overlap = load_val_for_evaluation(c, source, train_rows, names, guard)
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    val_cache = ROOT / repeat["original_B_run"] / "evaluation/VAL_DINO_features.npz"
    require(sha(val_cache) == repeat["seed0_reference_B"]["VAL_cache_sha256"],
            "certified generic DINO VAL cache changed")
    with np.load(val_cache, allow_pickle=False) as archive:
        ids = archive["image_ids"].astype(str)
        feature_labels = archive["labels"].astype(np.int64)
        hashes = archive["image_sha256"].astype(str)
        features = archive["features"]
    lookup = {image_id: index for index, image_id in enumerate(ids)}
    require(features.shape == (1198, 768) and len(lookup) == 1198,
            "P1 fixed VAL1198 DINO cache shape changed")
    ordered_features = []
    for row in rows:
        index = lookup[row["image_id"]]
        require(feature_labels[index] == row["label"] and hashes[index] == row["image_sha256"],
                "P1 VAL feature cache identity mismatch")
        ordered_features.append(features[index])
    ordered_features = torch.from_numpy(np.stack(ordered_features)).to(device)
    loader = DataLoader(EvalImages(rows, c), batch_size=64, shuffle=False, num_workers=0)
    result = []
    for seed in SEEDS:
        for arm in NEW_ARMS:
            folder = output / f"finetune_seed{seed}" / arm
            audit = read_json(folder / "training_audit.json")
            checkpoint_path = folder / "model_epoch20.pt"
            require(sha(checkpoint_path) == audit["checkpoint_sha256"], "P1 margin checkpoint changed")
            model, _ = make_student(c, source, "B", device)
            packed = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            require(packed["protocol"] == PROTOCOL and packed["seed"] == seed
                    and packed["arm"] == arm and packed["epoch"] == 20
                    and packed["global_step"] == UPDATES
                    and packed["initial_checkpoint_sha256"] == source["checkpoint_sha256"],
                    "P1 margin checkpoint metadata mismatch")
            model.core.load_state_dict(packed["state_dict"], strict=True)
            model.adapter.load_state_dict(packed["adapter_state_dict"], strict=True)
            model.eval().requires_grad_(False)
            probabilities, logits = [], []
            with torch.no_grad():
                for batch_index, (index, images) in enumerate(loader):
                    start = batch_index * 64
                    require(torch.equal(index, torch.arange(start, start + len(index))),
                            "P1 VAL image order changed")
                    values = model(images.to(device), ordered_features[index.to(device)])
                    probabilities.append(values["p"].cpu().numpy())
                    logits.append(values["logits"].cpu().numpy())
            metrics = metric_values(labels, np.concatenate(logits), np.concatenate(probabilities), truth)
            result.append(dict(arm=arm, seed=seed, epoch=20, updates=UPDATES, **metrics,
                checkpoint_sha256=sha(checkpoint_path), historical_VAL_opened=False,
                TEST_opened=False))
            write_json(folder / "VAL_metrics.json", result[-1])
            del model
            torch.cuda.empty_cache()
    guard.clean()
    write_json(output / "P1_VAL_AUDIT.json", dict(status="COMPLETE", images=1198,
        reused_arms_historical_VAL=True, new_margin_arms_evaluated_after_all_endpoints=True,
        validation_used_for_selection=False, overlap=overlap, TEST_opened=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "check", "train", "evaluate", "all"),
                        default="preflight")
    parser.add_argument("--run-tag", default="margin_top3_v1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", choices=("all", "0", "1", "2", "3"), default="all")
    parser.add_argument("--arm", choices=("all", *NEW_ARMS), default="all")
    args = parser.parse_args()
    output = output_directory(args.run_tag)
    try:
        from multi_competitor_c3t import method as mcm
        c, source, repeat, p = mcm.config()
        initialize_run(output, p, c, source)
        guard = mcm.Guard(c, source, output, repeat, p)
        guard.final.add((ROOT / c["val"]).resolve())
        # Fixed historical epoch-20 metrics are metadata inputs for exact-match
        # verification. Register them as read-only preflight inputs.
        guard.allowed.add((ROOT / "c3t_finetune_seeds/runs/stagea0_ft123/evaluation/metrics.csv").resolve())
        guard.allowed.add((MULTI_RUN / "summary/VAL_metrics.csv").resolve())
        for seed in SEEDS:
            for directory in history_paths(repeat, p, seed).values():
                for name in ("training_audit.json", "model_epoch20.pt", "batch_receipts.csv"):
                    guard.allowed.add((directory / name).resolve())
        data_bundle = mcm.data_bundle(output, c, source, repeat, p, guard)
        rows, labels, legal, targets, names, attribute, metadata, cache, cache_audit, inputs = data_bundle
        verify_history(output, repeat, p, inputs)
        guard.clean()
        if args.stage == "preflight":
            print("P1_TRAIN_ONLY_HISTORY_MATCH_PASS", "reused arms B/C/C3T-Top3",
                  "new arms Margin-Native/Margin-Detached", "VAL/TEST unopened", flush=True)
            return 0
        require(torch_cuda_device(args.device), "owner CUDA device is required for P1 check/train/evaluation")
        import torch
        device = torch.device(args.device)
        torch.cuda.set_device(device)
        if args.stage in ("check", "all"):
            fixed_batch_support(output, c, source, repeat, p, device)
        if args.stage in ("train", "all"):
            technical = read_json(output / "TECHNICAL_CHECK_COMPLETE.json")
            require(technical["status"] == "PASS_TRAIN_ONLY_ZERO_UPDATES"
                    and technical["protocol"] == PROTOCOL,
                    "run the zero-update P1 TRAIN-only check before training")
            seeds = SEEDS if args.seed == "all" else (int(args.seed),)
            arms = NEW_ARMS if args.arm == "all" else (args.arm,)
            for seed in seeds:
                for arm in arms:
                    train_margin_arm(output, seed, arm, c, source, repeat, p,
                        (rows, labels, legal, targets, attribute, cache, inputs), device)
            complete = all((output / f"finetune_seed{seed}" / arm / "training_audit.json").is_file()
                           for seed in SEEDS for arm in NEW_ARMS)
            if complete:
                write_json(output / "ALL_NEW_MARGIN_ENDPOINTS_COMPLETE.json", dict(
                    status="COMPLETE", stagea_seed=0, seeds=list(SEEDS), arms=list(NEW_ARMS),
                    shared_StageA_runs=1, endpoint_count=8, epoch=20, updates=UPDATES,
                    VAL_opened=False, TEST_opened=False))
        if args.stage in ("evaluate", "all"):
            guard.final.add((ROOT / c["val"]).resolve())
            guard.phase = "EVALUATION_ONLY"
            with (ROOT / c["val"]).open("rb") as stream:
                val_records = pickle.load(stream)
            image_root = (ROOT / c["images"]).resolve()
            val_paths = []
            for record in val_records:
                image_path = str(record["img_path"])
                relative = (image_path.split("CUB_200_2011/images/")[-1]
                            if "CUB_200_2011/images/" in image_path
                            else image_path.split("/images/")[-1])
                resolved = (image_root / relative).resolve()
                require(resolved.is_relative_to(image_root), "VAL image path escapes declared root")
                val_paths.append(resolved)
            guard.images.update(val_paths)
            del val_records
            audit = read_json(output / "HISTORY_REUSE_AUDIT.json")
            require(audit["status"] == "PASS_EXACT_MATCH", "exact historical-arm reuse gate failed")
            result = evaluate_margins(output, c, source, repeat, p, device,
                (rows, labels, legal, targets, names, attribute, metadata, cache, cache_audit, inputs))
            hist_rows = []
            for row in read_json(output / "HISTORY_REUSE_AUDIT.json")["endpoints"]:
                metric = row["val_metrics"]
                hist_rows.append(dict(arm=row["arm"], seed=row["seed"], epoch=20, updates=UPDATES,
                    Overall=metric["Overall"], Macro_F1=metric["Macro_F1"], Balanced=metric["Balanced"],
                    Worst=metric["Worst"], Concept_Accuracy=row["class_level_concept_accuracy"],
                    Concept_Macro_F1=row["class_level_concept_macro_f1"],
                    checkpoint_sha256=row["checkpoint_sha256"], historical_VAL_opened=True))
            new_rows = [dict(arm=row["arm"], seed=row["seed"], epoch=20, updates=UPDATES,
                **{key: row[key] for key in ("Overall", "Macro_F1", "Balanced", "Worst",
                    "Concept_Accuracy", "Concept_Macro_F1")},
                checkpoint_sha256=row["checkpoint_sha256"], historical_VAL_opened=False) for row in result]
            per_seed = hist_rows + new_rows
            write_csv(output / "per_seed_metrics.csv", per_seed)
            write_json(output / "FINAL_P1_COMPLETE.json", dict(status="COMPLETE", protocol=PROTOCOL,
                endpoints=len(per_seed), all_seeds_and_arms_present=len(per_seed) == 20,
                all_checkpoints_epoch20=True, validation_used_for_selection=False,
                TEST_opened=False, historical_VAL_metrics_reused_for_B_C_C3T_Top3=True))
            print("P1_FIXED_MATRIX_COMPLETE", output, "TEST unopened", flush=True)
        return 0
    except BaseException as error:
        write_json(output / ("FAIL_" + args.stage + "_" + str(time.time_ns()) + ".json"),
            dict(status="STOPPED", error=repr(error), traceback=traceback.format_exc(),
                 may_have_opened_VAL=args.stage == "evaluate", TEST_opened=False,
                 checkpoint_recovery="matching run source and epoch-boundary checkpoint only"))
        raise


def torch_cuda_device(device):
    import torch
    return torch.cuda.is_available() and str(device).startswith("cuda")


if __name__ == "__main__":
    raise SystemExit(main())
