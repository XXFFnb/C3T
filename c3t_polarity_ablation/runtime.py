"""Owner-only TRAIN identities, frozen D references and source-bound runtime gates."""
import csv
from pathlib import Path
from .common import ROOT, PACKAGE, PROTOCOL, FILES, ARMS, require, read_json, sha, json_new, stable_json, verify_algebra


def context(p, out, stage):
    """Standard-library metadata only, before installing the numerical import boundary."""
    mp = read_json(ROOT / p["historical_protocol"])
    repeat = read_json(ROOT / "c3t_finetune_seeds/protocol.json")
    c = read_json(ROOT / "dino_sscbe/protocol.json")
    source = c["seed_sources"]["0"]
    allowed = {PACKAGE / n for n in FILES}
    allowed.update(ROOT / n for n in mp["source_pins"])
    allowed.update(ROOT / n for n in repeat["source_pins"])
    allowed.update(ROOT / n for n in repeat["TRAIN_reference_pins"])
    allowed.update(ROOT / source[k] for k in ("checkpoint", "provenance", "permission_reference"))
    # The unchanged historical B config hashes this reference; it does not load F0 as a student/teacher.
    f0 = c["historical_F0"]
    require(f0["checkpoint"] == "concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt"
        and f0["checkpoint_sha256"] == "95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5",
        "unregistered historical F0 identity")
    allowed.add(ROOT / f0["checkpoint"])
    allowed.update(ROOT / n for n in (c["train"], c["image_reference"], p["historical_protocol"], mp["approved_design"],
        "c3t_finetune_seeds/protocol.json", "dino_sscbe/protocol.json", "c3t/protocol.json"))
    multi_run = ROOT / "multi_competitor_c3t/runs/stagea0_ft0123"
    allowed.add(multi_run / "RUN.json")
    registry = read_json(multi_run / "RUN.json")["source_sha256"]
    allowed.update(ROOT / n for n in registry)
    allowed.update(multi_run / "source_snapshot" / n for n in registry)
    for run in (repeat["original_B_run"], repeat["paired_B_run"], repeat["historical_C3T_run"], repeat["output"]):
        origin = ROOT / run
        allowed.update(origin / n for n in ("RUN.json", "resolved_protocol.json", "ALL_TRAINING_COMPLETE.json", "environment.json", "student_environment.json",
            "TRAIN_manifest.csv", "concept_order.json", "TRAIN_L_attributes.npz", "TRAIN_ONLY_PREFLIGHT.json", "TRAIN_L_attribute_members.csv",
            "TRAIN_L_class_attributes.csv", "TRAIN_DINO_views.npz", "TRAIN_DINO_cache_audit.json", "TRAIN_schedule.npz", "TRAIN_schedule_audit.json"))
    for seed in range(4):
        original = ROOT / mp["original_D"][str(seed)]["path"]
        allowed.add(original)
        allowed.update(original.parent / n for n in ("training_audit.json", "batch_receipts.csv", "initialization_and_scope.json"))
        baseline = ROOT / repeat["original_B_run"] if seed == 0 else ROOT / repeat["B_seeds"][str(seed)]["directory"]
        allowed.update(baseline / n for n in ("TRAIN_schedule.npz", "TRAIN_schedule_audit.json", "schedule_audit.json", "B/training_audit.json", "B/batch_receipts.csv"))
    origin = ROOT / c["dino"]["origin_run"]
    allowed.update(origin / n for n in ("TRAIN_manifest.csv", "teacher/assets/official_identity.json", "teacher/train_features_audit.json",
        "teacher/assets/dinov2_vitb14_pretrain.pth", "teacher/TRAIN_features.npz"))
    final = {ROOT / c["val"]}
    final.update(ROOT / repeat["original_B_run"] / "evaluation" / n for n in ("VAL_DINO_features.npz", "VAL_DINO_cache_audit.json"))
    reference = mp["original_VAL_reference"]
    final.update(ROOT / reference["run"] / reference["report"] / n for n in reference["artifact_sha256"])
    allowed.update(ROOT / n for n in ("c3t_strong_teacher_kd/guard.py", "c3t_fixed_tta/import_boundary.py"))
    from c3t_strong_teacher_kd.guard import Guard
    class PolarityGuard(Guard):
        def audit(self, event, args):
            if event == "open" and args and isinstance(args[0], (str, bytes, Path)):
                import os
                path = Path(os.fsdecode(args[0])).resolve()
                mode, flags = args[1:3]
                writing = (isinstance(mode, str) and any(ch in mode for ch in "wax+")) or (
                    isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)))
                if not writing and path.is_relative_to(self.out / "evaluation") and self.phase != "EVALUATION_ONLY":
                    self.deny(event, args)
            return super().audit(event, args)
    return c, source, repeat, mp, registry, PolarityGuard(out, stage, allowed, final, ROOT / c["images"])


def register(p, out, c, repeat, mp, inherited):
    values = {}
    origin = ROOT / "multi_competitor_c3t/runs/stagea0_ft0123"
    for name, expected in inherited.items():
        require(sha(ROOT / name) == expected == sha(origin / "source_snapshot" / name), "executed historical source/snapshot changed: " + name)
        values[name] = expected
    for name in ("c3t_strong_teacher_kd/guard.py", "c3t_fixed_tta/import_boundary.py"):
        values[name] = sha(ROOT / name)
    values.update({"c3t_polarity_ablation/" + n: sha(PACKAGE / n) for n in FILES})
    record = dict(protocol=PROTOCOL, source_sha256=values, training_source_sha256=values, stagea_seed=0, finetune_seeds=[0, 1, 2, 3])
    resolved = dict(polarity=p, original_B=c, original_repeat=repeat, historical_multi_protocol=mp)
    if (out / "RUN.json").exists():
        require(read_json(out / "RUN.json") == record and read_json(out / "resolved_protocol.json") == resolved,
                "registered source/config changed; do not repair hashes or overwrite RUN")
    else:
        require(all(x.name in {".cache", "access_audits", "ALGEBRA_PASS.json", "CPU_IMPORT_SMOKE.json"} for x in out.iterdir()), "partial unregistered output")
        for name in values:
            destination = out / "source_snapshot" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream:
                stream.write((ROOT / name).read_bytes())
        json_new(out / "resolved_protocol.json", resolved); json_new(out / "RUN.json", record)
    return record


def read_receipts(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 1500, "reference receipts must contain all1500 batches")
    return rows


def prepare(p, out, c, source, repeat, mp, inherited, guard):
    import numpy as np
    from multi_competitor_c3t.method import config, data_bundle, baseline_dir
    verify_algebra(out)
    register(p, out, c, repeat, mp, inherited)
    checked_c, checked_source, checked_repeat, checked_mp = config()
    require((checked_c, checked_source, checked_repeat, checked_mp) == (c, source, repeat, mp), "historical protocols no longer match")
    require(source["checkpoint_sha256"] == p["initial_checkpoint_sha256"] and (c["epochs"], c["batch_size"], c["total_updates"]) == (20, 64, 1500), "wrong original StageA0/F0 budget")
    bundle = data_bundle(out, c, source, repeat, mp, guard)
    rows, labels, legal, targets, names, attrs, attr_meta, cache, cache_audit, inputs = bundle
    from c3t_stagea1_top3.common import MATCH_FIELDS
    references = {}
    for seed in range(4):
        original = mp["original_D"][str(seed)]
        checkpoint = ROOT / original["path"]
        audit = read_json(checkpoint.parent / "training_audit.json")
        require(sha(checkpoint) == audit["checkpoint_sha256"] == original["sha256"]
            and sha(checkpoint.parent / "training_audit.json") == original["training_audit_sha256"]
            and audit["status"] == "COMPLETE" and audit["arm"] == "D" and audit["epoch"] == 20 and audit["optimizer_updates"] == 1500
            and audit["initial_checkpoint_sha256"] == source["checkpoint_sha256"] and audit["TRAIN_U_concept_GT_used"] == 0
            and audit["trainable_count"] == 8287497 and not audit["VAL_opened"] and not audit["TEST_opened"], "not a certified frozen original D")
        if seed:
            require(audit["stagea_seed"] == 0 and audit["finetune_seed"] == seed and audit["protocol"] == repeat["protocol"], "D seed identity differs")
        else:
            require(audit["protocol"] == repeat["seed0_C_D"]["protocol"], "wrong historical FT0 D protocol")
        schedule, schedule_audit, baseline = inputs[seed]
        for key in ("initial_state_sha256", "adapter_initial_sha256", "native_scope_sha256", "scope_sha256", "trainable_count", "data_receipts"):
            require(audit[key] == baseline[key], "original D/base protocol mismatch: " + key)
        require(audit["cache_sha256"] == cache_audit["cache_sha256"] and audit["schedule_sha256"] == schedule_audit["sha256"], "D cache/schedule mismatch")
        require(sha(checkpoint.parent / "batch_receipts.csv") == audit["batch_receipts_sha256"], "original D receipts changed")
        drows = read_receipts(checkpoint.parent / "batch_receipts.csv")
        brows = read_receipts(baseline_dir(repeat, seed) / "B/batch_receipts.csv")
        for d, b in zip(drows, brows):
            require(all(d[k] == b[k] for k in MATCH_FIELDS), "historical D and same-seed B input/RNG streams differ")
        references[seed] = dict(checkpoint=checkpoint, audit=audit, receipts=drows, baseline_receipts=brows)
    require(np.isnan(targets[~legal]).all() and int(legal.sum()) == 600, "TRAIN-U concept GT or L budget changed")
    identity = dict(protocol=PROTOCOL, status="PASS_TRAIN_METADATA", initialization=source, TRAIN_inputs=read_json(out / "TRAIN_INPUTS.json"),
        reference_D_checkpoints={str(s): r["audit"]["checkpoint_sha256"] for s, r in references.items()},
        reference_D_receipts={str(s): r["audit"]["batch_receipts_sha256"] for s, r in references.items()},
        ALGEBRA_PASS_sha256=sha(out / "ALGEBRA_PASS.json"), RUN_sha256=sha(out / "RUN.json"), model_loaded=False,
        TRAIN_U_concept_GT_used=0, VAL_opened=False, TEST_opened=False)
    stable_json(out / "PREFLIGHT_PASS.json", identity)
    guard.clean()
    return dict(rows=rows, labels=labels, legal=legal, targets=targets, names=names, attrs=attrs, attr_meta=attr_meta,
        cache=cache, cache_audit=cache_audit, inputs=inputs, references=references, source=source, c=c, repeat=repeat, mp=mp)


def actual_forward(model, teacher, batch, features, c, device):
    import torch
    from dino_sscbe.method import flip_mask, assert_frozen
    from concept_consistent_reweight.native import native_forward, base_objective, assert_frozen_modes
    n = len(batch["index"])
    flags, index = flip_mask(batch, c).to(device), batch["index"].to(device)
    hD = torch.cat((features[0][index], torch.where(flags[:, None], features[1][index], features[0][index])), 0)
    images = torch.cat((batch["primary"], batch["secondary"]), 0).to(device)
    y, legal, target = batch["y"].to(device), batch["L"].to(device), batch["c"].to(device)
    require(torch.isnan(target[~legal]).all() and not hD.requires_grad, "illegal concept labels/trainable DINO")
    assert_frozen(model); assert_frozen_modes(teacher, teacher=True)
    with torch.no_grad():
        tp, tz, tl = native_forward(teacher, images)
    outputs = model(images, hD)
    base, terms, weights = base_objective(outputs["p"], outputs["logits"], tl, y, target, legal, torch.ones(n, device=device), c)
    require(torch.equal(weights, torch.ones_like(weights)), "base sample weighting changed")
    return dict(outputs=outputs, base=base, terms=terms, y=y, legal=legal, targets=target, hD=hD, images=images, flips=flags, teacher=(tp, tz, tl))


def verify_native(p, out):
    require(not (out / "FAIL_LOCK.json").exists(), "prior FAIL lock; preserve and stop")
    verify_algebra(out)
    gate = read_json(out / "TECHNICAL_PASS.json")
    require(gate["status"] == "PASS" and gate["protocol"] == PROTOCOL and gate["optimizer_updates"] == 0
        and gate["RUN_sha256"] == sha(out / "RUN.json") and gate["ALGEBRA_PASS_sha256"] == sha(out / "ALGEBRA_PASS.json")
        and gate["PREFLIGHT_PASS_sha256"] == sha(out / "PREFLIGHT_PASS.json") and gate["TRAIN_inputs"] == read_json(out / "TRAIN_INPUTS.json")
        and gate["all_required_checks_completed"] and len(gate["checks"]) == 8
        and {r["ft_seed"] for r in gate["checks"]} == {0, 1, 2, 3} and all(r["optimizer_updates"] == 0 for r in gate["checks"])
        and not gate["VAL_opened"] and not gate["TEST_opened"], "new unchanged 0-update native PASS required")
    return gate


def variant_protocol(variant):
    require(variant in ARMS, "no extra training arms permitted")
    return PROTOCOL + "/" + variant


def endpoint(out, variant, seed):
    require(variant in ARMS and seed in (0, 1, 2, 3), "invalid frozen experiment endpoint")
    return out / variant / ("finetune_seed" + str(seed)) / "D"


def completed(out, p, variant, seed, data):
    directory = endpoint(out, variant, seed)
    if not directory.exists():
        return None
    require((directory / "training_audit.json").exists() and (directory / "ABLATION_IDENTITY.json").exists(), "partial endpoint; no automatic resume")
    a, identity = read_json(directory / "training_audit.json"), read_json(directory / "ABLATION_IDENTITY.json")
    require(a["status"] == "COMPLETE" and a["protocol"] == variant_protocol(variant) and a["arm"] == "D"
        and a["stagea_seed"] == 0 and a["finetune_seed"] == seed and a["epoch"] == 20 and a["optimizer_updates"] == 1500
        and a["initial_checkpoint_sha256"] == data["source"]["checkpoint_sha256"] and a["B_matching_batch_rows"] == 1500
        and a["cache_sha256"] == data["cache_audit"]["cache_sha256"] and a["schedule_sha256"] == data["inputs"][seed][1]["sha256"]
        and sha(directory / "model_epoch20.pt") == a["checkpoint_sha256"] and sha(directory / "batch_receipts.csv") == a["batch_receipts_sha256"]
        and identity["variant"] == variant and identity["ft_seed"] == seed and identity["objective_calls"] == 1500
        and identity["RUN_sha256"] == sha(out / "RUN.json") and identity["TECHNICAL_PASS_sha256"] == sha(out / "TECHNICAL_PASS.json")
        and not a["VAL_opened"] and not a["TEST_opened"], "completed ablation identity changed")
    return a


def finish_all(out, p, data):
    identities = {}
    for variant in ARMS:
        for seed in range(4):
            audit = completed(out, p, variant, seed, data)
            if audit is None:
                return None
            identities[f"{variant}_ft{seed}"] = dict(checkpoint_sha256=audit["checkpoint_sha256"], training_audit_sha256=sha(endpoint(out, variant, seed) / "training_audit.json"))
    result = dict(status="ALL_TWELVE_FIXED_EPOCH20_COMPLETE", protocol=PROTOCOL, stagea_seed=0, finetune_seeds=[0, 1, 2, 3],
        endpoints=identities, RUN_sha256=sha(out / "RUN.json"), technical_gate_sha256=sha(out / "TECHNICAL_PASS.json"),
        original_D_not_retrained=True, VAL_opened_by_training=False, TEST_opened=False)
    stable_json(out / "ALL_TRAINING_COMPLETE.json", result)
    return result


def gradient_comparison(base, auxiliary, bundle, named):
    """Read-only scaled auxiliary gradients versus the original D at the SAME current state."""
    import math
    import torch
    from c3t.method import grad_groups, gradient_group
    variables = [v for _, v in named]
    gradients = {name: torch.autograd.grad(loss, variables, retain_graph=True, allow_unused=True)
        for name, loss in (("base", base), ("aux", auxiliary), ("D", bundle["correct_D_loss"]))}
    norms = {key: grad_groups(named, value)[0] for key, value in gradients.items()}
    groups = ("context", "probability", "head", "adapter_linear", "adapter_LayerNorm", "joint_context_adapter")
    products = {}
    for group in groups:
        indices = [i for i, (name, _) in enumerate(named) if gradient_group(name) == group or (
            group == "joint_context_adapter" and gradient_group(name) in ("context", "adapter_linear", "adapter_LayerNorm"))]
        def inner(a, b):
            parts = [(a[i].detach().double() * b[i].detach().double()).sum() for i in indices if a[i] is not None and b[i] is not None]
            return float(torch.stack(parts).sum()) if parts else 0.
        a, d = gradients["aux"], gradients["D"]
        na, nd = math.sqrt(inner(a, a)), math.sqrt(inner(d, d))
        dot = inner(a, d)
        difference = [None if x is None and y is None else -y if x is None else x if y is None else x - y for x, y in zip(a, d)]
        products[group] = dict(unscaled_aux_norm=na, scaled_aux_norm=.1 * na, unscaled_D_norm=nd, scaled_D_norm=.1 * nd,
            scaled_aux_D_dot=.01 * dot, cosine=dot / (na * nd) if na > 0 and nd > 0 else None,
            negative_direction=dot < 0, unscaled_gradient_difference_norm=math.sqrt(inner(difference, difference)))
    require(all(v.grad is None for _, v in named), "gradient diagnostics contaminated ordinary backward")
    return dict(base_group_norms=norms["base"], extra_unscaled_group_norms=norms["aux"],
        extra_scaled_group_norms={k: .1 * v for k, v in norms["aux"].items()},
        extra_scaled_to_base_ratio={k: .1 * norms["aux"][k] / v if v > 0 else None for k, v in norms["base"].items()},
        correct_D_unscaled_group_norms=norms["D"], same_state_direction=products, coefficient=.1,
        unused_auxiliary_parameter_tensors=grad_groups(named, gradients["aux"])[1])


def archive_failed_native_preflight():
    """Owner-invoked, stdlib-only recovery for this precise pre-model F0 whitelist failure."""
    import json
    import time
    from .common import cpu_sources
    p = read_json(PACKAGE / "protocol.json")
    out = ROOT / p["output"]
    require(out == PACKAGE / "runs/stagea0_ft0123" and out.is_dir() and not out.is_symlink(),
            "archive is restricted to this fixed polarity-ablation output")
    entries = list(out.iterdir())
    permitted = {".cache", "access_audits", "ALGEBRA_PASS.json", "CPU_IMPORT_SMOKE.json", "RUN.json",
                 "resolved_protocol.json", "source_snapshot", "FAIL_LOCK.json"}
    require(all(x.name in permitted or x.is_file() and x.name.startswith("FAIL_native_") and x.suffix == ".json"
                for x in entries), "post-preflight/training artifacts present; archive recovery is not authorized")
    paths = list(out.rglob("*"))
    require(all(not x.is_symlink() for x in paths), "symlink in failed output; manual review required")
    require(not any(x.is_file() and x.suffix.lower() in {".pt", ".pth", ".ckpt", ".safetensors", ".npz", ".npy"}
                    for x in paths), "model/data tensor artifact present; preserve and stop")
    record = read_json(out / "RUN.json")
    require(record["protocol"] == PROTOCOL and record["stagea_seed"] == 0 and record["finetune_seeds"] == [0, 1, 2, 3]
        and record["training_source_sha256"] == record["source_sha256"]
        and read_json(out / "resolved_protocol.json")["polarity"] == p, "not the unchanged failed protocol")
    for name, digest in record["source_sha256"].items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts
            and sha(out / "source_snapshot" / relative) == digest, "old registered source snapshot changed")
    algebra = read_json(out / "ALGEBRA_PASS.json")
    require(algebra["status"] == "PASS" and algebra["protocol"] == PROTOCOL
        and algebra["CPU_source_sha256"] == cpu_sources() and algebra["optimizer_updates"] == 0
        and algebra["real_models_loaded"] == 0 and not algebra["TRAIN_opened"]
        and not algebra["VAL_opened"] and not algebra["TEST_opened"], "CPU mathematics changed or old PASS is invalid")
    f0 = str(ROOT / "concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt")
    lock = read_json(out / "FAIL_LOCK.json")
    first_name = lock["first_failure"]
    require(Path(first_name).name == first_name and first_name.startswith("FAIL_native_")
        and lock["status"] == "STOP" and lock["preserve_records"], "not the expected native failure lock")
    first = read_json(out / first_name)
    require(first["status"] == "FAIL_STOP" and first["no_automatic_retry"]
        and "PermissionError" in first["error"] and "STRONG_KD_ACCESS_STOP: open" in first["error"]
        and f0 in first["error"] and "dino_sscbe/method.py" in first["traceback"], "different failure needs separate review")
    for path in out.glob("FAIL_native_*.json"):
        failure = read_json(path)
        known = f0 in failure["error"] and "STRONG_KD_ACCESS_STOP: open" in failure["error"]
        locked_retry = "POLARITY_ABLATION_STOP: preserve prior failure and request review" in failure["error"]
        require(failure["status"] == "FAIL_STOP" and failure["no_automatic_retry"] and (known or locked_retry),
                "additional unreviewed native failure; do not reset")
    native_logs = sorted((out / "access_audits").glob("NATIVE_TECHNICAL_*"))
    require(bool(native_logs), "missing original native access audit")
    for directory in native_logs:
        events = [json.loads(line) for line in (directory / "DENIALS.jsonl").read_text(encoding="utf-8").splitlines() if line]
        exits = [json.loads(line) for line in (directory / "EXIT.jsonl").read_text(encoding="utf-8").splitlines() if line]
        require(len(events) == 1 and len(exits) == 1 and not exits[0]["success"]
            and exits[0]["denied_requests"] == 1 and not exits[0]["TEST_opened"], "incomplete/different native attempt")
        event = events[0]
        require(event["event"] == "open" and event["stage"] == "NATIVE_TECHNICAL" and f0 in event["request"]
            and any(frame["path"] == str(PACKAGE / "native.py") and frame["function"] == "execute" and frame["line"] == 10
                    for frame in event["stack"])
            and any(frame["path"] == str(ROOT / "dino_sscbe/method.py") and frame["function"] == "config"
                    for frame in event["stack"]), "denial was not the reviewed pre-model metadata read")
    files = {str(path.relative_to(out)): sha(path) for path in paths if path.is_file()}
    destination = out.with_name(out.name + "_NATIVE_F0_GUARD_FAIL_" + str(time.time_ns()))
    require(not destination.exists(), "archive destination already exists")
    out.rename(destination)
    require(all(sha(destination / name) == digest for name, digest in files.items()), "archived file identity changed")
    json_new(destination / "ARCHIVE_RECEIPT.json", dict(reason="exact F0 SHA256-read whitelist omission before model/data construction",
        original_output=str(out), archived_output=str(destination), original_file_sha256=files,
        old_RUN_and_FAIL_LOCK_preserved=True, no_formal_checkpoint_or_training_artifact_observed=True,
        repair_runtime_sha256=sha(PACKAGE / "runtime.py"), method_and_CPU_math_unchanged=True,
        no_PASS_created=True, next_action="owner reruns algebra and then full native check in a fresh output"))
    print("PRESERVED_FAILED_NATIVE_PREFLIGHT", destination, flush=True)
    print("OLD_RUN_AND_FAIL_LOCK_UNCHANGED; no PASS created; rerun algebra then native", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Owner-only preservation of the reviewed pre-model whitelist failure; no numerical/model imports")
    parser.add_argument("--archive-failed-native-preflight", action="store_true", required=True)
    parser.parse_args()
    archive_failed_native_preflight()
