"""Reuse certified polarity-ablation TRAIN provenance, guard and frozen Top1 reference validation."""
import types
from .common import ROOT, PACKAGE, PROTOCOL, FILES, DEPENDENCIES, require, read_json, sha, stable_json, json_new, verify_algebra


def context(p, out, stage):
    from c3t_polarity_ablation.runtime import context as old_context
    old_protocol = read_json(ROOT / "c3t_polarity_ablation/protocol.json")
    c, source, repeat, mp, inherited, guard = old_context(old_protocol, out, stage)
    origin = ROOT / p["reuse_certified_polarity_run"]
    old_record = read_json(origin / "RUN.json")
    guard.allowed.add((origin / "RUN.json").resolve())
    guard.allowed.update((origin / "source_snapshot" / name).resolve() for name in old_record["source_sha256"])
    guard.allowed.update((PACKAGE / name).resolve() for name in FILES)
    guard.allowed.update((ROOT / name).resolve() for name in DEPENDENCIES)
    return c, source, repeat, mp, inherited, guard


def register(p, out, c, repeat, mp, inherited):
    values = {}
    origins = ((ROOT / "multi_competitor_c3t/runs/stagea0_ft0123", inherited),)
    old_run = ROOT / p["reuse_certified_polarity_run"]
    old = read_json(old_run / "RUN.json")
    require(old["protocol"] == "c3t-polarity-necessity-stagea0-ft0123-v1" and old["stagea_seed"] == 0
        and old["finetune_seeds"] == [0, 1, 2, 3], "not the certified polarity-ablation implementation")
    origins += ((old_run, old["source_sha256"]),)
    for origin, mapping in origins:
        for name, digest in mapping.items():
            require(sha(ROOT / name) == digest == sha(origin / "source_snapshot" / name), "frozen source/snapshot changed: " + name)
            values[name] = digest
    cpu = verify_algebra(out)
    for name in DEPENDENCIES:
        require(sha(ROOT / name) == cpu["CPU_source_sha256"][name], "dependency changed after CPU check")
        values[name] = sha(ROOT / name)
    values.update({"c3t_random_matched/" + name: sha(PACKAGE / name) for name in FILES})
    values[str((old_run / "RUN.json").relative_to(ROOT))] = sha(old_run / "RUN.json")
    record = dict(protocol=PROTOCOL, source_sha256=values, training_source_sha256=values, stagea_seed=0,
        finetune_seeds=[0, 1, 2, 3], parent_polarity_RUN_sha256=sha(old_run / "RUN.json"), original_D_retrained=False)
    resolved = dict(random_matched=p, original_B=c, original_repeat=repeat, historical_multi_protocol=mp)
    if (out / "RUN.json").exists():
        require(read_json(out / "RUN.json") == record and read_json(out / "resolved_protocol.json") == resolved,
                "registered source/config changed; never edit RUN hashes or overwrite results")
    else:
        require(all(x.name in {".cache", "access_audits", "ALGEBRA_PASS.json", "CPU_IMPORT_SMOKE.json"} for x in out.iterdir()), "partial unregistered output")
        for name in values:
            destination = out / "source_snapshot" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream:
                stream.write((ROOT / name).read_bytes())
        json_new(out / "resolved_protocol.json", resolved)
        json_new(out / "RUN.json", record)
    return record


def prepare(p, out, c, source, repeat, mp, inherited, guard):
    from c3t_polarity_ablation.runtime import prepare as certified_prepare
    # Exact provenance/data code object; own registration and CPU gate, no mutation of the old module.
    namespace = dict(certified_prepare.__globals__, PROTOCOL=PROTOCOL, register=register, verify_algebra=verify_algebra)
    function = types.FunctionType(certified_prepare.__code__, namespace, "prepare_random_matched")
    return function(p, out, c, source, repeat, mp, inherited, guard)


def verify_native(p, out):
    verify_algebra(out)
    gate = read_json(out / "TECHNICAL_PASS.json")
    require(gate["status"] == "PASS" and gate["protocol"] == PROTOCOL and gate["optimizer_updates"] == 0
        and gate["RUN_sha256"] == sha(out / "RUN.json") and gate["ALGEBRA_PASS_sha256"] == sha(out / "ALGEBRA_PASS.json")
        and gate["PREFLIGHT_PASS_sha256"] == sha(out / "PREFLIGHT_PASS.json")
        and gate["TRAIN_inputs"] == read_json(out / "TRAIN_INPUTS.json")
        and gate["all_required_checks_completed"] and len(gate["checks"]) == 8
        and {(r["ft_seed"], r["panel"]) for r in gate["checks"]} == {(s, panel) for s in range(4)
            for panel in ("historical_epoch1_first_batch", "fixed_first8L_first8U")}
        and all(r["optimizer_updates"] == 0 for r in gate["checks"]) and not gate["VAL_opened"] and not gate["TEST_opened"],
        "new unchanged all-four-seed native 0-update PASS required")
    return gate


def endpoint(out, seed):
    require(seed in (0, 1, 2, 3), "only four registered fine-tune seeds")
    return out / ("finetune_seed" + str(seed)) / "D"


def completed(out, seed, data):
    path = endpoint(out, seed)
    if not path.exists():
        return None
    require((path / "training_audit.json").exists() and (path / "MATCHED_IDENTITY.json").exists(), "partial endpoint; no automatic resume")
    a, match = read_json(path / "training_audit.json"), read_json(path / "MATCHED_IDENTITY.json")
    require(a["status"] == "COMPLETE" and a["protocol"] == PROTOCOL and a["arm"] == "D"
        and a["stagea_seed"] == 0 and a["finetune_seed"] == seed and a["epoch"] == 20 and a["optimizer_updates"] == 1500
        and a["initial_checkpoint_sha256"] == data["source"]["checkpoint_sha256"] and a["B_matching_batch_rows"] == 1500
        and a["cache_sha256"] == data["cache_audit"]["cache_sha256"] and a["schedule_sha256"] == data["inputs"][seed][1]["sha256"]
        and sha(path / "model_epoch20.pt") == a["checkpoint_sha256"] and sha(path / "batch_receipts.csv") == a["batch_receipts_sha256"]
        and match["variant"] == "RANDOM_MATCHED" and match["ft_seed"] == seed and match["objective_calls"] == 1500
        and match["same_state_HARD_slots"] == match["actual_slots"] == a["eligible_C3T_slot_exposures"]
        and match["RUN_sha256"] == sha(out / "RUN.json") and match["TECHNICAL_PASS_sha256"] == sha(out / "TECHNICAL_PASS.json")
        and all(sha(path / name) == digest for name, digest in match["diagnostic_sha256"].items())
        and a["TRAIN_U_concept_GT_used"] == 0 and not a["VAL_opened"] and not a["TEST_opened"], "completed matched endpoint identity changed")
    return a


def finish_all(out, data):
    endpoints = {}
    for seed in range(4):
        a = completed(out, seed, data)
        if a is None:
            return None
        endpoints[str(seed)] = dict(checkpoint_sha256=a["checkpoint_sha256"], training_audit_sha256=sha(endpoint(out, seed) / "training_audit.json"))
    record = dict(status="ALL_FOUR_RANDOM_MATCHED_FIXED_EPOCH20_COMPLETE", protocol=PROTOCOL, stagea_seed=0,
        finetune_seeds=[0, 1, 2, 3], endpoints=endpoints, RUN_sha256=sha(out / "RUN.json"),
        native_gate_sha256=sha(out / "TECHNICAL_PASS.json"), HARD_not_retrained=True, VAL_opened_by_training=False, TEST_opened=False)
    stable_json(out / "ALL_TRAINING_COMPLETE.json", record)
    return record


def archive_failed_parent_directory_attempt():
    """Explicit owner-only recovery for the reviewed FT0 parent-mkdir failure, before student creation."""
    import json
    import time
    from pathlib import Path
    from .common import cpu_sources
    p = read_json(PACKAGE / "protocol.json")
    out = ROOT / p["output"]
    require(out == PACKAGE / "runs/stagea0_ft0123" and out.is_dir() and not out.is_symlink(), "wrong recovery directory")
    permitted = {".cache", "access_audits", "ALGEBRA_PASS.json", "CPU_IMPORT_SMOKE.json", "RUN.json", "resolved_protocol.json",
        "source_snapshot", "TECHNICAL_PASS.json", "PREFLIGHT_PASS.json", "FAIL_LOCK.json", "concept_order.json",
        "FROZEN_TRAIN_L_IDENTITY.json", "train_identity.json", "TRAIN_INPUTS.json", "TRAIN_L_attribute_members.csv",
        "TRAIN_L_attributes.npz", "TRAIN_L_class_attributes.csv", "TRAIN_manifest.csv", "TRAIN_only_class_coverage.csv",
        "TRAIN_only_class_pair_coverage.csv", "TRAIN_ONLY_PREFLIGHT.json"}
    require(all(x.name in permitted or x.is_file() and x.name.startswith("FAIL_train_") and x.suffix == ".json" for x in out.iterdir()),
            "formal endpoint/evaluation/unknown artifact present; preserve and stop")
    paths = list(out.rglob("*"))
    require(all(not path.is_symlink() for path in paths), "symlink in failed output; separate review required")
    require(not any(path.is_file() and (path.suffix.lower() in {".pt", ".pth", ".ckpt", ".safetensors"}
        or path.name in {"batch_receipts.csv", "MATCHED_IDENTITY.json", "image_exposure_counts.npz"}) for path in paths),
        "training/model artifact present; do not reset")
    old = read_json(out / "RUN.json")
    require(old["protocol"] == PROTOCOL and old["stagea_seed"] == 0 and old["finetune_seeds"] == [0, 1, 2, 3]
        and old["source_sha256"] == old["training_source_sha256"]
        and read_json(out / "resolved_protocol.json")["random_matched"] == p, "failed run protocol differs")
    repaired = {"c3t_random_matched/" + name for name in ("train.py", "runtime.py", "PREFLIGHT_REVIEW.md", "README_RUN_BY_OWNER.md")}
    for name, digest in old["source_sha256"].items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts
            and sha(out / "source_snapshot" / relative) == digest, "registered old source snapshot changed")
        if name not in repaired:
            require(sha(ROOT / name) == digest, "unreviewed source change beyond directory/recovery repair: " + name)
    algebra = read_json(out / "ALGEBRA_PASS.json")
    require(algebra["status"] == "PASS" and algebra["protocol"] == PROTOCOL
        and algebra["CPU_source_sha256"] == cpu_sources() and algebra["optimizer_updates"] == 0
        and algebra["real_models_loaded"] == 0 and not algebra["TRAIN_opened"] and not algebra["VAL_opened"]
        and not algebra["TEST_opened"], "CPU math/protocol changed")
    technical = read_json(out / "TECHNICAL_PASS.json")
    require(technical["status"] == "PASS" and technical["protocol"] == PROTOCOL and technical["optimizer_updates"] == 0
        and technical["RUN_sha256"] == sha(out / "RUN.json") and technical["ALGEBRA_PASS_sha256"] == sha(out / "ALGEBRA_PASS.json")
        and technical["PREFLIGHT_PASS_sha256"] == sha(out / "PREFLIGHT_PASS.json")
        and technical["TRAIN_inputs"] == read_json(out / "TRAIN_INPUTS.json")
        and technical["all_required_checks_completed"] and len(technical["checks"]) == 8
        and all(row["optimizer_updates"] == 0 for row in technical["checks"])
        and not technical["VAL_opened"] and not technical["TEST_opened"], "old technical record is not authentic")
    lock = read_json(out / "FAIL_LOCK.json")
    first_name = lock["first_failure"]
    require(Path(first_name).name == first_name and first_name.startswith("FAIL_train_")
        and lock["status"] == "STOP" and lock["preserve_records"], "unexpected failure lock")
    first = read_json(out / first_name)
    target = str(out / "finetune_seed0/D")
    original_loop = str(ROOT / "c3t_finetune_seeds/train.py")
    require(first["status"] == "FAIL_STOP" and first["no_automatic_retry"]
        and first["error"].startswith("FileNotFoundError(") and target in first["traceback"]
        and original_loop in first["traceback"] and "line 31, in train_arm" in first["traceback"]
        and "directory.mkdir(exist_ok=False)" in first["traceback"], "not the reviewed pre-student directory failure")
    for path in out.glob("FAIL_train_*.json"):
        failure = read_json(path)
        known = failure["error"].startswith("FileNotFoundError(") and target in failure["traceback"]
        locked_retry = "RANDOM_MATCHED_STOP: failure lock present; preserve and stop" in failure["error"]
        require(failure["status"] == "FAIL_STOP" and failure["no_automatic_retry"] and (known or locked_retry),
                "another training failure requires separate review")
    logs = sorted((out / "access_audits").glob("FORMAL_TRAIN_*"))
    require(bool(logs), "missing formal-entry access record")
    for directory in logs:
        exits = [json.loads(line) for line in (directory / "EXIT.jsonl").read_text(encoding="utf-8").splitlines() if line]
        denial = directory / "DENIALS.jsonl"
        require(len(exits) == 1 and not exits[0]["success"] and exits[0]["denied_requests"] == 0
            and not exits[0]["TEST_opened"] and (not denial.exists() or not denial.read_text(encoding="utf-8").strip()),
            "incomplete or different access failure; do not reset")
    manifest = {str(path.relative_to(out)): sha(path) for path in paths if path.is_file()}
    destination = out.with_name(out.name + "_PARENT_DIRECTORY_FAIL_" + str(time.time_ns()))
    require(not destination.exists(), "archive already exists")
    out.rename(destination)
    require(all(sha(destination / name) == digest for name, digest in manifest.items()), "archived file identity changed")
    json_new(destination / "ARCHIVE_RECEIPT.json", dict(reason="missing FT0 parent; legacy loop mkdir failed before student construction/optimizer",
        original_output=str(out), archived_output=str(destination), original_file_sha256=manifest,
        old_RUN_FAIL_LOCK_and_technical_PASS_preserved=True, old_PASS_not_reissued=True,
        no_formal_student_endpoint_or_optimizer_update_observed=True, frozen_teacher_restore_may_have_occurred=True,
        repair_source_sha256={name: sha(ROOT / name) for name in sorted(repaired)},
        next_action="owner reruns algebra and full native check; fresh RUN must bind repaired sources; no automatic training"))
    print("PRESERVED_PARENT_DIRECTORY_FAILED_ATTEMPT", destination, flush=True)
    print("OLD_RUN_FAIL_LOCK_TECHNICAL_PASS_UNCHANGED; no new PASS; rerun algebra then native", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Owner-only preservation of the reviewed pre-student parent-directory failure")
    parser.add_argument("--archive-failed-parent-directory-attempt", action="store_true", required=True)
    parser.parse_args()
    archive_failed_parent_directory_attempt()
