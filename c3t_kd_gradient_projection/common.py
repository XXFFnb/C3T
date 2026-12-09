"""Immutable registration and reuse of executed KD input certification, never its training gate."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "c3t-kd-asymmetric-joint-projection-a01-ft0-v1"
FILES = ("__init__.py", "protocol.json", "common.py", "method.py", "check.py", "train.py", "evaluate.py", "run.py", "README_RUN_BY_OWNER.md")
DOCS = ("C3T_KD_GRADIENT_CONFLICT_PREFLIGHT.md", "C3T_KD_GRADIENT_PROJECTION_IMPLEMENTATION_AUDIT.md")


def require(value, message):
    if not bool(value):
        raise RuntimeError("C3T_KD_PROJECTION_STOP: " + message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def stable_json(path, value):
    if Path(path).exists():
        require(read_json(path) == value, "registered metadata changed: " + str(path))
    else:
        json_new(path, value)


def csv_new(path, records, fields=None):
    records = list(records)
    require(bool(records) or fields is not None, "empty CSV requires an explicit schema")
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def setup(seed):
    require(seed in (0, 1), "only StageA0/1, FT0 are registered")
    p = read_json(PACKAGE / "protocol.json")
    require(p["protocol"] == PROTOCOL and p["output_root"] == "c3t_kd_gradient_projection/runs"
        and (p["finetune_seed"], p["epochs"], p["steps_per_epoch"], p["total_updates"], p["fixed_epoch"]) == (0, 20, 75, 1500, 20)
        and p["shared_prefixes"] == ["core.concept_context_generators.", "adapter.1.", "adapter.0."]
        and (p["kd_temperature"], p["kd_weight"], p["c3t_weight"], p["top_k"]) == (2, 1., .1, 3)
        and p["projection"] == "one_joint_Euclidean_space; modify_KD_only_if_dot_negative; exact_zero_skip; no_epsilon"
        and p["technical_batch"] == "epoch1_first64_from_original_FT0_schedule; no_selection"
        and p["projection_residual_roundoff_factor"] == 64
        and (p["algebra_atol"], p["algebra_rtol"], p["native_atol"], p["native_rtol"]) == (1e-12, 1e-12, 1e-6, 1e-5)
        and p["evaluate_after_both_initializations_trained"] and p["duplicate_exclude_ids"] == ["3310"]
        and not p["TEST_access"] and not p["VAL_selection"] and not p["automatic_resume"]
        and p["additional_student_parameters"] == 0, "approved protocol changed")
    sys.path.insert(0, str(ROOT / "cem"))
    c = read_json(ROOT / "dino_sscbe/protocol.json")
    if seed == 0:
        from c3t_kd_cross_initialization import common as legacy
        lp = read_json(ROOT / "c3t_kd_cross_initialization/protocol.json")
        source = c["seed_sources"]["0"]
        ref = ROOT / lp["stagea1_kd_run"]
        allowed, final = legacy.access_paths(lp, c, source, ref)
        context = dict(legacy=legacy, lp=lp, source=source, ref=ref)
    else:
        from c3t_strong_teacher_kd import common as legacy
        lp = read_json(ROOT / "c3t_strong_teacher_kd/protocol.json")
        old = read_json(ROOT / "c3t_stagea1/protocol.json")
        ref, top = ROOT / lp["reference_stagea1"], ROOT / lp["reference_top3"]
        allowed, final = legacy.access_paths(lp, old, c, ref, top)
        context = dict(legacy=legacy, lp=lp, old=old, ref=ref, top=top)
    history = ROOT / p["historical"][str(seed)]["run"]
    require(history == ROOT / lp["output"], "wrong historical KD source")
    out = PACKAGE / "runs" / ("stagea" + str(seed) + "_ft0")
    out.mkdir(parents=True, exist_ok=True)
    for variable, name in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"), ("XDG_CACHE_HOME", "xdg"),
                           ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TMPDIR", "tmp")):
        path = out / ".cache" / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    os.environ["XFORMERS_DISABLED"] = "1"
    for value in p["historical"].values():
        origin = ROOT / value["run"]
        registry = read_json(origin / "RUN.json")["source_sha256"]
        allowed.update(ROOT / n for n in registry)
        allowed.update(origin / "source_snapshot" / n for n in registry)
        allowed.update(origin / n for n in ("RUN.json", "resolved_protocol.json", "ALL_TRAINING_COMPLETE.json", "TECHNICAL_PASS.json",
            "PREFLIGHT_PASS.json", "TEACHER_TARGETS_AUDIT.json", "TRAIN_TEACHER_logits_two_views.npz", "TRAIN_manifest.csv", "concept_order.json"))
        for arm in (value["base_arm"], value["c3t_arm"]):
            allowed.update(origin / arm / n for n in ("model_epoch20.pt", "training_audit.json", "initialization_and_scope.json", "batch_receipts.csv", "loss_gradients_and_conflicts.json"))
        final.add(origin / "FINAL_VAL_COMPLETE.json")
        final.update(origin / "evaluation" / n for n in ("EVALUATION_AUDIT.json", "VAL_predictions.npz", "VAL_metrics.csv", "VAL_manifest.csv"))
    allowed.update(PACKAGE / n for n in FILES)
    allowed.update(ROOT / n for n in DOCS)
    allowed.update(ROOT / n for n in ("c3t_kd_cross_initialization/protocol.json", "c3t_strong_teacher_kd/protocol.json"))
    # Only completion metadata of the other new endpoint is readable, never its VAL predictions during training.
    other = PACKAGE / "runs" / ("stagea" + str(1 - seed) + "_ft0")
    allowed.update(other / n for n in ("RUN.json", "PREFLIGHT_PASS.json", "TECHNICAL_PASS.json", "TRAINING_COMPLETE.json", "projected/training_audit.json"))
    final.add(other / "projected/model_epoch20.pt")
    return p, c, out, context, allowed, final


def guarded_entry(out, stage, allowed, final, image_root):
    """Retain the executed strict Guard and import boundary; also close reads of this run's future VAL outputs."""
    from c3t_strong_teacher_kd.guard import Guard
    class ProjectionGuard(Guard):
        def audit(self, event, args):
            if event == "open" and args and not isinstance(args[0], int):
                path = Path(os.fsdecode(args[0])).resolve()
                mode, flags = args[1:3]
                writing = (isinstance(mode, str) and any(ch in mode for ch in "wax+")) or (
                    isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)))
                if not writing and path.is_relative_to(self.out / "evaluation") and self.phase != "EVALUATION_ONLY":
                    self.deny(event, args)
            return super().audit(event, args)
    return ProjectionGuard(out, stage, allowed, final, image_root)


def register(seed, p, c, out):
    values = {}
    for key in ("0", "1"):
        pin = p["historical"][key]
        origin = ROOT / pin["run"]
        require(sha(origin / "RUN.json") == pin["RUN_sha256"], "frozen historical RUN changed")
        for name, digest in read_json(origin / "RUN.json")["source_sha256"].items():
            require(sha(ROOT / name) == digest == sha(origin / "source_snapshot" / name), "executed dependency changed: " + name)
            require(name not in values or values[name] == digest, "historical dependency versions disagree")
            values[name] = digest
    values.update({"c3t_kd_gradient_projection/" + name: sha(PACKAGE / name) for name in FILES})
    values.update({name: sha(ROOT / name) for name in DOCS})
    record = dict(protocol=PROTOCOL, stagea_seed=seed, finetune_seed=0, source_sha256=values)
    resolved = dict(experiment=p, original_B=c)
    if (out / "RUN.json").exists():
        require(read_json(out / "RUN.json") == record and read_json(out / "resolved_protocol.json") == resolved,
                "registered source/config changed; preserve original RUN, no hash repair")
    else:
        require(all(x.name in {".cache", "access_audits"} for x in out.iterdir()), "unregistered partial output")
        for name in values:
            target = out / "source_snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write((ROOT / name).read_bytes())
        json_new(out / "RUN.json", record)
        json_new(out / "resolved_protocol.json", resolved)
    return record


def prepare(seed, p, c, out, context, guard):
    import numpy as np
    require(not (out / "FAIL_LOCK.json").exists(), "failure lock exists; preserve all records")
    register(seed, p, c, out)
    inherited = out / "inherited_input_certification"
    inherited.mkdir(exist_ok=True)
    legacy, lp = context["legacy"], context["lp"]
    if seed == 0:
        data = legacy.prepare(lp, c, context["source"], context["ref"], inherited, guard)
    else:
        data = legacy.prepare(lp, context["old"], c, context["ref"], context["top"], inherited, guard)
        from c3t_strong_teacher_kd.teacher import load_targets
        data["teacher_targets"] = load_targets(ROOT / p["historical"]["1"]["run"], data)
    pin = p["historical"][str(seed)]
    history = ROOT / pin["run"]
    require(data["source"]["checkpoint_sha256"] == pin["initial_checkpoint_sha256"]
        and lp["external_probe_sha256"] == p["external_probe_sha256"]
        and p["teacher_targets_sha256"] == "f8b8da6f610b99e78126096999d4f3488d03c855254aab0d09d902e6b32bf55f", "initialization/teacher changed")
    done, gate = read_json(history / "ALL_TRAINING_COMPLETE.json"), read_json(history / "TECHNICAL_PASS.json")
    require(done["status"] == "COMPLETE" and done["RUN_sha256"] == pin["RUN_sha256"] and gate["status"] == "PASS"
        and gate["RUN_sha256"] == pin["RUN_sha256"] and not gate["VAL_opened"] and not gate["TEST_opened"], "historical endpoint not certified")
    audits, receipts = {}, {}
    for alias, arm in (("B_KD", pin["base_arm"]), ("C3T_KD", pin["c3t_arm"])):
        directory = history / arm
        a = read_json(directory / "training_audit.json")
        initialization = read_json(directory / "initialization_and_scope.json")
        require(sha(directory / "training_audit.json") == done["training_audit_sha256"][arm]
            and a["status"] == "COMPLETE" and a["stagea_seed"] == seed and a["finetune_seed"] == 0
            and a["epoch"] == 20 and a["optimizer_updates"] == 1500
            and a["initial_checkpoint_sha256"] == initialization["initial_checkpoint_sha256"]
                == initialization["initial_KL_teacher_sha256"] == pin["initial_checkpoint_sha256"]
            and initialization["scope_sha256"] == a["scope_sha256"]
            and a["teacher_identity"] == data["teacher_identity"] and a["trainable_count"] == 8287497
            and a["scope_sha256"] == data["baseline"]["scope_sha256"] and not a["VAL_opened"] and not a["TEST_opened"], "historical KD identity/scope differs")
        meta = a["input_contract"] if seed == 0 else a["original_input_contract"]
        require(meta == data["meta"] and a["targets_sha256"] == p["teacher_targets_sha256"], "historical KD inputs/targets changed")
        expected = pin["base_checkpoint_sha256"] if alias == "B_KD" else pin["c3t_checkpoint_sha256"]
        require(sha(directory / "model_epoch20.pt") == a["checkpoint_sha256"] == done["checkpoint_sha256"][arm] == expected
            and sha(directory / "batch_receipts.csv") == a["batch_receipts_sha256"], "frozen endpoint/receipt hash differs")
        with (directory / "batch_receipts.csv").open(newline="", encoding="utf-8") as stream:
            receipts[alias] = list(csv.DictReader(stream))
        require(len(receipts[alias]) == 1500, "historical KD receipts incomplete")
        audits[alias] = a
    from c3t_stagea1_top3.common import MATCH_FIELDS
    target_field = "external_logits_sha256" if seed == 0 else "external_teacher_logits_sha256"
    for a, b in zip(receipts["B_KD"], receipts["C3T_KD"]):
        require(all(a[k] == b[k] for k in MATCH_FIELDS) and a[target_field] == b[target_field], "historical KD pair inputs differ")
    probes = read_json(history / pin["c3t_arm"] / "loss_gradients_and_conflicts.json")["probes"]
    require(len(probes) == 20 and probes[0]["epoch"] == 1 and not probes[0]["C3T_potential_only_in_B_KD"], "not actual C3T-KD probes")
    data.update(legacy=lp, history=history, history_audits=audits, kd_receipts=receipts["C3T_KD"],
                target_field=target_field, first_historical_probe=probes[0], inherited=inherited)
    require(data["schedule"].shape == (20, 4796) and int(data["legal"].sum()) == 600
        and np.isnan(data["targets"][~data["legal"]]).all(), "input permission/budget differs")
    guard.clean()
    stable_json(out / "PREFLIGHT_PASS.json", dict(status="PASS_TRAIN_METADATA", protocol=PROTOCOL, stagea_seed=seed,
        RUN_sha256=sha(out / "RUN.json"), inherited_input_RUN_sha256=sha(inherited / "RUN.json"), input_contract=data["meta"],
        history_RUN_sha256=pin["RUN_sha256"], reference_checkpoints={k: a["checkpoint_sha256"] for k, a in audits.items()},
        teacher_identity=data["teacher_identity"], targets_sha256=p["teacher_targets_sha256"],
        new_technical_check_required=True, model_loaded=False, VAL_opened=False, TEST_opened=False))
    return data


def make_student(seed, c, source, device):
    if seed == 0:
        from c3t_kd_cross_initialization.common import make_student as factory
    else:
        from c3t_stagea1.common import make_student1 as factory
    return factory(c, source, device)


def match_batch(batch, values, rng_before, epoch, step, total, device, data):
    from c3t_kd_cross_initialization.common import batch_match
    from c3t_stagea1_top3.common import MATCH_FIELDS
    from concept_consistent_reweight.audit import tensor_sha
    match = batch_match(batch, values, rng_before, epoch, step, total, device)
    ref = data["kd_receipts"][total]
    require(all(str(match[k]) == ref[k] for k in MATCH_FIELDS), "inputs/RNG differ from historical C3T-KD at step " + str(total + 1))
    target_sha = tensor_sha(values["external_logits"])
    require(target_sha == ref[data["target_field"]], "actual-view external teacher targets differ")
    return dict(**match, external_teacher_logits_sha256=target_sha)


def verify_gate(seed, p, out, data):
    require(not (out / "FAIL_LOCK.json").exists(), "failure lock present")
    gate = read_json(out / "TECHNICAL_PASS.json")
    require(gate["status"] == "PASS" and gate["protocol"] == PROTOCOL and gate["stagea_seed"] == seed
        and gate["formal_optimizer_updates"] == gate["optimizer_updates"] == 0
        and gate["RUN_sha256"] == sha(out / "RUN.json") and gate["preflight_sha256"] == sha(out / "PREFLIGHT_PASS.json")
        and gate["input_contract"] == data["meta"] and gate["targets_sha256"] == p["teacher_targets_sha256"]
        and gate["joint_conflict_evidence_replayed"] and gate["all_required_checks_passed"]
        and not gate["VAL_opened"] and not gate["TEST_opened"], "new unchanged projection technical PASS required")
    return gate


def verify_paired_gates(seed, p, out):
    """No formal endpoint starts until both initialization-specific numerical checks really passed."""
    other = PACKAGE / "runs" / ("stagea" + str(1 - seed) + "_ft0")
    require((other / "TECHNICAL_PASS.json").exists() and not (other / "FAIL_LOCK.json").exists(),
            "both new initialization-specific technical checks must pass before ANY formal training")
    gate = read_json(other / "TECHNICAL_PASS.json")
    require(gate["status"] == "PASS" and gate["protocol"] == PROTOCOL and gate["stagea_seed"] == 1 - seed
        and gate["finetune_seed"] == 0 and gate["formal_optimizer_updates"] == gate["optimizer_updates"] == 0
        and gate["RUN_sha256"] == sha(other / "RUN.json") and gate["preflight_sha256"] == sha(other / "PREFLIGHT_PASS.json")
        and read_json(other / "RUN.json")["source_sha256"] == read_json(out / "RUN.json")["source_sha256"]
        and gate["targets_sha256"] == p["teacher_targets_sha256"] and gate["joint_conflict_evidence_replayed"]
        and gate["all_required_checks_passed"] and not gate["VAL_opened"] and not gate["TEST_opened"], "paired new technical gate changed")


def fail(out, stage, error):
    name = "FAIL_" + stage + "_" + str(time.time_ns()) + ".json"
    json_new(out / name, dict(status="STOPPED", error=repr(error), traceback=traceback.format_exc(), no_auto_retry=True))
    if not (out / "FAIL_LOCK.json").exists():
        json_new(out / "FAIL_LOCK.json", dict(status="STOP", first_failure=name, preserve_all_records=True))
