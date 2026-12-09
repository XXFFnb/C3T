"""StageA0 identities and independent certification; no old KD/student run is initialized."""
import csv
import os
from pathlib import Path
import sys
import time
import traceback
from rced.method import sha, read_json, json_new, csv_new, npz_new
from c3t_stagea1.common import stable_json, owner_device
from c3t_stagea1_top3.common import MATCH_FIELDS, scope_and_optimizer
from c3t_strong_teacher_kd.guard import Guard

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "c3t-kd-cross-initialization-stagea0-ft0-v1"
ARMS = ("A", "B")
FILES = ("__init__.py", "run.py", "common.py", "method.py", "check.py", "train.py", "evaluate.py", "protocol.json", "README_RUN_BY_OWNER.md")
REPORT = "C3T_KD_CROSS_INITIALIZATION_PREFLIGHT.md"


def require(value, message):
    if not bool(value):
        raise RuntimeError("CROSS_INITIALIZATION_KD_STOP: " + message)


def setup():
    p = read_json(PACKAGE / "protocol.json")
    require(p["protocol"] == PROTOCOL and p["arms"] == list(ARMS) and p["arm_mapping"] == {"A": "B_KD", "B": "C3T_KD"}
        and (p["stagea_seed"], p["finetune_seed"]) == (0, 0)
        and (p["epochs"], p["steps_per_epoch"], p["total_updates"], p["fixed_epoch"]) == (20, 75, 1500, 20)
        and (p["kd_temperature"], p["kd_weight"], p["c3t_weight"], p["top_k"]) == (2, 1., .1, 3)
        and p["kd_T_squared"] and p["kd_views"] == "mean_of_two_actual_views_class_sum"
        and p["initial_kl_teacher"] == "same_frozen_StageA0_epoch100"
        and p["duplicate_exclude_ids"] == ["3310"] and p["new_student_parameters"] == 0
        and not any(p[k] for k in ("TEST_access", "VAL_selection", "teacher_filtering", "gradient_rescaling")), "fixed protocol changed")
    require(p["initial_checkpoint_sha256"] == "84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c"
        and p["stagea1_RUN_sha256"] == "e153bb56ea3ff7f1292bb1e316f55aef84ce6a0196447bd5de3cf0eb4064d236"
        and p["external_probe_sha256"] == "728ab0caadaa62d953a9ed3bbb026f2b19fc3df64fd85a4a82dd212e5bf538d9", "wrong fixed initialization/teacher/reference")
    require((p["historical_B_run"], p["historical_M_run"], p["stagea1_kd_run"], p["external_teacher_run"]) == (
        "dino_sscbe/runs/seed0", "multi_competitor_c3t/runs/stagea0_ft0123", "c3t_strong_teacher_kd/runs/stagea1_ft0", "rced/runs/seed0"), "reference path changed")
    c = read_json(ROOT / "dino_sscbe/protocol.json")
    ref = ROOT / p["stagea1_kd_run"]
    resolved = read_json(ref / "resolved_protocol.json")
    require(resolved["original_B"] == c, "successful KD and current B configuration differ")
    previous = resolved["experiment"]
    for key in ("kd_temperature", "kd_weight", "kd_T_squared", "kd_views", "top_k", "c3t_weight", "external_probe_sha256",
                "external_probe_state_sha256", "external_TRAIN_logits_sha256", "epochs", "steps_per_epoch", "total_updates"):
        require(previous[key] == p[key], "KD protocol differs from frozen StageA1: " + key)
    source = c["seed_sources"]["0"]
    require(source["checkpoint_sha256"] == p["initial_checkpoint_sha256"], "not certified StageA0 source")
    out = (ROOT / p["output"]).resolve()
    require(out == PACKAGE / "runs/stagea0_ft0", "output path changed")
    out.mkdir(parents=True, exist_ok=True)
    for variable, name in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"), ("XDG_CACHE_HOME", "xdg"),
                           ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TMPDIR", "tmp")):
        path = out / ".cache" / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    os.environ["XFORMERS_DISABLED"] = "1"
    sys.path.insert(0, str(ROOT / "cem"))
    return p, c, source, ref, out


def access_paths(p, c, source, ref):
    old_registry = read_json(ref / "RUN.json")["source_sha256"]  # fixed metadata only, before numerical imports
    allowed = {ROOT / source[k] for k in ("checkpoint", "provenance", "permission_reference")}
    allowed.update(ROOT / x for x in (c["train"], c["image_reference"], "dino_sscbe/protocol.json", "c3t/protocol.json",
        "multi_competitor_c3t/protocol.json", REPORT))
    allowed.update(PACKAGE / x for x in FILES)
    allowed.update(ROOT / x for x in old_registry)
    allowed.update(ref / "source_snapshot" / x for x in old_registry)
    for run in (p["historical_B_run"], p["historical_M_run"]):
        base = ROOT / run
        allowed.update(base / x for x in ("RUN.json", "ALL_TRAINING_COMPLETE.json", "TRAIN_manifest.csv", "concept_order.json",
            "TRAIN_L_attributes.npz", "TRAIN_L_attribute_members.csv", "TRAIN_L_class_attributes.csv", "TRAIN_INPUTS.json",
            "TRAIN_DINO_views.npz", "TRAIN_DINO_cache_audit.json", "TRAIN_schedule.npz", "TRAIN_schedule_audit.json", "student_environment.json"))
        endpoint = base / ("B" if run == p["historical_B_run"] else "finetune_seed0/M")
        allowed.update(endpoint / x for x in ("model_epoch20.pt", "training_audit.json", "batch_receipts.csv"))
        for name in ("dino_sscbe/train.py", "multi_competitor_c3t/train.py"):
            allowed.add(ROOT / name)
            allowed.add(base / "source_snapshot" / name)
    allowed.update(ref / x for x in ("RUN.json", "resolved_protocol.json", "ALL_TRAINING_COMPLETE.json", "TECHNICAL_PASS.json",
        "TEACHER_TARGETS_AUDIT.json", "TRAIN_TEACHER_logits_two_views.npz", "TRAIN_manifest.csv", "concept_order.json"))
    for arm in ("B_KD", "C3T_KD"):
        allowed.update(ref / arm / x for x in ("model_epoch20.pt", "training_audit.json", "batch_receipts.csv"))
    teacher = ROOT / p["external_teacher_run"]
    allowed.update(teacher / x for x in ("TRAIN_manifest.csv", "teacher/assets/official_identity.json", "teacher/assets/dinov2_vitb14_pretrain.pth",
        "teacher/assets/repo/LICENSE", "teacher/train_features_audit.json", "teacher/probe_started.json", "teacher/probe_audit.json",
        "teacher/probe_epoch100.pt", "teacher/TRAIN_features.npz", "teacher/TRAIN_logits.npz"))
    final = {ROOT / c["val"], ref / "FINAL_VAL_COMPLETE.json"}
    final.update(ref / "evaluation" / x for x in ("VAL_predictions.npz", "VAL_metrics.csv", "VAL_manifest.csv", "EVALUATION_AUDIT.json"))
    final.update(ROOT / p["historical_B_run"] / "evaluation" / x for x in ("VAL_DINO_features.npz", "VAL_DINO_cache_audit.json"))
    return allowed, final


def register(p, c, source, ref, out):
    require(sha(ref / "RUN.json") == p["stagea1_RUN_sha256"], "successful StageA1 KD registry changed")
    inherited = read_json(ref / "RUN.json")["source_sha256"]
    for name, digest in inherited.items():
        require(sha(ROOT / name) == digest == sha(ref / "source_snapshot" / name), "executed KD source changed: " + name)
    values = dict(inherited)
    for run, name in ((p["historical_B_run"], "dino_sscbe/train.py"), (p["historical_M_run"], "multi_competitor_c3t/train.py")):
        origin = ROOT / run
        digest = read_json(origin / "RUN.json")["source_sha256"][name]
        require(sha(ROOT / name) == digest == sha(origin / "source_snapshot" / name), "historical training source changed")
        values[name] = digest
    values.update({"c3t_kd_cross_initialization/" + name: sha(PACKAGE / name) for name in FILES})
    values[REPORT] = sha(ROOT / REPORT)
    record = dict(protocol=PROTOCOL, stagea_seed=0, finetune_seed=0, source_sha256=values,
        initialization_and_base_KL_teacher_sha256=source["checkpoint_sha256"], inherited_KD_RUN_sha256=p["stagea1_RUN_sha256"])
    resolved = dict(experiment=p, original_B=c, source=source)
    if (out / "RUN.json").exists():
        require(read_json(out / "RUN.json") == record and read_json(out / "resolved_protocol.json") == resolved, "registered source/config changed")
    else:
        require(all(x.name in {".cache", "access_audits"} for x in out.iterdir()), "unregistered partial output")
        for name in values:
            target = out / "source_snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write((ROOT / name).read_bytes())
        json_new(out / "resolved_protocol.json", resolved)
        json_new(out / "RUN.json", record)


def targets_reference(p, ref, data):
    from c3t_strong_teacher_kd.teacher import load_targets
    gate = read_json(ref / "TECHNICAL_PASS.json")
    done = read_json(ref / "ALL_TRAINING_COMPLETE.json")
    require(gate["status"] == "PASS" and gate["optimizer_updates"] == 0 and gate["RUN_sha256"] == p["stagea1_RUN_sha256"]
        and not gate["VAL_opened"] and not gate["TEST_opened"]
        and sha(ref / "TEACHER_TARGETS_AUDIT.json") == gate["targets_audit_sha256"] == p["stagea1_targets_audit_sha256"]
        and sha(ref / "TRAIN_TEACHER_logits_two_views.npz") == gate["targets_sha256"] == done["targets_sha256"] == p["stagea1_targets_sha256"]
        and done["status"] == "COMPLETE" and done["RUN_sha256"] == p["stagea1_RUN_sha256"], "unchanged teacher target certification required")
    for arm in ("B_KD", "C3T_KD"):
        audit = read_json(ref / arm / "training_audit.json")
        require(sha(ref / arm / "training_audit.json") == done["training_audit_sha256"][arm]
            and audit["status"] == "COMPLETE" and audit["stagea_seed"] == 1 and audit["finetune_seed"] == 0
            and audit["epoch"] == 20 and audit["optimizer_updates"] == 1500
            and audit["targets_sha256"] == p["stagea1_targets_sha256"] and audit["teacher_identity"] == data["teacher_identity"]
            and audit["RUN_sha256"] == p["stagea1_RUN_sha256"]
            and audit["initial_checkpoint_sha256"] == "c5328b6edef10b7dadfcdab0051dc0a6e03d70e8eab10b4a99e08ce072c3f626"
            and audit["technical_gate_sha256"] == sha(ref / "TECHNICAL_PASS.json") and not audit["VAL_opened"] and not audit["TEST_opened"]
            and audit["checkpoint_sha256"] == done["checkpoint_sha256"][arm] == p["stagea1_" + arm + "_sha256"]
            and sha(ref / arm / "model_epoch20.pt") == audit["checkpoint_sha256"]
            and sha(ref / arm / "batch_receipts.csv") == audit["batch_receipts_sha256"], "StageA1 frozen endpoint identity differs")
    previous_A = _read_receipts(ref / "B_KD/batch_receipts.csv")
    previous_B = _read_receipts(ref / "C3T_KD/batch_receipts.csv")
    for a, b in zip(previous_A, previous_B):
        require(all(a[k] == b[k] for k in MATCH_FIELDS)
            and a["external_teacher_logits_sha256"] == b["external_teacher_logits_sha256"], "original StageA1 KD arms were not strictly paired")
    return load_targets(ref, data)


def prepare(p, c, source, ref, out, guard):
    import numpy as np
    from rced.method import load_train
    from dino_sscbe.method import load_feature_cache
    from c3t.method import attributes
    from c3t_strong_teacher_kd.teacher import metadata
    require(not (out / "FAIL_LOCK.json").exists(), "prior FAIL lock; preserve records")
    register(p, c, source, ref, out)
    require(sha(ROOT / source["checkpoint"]) == p["initial_checkpoint_sha256"], "StageA0 checkpoint differs")
    provenance = read_json(ROOT / source["provenance"])
    require(provenance["status"] == "COMPLETE" and provenance["seed"] == 0 and provenance["completed_epochs"] == 100
        and provenance["optimizer_steps"] == 7400 and not provenance["historical_checkpoint_loaded"] and not provenance["test_accessed"], "not legitimate clean StageA0")
    rows, labels, legal, targets, names = load_train(c, source, guard, out)
    attrs, attr_audit = attributes(out, c, source, rows, labels, legal, targets)
    origin, multi = ROOT / p["historical_B_run"], ROOT / p["historical_M_run"]
    cache, cache_audit = load_feature_cache(origin, c, rows, labels)
    schedule_audit = read_json(origin / "TRAIN_schedule_audit.json")
    require(sha(origin / "TRAIN_schedule.npz") == schedule_audit["sha256"], "TRAIN schedule changed")
    with np.load(origin / "TRAIN_schedule.npz", allow_pickle=False) as archive:
        schedule = archive["schedule"].copy()
    require(schedule.shape == (20, 4796) and schedule.dtype == np.int64, "FT0 schedule layout")
    for order in schedule:
        np.testing.assert_array_equal(np.sort(order), np.arange(4796))
    audits, receipts = {}, {}
    for name, directory in (("B", origin / "B"), ("M", multi / "finetune_seed0/M")):
        a = read_json(directory / "training_audit.json")
        require(sha(directory / "training_audit.json") == p["historical_" + name + "_audit_sha256"]
            and sha(directory / "model_epoch20.pt") == a["checkpoint_sha256"] == p["historical_" + name + "_checkpoint_sha256"]
            and sha(directory / "batch_receipts.csv") == a["batch_receipts_sha256"]
            and a["status"] == "COMPLETE" and a["arm"] == name and a["epoch"] == 20 and a["optimizer_updates"] == 1500
            and a["initial_checkpoint_sha256"] == source["checkpoint_sha256"] and not a["VAL_opened"] and not a["TEST_opened"]
            and a["cache_sha256"] == cache_audit["cache_sha256"] and a["schedule_sha256"] == schedule_audit["sha256"], "frozen StageA0 B/M contract differs")
        with (directory / "batch_receipts.csv").open(newline="", encoding="utf-8") as stream:
            receipts[name] = list(csv.DictReader(stream))
        require(len(receipts[name]) == 1500, "incomplete reference receipts")
        audits[name] = a
    require(audits["M"]["stagea_seed"] == 0 and audits["M"]["finetune_seed"] == 0 and audits["M"]["top_k"] == 3 and audits["M"]["extra_weight"] == .1, "wrong M seed/objective")
    for key in ("initial_state_sha256", "adapter_initial_sha256", "scope_sha256", "trainable_count", "data_receipts"):
        require(audits["B"][key] == audits["M"][key], "historical B/M differ: " + key)
    for b, m in zip(receipts["B"], receipts["M"]):
        require(all(b[k] == m[k] for k in MATCH_FIELDS), "historical B/M input/RNG differs")
    for name in ("TRAIN_manifest.csv", "concept_order.json", "TRAIN_L_attributes.npz", "TRAIN_L_attribute_members.csv", "TRAIN_L_class_attributes.csv"):
        require(sha(out / name) == sha(multi / name), "StageA0 L permission/concept order differs: " + name)
    own_order = read_json(out / "concept_order.json")["slots"]
    previous_order = read_json(ref / "concept_order.json")["slots"]
    fields = ("native_slot", "raw_attribute_id_one_based", "name")
    require(len(own_order) == len(previous_order) == 112
        and [[s[k] for k in fields] for s in own_order] == [[s[k] for k in fields] for s in previous_order],
        "StageA0/StageA1 native concept-slot semantics differ")
    old_audit = read_json(ref / "B_KD/training_audit.json")
    old_meta = old_audit["original_input_contract"]
    meta = dict(stagea_seed=0, finetune_seed=0, initial_checkpoint_sha256=source["checkpoint_sha256"],
        manifest_sha256=sha(out / "TRAIN_manifest.csv"), cache_sha256=cache_audit["cache_sha256"],
        schedule_sha256=schedule_audit["sha256"], attributes_sha256=attr_audit["attributes_sha256"], expected_environment=cache_audit["environment"])
    for key in ("manifest_sha256", "cache_sha256", "schedule_sha256", "attributes_sha256", "expected_environment"):
        require(meta[key] == old_meta[key], "StageA0/StageA1 common input differs: " + key)
    for b, previous in zip(receipts["B"], _read_receipts(ref / "B_KD/batch_receipts.csv")):
        require(all(b[k] == previous[k] for k in MATCH_FIELDS), "cross-initialization inputs/RNG differ")
    data = dict(source=source, rows=rows, labels=labels, legal=legal, targets=targets, names=names, cache=cache,
        schedule=schedule, attrs=attrs, meta=meta, baseline=audits["B"], reference_receipts=receipts)
    data["teacher_identity"] = metadata(p, c, out, rows, labels)
    data["teacher_targets"] = targets_reference(p, ref, data)
    stable_json(out / "INPUT_CONTRACT.json", meta)
    reference = dict(source_run=p["stagea1_kd_run"], targets_sha256=p["stagea1_targets_sha256"], targets_audit_sha256=p["stagea1_targets_audit_sha256"],
        identical_external_teacher_and_views=True, old_student_technical_gate_not_reused_as_new_gate=True)
    stable_json(out / "TEACHER_TARGET_REFERENCE.json", reference)
    guard.clean()
    stable_json(out / "PREFLIGHT_PASS.json", dict(status="PASS_TRAIN_METADATA", RUN_sha256=sha(out / "RUN.json"),
        input_contract=meta, teacher_identity=data["teacher_identity"], target_reference=reference, model_loaded=False, VAL_opened=False, TEST_opened=False))
    return data


def _read_receipts(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 1500, "StageA1 receipt count differs")
    return rows


def make_student(c, source, device):
    from dino_sscbe.method import make_student as original
    return original(c, source, "B", device)  # the original factory strictly restores seed0


def batch_match(batch, values, before_rng, epoch, step, total, device):
    from rced.method import rng_sha
    from concept_consistent_reweight.audit import array_sha, tensor_sha
    return dict(epoch=epoch, step=step, global_step=total + 1, images=len(batch["index"]), L_images=int(batch["L"].sum()),
        flipped_secondary_images=int(values["flips"].sum()), indices_sha256=array_sha(batch["index"].numpy()),
        view_seeds_sha256=array_sha(batch["view_seeds"].numpy()), primary_pixels_sha256=tensor_sha(batch["primary"]),
        secondary_pixels_sha256=tensor_sha(batch["secondary"]), flip_mask_sha256=tensor_sha(values["flips"]),
        DINO_actual_two_view_features_sha256=tensor_sha(values["hD"]), rng_before_sha256=before_rng, rng_after_sha256=rng_sha(device))


def verify_gate(out, p):
    require(not (out / "FAIL_LOCK.json").exists(), "FAIL lock present")
    gate = read_json(out / "TECHNICAL_PASS.json")
    require(gate["status"] == "PASS" and gate["optimizer_updates"] == 0 and gate["stagea_seed"] == 0
        and gate["RUN_sha256"] == sha(out / "RUN.json") and gate["preflight_sha256"] == sha(out / "PREFLIGHT_PASS.json")
        and gate["teacher_targets_sha256"] == p["stagea1_targets_sha256"] and not gate["VAL_opened"] and not gate["TEST_opened"], "new StageA0 technical gate absent/changed")
    return gate


def fail(out, stage, error):
    name = "FAIL_" + stage + "_" + str(time.time_ns()) + ".json"
    json_new(out / name, dict(status="STOPPED", error=repr(error), traceback=traceback.format_exc(), no_auto_retry=True))
    if not (out / "FAIL_LOCK.json").exists():
        json_new(out / "FAIL_LOCK.json", dict(status="STOP", first_failure=name))
