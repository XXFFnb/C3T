"""Immutable run registration and reuse of certified StageA1 inputs/factories."""
import csv
import json
import os
from pathlib import Path
import sys
import time
import traceback

from rced.method import sha, read_json, json_new, csv_new, npz_new
from c3t_stagea1.common import stable_json, train_inputs, source1, make_student1, owner_device
from c3t_stagea1_top3.common import DEPENDENCIES, MATCH_FIELDS, scope_and_optimizer

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "c3t-strong-teacher-kd-stagea1-ft0-v1"
ARMS = ("B_KD", "C3T_KD")
FILES = ("__init__.py", "run.py", "guard.py", "common.py", "teacher.py", "method.py", "check.py",
         "train.py", "evaluate.py", "protocol.json", "README_RUN_BY_OWNER.md")
DOCS = ("C3T_STRONG_TEACHER_KD_PREFLIGHT.md", "C3T_STRONG_TEACHER_KD_IMPLEMENTATION_AUDIT.md")
TOP3_FILES = ("c3t_stagea1_top3/common.py", "c3t_stagea1_top3/train.py",
              "c3t_stagea1_top3/check.py", "c3t_stagea1_top3/evaluate.py", "c3t_stagea1_top3/protocol.json")
MULTI_FILES = ("c3t_finetune_seeds/method.py", "multi_competitor_c3t/method.py", "multi_competitor_c3t/objective.py",
               "multi_competitor_c3t/check.py", "multi_competitor_c3t/protocol.json")
TEACHER_FILES = ("rced/train_teacher_probe.py", "rced/extract_teacher_features.py", "rced/method.py", "rced/protocol.json")
SOURCE_PATHS = tuple(dict.fromkeys(DEPENDENCIES + TOP3_FILES + MULTI_FILES + TEACHER_FILES))


def require(value, message):
    if not bool(value):
        raise RuntimeError("STRONG_TEACHER_KD_STOP: " + message)


def setup():
    p = read_json(PACKAGE / "protocol.json")
    require(p["protocol"] == PROTOCOL and p["arms"] == list(ARMS)
        and (p["stagea_seed"], p["finetune_seed"]) == (1, 0)
        and (p["epochs"], p["steps_per_epoch"], p["total_updates"], p["fixed_epoch"]) == (20, 75, 1500, 20)
        and (p["kd_temperature"], p["kd_weight"], p["top_k"], p["c3t_weight"]) == (2, 1., 3, .1)
        and p["kd_T_squared"] and p["kd_views"] == "mean_of_two_actual_views_class_sum"
        and p["initial_kl_teacher"] == "same_frozen_StageA1_epoch100"
        and not any(p[k] for k in ("teacher_filtering", "gradient_rescaling", "TEST_access", "VAL_selection"))
        and p["new_student_parameters"] == 0 and p["primary_goal_pp"] == 1.
        and p["duplicate_exclude_ids"] == ["3310"], "approved fixed protocol differs")
    require(p["reference_stagea1"] == "c3t_stagea1/runs/stagea1_ft0"
        and p["reference_top3"] == "c3t_stagea1_top3/runs/stagea1_ft0"
        and p["external_teacher_run"] == "rced/runs/seed0", "unregistered reference location")
    require(p["initial_checkpoint_sha256"] == "c5328b6edef10b7dadfcdab0051dc0a6e03d70e8eab10b4a99e08ce072c3f626"
        and p["external_probe_sha256"] == "728ab0caadaa62d953a9ed3bbb026f2b19fc3df64fd85a4a82dd212e5bf538d9"
        and p["reference_M_checkpoint_sha256"] == "fda90896a69c8052b7d0db8644aec2ec4e607fe94a1b9271004ea72d0e3714d1",
        "frozen initialization/teacher/primary reference changed")
    old = read_json(ROOT / "c3t_stagea1/protocol.json")
    c = read_json(ROOT / "dino_sscbe/protocol.json")
    ref, top = ROOT / p["reference_stagea1"], ROOT / p["reference_top3"]
    require(read_json(ref / "resolved_protocol.json") == dict(plan=old, original_B=c), "original StageA1/B protocol changed")
    f = old["finetune"]
    for key in ("epochs", "batch_size", "steps_per_epoch", "total_updates", "num_workers", "drop_last",
                "native_lr", "head_lr", "adapter_lr", "teacher_weight", "teacher_temperature",
                "concept_weight", "betas", "eps", "weight_decay"):
        require(f[key] == c[key], "original F0/B configuration mismatch: " + key)
    require((f["native_lr"], f["head_lr"], f["adapter_lr"], f["teacher_weight"], f["teacher_temperature"],
             f["concept_weight"], f["extra_C3T_weight"]) == (1e-5, 1e-4, 1e-4, .05, 1, .1, .1), "original losses/lr changed")
    out = (ROOT / p["output"]).resolve()
    require(out == PACKAGE / "runs/stagea1_ft0", "output location changed")
    out.mkdir(parents=True, exist_ok=True)
    for variable, name in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"), ("XDG_CACHE_HOME", "xdg"),
                           ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TMPDIR", "tmp")):
        path = out / ".cache" / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    os.environ["XFORMERS_DISABLED"] = "1"
    sys.path.insert(0, str(ROOT / "cem"))
    return p, old, c, ref, top, out


def access_paths(p, old, c, ref, top):
    origin = ROOT / old["pins"]["dino_source"]
    teacher = ROOT / p["external_teacher_run"]
    allowed = {ROOT / x for x in (c["train"], c["image_reference"], old["pins"]["permission"],
        "c3t_stagea1/protocol.json", "dino_sscbe/protocol.json", "c3t/protocol.json",
        "concept_consistent_reweight/reference/F0_protocol.json", *DOCS)}
    allowed.update(PACKAGE / n for n in FILES)
    allowed.update(ROOT / n for n in SOURCE_PATHS)
    allowed.update(origin / n for n in ("TRAIN_manifest.csv", "TRAIN_DINO_views.npz", "TRAIN_DINO_cache_audit.json",
        "TRAIN_schedule.npz", "TRAIN_schedule_audit.json"))
    names = ("RUN.json", "resolved_protocol.json", "ALL_TRAINING_COMPLETE.json", "FINETUNE_INPUTS.json",
        "TRAIN_manifest.csv", "concept_order.json", "TRAIN_L_attribute_members.csv", "TRAIN_L_class_attributes.csv",
        "TRAIN_L_attributes.npz", "stagea/PROVENANCE.json", "stagea/clean_sscbm_seed1_final_epoch100.pt")
    allowed.update(ref / n for n in names)
    for arm in ("B", "D"):
        allowed.update(ref / arm / n for n in ("model_epoch20.pt", "training_audit.json", "batch_receipts.csv"))
    allowed.update(top / n for n in ("RUN.json", "resolved_protocol.json", "TRAINING_COMPLETE.json", "FINETUNE_INPUTS.json",
        "TRAIN_manifest.csv", "concept_order.json", "TRAIN_L_attribute_members.csv", "TRAIN_L_class_attributes.csv", "TRAIN_L_attributes.npz",
        "M/model_epoch20.pt", "M/training_audit.json", "M/batch_receipts.csv"))
    allowed.update(teacher / n for n in ("RUN.json", "resolved_protocol.json", "TRAIN_manifest.csv", "train_identity.json",
        "teacher/assets/official_identity.json", "teacher/assets/dinov2_vitb14_pretrain.pth", "teacher/assets/repo/LICENSE",
        "teacher/train_features_audit.json", "teacher/probe_started.json", "teacher/probe_audit.json",
        "teacher/TRAIN_features.npz", "teacher/TRAIN_logits.npz", "teacher/probe_epoch100.pt"))
    historical = ROOT / "multi_competitor_c3t/runs/stagea0_ft0123"
    allowed.add(historical / "RUN.json")
    for directory in (ref, top, historical, teacher):
        allowed.update(directory / "source_snapshot" / name for name in SOURCE_PATHS)
    final = {ROOT / c["val"]}
    final.update(origin / "evaluation" / n for n in ("VAL_DINO_features.npz", "VAL_DINO_cache_audit.json"))
    for directory in (ref, top):
        final.add(directory / "FINAL_VAL_COMPLETE.json")
        final.update(directory / "evaluation" / n for n in ("VAL_predictions.npz", "VAL_manifest.csv", "VAL_metrics.csv",
            "EVALUATION_AUDIT.json", "REPORT_RECOVERY.json"))
    return allowed, final


def register(p, old, c, ref, top, out):
    packs = ((ref, DEPENDENCIES), (top, TOP3_FILES),
        (ROOT / "multi_competitor_c3t/runs/stagea0_ft0123", MULTI_FILES),
        (ROOT / p["external_teacher_run"], TEACHER_FILES))
    values = {}
    for directory, names in packs:
        registry = read_json(directory / "RUN.json")["source_sha256"]
        for name in names:
            digest = sha(ROOT / name)
            require(digest == registry[name] == sha(directory / "source_snapshot" / name), "historical source changed: " + name)
            if name in values:
                require(values[name] == digest, "historical versions disagree: " + name)
            values[name] = digest
    # Dependency-only import isolation helper: no TTA run is opened or altered.
    values["c3t_fixed_tta/import_boundary.py"] = sha(ROOT / "c3t_fixed_tta/import_boundary.py")
    values.update({"c3t_strong_teacher_kd/" + name: sha(PACKAGE / name) for name in FILES})
    values.update({name: sha(ROOT / name) for name in DOCS})
    record = dict(protocol=PROTOCOL, source_sha256=values, stagea_seed=1, finetune_seed=0,
        initial_kl_teacher="same frozen StageA1 epoch100", external_teacher_probe_sha256=p["external_probe_sha256"])
    resolved = dict(experiment=p, original_StageA1=old, original_B=c)
    if (out / "RUN.json").exists():
        require(read_json(out / "RUN.json") == record and read_json(out / "resolved_protocol.json") == resolved,
                "registered source/config changed; preserve RUN and stop")
    else:
        require(all(path.name in {".cache", "access_audits"} for path in out.iterdir()), "unregistered partial output")
        for name in values:
            target = out / "source_snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write((ROOT / name).read_bytes())
        json_new(out / "resolved_protocol.json", resolved)
        json_new(out / "RUN.json", record)
    return record


def reference_training(p, ref, top, source):
    complete = read_json(ref / "ALL_TRAINING_COMPLETE.json")
    m_complete = read_json(top / "TRAINING_COMPLETE.json")
    audits, receipts, identities = {}, {}, {}
    for name, directory in (("B", ref / "B"), ("M", top / "M")):
        require(sha(directory / "model_epoch20.pt") == p["reference_" + name + "_checkpoint_sha256"]
            and sha(directory / "training_audit.json") == p["reference_" + name + "_audit_sha256"], "frozen reference changed: " + name)
        a = read_json(directory / "training_audit.json")
        require(a["status"] == "COMPLETE" and a["arm"] == name and a["stagea_seed"] == 1 and a["finetune_seed"] == 0
            and a["epoch"] == 20 and a["optimizer_updates"] == 1500 and not a["VAL_opened"] and not a["TEST_opened"]
            and a["initial_checkpoint_sha256"] == source["checkpoint_sha256"]
            and sha(directory / "batch_receipts.csv") == a["batch_receipts_sha256"], "reference budget/input identity invalid")
        with (directory / "batch_receipts.csv").open(newline="", encoding="utf-8") as stream:
            receipts[name] = list(csv.DictReader(stream))
        require(len(receipts[name]) == 1500, "reference receipts incomplete")
        audits[name] = a
        identities[name] = {n: sha(directory / n) for n in ("model_epoch20.pt", "training_audit.json", "batch_receipts.csv")}
    require(complete["status"] == m_complete["status"] == "COMPLETE"
        and complete["checkpoint_sha256"]["B"] == p["reference_B_checkpoint_sha256"]
        and complete["training_audit_sha256"]["B"] == p["reference_B_audit_sha256"]
        and m_complete["checkpoint_sha256"] == p["reference_M_checkpoint_sha256"]
        and m_complete["training_audit_sha256"] == p["reference_M_audit_sha256"], "reference completion binding differs")
    for b, m in zip(receipts["B"], receipts["M"]):
        require(all(b[k] == m[k] for k in MATCH_FIELDS), "historical B/M inputs/RNG not paired")
    return audits, receipts, identities


def prepare(p, old, c, ref, top, out, guard):
    from c3t_stagea1.finetune import inputs
    from .teacher import metadata
    require(not (out / "FAIL_LOCK.json").exists(), "prior FAIL lock; preserve records and request review")
    register(p, old, c, ref, top, out)
    source = source1(old, ref)
    require(source["checkpoint_sha256"] == p["initial_checkpoint_sha256"], "not frozen StageA1")
    audits, receipts, identities = reference_training(p, ref, top, source)
    rows, labels, legal, targets, names = train_inputs(old, c, out, guard)
    cache, schedule, attrs, meta = inputs(old, c, out, rows, labels, legal, targets, source)
    require(meta == audits["B"]["input_identity"] == audits["M"]["original_input_contract"]
        == read_json(ref / "FINETUNE_INPUTS.json"), "new input contract differs from historical endpoints")
    for name in ("TRAIN_manifest.csv", "concept_order.json", "TRAIN_L_attribute_members.csv",
                 "TRAIN_L_class_attributes.csv", "TRAIN_L_attributes.npz"):
        require(sha(out / name) == sha(ref / name) == sha(top / name), "TRAIN permission/concept artifact differs: " + name)
    for key in ("initial_state_sha256", "scope_sha256", "adapter_initial_sha256", "trainable_count", "data_receipts"):
        require(audits["B"][key] == audits["M"][key], "historical B/M contract differs: " + key)
    teacher_identity = metadata(p, c, out, rows, labels)
    guard.clean()
    record = dict(status="PASS_TRAIN_ONLY_PREFLIGHT", RUN_sha256=sha(out / "RUN.json"),
        original_input_contract=meta, reference_artifacts=identities, teacher_identity=teacher_identity,
        StageA1_init_and_KL_teacher_sha256=source["checkpoint_sha256"], model_loaded=False,
        VAL_opened=False, TEST_opened=False)
    stable_json(out / "PREFLIGHT_PASS.json", record)
    return dict(source=source, rows=rows, labels=labels, legal=legal, targets=targets, names=names,
        cache=cache, schedule=schedule, attrs=attrs, meta=meta, baseline=audits["M"],
        reference_audits=audits, reference_receipts=receipts, teacher_identity=teacher_identity)


def verify_gate(out):
    require(not (out / "FAIL_LOCK.json").exists(), "FAIL lock present")
    gate = read_json(out / "TECHNICAL_PASS.json")
    require(gate["status"] == "PASS" and gate["optimizer_updates"] == 0 and not gate["VAL_opened"] and not gate["TEST_opened"]
        and gate["RUN_sha256"] == sha(out / "RUN.json") and gate["preflight_sha256"] == sha(out / "PREFLIGHT_PASS.json")
        and gate["targets_audit_sha256"] == sha(out / "TEACHER_TARGETS_AUDIT.json")
        and gate["targets_sha256"] == sha(out / "TRAIN_TEACHER_logits_two_views.npz"), "technical gate absent/changed")
    return gate


def fail(out, stage, error):
    name = "FAIL_" + stage + "_" + str(time.time_ns()) + ".json"
    json_new(out / name, dict(status="STOPPED", error=repr(error), traceback=traceback.format_exc(), no_auto_retry=True))
    if not (out / "FAIL_LOCK.json").exists():
        json_new(out / "FAIL_LOCK.json", dict(status="STOP", first_failure=name, preserve_all_records=True))
