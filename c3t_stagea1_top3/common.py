"""Owner-only immutable registration and TRAIN permissions; no old run is initialized or written."""
import sys
sys.dont_write_bytecode = True
import csv
import json
import os
from pathlib import Path

from c3t_stagea1.common import (Guard as StageA1Guard, require, sha, read_json, json_new, csv_new,
    npz_new, stable_json, train_inputs, source1, make_student1, owner_device)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "c3t-stagea1-top3-ft0-fixed-v1"
FILES = ("__init__.py", "common.py", "train.py", "check.py", "evaluate.py", "protocol.json", "README_RUN_BY_OWNER.md")
MATCH_FIELDS = ("epoch", "step", "global_step", "images", "L_images", "flipped_secondary_images",
    "indices_sha256", "view_seeds_sha256", "primary_pixels_sha256", "secondary_pixels_sha256",
    "flip_mask_sha256", "DINO_actual_two_view_features_sha256", "rng_before_sha256", "rng_after_sha256")
DEPENDENCIES = ("models/sscbm.py", "models/cbm.py", "clean_baseline/sscbm.py", "clean_baseline/cub.py",
    "data/cub_loader.py", "train/utils.py", "utils.py", "cem/cem/metrics/accs.py", "rced/method.py",
    "concept_consistent_reweight/native.py", "concept_consistent_reweight/data.py",
    "concept_consistent_reweight/run.py", "concept_consistent_reweight/audit.py",
    "concept_consistent_reweight/evaluation.py", "concept_consistent_reweight/reference/F0_protocol.json",
    "dino_sscbe/method.py", "dino_sscbe/evaluate.py", "dino_sscbe/protocol.json",
    "c3t/method.py", "c3t/protocol.json", "c3t_stagea1/common.py", "c3t_stagea1/finetune.py", "c3t_stagea1/protocol.json")


def setup():
    p = read_json(PACKAGE / "protocol.json")
    require(p["protocol"] == PROTOCOL and p["stagea_seed"] == 1 and p["finetune_seed"] == 0
        and p["new_arms"] == ["M"] and p["reference_arm"] == "D" and p["top_k"] == 3
        and p["extra_weight"] == .1 and (p["epochs"], p["steps_per_epoch"], p["total_updates"]) == (20, 75, 1500)
        and p["new_parameters"] == 0 and not p["additional_Top1_loss"] and not p["norm_projection"]
        and not p["gradient_rescaling"] and not p["TEST_access"] and not p["VAL_selection"], "fixed protocol changed")
    reference = (ROOT / p["reference_run"]).resolve()
    require(reference == ROOT / "c3t_stagea1/runs/stagea1_ft0", "unregistered reference")
    resolved = read_json(reference / "resolved_protocol.json")
    old, c = resolved["plan"], resolved["original_B"]
    require(old["stagea_seed"] == 1 and old["finetune_seed"] == 0 and old["arms"] == ["B", "D"], "wrong original run")
    require(old == read_json(ROOT / "c3t_stagea1/protocol.json")
        and c == read_json(ROOT / "dino_sscbe/protocol.json"), "resolved StageA1/B protocol differs from its frozen source")
    out = (ROOT / p["output"]).resolve()
    require(out == PACKAGE / "runs/stagea1_ft0", "output path changed")
    out.mkdir(parents=True, exist_ok=True)
    for variable, name in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"),
                           ("XDG_CACHE_HOME", "xdg"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TMPDIR", "tmp")):
        path = out / ".cache" / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    # FT uses original num_workers=0: do not initialize the old run's short IPC directory.
    sys.path.insert(0, str(ROOT / "cem"))
    return p, old, c, reference, out


class Guard(StageA1Guard):
    def __init__(self, old, c, out, p, reference):
        super().__init__(old, c, out)
        # FT needs no StageA0 checkpoint, learned feature cache or KNN arrays.
        origin = ROOT / old["pins"]["dino_source"]
        self.allowed = {(ROOT / name).resolve() for name in (c["train"], c["image_reference"], old["pins"]["permission"],
            "dino_sscbe/protocol.json", "c3t/protocol.json", "concept_consistent_reweight/reference/F0_protocol.json",
            "rced/runs/seed0/teacher/assets/official_identity.json")}
        self.allowed.update((origin / name).resolve() for name in ("TRAIN_manifest.csv", "TRAIN_DINO_views.npz",
            "TRAIN_DINO_cache_audit.json", "TRAIN_schedule.npz", "TRAIN_schedule_audit.json"))
        for name in ("RUN.json", "resolved_protocol.json", "ALL_TRAINING_COMPLETE.json", "FINETUNE_INPUTS.json",
                     "FINETUNE_TECHNICAL_PASS.json", "TRAIN_manifest.csv", "concept_order.json",
                     "TRAIN_L_attribute_members.csv", "TRAIN_L_class_attributes.csv", "TRAIN_L_attributes.npz",
                     "stagea/PROVENANCE.json", "stagea/clean_sscbm_seed1_final_epoch100.pt",
                     "D/training_audit.json", "D/model_epoch20.pt", "D/batch_receipts.csv", "D/initialization_and_scope.json"):
            self.allowed.add((reference / name).resolve())
        historical = ROOT / p["historical_top3_run"]
        self.allowed.add((historical / "RUN.json").resolve())
        self.allowed.add((historical / "source_snapshot/multi_competitor_c3t/protocol.json").resolve())
        self.allowed.update((reference / "source_snapshot" / name).resolve() for name in DEPENDENCIES)
        for name in ("VAL_predictions.npz", "VAL_manifest.csv", "VAL_metrics.csv", "EVALUATION_AUDIT.json", "REPORT_RECOVERY.json"):
            self.final.add((reference / "evaluation" / name).resolve())

    def audit(self, event, args):
        if event == "open" and args and not isinstance(args[0], int):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.name.lower() in {"test.pkl", "test.npy", "test.npz"} or any(path.is_relative_to(ROOT / name) for name in (
                    "pce_sscbm_final_test", "pce_sscbm_final_test_results", "c3t_final_audit/runs/seed0/test_review")):
                self.deny(path)
        super().audit(event, args)


def registered_sources(p, reference):
    old = read_json(reference / "RUN.json")["source_sha256"]
    historical = ROOT / p["historical_top3_run"]
    mc = read_json(historical / "RUN.json")["source_sha256"]
    values = {}
    for name in DEPENDENCIES:
        require(sha(ROOT / name) == old[name] == sha(reference / "source_snapshot" / name), "original StageA1 dependency changed: " + name)
        values[name] = old[name]
    for name, key in (("multi_competitor_c3t/objective.py", "historical_objective_sha256"),
                      ("multi_competitor_c3t/check.py", "historical_check_sha256"),
                      ("multi_competitor_c3t/protocol.json", "historical_protocol_sha256")):
        require(sha(ROOT / name) == mc[name] == p[key] == sha(historical / "source_snapshot" / name),
                "executed Top-3 source differs: " + name)
        values[name] = p[key]
    for name in FILES:
        values["c3t_stagea1_top3/" + name] = sha(PACKAGE / name)
    values["C3T_STAGEA1_TOP3_PREFLIGHT.md"] = sha(ROOT / "C3T_STAGEA1_TOP3_PREFLIGHT.md")
    return values


def register(p, old, c, reference, out):
    values = registered_sources(p, reference)
    record = dict(protocol=PROTOCOL, stagea_seed=1, finetune_seed=0, source_sha256=values,
                  reference_D_retrained=False, TEST_opened=False)
    resolved = dict(experiment=p, original_StageA1=old, original_B=c)
    if (out / "RUN.json").exists():
        require(read_json(out / "RUN.json") == record and read_json(out / "resolved_protocol.json") == resolved,
                "registered implementation/config changed; do not rewrite RUN")
    else:
        require(all(path.name == ".cache" for path in out.iterdir()), "unregistered partial output")
        for name in values:
            target = out / "source_snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write((ROOT / name).read_bytes())
        json_new(out / "resolved_protocol.json", resolved)
        json_new(out / "RUN.json", record)
    return record


def prepare(p, old, c, reference, out, guard):
    from c3t_stagea1.finetune import inputs
    register(p, old, c, reference, out)
    source = source1(old, reference)
    require(source["checkpoint_sha256"] == p["initial_checkpoint_sha256"], "not frozen StageA1 epoch100")
    require(read_json(reference / "stagea/PROVENANCE.json")["independent_training"] is True,
            "StageA1 independent-training declaration absent")
    complete = read_json(reference / "ALL_TRAINING_COMPLETE.json")
    require(complete["status"] == "COMPLETE" and complete["checkpoint_sha256"]["D"] == p["reference_D_checkpoint_sha256"]
        and complete["training_audit_sha256"]["D"] == p["reference_D_training_audit_sha256"]
        and complete["initial_checkpoint_sha256"] == source["checkpoint_sha256"], "original D not complete")
    for name, key in (("D/model_epoch20.pt", "reference_D_checkpoint_sha256"),
                      ("D/training_audit.json", "reference_D_training_audit_sha256"),
                      ("D/batch_receipts.csv", "reference_D_batch_receipts_sha256")):
        require(sha(reference / name) == p[key], "frozen reference artifact changed: " + name)
    baseline = read_json(reference / "D/training_audit.json")
    require(baseline["status"] == "COMPLETE" and baseline["stagea_seed"] == 1 and baseline["finetune_seed"] == 0
        and baseline["epoch"] == 20 and baseline["optimizer_updates"] == 1500 and not baseline["VAL_opened"]
        and not baseline["TEST_opened"], "wrong reference D endpoint")
    rows, labels, legal, targets, names = train_inputs(old, c, out, guard)
    cache, schedule, attribute, meta = inputs(old, c, out, rows, labels, legal, targets, source)
    require(meta == baseline["input_identity"] == read_json(reference / "FINETUNE_INPUTS.json"), "D/M input identity mismatch")
    for name in ("TRAIN_manifest.csv", "concept_order.json", "TRAIN_L_attribute_members.csv", "TRAIN_L_class_attributes.csv", "TRAIN_L_attributes.npz"):
        require(sha(out / name) == sha(reference / name), "D/M TRAIN permissions/concept order differ: " + name)
    with (reference / "D/batch_receipts.csv").open(newline="", encoding="utf-8") as stream:
        receipts = list(csv.DictReader(stream))
    require(len(receipts) == 1500 and sum(int(row["L_images"]) for row in receipts) == 12000,
            "reference D batch budget differs")
    for index, receipt in enumerate(receipts):
        require(all(key in receipt for key in MATCH_FIELDS) and int(receipt["global_step"]) == index + 1
            and (int(receipt["epoch"]), int(receipt["step"])) == (index // 75 + 1, index % 75 + 1), "reference D receipt order")
    pins = {name: sha(reference / name) for name in ("RUN.json", "resolved_protocol.json", "ALL_TRAINING_COMPLETE.json",
        "stagea/PROVENANCE.json", "stagea/clean_sscbm_seed1_final_epoch100.pt", "D/training_audit.json",
        "D/model_epoch20.pt", "D/batch_receipts.csv")}
    stable_json(out / "PREFLIGHT_PASS.json", dict(status="PASS_TRAIN_METADATA", protocol=PROTOCOL,
        RUN_sha256=sha(out / "RUN.json"), reference_artifacts_sha256=pins, initial_source=source,
        original_input_contract=meta, note="FINETUNE_INPUTS preserves the old B/D input-contract labels; new endpoint is M only",
        new_parameters=0, reference_D_retrained=False, model_loaded=False, VAL_opened=False, TEST_opened=False))
    guard.clean()
    return source, rows, labels, legal, targets, names, cache, schedule, attribute, meta, baseline, receipts


def verify_gate(out):
    require(not (out / "FAIL_LOCK.json").exists(), "failure lock present; stop for review")
    gate = read_json(out / "TECHNICAL_PASS.json")
    require(gate["status"] == "PASS" and gate["optimizer_updates"] == 0 and not gate["VAL_opened"]
        and not gate["TEST_opened"] and gate["RUN_sha256"] == sha(out / "RUN.json")
        and gate["PREFLIGHT_sha256"] == sha(out / "PREFLIGHT_PASS.json")
        and gate["algebra_sha256"] == sha(out / "ALGEBRA_PASS.json"), "valid unchanged technical gate required")
    return gate


def fail(out, stage, error):
    import time
    import traceback
    name = "FAIL_" + stage + "_" + str(time.time_ns()) + ".json"
    json_new(out / name, dict(status="STOPPED", error=repr(error), traceback=traceback.format_exc(), no_auto_retry=True))
    if not (out / "FAIL_LOCK.json").exists():
        json_new(out / "FAIL_LOCK.json", dict(status="STOP", first_failure=name, no_method_or_tolerance_repair=True))


def scope_and_optimizer(model, c, baseline):
    import hashlib
    import torch
    from concept_consistent_reweight.audit import state_sha
    named = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    scope = [dict(name=name, shape=list(value.shape), numel=value.numel(), lr=c["adapter_lr"] if name.startswith("adapter.")
        else c["head_lr"] if name.startswith("core.c2y_model.") else c["native_lr"]) for name, value in named]
    digest = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
    require(sum(value.numel() for _, value in named) == baseline["trainable_count"] == 8287497
        and digest == baseline["scope_sha256"] and state_sha(model.adapter.state_dict()) == baseline["adapter_initial_sha256"],
        "not original StageA1 D initial parameter scope/adapter")
    optimizer = torch.optim.Adam([
        dict(params=[value for name, value in named if name.startswith("core.") and not name.startswith("core.c2y_model.")],
             lr=c["native_lr"], name="original_native_context_probability"),
        dict(params=[value for name, value in named if name.startswith("core.c2y_model.")], lr=c["head_lr"], name="original_c2y"),
        dict(params=list(model.adapter.parameters()), lr=c["adapter_lr"], name="residual_adapter_and_LayerNorm")],
        betas=tuple(c["betas"]), eps=c["eps"], weight_decay=c["weight_decay"])
    return named, scope, digest, optimizer


def forward(c, model, teacher, batch, tensors, attr, device):
    from c3t_stagea1.finetune import forward_loss
    from multi_competitor_c3t.objective import extra_loss
    values = forward_loss("B", c, model, teacher, batch, tensors, attr, device)
    # The returned old Top1 potential is diagnostic only; never add it to the objective.
    extra, bundle = extra_loss("M", model, values["outputs"], values["y"], batch["c"].to(device), values["legal"], attr)
    values.update(extra=extra, bundle=bundle, loss=values["base"] + .1 * extra)
    return values
