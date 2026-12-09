"""Final epoch20 VAL-only D/M comparison. No TEST or model-selection interface."""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import json
from .common import (ROOT, PROTOCOL, setup, Guard, prepare, register, require, sha, read_json, json_new,
    csv_new, npz_new, owner_device, make_student1, verify_gate, fail)


def load_student(arm, p, c, reference, out, source, original, meta, audit, device):
    import torch
    from concept_consistent_reweight.audit import verify_state
    from dino_sscbe.method import assert_frozen
    directory = reference / "D" if arm == "D" else out / "M"
    path = directory / "model_epoch20.pt"
    expected = p["reference_D_checkpoint_sha256"] if arm == "D" else audit["checkpoint_sha256"]
    require(sha(path) == expected, "fixed final checkpoint changed")
    packed = torch.load(path, map_location="cpu", weights_only=True)
    require(packed["arm"] == arm and packed["stagea_seed"] == 1 and packed["finetune_seed"] == 0
        and packed["epoch"] == 20 and packed["global_step"] == 1500
        and packed["initial_checkpoint_sha256"] == source["checkpoint_sha256"]
        and packed["adapter_config"] == c["adapter"] and packed["fusion_interface"] == c["fusion_interface"], "wrong D/M endpoint")
    registry = read_json((reference if arm == "D" else out) / "RUN.json")["source_sha256"]
    require(packed["training_source_sha256"] == registry, "checkpoint/source registry differs")
    if arm == "D":
        require(packed["protocol"] == "c3t-independent-stagea1-ft0-fixed-v1" and packed["input_identity"] == meta,
                "not the existing original Top1 D")
    else:
        require(packed["protocol"] == PROTOCOL and packed["original_input_contract"] == meta
            and packed["RUN_sha256"] == sha(out / "RUN.json"), "not this registered Top3 M")
    require(len(packed["state_dict"]) == 450 and len(packed["adapter_state_dict"]) == 4, "wrong state layout")
    model, _ = make_student1(c, source, device)
    model.core.load_state_dict(packed["state_dict"], strict=True)
    model.adapter.load_state_dict(packed["adapter_state_dict"], strict=True)
    verify_state(model.core, packed["state_dict"]); verify_state(model.adapter, packed["adapter_state_dict"])
    verify_state(model.core, original, frozen_only=True)
    model.eval().requires_grad_(False)
    assert_frozen(model, inference=True)
    return model


def execute(p, old, c, reference, out, data, guard, device_name):
    import numpy as np
    import torch
    from concept_consistent_reweight.native import restore_clean
    from concept_consistent_reweight.data import load_val_for_evaluation
    from concept_consistent_reweight.audit import state_sha
    from concept_consistent_reweight.evaluation import task_metrics, concept_metrics, compare
    from dino_sscbe.evaluate import infer_adapter
    from rced.method import environment
    from .train import completed
    source, train_rows, _, _, _, names, _, _, _, meta, _, _ = data
    verify_gate(out)
    audit = completed(out, source, meta)
    require(audit is not None, "fixed M epoch20 must complete before VAL")
    gate = read_json(out / "TRAINING_COMPLETE.json")
    require(gate["status"] == "COMPLETE" and gate["checkpoint_sha256"] == audit["checkpoint_sha256"]
        and gate["training_audit_sha256"] == sha(out / "M/training_audit.json"), "M completion gate changed")
    report = out / "evaluation"
    require(not report.exists(), "evaluation exists; no automatic re-evaluation or selection")
    device = owner_device(device_name, 0)
    require(environment(device) == meta["expected_environment"], "VAL backend differs from frozen D")
    guard.phase = "EVALUATION_ONLY"
    recovery = read_json(reference / "evaluation/REPORT_RECOVERY.json")
    require(recovery["training_registry_and_source_snapshots_unchanged"] and recovery["original_failure_records_preserved"],
            "original D report recovery identity unclear")
    for name, expected in p["reference_VAL_artifact_sha256"].items():
        path = reference / "evaluation" / name
        require(sha(path) == expected == recovery["inputs"][path.relative_to(ROOT).as_posix()]["sha256"],
                "saved D VAL artifact changed: " + name)
    rows, truth, overlap = load_val_for_evaluation(c, source, train_rows, names, guard)
    labels = np.asarray([row["label"] for row in rows], np.int64)
    with (reference / "evaluation/VAL_manifest.csv").open(newline="", encoding="utf-8") as stream:
        old_manifest = list(csv.DictReader(stream))
    require(len(old_manifest) == len(rows) == 1198, "not VAL1198")
    for index, (row, previous) in enumerate(zip(rows, old_manifest)):
        require(previous["image_id"] == row["image_id"] and int(previous["class_id"]) == row["label"]
            and previous["physical_key"] == row["physical_key"] and previous["image_sha256"] == row["image_sha256"]
            and int(previous["global_index"]) == index, "D/M VAL identity/order differs")
    cache_dir = ROOT / old["pins"]["dino_source"] / "evaluation"
    cache_meta = read_json(cache_dir / "VAL_DINO_cache_audit.json")
    require(sha(cache_dir / "VAL_DINO_features.npz") == old["pins"]["dino_VAL_cache_sha256"] == cache_meta["cache_sha256"]
        and cache_meta["official_identity_sha256"] == c["dino"]["identity_sha256"]
        and cache_meta["encoder_weights_sha256"] == c["dino"]["weights_sha256"]
        and cache_meta["encoder_frozen_unchanged"] and not cache_meta["used_for_training_or_selection"], "frozen VAL CLS identity differs")
    with np.load(cache_dir / "VAL_DINO_features.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["image_ids"], np.asarray([row["image_id"] for row in rows]))
        np.testing.assert_array_equal(archive["labels"], labels)
        np.testing.assert_array_equal(archive["image_sha256"], np.asarray([row["image_sha256"] for row in rows]))
        features = archive["features"].copy()
    require(features.shape == (1198, 768) and features.dtype == np.float32 and np.isfinite(features).all(), "invalid VAL features")
    teacher, original = restore_clean(c, source, 1, device)
    predictions, forward_audits = {}, {}
    for arm in ("D", "M"):
        model = load_student(arm, p, c, reference, out, source, original, meta, audit, device)
        before = state_sha(model.state_dict())
        predictions[arm], forward_audits[arm] = infer_adapter(model, rows, c, features, device)
        require(state_sha(model.state_dict()) == before, "VAL modified frozen weights/BN")
        del model
        torch.cuda.empty_cache()
    del teacher
    with np.load(reference / "evaluation/VAL_predictions.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["image_ids"], np.asarray([row["image_id"] for row in rows]))
        np.testing.assert_array_equal(saved["labels"], labels)
        np.testing.assert_allclose(predictions["D"]["p"], saved["D_p"], atol=c["replay_p_atol"], rtol=0)
        np.testing.assert_allclose(predictions["D"]["logits"], saved["D_logits"], atol=c["replay_logits_atol"], rtol=c["replay_logits_rtol"])
        np.testing.assert_array_equal(predictions["D"]["logits"].argmax(1), saved["D_logits"].argmax(1))
    scores, concepts, metrics, class_rows, concept_rows = {}, {}, [], [], []
    for arm, values in predictions.items():
        scores[arm], per_class, _ = task_metrics(labels, values["logits"])
        concepts[arm], per_concept = concept_metrics(values["p"], truth)
        metrics.append(dict(model=arm, stagea_seed=1, finetune_seed=0,
            **{key: scores[arm][key] for key in ("Overall", "Macro_F1", "Balanced", "Worst", "images", "correct")},
            ClassLevel_concept_accuracy=concepts[arm]["accuracy"], ClassLevel_concept_macro_F1=concepts[arm]["macro_F1"]))
        class_rows.extend(dict(model=arm, **row) for row in per_class)
        concept_rows.extend(dict(model=arm, **row) for row in per_concept)
    with (reference / "evaluation/VAL_metrics.csv").open(newline="", encoding="utf-8") as stream:
        previous = next(row for row in csv.DictReader(stream) if row["model"] == "D")
    for key, actual in metrics[0].items():
        if key not in {"model", "stagea_seed", "finetune_seed"}:
            require(abs(float(actual) - float(previous[key])) < 1e-12, "D saved metric replay differs: " + key)
    delta, changes = compare("M", "D", predictions, labels, rows, scores, concepts)
    per_class_delta = []
    for y in range(200):
        a = next(row for row in class_rows if row["model"] == "D" and row["class_id"] == y)
        b = next(row for row in class_rows if row["model"] == "M" and row["class_id"] == y)
        per_class_delta.append(dict(class_id=y, support=a["support"], D_correct=a["correct"], M_correct=b["correct"],
            D_accuracy=a["accuracy"], M_accuracy=b["accuracy"], accuracy_delta_pp=100 * (b["accuracy"] - a["accuracy"]),
            D_F1=a["F1"], M_F1=b["F1"], F1_delta_pp=100 * (b["F1"] - a["F1"])))
    keep = np.asarray([row["image_id"] != "3310" for row in rows])
    require(int(keep.sum()) == 1197, "pre-registered duplicate sensitivity ID absent")
    sensitivity, sub_scores, sub_concepts, sub_predictions = [], {}, {}, {}
    for arm, values in predictions.items():
        sub_predictions[arm] = {key: value[keep] for key, value in values.items()}
        task, _, _ = task_metrics(labels[keep], values["logits"][keep])
        concept, _ = concept_metrics(values["p"][keep], truth[keep])
        sub_scores[arm], sub_concepts[arm] = task, concept
        sensitivity.append(dict(model=arm, excluded_VAL_id="3310", **{key: task[key] for key in
            ("Overall", "Macro_F1", "Balanced", "Worst", "images", "correct")},
            ClassLevel_concept_accuracy=concept["accuracy"], ClassLevel_concept_macro_F1=concept["macro_F1"]))
    sub_delta, _ = compare("M", "D", sub_predictions, labels[keep], [row for row, active in zip(rows, keep) if active], sub_scores, sub_concepts)
    verdict = "PRIMARY_OVERALL_IMPROVED_FIXED_SINGLE_PAIR" if delta["Overall_delta_pp"] > 0 else "NO_IMPROVEMENT_STOP_NO_SEARCH"
    guard.clean()
    register(p, old, c, reference, out)
    report.mkdir(exist_ok=False)
    for name, values in (("VAL_metrics.csv", metrics), ("VAL_paired_M_minus_D.csv", [delta]),
        ("VAL_paired_image_changes.csv", changes), ("VAL_all_200_class_metrics.csv", class_rows),
        ("VAL_all_200_class_deltas.csv", per_class_delta), ("VAL_all_112_ClassLevel_concept_metrics.csv", concept_rows),
        ("VAL1197_duplicate_sensitivity.csv", sensitivity), ("VAL1197_paired_M_minus_D.csv", [sub_delta])):
        csv_new(report / name, values)
    csv_new(report / "VAL_image_predictions.csv", (dict(model=arm, image_id=row["image_id"], class_id=row["label"],
        physical_key=row["physical_key"], prediction=int(values["logits"][index].argmax()),
        correct=bool(values["logits"][index].argmax() == row["label"]))
        for arm, values in predictions.items() for index, row in enumerate(rows)))
    arrays = dict(image_ids=np.asarray([row["image_id"] for row in rows]), labels=labels)
    for arm, values in predictions.items():
        arrays[arm + "_p"], arrays[arm + "_logits"] = values["p"], values["logits"]
    npz_new(report / "VAL_predictions.npz", **arrays)
    json_new(report / "EVALUATION_AUDIT.json", dict(status="COMPLETE", protocol=PROTOCOL,
        stagea_seed=1, finetune_seed=0, initial_source=source, M_checkpoint_sha256=audit["checkpoint_sha256"],
        D_checkpoint_sha256=p["reference_D_checkpoint_sha256"], D_existing_predictions_replayed=True,
        original_D_reporting_failure_and_recovery_preserved=True, historical_recovery_time_hashes_not_original_inference_signatures=True,
        forward_audits=forward_audits, overlap=overlap, environment=environment(device),
        class_level_concepts_reporting_only=True, GT_model_inputs=False, no_epoch_or_seed_selection=True,
        reference_D_retrained=False, TEST_opened=False, RUN_sha256=sha(out / "RUN.json")))
    lines = ["# StageA1 FT0: fixed Top-3 M versus existing Top-1 D", "", "Decision: " + verdict, "",
             "| Model | Overall % | Macro-F1 % | Balanced % | Concept Acc % | Concept Macro-F1 % |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in metrics:
        lines.append("| " + row["model"] + " | " + " | ".join(f"{100 * row[key]:.4f}" for key in (
            "Overall", "Macro_F1", "Balanced", "ClassLevel_concept_accuracy", "ClassLevel_concept_macro_F1")) + " |")
    lines += ["", "Primary M-D: " + json.dumps(delta, ensure_ascii=False),
              "1197 sensitivity: " + json.dumps(sub_delta, ensure_ascii=False), "",
              "Primary criterion is Overall only; report Macro-F1 and concept tradeoffs without changing the criterion.",
              "No new S control: coverage/weight redistribution and multiple directions are not independently identified.",
              "One StageA1 FT0 pair; previously observed VAL, no blind-test or multi-seed significance claim. No TEST accessed.",
              "If M does not improve, stop: no hyperparameter, epoch, subset or retry search follows.", ""]
    with (report / "RESULTS.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    json_new(out / "FINAL_VAL_COMPLETE.json", dict(status="COMPLETE", verdict=verdict,
        report="evaluation", audit_sha256=sha(report / "EVALUATION_AUDIT.json"), TEST_opened=False))
    print("STAGEA1_TOP3_FINAL_VAL_COMPLETE", report, verdict, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    p, old, c, reference, out = setup()
    guard = Guard(old, c, out, p, reference)
    try:
        require(not (out / "FAIL_LOCK.json").exists(), "failure lock present")
        data = prepare(p, old, c, reference, out, guard)
        execute(p, old, c, reference, out, data, guard, args.device)
        guard.clean()
    except BaseException as error:
        fail(out, "evaluation", error)
        raise


if __name__ == "__main__":
    main()
