"""One final VAL-only evaluation after both epoch20 endpoints; single view/member."""
import csv
import json
from .common import (ROOT, PROTOCOL, ARMS, require, read_json, sha, json_new, csv_new, npz_new,
                     owner_device, make_student1, verify_gate)


def load_model(name, p, c, ref, top, out, data, original, audits, device):
    import torch
    from concept_consistent_reweight.audit import verify_state
    from dino_sscbe.method import assert_frozen
    directory = ref / "B" if name == "B" else top / "M" if name == "M" else out / name
    path = directory / "model_epoch20.pt"
    expected = p["reference_" + name + "_checkpoint_sha256"] if name in ("B", "M") else audits[name]["checkpoint_sha256"]
    require(sha(path) == expected, "checkpoint changed: " + name)
    packed = torch.load(path, map_location="cpu", weights_only=True)
    registry_dir = ref if name == "B" else top if name == "M" else out
    require(packed["arm"] == name and packed["stagea_seed"] == 1 and packed["finetune_seed"] == 0
        and packed["epoch"] == 20 and packed["global_step"] == 1500
        and packed["initial_checkpoint_sha256"] == data["source"]["checkpoint_sha256"]
        and packed["adapter_config"] == c["adapter"] and packed["fusion_interface"] == c["fusion_interface"]
        and packed["training_source_sha256"] == read_json(registry_dir / "RUN.json")["source_sha256"], "wrong endpoint/source")
    require(packed["protocol"] == ("c3t-independent-stagea1-ft0-fixed-v1" if name == "B" else
        "c3t-stagea1-top3-ft0-fixed-v1" if name == "M" else PROTOCOL), "wrong checkpoint protocol")
    require(packed["input_identity" if name == "B" else "original_input_contract"] == data["meta"], "wrong data protocol")
    if name in ARMS:
        require(packed["initial_KL_teacher_sha256"] == data["source"]["checkpoint_sha256"]
            and packed["external_teacher_probe_sha256"] == p["external_probe_sha256"]
            and packed["targets_sha256"] == sha(out / "TRAIN_TEACHER_logits_two_views.npz")
            and packed["RUN_sha256"] == sha(out / "RUN.json"), "new student teacher/run binding differs")
    require(len(packed["state_dict"]) == 450 and len(packed["adapter_state_dict"]) == 4, "incomplete model state")
    model, _ = make_student1(c, data["source"], device)
    model.core.load_state_dict(packed["state_dict"], strict=True)
    model.adapter.load_state_dict(packed["adapter_state_dict"], strict=True)
    verify_state(model.core, packed["state_dict"]); verify_state(model.adapter, packed["adapter_state_dict"])
    verify_state(model.core, original, frozen_only=True)
    model.eval().requires_grad_(False)
    assert_frozen(model, inference=True)
    return model


def execute(p, old, c, ref, top, out, data, guard, device_name):
    import numpy as np
    import torch
    from concept_consistent_reweight.native import restore_clean
    from concept_consistent_reweight.data import load_val_for_evaluation
    from concept_consistent_reweight.audit import state_sha
    from concept_consistent_reweight.evaluation import task_metrics, concept_metrics, compare
    from dino_sscbe.evaluate import infer_adapter
    from rced.method import environment
    from .train import completed, finish
    verify_gate(out)
    audits = {arm: completed(out, arm, data) for arm in ARMS}
    require(all(audits.values()), "both fixed epoch20 students must complete before any VAL read")
    finish(out, data, guard)
    complete = read_json(out / "ALL_TRAINING_COMPLETE.json")
    require(complete["status"] == "COMPLETE" and complete["RUN_sha256"] == sha(out / "RUN.json"), "completion registry differs")
    report = out / "evaluation"
    require(not report.exists() and not (out / "FINAL_VAL_COMPLETE.json").exists(), "evaluation already/partly exists; no automatic rerun")
    device = owner_device(device_name, 0)
    require(environment(device) == data["meta"]["expected_environment"], "fixed VAL backend changed")
    guard.phase = "EVALUATION_ONLY"
    rows, truth, overlap = load_val_for_evaluation(c, data["source"], data["rows"], data["names"], guard)
    ids, labels = np.asarray([row["image_id"] for row in rows]), np.asarray([row["label"] for row in rows], np.int64)
    with (ref / "evaluation/VAL_manifest.csv").open(newline="", encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    require(len(manifest) == len(rows) == 1198, "VAL count mismatch")
    for i, (row, saved) in enumerate(zip(rows, manifest)):
        require(saved["image_id"] == row["image_id"] and int(saved["class_id"]) == row["label"]
            and saved["physical_key"] == row["physical_key"] and saved["image_sha256"] == row["image_sha256"]
            and int(saved["global_index"]) == i, "historical VAL identity/order mismatch")
    cache_dir = ROOT / old["pins"]["dino_source"] / "evaluation"
    cache_audit = read_json(cache_dir / "VAL_DINO_cache_audit.json")
    require(sha(cache_dir / "VAL_DINO_features.npz") == old["pins"]["dino_VAL_cache_sha256"] == cache_audit["cache_sha256"]
        and cache_audit["official_identity_sha256"] == c["dino"]["identity_sha256"]
        and cache_audit["encoder_weights_sha256"] == c["dino"]["weights_sha256"]
        and cache_audit["encoder_frozen_unchanged"] and not cache_audit["used_for_training_or_selection"], "VAL DINO provenance changed")
    with np.load(cache_dir / "VAL_DINO_features.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["image_ids"], ids)
        np.testing.assert_array_equal(saved["labels"], labels)
        np.testing.assert_array_equal(saved["image_sha256"], np.asarray([row["image_sha256"] for row in rows]))
        features = saved["features"].copy()
    require(features.shape == (1198, 768) and features.dtype == np.float32 and np.isfinite(features).all(), "invalid deterministic VAL CLS")
    initial_teacher, original = restore_clean(c, data["source"], 1, device)
    del initial_teacher
    predictions, inference_audits, old_prediction_hashes = {}, {}, {}
    for name in ("B", "M", *ARMS):
        model = load_model(name, p, c, ref, top, out, data, original, audits, device)
        before = state_sha(model.state_dict())
        predictions[name], inference_audits[name] = infer_adapter(model, rows, c, features, device)
        require(before == state_sha(model.state_dict()), "VAL changed model/BN")
        del model
        torch.cuda.empty_cache()
        if name in ("B", "M"):
            path = (ref if name == "B" else top) / "evaluation/VAL_predictions.npz"
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["image_ids"], ids)
                np.testing.assert_array_equal(saved["labels"], labels)
                np.testing.assert_allclose(predictions[name]["p"], saved[name + "_p"], atol=c["replay_p_atol"], rtol=0)
                np.testing.assert_allclose(predictions[name]["logits"], saved[name + "_logits"], atol=c["replay_logits_atol"], rtol=c["replay_logits_rtol"])
                np.testing.assert_array_equal(predictions[name]["logits"].argmax(1), saved[name + "_logits"].argmax(1))
            old_prediction_hashes[name] = sha(path)
    scores, concepts, metrics, classes, concept_rows = {}, {}, [], [], []
    for name, values in predictions.items():
        scores[name], per_class, _ = task_metrics(labels, values["logits"])
        concepts[name], per_concept = concept_metrics(values["p"], truth)
        metrics.append(dict(model=name, stagea_seed=1, finetune_seed=0,
            **{key: scores[name][key] for key in ("Overall", "Macro_F1", "Balanced", "Worst", "images", "correct")},
            ClassLevel_concept_accuracy=concepts[name]["accuracy"], ClassLevel_concept_macro_F1=concepts[name]["macro_F1"]))
        classes.extend(dict(model=name, **row) for row in per_class)
        concept_rows.extend(dict(model=name, **row) for row in per_concept)
        if name in ("B", "M"):
            with ((ref if name == "B" else top) / "evaluation/VAL_metrics.csv").open(newline="", encoding="utf-8") as stream:
                previous = next(row for row in csv.DictReader(stream) if row["model"] == name)
            for key, value in metrics[-1].items():
                if key not in {"model", "stagea_seed", "finetune_seed"}:
                    require(abs(float(value) - float(previous[key])) < 1e-12, "historical metric replay differs: " + name + "/" + key)
    pairs = (("C3T_KD", "M"), ("B_KD", "B"), ("C3T_KD", "B_KD"), ("M", "B"))
    deltas, changes, class_deltas = [], [], []
    for candidate, reference in pairs:
        delta, per_image = compare(candidate, reference, predictions, labels, rows, scores, concepts)
        delta["ClassLevel_concept_macro_F1_delta_pp"] = 100 * (concepts[candidate]["macro_F1"] - concepts[reference]["macro_F1"])
        deltas.append(delta); changes.extend(per_image)
        for y in range(200):
            a = next(row for row in classes if row["model"] == reference and row["class_id"] == y)
            b = next(row for row in classes if row["model"] == candidate and row["class_id"] == y)
            class_deltas.append(dict(candidate=candidate, reference=reference, class_id=y, support=a["support"],
                reference_correct=a["correct"], candidate_correct=b["correct"], accuracy_delta_pp=100 * (b["accuracy"] - a["accuracy"]),
                F1_delta_pp=100 * (b["F1"] - a["F1"])))
    keep = ids != "3310"
    require(int(keep.sum()) == 1197, "fixed duplicate sensitivity ID absent")
    sensitivity, sub_scores, sub_concepts, sub_predictions = [], {}, {}, {}
    for name, value in predictions.items():
        sub_predictions[name] = {key: array[keep] for key, array in value.items()}
        sub_scores[name], _, _ = task_metrics(labels[keep], value["logits"][keep])
        sub_concepts[name], _ = concept_metrics(value["p"][keep], truth[keep])
        sensitivity.append(dict(model=name, **{key: sub_scores[name][key] for key in ("Overall", "Macro_F1", "Balanced", "Worst", "images", "correct")},
            ClassLevel_concept_accuracy=sub_concepts[name]["accuracy"], ClassLevel_concept_macro_F1=sub_concepts[name]["macro_F1"]))
    sub_rows = [row for row, retain in zip(rows, keep) if retain]
    sensitive_pairs = [compare(a, b, sub_predictions, labels[keep], sub_rows, sub_scores, sub_concepts)[0] for a, b in pairs]
    primary = deltas[0]
    goal = primary["Overall_delta_pp"] >= p["primary_goal_pp"]
    beats_kd = deltas[2]["Overall_delta_pp"] > 0 and deltas[2]["Macro_F1_delta_pp"] > 0
    tradeoffs = {name: dict(ClassLevel_accuracy_decreased=concepts[name]["accuracy"] < concepts[ref_name]["accuracy"],
        ClassLevel_macro_F1_decreased=concepts[name]["macro_F1"] < concepts[ref_name]["macro_F1"])
        for name, ref_name in (("B_KD", "B"), ("C3T_KD", "M"))}
    decision = dict(primary="C3T_KD minus fixed StageA1 M", goal_pp=1., goal_met=goal,
        verdict="FIXED_GOAL_AND_MACRO_F1_MET_SINGLE_PAIR_ONLY" if goal and primary["Macro_F1_delta_pp"] > 0 else "FIXED_GOAL_OR_MACRO_F1_NOT_MET_STOP_NO_SEARCH",
        Macro_F1_improved_vs_M=primary["Macro_F1_delta_pp"] > 0, C3T_KD_beats_B_KD_Overall_and_Macro_F1=beats_kd,
        classification_signal=goal and primary["Macro_F1_delta_pp"] > 0,
        concept_tradeoffs=tradeoffs, intervention_ability="NOT_AVAILABLE",
        descriptive_Overall_interaction_pp=deltas[2]["Overall_delta_pp"] - deltas[3]["Overall_delta_pp"],
        C3T_additional_benefit_under_KD="DESCRIPTIVE_SINGLE_PAIR_SIGNAL" if beats_kd else "NOT_DEMONSTRATED",
        conclusion_scope="one fixed StageA1 FT0 pair; no faithfulness/causal/statistical-significance claim",
        no_search_or_automatic_followup=True)
    report.mkdir(exist_ok=False)
    csv_new(report / "VAL_metrics.csv", metrics)
    csv_new(report / "VAL_paired_comparisons.csv", deltas)
    csv_new(report / "VAL_paired_image_changes.csv", changes)
    csv_new(report / "VAL_200_class_metrics.csv", classes)
    csv_new(report / "VAL_200_class_deltas.csv", class_deltas)
    csv_new(report / "VAL_112_ClassLevel_concept_metrics.csv", concept_rows)
    csv_new(report / "VAL1197_duplicate_sensitivity.csv", sensitivity)
    csv_new(report / "VAL1197_paired_comparisons.csv", sensitive_pairs)
    csv_new(report / "VAL_manifest.csv", (dict(global_index=i, image_id=row["image_id"], class_id=row["label"],
        physical_key=row["physical_key"], image_sha256=row["image_sha256"]) for i, row in enumerate(rows)))
    csv_new(report / "VAL_image_predictions.csv", (dict(image_id=row["image_id"], class_id=row["label"],
        **{name + "_prediction": int(predictions[name]["logits"][i].argmax()) for name in predictions},
        **{name + "_ClassLevel_correct_concepts": int(((predictions[name]["p"][i] >= .5) == truth[i]).sum()) for name in predictions})
        for i, row in enumerate(rows)))
    npz_new(report / "VAL_predictions.npz", image_ids=ids, labels=labels,
        **{name + "_" + key: value for name, outputs in predictions.items() for key, value in outputs.items()})
    json_new(report / "DECISION.json", decision)
    guard.clean()
    json_new(report / "EVALUATION_AUDIT.json", dict(status="COMPLETE", protocol=PROTOCOL,
        RUN_sha256=sha(out / "RUN.json"), all_training_gate_sha256=sha(out / "ALL_TRAINING_COMPLETE.json"),
        source=data["source"], teacher_identity=data["teacher_identity"], overlap=overlap,
        checkpoints={"B": p["reference_B_checkpoint_sha256"], "M": p["reference_M_checkpoint_sha256"],
            **{arm: audits[arm]["checkpoint_sha256"] for arm in ARMS}}, original_B_M_prediction_replay=True,
        old_prediction_sha256=old_prediction_hashes, inference=inference_audits, environment=environment(device),
        prediction_sha256=sha(report / "VAL_predictions.npz"), class_level_GT_reporting_only=True,
        image_level_faithfulness_and_intervention="NOT_AVAILABLE", external_probe_used_at_inference=False,
        single_view_single_model_predictions=True, inference_seconds_exclude_cached_DINO_extraction=True,
        end_to_end_latency="NOT_AVAILABLE", epoch_selection=False, TEST_opened=False))
    lines = ["# Fixed strong-teacher KD results", "", "All task/concept values below use VAL1198 and fixed epoch20.", "",
        "| Model | Overall % | Macro-F1 % | Balanced % | Worst % | ClassLevel ConceptAcc % | ConceptMacroF1 % |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for row in metrics:
        lines.append("| " + row["model"] + " | " + " | ".join(f'{100 * row[k]:.4f}' for k in
            ("Overall", "Macro_F1", "Balanced", "Worst", "ClassLevel_concept_accuracy", "ClassLevel_concept_macro_F1")) + " |")
    lines += ["", "| Comparison | Overall pp | Macro-F1 pp | Corrected | Worsened | Net |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in deltas:
        lines.append(f'| {row["candidate"]}-{row["reference"]} | {row["Overall_delta_pp"]:.4f} | {row["Macro_F1_delta_pp"]:.4f} | '
            f'{row["corrected"]} | {row["added_errors"]} | {row["net_correct"]} |')
    lines += ["", "Decision: " + json.dumps(decision, ensure_ascii=False), "",
        "Concept metrics use preprocessed class-level proxy labels; intervention ability is NOT AVAILABLE.",
        "The inherited TRAIN3340/VAL3310 byte duplicate remains; see separate VAL1197 tables.",
        "B/M controls were strictly replayed, not retrained. All predictions use one original view and one student.",
        "No TEST was accessed. Stop after this fixed comparison; no temperature/weight/epoch search follows.", ""]
    with (report / "RESULTS.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    json_new(out / "FINAL_VAL_COMPLETE.json", dict(status="COMPLETE", report="evaluation",
        audit_sha256=sha(report / "EVALUATION_AUDIT.json"), decision=decision, TEST_opened=False))
    print("STRONG_KD_FINAL_VAL_COMPLETE", report, "primary_gain_pp", primary["Overall_delta_pp"], flush=True)
