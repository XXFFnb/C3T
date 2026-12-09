"""Fixed VAL evaluation and exact comparison with saved StageA1 KD predictions; no TEST."""
import csv
from .common import (ROOT, PROTOCOL, ARMS, require, read_json, sha, json_new, csv_new, npz_new,
                     owner_device, make_student, verify_gate)


def load_model(arm, p, c, source, out, data, audit, original, device):
    import torch
    from concept_consistent_reweight.audit import verify_state
    from dino_sscbe.method import assert_frozen
    path = out / arm / "model_epoch20.pt"
    require(sha(path) == audit["checkpoint_sha256"], "checkpoint changed")
    packed = torch.load(path, map_location="cpu", weights_only=True)
    require(packed["protocol"] == PROTOCOL and packed["arm"] == arm and packed["stagea_seed"] == 0 and packed["finetune_seed"] == 0
        and packed["epoch"] == 20 and packed["global_step"] == 1500
        and packed["initial_checkpoint_sha256"] == packed["initial_KL_teacher_sha256"] == source["checkpoint_sha256"]
        and packed["external_probe_sha256"] == p["external_probe_sha256"] and packed["targets_sha256"] == p["stagea1_targets_sha256"]
        and packed["input_contract"] == data["meta"] and packed["adapter_config"] == c["adapter"] and packed["fusion_interface"] == c["fusion_interface"]
        and packed["RUN_sha256"] == sha(out / "RUN.json")
        and packed["training_source_sha256"] == read_json(out / "RUN.json")["source_sha256"], "not this fixed StageA0 endpoint")
    require(len(packed["state_dict"]) == 450 and len(packed["adapter_state_dict"]) == 4, "wrong state layout")
    model, _ = make_student(c, source, device)
    model.core.load_state_dict(packed["state_dict"], strict=True)
    model.adapter.load_state_dict(packed["adapter_state_dict"], strict=True)
    verify_state(model.core, packed["state_dict"]); verify_state(model.adapter, packed["adapter_state_dict"])
    verify_state(model.core, original, frozen_only=True)
    model.eval().requires_grad_(False)
    assert_frozen(model, inference=True)
    return model


def execute(p, c, source, ref, out, data, guard, device_name):
    import numpy as np
    import torch
    from concept_consistent_reweight.native import restore_clean
    from concept_consistent_reweight.data import load_val_for_evaluation
    from concept_consistent_reweight.audit import state_sha
    from concept_consistent_reweight.evaluation import task_metrics, concept_metrics, compare
    from dino_sscbe.evaluate import infer_adapter
    from rced.method import environment
    from .train import completed, finish
    verify_gate(out, p)
    audits = {arm: completed(out, arm, data, p) for arm in ARMS}
    require(all(audits.values()), "both StageA0 epoch20 endpoints required before VAL")
    finish(out, data, p, guard)
    report = out / "evaluation"
    require(not report.exists() and not (out / "FINAL_VAL_COMPLETE.json").exists(), "no repeat/partial evaluation overwrite")
    device = owner_device(device_name, 0)
    require(environment(device) == data["meta"]["expected_environment"], "VAL backend changed")
    guard.phase = "EVALUATION_ONLY"
    final = read_json(ref / "FINAL_VAL_COMPLETE.json")
    old_audit_path = ref / "evaluation/EVALUATION_AUDIT.json"
    old_prediction_path = ref / "evaluation/VAL_predictions.npz"
    old_audit = read_json(old_audit_path)
    require(final["status"] == old_audit["status"] == "COMPLETE"
        and sha(old_audit_path) == final["audit_sha256"] == p["stagea1_evaluation_audit_sha256"]
        and sha(old_prediction_path) == old_audit["prediction_sha256"] == p["stagea1_predictions_sha256"]
        and old_audit["RUN_sha256"] == p["stagea1_RUN_sha256"] and not old_audit["TEST_opened"]
        and old_audit["single_view_single_model_predictions"] and old_audit["original_B_M_prediction_replay"], "StageA1 frozen prediction audit differs")
    for arm in ("B_KD", "C3T_KD"):
        require(old_audit["checkpoints"][arm] == p["stagea1_" + arm + "_sha256"]
            and old_audit["inference"][arm]["every_batch_logits_reconstructed_only_from_native_z"], "StageA1 model/native identity differs")
    rows, truth, overlap = load_val_for_evaluation(c, source, data["rows"], data["names"], guard)
    ids = np.asarray([r["image_id"] for r in rows])
    labels = np.asarray([r["label"] for r in rows], np.int64)
    with (ref / "evaluation/VAL_manifest.csv").open(newline="", encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    require(len(manifest) == len(rows) == 1198, "VAL cardinality differs")
    for i, (row, old) in enumerate(zip(rows, manifest)):
        require(old["image_id"] == row["image_id"] and int(old["class_id"]) == row["label"]
            and old["physical_key"] == row["physical_key"] and old["image_sha256"] == row["image_sha256"]
            and int(old["global_index"]) == i, "StageA0/StageA1 VAL identity/order differs")
    cache_dir = ROOT / p["historical_B_run"] / "evaluation"
    cache_audit = read_json(cache_dir / "VAL_DINO_cache_audit.json")
    require(sha(cache_dir / "VAL_DINO_features.npz") == cache_audit["cache_sha256"] == "5880a7c9391277eca11c882b5d94191b7c4ed4a627223e220ac361670929cdc1"
        and cache_audit["official_identity_sha256"] == c["dino"]["identity_sha256"] and cache_audit["encoder_frozen_unchanged"]
        and cache_audit["encoder_weights_sha256"] == c["dino"]["weights_sha256"] and not cache_audit["used_for_training_or_selection"], "VAL CLS cache identity differs")
    with np.load(cache_dir / "VAL_DINO_features.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["image_ids"], ids); np.testing.assert_array_equal(saved["labels"], labels)
        np.testing.assert_array_equal(saved["image_sha256"], np.asarray([r["image_sha256"] for r in rows]))
        features = saved["features"].copy()
    require(features.shape == (1198, 768) and features.dtype == np.float32 and np.isfinite(features).all(), "VAL feature layout")
    predictions, forward_audits = {}, {}
    teacher, original = restore_clean(c, source, 0, device)
    del teacher
    for arm in ARMS:
        model = load_model(arm, p, c, source, out, data, audits[arm], original, device)
        before = state_sha(model.state_dict())
        predictions["StageA0_" + arm], forward_audits[arm] = infer_adapter(model, rows, c, features, device)
        require(state_sha(model.state_dict()) == before, "VAL changed weights/BN")
        del model
        torch.cuda.empty_cache()
    with np.load(old_prediction_path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["image_ids"], ids); np.testing.assert_array_equal(saved["labels"], labels)
        for alias, name in (("A", "B_KD"), ("B", "C3T_KD")):
            values = {k: saved[name + "_" + k].copy() for k in ("p", "logits")}
            require(values["p"].shape == (1198, 112) and values["logits"].shape == (1198, 200)
                and all(np.isfinite(v).all() for v in values.values()) and ((values["p"] >= 0) & (values["p"] <= 1)).all(), "invalid saved StageA1 arrays")
            predictions["StageA1_" + alias] = values
    scores, concepts, metrics, class_rows, concept_rows = {}, {}, [], [], []
    with (ref / "evaluation/VAL_metrics.csv").open(newline="", encoding="utf-8") as stream:
        old_metrics = {row["model"]: row for row in csv.DictReader(stream)}
    for name, values in predictions.items():
        scores[name], per_class, _ = task_metrics(labels, values["logits"])
        concepts[name], per_concept = concept_metrics(values["p"], truth)
        record = dict(model=name, stagea_seed=0 if name.startswith("StageA0") else 1, finetune_seed=0,
            **{k: scores[name][k] for k in ("Overall", "Macro_F1", "Balanced", "Worst", "images", "correct")},
            ClassLevel_concept_accuracy=concepts[name]["accuracy"], ClassLevel_concept_macro_F1=concepts[name]["macro_F1"])
        metrics.append(record)
        class_rows.extend(dict(model=name, **r) for r in per_class)
        concept_rows.extend(dict(model=name, **r) for r in per_concept)
        if name.startswith("StageA1"):
            old = old_metrics["B_KD" if name.endswith("_A") else "C3T_KD"]
            for key, value in record.items():
                if key not in {"model", "stagea_seed", "finetune_seed"}:
                    require(abs(float(value) - float(old[key])) < 1e-12, "StageA1 saved metric replay differs")
    keep = ids != "3310"
    require(int(keep.sum()) == 1197, "fixed duplicate sensitivity ID absent")
    deltas, changes, sensitive_metrics, sensitive_pairs, gain_rows = [], [], [], [], []
    for count, mask in ((1198, np.ones(1198, bool)), (1197, keep)):
        sub = {name: {k: v[mask] for k, v in values.items()} for name, values in predictions.items()}
        ss, cc = {}, {}
        sub_rows = [r for r, retain in zip(rows, mask) if retain]
        for name, value in sub.items():
            ss[name], _, _ = task_metrics(labels[mask], value["logits"])
            cc[name], _ = concept_metrics(value["p"], truth[mask])
            if count == 1197:
                sensitive_metrics.append(dict(model=name, **{k: ss[name][k] for k in ("Overall", "Macro_F1", "Balanced", "Worst", "images", "correct")},
                    ClassLevel_concept_accuracy=cc[name]["accuracy"], ClassLevel_concept_macro_F1=cc[name]["macro_F1"]))
        pair = []
        for stage in (0, 1):
            delta, image_changes = compare(f"StageA{stage}_B", f"StageA{stage}_A", sub, labels[mask], sub_rows, ss, cc)
            delta["ClassLevel_concept_macro_F1_delta_pp"] = 100 * (cc[f"StageA{stage}_B"]["macro_F1"] - cc[f"StageA{stage}_A"]["macro_F1"])
            pair.append(delta)
            if count == 1198:
                deltas.append(delta); changes.extend(image_changes)
            else:
                sensitive_pairs.append(delta)
        keys = ("Overall_delta_pp", "Macro_F1_delta_pp", "Balanced_delta_pp", "Concept_accuracy_delta_pp", "ClassLevel_concept_macro_F1_delta_pp")
        gain_rows.append(dict(images=count, **{f"StageA{stage}_" + k: pair[stage][k] for stage in (0, 1) for k in keys},
            **{"StageA0_minus_StageA1_" + k: pair[0][k] - pair[1][k] for k in keys},
            StageA0_corrected=pair[0]["corrected"], StageA0_worsened=pair[0]["added_errors"], StageA0_net=pair[0]["net_correct"],
            StageA1_corrected=pair[1]["corrected"], StageA1_worsened=pair[1]["added_errors"], StageA1_net=pair[1]["net_correct"]))
    primary = deltas[0]
    both_positive = all(d["Overall_delta_pp"] > 0 and d["Macro_F1_delta_pp"] > 0 for d in deltas)
    decision = dict(primary="StageA0 B minus A under identical KD", StageA0_Overall_delta_pp=primary["Overall_delta_pp"],
        StageA0_Macro_F1_delta_pp=primary["Macro_F1_delta_pp"], two_initializations_directionally_positive_Overall_and_Macro_F1=both_positive,
        verdict="NO_STAGEA0_ADDITIONAL_TASK_GAIN_STOP" if primary["Overall_delta_pp"] <= 0 else
            "POSITIVE_DIRECTIONS_ONLY_STABILITY_NOT_ESTABLISHED" if both_positive else "MIXED_METRICS_OR_INITIALIZATIONS_REPORT_LIMITATION_STOP",
        StageA0_concept_accuracy_decreased=concepts["StageA0_B"]["accuracy"] < concepts["StageA0_A"]["accuracy"],
        StageA0_concept_macro_F1_decreased=concepts["StageA0_B"]["macro_F1"] < concepts["StageA0_A"]["macro_F1"],
        independent_StageA_initializations=2, FT_seeds_per_initialization=1,
        contrast_changes_student_initialization_and_base_KL_teacher_together=True, causal_isolation=False,
        intervention_ability="NOT_AVAILABLE", no_search_or_automatic_followup=True)
    report.mkdir(exist_ok=False)
    csv_new(report / "VAL_metrics.csv", metrics); csv_new(report / "VAL_paired_B_minus_A.csv", deltas)
    csv_new(report / "VAL_paired_image_changes.csv", changes); csv_new(report / "VAL_200_class_metrics.csv", class_rows)
    class_deltas = []
    for stage in (0, 1):
        for y in range(200):
            a = next(r for r in class_rows if r["model"] == f"StageA{stage}_A" and r["class_id"] == y)
            b = next(r for r in class_rows if r["model"] == f"StageA{stage}_B" and r["class_id"] == y)
            class_deltas.append(dict(stagea_seed=stage, finetune_seed=0, class_id=y, support=a["support"],
                A_correct=a["correct"], B_correct=b["correct"], B_minus_A_accuracy_pp=100 * (b["accuracy"] - a["accuracy"]),
                B_minus_A_F1_pp=100 * (b["F1"] - a["F1"])))
    csv_new(report / "VAL_200_class_paired_deltas.csv", class_deltas)
    csv_new(report / "VAL_112_ClassLevel_concept_metrics.csv", concept_rows)
    csv_new(report / "VAL1197_metrics.csv", sensitive_metrics); csv_new(report / "VAL1197_paired_B_minus_A.csv", sensitive_pairs)
    csv_new(report / "CROSS_INITIALIZATION_GAIN_COMPARISON.csv", gain_rows)
    csv_new(report / "VAL_image_predictions.csv", (dict(image_id=r["image_id"], class_id=r["label"],
        **{name: int(v["logits"][i].argmax()) for name, v in predictions.items()}) for i, r in enumerate(rows)))
    npz_new(report / "VAL_predictions.npz", image_ids=ids, labels=labels,
        **{name + "_" + k: v for name, values in predictions.items() for k, v in values.items()})
    json_new(report / "DECISION.json", decision)
    guard.clean()
    json_new(report / "EVALUATION_AUDIT.json", dict(status="COMPLETE", protocol=PROTOCOL, RUN_sha256=sha(out / "RUN.json"),
        source=source, input_contract=data["meta"], checkpoints={arm: a["checkpoint_sha256"] for arm, a in audits.items()},
        StageA1_audit_sha256=sha(old_audit_path), StageA1_saved_prediction_sha256=sha(old_prediction_path),
        StageA1_recomputed_from_saved_arrays_not_new_inference=True, StageA1_metrics_exactly_replayed=True,
        new_forward_audits=forward_audits, overlap=overlap, external_teacher_identical_sha256=p["external_probe_sha256"],
        targets_identical_sha256=p["stagea1_targets_sha256"], prediction_sha256=sha(report / "VAL_predictions.npz"),
        single_view_single_student=True, concept_GT_reporting_only=True, TEST_opened=False))
    lines = ["# Fixed KD cross-initialization replication", "", "A=base adapter + KD; B=the same + original Top-3 C3T.", "",
        "| Model | Overall % | Macro-F1 % | Balanced % | ClassLevel ConceptAcc % | ConceptMacroF1 % |", "|---|---:|---:|---:|---:|---:|"]
    for row in metrics:
        lines.append("| " + row["model"] + " | " + " | ".join(f'{100 * row[k]:.4f}' for k in
            ("Overall", "Macro_F1", "Balanced", "ClassLevel_concept_accuracy", "ClassLevel_concept_macro_F1")) + " |")
    lines += ["", "| Pair B-A | Overall pp | Macro-F1 pp | Corrected | Worsened | Net |", "|---|---:|---:|---:|---:|---:|"]
    for d in deltas:
        lines.append(f'| {d["candidate"]}-{d["reference"]} | {d["Overall_delta_pp"]:.4f} | {d["Macro_F1_delta_pp"]:.4f} | '
            f'{d["corrected"]} | {d["added_errors"]} | {d["net_correct"]} |')
    lines += ["", "Verdict: " + decision["verdict"], "",
        "The exact difference of paired gains is in CROSS_INITIALIZATION_GAIN_COMPARISON.csv (1198 and1197).",
        "Two StageA initializations each have one FT0. Positive signs alone do not establish stable practical or statistically significant gains.",
        "Across initializations, both the initial student and the frozen base-KL teacher change. This is not an isolated causal test of either factor.",
        "Class-level proxy concept scores do not establish image-level faithfulness; intervention ability is NOT AVAILABLE.",
        "Known TRAIN3340/VAL3310 duplicate retained in primary result; fixed1197 sensitivity reported separately.",
        "No TEST access, no epoch selection, no follow-up KD/Top-K search.", ""]
    with (report / "RESULTS.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    json_new(out / "FINAL_VAL_COMPLETE.json", dict(status="COMPLETE", report="evaluation", decision=decision,
        audit_sha256=sha(report / "EVALUATION_AUDIT.json"), TEST_opened=False))
    print("CROSS_KD_STAGEA0_FINAL_VAL_COMPLETE", report, "B_minus_A_pp", primary["Overall_delta_pp"], flush=True)
