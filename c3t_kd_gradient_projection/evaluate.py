"""Fixed final VAL only, after BOTH new endpoints have completed. Saved KD controls are not retrained."""
import csv
from .common import ROOT, PACKAGE, PROTOCOL, require, read_json, sha, json_new, csv_new, make_student, verify_gate


def both_training_complete(seed, p, out):
    other = PACKAGE / "runs" / ("stagea" + str(1 - seed) + "_ft0")
    require((other / "TRAINING_COMPLETE.json").exists(), "finish BOTH fixed initializations before any new VAL evaluation")
    done = read_json(other / "TRAINING_COMPLETE.json")
    audit = read_json(other / "projected/training_audit.json")
    require(done["status"] == audit["status"] == "COMPLETE" and done["protocol"] == PROTOCOL
        and done["stagea_seed"] == audit["stagea_seed"] == 1 - seed and done["finetune_seed"] == 0
        and done["epoch"] == audit["epoch"] == 20 and done["optimizer_updates"] == audit["optimizer_updates"] == 1500
        and done["RUN_sha256"] == audit["RUN_sha256"] == sha(other / "RUN.json")
        and read_json(other / "RUN.json")["source_sha256"] == read_json(out / "RUN.json")["source_sha256"]
        and done["training_audit_sha256"] == sha(other / "projected/training_audit.json")
        and done["checkpoint_sha256"] == audit["checkpoint_sha256"]
        and audit["initial_checkpoint_sha256"] == p["historical"][str(1 - seed)]["initial_checkpoint_sha256"]
        and not audit["VAL_opened"] and not audit["TEST_opened"], "other endpoint completion identity differs")
    return dict(stagea_seed=1 - seed, checkpoint_sha256=done["checkpoint_sha256"], completion_sha256=sha(other / "TRAINING_COMPLETE.json"))


def load_projected(seed, p, c, out, data, audit, original, device):
    import torch
    from concept_consistent_reweight.audit import verify_state
    from dino_sscbe.method import assert_frozen
    path = out / "projected/model_epoch20.pt"
    require(sha(path) == audit["checkpoint_sha256"], "new fixed checkpoint changed")
    packed = torch.load(path, map_location="cpu", weights_only=True)
    require(packed["protocol"] == PROTOCOL and packed["stagea_seed"] == seed and packed["finetune_seed"] == 0
        and packed["epoch"] == 20 and packed["global_step"] == 1500
        and packed["initial_checkpoint_sha256"] == packed["initial_KL_teacher_sha256"] == data["source"]["checkpoint_sha256"]
        and packed["external_probe_sha256"] == p["external_probe_sha256"] and packed["targets_sha256"] == p["teacher_targets_sha256"]
        and packed["input_contract"] == data["meta"] and packed["adapter_config"] == c["adapter"]
        and packed["fusion_interface"] == c["fusion_interface"] and packed["RUN_sha256"] == sha(out / "RUN.json")
        and packed["training_source_sha256"] == read_json(out / "RUN.json")["source_sha256"], "not this fixed projected endpoint")
    require(len(packed["state_dict"]) == 450 and len(packed["adapter_state_dict"]) == 4, "state layout differs")
    model, _ = make_student(seed, c, data["source"], device)
    model.core.load_state_dict(packed["state_dict"], strict=True)
    model.adapter.load_state_dict(packed["adapter_state_dict"], strict=True)
    verify_state(model.core, packed["state_dict"]); verify_state(model.adapter, packed["adapter_state_dict"])
    verify_state(model.core, original, frozen_only=True)
    model.eval().requires_grad_(False)
    assert_frozen(model, inference=True)
    return model


def saved_controls(seed, p, c, data, rows, labels, truth, features):
    import numpy as np
    from concept_consistent_reweight.evaluation import task_metrics, concept_metrics
    history = data["history"]
    complete, audit = read_json(history / "FINAL_VAL_COMPLETE.json"), read_json(history / "evaluation/EVALUATION_AUDIT.json")
    prediction = history / "evaluation/VAL_predictions.npz"
    require(complete["status"] == audit["status"] == "COMPLETE"
        and complete["audit_sha256"] == sha(history / "evaluation/EVALUATION_AUDIT.json")
        and audit["prediction_sha256"] == sha(prediction)
        and audit["RUN_sha256"] == p["historical"][str(seed)]["RUN_sha256"]
        and not audit["TEST_opened"], "saved KD evaluation provenance differs")
    aliases = {"B_KD": "StageA0_A", "C3T_KD": "StageA0_B"} if seed == 0 else {"B_KD": "B_KD", "C3T_KD": "C3T_KD"}
    # StageA0 KD evaluation originally reused the StageA1 manifest and did not export a duplicate manifest.
    manifest_path = ROOT / p["historical"]["1"]["run"] / "evaluation/VAL_manifest.csv"
    if seed == 0:
        linked = ROOT / p["historical"]["1"]["run"] / "evaluation"
        require(audit["StageA1_audit_sha256"] == sha(linked / "EVALUATION_AUDIT.json")
            and audit["StageA1_saved_prediction_sha256"] == sha(linked / "VAL_predictions.npz"), "StageA0 original VAL identity bridge differs")
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    require(len(manifest) == len(rows) == 1198 and len({r["image_id"] for r in rows}) == 1198, "VAL cardinality/unique IDs differ")
    for i, (old, row) in enumerate(zip(manifest, rows)):
        require(old["image_id"] == row["image_id"] and int(old["class_id"]) == row["label"] and int(old["global_index"]) == i
            and old["physical_key"] == row["physical_key"] and old["image_sha256"] == row["image_sha256"], "saved VAL ID/order/content differs")
    values = {}
    with np.load(prediction, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["image_ids"], np.asarray([r["image_id"] for r in rows]))
        np.testing.assert_array_equal(saved["labels"], labels)
        for name, alias in aliases.items():
            values[name] = {k: saved[alias + "_" + k].copy() for k in ("p", "logits")}
            require(values[name]["p"].shape == (1198, 112) and values[name]["logits"].shape == (1198, 200)
                and all(np.isfinite(v).all() for v in values[name].values())
                and ((values[name]["p"] >= 0) & (values[name]["p"] <= 1)).all(), "invalid saved native outputs")
    with (history / "evaluation/VAL_metrics.csv").open(newline="", encoding="utf-8") as stream:
        old_metrics = {r["model"]: r for r in csv.DictReader(stream)}
    for name, alias in aliases.items():
        scores, _, _ = task_metrics(labels, values[name]["logits"])
        concepts, _ = concept_metrics(values[name]["p"], truth)
        reference = old_metrics[alias]
        for key in ("Overall", "Macro_F1", "Balanced", "Worst"):
            require(scores[key] == float(reference[key]), "saved control metric does not exactly replay: " + name + "/" + key)
        require(concepts["accuracy"] == float(reference["ClassLevel_concept_accuracy"])
            and concepts["macro_F1"] == float(reference["ClassLevel_concept_macro_F1"]), "saved control concept metric differs")
        key = "A" if seed == 0 and name == "B_KD" else "B" if seed == 0 else name
        require(audit["checkpoints"][key] == data["history_audits"][name]["checkpoint_sha256"], "saved prediction checkpoint differs")
    return values, dict(source=history.relative_to(ROOT).as_posix(), prediction_sha256=sha(prediction),
        evaluation_audit_sha256=sha(history / "evaluation/EVALUATION_AUDIT.json"), exact_metric_replay=True,
        identity_order_image_bytes_and_class_order_checked=True, manifest_source=manifest_path.relative_to(ROOT).as_posix(), aliases=aliases)


def execute(seed, p, c, out, data, guard, device_name):
    import numpy as np
    import torch
    from c3t_stagea1.common import owner_device
    from concept_consistent_reweight.native import restore_clean
    from concept_consistent_reweight.data import load_val_for_evaluation
    from concept_consistent_reweight.audit import state_sha
    from concept_consistent_reweight.evaluation import task_metrics, concept_metrics, compare
    from dino_sscbe.evaluate import infer_adapter
    from rced.method import environment, npz_new
    from .train import completed
    verify_gate(seed, p, out, data)
    audit = completed(seed, p, out, data)
    require(audit is not None, "fixed epoch20 endpoint must finish before VAL")
    # Permission changes ONLY after both new endpoints have immutable completion records.
    other = both_training_complete(seed, p, out)
    report = out / "evaluation"
    require(not report.exists() and not (out / "FINAL_VAL_COMPLETE.json").exists(), "no repeat/partial evaluation overwrite")
    device = owner_device(device_name, 0)
    require(environment(device) == data["meta"]["expected_environment"], "VAL numerical backend differs")
    guard.phase = "EVALUATION_ONLY"
    other_checkpoint = PACKAGE / "runs" / ("stagea" + str(1 - seed) + "_ft0") / "projected/model_epoch20.pt"
    require(sha(other_checkpoint) == other["checkpoint_sha256"], "other completed fixed checkpoint changed")
    rows, truth, overlap = load_val_for_evaluation(c, data["source"], data["rows"], data["names"], guard)
    labels, ids = np.asarray([r["label"] for r in rows], np.int64), np.asarray([r["image_id"] for r in rows])
    cache_dir = ROOT / "dino_sscbe/runs/seed0/evaluation"
    cache_audit = read_json(cache_dir / "VAL_DINO_cache_audit.json")
    cache_file = cache_dir / "VAL_DINO_features.npz"
    require(sha(cache_file) == cache_audit["cache_sha256"] == "5880a7c9391277eca11c882b5d94191b7c4ed4a627223e220ac361670929cdc1"
        and cache_audit["official_identity_sha256"] == c["dino"]["identity_sha256"]
        and cache_audit["encoder_weights_sha256"] == c["dino"]["weights_sha256"]
        and cache_audit["encoder_frozen_unchanged"] and not cache_audit["used_for_training_or_selection"], "VAL DINO cache identity differs")
    with np.load(cache_file, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["image_ids"], ids); np.testing.assert_array_equal(saved["labels"], labels)
        np.testing.assert_array_equal(saved["image_sha256"], np.asarray([r["image_sha256"] for r in rows]))
        features = saved["features"].copy()
    require(features.shape == (1198, 768) and features.dtype == np.float32 and np.isfinite(features).all(), "VAL feature layout differs")
    predictions, reference = saved_controls(seed, p, c, data, rows, labels, truth, features)
    frozen_teacher, original = restore_clean(c, data["source"], seed, device)
    del frozen_teacher
    model = load_projected(seed, p, c, out, data, audit, original, device)
    before = state_sha(model.state_dict())
    predictions["PROJECTED"], inference = infer_adapter(model, rows, c, features, device)
    require(state_sha(model.state_dict()) == before, "VAL changed weights or BN")
    del model
    metrics, class_rows, concept_rows, pairs, changes, class_deltas = [], [], [], [], [], []
    sensitive_metrics, sensitive_pairs, all_scores, all_concepts, matrices = [], [], {}, {}, {}
    keep = ~np.isin(ids, p["duplicate_exclude_ids"])
    require(int(keep.sum()) == 1197, "fixed duplicate sensitivity ID absent")
    for count, mask in ((1198, np.ones(1198, bool)), (1197, keep)):
        sub_rows = [r for i, r in enumerate(rows) if mask[i]]
        sub = {name: {k: v[mask] for k, v in values.items()} for name, values in predictions.items()}
        scores, concepts, per_class = {}, {}, {}
        for name, values in sub.items():
            scores[name], classes, matrix = task_metrics(labels[mask], values["logits"])
            concepts[name], crows = concept_metrics(values["p"], truth[mask])
            row = dict(model=name, stagea_seed=seed, finetune_seed=0,
                **{k: scores[name][k] for k in ("Overall", "Macro_F1", "Balanced", "Worst", "images", "correct")},
                ClassLevel_concept_accuracy=concepts[name]["accuracy"], ClassLevel_concept_macro_F1=concepts[name]["macro_F1"])
            if count == 1198:
                metrics.append(row); class_rows.extend(dict(model=name, **r) for r in classes)
                concept_rows.extend(dict(model=name, **r) for r in crows)
                per_class[name] = classes; matrices[name] = matrix
            else:
                sensitive_metrics.append(row)
        for control in ("C3T_KD", "B_KD"):
            delta, detail = compare("PROJECTED", control, sub, labels[mask], sub_rows, scores, concepts)
            delta["ClassLevel_concept_macro_F1_delta_pp"] = 100 * (concepts["PROJECTED"]["macro_F1"] - concepts[control]["macro_F1"])
            delta.update(stagea_seed=seed, finetune_seed=0)
            if count == 1198:
                pairs.append(delta); changes.extend(detail)
                for y in range(200):
                    new, old = per_class["PROJECTED"][y], per_class[control][y]
                    class_deltas.append(dict(candidate="PROJECTED", reference=control, class_id=y, support=new["support"],
                        accuracy_delta_pp=100 * (new["accuracy"] - old["accuracy"]), F1_delta_pp=100 * (new["F1"] - old["F1"]),
                        corrected_minus_worsened=new["correct"] - old["correct"]))
            else:
                sensitive_pairs.append(delta)
        if count == 1198:
            all_scores, all_concepts = scores, concepts
    primary = pairs[0]
    positive = primary["Overall_delta_pp"] > 0 and primary["Macro_F1_delta_pp"] > 0
    decision = dict(primary="PROJECTED minus frozen C3T_KD within the same initialization", stagea_seed=seed,
        Overall_delta_pp=primary["Overall_delta_pp"], Macro_F1_delta_pp=primary["Macro_F1_delta_pp"],
        verdict="POSITIVE_WITHIN_THIS_INITIALIZATION_NOT_CAUSAL_PROOF" if positive else "NO_JOINT_TASK_METRIC_GAIN_STOP_NO_SEARCH",
        concept_accuracy_decreased=all_concepts["PROJECTED"]["accuracy"] < all_concepts["C3T_KD"]["accuracy"],
        concept_macro_F1_decreased=all_concepts["PROJECTED"]["macro_F1"] < all_concepts["C3T_KD"]["macro_F1"],
        norm_and_effective_KD_strength_also_changed=True, Euclidean_projection_does_not_guarantee_Adam_descent=True,
        intervention_ability="NOT_AVAILABLE", no_automatic_followup=True, TEST_used=False)
    report.mkdir(exist_ok=False)
    csv_new(report / "VAL_metrics.csv", metrics); csv_new(report / "VAL_paired_deltas.csv", pairs)
    csv_new(report / "VAL_paired_image_changes.csv", changes)
    csv_new(report / "VAL_200_class_metrics.csv", class_rows); csv_new(report / "VAL_200_class_paired_deltas.csv", class_deltas)
    csv_new(report / "VAL_112_ClassLevel_concept_metrics.csv", concept_rows)
    csv_new(report / "VAL1197_metrics.csv", sensitive_metrics); csv_new(report / "VAL1197_paired_deltas.csv", sensitive_pairs)
    csv_new(report / "VAL_manifest.csv", (dict(global_index=i, image_id=r["image_id"], class_id=r["label"],
        physical_key=r["physical_key"], image_sha256=r["image_sha256"]) for i, r in enumerate(rows)))
    csv_new(report / "VAL_image_predictions.csv", (dict(image_id=r["image_id"], class_id=r["label"],
        **{name: int(v["logits"][i].argmax()) for name, v in predictions.items()}) for i, r in enumerate(rows)))
    npz_new(report / "VAL_predictions.npz", image_ids=ids, labels=labels, image_sha256=np.asarray([r["image_sha256"] for r in rows]),
        **{name + "_" + k: v for name, values in predictions.items() for k, v in values.items()})
    npz_new(report / "VAL_confusion_matrices.npz", **matrices)
    json_new(report / "DECISION.json", decision)
    json_new(report / "TRAIN_conflict_summary.json", read_json(out / "projected/conflict_summary.json"))
    lines = ["# Frozen final VAL: asymmetric joint KD projection", "", "StageA" + str(seed) + "/FT0; fixed epoch20/1500 updates; single model, single view.", "",
        "| Model | Overall % | Macro-F1 % | Balanced % | Worst % | ClassLevel ConceptAcc % | ClassLevel ConceptMacroF1 % |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for row in metrics:
        lines.append("| " + row["model"] + " | " + " | ".join(f'{100 * row[k]:.4f}' for k in
            ("Overall", "Macro_F1", "Balanced", "Worst", "ClassLevel_concept_accuracy", "ClassLevel_concept_macro_F1")) + " |")
    lines += ["", "| Pair | Overall pp | Macro-F1 pp | Corrected | Worsened | Net |", "|---|---:|---:|---:|---:|---:|"]
    for row in pairs:
        lines.append(f'| PROJECTED - {row["reference"]} | {row["Overall_delta_pp"]:.4f} | {row["Macro_F1_delta_pp"]:.4f} | '
                     f'{row["corrected"]} | {row["added_errors"]} | {row["net_correct"]} |')
    lines += ["", "Decision: " + decision["verdict"], "",
        "Read VAL1197_metrics.csv and VAL1197_paired_deltas.csv alongside the full1198 primary result.",
        "Projection removes one raw Euclidean KD conflict component; it also changes effective KD norm and Adam moments.",
        "A positive result does not prove that historical KD-C3T classification differences were caused mainly by gradient conflict.",
        "Context/adapter group conflicts and actual Adam displacements are in projected/gradient_projection_batches.csv.",
        "Class-level concept metrics are proxies, not image-level faithfulness or intervention scores.",
        "Known TRAIN3340/VAL3310 content duplicate retained in primary result; no TEST access or epoch/parameter selection.",
        "Both new initializations were trained before this evaluation; compare both reports without selecting the better endpoint.", ""]
    with (report / "RESULTS.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    guard.clean()
    json_new(report / "EVALUATION_AUDIT.json", dict(status="COMPLETE", protocol=PROTOCOL, stagea_seed=seed, finetune_seed=0,
        RUN_sha256=sha(out / "RUN.json"), checkpoint_sha256=audit["checkpoint_sha256"], fixed_epoch=20,
        controls=reference, other_new_initialization_complete=other, inference=inference, overlap=overlap,
        prediction_sha256=sha(report / "VAL_predictions.npz"), single_view_single_student=True,
        concept_GT_reporting_only=True, no_VAL_selection=True, TEST_opened=False))
    json_new(out / "FINAL_VAL_COMPLETE.json", dict(status="COMPLETE", report="evaluation", stagea_seed=seed,
        audit_sha256=sha(report / "EVALUATION_AUDIT.json"), decision=decision, TEST_opened=False))
    print("JOINT_PROJECTION_FINAL_VAL_COMPLETE", seed, report, "PROJECTED_minus_C3T_KD_pp", primary["Overall_delta_pp"], flush=True)
