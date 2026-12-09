"""Owner-run fixed epoch20 evaluation. No training, checkpoint selection or hyperparameter search."""
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import math
from pathlib import Path
import pickle
import time
import traceback
import zipfile

from .method import (ROOT, PACKAGE, PROTOCOL, require, sha, read_json, json_new, csv_new, npz_new,
    configure_paths, load_protocol, sources, training_sources, AccessGuard)


def task_only_val(config, source, train_rows, names, guard):
    """Original F0 split/identity checks, deliberately never indexing attribute_label."""
    import numpy as np
    from concept_consistent_reweight.data import identity, check_unique
    require(guard.phase == "EVALUATION_ONLY", "VAL before all training")
    require(sha(ROOT / config["val"]) == config["val_sha256"], "original VAL changed")
    with (ROOT / config["val"]).open("rb") as stream:
        original = pickle.load(stream)
    require(len(original) == 1198, "not original1198VAL")
    rows = [identity(row, i, config) for i, row in enumerate(original)]
    del original  # No concept field is extracted; the pickle necessarily deserializes all records.
    check_unique(rows)
    for field in ("image_id", "physical_key", "path"):
        require(not {r[field] for r in train_rows}.intersection(r[field] for r in rows), "TRAIN/VAL identity overlap")
    require(set(r["label"] for r in rows) == set(range(200))
            and all(r["class_name"] == names[r["label"]] for r in rows), "class mapping mismatch")
    guard.images = {Path(r["path"]).resolve() for r in train_rows + rows}
    historical = read_json(ROOT / config["image_reference"])["input_sha256"]
    for row in rows:
        row["image_sha256"] = sha(row["path"])
        require(historical.get(Path(row["path"]).relative_to(ROOT).as_posix()) == row["image_sha256"], "VAL image changed")
    left, right = {}, {}
    for row in train_rows:
        left.setdefault(row["image_sha256"], []).append(row)
    for row in rows:
        right.setdefault(row["image_sha256"], []).append(row)
    known = "96c64ec1d30fa7071f3809feea6caadd89b941ea5cbcde7133af4c89e27583a4"
    require(set(left) & set(right) == {known}, "original known content overlap changed")
    require(len(left[known]) == len(right[known]) == 1
            and left[known][0]["image_id"] == "3340" and right[known][0]["image_id"] == "3310"
            and left[known][0]["global_index"] == 4458 and right[known][0]["global_index"] == 732
            and left[known][0]["label"] == right[known][0]["label"] == 57, "not inherited same-class duplicate")
    return rows, None, dict(TRAIN_VAL_identity_disjoint=True, TRAIN_VAL_content_independent=False,
        inherited_same_bytes=dict(sha256=known, train_image_id="3340", val_image_id="3310", class_id=57),
        primary_val_images=1198, secondary_exclude_val_ids=["3310"],
        new_VAL_concepts_used_for_training=False, VAL_concept_fields_extracted=0)


def load_model(name, config, source, output, gate, device, original):
    import torch
    from concept_consistent_reweight.native import restore_clean, assert_frozen_modes
    from concept_consistent_reweight.audit import verify_state
    model, initial = restore_clean(config, source, 0, device)
    del initial
    if name == "C0":
        return model, {"checkpoint_sha256": source["checkpoint_sha256"], "strict": True}
    if name == "F0":
        reference = config["historical_F0"]
        checkpoint = ROOT / reference["checkpoint"]
        require(sha(checkpoint) == reference["checkpoint_sha256"], "authentic F0 weight SHA mismatch")
        packed = torch.load(checkpoint, map_location="cpu", weights_only=True)
        require(packed["protocol"] == reference["protocol"] and packed["arm"] == "F0", "not ordinary historical F0")
    else:
        checkpoint = output / name / "model_epoch20.pt"
        require(sha(checkpoint) == gate["arms"][name]["checkpoint_sha256"], "final checkpoint changed")
        packed = torch.load(checkpoint, map_location="cpu", weights_only=True)
        require(packed["protocol"] == PROTOCOL and packed["arm"] == name
                and packed["schedule_sha256"] == gate["schedule_sha256"]
                and packed["training_source_sha256"] == gate["training_source_sha256"], "wrong final arm binding")
    require(packed["seed"] == 0 and packed["epoch"] == 20 and packed["global_step"] == 1500
            and packed["initial_checkpoint_sha256"] == source["checkpoint_sha256"], "wrong initialization/final epoch")
    require(len(packed["state_dict"]) == 450, "not complete native450tensor state")
    model.load_state_dict(packed["state_dict"], strict=True)
    verify_state(model, packed["state_dict"])
    verify_state(model, original, frozen_only=True)
    model.eval().requires_grad_(False)
    assert_frozen_modes(model)
    return model, dict(checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=sha(checkpoint),
                       protocol=packed["protocol"], epoch=20, global_step=1500, strict=True)


def paired(candidate, reference, predictions, labels, rows, scores, concepts):
    import numpy as np
    old = predictions[reference]["logits"].argmax(1)
    new = predictions[candidate]["logits"].argmax(1)
    before, after = old == labels, new == labels
    corrected, worsened = ~before & after, before & ~after
    n01, n10 = int(corrected.sum()), int(worsened.sum())
    discordant = n01 + n10
    probability = min(1., 2 * sum(math.comb(discordant, i) for i in range(min(n01, n10) + 1)) / (2 ** discordant)) if discordant else 1.
    delta = dict(candidate=candidate, reference=reference, paired_images=len(labels),
        **{key + "_delta_pp": 100 * (scores[candidate][key] - scores[reference][key])
           for key in ("Overall", "Macro_F1", "Balanced", "Worst")},
        ClassLevel_native_concept_accuracy_delta_pp=(100 * (concepts[candidate]["accuracy"] - concepts[reference]["accuracy"])
             if concepts[candidate] is not None else None),
        corrected=n01, worsened=n10, net_corrected=n01 - n10,
        both_correct=int((before & after).sum()), both_wrong=int((~before & ~after).sum()),
        exact_McNemar_descriptive_p=probability)
    require(abs(delta["Overall_delta_pp"] - 100 * (n01 - n10) / len(labels)) < 1e-10, "paired delta mismatch")
    changes = [dict(candidate=candidate, reference=reference, image_id=row["image_id"], class_id=int(labels[i]),
        physical_key=row["physical_key"], previous_prediction=int(old[i]), current_prediction=int(new[i]),
        previous_correct=bool(before[i]), current_correct=bool(after[i]),
        change="corrected" if corrected[i] else "worsened" if worsened[i] else "still_correct" if after[i] else "still_wrong")
        for i, row in enumerate(rows)]
    return delta, changes


def historical_prediction_check(outputs, rows, config):
    import numpy as np
    reference = config["historical_F0"]
    path = ROOT / reference["predictions"]
    require(sha(path) == reference["predictions_sha256"], "historical F0 prediction identity mismatch")
    with np.load(path, allow_pickle=False) as archive:
        ids = [str(value) for value in archive["image_ids"]]
        require(len(ids) == len(set(ids)) == 1198, "invalid F0 reference IDs")
        positions = {image_id: i for i, image_id in enumerate(ids)}
        order = [positions[row["image_id"]] for row in rows]
        expected = archive["logits"][order]
        np.testing.assert_array_equal(archive["labels"][order], np.asarray([r["label"] for r in rows]))
        np.testing.assert_array_equal(outputs["logits"].argmax(1), expected.argmax(1))
        np.testing.assert_allclose(outputs["logits"], expected,
                                   atol=config["replay_logits_atol"], rtol=config["replay_logits_rtol"])
    return dict(status="PASS", images=1198, top1_exact=True,
        max_abs_logit_error=float(np.abs(outputs["logits"] - expected).max()), reference_sha256=reference["predictions_sha256"])


def decision_rule(deltas, config):
    lookup = {(row["candidate"], row["reference"]): row for row in deltas}
    a, b, f0 = (lookup[("C", reference)] for reference in ("A", "B", "F0"))
    controls = all(item["Overall_delta_pp"] > 0 and item["Macro_F1_delta_pp"] > 0 for item in (a, b))
    threshold = f0["Overall_delta_pp"] >= config["decision"]["C_minus_F0_Overall_pp_min"] and f0["Macro_F1_delta_pp"] > 0
    verdict = ("SEED0_SIGNAL_ONLY_REQUIRES_INDEPENDENT_SEEDS_AND_TRUE_LONG_TAIL_VALIDATION"
               if controls and threshold else "NO_INDEPENDENT_SELECTION_BENEFIT_STOP_NO_SEARCH"
               if not controls else "INSUFFICIENT_TASK_GAIN_STOP_NO_SEARCH")
    return dict(verdict=verdict, C_beats_both_controls_Overall_and_Macro_F1=controls,
        C_over_F0_at_least1pp_Overall_and_positive_Macro_F1=threshold,
        rule_fixed_before_VAL=True, independent_seed_evidence=False, true_long_tail_evidence=False,
        selection_improvement_attribution_allowed_in_this_fixed_setting=controls,
        historical_F0_difference_includes_common_view_and_auxiliary_loss_changes=True,
        random_control_is_conditioned_on_C_stable_pool_and_slot_budgets=True,
        no_K_alpha_loss_or_epoch_search=True, no_automatic_new_experiment=True)


def lite_bundle(output, report):
    paths = [output / name for name in ("PREPARED.json", "resolved_protocol.json", "train_manifest.csv",
                                        "schedule_plan.npz", "ALL_TRAINING_COMPLETE.json", "FINAL_EVALUATION_COMPLETE.json")]
    paths += [path for path in (output / "source_snapshot").rglob("*") if path.is_file()]
    for arm in ("A", "B", "C"):
        paths += [output / arm / name for name in ("initialization_and_scope.json", "training_audit.json",
            "epoch_curves.csv", "TRAIN_200_class_slot_coverage.csv", "batch_receipts.csv", "image_exposure_counts.npz")]
    paths += [path for path in report.rglob("*") if path.is_file()
              and path.name not in {"bundle_artifact_sha256.json", "VAL_predictions.npz"}]
    target = output / "CS_HVA_SEED0_RESULTS_LITE.zip"
    require(not target.exists(), "result ZIP already exists")
    identities = {p.relative_to(output).as_posix(): sha(p) for p in paths}
    manifest = report / "bundle_artifact_sha256.json"
    if manifest.is_file():
        require(read_json(manifest) == identities, "existing bundle input manifest changed")
    else:
        json_new(manifest, identities)
    paths.append(manifest)
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(output).as_posix())
    return target


def evaluate_run(output, requested_device, allow_val_concepts=False, guard=None, runtime=None, report_tag="evaluation"):
    import numpy as np
    import torch
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.native import restore_clean
    from concept_consistent_reweight.audit import verify_state
    from concept_consistent_reweight.data import load_train, load_val_for_evaluation
    from concept_consistent_reweight.evaluation import infer, task_metrics, concept_metrics, verify_c0_replay
    from .train import training_gate, environment

    config, source = load_protocol()
    prepared = read_json(output / "PREPARED.json")
    require(training_sources(sources()) == prepared["training_source_sha256"], "training source changed")
    gate = training_gate(output, config, prepared)
    require(read_json(output / "ALL_TRAINING_COMPLETE.json") == gate, "missing/changed paired training completion marker")
    complete = output / "FINAL_EVALUATION_COMPLETE.json"
    if complete.is_file():
        audit = read_json(complete)
        require(audit["VAL_class_concepts_read_for_metrics"] == bool(allow_val_concepts),
                "completed metric permission mode differs; do not silently rerun VAL")
        previous = output / audit["report_directory"]
        require(sha(previous / "evaluation_audit.json") == audit["evaluation_audit_sha256"]
                and sha(previous / "decision.json") == audit["decision_sha256"], "completed report changed")
        target = output / "CS_HVA_SEED0_RESULTS_LITE.zip"
        if not target.exists():
            target = lite_bundle(output, previous)
        print("REUSE_COMPLETE_EVALUATION additional_VAL_forwards=0", output, flush=True)
        print("RETURN_FILE", target, flush=True)
        return read_json(output / audit["report_directory"] / "decision.json")
    require(report_tag and len(report_tag) <= 64 and all(c.isascii() and (c.isalnum() or c in "_-") for c in report_tag),
            "simple report-tag required")
    report = output / report_tag
    require(not report.exists(), "report directory exists; a failed export can use a new --report-tag")
    report.mkdir()
    guard = guard or AccessGuard(config, source, output)
    device = torch.device(requested_device)
    require(torch.cuda.is_available() and device.type == "cuda", "CUDA required")
    device = torch.device("cuda", device.index if device.index is not None else 0)
    torch.cuda.set_device(device)
    configure_numeric(0)
    require(environment(device) == gate["arms"]["C"]["environment"], "evaluation environment differs from fixed training")
    if runtime is None:
        train_rows, _, _, _, names = load_train(config, source, 0, guard)
        teacher, original = restore_clean(config, source, 0, device)
    else:
        _, _, teacher, original, train_rows, names = runtime
    guard.phase = "EVALUATION_ONLY"
    if allow_val_concepts:
        rows, truth, overlap = load_val_for_evaluation(config, source, train_rows, names, guard)
    else:
        rows, truth, overlap = task_only_val(config, source, train_rows, names, guard)
    labels = np.asarray([row["label"] for row in rows], np.int64)
    ids = np.asarray([row["image_id"] for row in rows])
    predictions, metrics, classes, concept_rows, scores, concepts, timing, checkpoint_audits = {}, [], [], [], {}, {}, {}, {}
    per_class, matrices, sensitivity = {}, {}, []
    started = time.perf_counter()
    for name in ("C0", "F0", "A", "B", "C"):
        if name == "C0":
            model, receipt = teacher, dict(checkpoint_sha256=source["checkpoint_sha256"], strict=True)
        else:
            model, receipt = load_model(name, config, source, output, gate, device, original)
        predictions[name], timing[name] = infer(model, rows, config, device)
        scores[name], per_class[name], matrices[name] = task_metrics(labels, predictions[name]["logits"])
        if truth is not None:
            concepts[name], details = concept_metrics(predictions[name]["p"], truth)
            concept_rows.extend(dict(model=name, annotation_scope="preprocessed_class_level_VAL_reporting_only", **r) for r in details)
        else:
            concepts[name] = None
        metrics.append(dict(model=name, **{k: v for k, v in scores[name].items() if k != "worst_class_ids"},
            ClassLevel_native_concept_accuracy=concepts[name]["accuracy"] if truth is not None else None,
            ClassLevel_native_concept_macro_F1=concepts[name]["macro_F1"] if truth is not None else None,
            concept_metric_status="CLASS_LEVEL_FINAL_REPORTING_ONLY" if truth is not None else "NOT_COMPUTED_NO_VAL_CONCEPT_PERMISSION"))
        classes.extend(dict(model=name, class_name=names[r["class_id"]], **r) for r in per_class[name])
        keep = ids != "3310"
        subset, _, _ = task_metrics(labels[keep], predictions[name]["logits"][keep])
        sensitivity.append(dict(model=name, excluded_image_id="3310", **{k: v for k, v in subset.items() if k != "worst_class_ids"}))
        checkpoint_audits[name] = receipt
        if name == "C0":
            verify_c0_replay(predictions[name], rows, config, source, report)
            verify_state(teacher, original)
        else:
            final = torch.load(ROOT / receipt["checkpoint"], map_location="cpu", weights_only=True)
            verify_state(model, final["state_dict"])
            del final, model
            torch.cuda.empty_cache()
        print("FINAL_VAL_COMPLETE", name, "images=1198", flush=True)
    json_new(report / "historical_F0_prediction_replay.json", historical_prediction_check(predictions["F0"], rows, config))
    comparisons = [("C", "A"), ("C", "B"), ("C", "F0"), ("A", "F0"), ("B", "F0")]
    deltas, image_changes, class_deltas = [], [], []
    for candidate, reference in comparisons:
        delta, changes = paired(candidate, reference, predictions, labels, rows, scores, concepts)
        deltas.append(delta)
        image_changes.extend(changes)
        for cls in range(200):
            current, old = per_class[candidate][cls], per_class[reference][cls]
            class_deltas.append(dict(candidate=candidate, reference=reference, class_id=cls,
                class_name=names[cls], support=current["support"],
                accuracy_delta_pp=100 * (current["accuracy"] - old["accuracy"]),
                F1_delta_pp=100 * (current["F1"] - old["F1"]), net_corrected=current["correct"] - old["correct"]))
    decision = decision_rule(deltas, config)
    csv_new(report / "metrics.csv", metrics)
    csv_new(report / "paired_deltas.csv", deltas)
    csv_new(report / "paired_image_changes.csv", image_changes)
    csv_new(report / "all_200_class_metrics.csv", classes)
    csv_new(report / "all_200_class_deltas.csv", class_deltas)
    csv_new(report / "VAL1197_duplicate_sensitivity.csv", sensitivity)
    if concept_rows:
        csv_new(report / "ClassLevel_all_112_concept_metrics.csv", concept_rows)
    else:
        json_new(report / "concept_metrics_not_computed.json", dict(
            reason="No owner permission to extract VAL concept GT; no proxy truth or zero metrics were substituted",
            model_input_only_images=True, VAL_concept_fields_extracted=0))
    csv_new(report / "VAL_image_predictions.csv", (
        dict(model=name, val_index=i, image_id=row["image_id"], class_id=int(labels[i]),
             physical_key=row["physical_key"], prediction=int(predictions[name]["logits"][i].argmax()),
             correct=bool(predictions[name]["logits"][i].argmax() == labels[i]))
        for name in predictions for i, row in enumerate(rows)))
    npz_new(report / "VAL_predictions.npz", image_ids=ids, labels=labels,
            **{name + "_" + key: value for name, values in predictions.items() for key, value in values.items()})
    npz_new(report / "VAL_confusion_matrices.npz", **matrices)
    json_new(report / "split_access_and_inherited_overlap.json", overlap)
    json_new(report / "decision.json", decision)
    guard.clean()
    verify_state(teacher, original)
    json_new(report / "evaluation_audit.json", dict(status="COMPLETE", protocol=PROTOCOL,
        all_arms_fixed_epoch20_before_VAL=True, updates_per_arm=1500, checkpoints=checkpoint_audits,
        evaluation_source_sha256=sources(), native_inference_only=True, no_GT_interventions=True,
        VAL_concept_fields_extracted_for_reporting=bool(allow_val_concepts),
        concept_annotation_scope="preprocessed_class_level_attributes" if allow_val_concepts else "not_read",
        raw_image_attribute_file_opened=False, TRAIN_U_concept_GT_used=0, TEST_opened=False,
        validation_epoch_selection=False, no_hyperparameter_search=True, access_violations=guard.events,
        environment_matches_training_backend=True, environment=environment(device),
        timing=timing, elapsed_seconds=time.perf_counter() - started))
    lines = ["# CS-HVA fixed Seed0 results", "", "Verdict: **" + decision["verdict"] + "**.", "",
        "| Model | Overall % | Macro-F1 % | Balanced % | Worst % | ClassLevel native concept % |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in metrics:
        c = "NA" if row["ClassLevel_native_concept_accuracy"] is None else f'{100*row["ClassLevel_native_concept_accuracy"]:.4f}'
        lines.append(f'| {row["model"]} | {100*row["Overall"]:.4f} | {100*row["Macro_F1"]:.4f} | {100*row["Balanced"]:.4f} | {100*row["Worst"]:.4f} | {c} |')
    lines += ["", "C-A and C-B are primary; C-F0 also includes common mild augmentation and auxiliary CE changes.",
        "B is a conditional random control using recorded online-C stable pools/counts; see its own-model stability violations.",
        "One StageA seed0 only. No independent seed or genuine long-tail claim. No automatic follow-up/search.",
        "Full1198 original VAL is primary; inherited TRAIN3340/VAL3310 duplicate sensitivity is reported separately.",
        "Any reported concept metric uses preprocessed CLASS-level labels, not image-level Oracle truth.",
        "Local weights, C/B slot traces and full VAL_predictions.npz are excluded from the LITE transfer ZIP; preserve them locally."]
    with (report / "RESULTS.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    json_new(complete, dict(status="COMPLETE", report_directory=report_tag,
        VAL_class_concepts_read_for_metrics=bool(allow_val_concepts), evaluation_audit_sha256=sha(report / "evaluation_audit.json"),
        decision_sha256=sha(report / "decision.json")))
    archive = lite_bundle(output, report)
    print("RETURN_FILE", archive, flush=True)
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="cs_hva/runs/seed0")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--report-tag", default="evaluation", help="new output name for failed-export repair only")
    parser.add_argument("--allow-val-class-concepts", action="store_true",
                        help="explicit owner permission for FINAL class-level concept metrics; never training/selection")
    args = parser.parse_args()
    output = configure_paths(run_dir=args.run_dir)
    try:
        evaluate_run(output, args.device, args.allow_val_class_concepts, report_tag=args.report_tag)
    except BaseException as error:
        traceback.print_exc()
        json_new(output / ("failure_evaluation_" + str(time.time_ns()) + ".json"),
                 dict(status="STOPPED", error=repr(error), traceback=traceback.format_exc(), training_resumed=False))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
