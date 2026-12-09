"""Final epoch20, full original VAL reporting. This module is imported after training."""
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .audit import (ROOT, require, sha, json_new, csv_new, npz_new, verify_state)
from .data import EvalImages, load_val_for_evaluation
from .native import restore_clean, native_forward, check_original_path, assert_frozen_modes


def task_metrics(labels, logits):
    prediction = logits.argmax(1)
    confusion = np.zeros((200, 200), dtype=np.int64)
    np.add.at(confusion, (labels, prediction), 1)
    support, predicted = confusion.sum(1), confusion.sum(0)
    true_positive = confusion.diagonal()
    recall = np.divide(true_positive, support, out=np.zeros(200, dtype=float), where=support > 0)
    precision = np.divide(true_positive, predicted, out=np.zeros(200, dtype=float), where=predicted > 0)
    f1 = np.divide(2 * true_positive, support + predicted, out=np.zeros(200, dtype=float), where=(support + predicted) > 0)
    supported = support > 0
    require(supported.all(), "VAL/subset must retain support for all 200 classes")
    summary = dict(Overall=float(true_positive.sum() / support.sum()), Macro_F1=float(f1.mean()),
        Balanced=float(recall.mean()), Worst=float(recall.min()), images=int(support.sum()),
        correct=int(true_positive.sum()), worst_class_ids=np.flatnonzero(recall == recall.min()).tolist())
    classes = [dict(class_id=y, support=int(support[y]), predicted=int(predicted[y]),
        correct=int(true_positive[y]), errors=int(support[y] - true_positive[y]),
        accuracy=float(recall[y]), precision=float(precision[y]), recall=float(recall[y]), F1=float(f1[y]))
        for y in range(200)]
    return summary, classes, confusion


def concept_metrics(probabilities, truth):
    positive = probabilities >= .5
    actual = truth.astype(bool)
    correct = positive == actual
    tp, tn = (positive & actual).sum(0), (~positive & ~actual).sum(0)
    fp, fn = (positive & ~actual).sum(0), (~positive & actual).sum(0)
    recall = np.divide(tp, tp + fn, out=np.zeros(112, dtype=float), where=tp + fn > 0)
    precision = np.divide(tp, tp + fp, out=np.zeros(112, dtype=float), where=tp + fp > 0)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(112, dtype=float), where=2 * tp + fp + fn > 0)
    summary = dict(accuracy=float(correct.mean()), macro_F1=float(f1.mean()),
        positive_recall=float(tp.sum() / (tp + fn).sum()),
        negative_recall=float(tn.sum() / (tn + fp).sum()),
        images=len(truth), concepts=112, threshold=.5, GT_scope="VAL_REPORTING_ONLY_AFTER_ALL_TRAINING")
    rows = [dict(concept_index=i, accuracy=float(correct[:, i].mean()), precision=float(precision[i]),
        recall=float(recall[i]), F1=float(f1[i]), TP=int(tp[i]), TN=int(tn[i]), FP=int(fp[i]), FN=int(fn[i]))
        for i in range(112)]
    return summary, rows


def infer(model, rows, config, device, verify_every_batch=False):
    loader = DataLoader(EvalImages(rows, config), batch_size=64, shuffle=False, num_workers=0,
                        generator=torch.Generator().manual_seed(990003))
    p_all, logits_all = [], []
    path_error = 0.
    started = time.perf_counter()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for step, (indices, images) in enumerate(loader):
            require(np.array_equal(indices.numpy(), np.arange(step * 64, min(step * 64 + 64, len(rows)))),
                    "VAL evaluation order drift")
            images = images.to(device)
            p, z, logits = native_forward(model, images)
            if verify_every_batch or step == 0:
                path_error = max(path_error, check_original_path(model, images, (p, z, logits), config))
            require(torch.isfinite(p).all() and torch.isfinite(logits).all(), "nonfinite VAL predictions")
            p_all.append(p.cpu().numpy()); logits_all.append(logits.cpu().numpy())
    torch.cuda.synchronize()
    return dict(p=np.concatenate(p_all), logits=np.concatenate(logits_all)), dict(
        elapsed_seconds=time.perf_counter() - started,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)),
        original_native_path_max_logit_error=path_error,
        original_path_checked_batches=len(loader) if verify_every_batch else 1)


def verify_c0_replay(outputs, rows, config, source, output):
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    with np.load(ROOT / source["reference_predictions"], allow_pickle=False) as reference:
        ids = [str(i) for i in reference["image_ids"]]
        require(len(ids) == len(set(ids)) == len(rows) and set(ids) == {r["image_id"] for r in rows},
                "C0 reference identity mismatch")
        positions = {key: i for i, key in enumerate(ids)}
        order = [positions[r["image_id"]] for r in rows]
        reference_logits, reference_p = reference["logits"][order], reference["native"][order]
        np.testing.assert_array_equal(labels, reference["labels"][order])
        np.testing.assert_allclose(outputs["logits"], reference_logits,
            atol=config["replay_logits_atol"], rtol=config["replay_logits_rtol"])
        np.testing.assert_allclose(outputs["p"], reference_p, atol=config["replay_p_atol"], rtol=0)
        np.testing.assert_array_equal(outputs["logits"].argmax(1), reference_logits.argmax(1))
        max_logits = float(np.max(np.abs(outputs["logits"] - reference_logits)))
        max_p = float(np.max(np.abs(outputs["p"] - reference_p)))
    accuracy = float((outputs["logits"].argmax(1) == labels).mean())
    require(abs(accuracy - source["expected_C0_overall"]) < 1e-15, "C0 overall did not strictly reproduce")
    audit = dict(status="PASS", images=1198, all_1198_top1_decisions_exactly_reproduced=True,
        Overall=accuracy, max_abs_logits_error=max_logits, max_abs_probability_error=max_p,
        logits_atol=config["replay_logits_atol"], logits_rtol=config["replay_logits_rtol"], p_atol=config["replay_p_atol"],
        reference_sha256=sha(ROOT / source["reference_predictions"]),
        checkpoint_sha256=source["checkpoint_sha256"], strict_state_restore=True,
        tolerance_policy="historical fp32 backend tolerance; exact labels/top1; no rounded metric substitution")
    json_new(output / "C0_strict_replay.json", audit)
    return audit


def compare(candidate, reference, predictions, labels, rows, scores, concept_scores):
    old = predictions[reference]["logits"].argmax(1)
    new = predictions[candidate]["logits"].argmax(1)
    before, after = old == labels, new == labels
    corrected, added = ~before & after, before & ~after
    paired = after.astype(np.int64) - before.astype(np.int64)
    delta = dict(candidate=candidate, reference=reference, paired_images=len(labels),
        **{key + "_delta_pp": 100 * (scores[candidate][key] - scores[reference][key])
           for key in ("Overall", "Macro_F1", "Balanced", "Worst")},
        Concept_accuracy_delta_pp=100 * (concept_scores[candidate]["accuracy"] - concept_scores[reference]["accuracy"]),
        corrected=int(corrected.sum()), added_errors=int(added.sum()), net_correct=int(paired.sum()),
        both_correct=int((before & after).sum()), both_wrong=int((~before & ~after).sum()),
        paired_accuracy_difference_pp=float(paired.mean()) * 100)
    require(abs(delta["paired_accuracy_difference_pp"] - delta["Overall_delta_pp"]) < 1e-10, "unpaired VAL prediction comparison")
    changes = []
    for i, row in enumerate(rows):
        state = "corrected" if corrected[i] else "added_error" if added[i] else "still_correct" if after[i] else "still_wrong"
        changes.append(dict(candidate=candidate, reference=reference, image_id=row["image_id"], class_id=int(labels[i]),
            physical_key=row["physical_key"], previous_prediction=int(old[i]), current_prediction=int(new[i]),
            previous_correct=bool(before[i]), current_correct=bool(after[i]), paired_correctness_delta=int(paired[i]), change=state))
    return delta, changes


def evaluate_all(config, source, seed, teacher, original, train_rows, names, output, device, guard):
    require(guard.phase == "EVALUATION_ONLY" and all((output / arm / "model_epoch20.pt").is_file() for arm in config["arms"]),
            "finish every epoch20 arm before VAL")
    rows, truth, limitation = load_val_for_evaluation(config, source, train_rows, names, guard)
    json_new(output / "split_access_and_inherited_overlap.json", limitation)
    labels = np.asarray([row["label"] for row in rows], np.int64)
    ids = np.asarray([row["image_id"] for row in rows])
    predictions, timing = {}, {}
    predictions["C0"], timing["C0"] = infer(teacher, rows, config, device, verify_every_batch=True)
    verify_state(teacher, original)
    replay = verify_c0_replay(predictions["C0"], rows, config, source, output)
    for arm in config["arms"]:
        model, initial = restore_clean(config, source, seed, device)
        del initial
        checkpoint = torch.load(output / arm / "model_epoch20.pt", map_location="cpu", weights_only=True)
        require(checkpoint["protocol"] == config["protocol"] and checkpoint["seed"] == seed and checkpoint["arm"] == arm
                and checkpoint["epoch"] == 20 and checkpoint["global_step"] == 1500, "wrong final checkpoint")
        require(checkpoint["initial_checkpoint_sha256"] == source["checkpoint_sha256"]
                and checkpoint["frozen_train_weights_sha256"] == sha(output / "frozen_train_weights.npz"), "wrong initialization/weight-plan binding")
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        verify_state(model, checkpoint["state_dict"]); verify_state(model, original, frozen_only=True)
        model.eval().requires_grad_(False)
        assert_frozen_modes(model)
        predictions[arm], timing[arm] = infer(model, rows, config, device)
        verify_state(model, checkpoint["state_dict"])
        del model, checkpoint
        torch.cuda.empty_cache()
    scores, concept_scores, matrices = {}, {}, {}
    metrics, classes, concepts, image_predictions, sensitivity = [], [], [], [], []
    keep = ids != "3310"
    for arm, values in predictions.items():
        scores[arm], perclass, matrices[arm] = task_metrics(labels, values["logits"])
        concept_scores[arm], perconcept = concept_metrics(values["p"], truth)
        concepts.extend(dict(arm=arm, **row) for row in perconcept)
        pred = values["logits"].argmax(1)
        for row in perclass:
            y = row["class_id"]
            subset = labels == y
            classes.append(dict(arm=arm, class_name=names[y], native_concept_accuracy=float(((values["p"][subset] >= .5)
                                == truth[subset].astype(bool)).mean()), **row))
        metrics.append(dict(arm=arm, **{key: value for key, value in scores[arm].items() if key != "worst_class_ids"},
            Concept_accuracy=concept_scores[arm]["accuracy"], Concept_macro_F1=concept_scores[arm]["macro_F1"],
            training_epochs=0 if arm == "C0" else 20, evaluation_seconds=timing[arm]["elapsed_seconds"],
            peak_allocated_bytes=timing[arm]["peak_allocated_bytes"]))
        for i, row in enumerate(rows):
            image_predictions.append(dict(arm=arm, image_id=row["image_id"], class_id=int(labels[i]),
                physical_key=row["physical_key"], prediction=int(pred[i]), correct=bool(pred[i] == labels[i]),
                native_concept_accuracy=float(((values["p"][i] >= .5) == truth[i].astype(bool)).mean())))
        subscore, _, _ = task_metrics(labels[keep], values["logits"][keep])
        subconcepts, _ = concept_metrics(values["p"][keep], truth[keep])
        sensitivity.append(dict(arm=arm, **{key: value for key, value in subscore.items() if key != "worst_class_ids"},
            Concept_accuracy=subconcepts["accuracy"], excluded_VAL_image_id="3310"))
        npz_new(output / f"{arm}_VAL_predictions.npz", image_ids=ids, labels=labels, logits=values["logits"], native=values["p"])
    deltas, changes = [], []
    for candidate, reference in (("CW", "F0"), ("CW", "RW"), ("RW", "F0"), ("CW", "C0"), ("F0", "C0")):
        delta, records = compare(candidate, reference, predictions, labels, rows, scores, concept_scores)
        deltas.append(delta); changes.extend(records)
    csv_new(output / "final_metrics.csv", metrics)
    csv_new(output / "all_200_class_metrics.csv", classes)
    csv_new(output / "all_112_concept_metrics.csv", concepts)
    csv_new(output / "paired_deltas.csv", deltas)
    csv_new(output / "corrections_and_added_errors.csv", changes)
    csv_new(output / "VAL_image_predictions.csv", image_predictions)
    csv_new(output / "VAL1197_duplicate_sensitivity.csv", sensitivity)
    npz_new(output / "VAL_confusion_matrices.npz", **matrices)
    threshold = config["clear_gain_min_pp"]
    supported = all(row["Overall_delta_pp"] >= threshold and row["Macro_F1_delta_pp"] >= threshold for row in deltas[:2])
    verdict = "SINGLE_SEED_REWEIGHTING_SIGNAL_NOT_STATISTICAL_CONFIRMATION" if supported else "METHOD_NOT_SUPPORTED_NO_CLEAR_ADVANTAGE_OVER_F0_AND_RW"
    json_new(output / "final_inference_checks.json", dict(status="PASS", C0_replay=replay, inference=timing,
        checkpoint_selection="fixed_epoch20", VAL_first_opened_after_all_training=True, TEST_accessed=False,
        no_GT_in_model_inputs=True, all_new_checkpoints_strictly_restored=True, paired_image_ids_aligned=True,
        teacher_and_frozen_state_bitwise_unchanged=True))
    guard.clean()
    return dict(verdict=verdict, scores=scores, concept_scores=concept_scores, paired_deltas=deltas,
        primary_comparisons=["CW-F0", "CW-RW"], C0_is_context_only=True, C0_replay=replay,
        decision_rule=f"CW must improve both Overall and Macro-F1 by >= {threshold:g} pp over BOTH same-protocol F0 and RW",
        decision_scope="fixed descriptive engineering threshold; one seed is not statistical significance",
        no_new_tuning_if_unsupported=True, evaluation_timing=timing, original_split_limitation=limitation,
        full_VAL1198_primary=True, no_VAL_or_TEST_used_to_construct_weights=True,
        concept_GT_scope="TRAIN-L only for prototypes/BCE; VAL for reporting only after all training; TRAIN-U never extracted",
        attribution="F0/RW/CW differ only in fixed task CE weights; CW-F0 measures total reweighting benefit and CW-RW tests concept-consistent selection against equal class-count random selection")


def write_brief(output, result):
    lines = ["# Concept-Consistent Reweighting: fixed F0/RW/CW experiment", "", "Verdict: **" + result["verdict"] + "**", "",
        "F0 is a new independent Concept-Faithful run from clean StageA epoch100, not a historical trained model.",
        "C0 is untrained clean context; primary paired comparisons are CW-F0 and CW-RW.", "",
        "| Arm | Overall % | Macro-F1 % | Balanced % | Worst % | Concept Acc % |",
        "|---|---:|---:|---:|---:|---:|"]
    for arm in ("C0", "F0", "RW", "CW"):
        score = result["scores"][arm]
        values = [100 * score[key] for key in ("Overall", "Macro_F1", "Balanced", "Worst")]
        values.append(100 * result["concept_scores"][arm]["accuracy"])
        lines.append("| " + arm + " | " + " | ".join(f"{value:.4f}" for value in values) + " |")
    lines += ["", "| Paired difference | Overall pp | Macro-F1 pp | Balanced pp | Worst pp | Corrected | Added errors |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in result["paired_deltas"][:2]:
        lines.append(f"| {row['candidate']}-{row['reference']} | {row['Overall_delta_pp']:.4f} | {row['Macro_F1_delta_pp']:.4f} | "
                     f"{row['Balanced_delta_pp']:.4f} | {row['Worst_delta_pp']:.4f} | {row['corrected']} | {row['added_errors']} |")
    lines += ["", result["decision_rule"], "If unsupported, stop without tuning, resampling, new losses or modules.",
        "Weight-plan evidence: TRAIN_200_class_weight_plan.csv, TRAIN_image_weight_plan.csv and weight_mechanism_checks.json.",
        "Actual per-class upweight counts and batch-normalized exposure are in each arm's TRAIN_actual_200_class_weight_exposures.csv.",
        "All 200 VAL classes, paired per-image corrections and added errors are in all_200_class_metrics.csv and corrections_and_added_errors.csv.",
        "Teacher, prototypes, q25 and raw weights 1/2 were fixed on TRAIN only before all optimization. No historical VAL weak-class list was consumed.",
        "The original same-class byte duplicate TRAIN3340/VAL3310 remains; full1198 VAL is primary with separate1197 sensitivity. Content independence is not claimed.", ""]
    with (output / "RESULTS.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))

