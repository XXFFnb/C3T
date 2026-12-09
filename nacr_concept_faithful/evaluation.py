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


def nontrue_rivals(logits, labels):
    scores = logits.astype(np.float64).copy()
    scores[np.arange(len(labels)), labels] = -np.inf
    return np.argsort(-scores, axis=1, kind="stable")[:, :5]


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


def compare(candidate, reference, outputs, labels, rows, summaries, concepts_summary):
    before = outputs[reference]["logits"].argmax(1)
    after = outputs[candidate]["logits"].argmax(1)
    old_correct, new_correct = before == labels, after == labels
    old_rivals = nontrue_rivals(outputs[reference]["logits"], labels)
    new_rivals = nontrue_rivals(outputs[candidate]["logits"], labels)
    corrections = int((~old_correct & new_correct).sum())
    added = int((old_correct & ~new_correct).sum())
    changes, jaccard = [], []
    for i, row in enumerate(rows):
        intersection = len(set(old_rivals[i].tolist()) & set(new_rivals[i].tolist()))
        overlap = intersection / (10 - intersection)
        jaccard.append(overlap)
        if not old_correct[i] and new_correct[i]:
            change = "corrected"
        elif old_correct[i] and not new_correct[i]:
            change = "added_error"
        elif old_correct[i] and new_correct[i]:
            change = "still_correct"
        elif before[i] != after[i]:
            change = "wrong_to_different_wrong"
        else:
            change = "same_error"
        changes.append(dict(candidate=candidate, reference=reference, image_id=row["image_id"], class_id=int(labels[i]),
            physical_key=row["physical_key"], previous_prediction=int(before[i]), current_prediction=int(after[i]),
            change=change, previous_strongest_rival=int(old_rivals[i, 0]), current_strongest_rival=int(new_rivals[i, 0]),
            previous_top5_rivals=json.dumps(old_rivals[i].tolist()), current_top5_rivals=json.dumps(new_rivals[i].tolist()),
            rival_changed=bool(old_rivals[i, 0] != new_rivals[i, 0]), top5_rival_jaccard=overlap))
    summary = dict(candidate=candidate, reference=reference,
        **{key + "_delta_pp": 100 * (summaries[candidate][key] - summaries[reference][key])
           for key in ("Overall", "Macro_F1", "Balanced", "Worst")},
        Concept_accuracy_delta_pp=100 * (concepts_summary[candidate]["accuracy"] - concepts_summary[reference]["accuracy"]),
        corrected=corrections, added_errors=added, net_correct=corrections - added,
        strongest_rival_changed=int((old_rivals[:, 0] != new_rivals[:, 0]).sum()),
        top5_rival_mean_jaccard=float(np.mean(jaccard)))
    return summary, changes


def evaluate_all(config, source, seed, teacher, original, train_rows, names, output, device, guard):
    require(all((output / arm / "model_epoch20.pt").is_file() for arm in config["arms"]),
            "all training arms must reach fixed epoch20 before any VAL access")
    rows, concept_truth, limitation = load_val_for_evaluation(config, source, train_rows, names, guard)
    json_new(output / "split_access_and_inherited_overlap.json", limitation)
    labels = np.asarray([r["label"] for r in rows], dtype=np.int64)
    ids = np.asarray([r["image_id"] for r in rows])
    outputs, timing = {}, {}
    outputs["C0"], timing["C0"] = infer(teacher, rows, config, device, verify_every_batch=True)
    verify_state(teacher, original)
    replay = verify_c0_replay(outputs["C0"], rows, config, source, output)
    for arm in config["arms"]:
        model, initial = restore_clean(config, source, seed, device)
        del initial
        packed = torch.load(output / arm / "model_epoch20.pt", map_location="cpu", weights_only=True)
        require(packed["arm"] == arm and packed["seed"] == seed and packed["epoch"] == 20
                and packed["global_step"] == 1500 and packed["protocol"] == config["protocol"], "final checkpoint identity mismatch")
        require(packed["initial_checkpoint_sha256"] == source["checkpoint_sha256"]
                and packed["frozen_train_plan_sha256"] == sha(output / "frozen_train_plan.npz"), "checkpoint source/plan binding mismatch")
        model.load_state_dict(packed["state_dict"], strict=True)
        verify_state(model, packed["state_dict"])
        verify_state(model, original, frozen_only=True)
        model.eval().requires_grad_(False)
        assert_frozen_modes(model)
        outputs[arm], timing[arm] = infer(model, rows, config, device)
        verify_state(model, packed["state_dict"])
        del model, packed
        torch.cuda.empty_cache()
    scores, concept_scores, all_classes, concept_rows, confusion = {}, {}, [], [], {}
    targets = {int(t) for t, _ in config["report_pairs_zero_based"]}
    bases = {int(b) for _, b in config["report_pairs_zero_based"]}
    all_predictions, metric_rows, sensitivity, group_rows, pair_rows = [], [], [], [], []
    keep = ids != "3310"
    for arm, values in outputs.items():
        scores[arm], classes, confusion[arm] = task_metrics(labels, values["logits"])
        concept_scores[arm], c_rows = concept_metrics(values["p"], concept_truth)
        concept_rows.extend(dict(arm=arm, **row) for row in c_rows)
        for row in classes:
            y = row["class_id"]
            all_classes.append(dict(arm=arm, class_name=names[y], original_target=y in targets,
                original_base=y in bases, native_concept_accuracy=float(((values["p"][labels == y] >= .5)
                    == concept_truth[labels == y].astype(bool)).mean()), **row))
        metric_rows.append(dict(arm=arm, **{k: v for k, v in scores[arm].items() if k != "worst_class_ids"},
            Concept_accuracy=concept_scores[arm]["accuracy"], Concept_macro_F1=concept_scores[arm]["macro_F1"],
            evaluation_seconds=timing[arm]["elapsed_seconds"], peak_allocated_bytes=timing[arm]["peak_allocated_bytes"],
            training_epochs=0 if arm == "C0" else 20))
        sensitive, _, _ = task_metrics(labels[keep], values["logits"][keep])
        sensitive_concepts, _ = concept_metrics(values["p"][keep], concept_truth[keep])
        sensitivity.append(dict(arm=arm, **{k: v for k, v in sensitive.items() if k != "worst_class_ids"},
            Concept_accuracy=sensitive_concepts["accuracy"], excluded_VAL_image_id="3310"))
        prediction = values["logits"].argmax(1)
        current_rivals = nontrue_rivals(values["logits"], labels)
        for i, row in enumerate(rows):
            all_predictions.append(dict(arm=arm, image_id=row["image_id"], physical_key=row["physical_key"],
                class_id=int(labels[i]), prediction=int(prediction[i]), correct=bool(labels[i] == prediction[i]),
                strongest_nontrue_rival=int(current_rivals[i, 0]), top5_nontrue_rivals=json.dumps(current_rivals[i].tolist()),
                native_concept_accuracy=float(((values["p"][i] >= .5) == concept_truth[i].astype(bool)).mean())))
        for group, selected in (("original_5_targets", targets), ("original_5_bases", bases)):
            image_mask = np.isin(labels, sorted(selected))
            selected_classes = [row for row in classes if row["class_id"] in selected]
            group_rows.append(dict(arm=arm, group=group, class_ids=json.dumps(sorted(selected)),
                images=int(image_mask.sum()), Overall=float((prediction[image_mask] == labels[image_mask]).mean()),
                Macro_F1=float(np.mean([r["F1"] for r in selected_classes])),
                Balanced=float(np.mean([r["recall"] for r in selected_classes])),
                Worst=float(min(r["recall"] for r in selected_classes)),
                Concept_accuracy=float(((values["p"][image_mask] >= .5) == concept_truth[image_mask].astype(bool)).mean())))
        c0_prediction = outputs["C0"]["logits"].argmax(1)
        for target, base in config["report_pairs_zero_based"]:
            tmask, bmask = labels == target, labels == base
            pair_rows.append(dict(arm=arm, target=target, target_name=names[target], base=base, base_name=names[base],
                target_support=int(tmask.sum()), base_support=int(bmask.sum()),
                target_accuracy=float((prediction[tmask] == target).mean()), base_accuracy=float((prediction[bmask] == base).mean()),
                target_predicted_as_base=int((prediction[tmask] == base).sum()), base_predicted_as_target=int((prediction[bmask] == target).sum()),
                target_corrected_vs_C0=int((tmask & (c0_prediction != labels) & (prediction == labels)).sum()),
                target_added_errors_vs_C0=int((tmask & (c0_prediction == labels) & (prediction != labels)).sum()),
                base_corrected_vs_C0=int((bmask & (c0_prediction != labels) & (prediction == labels)).sum()),
                base_added_errors_vs_C0=int((bmask & (c0_prediction == labels) & (prediction != labels)).sum())))
        npz_new(output / f"{arm}_VAL_predictions.npz", image_ids=ids, labels=labels,
            logits=values["logits"], native=values["p"], top5_nontrue_rivals=current_rivals)
    deltas, changes = [], []
    for candidate, reference in (("FN", "F0"), ("FN", "FR"), ("FN", "C0"), ("F0", "C0"), ("FR", "C0")):
        delta, image_changes = compare(candidate, reference, outputs, labels, rows, scores, concept_scores)
        deltas.append(delta); changes.extend(image_changes)
    csv_new(output / "final_metrics.csv", metric_rows)
    csv_new(output / "all_200_class_metrics.csv", all_classes)
    csv_new(output / "all_112_concept_metrics.csv", concept_rows)
    csv_new(output / "original_target_base_groups.csv", group_rows)
    csv_new(output / "original_5_target_base_pairs.csv", pair_rows)
    csv_new(output / "final_deltas.csv", deltas)
    csv_new(output / "corrections_errors_and_rival_changes.csv", changes)
    csv_new(output / "VAL_image_predictions.csv", all_predictions)
    csv_new(output / "VAL1197_duplicate_sensitivity.csv", sensitivity)
    npz_new(output / "VAL_confusion_matrices.npz", **confusion)
    json_new(output / "final_inference_checks.json", dict(status="PASS", C0_replay=replay,
        timing=timing, original_native_task_path_checked_for_all_arms=True,
        no_GT_model_inputs=True, all_final_checkpoints_strictly_loaded=True,
        all_frozen_state_tensors_bitwise_unchanged=True, VAL_first_used_after_all_fixed20_training=True,
        split_limitation=limitation))
    attribution = dict(
        historical_primary="ColorJitter + RandomResizedCrop(scale=.7..1) + RandomHorizontalFlip",
        historical_secondary="RandomResizedCrop(scale=.4..1) + RandomHorizontalFlip + ColorJitter + RandomGrayscale(p=.2) + GaussianBlur",
        repaired_primary="original C0 CenterCrop299 -> ToTensor -> Normalize(mean=.5,std=2); no randomness",
        repaired_secondary="same CenterCrop pixels -> RandomHorizontalFlip(p=.5) -> same ToTensor/Normalize",
        concept_BCE_change="historical two-view mean -> unchanged primary view only, authorized TRAIN-L only",
        unchanged="original network, clean initialization, Teacher, exact frozen TRAIN masks/rivals/prototypes/order, CE/KL/contrast definitions and coefficients, training scope, optimizer and 20-epoch budget",
        mechanism_evidence="new FN - new F0 and new FN - new FR, within the repaired protocol",
        clean_baseline_evidence="new FN - original strictly replayed C0",
        caution="Any historical-to-repaired gain jointly reflects augmentation and BCE supervision-view changes. It cannot all be attributed to NACR rival contrast. Even positive within-protocol deltas are single-seed evidence.")
    json_new(output / "augmentation_protocol_and_attribution.json", attribution)
    threshold = config["clear_gain_min_pp"]
    f0_delta, fr_delta, c0_delta = deltas[:3]
    def clear(row):
        return row["Overall_delta_pp"] >= threshold and row["Macro_F1_delta_pp"] >= threshold
    if not clear(f0_delta):
        verdict = "FAILED_NO_CLEAR_GAIN_VS_F0"
    elif not clear(fr_delta):
        verdict = "FAILED_NO_CLEAR_CONCEPT_SELECTION_GAIN_VS_FR"
    elif not clear(c0_delta):
        verdict = "FAILED_NO_CLEAR_GAIN_VS_ORIGINAL_C0"
    else:
        verdict = "SINGLE_SEED_POSITIVE_SIGNAL_NOT_STATISTICAL_CONFIRMATION"
    guard.clean()
    return dict(verdict=verdict, scores=scores, concept_scores=concept_scores, deltas=deltas,
        primary_comparisons=["new_FN-new_F0", "new_FN-new_FR", "new_FN-original_C0"], C0_replay=replay,
        decision_rule=f"Overall and Macro-F1 each >= {threshold:g} percentage-point improvement for ALL of new FN-new F0, new FN-new FR and new FN-original C0",
        decision_rule_scope="fixed descriptive engineering criterion; one seed is not statistical significance",
        augmentation_protocol_and_attribution=attribution, no_further_NACR_repair_or_search=True,
        failure_policy="If any comparison fails the fixed criterion, report NACR failure and stop; no further modifications, new modules, losses or hyperparameters",
        evaluation_timing=timing, original_split_limitation=limitation,
        full_VAL_is_primary=True, VAL1197_sensitivity_is_secondary_only=True,
        concept_GT_training_scope="authorized TRAIN-L only; TRAIN-U not extracted; VAL concepts evaluation-only",
        no_epoch_or_hyperparameter_selection_on_VAL=True)


def write_brief(output, result):
    lines = ["# Concept-Faithful NACR: single protocol repair", "", "Verdict: **" + result["verdict"] + "**", "",
        "F0/FR/FN below are NEW independently trained arms. C0 is the original clean model, strictly replayed.",
        "Primary comparisons: new FN-new F0, new FN-new FR, new FN-original C0; fixed epoch20; no follow-up search.", "",
        "| Arm | Overall % | Macro-F1 % | Balanced % | Worst % | Concept accuracy % |",
        "|---|---:|---:|---:|---:|---:|"]
    for arm in ("C0", "F0", "FR", "FN"):
        scores = result["scores"][arm]
        values = [100 * scores[key] for key in ("Overall", "Macro_F1", "Balanced", "Worst")]
        values.append(100 * result["concept_scores"][arm]["accuracy"])
        lines.append("| " + arm + " | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    lines += ["", "| Comparison | Overall pp | Macro-F1 pp | Balanced pp | Corrected | Added errors |",
              "|---|---:|---:|---:|---:|---:|"]
    for row in result["deltas"][:3]:
        lines.append(f"| {row['candidate']}-{row['reference']} | {row['Overall_delta_pp']:.3f} | "
            f"{row['Macro_F1_delta_pp']:.3f} | {row['Balanced_delta_pp']:.3f} | {row['corrected']} | {row['added_errors']} |")
    lines += ["", result["decision_rule"], "One seed does not establish statistical significance.", "",
        "Historical augmentation used independent random crops (secondary scale >=.4), color jitter, grayscale and blur; historical BCE supervised both views.",
        "The repaired primary is exact C0 CenterCrop299/ToTensor/Normalize, while the second view only flips the same crop with p=.5. BCE now uses primary TRAIN-L only.",
        "A gain over the historical run therefore combines augmentation and BCE-view protocol effects; it must not all be attributed to NACR contrast.",
        "Only new FN-new F0 and new FN-new FR compare the contrast mechanism under the same repaired protocol. FN-C0 reports the net benefit over the clean baseline.",
        "Failure against any of F0, FR or C0 ends NACR work: no further repair, new module, loss or hyperparameter search.", "",
        "Original TRAIN/VAL identities are disjoint, but the inherited 3340/3310 same-class image-byte duplicate remains.",
        "Primary results use all 1198 VAL images; VAL1197_duplicate_sensitivity.csv excludes VAL 3310 for a secondary check.",
        "No VAL labels/concepts enter training or prototype/mask/rival construction. Content independence is not claimed.", "",
        "All 200 classes: all_200_class_metrics.csv; target/base: original_5_target_base_pairs.csv.",
        "Per-image corrections, new errors and rivals: corrections_errors_and_rival_changes.csv.",
        "Gradient/similarity evidence: F0, FR, FN/matched_mask_gradient_probes.csv and batch_receipts.csv.",
        "Compute time, memory and numerical checks: results_summary.json and each arm's training_audit.json.", ""]
    with (output / "RESULTS.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
