"""Natural full-200 reporting; validation labels never determine train supports."""
from collections import Counter
import numpy as np

from analysis.native_robust_data import csv_new, json_new
from models.dcgfs_native_robust import require


def task_metrics(labels, logits, pairs, allow_missing=False):
    require(logits.shape == (len(labels), 200) and np.isfinite(logits).all(),
            "Expected finite full-200 logits")
    pred = logits.argmax(1)
    matrix = np.bincount(labels * 200 + pred, minlength=40000).reshape(200, 200)
    support, predicted = matrix.sum(1), matrix.sum(0)
    correct = matrix.diagonal()
    if not allow_missing:
        require((support > 0).all(), "All 200 validation classes must be represented")
    active = support > 0
    acc = np.divide(correct, support, out=np.zeros(200, dtype=float), where=active)
    denom = support + predicted
    f1 = np.divide(2 * correct, denom, out=np.zeros(200, dtype=float), where=denom > 0)
    targets, bases = sorted({a for a, _ in pairs}), sorted({b for _, b in pairs})
    target_mask, base_mask = np.isin(labels, targets), np.isin(labels, bases)
    t2b = sum(int(((labels == t) & (pred == b)).sum()) for t, b in pairs)
    target_errors = int((target_mask & (pred != labels)).sum())
    metrics = dict(overall=100 * float(correct.sum() / len(labels)),
        macro_f1=100 * float(f1.mean()), balanced=100 * float(acc[active].mean()),
        worst=100 * float(acc[active].min()), target=100 * float((pred[target_mask] == labels[target_mask]).mean()),
        base=100 * float((pred[base_mask] == labels[base_mask]).mean()),
        correct=int(correct.sum()), images=len(labels),
        target_correct=int((pred[target_mask] == labels[target_mask]).sum()),
        target_support=int(target_mask.sum()),
        base_correct=int((pred[base_mask] == labels[base_mask]).sum()), base_support=int(base_mask.sum()),
        target_to_base_count=t2b, target_to_base_micro=100 * t2b / int(target_mask.sum()),
        conditional_t2b=(100 * t2b / target_errors if target_errors else None))
    rows = [dict(class_id=y, support=int(support[y]), correct=int(correct[y]),
                 accuracy=100 * float(acc[y]), f1=100 * float(f1[y])) for y in range(200)]
    other = logits.copy()
    other[np.arange(len(labels)), labels] = -np.inf
    rival = other.argmax(1)
    margin = logits[np.arange(len(labels)), labels] - other.max(1)
    return metrics, rows, pred, rival, margin




def content_overlap_sensitivity(out, c, cache, all_logits, overlap):
    """Fixed common exclusion, reporting only; no retraining or VAL selection."""
    require(overlap["val_image_id"] == "3310" and overlap["train_image_id"] == "3340"
            and overlap["class_id"] == 57 and overlap["cross_split_pairs"] == 1,
            "Unexpected overlap policy in evaluation")
    excluded = np.isin(cache["image_ids"], ["3310"])
    require(len(excluded) == 1198 and int(excluded.sum()) == 1
            and int(cache["labels"][excluded][0]) == 57, "Known VAL duplicate identity changed")
    keep = ~excluded
    labels = cache["labels"][keep]
    supported_classes = len(np.unique(labels))
    metrics = {arm: task_metrics(labels, logits[keep], c["report_pairs"], allow_missing=True)[0]
               for arm, logits in all_logits.items()}
    csv_new(out / "metrics_excluding_duplicate.csv",
            [dict(arm=arm, supported_classes=supported_classes, **values)
             for arm, values in metrics.items()])
    fields = ("overall", "macro_f1", "balanced", "worst", "target", "base")
    deltas = [dict(comparison=treatment + "-" + control,
                  **{field + "_delta_pp": metrics[treatment][field] - metrics[control][field]
                     for field in fields})
              for treatment, control in (("hn", "h0"), ("hn", "hr"), ("hn", "c0"))]
    csv_new(out / "contrasts_excluding_duplicate.csv", deltas)
    result = dict(status="SECONDARY_SENSITIVITY_ONLY", excluded_val_image_ids=["3310"],
        reason="Exact bytes also present in original C0 TRAIN as ID3340, same task class57",
        images=1197, supported_classes=supported_classes,
        macro_f1_definition="Fixed 200 task classes; zero denominator F1 contributes zero",
        balanced_worst_definition="Classes with nonzero support in this common subset",
        metrics=metrics, contrasts=deltas, primary_metrics_unchanged=True,
        used_for_tuning_or_threshold_selection=False,
        inference_or_training_repeated=False,
        caveat="Original full VAL has inherited TRAIN content overlap; do not call it content-independent held-out data")
    json_new(out / "content_overlap_sensitivity.json", result)
    return result

def report_validation(out, c, cache, all_logits, receipt, overlap=None):
    pairs, labels = c["report_pairs"], cache["labels"]
    arms = ("c0", "h0", "hr", "hn")
    require(set(all_logits) == set(arms), "All four arms must be reported")
    data = {a: task_metrics(labels, all_logits[a], pairs) for a in arms}
    baseline = data["c0"][0]
    require((baseline["correct"], baseline["target_support"], baseline["target_correct"],
             baseline["base_support"], baseline["base_correct"], baseline["target_to_base_count"])
            == (867, 30, 19, 22, 13, 0), "Historical C0 reporting group did not replay")
    summary = [dict(arm=a, **data[a][0]) for a in arms]
    csv_new(out / "metrics.csv", summary)
    csv_new(out / "class_accuracy.csv",
            [dict(arm=a, **row) for a in arms for row in data[a][1]])
    per_pair = []
    for a in arms:
        pred = data[a][2]
        for pair_id, (t, b) in enumerate(pairs):
            tm, bm = labels == t, labels == b
            per_pair.append(dict(arm=a, pair_id=pair_id, target=t, base=b,
                target_support=int(tm.sum()), target_correct=int((pred[tm] == t).sum()),
                base_support=int(bm.sum()), base_correct=int((pred[bm] == b).sum()),
                target_to_base=int((pred[tm] == b).sum())))
    csv_new(out / "pair_accuracy.csv", per_pair)
    contrasts, images, class_contrasts, transitions = [], [], [], []
    metrics = ("overall", "macro_f1", "balanced", "worst", "target", "base", "target_to_base_micro")
    for treatment, control in (("h0", "c0"), ("hr", "c0"), ("hn", "c0"),
                               ("hn", "h0"), ("hn", "hr")):
        name = treatment + "-" + control
        t, b = data[treatment], data[control]
        corrected = (b[2] != labels) & (t[2] == labels)
        new_error = (b[2] == labels) & (t[2] != labels)
        contrasts.append(dict(comparison=name,
            **{k + "_delta_pp": t[0][k] - b[0][k] for k in metrics},
            corrected=int(corrected.sum()), new_errors=int(new_error.sum()),
            net_correct=int(corrected.sum() - new_error.sum()),
            true_rival_changed=int((t[3] != b[3]).sum())))
        for y in range(200):
            mask = labels == y
            class_contrasts.append(dict(comparison=name, class_id=y, support=int(mask.sum()),
                control_correct=b[1][y]["correct"], treatment_correct=t[1][y]["correct"],
                corrected=int(corrected[mask].sum()), new_errors=int(new_error[mask].sum()),
                accuracy_delta_pp=t[1][y]["accuracy"] - b[1][y]["accuracy"]))
        counts = Counter()
        for i, y in enumerate(labels):
            role = ("target" if y in {p[0] for p in pairs}
                    else "base" if y in {p[1] for p in pairs} else "other")
            event = ("corrected" if corrected[i] else "new_error" if new_error[i]
                     else "both_correct" if t[2][i] == y else "both_wrong")
            counts[(int(y), int(b[3][i]), int(t[3][i]), event)] += 1
            images.append(dict(comparison=name, image_id=str(cache["image_ids"][i]),
                physical_key=str(cache["physical_keys"][i]), class_id=int(y), role=role,
                control_prediction=int(b[2][i]), treatment_prediction=int(t[2][i]),
                control_best_other=int(b[3][i]), treatment_best_other=int(t[3][i]),
                control_true_best_margin=float(b[4][i]), treatment_true_best_margin=float(t[4][i]),
                corrected=bool(corrected[i]), new_error=bool(new_error[i]),
                prediction_changed=bool(t[2][i] != b[2][i]),
                rival_changed=bool(t[3][i] != b[3][i]), event=event))
        transitions.extend(dict(comparison=name, class_id=y, control_rival=old,
                                treatment_rival=new, event=e, count=n)
                           for (y, old, new, e), n in sorted(counts.items()))
    csv_new(out / "contrasts.csv", contrasts)
    csv_new(out / "class_contrasts.csv", class_contrasts)
    csv_new(out / "image_contrasts.csv", images)
    csv_new(out / "competitor_transitions.csv", transitions)
    hn, h0, hr = [data[a][0] for a in ("hn", "h0", "hr")]
    conditions = dict(
        macro_HN_minus_H0_at_least_2pp=hn["macro_f1"] - h0["macro_f1"] >= 2.,
        macro_HN_minus_HR_at_least_2pp=hn["macro_f1"] - hr["macro_f1"] >= 2.,
        macro_HN_minus_C0_at_least_half_pp=hn["macro_f1"] - baseline["macro_f1"] >= .5,
        balanced_HN_above_H0=hn["balanced"] > h0["balanced"],
        overall_not_below_C0=hn["correct"] >= baseline["correct"],
        target_net_at_least_two_correct=hn["target_correct"] >= baseline["target_correct"] + 2,
        base_no_net_loss=hn["base_correct"] >= baseline["base_correct"],
        selected_T2B_not_increased=hn["target_to_base_count"] <= baseline["target_to_base_count"])
    result = dict(status=("EXPANSION_SIGNAL_ONLY" if all(conditions.values()) else "NO_EXPANSION_SIGNAL"),
        conditions=conditions, metrics={a: data[a][0] for a in arms}, contrasts=contrasts,
        primary_comparisons=["hn-h0", "hn-hr"], threshold_pp=2.,
        note="Single seed, development VAL; no statistical significance or method success claim.",
        natural_inference=True, training_representation_frozen=True,
        test_accessed=False, automatic_expansion=False, provenance=receipt)
    if overlap is not None:
        result["inherited_content_overlap"] = overlap
        result["content_overlap_sensitivity"] = content_overlap_sensitivity(out, c, cache, all_logits, overlap)
    json_new(out / "validation_results.json", result)
    lines = ["# NR-DCS fixed seed0 validation results", "",
        "Natural full-200 argmax; fixed epoch20. Single-seed exploratory evidence only.", "",
        "|Arm|Overall|Macro-F1|Balanced|Worst|Target|Base|",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        lines.append("|" + row["arm"] + "|" + "|".join(f"{row[k]:.4f}"
                     for k in ("overall", "macro_f1", "balanced", "worst", "target", "base")) + "|")
    lines += ["", "Decision: " + result["status"], "",
              "The >=2 pp Macro-F1 signal is assessed against BOTH H0 and HR; all generalization guards also apply.",
              "No automatic next experiment, parameter change, test evaluation or statistical-success claim."]
    if overlap is not None:
        lines += ["", "DATA LIMITATION: Original TRAIN/VAL contain the verified same-byte pair ID3340/3310.",
                  "Primary results keep the original 1198-image protocol. See metrics_excluding_duplicate.csv",
                  "and contrasts_excluding_duplicate.csv for the identical 1197-image sensitivity subset across all arms.",
                  "The original VAL is not content-independent held-out data; sensitivity is not used to tune settings."]
    with (out / "RESULTS.md").open("x") as f:
        f.write("\n".join(lines) + "\n")
    return result
