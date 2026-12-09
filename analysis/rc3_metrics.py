"""Fixed RC3 train/validation metrics; no model, training, or output mutation."""

from __future__ import annotations

import numpy as np


def auc(positive, negative):
    if not len(positive) or not len(negative):
        return None
    negative = np.sort(np.asarray(negative, dtype=np.float64))
    positive = np.asarray(positive, dtype=np.float64)
    below = np.searchsorted(negative, positive, side="left")
    through = np.searchsorted(negative, positive, side="right")
    return float(np.mean((below + through) * .5 / len(negative)))


def mean(values):
    return float(np.mean(values)) if len(values) else None


def weighted(values, weights):
    return float(np.average(values, weights=weights)) if len(values) and sum(weights) else None


def positions(cache, label, group):
    mask = cache["labels"] == label
    if group == "train_labeled":
        mask &= cache["nominal_labeled"]
    elif group == "train_unlabeled":
        mask &= ~cache["nominal_labeled"]
    return np.where(mask)[0]


def per_image(cache, pairs, arm, epoch, split):
    lookup = {pair[role]: (pair, role) for pair in pairs for role in ("target", "base")}
    rows = []
    for index, label in enumerate(cache["labels"]):
        label = int(label)
        logits = cache["logits"][index]
        other = np.array(logits, copy=True)
        other[label] = -np.inf
        rival = int(other.argmax())
        prediction = int(logits.argmax())
        row = {"arm": arm, "epoch": epoch, "split": split, "physical_key": str(cache["physical_key"][index]),
               "original_split_index": int(cache["original_split_indices"][index]), "true_class": label,
               "nominal_train_labeled": bool(cache["nominal_labeled"][index]) if split == "train" else False,
               "top1": prediction, "correct": int(prediction == label), "true_best_other": rival,
               "true_best_margin": float(logits[label] - logits[rival]), "true_logit": float(logits[label])}
        if label in lookup:
            pair, role = lookup[label]
            p = cache["probabilities"][index, pair["D"]]
            recall = float(np.mean(p >= .5 if role == "target" else p < .5))
            row.update({"pair": pair["pair"], "role": role, "target": pair["target"], "base": pair["base"],
                        "D_cardinality": len(pair["D"]), "D_correct_slots": int(round(recall * len(pair["D"]))),
                        "D_recall": recall, "D_error_rate": 1 - recall, "D_mean_probability": float(p.mean()),
                        "pair_margin": float(logits[pair["target"]] - logits[pair["base"]]),
                        "target_to_base": int(role == "target" and prediction == pair["base"])})
        else:
            row.update({"pair": None, "role": "other", "target_to_base": 0})
        rows.append(row)
    return rows


def evaluate(cache, pairs, arm, epoch, split):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    image_rows = per_image(cache, pairs, arm, epoch, split)
    groups = ("train_all_selected", "train_labeled", "train_unlabeled") if split == "train" else ("validation",)
    tasks, pair_tasks, concepts, pair_concepts, slot_concepts = [], [], [], [], []
    for group in groups:
        identity = {"arm": arm, "epoch": epoch, "split": split, "group": group}
        selected_images = [row for row in image_rows if row["role"] != "other" and
                           (group not in ("train_labeled", "train_unlabeled") or
                            row["nominal_train_labeled"] == (group == "train_labeled"))]
        pair_stats = []
        target_slots, base_slots = [], []
        for pair in pairs:
            ti = positions(cache, pair["target"], group)
            bi = positions(cache, pair["base"], group)
            tp = cache["probabilities"][ti][:, pair["D"]]
            bp = cache["probabilities"][bi][:, pair["D"]]
            target_slots.extend(tp.ravel().tolist())
            base_slots.extend(bp.ravel().tolist())
            concept_aucs = []
            for slot, concept in enumerate(pair["D"]):
                positive, negative = tp[:, slot], bp[:, slot]
                value = auc(positive, negative)
                concept_aucs.append(value)
                slot_concepts.append({**identity, "pair": pair["pair"], "concept": concept,
                                      "target_images": len(ti), "base_images": len(bi), "ROC_AUC": value,
                                      "target_positive_recall": mean(positive >= .5), "target_FNR": mean(positive < .5),
                                      "base_negative_recall": mean(negative < .5), "base_FPR": mean(negative >= .5),
                                      "target_mean_probability": mean(positive), "base_mean_probability": mean(negative),
                                      "probability_separation": float(positive.mean() - negative.mean()) if len(ti) and len(bi) else None,
                                      "evaluation_only_GT": True})
            stats = {**identity, "pair": pair["pair"], "target_images": len(ti), "base_images": len(bi),
                     "D_cardinality": len(pair["D"]), "target_slots": int(tp.size), "base_slots": int(bp.size),
                     "target_TP": int((tp >= .5).sum()), "target_FN": int((tp < .5).sum()),
                     "base_TN": int((bp < .5).sum()), "base_FP": int((bp >= .5).sum()),
                     "target_positive_recall": mean((tp >= .5).ravel()), "target_FNR": mean((tp < .5).ravel()),
                     "base_negative_recall": mean((bp < .5).ravel()), "base_FPR": mean((bp >= .5).ravel()),
                     "target_mean_probability": mean(tp.ravel()), "base_mean_probability": mean(bp.ravel()),
                     "probability_separation": float(tp.mean() - bp.mean()) if tp.size and bp.size else None,
                     "pair_concept_macro_AUC": mean([value for value in concept_aucs if value is not None]),
                     "pair_image_mean_D_AUC": auc(tp.mean(1), bp.mean(1)),
                     "pair_pooled_slot_AUC": auc(tp.ravel(), bp.ravel()), "evaluation_only_GT": True}
            pair_stats.append(stats)
            pair_concepts.append(stats)
            item = {**identity, "pair": pair["pair"], "target": pair["target"], "base": pair["base"]}
            for role in ("target", "base"):
                subset = [row for row in selected_images if row["pair"] == pair["pair"] and row["role"] == role]
                item.update({f"{role}_images": len(subset), f"{role}_correct": sum(row["correct"] for row in subset),
                             f"{role}_accuracy": mean([row["correct"] for row in subset]),
                             f"{role}_true_best_margin": mean([row["true_best_margin"] for row in subset]),
                             f"{role}_pair_margin": mean([row["pair_margin"] for row in subset])})
                if role == "target":
                    item.update({"target_to_base_count": sum(row["target_to_base"] for row in subset),
                                 "target_micro_T2B": mean([row["target_to_base"] for row in subset])})
            pair_tasks.append(item)
        current_pairs = [row for row in pair_tasks if row["group"] == group]
        for reduction in ("physical_image", "pair_macro", "concept_slot_micro"):
            target_images = [row for row in selected_images if row["role"] == "target"]
            base_images = [row for row in selected_images if row["role"] == "base"]
            item = {**identity, "reduction": reduction, "target_images": len(target_images), "base_images": len(base_images),
                    "target_correct": sum(row["correct"] for row in target_images), "base_correct": sum(row["correct"] for row in base_images),
                    "target_to_base_count": sum(row["target_to_base"] for row in target_images)}
            for role, subset in (("target", target_images), ("base", base_images)):
                for output, field in ((f"selected_{role}_accuracy", "correct"), (f"{role}_true_best_margin", "true_best_margin"),
                                      (f"{role}_pair_margin", "pair_margin")):
                    if reduction == "pair_macro":
                        key = f"{role}_accuracy" if field == "correct" else f"{role}_{field}"
                        item[output] = mean([row[key] for row in current_pairs])
                    else:
                        weights = [row["D_cardinality"] if reduction == "concept_slot_micro" else 1 for row in subset]
                        item[output] = weighted([row[field] for row in subset], weights)
            item["target_micro_T2B"] = mean([row["target_micro_T2B"] for row in current_pairs]) if reduction == "pair_macro" else weighted(
                [row["target_to_base"] for row in target_images], [row["D_cardinality"] if reduction == "concept_slot_micro" else 1 for row in target_images])
            # Full200 classification metrics use physical examples, independently of selected D.
            if reduction == "physical_image":
                idx = np.arange(len(cache["labels"])) if group in ("validation", "train_all_selected") else np.where(
                    cache["nominal_labeled"] == (group == "train_labeled"))[0]
                labels, predictions = cache["labels"][idx], cache["predictions"][idx]
                item.update({"overall_population": "full_validation" if split == "val" else "selected_train_only",
                             "overall_images": len(idx), "overall_accuracy": float(accuracy_score(labels, predictions)),
                             "macro_f1_full200": float(f1_score(labels, predictions, labels=list(range(200)), average="macro", zero_division=0)),
                             "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
                             "worst_class_accuracy": min(float(np.mean(predictions[labels == label] == label)) for label in set(labels))})
            tasks.append(item)
            values = {**identity, "reduction": reduction, "target_images": len(target_images), "base_images": len(base_images),
                      "target_slots": len(target_slots), "base_slots": len(base_slots), "pairs": len(pairs)}
            for role, subset in (("target", target_images), ("base", base_images)):
                for output, field in ((f"{role}_{'positive' if role == 'target' else 'negative'}_recall", "D_recall"),
                                      (f"{role}_{'FNR' if role == 'target' else 'FPR'}", "D_error_rate"),
                                      (f"{role}_mean_probability", "D_mean_probability")):
                    if reduction == "pair_macro":
                        values[output] = mean([row[output] for row in pair_stats])
                    else:
                        values[output] = weighted([row[field] for row in subset], [row["D_cardinality"] if reduction == "concept_slot_micro" else 1 for row in subset])
            values["probability_separation"] = values["target_mean_probability"] - values["base_mean_probability"]
            values["ROC_AUC"] = (mean([row["pair_concept_macro_AUC"] for row in pair_stats]) if reduction == "pair_macro" else
                                 auc(target_slots, base_slots) if reduction == "concept_slot_micro" else
                                 auc([row["D_mean_probability"] for row in target_images], [row["D_mean_probability"] for row in base_images]))
            values["AUC_definition"] = {"pair_macro": "mean over pairs of mean same-pair concept AUC (primary)",
                                        "physical_image": "pooled per-image mean-D score AUC (descriptive)",
                                        "concept_slot_micro": "pooled raw D slot score AUC (descriptive)"}[reduction]
            concepts.append(values)
    gaps = []
    if split == "train":
        for reduction in ("physical_image", "pair_macro", "concept_slot_micro"):
            labeled = next(row for row in concepts if row["group"] == "train_labeled" and row["reduction"] == reduction)
            unlabeled = next(row for row in concepts if row["group"] == "train_unlabeled" and row["reduction"] == reduction)
            for metric in ("target_positive_recall", "base_negative_recall", "target_FNR", "base_FPR", "ROC_AUC", "probability_separation"):
                gaps.append({"arm": arm, "epoch": epoch, "reduction": reduction, "contrast": "train_labeled_minus_train_unlabeled",
                             "metric": metric, "gap": labeled[metric] - unlabeled[metric]})
    return {"task_metrics": tasks, "pair_task_metrics": pair_tasks, "concept_metrics": concepts,
            "pair_concept_metrics": pair_concepts, "pair_concept_auc": slot_concepts,
            "per_image_results": image_rows, "concept_generalization_gaps": gaps}


def self_check():
    assert auc([.9, .8], [.2, .1]) == 1 and auc([.1], [.9]) == 0 and auc([.5], [.5]) == .5
    assert auc([], [.5]) is None
    # Unequal D sizes and denominators must yield visibly different reductions.
    pairs = [{"pair": 0, "target": 0, "base": 1, "D": [0]}, {"pair": 1, "target": 2, "base": 3, "D": [1, 2, 3]}]
    labels = np.array([0, 1, 2, 2, 3, 0, 1, 2, 3])
    probabilities = np.full((len(labels), 4), .1)
    probabilities[labels == 0, 0] = .9
    probabilities[labels == 2, 1:] = .2
    probabilities[labels == 3, 1:] = .8
    logits = np.zeros((len(labels), 200))
    logits[np.arange(len(labels)), labels] = 1
    cache = {"labels": labels, "probabilities": probabilities, "logits": logits, "predictions": labels.copy(),
             "physical_key": np.array([f"toy/{i}.jpg" for i in range(len(labels))]),
             "original_split_indices": np.arange(len(labels)), "nominal_labeled": np.arange(len(labels)) < 5}
    result = evaluate(cache, pairs, "mock", 0, "val")
    rows = {row["reduction"]: row for row in result["concept_metrics"]}
    assert rows["pair_macro"]["ROC_AUC"] == .5
    np.testing.assert_allclose(rows["physical_image"]["target_positive_recall"], .4)
    np.testing.assert_allclose(rows["pair_macro"]["target_positive_recall"], .5)
    np.testing.assert_allclose(rows["concept_slot_micro"]["target_positive_recall"], 2 / 11)
    assert sum(row["target_images"] for row in result["pair_concept_metrics"]) == 5
    assert len(result["pair_concept_auc"]) == 4 and len(result["per_image_results"]) == 9
    # True competitor is full200, independently of the registered base.
    cache["logits"][0, 199] = 2
    row = per_image(cache, pairs, "mock", 0, "val")[0]
    assert row["true_best_other"] == 199 and row["true_best_margin"] == -1 and row["pair_margin"] == 1
