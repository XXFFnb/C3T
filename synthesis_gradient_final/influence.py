"""Linear-head CE/margin gradient contractions. Invoked only by the user's run.

For candidate s and real anchor a:
  v_s = softmax(logits_s) - onehot(y_s)
  g_s = (v_s outer x_s, v_s)                 [CE gradient, W and bias]
  h_a = ((e_y - e_r) outer x_a, e_y - e_r)   [true-vs-best-rival margin]
  dot(g_s,h_a) = (v_s[y_a]-v_s[r_a]) * (x_s dot x_a + 1).
  predicted_delta_margin = -eta * lambda_syn * dot(g_s,h_a).

No real TRAIN CE gradient is used. No dense [samples, parameters] Jacobian.
"""
import numpy as np
import torch

from .run import require, write_csv


def distribution(values, atol=1e-10):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    require(values.size > 0 and np.isfinite(values).all(), "empty/nonfinite distribution")
    return dict(n=int(values.size), positive_fraction=float((values > atol).mean()),
                negative_fraction=float((values < -atol).mean()),
                near_zero_fraction=float((np.abs(values) <= atol).mean()),
                mean=float(values.mean()), std=float(values.std()),
                quantiles=dict(zip(["min", "q01", "q25", "median", "q75", "q99", "max"],
                                   map(float, np.quantile(values, [0, .01, .25, .5, .75, .99, 1])))))


def rank_correlation(left, right):
    """Average ranks for ties; an undefined/constant rank is NOT positive evidence."""
    def rank(values):
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        ends = counts.cumsum()
        starts = ends - counts
        return ((starts + ends - 1) / 2.)[inverse]
    a, b = rank(np.asarray(left)), rank(np.asarray(right))
    a, b = a - a.mean(), b - b.mean()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 0 else None


def choose_by_pair(scores, pair_ids, fraction):
    indices = []
    for pair_id in sorted(set(pair_ids.tolist())):
        group = np.flatnonzero(pair_ids == pair_id)
        # Stable ID tie break, fixed before observing gradients; never change thresholds.
        order = np.argsort(-scores[group], kind="stable")
        count = max(1, int(np.floor(len(group) * fraction)))
        indices.extend(group[order[:count]].tolist())
    return np.asarray(indices, dtype=np.int64)


def compute_report(config, manifest, cache, positions, xs, synthetic_logits, destination):
    candidate_labels = np.asarray([c["label"] for c in manifest["candidates"]], dtype=np.int64)
    pair_ids = np.asarray([c["pair_id"] for c in manifest["candidates"]], dtype=np.int64)
    anchor_indices = manifest["panels"]["A"] + manifest["panels"]["B"]
    anchor_labels = np.asarray([manifest["rows"][i]["label"] for i in anchor_indices], dtype=np.int64)
    anchor_positions = [positions[i] for i in anchor_indices]
    xa = cache["z"][anchor_positions].reshape(len(anchor_indices), -1)
    real_logits = cache["logits"][anchor_positions]
    competing = real_logits.copy()
    competing[np.arange(len(anchor_indices)), anchor_labels] = -np.inf
    rivals = competing.argmax(1)  # Lowest class ID resolves exact ties.
    margins = real_logits[np.arange(len(rivals)), anchor_labels] - real_logits[np.arange(len(rivals)), rivals]
    best_two = np.sort(competing, axis=1)[:, -2:]
    competitor_gaps = best_two[:, 1] - best_two[:, 0]
    residual32 = torch.softmax(torch.from_numpy(synthetic_logits), dim=1)
    residual32[torch.arange(len(xs)), torch.from_numpy(candidate_labels)] -= 1
    residual64 = torch.softmax(torch.from_numpy(synthetic_logits).double(), dim=1)
    residual64[torch.arange(len(xs)), torch.from_numpy(candidate_labels)] -= 1
    x64, a64 = torch.from_numpy(xs).double(), torch.from_numpy(xa).double()
    geometry64 = x64 @ a64.T + 1.  # +1 is the head bias contribution.
    y, r = torch.from_numpy(anchor_labels), torch.from_numpy(rivals)
    raw_dot = ((residual32[:, y].double() - residual32[:, r].double()) * geometry64).numpy()
    reference64 = ((residual64[:, y] - residual64[:, r]) * geometry64).numpy()
    # Independent precision check: both the residual and feature contraction in fp32.
    reference32 = ((residual32[:, y] - residual32[:, r]) *
                   (torch.from_numpy(xs) @ torch.from_numpy(xa).T + 1.)).double().numpy()
    step = config["reference_step_size"] * config["synthetic_CE_weight"]
    delta = -step * raw_dot
    require(np.isfinite(delta).all(), "nonfinite CE/margin contraction")
    synth_norm = np.sqrt(np.square(residual32.double().numpy()).sum(1) * (np.square(xs.astype(np.float64)).sum(1) + 1))
    margin_norm = np.sqrt(2 * (np.square(xa.astype(np.float64)).sum(1) + 1))
    panel_columns = {"A": np.arange(800), "B": np.arange(800, 1600)}
    require(len(anchor_indices) == 1600 and all(
        np.array_equal(np.bincount(anchor_labels[cols], minlength=200), np.full(200, 4))
        for cols in panel_columns.values()), "anchors must be exactly class-balanced in both panels")
    score = {name: delta[:, columns].mean(1) for name, columns in panel_columns.items()}
    precision = {}
    for name, reference in (("residual_and_contraction_fp64", reference64), ("full_fp32", reference32)):
        active = (np.abs(raw_dot) > config["dot_sign_atol"]) | (np.abs(reference) > config["dot_sign_atol"])
        significant = active.sum()
        agreement = float((np.sign(raw_dot[active]) == np.sign(reference[active])).mean()) if significant else 0.
        correlations = {panel: rank_correlation(score[panel], (-step * reference[:, cols]).mean(1))
                        for panel, cols in panel_columns.items()}
        precision[name] = dict(dot_sign_agreement=agreement, active_pairs=int(significant),
                               candidate_score_rank_correlation=correlations,
                               max_abs_predicted_delta_difference=float(np.abs(step * (raw_dot - reference)).max()))
    pair_stability, pair_distributions = [], []
    chosen = {panel: choose_by_pair(score[panel], pair_ids, config["selection_fraction_per_pair"])
              for panel in panel_columns}
    for definition in manifest["D"]:
        pair_id, target = definition["pair_id"], definition["target"]
        group = np.flatnonzero(pair_ids == pair_id)
        a, b = set(chosen["A"].tolist()).intersection(group), set(chosen["B"].tolist()).intersection(group)
        pair_stability.append(dict(pair_id=pair_id, target=target, unique_candidates=len(group),
            A_B_score_spearman=rank_correlation(score["A"][group], score["B"][group]),
            selected_intersection_fraction=len(a.intersection(b)) / len(a), selected_per_panel=len(a)))
        columns = np.flatnonzero(anchor_labels == target)
        pair_distributions.append(dict(pair_id=pair_id, target=target,
            raw_dot_all_classes=distribution(raw_dot[group], config["dot_sign_atol"]),
            raw_dot_same_target_class=distribution(raw_dot[np.ix_(group, columns)], config["dot_sign_atol"]),
            predicted_delta_all_classes=distribution(delta[group], 1e-12)))
    write_csv(destination / "pair_stability.csv", pair_stability)
    candidate_rows = []
    same_class = anchor_labels[None, :] == candidate_labels[:, None]
    for i, candidate in enumerate(manifest["candidates"]):
        item = dict(candidate, gradient_norm=float(synth_norm[i]),
                    raw_dot_mean=float(raw_dot[i].mean()),
                    raw_dot_positive_fraction=float((raw_dot[i] > config["dot_sign_atol"]).mean()),
                    raw_dot_negative_fraction=float((raw_dot[i] < -config["dot_sign_atol"]).mean()),
                    predicted_delta_A=float(score["A"][i]), predicted_delta_B=float(score["B"][i]),
                    predicted_delta_same_target_class=float(delta[i, same_class[i]].mean()),
                    selected_using_A=bool(i in chosen["A"]), selected_using_B=bool(i in chosen["B"]))
        candidate_rows.append(item)
    write_csv(destination / "candidate_scores.csv", candidate_rows)
    with (destination / "gradient_dots.npz").open("xb") as stream:
        np.savez_compressed(stream, raw_dot_CE_margin=raw_dot, predicted_delta_margin=delta,
                            anchor_indices=anchor_indices, anchor_labels=anchor_labels, rivals=rivals,
                            baseline_margin=margins, competitor_gap=competitor_gaps,
                            CE_gradient_norm=synth_norm, margin_gradient_norm=margin_norm)
    random_rng = np.random.default_rng(701103)
    random_indices = []
    # The random arms have IDENTICAL per-pair / per-label counts to both ranked subsets.
    for _ in range(config["random_subsets"]):
        subset = []
        for pair_id in range(len(manifest["D"])):
            group = np.flatnonzero(pair_ids == pair_id)
            count = int((pair_ids[chosen["A"]] == pair_id).sum())
            require(count == int((pair_ids[chosen["B"]] == pair_id).sum()), "selection budgets differ")
            subset.extend(random_rng.choice(group, size=count, replace=False).tolist())
        random_indices.append(np.asarray(subset, dtype=np.int64))
    random_indices = np.stack(random_indices)
    with (destination / "matched_subset_indices.npz").open("xb") as stream:
        np.savez_compressed(stream, selected_on_A=chosen["A"], selected_on_B=chosen["B"], random=random_indices)
    summaries, comparisons, class_rows, random_rows = [], [], [], []
    directional_gates = {}
    target_classes = sorted({d["target"] for d in manifest["D"]})
    for select_panel, evaluate_panel in (("A", "B"), ("B", "A")):
        direction = select_panel + "_select_" + evaluate_panel + "_evaluate"
        columns = panel_columns[evaluate_panel]
        # Each selection is evaluated on the OTHER TRAIN anchor panel. No same-panel promotion.
        selected_effect = delta[chosen[select_panel]][:, columns].mean(0).reshape(200, 4).mean(1)
        all_effect = delta[:, columns].mean(0).reshape(200, 4).mean(1)
        random_effect = np.stack([delta[indices][:, columns].mean(0).reshape(200, 4).mean(1)
                                  for indices in random_indices])
        random_mean_by_class = random_effect.mean(0)
        excess_by_class = selected_effect - random_mean_by_class
        random_global = random_effect.mean(1)
        selected_global = float(selected_effect.mean())
        excess_global = float(excess_by_class.mean())
        exceedance = float((1 + (random_global >= selected_global).sum()) / (1 + len(random_global)))
        bootstrap_rng = np.random.default_rng(701104)
        bootstrap_classes = bootstrap_rng.integers(0, 200, size=(config["class_bootstraps"], 200))
        lower, upper = np.quantile(excess_by_class[bootstrap_classes].mean(1), [.025, .975])
        positive_targets = int(sum(selected_effect[t] >= config["minimum_predicted_logit_gain"]
                                  and excess_by_class[t] > 0 for t in target_classes))
        non_target_classes = [c for c in range(200) if c not in target_classes]
        non_target_mean = float(selected_effect[non_target_classes].mean())
        gates = dict(
            absolute_predicted_gain=selected_global >= config["minimum_predicted_logit_gain"],
            excess_vs_random=excess_global >= config["minimum_predicted_logit_gain"],
            random_exceedance=exceedance <= config["maximum_random_exceedance_fraction"],
            descriptive_class_bootstrap_lower_positive=bool(lower > 0),
            target_class_coverage=positive_targets >= config["minimum_positive_target_classes"],
            no_material_mean_non_target_harm=non_target_mean >= -config["minimum_predicted_logit_gain"])
        directional_gates.update({direction + "/" + key: bool(value) for key, value in gates.items()})
        summary = dict(direction=direction, selected_count=len(chosen[select_panel]),
            all_candidate_predicted_delta=float(all_effect.mean()), selected_predicted_delta=selected_global,
            random_mean_predicted_delta=float(random_global.mean()),
            random_q01=float(np.quantile(random_global, .01)), random_q99=float(np.quantile(random_global, .99)),
            selected_minus_random_mean=excess_global, random_exceedance_fraction=exceedance,
            excess_class_bootstrap95_lower=float(lower), excess_class_bootstrap95_upper=float(upper),
            target_classes_passing=int(positive_targets), target_classes_total=len(target_classes),
            positive_real_classes=int((selected_effect > 0).sum()), negative_real_classes=int((selected_effect < 0).sum()),
            positive_excess_real_classes=int((excess_by_class > 0).sum()),
            mean_non_target_predicted_delta=non_target_mean)
        comparisons.append(summary)
        summaries.append(dict(**summary, gates=gates))
        for label in range(200):
            class_columns = columns[anchor_labels[columns] == label]
            class_dots = raw_dot[:, class_columns]
            class_rows.append(dict(direction=direction, class_id=label, real_anchors=4,
                has_synthetic_target=label in target_classes,
                synthetic_target_candidates=int((candidate_labels == label).sum()),
                raw_dot_positive_fraction=float((class_dots > config["dot_sign_atol"]).mean()),
                raw_dot_negative_fraction=float((class_dots < -config["dot_sign_atol"]).mean()),
                raw_dot_near_zero_fraction=float((np.abs(class_dots) <= config["dot_sign_atol"]).mean()),
                selected_predicted_delta=float(selected_effect[label]),
                random_mean_predicted_delta=float(random_mean_by_class[label]),
                selected_minus_random_mean=float(excess_by_class[label]),
                all_candidates_predicted_delta=float(all_effect[label])))
        for draw, effects in enumerate(random_effect):
            random_rows.append(dict(direction=direction, draw=draw, synthetic_count=len(random_indices[draw]),
                                    predicted_delta=float(effects.mean()),
                                    target_predicted_delta=float(effects[target_classes].mean()),
                                    non_target_predicted_delta=float(effects[non_target_classes].mean())))
    write_csv(destination / "crossfit_comparison.csv", comparisons)
    write_csv(destination / "class_effects.csv", class_rows)
    write_csv(destination / "random_controls.csv", random_rows)
    correlations = [row["A_B_score_spearman"] for row in pair_stability]
    median_correlation = float(np.median(correlations)) if all(c is not None for c in correlations) else None
    precision_pass = all(p["dot_sign_agreement"] >= config["minimum_precision_sign_agreement"]
        and all(c is not None and c >= config["minimum_precision_rank_correlation"]
                for c in p["candidate_score_rank_correlation"].values()) for p in precision.values())
    non_tiny_fraction = float((synth_norm > config["gradient_norm_floor"]).mean())
    gates = dict(unique_candidates_all_pairs=all(row["unique_candidates"] >= config["minimum_unique_candidates_per_pair"]
                                               for row in pair_stability),
                 non_tiny_CE_gradients=non_tiny_fraction >= config["minimum_non_tiny_gradient_fraction"],
                 precision_stable=bool(precision_pass),
                 no_near_ties_in_strongest_competitor=bool((competitor_gaps > 1e-6).all()),
                 cross_panel_ranking_stable=median_correlation is not None
                     and median_correlation >= config["minimum_median_within_pair_rank_correlation"],
                 **directional_gates)
    return dict(decision="PASS_LOCAL_SIGNAL_ONLY_PREPARE_ONE_SEED0_COMPARISON" if all(gates.values()) else "NO_GO",
        gates=gates, non_tiny_CE_gradient_fraction=non_tiny_fraction,
        CE_gradient_norm=distribution(synth_norm, config["gradient_norm_floor"]),
        real_margin_gradient_norm=distribution(margin_norm),
        raw_dot_CE_margin=distribution(raw_dot, config["dot_sign_atol"]),
        raw_dot_same_target=distribution(raw_dot[same_class], config["dot_sign_atol"]),
        raw_dot_other_classes=distribution(raw_dot[~same_class], config["dot_sign_atol"]),
        predicted_delta_margin=distribution(delta, 1e-12),
        precision=precision, median_within_pair_A_B_rank_correlation=median_correlation,
        pair_distributions=pair_distributions, crossfit=summaries,
        synthetic_target_class_coverage=dict(covered=len(target_classes), total=200, classes=target_classes),
        real_anchor_class_coverage=dict(covered=200, per_panel=800, per_class_per_panel=4),
        sign_convention="raw dot < 0 helps; predicted_delta = -eta * lambda_syn * raw_dot; positive delta helps",
        reference_step_size=config["reference_step_size"], synthetic_CE_weight=config["synthetic_CE_weight"],
        normalization="subset CE uses mean gradient over the entire matched subset; anchor objective equally weights 200 classes",
        random_control="uniform subsets without replacement from identical clean candidates, exact per-pair and per-label counts",
        limitations=["Local first-order SGD-direction estimate only; no parameters were updated",
            "TRAIN anchors were seen by StageA; opposite-panel evaluation is not unseen-image or VAL generalization",
            "Mean-subset gradient differs from one minibatch, Adam preconditioning, F0 joint gradients and a 20-epoch trajectory",
            "Class bootstrap and random exceedance are descriptive for these shared sources/weights, not independent trials or formal significance",
            "Only five TRAIN-fixed target classes have synthetic candidates; 200-class margin coverage is not 200-class synthesis coverage",
            "Original default base-probability detached CE only; not Phase3A repaired/predicted-probability paths",
            "No original spatial quality filtering or VAL-derived legacy candidate ranking was transferred",
            "If any fixed gate fails, stop the synthesis gradient route; do not tune the rule or launch training"])
