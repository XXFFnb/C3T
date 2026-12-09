"""One frozen TRAIN-only weight plan. No VAL IDs, selected classes, masks or contrast."""
import numpy as np

from .audit import require, json_new, csv_new, npz_new, array_sha


def optional_mean(values):
    return float(values.mean()) if len(values) else None


def build_weight_plan(rows, labels, permission, concepts, teacher, config, seed, output):
    """Teacher arguments contain predictions on TRAIN only, never concept-U truth."""
    n = config["train_count"]
    p, logits = teacher["p"].astype(np.float64), teacher["logits"].astype(np.float64)
    require(labels.shape == (n,) and p.shape == (n, 112) and logits.shape == (n, 200), "TRAIN prediction shape mismatch")
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all() and np.isfinite(logits).all(), "invalid Teacher native predictions")
    require(int(permission.sum()) == 600 and np.isnan(concepts[~permission]).all(), "concept-U truth escaped sanitization")
    prototypes = np.empty((200, 112), dtype=np.float64)
    for y in range(200):
        legal = (labels == y) & permission
        require(int(legal.sum()) == 3, "legal concept-L prototype support must be three/class")
        prototypes[y] = concepts[legal].astype(np.float64).mean(0)
    require(np.isfinite(prototypes).all(), "invalid TRAIN-L prototype")
    nontrue = logits.copy()
    nontrue[np.arange(n), labels] = -np.inf
    rival = nontrue.argmax(1).astype(np.int64)  # deterministic lowest-ID tie break
    margin = logits[np.arange(n), labels] - logits[np.arange(n), rival]
    teacher_prediction = logits.argmax(1).astype(np.int64)
    true_distance = ((p - prototypes[labels]) ** 2).mean(1)
    rival_distance = ((p - prototypes[rival]) ** 2).mean(1)
    distance_gap = rival_distance - true_distance
    cutoffs = np.asarray([np.quantile(margin[labels == y], .25, method="linear") for y in range(200)])
    low_margin = margin <= cutoffs[labels]
    consistent = true_distance < rival_distance
    selected_cw = low_margin & consistent
    selected_rw = np.zeros(n, dtype=bool)
    random = np.random.RandomState(config["random_weight_seed"] + seed)
    for y in range(200):
        positions = np.flatnonzero(labels == y)
        k = int(selected_cw[positions].sum())
        if k:
            selected_rw[random.choice(positions, size=k, replace=False)] = True
    weights_f0 = np.ones(n, np.float32)
    weights_cw = np.where(selected_cw, 2., 1.).astype(np.float32)
    weights_rw = np.where(selected_rw, 2., 1.).astype(np.float32)
    cw_counts = np.bincount(labels[selected_cw], minlength=200)
    rw_counts = np.bincount(labels[selected_rw], minlength=200)
    np.testing.assert_array_equal(cw_counts, rw_counts)
    generator = np.random.RandomState(config["schedule_seed_offset"] + seed)
    schedule = np.stack([generator.permutation(n) for _ in range(config["epochs"])]).astype(np.int64)
    require(all(np.array_equal(np.sort(order), np.arange(n)) for order in schedule), "incomplete TRAIN exposure plan")
    frozen = dict(labels=labels, concept_L=permission, concept_prototypes=prototypes,
        teacher_prediction=teacher_prediction, rival=rival, margin=margin, class_margin_q25=cutoffs,
        true_distance=true_distance, rival_distance=rival_distance, distance_gap=distance_gap,
        low_margin=low_margin, concept_consistent=consistent, weights_f0=weights_f0,
        weights_rw=weights_rw, weights_cw=weights_cw, cw_class_counts=cw_counts, rw_class_counts=rw_counts,
        schedule=schedule, class_counts=np.bincount(labels, minlength=200))
    npz_new(output / "frozen_train_weights.npz", **frozen)
    image_rows, class_rows = [], []
    for i, row in enumerate(rows):
        image_rows.append(dict(global_index=i, image_id=row["image_id"], class_id=int(labels[i]),
            physical_key=row["physical_key"], concept_L=bool(permission[i]),
            teacher_prediction=int(teacher_prediction[i]), rival=int(rival[i]),
            teacher_margin=float(margin[i]), class_q25=float(cutoffs[labels[i]]),
            low_margin=bool(low_margin[i]), true_prototype_distance=float(true_distance[i]),
            rival_prototype_distance=float(rival_distance[i]), distance_gap=float(distance_gap[i]),
            concept_consistent=bool(consistent[i]), F0_weight=1, RW_weight=int(weights_rw[i]), CW_weight=int(weights_cw[i])))
    for y in range(200):
        cls = labels == y
        csel, rsel = cls & selected_cw, cls & selected_rw
        class_rows.append(dict(class_id=y, class_name=next(r["class_name"] for r in rows if r["label"] == y),
            TRAIN_images=int(cls.sum()), legal_L_images=int((cls & permission).sum()),
            low_margin_images=int((cls & low_margin).sum()), concept_consistent_images=int((cls & consistent).sum()),
            CW_upweighted=int(cw_counts[y]), RW_upweighted=int(rw_counts[y]),
            CW_coverage=float(csel.sum() / cls.sum()), RW_coverage=float(rsel.sum() / cls.sum()),
            RW_low_margin=int((rsel & low_margin).sum()), RW_concept_consistent=int((rsel & consistent).sum()),
            CW_RW_selection_overlap=int((csel & rsel).sum()),
            margin_min=float(margin[cls].min()), margin_q25=float(cutoffs[y]), margin_mean=float(margin[cls].mean()),
            margin_max=float(margin[cls].max()), true_distance_mean=float(true_distance[cls].mean()),
            rival_distance_mean=float(rival_distance[cls].mean()), distance_gap_mean=float(distance_gap[cls].mean()),
            CW_selected_margin_mean=optional_mean(margin[csel]), RW_selected_margin_mean=optional_mean(margin[rsel]),
            CW_selected_distance_gap_mean=optional_mean(distance_gap[csel]), RW_selected_distance_gap_mean=optional_mean(distance_gap[rsel])))
    csv_new(output / "TRAIN_image_weight_plan.csv", image_rows)
    csv_new(output / "TRAIN_200_class_weight_plan.csv", class_rows)
    # Inspect the effective batch-normalized mechanism BEFORE any optimization.
    normalization_rows, effective_nonuniform = [], {}
    effective_CW_RW_different_batches = 0
    effective_CW_RW_l1 = 0.
    for arm, raw in (("F0", weights_f0), ("RW", weights_rw), ("CW", weights_cw)):
        nonuniform_batches = 0
        for epoch, order in enumerate(schedule, start=1):
            for start in range(0, n, config["batch_size"]):
                batch = raw[order[start:start + config["batch_size"]]]
                normalized = batch / batch.mean()
                different = bool((normalized != 1).any())
                nonuniform_batches += int(different)
                normalization_rows.append(dict(arm=arm, epoch=epoch, step=start // config["batch_size"] + 1,
                    images=len(batch), upweighted=int((batch == 2).sum()), raw_mean=float(batch.mean()),
                    normalized_mean=float(normalized.mean()), normalized_min=float(normalized.min()),
                    normalized_max=float(normalized.max()), normalized_std=float(normalized.std()),
                    effective_nonuniform=different))
                if arm == "CW":
                    random_batch = weights_rw[order[start:start + config["batch_size"]]]
                    random_normalized = random_batch / random_batch.mean()
                    effective_CW_RW_different_batches += int((normalized != random_normalized).any())
                    effective_CW_RW_l1 += float(np.abs(normalized - random_normalized).sum())
        effective_nonuniform[arm] = nonuniform_batches
    csv_new(output / "TRAIN_planned_batch_weight_distribution.csv", normalization_rows)
    selected = int(selected_cw.sum())
    mismatch = int((selected_cw != selected_rw).sum())
    union = int((selected_cw | selected_rw).sum())
    nontrivial = (0 < selected < n and mismatch > 0 and effective_nonuniform["CW"] > 0
                  and effective_nonuniform["RW"] > 0 and effective_CW_RW_different_batches > 0)
    mechanism = dict(status="PASS_NONTRIVIAL_FIXED_PLAN" if nontrivial else "METHOD_NOT_SUPPORTED_DEGENERATE_FIXED_PLAN",
        construction_scope="TRAIN_ONLY", all_200_classes_participate=True,
        distance_definition="mean squared Euclidean distance across all 112 native concept probabilities; float64, no normalization/mask",
        margin_definition="Teacher true-class logit minus maximum nontrue logit", class_quantile=.25,
        quantile_method="linear", low_margin_comparison="<=", concept_consistency_comparison="strict <; ties are not upweighted",
        class_quantile_ties="retain all margin <= q25; do not force exactly 25 percent or change the threshold",
        selected_images=selected, CW_coverage=selected / n, RW_coverage=float(selected_rw.mean()),
        CW_raw_distribution={"1": n - selected, "2": selected}, RW_raw_distribution={"1": n - int(selected_rw.sum()), "2": int(selected_rw.sum())},
        F0_raw_distribution={"1": n, "2": 0}, per_class_CW_RW_counts_exactly_equal=True,
        classes_with_CW_upweight=int((cw_counts > 0).sum()), classes_with_no_CW_upweight=np.flatnonzero(cw_counts == 0).tolist(),
        CW_RW_different_image_assignments=mismatch,
        CW_RW_selection_jaccard=float((selected_cw & selected_rw).sum() / union) if union else None,
        effective_nonuniform_batches=effective_nonuniform, schedule_sha256=array_sha(schedule),
        effective_CW_RW_different_batches=effective_CW_RW_different_batches,
        effective_CW_RW_normalized_weight_L1=effective_CW_RW_l1,
        authorized_concept_L_images=600, concept_U_GT_consumed=0, VAL_accessed=False, TEST_accessed=False,
        weight_adaptation_during_training=False, fixed_random_seed=config["random_weight_seed"] + seed,
        no_minimum_per_class_selection=True, no_retry_or_resampling_to_improve_difference=True)
    json_new(output / "weight_mechanism_checks.json", mechanism)
    require(nontrivial, "METHOD_NOT_SUPPORTED: fixed CW/RW weights are degenerate; stop without tuning or resampling")
    return frozen, mechanism
