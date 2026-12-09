"""Read raw concept labels only for an explicit, phase-authorized image-ID list."""
import ast
import hashlib
import numpy as np
from .common import ROOT, DATA, require, json_new, csv_new, npz_new, sha


def concept_mapping():
    values = {}
    for node in ast.parse((ROOT / "data/cub_loader.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"SELECTED_CONCEPTS", "CONCEPT_SEMANTICS"}:
                    values[target.id] = ast.literal_eval(node.value)
    selected, semantics = values["SELECTED_CONCEPTS"], values["CONCEPT_SEMANTICS"]
    require(len(selected) == len(set(selected)) == 112 and all(type(j) is int and 0 <= j < 312 for j in selected),
            "Unproven historical 112-slot mapping")
    raw_names = {}
    with (DATA / "attributes.txt").open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                key, name = line.strip().split(maxsplit=1)
                require(int(key) not in raw_names, "Duplicate raw concept name ID")
                raw_names[int(key)] = name
    require(len(semantics) == 312 and set(raw_names) == set(range(1, 313))
            and all(raw_names[i + 1] == semantics[i] for i in range(312)),
            "Raw 312 semantic names differ from the SHA-pinned training loader")
    return [{"model_slot": i, "raw_attribute_id": j + 1, "name": raw_names[j + 1]}
            for i, j in enumerate(selected)]


def verify_official_ids(rows):
    eligible = {int(row["image_id"]): row for row in rows}
    require(len(eligible) == len(rows), "Repeated image ID in requested annotation scope")
    for filename, kind in (("images.txt", "path"), ("image_class_labels.txt", "label")):
        found = set()
        with (DATA / filename).open(encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                first, *remaining = line.strip().split(maxsplit=1)
                image_id = int(first)
                if image_id not in eligible:
                    continue  # Interpret no other images' labels/paths.
                require(image_id not in found and len(remaining) == 1, "Invalid official image-ID entry")
                row = eligible[image_id]
                actual = remaining[0] if kind == "path" else int(remaining[0])
                expected = row["physical_key"] if kind == "path" else row["label"] + 1
                require(actual == expected, f"Official image identity mismatch: {image_id}")
                found.add(image_id)
        require(found == set(eligible), "Incomplete official image-ID coverage")


def image_labels(rows, mapping, role, guard):
    ids = {int(row["image_id"]) for row in rows}
    if role == "TRAIN_L":
        require(guard.phase == "TRAIN_ONLY" and ids == guard.L_ids
                and all(row["concept_L"] for row in rows),
                "TRAIN concept GT may only be requested for the exact StageA-authorized L identities")
    else:
        require(role == "VAL_REPORTING" and guard.phase == "EVALUATION_ONLY" and ids == guard.val_ids,
                "VAL concept GT is reporting-only after both arms finish")
    verify_official_ids(rows)
    certainties = {}
    with (DATA / "attributes/certainties.txt").open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                key, value = line.strip().split(maxsplit=1)
                certainties[int(key)] = value.lower()
    require(certainties == {1: "not visible", 2: "guessing", 3: "probably", 4: "definitely"},
            "Certainty semantics changed")
    positions = {int(row["image_id"]): i for i, row in enumerate(rows)}
    slots = {row["raw_attribute_id"]: row["model_slot"] for row in mapping}
    shape = (len(rows), 112)
    seen = np.zeros(shape, np.int64)
    zero, one = np.zeros(shape, np.int64), np.zeros(shape, np.int64)
    digest = hashlib.sha256()
    consumed, skipped, skipped_other_slots, consumed_ids = 0, 0, 0, set()
    source = DATA / "attributes/image_attribute_labels.txt"
    with source.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            image_id = int(line.split(maxsplit=1)[0])
            if image_id not in positions:
                skipped += 1
                continue  # Crucial: do not parse non-L/VAL/TEST attribute values during training.
            parts = line.split()
            require(len(parts) == 5, f"Malformed authorized annotation at raw line {line_number}")
            attr_id = int(parts[1])
            require(1 <= attr_id <= 312, "Invalid raw attribute ID")
            if attr_id not in slots:
                skipped_other_slots += 1
                continue  # Do not interpret values for concepts outside the model's112 selected slots.
            value, certainty = map(int, parts[2:4])
            duration = float(parts[4])
            require(1 <= attr_id <= 312 and value in (0, 1) and certainty in certainties
                    and np.isfinite(duration) and duration >= 0, "Invalid authorized annotation")
            digest.update(line.encode("utf-8"))
            consumed += 1
            consumed_ids.add(image_id)
            if attr_id in slots:
                i, j = positions[image_id], slots[attr_id]
                seen[i, j] += 1
                if certainty in (3, 4):
                    (one if value else zero)[i, j] += 1
    require(consumed_ids == ids and (seen > 0).all(), "Incomplete original annotations for authorized identities/slots")
    conflict = (zero > 0) & (one > 0)
    valid = (zero + one > 0) & ~conflict
    targets = np.full(shape, np.nan, np.float32)
    targets[valid] = (one[valid] > 0).astype(np.float32)
    counts = valid.sum(1)
    audit = dict(
        role=role, source=str(source.relative_to(ROOT)), source_bytes=source.stat().st_size,
        source_mtime_ns=source.stat().st_mtime_ns, selected_record_sha256=digest.hexdigest(),
        authorized_image_ids=sorted(ids), parsed_image_ids=sorted(consumed_ids),
        annotation_rows_parsed=consumed, other_rows_skipped_before_parsing_values=skipped,
        nonselected_attribute_rows_skipped_before_parsing_values=skipped_other_slots,
        selected_record_hash_scope="Authorized image IDs and model112 slots only",
        accepted_certainties=[3, 4], confidence_conflict_policy="exclude, never vote or fill class attributes",
        image_level_scope="Original-image MTurk reports; crop-specific visibility is not independently annotated",
        images=len(rows), valid_elements=int(valid.sum()), valid_elements_per_image_min=int(counts.min()),
        valid_elements_per_image_mean=float(counts.mean()), valid_elements_per_image_max=int(counts.max()),
        zero_valid_images=int((counts == 0).sum()), zero_valid_image_ids=[int(r["image_id"]) for i, r in enumerate(rows) if not counts[i]],
        images_with_all112_valid=int((counts == 112).sum()), conflicting_elements=int(conflict.sum()),
        low_certainty_only_elements=int(((zero + one) == 0).sum()),
        valid_positive=int((targets[valid] == 1).sum()), valid_negative=int((targets[valid] == 0).sum()),
        unsupported_model_slots=np.flatnonzero(~valid.any(0)).tolist(), no_proxy_fallback=True)
    guard.annotation_receipts.append(audit)
    return targets, valid, audit


def prepare_supervision(config, source, guard, output, mapping):
    from concept_consistent_reweight.data import load_train
    from concept_consistent_reweight.audit import array_sha

    rows, labels, permission, class_truth, names = load_train(config, source, 0, guard)
    legal_indices = np.flatnonzero(permission)
    legal_rows = [rows[i] for i in legal_indices]
    guard.L_ids = {int(row["image_id"]) for row in legal_rows}
    image_truth_L, valid_L, annotation_audit = image_labels(legal_rows, mapping, "TRAIN_L", guard)
    require(valid_L.any(), "No reliable TRAIN-L concept supervision; stop without adding GT")
    valid = np.zeros((len(rows), 112), bool)
    valid[legal_indices] = valid_L
    fm, fi = np.full_like(class_truth, np.nan), np.full_like(class_truth, np.nan)
    fm[valid] = class_truth[valid]
    fi_L = np.full_like(class_truth, np.nan)
    fi_L[legal_indices] = image_truth_L
    fi[valid] = fi_L[valid]
    require(not valid[~permission].any() and np.isnan(fm[~valid]).all() and np.isnan(fi[~valid]).all(),
            "Invalid or concept-U targets escaped sanitization")
    generator = np.random.RandomState(config["schedule_seed_offset"])  # Exact F0 seed0 schedule.
    schedule = np.stack([generator.permutation(len(rows)) for _ in range(config["epochs"])]).astype(np.int64)
    require(all(np.array_equal(np.sort(order), np.arange(len(rows))) for order in schedule), "TRAIN schedule omits/repeats an image")
    counts = valid.sum(1)
    positives = lambda target, subset: int((target[valid & subset[:, None]] == 1).sum())
    class_budget, concept_budget, manifest = [], [], []
    for c in range(200):
        subset = labels == c
        dimensions = int(valid[subset].sum())
        class_budget.append(dict(class_id=c, class_name=names[c], task_images=int(subset.sum()),
            legal_L_images=int((subset & permission).sum()), valid_concept_elements=dimensions,
            zero_valid_L_images=int((subset & permission & (counts == 0)).sum()),
            FM_positive=positives(fm, subset), FM_negative=dimensions - positives(fm, subset),
            FI_positive=positives(fi, subset), FI_negative=dimensions - positives(fi, subset)))
    for item in mapping:
        j = item["model_slot"]
        mask = valid[:, j]
        concept_budget.append(dict(**item, valid_elements=int(mask.sum()),
            valid_L_images=int(mask.sum()), FM_positive=int((fm[mask, j] == 1).sum()),
            FM_negative=int((fm[mask, j] == 0).sum()), FI_positive=int((fi[mask, j] == 1).sum()),
            FI_negative=int((fi[mask, j] == 0).sum())))
    for i, row in enumerate(rows):
        manifest.append(dict(**row, valid_concepts=int(counts[i]),
            concept_supervision_status=("TASK_ONLY_CONCEPT_U_GT_NOT_READ" if not permission[i] else
                                        "L_NO_VALID_CONCEPTS_TASK_ONLY" if not counts[i] else "L_MASKED_BCE"),
            FM_positive=int((fm[i, valid[i]] == 1).sum()) if permission[i] else None,
            FI_positive=int((fi[i, valid[i]] == 1).sum()) if permission[i] else None))
    plan = dict(labels=labels, permission=permission, mask=valid, targets_FM=fm, targets_FI=fi,
                schedule=schedule, image_ids=np.asarray([row["image_id"] for row in rows]))
    npz_new(output / "supervision_plan.npz", **plan)
    csv_new(output / "train_manifest.csv", manifest)
    csv_new(output / "train_class_budget.csv", class_budget)
    csv_new(output / "train_concept_budget.csv", concept_budget)
    audit = dict(
        status="PREPARED_TRAIN_ONLY", concept_mapping=mapping, annotations=annotation_audit,
        permission_authority=source["provenance"] + "::L_membership (original TRAIN global indices)",
        permission_reference=source["permission_reference"],
        legal_global_indices=legal_indices.tolist(), legal_image_ids=[rows[i]["image_id"] for i in legal_indices],
        task_images=len(rows), legal_L_images=int(permission.sum()),
        concept_U_GT_extracted=0, VAL_values_parsed_before_training=0, TEST_values_parsed=0,
        pickle_scope_note="Original TRAIN pickle is deserialized; attribute_label is indexed/extracted only for the certified600 L rows",
        valid_elements_per_epoch=int(valid.sum()), valid_elements_over20epochs=int(valid.sum()) * 20,
        legal_L_images_excluded_from_concept_BCE=int((permission & (counts == 0)).sum()),
        excluded_L_image_fraction=float((permission & (counts == 0)).sum() / permission.sum()),
        FM_positive=int((fm[valid] == 1).sum()), FM_negative=int((fm[valid] == 0).sum()),
        FI_positive=int((fi[valid] == 1).sum()), FI_negative=int((fi[valid] == 0).sum()),
        label_agreement_on_same_valid_elements=float((fm[valid] == fi[valid]).mean()),
        mask_sha256=array_sha(valid), schedule_sha256=array_sha(schedule),
        both_arms_same_mask_and_exposure=True, supervision_plan_sha256=sha(output / "supervision_plan.npz"),
        no_GT_interventions_or_sample_weights=True)
    json_new(output / "supervision_audit.json", audit)
    return rows, labels, permission, names, plan, audit
