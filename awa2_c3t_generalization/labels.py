"""TRAIN-only label structures; never open the raw class matrix in training."""
from collections import Counter
from pathlib import Path

from .common import csv_rows, require


def train_contract(train_rows, labeled_rows):
    """Return NaN U targets and a reference made strictly from L150 entries."""
    import numpy as np
    ids = [r["image_id"] for r in train_rows]
    require(len(ids) == len(set(ids)) and ids == sorted(ids), "Noncanonical TRAIN IDs")
    require(all(r["split"] == "TRAIN" and int(r["concept_labeled"]) in (0, 1) for r in train_rows), "Non-TRAIN/invalid permission row")
    labels = np.asarray([int(r["class_id"]) for r in train_rows], dtype=np.int64)
    require(set(labels) == set(range(50)), "All 50 TRAIN classes required")
    legal = np.asarray([bool(int(r["concept_labeled"])) for r in train_rows])
    allowed = {image_id: i for i, image_id in enumerate(ids) if legal[i]}
    require(len(allowed) == len(labeled_rows) == 150
            and Counter(labels[legal]) == Counter({i: 3 for i in range(50)}), "Not exact L150")
    require(len({r["image_id"] for r in labeled_rows}) == 150
            and {r["image_id"] for r in labeled_rows} == set(allowed), "L label IDs do not exactly match permissions")
    targets = np.full((len(ids), 85), np.nan, dtype=np.float32)
    for row in labeled_rows:
        i = allowed[row["image_id"]]
        values = [float(row[f"c{k:02d}"]) for k in range(85)]
        require(int(row["class_id"]) == labels[i] and all(v in (0, 1) for v in values), "Illegal L label values/class")
        targets[i] = values
    states = np.zeros((50, 85), dtype=np.int64)
    reliable = np.zeros((50, 85), dtype=bool)
    for class_id in range(50):
        class_values = targets[legal & (labels == class_id)]
        require(class_values.shape == (3, 85) and np.isfinite(class_values).all()
                and np.array_equal(class_values, np.broadcast_to(class_values[0], class_values.shape)),
                "Class-level labels must agree across the three authorized images")
        states[class_id] = class_values[0]
        reliable[class_id] = True
    require(np.isnan(targets[~legal]).all(), "U concept target leak")
    positives = targets[legal].sum(0)
    require((positives > 0).all(), "StageA original concept weight policy has zero positive support")
    return dict(labels=labels, legal=legal, targets=targets, states=states, reliable=reliable,
                stagea_concept_weights=(150 / positives - 1).astype(np.float32),
                note="class_level_proxy_reference_from_TRAIN_L150_only")


def load_train_only(prepared):
    """Load only the two TRAIN artifacts. Caller must first validate the sealed data audit.

    Deliberately does not verify/read VAL, TEST, or the original attribute table.
    Full seal/corpus verification belongs to the separate owner preparation step.
    """
    prepared = Path(prepared)
    return train_contract(csv_rows(prepared / "TRAIN.csv"), csv_rows(prepared / "TRAIN_L_concepts.csv"))
