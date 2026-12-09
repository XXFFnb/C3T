"""AwA2 CUB-protocol held-out polarity and concept-intervention replay.

Reads the sealed 20-epoch replay artifacts, the exact TRAIN-L150 proxy, and
the 16 fixed epoch-20 checkpoints. It never trains or opens TEST.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import date
from pathlib import Path
from statistics import mean, stdev

from .independent_replay import OUTPUT_ATOL, OUTPUT_RTOL, _configure_private_runtime
from awa2_c3t_generalization.stagea_runtime import owner_device

ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = ROOT / "awa2_c3t_fast" / "runs"
PREPARED = ROOT / "awa2_c3t_generalization" / "prepared" / "closedset_v2"
DEFAULT_REPLAY = RUNS_ROOT / "independent_replay_20261124"
DEFAULT_FULL_RUN = RUNS_ROOT / "full_experiment_v14"
DEFAULT_OUTPUT = RUNS_ROOT / "heldout_polarity_intervention_20261124_replay32"

ARMS = ("B", "C", "D", "M")
METHOD_NAMES = {"B": "B", "C": "C", "D": "C3T Top-1", "M": "C3T Top-3"}
PAIRS = (("D", "B"), ("M", "B"), ("D", "C"), ("M", "C"))
TOP3_WIDTH = 3
BUDGETS = (1, 3, 5)
# The 2026-11-24 independent replay used --batch-size 32. Its manifest predates this field.
LEGACY_REPLAY_BATCH_SIZE = 32


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError("AWA2_HELDOUT_STOP: " + message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def write_csv(path: Path, records: list[dict]) -> None:
    require(bool(records), "refusing to write an empty result table: " + str(path.name))
    columns = list(records[0])
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(records)


def stable_rivals(logits, labels, count: int = TOP3_WIDTH):
    """Rank non-true classes by descending logit, stable class-index ties."""
    import numpy as np

    scores = np.asarray(logits, dtype=np.float64).copy()
    y = np.asarray(labels, dtype=np.int64)
    require(scores.ndim == 2 and scores.shape[0] == len(y), "rival input shapes")
    require(1 <= count < scores.shape[1], "invalid rival count")
    scores[np.arange(len(y)), y] = -np.inf
    return np.argsort(-scores, axis=1, kind="stable")[:, :count]


def geometry(states, reliable, labels, rivals, weight, delta):
    """CUB P0 geometry with FP64 subtraction and zero-norm alignment equal to 0."""
    import numpy as np

    y = np.asarray(labels, dtype=np.int64)
    r = np.asarray(rivals, dtype=np.int64)
    require(r.ndim == 2 and r.shape[0] == len(y), "geometry rival shape")
    t = states[y, None, :] - states[r]
    mask = reliable[y, None, :] & reliable[r] & np.isin(t, (-1, 1))
    v = weight[y, None, :, :].astype(np.float64) - weight[r].astype(np.float64)
    d = np.asarray(delta, dtype=np.float64)[:, None, :, :]
    q = np.sum(v * d, axis=-1, dtype=np.float64)
    delta_norm = np.linalg.norm(np.asarray(delta, dtype=np.float64), axis=-1)[:, None, :]
    weight_norm = np.linalg.norm(v, axis=-1)
    denominator = weight_norm * delta_norm
    alignment = np.zeros_like(q, dtype=np.float64)
    np.divide(t * q, denominator, out=alignment, where=denominator != 0)
    return {
        "semantic_sign": t.astype(np.int8),
        "mask": mask,
        "q": q,
        "signed_q": t * q,
        "alignment": alignment,
        "delta_norm": np.broadcast_to(delta_norm, q.shape).copy(),
        "zero_norm": denominator == 0,
    }


def summarize_geometry(values) -> dict:
    mask = values["mask"]
    count = int(mask.sum())
    require(count > 0, "no valid image-rival-concept triples")
    return {
        "valid_triples": count,
        "eligible_images": int(mask.reshape(mask.shape[0], -1).any(axis=1).sum()),
        "polarity_sign_agreement": float((values["signed_q"][mask] > 0).mean()),
        "directional_alignment": float(values["alignment"][mask].mean()),
        "context_difference_norm_mean": float(values["delta_norm"][mask].mean()),
        "zero_norm_valid_triples": int((mask & values["zero_norm"]).sum()),
        "exact_zero_signed_q": int((mask & (values["signed_q"] == 0)).sum()),
    }


def _geometry_in_batches(states, reliable, labels, rivals, weight, positive, negative, batch_size):
    """Bound FP64 working memory while retaining the global VAL order for micro-averaging."""
    import numpy as np

    blocks = []
    for start in range(0, len(labels), batch_size):
        rows = slice(start, start + batch_size)
        delta = positive[rows].astype(np.float64) - negative[rows].astype(np.float64)
        blocks.append(geometry(states, reliable, labels[rows], rivals[rows], weight, delta))
    return {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}


def select_concepts(candidate_mask, signed_q, maximum: int = 5):
    """CUB P1 ranking by descending |B signed-q|, stable ascending concept ID ties."""
    import numpy as np

    mask = np.asarray(candidate_mask, dtype=bool)
    score = np.asarray(signed_q, dtype=np.float64)
    require(mask.shape == score.shape and mask.ndim == 2, "candidate selection shapes")
    require(np.isfinite(score).all(), "nonfinite concept ranking score")
    ranked_scores = np.where(mask, np.abs(score), -np.inf)
    width = min(maximum, mask.shape[1])
    order = np.argsort(-ranked_scores, axis=1, kind="stable")[:, :width]
    counts = mask.sum(axis=1).astype(np.int64)
    chosen = np.full((len(mask), maximum), -1, dtype=np.int64)
    chosen[:, :width] = order
    chosen[:, :width][np.arange(width)[None, :] >= counts[:, None]] = -1
    return chosen, counts


def selected_mask(chosen, budget: int, concepts: int = 85):
    import numpy as np

    require(budget in BUDGETS, "intervention budget outside frozen CUB protocol")
    result = np.zeros((len(chosen), concepts), dtype=bool)
    for column in range(min(budget, chosen.shape[1])):
        valid = chosen[:, column] >= 0
        result[np.flatnonzero(valid), chosen[valid, column]] = True
    return result


def task_metrics(labels, predictions, classes: int = 50) -> dict:
    """CUB P1 count-based accuracy, fixed-class Macro-F1, and supported recall."""
    import numpy as np

    y = np.asarray(labels, dtype=np.int64)
    pred = np.asarray(predictions, dtype=np.int64)
    require(y.ndim == 1 and pred.shape == y.shape and len(y) > 0, "task metric shapes")
    require(np.isin(y, np.arange(classes)).all() and np.isin(pred, np.arange(classes)).all(),
            "task labels or predictions out of range")
    confusion = np.bincount(y * classes + pred, minlength=classes * classes).reshape(classes, classes)
    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    denominator = support + predicted
    f1 = np.divide(2 * true_positive, denominator, out=np.zeros(classes), where=denominator > 0)
    recall = np.divide(true_positive, support, out=np.zeros(classes), where=support > 0)
    supported = support > 0
    return {
        "accuracy_percent": float(100 * true_positive.sum() / len(y)),
        "macro_f1_percent": float(100 * f1.mean()),
        "balanced_accuracy_percent": float(100 * recall[supported].mean()),
        "supported_classes": int(supported.sum()),
        "correct": int(true_positive.sum()),
    }


def _read_train_l150_proxy() -> tuple[object, object, dict]:
    import numpy as np

    seal = read_json(PREPARED / "PLAN_SEAL.json")
    artifacts = seal["artifacts_sha256"]
    train_path = PREPARED / "TRAIN.csv"
    labeled_path = PREPARED / "TRAIN_L_concepts.csv"
    require(sha256_file(train_path) == artifacts["TRAIN.csv"], "sealed TRAIN file changed")
    require(sha256_file(labeled_path) == artifacts["TRAIN_L_concepts.csv"],
            "sealed TRAIN-L concepts file changed")

    with train_path.open(newline="", encoding="utf-8") as stream:
        train_rows = list(csv.DictReader(stream))
    train_by_id = {row["image_id"]: row for row in train_rows}
    require(len(train_by_id) == len(train_rows), "duplicate TRAIN image identity")
    labeled_train = {image_id: int(row["class_id"]) for image_id, row in train_by_id.items()
                     if row.get("concept_labeled") == "1"}
    require(len(labeled_train) == 150, "TRAIN-L permission set is not exactly 150")

    with labeled_path.open(newline="", encoding="utf-8") as stream:
        label_rows = list(csv.DictReader(stream))
    concept_columns = [f"c{index:02d}" for index in range(85)]
    require(len(label_rows) == 150 and set(row["image_id"] for row in label_rows) == set(labeled_train),
            "TRAIN-L label IDs do not match the sealed permission set")
    by_class: dict[int, list[object]] = {class_id: [] for class_id in range(50)}
    for row in label_rows:
        image_id = row["image_id"]
        class_id = int(row["class_id"])
        require(labeled_train[image_id] == class_id, "TRAIN-L class identity mismatch")
        values = np.asarray([int(row[name]) for name in concept_columns], dtype=np.int8)
        require(values.shape == (85,) and np.isin(values, (0, 1)).all(), "nonbinary TRAIN-L attribute")
        by_class[class_id].append(values)
    states = np.empty((50, 85), dtype=np.int8)
    for class_id, rows_for_class in by_class.items():
        require(len(rows_for_class) == 3, "TRAIN-L must contribute three rows per class")
        require(np.array_equal(rows_for_class[0], rows_for_class[1])
                and np.array_equal(rows_for_class[0], rows_for_class[2]),
                "class-level TRAIN-L proxy is not unanimous")
        states[class_id] = rows_for_class[0]
    reliable = np.ones((50, 85), dtype=bool)
    identity = {
        "TRAIN_csv_sha256": sha256_file(train_path),
        "TRAIN_L_concepts_csv_sha256": sha256_file(labeled_path),
        "class_count": 50,
        "concept_count": 85,
        "TRAIN_L_count": 150,
        "contributors_per_class": 3,
        "all_class_concept_slots_reliable": True,
    }
    return states, reliable, identity


def _allclose_summary(reference, candidate, atol: float, rtol: float, ids=None, column=None) -> dict:
    import numpy as np

    a = np.asarray(reference)
    b = np.asarray(candidate)
    require(a.shape == b.shape, "replay output shape mismatch")
    difference = np.abs(a.astype(np.float64) - b.astype(np.float64))
    allowed = atol + rtol * np.abs(a.astype(np.float64))
    failed = ~(difference <= allowed)
    count = int(np.count_nonzero(failed))
    summary = {
        "allclose": count == 0,
        "max_abs": float(difference.max(initial=0.0)),
        "rmse": float(np.sqrt(np.mean(np.square(difference)))) if difference.size else 0.0,
        "outside_tolerance": count,
        "atol": float(atol),
        "rtol": float(rtol),
    }
    if count and ids is not None:
        i, j = (int(index) for index in np.unravel_index(failed.argmax(), a.shape))
        summary["first_outside_tolerance"] = {
            "val_index": i, "image_id": str(ids[i]), column: j,
            "reference": float(a[i, j]), "observed": float(b[i, j]),
            "abs_error": float(difference[i, j]), "allowed_abs_error": float(allowed[i, j]),
        }
    return summary


def _check_forward(archive, logits, probabilities, ids, seed, arm, batch_size, output_dir):
    import numpy as np

    ref_logits = archive["raw_logits"]
    ref_prob = archive["raw_probabilities"]
    logits_check = _allclose_summary(ref_logits, logits, OUTPUT_ATOL, OUTPUT_RTOL, ids, "class_id")
    prob_check = _allclose_summary(ref_prob, probabilities, OUTPUT_ATOL, OUTPUT_RTOL, ids, "concept_id")
    ref_class, observed_class = ref_logits.argmax(axis=1), logits.argmax(axis=1)
    task_diff = ref_class != observed_class
    concept_diff = (ref_prob >= 0.5) != (probabilities >= 0.5)
    audit = {
        "checkpoint_sha256": archive["checkpoint_sha256"], "seed": seed, "arm": arm,
        "forward_batch_size": batch_size, "reference": "raw_features / archived raw outputs",
        "forward_logits_vs_replay": logits_check, "forward_probabilities_vs_replay": prob_check,
        "task_prediction_mismatches": int(task_diff.sum()),
        "concept_threshold_mismatches": int(concept_diff.sum()),
    }
    if audit["task_prediction_mismatches"]:
        i = int(task_diff.argmax())
        audit["first_task_mismatch"] = {
            "val_index": i, "image_id": str(ids[i]),
            "reference_class": int(ref_class[i]), "observed_class": int(observed_class[i]),
        }
    if audit["concept_threshold_mismatches"]:
        i, j = (int(index) for index in np.unravel_index(concept_diff.argmax(), concept_diff.shape))
        audit["first_threshold_mismatch"] = {
            "val_index": i, "image_id": str(ids[i]), "concept_id": j,
            "reference": float(ref_prob[i, j]), "observed": float(probabilities[i, j]),
        }
    if not (logits_check["allclose"] and prob_check["allclose"]) or task_diff.any() or concept_diff.any():
        path = output_dir / "FORWARD_MISMATCH.json"
        write_json(path, audit)
        raise RuntimeError(
            f"AWA2_HELDOUT_STOP seed={seed} arm={arm} batch={batch_size}: "
            f"logits outside={logits_check['outside_tolerance']} max_abs={logits_check['max_abs']:.9g}, "
            f"probabilities outside={prob_check['outside_tolerance']} max_abs={prob_check['max_abs']:.9g}, "
            f"changed classes={audit['task_prediction_mismatches']}, "
            f"changed concept decisions={audit['concept_threshold_mismatches']}. See {path}"
        )
    return audit


def _load_replay_inputs(replay_dir: Path, full_run_dir: Path):
    import numpy as np

    replay_path = replay_dir / "REPLAY_RESULTS.json"
    replay = read_json(replay_path)
    require(replay.get("status") == "COMPLETE_INDEPENDENT_VAL_REPLAY"
            and replay.get("TEST_access") is False
            and replay.get("VAL_images") == 3700
            and replay.get("classes") == 50
            and replay.get("concepts") == 85
            and replay.get("concept_target") == "TRAIN-L150-derived class-level proxy",
            "independent replay is incomplete or has an unexpected data identity")
    require(replay["output_tolerances"] == {"atol": OUTPUT_ATOL, "rtol": OUTPUT_RTOL}
            and replay["concept_threshold"] == 0.5, "independent replay comparison rules differ")

    val_manifest = PREPARED / "VAL.csv"
    plan_seal = read_json(PREPARED / "PLAN_SEAL.json")
    val_sha = sha256_file(val_manifest)
    require(val_sha == plan_seal["artifacts_sha256"]["VAL.csv"]
            == replay.get("VAL_manifest_sha256"), "fixed VAL3700 manifest identity mismatch")
    with val_manifest.open(newline="", encoding="utf-8") as stream:
        val_rows = list(csv.DictReader(stream))
    require(len(val_rows) == 3700 and all(row.get("split") == "VAL" for row in val_rows)
            and len({row["image_id"] for row in val_rows}) == 3700,
            "fixed VAL manifest inventory mismatch")
    manifest_ids = [row["image_id"] for row in val_rows]
    manifest_labels = [int(row["class_id"]) for row in val_rows]
    manifest_hashes = [{"image_id": row["image_id"], "sha256": row["file_sha256"]} for row in val_rows]

    full_identity_path = full_run_dir / "evaluation" / "IDENTITY.json"
    full_complete_path = full_run_dir / "evaluation" / "COMPLETE.json"
    full_identity = read_json(full_identity_path)
    full_complete = read_json(full_complete_path)
    require(full_identity.get("TEST_access") is False
            and full_complete.get("TEST_opened") is False
            and full_complete.get("status") == "COMPLETE_ALL16_FIXED_FINAL_VAL"
            and len(full_identity.get("models", [])) == 16,
            "full-run endpoint seal is incomplete or has a TEST access marker")
    require(full_identity.get("selected_StageA_sha256") == replay.get("stagea_sha256"),
            "full-run StageA identity differs from completed independent replay")

    expected_keys = {(seed, arm) for seed in range(4) for arm in ARMS}
    full_models = {(entry["seed"], entry["arm"]): entry for entry in full_identity["models"]}
    require(set(full_models) == expected_keys, "full-run checkpoint inventory mismatch")
    replay_records = [row for row in replay["records"] if row.get("phase") == "twenty_epoch"]
    replay_models = {(row["seed"], row["arm"]): row for row in replay_records}
    require(set(replay_models) == expected_keys and len(replay_records) == 16,
            "independent replay does not seal the exact 16 full checkpoints")

    feature_paths = {
        name: replay_dir / "raw_features" / name
        for name in ("pool.npy", "dino.npy")
    }
    feature_hashes = replay.get("raw_feature_files", {})
    require(set(feature_hashes) == {"pool.npy", "dino.npy"}, "replay raw-feature manifest incomplete")
    for name, path in feature_paths.items():
        require(sha256_file(path) == feature_hashes[name], "raw replay feature checksum mismatch: " + name)
    pool = np.load(feature_paths["pool.npy"], mmap_mode="r", allow_pickle=False)
    dino = np.load(feature_paths["dino.npy"], mmap_mode="r", allow_pickle=False)
    require(pool.shape == (3700, 512) and dino.shape == (3700, 768)
            and pool.dtype == dino.dtype == np.float32
            and np.isfinite(pool).all() and np.isfinite(dino).all(), "raw replay feature shape/value mismatch")

    proxy, reliable, proxy_identity = _read_train_l150_proxy()
    predictions = {}
    prediction_hashes = {}
    base_ids = base_labels = base_concepts = None
    fixed_b_logits = {}
    prediction_records = {}
    for key, record in replay_models.items():
        seed, arm = key
        checkpoint = Path(record["checkpoint"]).resolve()
        expected_checkpoint = (full_run_dir / f"finetune_seed{seed}" / arm / "final_epoch20.pt").resolve()
        identity_entry = full_models[key]
        require(checkpoint == expected_checkpoint == Path(identity_entry["path"]).resolve()
                and record["epoch"] == 20 and record["updates"] == 9320
                and record["checkpoint_sha256"] == record["checkpoint_sha256_after_inference"]
                == identity_entry["sha256"], "checkpoint method/seed/epoch identity mismatch")

        prediction = record["prediction_file"]
        prediction_path = (replay_dir / prediction["file"]).resolve()
        require(prediction_path.is_relative_to(replay_dir.resolve())
                and sha256_file(prediction_path) == prediction["sha256"],
                "replay prediction artifact checksum mismatch")
        prediction_hashes[prediction["file"]] = prediction["sha256"]
        with np.load(prediction_path, allow_pickle=False) as archive:
            required_arrays = (
                "image_ids", "task_labels", "concept_labels", "raw_logits", "raw_predictions",
                "raw_concept_probabilities", "raw_concept_predictions", "cache_logits",
                "cache_predictions", "cache_concept_probabilities", "cache_concept_predictions",
            )
            require(set(required_arrays).issubset(archive.files), "prediction arrays incomplete")
            ids = archive["image_ids"].astype(str)
            labels = np.asarray(archive["task_labels"], dtype=np.int64)
            concepts = np.asarray(archive["concept_labels"], dtype=np.uint8)
            raw_logits = np.asarray(archive["raw_logits"], dtype=np.float32)
            cached_logits = np.asarray(archive["cache_logits"], dtype=np.float32)
            raw_prob = np.asarray(archive["raw_concept_probabilities"], dtype=np.float32)
            cached_prob = np.asarray(archive["cache_concept_probabilities"], dtype=np.float32)
            raw_predictions = np.asarray(archive["raw_predictions"], dtype=np.int64)
            cached_predictions = np.asarray(archive["cache_predictions"], dtype=np.int64)
            raw_concept_predictions = np.asarray(archive["raw_concept_predictions"], dtype=np.uint8)
            cached_concept_predictions = np.asarray(archive["cache_concept_predictions"], dtype=np.uint8)
        require(ids.shape == labels.shape == (3700,) and len(set(ids.tolist())) == 3700
                and concepts.shape == (3700, 85)
                and raw_logits.shape == cached_logits.shape == (3700, 50)
                and raw_prob.shape == cached_prob.shape == (3700, 85), "prediction array shape mismatch")
        require(all(np.isfinite(array).all() for array in (raw_logits, cached_logits, raw_prob, cached_prob)),
                "nonfinite archived logits or concept probabilities")
        require(np.isin(labels, np.arange(50)).all() and set(np.unique(labels).tolist()) == set(range(50))
                and np.isin(concepts, (0, 1)).all(), "VAL labels or proxy values invalid")
        require(np.array_equal(raw_predictions, raw_logits.argmax(axis=1))
                and np.array_equal(cached_predictions, cached_logits.argmax(axis=1))
                and np.array_equal(raw_concept_predictions, (raw_prob >= 0.5).astype(np.uint8))
                and np.array_equal(cached_concept_predictions, (cached_prob >= 0.5).astype(np.uint8)),
                "stored replay predictions are not generated by the stored logits/probabilities")
        require(_allclose_summary(cached_logits, raw_logits, OUTPUT_ATOL, OUTPUT_RTOL)["allclose"]
                and _allclose_summary(cached_prob, raw_prob, OUTPUT_ATOL, OUTPUT_RTOL)["allclose"]
                and np.array_equal(raw_predictions, cached_predictions)
                and np.array_equal(raw_concept_predictions, cached_concept_predictions),
                "original-image and replay-cache outputs do not match")
        require(record.get("raw_metrics_match_original") is True
                and record.get("cache_metrics_match_original") is True,
                "independent replay did not match historical metrics")
        if base_ids is None:
            base_ids, base_labels, base_concepts = ids.copy(), labels.copy(), concepts.copy()
        else:
            require(np.array_equal(ids, base_ids) and np.array_equal(labels, base_labels)
                    and np.array_equal(concepts, base_concepts), "method VAL order/labels differ")
        predictions[key] = {
            "raw_logits": raw_logits,
            "raw_probabilities": raw_prob,
            "checkpoint": checkpoint,
            "checkpoint_sha256": record["checkpoint_sha256"],
        }
        prediction_records[key] = prediction_path
        if arm == "B":
            fixed_b_logits[seed] = cached_logits.copy()

    require(len(fixed_b_logits) == 4, "same-seed B fixed-rival logits missing")
    require(base_ids.tolist() == manifest_ids and base_labels.tolist() == manifest_labels,
            "saved prediction order/labels differ from the fixed VAL manifest")
    raw_hashes = replay["cache_receipts"]["twenty_epoch"]["raw_hashes"]
    require(raw_hashes == manifest_hashes, "independent replay raw image identities differ from fixed VAL order")
    class_proxy = np.empty((50, 85), dtype=np.int8)
    for class_id in range(50):
        positions = np.flatnonzero(base_labels == class_id)
        require(len(positions) > 0, "VAL class has no image support")
        expected_states = proxy[class_id]
        require(np.array_equal(base_concepts[positions], np.broadcast_to(expected_states, (len(positions), 85))),
                "independent replay proxy differs from sealed TRAIN-L150 class labels")
        class_proxy[class_id] = expected_states

    fixed_rivals = {seed: stable_rivals(fixed_b_logits[seed], base_labels, TOP3_WIDTH)
                    for seed in range(4)}
    inputs = {
        "replay_results_sha256": sha256_file(replay_path),
        "full_run_identity_sha256": sha256_file(full_identity_path),
        "full_run_complete_sha256": sha256_file(full_complete_path),
        "VAL_manifest_sha256": val_sha,
        **proxy_identity,
        **{f"raw_feature_{name}_sha256": value for name, value in feature_hashes.items()},
        "prediction_artifacts_sha256": prediction_hashes,
        "checkpoint_sha256": {f"seed{seed}_{arm}": replay_models[(seed, arm)]["checkpoint_sha256"]
                               for seed in range(4) for arm in ARMS},
    }
    return {
        "replay": replay,
        "pool": pool,
        "dino": dino,
        "ids": base_ids,
        "labels": base_labels,
        "concepts": base_concepts,
        "proxy": class_proxy,
        "reliable": reliable,
        "predictions": predictions,
        "prediction_records": prediction_records,
        "model_records": replay_models,
        "fixed_rivals": fixed_rivals,
        "feature_paths": feature_paths,
        "inputs": inputs,
    }


def _checkpoint_tensors(checkpoint: Path, expected_seed: int, expected_arm: str, expected_sha: str, device):
    import torch

    require(sha256_file(checkpoint) == expected_sha, "checkpoint SHA mismatch before load")
    sidecar = read_json(checkpoint.with_suffix(".json"))
    require(sidecar.get("sha256") == expected_sha
            and sidecar.get("identity", {}).get("seed") == expected_seed
            and sidecar.get("identity", {}).get("arm") == expected_arm
            and sidecar.get("optimizer_updates") == 9320
            and sidecar.get("sampler", {}).get("epoch") == 21
            and sidecar.get("sampler", {}).get("next_batch") == 0,
            "checkpoint sidecar disagrees with fixed epoch-20 endpoint")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    require(payload.get("precision") == "FP32" and payload.get("AMP") is False
            and payload.get("identity", {}).get("seed") == expected_seed
            and payload.get("identity", {}).get("arm") == expected_arm
            and payload.get("progress", {}).get("updates") == 9320
            and payload.get("sampler", {}).get("epoch") == 21
            and payload.get("sampler", {}).get("next_batch") == 0,
            "loaded checkpoint is not the sealed fixed epoch-20 state")
    state = payload["model"]
    tensors = {
        "layernorm_weight": state["adapter.0.weight"].to(device),
        "layernorm_bias": state["adapter.0.bias"].to(device),
        "adapter_weight": state["adapter.1.weight"].to(device),
        "adapter_bias": state["adapter.1.bias"].to(device),
        "fc_weight": state["core.pre_concept_model.fc.weight"].to(device),
        "fc_bias": state["core.pre_concept_model.fc.bias"].to(device),
        "context_weights": [state[f"core.concept_context_generators.{index}.0.weight"].to(device)
                            for index in range(85)],
        "context_biases": [state[f"core.concept_context_generators.{index}.0.bias"].to(device)
                           for index in range(85)],
        "probability_weight": state["core.concept_prob_generators.0.weight"].to(device),
        "probability_bias": state["core.concept_prob_generators.0.bias"].to(device),
        "head_weight": state["core.c2y_model.0.weight"].to(device),
        "head_bias": state["core.c2y_model.0.bias"].to(device),
    }
    require(tensors["layernorm_weight"].shape == (768,)
            and tensors["adapter_weight"].shape == (512, 768)
            and tensors["fc_weight"].shape == (1000, 512)
            and all(w.shape == (64, 1000) for w in tensors["context_weights"])
            and all(b.shape == (64,) for b in tensors["context_biases"])
            and tensors["probability_weight"].shape == (1, 64)
            and tensors["head_weight"].shape == (50, 85 * 32)
            and tensors["head_bias"].shape == (50,), "checkpoint parameter layout mismatch")
    del state, payload
    require(all(torch.isfinite(value).all() for value in tensors.values() if torch.is_tensor(value)),
            "nonfinite selected model tensors")
    require(all(torch.isfinite(value).all() for key in ("context_weights", "context_biases")
                for value in tensors[key]), "nonfinite context-generator parameters")
    return tensors


def forward_features(pool, dino, tensors, device, batch_size: int):
    """Independent FP32 reproduction of AwA2 adapter, context, probability, and task head."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    count = len(pool)
    probabilities = np.empty((count, 85), dtype=np.float32)
    logits = np.empty((count, 50), dtype=np.float32)
    positive = np.empty((count, 85, 32), dtype=np.float32)
    negative = np.empty((count, 85, 32), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, count, batch_size):
            stop = min(count, start + batch_size)
            pool_batch = torch.from_numpy(np.array(pool[start:stop], dtype=np.float32, copy=True)).to(device)
            dino_batch = torch.from_numpy(np.array(dino[start:stop], dtype=np.float32, copy=True)).to(device)
            normalized = F.layer_norm(
                dino_batch, (768,), tensors["layernorm_weight"], tensors["layernorm_bias"], eps=1e-5)
            adapted = F.linear(normalized, tensors["adapter_weight"], tensors["adapter_bias"])
            feature = F.linear(pool_batch + adapted, tensors["fc_weight"], tensors["fc_bias"])
            contexts = torch.stack([
                F.leaky_relu(
                    F.linear(feature, tensors["context_weights"][index], tensors["context_biases"][index]),
                    negative_slope=0.01,
                )
                for index in range(85)
            ], dim=1)
            p = torch.sigmoid(F.linear(
                contexts, tensors["probability_weight"], tensors["probability_bias"]).squeeze(-1))
            positive_batch, negative_batch = contexts[..., :32], contexts[..., 32:]
            embedding = positive_batch * p.unsqueeze(-1) + negative_batch * (1 - p.unsqueeze(-1))
            task_logits = F.linear(embedding.flatten(1), tensors["head_weight"], tensors["head_bias"])
            require(torch.isfinite(task_logits).all() and torch.isfinite(p).all(),
                    "nonfinite cached-feature model forward")
            probabilities[start:stop] = p.cpu().numpy()
            logits[start:stop] = task_logits.cpu().numpy()
            positive[start:stop] = positive_batch.cpu().numpy()
            negative[start:stop] = negative_batch.cpu().numpy()
    return probabilities, logits, positive, negative


def intervene(p, positive, negative, head_weight, head_bias, targets, chosen, device, batch_size):
    """Replace selected p values with the true-class TRAIN-L150 proxy; freeze all else."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    outputs = {budget: np.empty((len(p), 50), dtype=np.float32) for budget in BUDGETS}
    with torch.inference_mode():
        for start in range(0, len(p), batch_size):
            stop = min(len(p), start + batch_size)
            p_batch = torch.from_numpy(np.array(p[start:stop], dtype=np.float32, copy=True)).to(device)
            pos_batch = torch.from_numpy(np.array(positive[start:stop], dtype=np.float32, copy=True)).to(device)
            neg_batch = torch.from_numpy(np.array(negative[start:stop], dtype=np.float32, copy=True)).to(device)
            target_batch = torch.from_numpy(np.array(targets[start:stop], dtype=np.float32, copy=True)).to(device)
            chosen_batch = chosen[start:stop]
            for budget in BUDGETS:
                mask = torch.from_numpy(selected_mask(chosen_batch, budget)).to(device)
                changed = torch.where(mask, target_batch, p_batch)
                embedding = pos_batch * changed.unsqueeze(-1) + neg_batch * (1 - changed.unsqueeze(-1))
                post_logits = F.linear(embedding.flatten(1), head_weight, head_bias)
                require(torch.isfinite(post_logits).all(), "nonfinite intervention task logits")
                outputs[budget][start:stop] = post_logits.cpu().numpy()
    return outputs


def _intervention_metrics(labels, ids, before, after, rival, candidate_count, chosen, budget,
                          analytic_shift) -> tuple[dict, list[dict]]:
    import numpy as np

    y = np.asarray(labels, dtype=np.int64)
    pred_before = before.argmax(axis=1)
    pred_after = after.argmax(axis=1)
    correct_before = pred_before == y
    correct_after = pred_after == y
    pre = task_metrics(y, pred_before)
    post = task_metrics(y, pred_after)
    row_index = np.arange(len(y))
    margin_before = before[row_index, y].astype(np.float64) - before[row_index, rival]
    margin_after = after[row_index, y].astype(np.float64) - after[row_index, rival]
    margin_change = margin_after - margin_before
    corrected = ~correct_before & correct_after
    harmed = correct_before & ~correct_after
    actual_count = np.minimum(candidate_count, budget)
    record = {
        "method": "",
        "seed": -1,
        "budget": budget,
        "images": len(y),
        "supported_classes": pre["supported_classes"],
        "pre_accuracy_percent": pre["accuracy_percent"],
        "post_accuracy_percent": post["accuracy_percent"],
        "accuracy_change_pp": post["accuracy_percent"] - pre["accuracy_percent"],
        "corrected_count": int(corrected.sum()),
        "harmed_count": int(harmed.sum()),
        "corrected_percent_all": float(100 * corrected.mean()),
        "harmed_percent_all": float(100 * harmed.mean()),
        "pre_macro_f1_percent": pre["macro_f1_percent"],
        "post_macro_f1_percent": post["macro_f1_percent"],
        "macro_f1_change_pp": post["macro_f1_percent"] - pre["macro_f1_percent"],
        "pre_balanced_accuracy_percent": pre["balanced_accuracy_percent"],
        "post_balanced_accuracy_percent": post["balanced_accuracy_percent"],
        "balanced_accuracy_change_pp": post["balanced_accuracy_percent"] - pre["balanced_accuracy_percent"],
        "pre_margin_mean": float(margin_before.mean()),
        "post_margin_mean": float(margin_after.mean()),
        "margin_change_mean": float(margin_change.mean()),
        "margin_increase_percent": float(100 * (margin_change > 0).mean()),
        "actual_interventions_mean": float(actual_count.mean()),
        "candidate_count_mean": float(candidate_count.mean()),
        "no_candidate_images": int((candidate_count == 0).sum()),
        "no_candidate_percent": float(100 * (candidate_count == 0).mean()),
        "fewer_than_requested_images": int((candidate_count < budget).sum()),
        "analytic_margin_shift_mean": float(np.asarray(analytic_shift).mean()),
        "analytic_margin_shift_max_abs_error": float(np.max(np.abs(margin_change - analytic_shift))),
    }
    per_image = []
    for index in range(len(y)):
        selected = [int(value) for value in chosen[index, :budget] if value >= 0]
        per_image.append({
            "image_id": str(ids[index]),
            "seed": -1,
            "method": "",
            "budget": budget,
            "true_class": int(y[index]),
            "fixed_B_top1_rival": int(rival[index]),
            "before_prediction": int(pred_before[index]),
            "after_prediction": int(pred_after[index]),
            "before_correct": bool(correct_before[index]),
            "after_correct": bool(correct_after[index]),
            "corrected_error": bool(corrected[index]),
            "new_error": bool(harmed[index]),
            "margin_before": float(margin_before[index]),
            "margin_after": float(margin_after[index]),
            "margin_change": float(margin_change[index]),
            "candidate_count": int(candidate_count[index]),
            "actual_interventions": len(selected),
            "selected_concept_ids": ";".join(map(str, selected)),
        })
    return record, per_image


def _moment(values) -> tuple[float, float]:
    vals = [float(value) for value in values]
    return mean(vals), stdev(vals) if len(vals) > 1 else 0.0


def _summary_rows(records, keys, metrics, range_fields=()) -> list[dict]:
    buckets: dict[tuple, list[dict]] = {}
    for record in records:
        buckets.setdefault(tuple(record[key] for key in keys), []).append(record)
    summaries = []
    for key, values in sorted(buckets.items(), key=lambda item: tuple(map(str, item[0]))):
        row = dict(zip(keys, key))
        seeds = sorted(int(value["seed"]) for value in values)
        require(seeds == [0, 1, 2, 3], "summary must include all four paired seeds")
        row["seeds"] = 4
        for metric in metrics:
            row[metric + "_mean"], row[metric + "_sample_sd"] = _moment(
                value[metric] for value in sorted(values, key=lambda item: item["seed"]))
        for field in range_fields:
            counts = [value[field] for value in values]
            row[field + "_min"], row[field + "_max"] = min(counts), max(counts)
        summaries.append(row)
    return summaries


def _paired_rows(records, key_fields, metrics) -> list[dict]:
    lookup = {(tuple(row[key] for key in key_fields), row["method"]): row for row in records}
    paired = []
    for group_key in sorted({tuple(row[key] for key in key_fields) for row in records}, key=lambda x: tuple(map(str, x))):
        for target, baseline in PAIRS:
            new = lookup[group_key, target]
            old = lookup[group_key, baseline]
            row = dict(zip(key_fields, group_key))
            row.update(comparison=f"{METHOD_NAMES[target]} - {METHOD_NAMES[baseline]}",
                       target_method=target, baseline_method=baseline)
            for metric in metrics:
                row[metric + "_difference"] = float(new[metric]) - float(old[metric])
            paired.append(row)
    return paired


def _paired_summary_rows(records, key_fields, metrics) -> list[dict]:
    buckets: dict[tuple, list[dict]] = {}
    for record in records:
        group_key = tuple(record[key] for key in key_fields)
        contrast = record["comparison"]
        buckets.setdefault(group_key + (contrast,), []).append(record)
    summaries = []
    for full_key, rows in sorted(buckets.items(), key=lambda item: tuple(map(str, item[0]))):
        row = dict(zip((*key_fields, "comparison"), full_key))
        require(sorted(item["seed"] for item in rows) == [0, 1, 2, 3],
                "paired summary is missing a seed")
        row["seeds"] = 4
        for metric in metrics:
            row[metric + "_mean"], row[metric + "_sample_sd"] = _moment(
                item[metric + "_difference"] for item in sorted(rows, key=lambda item: item["seed"]))
        summaries.append(row)
    return summaries


def _make_selection_rows(seed, ids, labels, rivals, candidate_count, chosen):
    return [{
        "seed": seed,
        "image_id": str(ids[index]),
        "true_class": int(labels[index]),
        "fixed_B_top1_rival": int(rivals[index]),
        "candidate_count": int(candidate_count[index]),
        **{f"rank{rank + 1}_concept_id": int(chosen[index, rank]) for rank in range(5)},
    } for index in range(len(ids))]


def analyze(args) -> None:
    import numpy as np

    replay_dir = args.replay_dir.resolve()
    full_run_dir = args.full_run_dir.resolve()
    output_dir = args.output_dir.resolve()
    require(replay_dir.is_relative_to(RUNS_ROOT) and full_run_dir.is_relative_to(RUNS_ROOT),
            "input runs must remain under awa2_c3t_fast/runs")
    require(output_dir.is_relative_to(RUNS_ROOT)
            and not output_dir.exists()
            and all(not output_dir.is_relative_to(source) and not source.is_relative_to(output_dir)
                    for source in (replay_dir, full_run_dir)),
            "output must be a new, independent sibling under awa2_c3t_fast/runs")
    require(args.batch_size > 0, "batch size must be positive")

    data = _load_replay_inputs(replay_dir, full_run_dir)
    forward_batch_size = data["replay"].get("batch_size", LEGACY_REPLAY_BATCH_SIZE)
    require(type(forward_batch_size) is int and forward_batch_size > 0, "invalid replay forward batch size")
    output_dir.mkdir(parents=True, exist_ok=False)
    _configure_private_runtime(output_dir)
    device = owner_device(args.device, output_dir)
    print(f"Replay forward and intervention head batch={forward_batch_size}, "
          f"CPU geometry block={args.batch_size}", flush=True)
    ids, labels = data["ids"], data["labels"]
    proxy, reliable = data["proxy"], data["reliable"]
    polarity_seed_rows = []
    intervention_seed_rows = []
    selection_rows = []
    per_image_rows = []
    forward_audit = {}

    for seed in range(4):
        fixed_rivals = data["fixed_rivals"][seed]
        chosen = candidate_count = selection_mask = None
        for arm in ARMS:
            checkpoint = data["predictions"][(seed, arm)]["checkpoint"]
            checkpoint_sha = data["predictions"][(seed, arm)]["checkpoint_sha256"]
            tensors = _checkpoint_tensors(checkpoint, seed, arm, checkpoint_sha, device)
            probability, logits, positive, negative = forward_features(
                data["pool"], data["dino"], tensors, device, forward_batch_size)
            audit = _check_forward(data["predictions"][(seed, arm)], logits, probability, ids,
                                   seed, arm, forward_batch_size, output_dir)
            logit_check = audit["forward_logits_vs_replay"]
            probability_check = audit["forward_probabilities_vs_replay"]

            head_weight = tensors["head_weight"].detach().cpu().numpy().astype(np.float64).reshape(50, 85, 32)
            measured = _geometry_in_batches(proxy, reliable, labels, fixed_rivals, head_weight,
                                            positive, negative, args.batch_size)
            for reference_name, width in (("fixed_B_Top1", 1), ("fixed_B_Top3", 3)):
                metrics = summarize_geometry({name: values[:, :width] for name, values in measured.items()})
                polarity_seed_rows.append({
                    "seed": seed,
                    "method": arm,
                    "method_name": METHOD_NAMES[arm],
                    "reference": reference_name,
                    "images": len(labels),
                    **metrics,
                    "functional_logits_max_abs_vs_replay": logit_check["max_abs"],
                    "functional_probabilities_max_abs_vs_replay": probability_check["max_abs"],
                })
            if arm == "B":
                chosen, candidate_count = select_concepts(measured["mask"][:, 0], measured["signed_q"][:, 0])
                selection_mask = {budget: selected_mask(chosen, budget) for budget in BUDGETS}
                selection_rows.extend(_make_selection_rows(
                    seed, ids, labels, fixed_rivals[:, 0], candidate_count, chosen))

            require(chosen is not None and candidate_count is not None,
                    "same-seed B fixed intervention selections are missing")
            target = proxy[labels].astype(np.float32, copy=False)
            after_logits = intervene(probability, positive, negative, tensors["head_weight"],
                                     tensors["head_bias"], target, chosen, device, forward_batch_size)
            rival = fixed_rivals[:, 0]
            base_prediction = logits.argmax(axis=1)
            q_for_margin = measured["q"][:, 0]
            for budget in BUDGETS:
                chosen_slots = selection_mask[budget]
                analytic_shift = (((target.astype(np.float64) - probability.astype(np.float64))
                                  * q_for_margin) * chosen_slots).sum(axis=1)
                row, image_rows = _intervention_metrics(
                    labels, ids, logits, after_logits[budget], rival, candidate_count,
                    chosen, budget, analytic_shift)
                row.update(seed=seed, method=arm, method_name=METHOD_NAMES[arm])
                intervention_seed_rows.append(row)
                for image_row in image_rows:
                    image_row.update(seed=seed, method=arm, method_name=METHOD_NAMES[arm])
                per_image_rows.extend(image_rows)

            require(sha256_file(checkpoint) == checkpoint_sha,
                    f"checkpoint changed during analysis: seed={seed}, arm={arm}")
            audit["pre_intervention_accuracy_percent"] = task_metrics(labels, base_prediction)["accuracy_percent"]
            forward_audit[f"seed{seed}_{arm}"] = audit
            print(f"DONE seed={seed} method={METHOD_NAMES[arm]} "
                  f"logit_max_abs={logit_check['max_abs']:.3g} "
                  f"prob_max_abs={probability_check['max_abs']:.3g}", flush=True)
            del tensors, probability, logits, positive, negative, measured, head_weight, after_logits

    polarity_metrics = ("polarity_sign_agreement", "directional_alignment", "context_difference_norm_mean")
    polarity_seed_rows.sort(key=lambda row: (row["reference"], row["seed"], ARMS.index(row["method"])))
    for seed in range(4):
        for reference_name in ("fixed_B_Top1", "fixed_B_Top3"):
            counts = {row["valid_triples"] for row in polarity_seed_rows
                      if row["seed"] == seed and row["reference"] == reference_name}
            require(len(counts) == 1, "polarity methods do not share the fixed triple denominator")
    polarity_summary = _summary_rows(polarity_seed_rows, ("reference", "method"), polarity_metrics,
                                     range_fields=("valid_triples",))
    polarity_pairs = _paired_rows(polarity_seed_rows, ("reference", "seed"), polarity_metrics)
    polarity_pair_summary = _paired_summary_rows(polarity_pairs, ("reference",), polarity_metrics)

    intervention_metrics = (
        "pre_accuracy_percent", "post_accuracy_percent", "accuracy_change_pp", "corrected_count",
        "harmed_count", "corrected_percent_all", "harmed_percent_all", "pre_macro_f1_percent",
        "post_macro_f1_percent", "macro_f1_change_pp", "pre_balanced_accuracy_percent",
        "post_balanced_accuracy_percent", "balanced_accuracy_change_pp", "pre_margin_mean",
        "post_margin_mean", "margin_change_mean", "margin_increase_percent",
        "actual_interventions_mean", "candidate_count_mean", "no_candidate_percent",
        "analytic_margin_shift_mean", "analytic_margin_shift_max_abs_error",
    )
    intervention_seed_rows.sort(key=lambda row: (row["budget"], row["seed"], ARMS.index(row["method"])))
    intervention_summary = _summary_rows(intervention_seed_rows, ("budget", "method"), intervention_metrics)
    intervention_pairs = _paired_rows(intervention_seed_rows, ("budget", "seed"), intervention_metrics)
    intervention_pair_summary = _paired_summary_rows(intervention_pairs, ("budget",), intervention_metrics)

    _verify_inputs_unchanged(data, replay_dir, full_run_dir)
    _write_outputs(output_dir, data, forward_audit, polarity_seed_rows, polarity_summary,
                   polarity_pairs, polarity_pair_summary, intervention_seed_rows,
                   intervention_summary, intervention_pairs, intervention_pair_summary,
                   selection_rows, per_image_rows)
    write_json(output_dir / "RUN_AUDIT.json", {
        "status": "COMPLETE_AWA2_CUB_PROTOCOL_POLARITY_AND_INTERVENTION",
        "date": date.today().isoformat(),
        "TEST_access": False,
        "training": False,
        "checkpoint_selection": False,
        "threshold_selection": False,
        "model_parameter_changes": False,
        "VAL_images": 3700,
        "classes": 50,
        "concepts": 85,
        "seeds": [0, 1, 2, 3],
        "arms": list(ARMS),
        "checkpoint_epoch": 20,
        "updates_per_checkpoint": 9320,
        "device": str(device),
        "batch_size": forward_batch_size,
        "forward_batch_size_source": ("replay manifest" if "batch_size" in data["replay"]
                                      else "documented independent replay command on 2026-11-24"),
        "geometry_batch_size": args.batch_size,
        "fixed_rivals": "same-seed B archived VAL logits, stable descending non-true logits, class-index tie",
        "intervention_reference": "same-seed B fixed Top-1 rival and B |signed-q| concept ranking",
        "input_identities": data["inputs"],
        "forward_audit": forward_audit,
        "outputs": sorted(path.name for path in output_dir.iterdir() if path.is_file()),
        "all_input_hashes_unchanged": True,
    })
    print("COMPLETE", output_dir, flush=True)


def _verify_inputs_unchanged(data, replay_dir: Path, full_run_dir: Path) -> None:
    require(sha256_file(replay_dir / "REPLAY_RESULTS.json") == data["inputs"]["replay_results_sha256"],
            "replay result manifest changed during analysis")
    require(sha256_file(PREPARED / "VAL.csv") == data["inputs"]["VAL_manifest_sha256"],
            "fixed VAL manifest changed during analysis")
    require(sha256_file(PREPARED / "TRAIN.csv") == data["inputs"]["TRAIN_csv_sha256"]
            and sha256_file(PREPARED / "TRAIN_L_concepts.csv")
            == data["inputs"]["TRAIN_L_concepts_csv_sha256"], "TRAIN proxy input changed during analysis")
    full_identity_path = full_run_dir / "evaluation" / "IDENTITY.json"
    full_complete_path = full_run_dir / "evaluation" / "COMPLETE.json"
    require(sha256_file(full_identity_path) == data["inputs"]["full_run_identity_sha256"]
            and sha256_file(full_complete_path) == data["inputs"]["full_run_complete_sha256"],
            "full-run endpoint identity changed during analysis")
    for name, path in data["feature_paths"].items():
        expected = data["inputs"][f"raw_feature_{name}_sha256"]
        require(sha256_file(path) == expected, "raw replay feature changed during analysis: " + name)
    for key, prediction_path in data["prediction_records"].items():
        record = data["model_records"][key]
        require(sha256_file(prediction_path) == record["prediction_file"]["sha256"],
                "prediction artifact changed during analysis: " + str(key))


def _fmt(mean_value, sd_value, digits=3):
    return f"{float(mean_value):.{digits}f} ± {float(sd_value):.{digits}f}"


def _markdown_table(headers, rows):
    def cell(value):
        return str(value).replace("|", r"\|").replace("\n", " ")

    result = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    result.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in rows)
    return "\n".join(result)


def _write_outputs(output_dir, data, forward_audit, polarity_seed, polarity_summary,
                   polarity_pairs, polarity_pair_summary, intervention_seed,
                   intervention_summary, intervention_pairs, intervention_pair_summary,
                   selection_rows, per_image_rows) -> None:
    write_csv(output_dir / "polarity_per_seed.csv", polarity_seed)
    write_csv(output_dir / "polarity_summary.csv", polarity_summary)
    write_csv(output_dir / "polarity_paired_per_seed.csv", polarity_pairs)
    write_csv(output_dir / "polarity_paired_summary.csv", polarity_pair_summary)
    write_csv(output_dir / "intervention_per_seed.csv", intervention_seed)
    write_csv(output_dir / "intervention_summary.csv", intervention_summary)
    write_csv(output_dir / "intervention_paired_per_seed.csv", intervention_pairs)
    write_csv(output_dir / "intervention_paired_summary.csv", intervention_pair_summary)
    write_csv(output_dir / "fixed_B_selections.csv", selection_rows)
    write_csv(output_dir / "per_image_intervention.csv", per_image_rows)
    write_json(output_dir / "FORWARD_AUDIT.json", forward_audit)
    _write_latex(output_dir, polarity_summary, polarity_pair_summary,
                 intervention_summary, intervention_pair_summary)
    _write_figures(output_dir, polarity_seed, intervention_seed, polarity_pairs)
    report = _render_report(data, polarity_summary, polarity_pair_summary,
                            intervention_summary, intervention_pair_summary)
    with (output_dir / "AWA2_HELDOUT_POLARITY_AND_INTERVENTION_REPORT.md").open(
            "x", encoding="utf-8") as stream:
        stream.write(report)


def _write_latex(output_dir, polarity_summary, polarity_pair_summary,
                 intervention_summary, intervention_pair_summary):
    def tex_escape(value):
        return str(value).replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")

    def tex_moment(mean_value, sd_value, digits=3):
        return f"${float(mean_value):.{digits}f} \\pm {float(sd_value):.{digits}f}$"

    lines = [
        "% Generated from fixed AwA2 VAL3700 analysis. Mean and sample SD across four paired seeds.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{AwA2 held-out polarity geometry on fixed same-seed B rivals.}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"B rival set & Method & Sign agreement (\%) & Directional alignment & Context difference norm & Valid triples \\",
        r"\midrule",
    ]
    for reference in ("fixed_B_Top1", "fixed_B_Top3"):
        for row in polarity_summary:
            if row["reference"] != reference:
                continue
            triples = f"{row['valid_triples_min']}--{row['valid_triples_max']}"
            lines.append(" & ".join((
                "Top-1" if reference.endswith("Top1") else "Top-3",
                tex_escape(METHOD_NAMES[row["method"]]),
                tex_moment(100 * row["polarity_sign_agreement_mean"],
                           100 * row["polarity_sign_agreement_sample_sd"], 2),
                tex_moment(row["directional_alignment_mean"], row["directional_alignment_sample_sd"], 4),
                tex_moment(row["context_difference_norm_mean_mean"],
                           row["context_difference_norm_mean_sample_sd"], 4),
                triples,
            )) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", "", r"\begin{table*}[t]",
              r"\centering", r"\caption{AwA2 proxy-oracle concept intervention on fixed same-seed B Top-1 rivals.}",
              r"\begin{tabular}{rllrrrrrr}", r"\toprule",
              r"Concepts & Method & Accuracy before & Accuracy after & Gain (pp) & Corrected & New errors & Margin change & Actual concepts \\",
              r"\midrule"]
    for row in intervention_summary:
        lines.append(" & ".join((
            str(row["budget"]), tex_escape(METHOD_NAMES[row["method"]]),
            tex_moment(row["pre_accuracy_percent_mean"], row["pre_accuracy_percent_sample_sd"], 3),
            tex_moment(row["post_accuracy_percent_mean"], row["post_accuracy_percent_sample_sd"], 3),
            tex_moment(row["accuracy_change_pp_mean"], row["accuracy_change_pp_sample_sd"], 3),
            tex_moment(row["corrected_count_mean"], row["corrected_count_sample_sd"], 2),
            tex_moment(row["harmed_count_mean"], row["harmed_count_sample_sd"], 2),
            tex_moment(row["margin_change_mean_mean"], row["margin_change_mean_sample_sd"], 4),
            tex_moment(row["actual_interventions_mean_mean"], row["actual_interventions_mean_sample_sd"], 3),
        )) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", "", r"\begin{table*}[t]",
              r"\centering", r"\caption{Paired intervention differences, target method minus baseline.}",
              r"\begin{tabular}{lrrrrr}", r"\toprule",
              r"Contrast & Concepts & $\Delta$ gain (pp) & $\Delta$ corrected & $\Delta$ new errors & $\Delta$ margin change \\",
              r"\midrule"]
    for row in intervention_pair_summary:
        lines.append(" & ".join((
            tex_escape(row["comparison"]), str(row["budget"]),
            tex_moment(row["accuracy_change_pp_mean"], row["accuracy_change_pp_sample_sd"], 4),
            tex_moment(row["corrected_count_mean"], row["corrected_count_sample_sd"], 3),
            tex_moment(row["harmed_count_mean"], row["harmed_count_sample_sd"], 3),
            tex_moment(row["margin_change_mean_mean"], row["margin_change_mean_sample_sd"], 6),
        )) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", "", r"\begin{table*}[t]",
              r"\centering", r"\caption{Paired polarity differences, target method minus baseline.}",
              r"\begin{tabular}{llrrr}", r"\toprule",
              r"Contrast & B rival set & $\Delta$ sign agreement (pp) & $\Delta$ alignment & $\Delta$ context norm \\",
              r"\midrule"]
    for row in polarity_pair_summary:
        lines.append(" & ".join((
            tex_escape(row["comparison"]),
            "Top-1" if row["reference"].endswith("Top1") else "Top-3",
            tex_moment(100 * row["polarity_sign_agreement_mean"],
                       100 * row["polarity_sign_agreement_sample_sd"], 4),
            tex_moment(row["directional_alignment_mean"], row["directional_alignment_sample_sd"], 6),
            tex_moment(row["context_difference_norm_mean_mean"], row["context_difference_norm_mean_sample_sd"], 6),
        )) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    with (output_dir / "results_tables.tex").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))


def _write_figures(output_dir, polarity_seed, intervention_seed, polarity_pairs):
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": "tight"})
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(exist_ok=False)
    colors = dict(zip(ARMS, ("#4c78a8", "#f2a541", "#54a24b", "#b279a2")))
    labels = [METHOD_NAMES[arm] for arm in ARMS]

    def save(figure, name):
        figure.savefig(figure_dir / f"{name}.pdf")
        figure.savefig(figure_dir / f"{name}.svg")
        figure.savefig(figure_dir / f"{name}.png", dpi=160)
        plt.close(figure)

    measures = (
        ("polarity_sign_agreement", 100, "Polarity sign agreement (%)"),
        ("directional_alignment", 1, "Normalized directional alignment"),
        ("context_difference_norm_mean", 1, r"Mean $\|\Delta\|_2$"),
    )
    reference_titles = {"fixed_B_Top1": "Fixed B Top-1 rivals", "fixed_B_Top3": "Fixed B Top-3 rivals"}
    figure, axes = plt.subplots(3, 2, figsize=(7.2, 6.7), layout="constrained")
    for column, reference in enumerate(reference_titles):
        rows = [row for row in polarity_seed if row["reference"] == reference]
        for row_index, (metric, scale, label) in enumerate(measures):
            axis = axes[row_index, column]
            for seed in range(4):
                values = [next(row[metric] * scale for row in rows
                               if row["seed"] == seed and row["method"] == arm) for arm in ARMS]
                axis.plot(range(4), values, color=".78", linewidth=0.7, zorder=1)
            for index, arm in enumerate(ARMS):
                values = np.asarray([row[metric] * scale for row in rows if row["method"] == arm])
                axis.errorbar(index, values.mean(), yerr=values.std(ddof=1), fmt="o",
                              color=colors[arm], capsize=3, zorder=3)
                axis.scatter(index + np.linspace(-0.09, 0.09, 4), values,
                             color=colors[arm], alpha=0.65, s=13, zorder=2)
            axis.set_xticks(range(4), labels, rotation=12)
            axis.set_ylabel(label)
            axis.grid(axis="y", alpha=0.2)
            if row_index == 0:
                axis.set_title(reference_titles[reference])
    figure.suptitle("AwA2 VAL3700 polarity; mean ± sample SD across four FT seeds")
    save(figure, "polarity_metrics")

    figure, axes = plt.subplots(1, 3, figsize=(9.5, 3.2), layout="constrained")
    intervention_specs = (
        ("accuracy_change_pp", "Accuracy gain (percentage points)"),
        ("corrected_count", "Corrected errors (images)"),
        ("margin_change_mean", "True-vs-rival margin change"),
    )
    for axis, (metric, ylabel) in zip(axes, intervention_specs):
        for arm in ARMS:
            means, deviations = [], []
            for budget in BUDGETS:
                values = [row[metric] for row in intervention_seed
                          if row["method"] == arm and row["budget"] == budget]
                means.append(mean(values))
                deviations.append(stdev(values))
            axis.errorbar(BUDGETS, means, yerr=deviations, marker="o", capsize=3,
                          color=colors[arm], label=METHOD_NAMES[arm])
            for budget in BUDGETS:
                axis.scatter([budget] * 4, [row[metric] for row in intervention_seed
                                            if row["method"] == arm and row["budget"] == budget],
                             color=colors[arm], alpha=0.55, s=12)
        axis.set_xticks(BUDGETS)
        axis.set_xlabel("Selected concepts")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.2)
    axes[-1].legend(fontsize=7)
    figure.suptitle("AwA2 proxy-oracle interventions; all fixed budgets and seeds")
    save(figure, "intervention_behavior")

    figure, axis = plt.subplots(figsize=(7.4, 3.6), layout="constrained")
    contrasts = [f"{METHOD_NAMES[a]} - {METHOD_NAMES[b]}" for a, b in PAIRS]
    y_positions = np.arange(len(contrasts))
    for reference_index, reference in enumerate(("fixed_B_Top1", "fixed_B_Top3")):
        for row_index, contrast in enumerate(contrasts):
            values = [100 * row["polarity_sign_agreement_difference"] for row in polarity_pairs
                      if row["reference"] == reference and row["comparison"] == contrast]
            axis.errorbar(np.mean(values), row_index + (-0.1 if reference_index == 0 else 0.1),
                          xerr=np.std(values, ddof=1), fmt="o", capsize=3,
                          color="#4c78a8" if reference_index == 0 else "#f2a541",
                          label="Top-1 reference" if reference_index == 0 and row_index == 0
                          else "Top-3 reference" if reference_index == 1 and row_index == 0 else None)
            axis.scatter(values,
                         [row_index + (-0.1 if reference_index == 0 else 0.1) + offset
                          for offset in np.linspace(-0.035, 0.035, 4)], s=12,
                         color="#4c78a8" if reference_index == 0 else "#f2a541", alpha=0.6)
    axis.axvline(0, color=".4", linewidth=0.8)
    axis.set_yticks(y_positions, contrasts)
    axis.invert_yaxis()
    axis.set_xlabel("Paired sign-agreement difference (percentage points)")
    axis.grid(axis="x", alpha=0.2)
    axis.legend(fontsize=8)
    figure.suptitle("Paired polarity differences; each dot is one seed")
    save(figure, "polarity_paired_differences")


def _render_report(data, polarity_summary, polarity_pair_summary,
                   intervention_summary, intervention_pair_summary) -> str:
    polarity_table = []
    for row in polarity_summary:
        polarity_table.append([
            "Top-1" if row["reference"].endswith("Top1") else "Top-3",
            METHOD_NAMES[row["method"]],
            _fmt(100 * row["polarity_sign_agreement_mean"],
                 100 * row["polarity_sign_agreement_sample_sd"], 2),
            _fmt(row["directional_alignment_mean"], row["directional_alignment_sample_sd"], 4),
            _fmt(row["context_difference_norm_mean_mean"],
                 row["context_difference_norm_mean_sample_sd"], 4),
            f"{row['valid_triples_min']}–{row['valid_triples_max']}",
        ])
    intervention_table = []
    for row in intervention_summary:
        intervention_table.append([
            row["budget"], METHOD_NAMES[row["method"]],
            _fmt(row["pre_accuracy_percent_mean"], row["pre_accuracy_percent_sample_sd"]),
            _fmt(row["post_accuracy_percent_mean"], row["post_accuracy_percent_sample_sd"]),
            _fmt(row["accuracy_change_pp_mean"], row["accuracy_change_pp_sample_sd"]),
            _fmt(row["corrected_count_mean"], row["corrected_count_sample_sd"], 2),
            _fmt(row["harmed_count_mean"], row["harmed_count_sample_sd"], 2),
            _fmt(row["margin_change_mean_mean"], row["margin_change_mean_sample_sd"], 4),
        ])
    polarity_pair_table = [[
        row["reference"].replace("fixed_B_", ""), row["comparison"],
        _fmt(100 * row["polarity_sign_agreement_mean"],
             100 * row["polarity_sign_agreement_sample_sd"], 2),
        _fmt(row["directional_alignment_mean"], row["directional_alignment_sample_sd"], 4),
        _fmt(row["context_difference_norm_mean_mean"], row["context_difference_norm_mean_sample_sd"], 4),
    ] for row in polarity_pair_summary]
    intervention_pair_table = [[
        row["budget"], row["comparison"],
        _fmt(row["accuracy_change_pp_mean"], row["accuracy_change_pp_sample_sd"]),
        _fmt(row["corrected_count_mean"], row["corrected_count_sample_sd"], 2),
        _fmt(row["harmed_count_mean"], row["harmed_count_sample_sd"], 2),
        _fmt(row["margin_change_mean_mean"], row["margin_change_mean_sample_sd"], 4),
    ] for row in intervention_pair_summary]
    lines = [
        "# AwA2 Held-out Concept Polarity and Intervention Behavior",
        "",
        f"**Status: complete.** Evaluation date {date.today().isoformat()}. The four fixed FT seeds and all B/C/Top-1/Top-3 epoch-20 checkpoints were included.",
        "",
        "No models were trained or changed. The analysis used fixed VAL3700 only, did not read TEST, did not tune thresholds, and did not select checkpoints based on VAL results.",
        "",
        "## Frozen inputs and protocol",
        "",
        f"- Independent replay: `{data['inputs']['replay_results_sha256']}`",
        f"- VAL3700 manifest: `{data['inputs']['VAL_manifest_sha256']}`",
        f"- TRAIN-L150 class proxy: `{data['inputs']['TRAIN_L_concepts_csv_sha256']}`",
        f"- Evaluated checkpoints: 16, all epoch 20 and 9,320 updates, verified against the full-run identity and replay receipts.",
        "- The functional forward uses the SHA256-verified raw-image replay features, the archived replay batch shape and deterministic FP32 settings. Logits and probabilities are checked against the corresponding archived raw-feature outputs. The archived raw and cache outputs are also checked against each other. `FORWARD_AUDIT.json` records elementwise errors and decision mismatches for each checkpoint.",
        "- TRAIN-L150 contributes exactly three unanimous binary attribute rows for each of 50 classes. The 85 class-concept slots are therefore reliable under the sealed proxy protocol. VAL concept targets were checked against that proxy and not used to create it.",
        "- Fixed rivals come from each seed's B checkpoint, with the true class excluded, descending logit order, and lower class ID as the stable tie-break. Top-1 and Top-3 rival sets are fixed for B, C, Top-1, and Top-3.",
        "- A valid polarity triple has opposite reliable class-proxy states. For each method, `t = a_y - a_r`, `v = W_y - W_r`, `Δ = e⁺ - e⁻`, and `q = v·Δ`. Sign Agreement is the strict proportion `tq > 0`. Normalized Directional Alignment is `tq/(||v||₂ ||Δ||₂)`. Zero-norm valid slots remain in the denominator and contribute alignment 0. Context Difference Norm is `||Δ||₂`, averaged over valid triples.",
        "- Polarity summaries micro-average over valid image-rival-concept triples within each seed. The reported across-seed values are unweighted mean ± sample SD (ddof=1). Paired contrasts are Top-1 minus B, Top-3 minus B, Top-1 minus C, and Top-3 minus C.",
        "- Interventions follow CUB P1. For each seed, the fixed B Top-1 rival defines valid candidate concepts. Candidates rank by descending `|B signed-q|`, with lower concept ID breaking ties. For each method, only the selected concept probabilities are replaced by the true-class TRAIN-L150 proxy; contexts, all other probabilities, and the linear head stay fixed. Budgets 1, 3, and 5 are all reported. Empty candidate sets are no-ops, and short candidate sets use every available candidate.",
        "- Intervention accuracy and margin use the same FP32 cached-feature model forward before and after replacement. Margin is the true-class logit minus the fixed B rival logit. Corrected errors are wrong-to-correct transitions. New errors are correct-to-wrong transitions. No-candidate and actual-intervention counts are included.",
        "- This is a class-proxy oracle intervention. The AwA2 TRAIN-L150 attribute vector is class-level, not image-specific, so the intervention does not measure image-level causal fidelity.",
        "",
        "## Held-out polarity results",
        "",
        "All rows report across-seed mean ± sample SD. Sign Agreement is shown as a percentage.",
        "",
        _markdown_table(["Fixed B rivals", "Method", "Sign Agreement (%)", "Directional Alignment", "Context Difference Norm", "Valid triples/seed"], polarity_table),
        "",
        "## Polarity paired differences",
        "",
        "Differences are target method minus the paired baseline, computed within seed before the four-seed summary.",
        "",
        _markdown_table(["Reference", "Contrast", "Δ Sign Agreement (pp)", "Δ Directional Alignment", "Δ Context Difference Norm"], polarity_pair_table),
        "",
        "## Intervention results",
        "",
        "Counts are per-seed image counts before aggregation. Accuracy values are percentages and accuracy changes are percentage points.",
        "",
        _markdown_table(["Concepts", "Method", "Accuracy before (%)", "Accuracy after (%)", "Δ Accuracy (pp)", "Corrected errors", "New errors", "Margin change"], intervention_table),
        "",
        "All three inherited CUB P1 settings are also reported in `intervention_summary.csv`: task Macro-F1, balanced accuracy, candidate coverage, actual concepts, and analytic-vs-observed margin-shift error.",
        "",
        "## Intervention paired differences",
        "",
        "Each paired row is a within-seed target-minus-baseline difference. Negative differences are retained as observed.",
        "",
        _markdown_table(["Concepts", "Contrast", "Δ accuracy gain (pp)", "Δ corrected errors", "Δ new errors", "Δ margin change"], intervention_pair_table),
        "",
        "## Artifacts",
        "",
        "- `polarity_per_seed.csv`, `polarity_summary.csv`, `polarity_paired_per_seed.csv`, and `polarity_paired_summary.csv` contain every polarity seed, method, rival reference, and paired contrast.",
        "- `intervention_per_seed.csv`, `intervention_summary.csv`, `intervention_paired_per_seed.csv`, and `intervention_paired_summary.csv` contain every fixed intervention budget and method contrast.",
        "- `fixed_B_selections.csv` records the same-seed B rival, candidate count, and concept ranking for every VAL image.",
        "- `per_image_intervention.csv` preserves before/after predictions, correction/new-error indicators, and fixed-rival margins for every image, seed, method, and budget.",
        "- `FORWARD_AUDIT.json` records exact checkpoint identities and max absolute forward differences. `RUN_AUDIT.json` records input hashes and access/training status.",
        "- `results_tables.tex` contains supplement-ready polarity, intervention, and paired-difference tables. `figures/` contains PNG, PDF, and SVG versions of all charts.",
        "",
        "## Input and execution audit",
        "",
        f"- TEST access: `{data['replay']['TEST_access']}` in the replay identity; this analysis reads only VAL prediction/cache artifacts and TRAIN/TRAIN-L150 proxy files.",
        "- Fixed same-seed B rival identity is shared by all methods. The concept selection used by all intervention methods is identical within seed.",
        "- All four seeds, all four methods, all requested budgets, and all paired comparisons are included. No result rows were filtered by sign or magnitude.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", type=Path, default=DEFAULT_REPLAY)
    parser.add_argument("--full-run-dir", type=Path, default=DEFAULT_FULL_RUN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128, metavar="IMAGES",
                        help="CPU geometry block size (default 128). GPU forward and intervention batches "
                             "follow the independent replay (32 for the 2026-11-24 run).")
    args = parser.parse_args()
    analyze(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
