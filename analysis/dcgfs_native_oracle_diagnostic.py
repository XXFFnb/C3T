"""Fixed C0/F0 native Oracle diagnostic. Run only by the project owner.

No training, optimizer, synthetic data, TEST evaluation, or class-attribute Oracle.
The raw image-annotation eligibility gate runs before importing/loading a model.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "diagnostic_results/dcgfs_native_oracle_seed0"
DATA = ROOT / "data/CUB_200_2011"
VAL = DATA / "class_attr_data_10/val.pkl"
PROVENANCE = ROOT / "SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_PROVENANCE.json"
PAIR_FILE = ROOT / "data/D-CGFS_Auxiliary/target_base_pairs.csv"
C0_SHA = "84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c"
F0_SHA = "95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5"
VAL_SHA = "af8974727cdf58bf94182a7d8e0edb78128fbde360071529461329ea4674800a"
CHECKPOINTS = {
    "C0": ROOT / "clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt",
    "F0": ROOT / "concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt",
}
SOURCE_PINS = {
    "data/cub_loader.py": "53d5d9245f580d10f1e89651c7f9727db14b1192fc8a8480af2fcae4895385f0",
    "models/sscbm.py": "b392ce469babdc23f73e6d5a4d9d29badb8ce7a20966dc5d1e57ef5ef8a06bac",
    "models/cbm.py": "b146fcf94803bf7612b5404a2982a7455ccda1b2db7a7011c4da0e4f88a59d3e",
    "clean_baseline/sscbm.py": "8614a9d8cafd359401611c0a197c72e81ba1c0ccdf6c431d93072e4a959db924",
    "clean_baseline/cub.py": "72cf9ab49cf1175d4fa8486ee55ef1d6323a877b5e32812efb3490305d674f44",
    "train/utils.py": "c9339ad0aded2f24008906945456e6eaf02378ae36423fd13e2d710d14664411",
    "utils.py": "d9de9b9e434773f4834f3902ff736c1b739c1b951c2ddd16cb7fed2ea19b0756",
}
# IDs here are the original, one-based CUB pair-file IDs, NOT the later clean NN5 pairs.
ORIGINAL_PAIRS = ((65, 62), (59, 62), (144, 141), (74, 15), (176, 163))
SEED, REPEATS, BUDGETS = 20261104, 10, (10, 20, 40)
N, CLASSES, CONCEPTS, EMB = 1198, 200, 112, 32
LOGIT_ATOL, LOGIT_RTOL = 3e-4, 1e-5
ACCEPT_CERTAINTIES = (3, 4)
np = None
torch = None

METRIC_FIELDS = [
    "model", "condition", "budget", "repeat", "annotation_scope", "images",
    "oracle_diagnosable_images", "oracle_undiagnosable_images", "actually_intervened_images",
    "native_errors_on_diagnosable", "native_correct_on_diagnosable",
    "native_accuracy_on_diagnosable_pct", "condition_accuracy_on_diagnosable_pct",
    "delta_accuracy_on_diagnosable_pp", "correction_rate_on_diagnosable_pct", "damage_rate_on_diagnosable_pct",
    "Overall_pct", "Macro_F1_pct", "Balanced_pct", "Worst_pct",
    "delta_Overall_pp", "delta_Macro_F1_pp", "delta_Balanced_pp", "delta_Worst_pp",
    "native_correct", "condition_correct", "native_errors", "corrected_errors",
    "introduced_errors", "net_corrected", "prediction_changed",
    "correction_rate_pct", "damage_rate_pct", "mean_replaced_concepts",
    "min_replaced_concepts", "max_replaced_concepts",
    "mean_native_true_best_margin", "mean_condition_true_best_margin",
    "mean_delta_true_best_margin", "mcnemar_exact_p", "mcnemar_bonferroni_two_models_p",
]
IMAGE_FIELDS = [
    "model", "condition", "budget", "repeat", "val_index", "image_id",
    "image_path", "class_id", "native_prediction", "condition_prediction",
    "native_correct", "condition_correct", "corrected_error", "introduced_error",
    "prediction_changed", "valid_concepts", "excluded_concepts",
    "oracle_diagnosable",
    "native_concept_error_count", "native_concept_error_rate",
    "replaced_concepts", "replaced_native_concept_errors", "remaining_valid_concept_errors",
    "native_probability_MAE_on_valid", "condition_probability_MAE_on_valid",
    "native_true_best_margin", "condition_true_best_margin", "delta_true_best_margin",
    "native_strongest_rival", "condition_strongest_rival",
    "condition_true_vs_native_rival_margin", "delta_fixed_rival_margin",
    "native_true_logit", "condition_true_logit", "sample_category",
    "native_replay_max_abs_error", "replaced_model_slots",
]
CLASS_FIELDS = [
    "model", "condition", "budget", "repeat", "class_id", "official_class_id", "class_name",
    "support", "native_correct", "condition_correct", "native_accuracy_pct",
    "oracle_diagnosable_images", "oracle_undiagnosable_images",
    "condition_accuracy_pct", "delta_accuracy_pp", "corrected_errors", "introduced_errors",
    "net_corrected", "mean_valid_concepts", "mean_native_true_best_margin",
    "mean_condition_true_best_margin", "original_DCGFS_role", "original_pair_ids",
    "native_pred_as_original_base", "condition_pred_as_original_base",
]
ERROR_FIELDS = [
    "model", "condition", "budget", "repeat", "stratum_type", "stratum",
    "images", "native_errors", "corrected_errors", "still_wrong",
    "oracle_diagnosable_images",
    "native_correct", "introduced_errors", "net_corrected",
    "correction_rate_pct", "damage_rate_pct", "mean_valid_concepts",
    "mean_native_concept_errors", "mean_native_concept_error_rate",
    "mean_delta_true_best_margin",
]
SCHEMAS = {
    "oracle_metrics.csv": METRIC_FIELDS,
    "oracle_image_predictions.csv": IMAGE_FIELDS,
    "oracle_class_metrics.csv": CLASS_FIELDS,
    "oracle_concept_error_analysis.csv": ERROR_FIELDS,
}


class Stop(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def require(value, code, message):
    if not bool(value):
        raise Stop(code, message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(type(value).__name__)


def save_audit(audit):
    (OUT / "oracle_protocol_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False,
                   default=json_default) + "\n", encoding="utf-8")


def append_rows(filename, rows):
    with (OUT / filename).open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SCHEMAS[filename])
        for row in rows:
            writer.writerow(row)


def pct(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else None


def shown(value, places=4):
    return "N/A" if value is None else f"{value:.{places}f}"


def finite_or_none(value):
    return float(value) if np.isfinite(value) else None


class AccessGuard:
    """No train/test split, no non-VAL image, and no write outside this new run."""
    def __init__(self):
        self.images = set()
        self.events = {"violations": [], "shared_metadata_filtered_to_VAL": True}
        self.allowed_data = {
            VAL.resolve(), (DATA / "images.txt").resolve(),
            (DATA / "image_class_labels.txt").resolve(), (DATA / "classes.txt").resolve(),
            (DATA / "attributes.txt").resolve(),
            (DATA / "attributes/certainties.txt").resolve(),
            (DATA / "attributes/image_attribute_labels.txt").resolve(),
            PAIR_FILE.resolve(),
        }

    def deny(self, action, path):
        message = f"{action}: {path}"
        self.events["violations"].append(message)
        raise Stop("ACCESS_VIOLATION", message)

    def hook(self, event, args):
        if event == "socket.connect":
            self.deny("network access forbidden", str(args[1:]))
        if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode = args[1] if len(args) > 1 else ""
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool(
            flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if writing:
            if path != Path(os.devnull).resolve() and not path.is_relative_to(OUT):
                self.deny("write outside isolated output", path)
            return
        if path.is_relative_to(DATA / "images"):
            if path not in self.images:
                self.deny("image outside original VAL allowlist", path)
        elif path.is_relative_to(DATA) and path not in self.allowed_data:
            self.deny("data file outside diagnostic allowlist", path)
        if path.suffix.lower() in {".pt", ".pth", ".ckpt"} and path not in {
                p.resolve() for p in CHECKPOINTS.values()}:
            self.deny("unregistered checkpoint", path)


def source_order(audit):
    source = ROOT / "data/cub_loader.py"
    values = {}
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {
                        "SELECTED_CONCEPTS", "CONCEPT_SEMANTICS"}:
                    values[target.id] = ast.literal_eval(node.value)
    selected, semantics = values.get("SELECTED_CONCEPTS"), values.get("CONCEPT_SEMANTICS")
    require(isinstance(selected, list) and len(selected) == CONCEPTS
            and len(set(selected)) == CONCEPTS
            and all(type(v) is int and 0 <= v < 312 for v in selected),
            "CONCEPT_ORDER_UNPROVEN", "Expected the historical 112 unique zero-based raw attribute indices")
    require(isinstance(semantics, list) and len(semantics) == 312,
            "CONCEPT_ORDER_UNPROVEN", "Historical 312-name semantic table unavailable")
    names = {}
    with (DATA / "attributes.txt").open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                key, name = line.strip().split(maxsplit=1)
                key = int(key)
                require(key not in names, "CONCEPT_ORDER_UNPROVEN", "Duplicate attribute-name ID")
                names[key] = name
    require(set(names) == set(range(1, 313))
            and all(names[j + 1] == semantics[j] for j in range(312)),
            "CONCEPT_ORDER_UNPROVEN", "Raw attribute names do not exactly match the historical loader order")
    audit["concept_order"] = {
        "evidence": "SHA-pinned training loader SELECTED_CONCEPTS and CONCEPT_SEMANTICS; exact raw-name match",
        "raw_indices_are_zero_based": True, "raw_annotation_ID_offset": 1,
        "preprocessing_reexecuted": False,
        "mapping": [{"model_slot": i, "raw_attribute_id": j + 1, "name": names[j + 1]}
                    for i, j in enumerate(selected)],
    }
    return selected


def prepare_val(audit, guard, provenance):
    require(sha(VAL) == VAL_SHA, "VAL_IDENTITY_MISMATCH", "Original VAL pickle SHA mismatch")
    with VAL.open("rb") as stream:
        raw = pickle.load(stream)
    require(isinstance(raw, list) and len(raw) == N, "VAL_SCHEMA", "Require original 1198-row VAL")
    rows, ids, paths, labels, proxy = [], set(), set(), [], []
    for i, record in enumerate(raw):
        image_id, y = int(record["id"]), int(record["class_label"])
        text = str(record["img_path"]).replace("\\", "/")
        require("/images/" in text or text.startswith("images/"),
                "VAL_SCHEMA", "Cannot resolve original image path without guessing")
        relative = text.split("/images/", 1)[1] if "/images/" in text else text[len("images/"):]
        path = (DATA / "images" / relative).resolve()
        require(path.is_relative_to((DATA / "images").resolve()) and path.is_file(),
                "VAL_SCHEMA", f"Invalid VAL image path: {relative}")
        require(image_id not in ids and path not in paths, "VAL_SCHEMA", "Duplicate VAL ID/path")
        require(0 <= y < CLASSES, "VAL_SCHEMA", "Task label outside the native 200 classes")
        concept = np.asarray(record["attribute_label"], dtype=np.float64)
        require(concept.shape == (CONCEPTS,), "CONCEPT_ORDER_UNPROVEN",
                "VAL pickle does not have the historical 112 slots")
        rows.append({"val_index": i, "image_id": image_id, "label": y,
                     "relative": relative, "path": path,
                     "pickle_certainty_length": len(record.get("attribute_certainty", []))})
        ids.add(image_id); paths.add(path); labels.append(y); proxy.append(concept)
    y = np.asarray(labels, dtype=np.int64)
    require(set(labels) == set(range(CLASSES)), "VAL_SCHEMA", "VAL must cover all 200 classes")
    guard.images = paths
    # Only VAL identities are retained from the shared official index files.
    for filename, kind in (("images.txt", "path"), ("image_class_labels.txt", "label")):
        found = {}
        with (DATA / filename).open(encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                first, *rest = line.strip().split(maxsplit=1)
                image_id = int(first)
                if image_id not in ids:
                    continue
                require(len(rest) == 1 and image_id not in found, "VAL_IDENTITY_MISMATCH",
                        f"Missing/duplicate VAL index entry in {filename}")
                found[image_id] = rest[0]
        require(set(found) == ids, "VAL_IDENTITY_MISMATCH", f"Incomplete VAL identities: {filename}")
        for row in rows:
            actual = found[row["image_id"]]
            expected = row["relative"] if kind == "path" else row["label"] + 1
            require((actual if kind == "path" else int(actual)) == expected,
                    "VAL_IDENTITY_MISMATCH", f"Image identity/task label mismatch: {row['image_id']}")
    image_hashes = provenance["input_hashes"]
    for row in rows:
        key = str(row["path"].relative_to(ROOT))
        require(key in image_hashes and sha(row["path"]) == image_hashes[key],
                "VAL_IDENTITY_MISMATCH", f"VAL image differs from clean StageA: {key}")
    names = {}
    with (DATA / "classes.txt").open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            key, name = line.strip().split(maxsplit=1)
            names[int(key) - 1] = name
    require(set(names) == set(range(CLASSES)), "VAL_SCHEMA", "Class-name table mismatch")
    proxy = np.stack(proxy)
    valid_proxy = np.isfinite(proxy) & np.isin(proxy, [0, 1])
    class_constant = [c for c in range(CLASSES)
                      if np.array_equal(proxy[y == c], np.repeat(proxy[y == c][:1], (y == c).sum(), axis=0),
                                        equal_nan=True)]
    audit["VAL"] = {
        "pickle": str(VAL.relative_to(ROOT)), "sha256": VAL_SHA,
        "images": N, "classes": CLASSES, "physical_image_hashes_match_C0": True,
        "class_support": np.bincount(y, minlength=CLASSES).tolist(),
        "pickle_attribute_shape": list(proxy.shape),
        "pickle_nonbinary_or_nonfinite_slots": int((~valid_proxy).sum()),
        "pickle_constant_within_class_ids": class_constant,
        "singleton_class_ids_not_informative_about_constancy": [c for c in range(CLASSES) if int((y == c).sum()) == 1],
        "pickle_attribute_label_used_for_Oracle": False,
        "pickle_attribute_certainty_used_for_Oracle": False,
        "historical_label_scope": "clean training used preprocessed class-level binary attributes",
        "warning": "Class-level targets are not per-image visible-attribute truth; no proxy-Oracle fallback.",
        "known_inherited_TRAIN_VAL_content_overlap": "Historical record: TRAIN3340 and VAL3310; keep all original1198; no TRAIN read here.",
    }
    return rows, y, names, proxy


def prepare_image_labels(rows, selected, proxy, audit):
    certainties = {}
    with (DATA / "attributes/certainties.txt").open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            key, name = line.strip().split(maxsplit=1)
            certainties[int(key)] = name.strip().lower()
    require(certainties == {1: "not visible", 2: "guessing", 3: "probably", 4: "definitely"},
            "ANNOTATION_SEMANTICS_UNPROVEN", "Certainty definitions are missing or changed")
    source = DATA / "attributes/image_attribute_labels.txt"
    require(source.is_file(), "IMAGE_LABEL_SOURCE_MISSING", "No genuine per-image annotation source")
    position = {row["image_id"]: i for i, row in enumerate(rows)}
    raw_to_slot = {j + 1: slot for slot, j in enumerate(selected)}
    seen = np.zeros((N, CONCEPTS), dtype=np.int64)
    trusted_zero = np.zeros_like(seen)
    trusted_one = np.zeros_like(seen)
    digest = hashlib.sha256()
    retained, skipped = 0, 0
    with source.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            first = line.split(maxsplit=1)[0]
            try:
                image_id = int(first)
            except ValueError as error:
                raise Stop("IMAGE_LABEL_SOURCE_INVALID", f"Invalid image ID at raw line {line_number}") from error
            if image_id not in position:
                skipped += 1
                continue  # Do not parse any non-VAL annotation values/certainties.
            parts = line.split()
            require(len(parts) == 5, "IMAGE_LABEL_SOURCE_INVALID",
                    f"Malformed VAL annotation row at line {line_number}")
            try:
                attr_id, label, certainty = map(int, parts[1:4])
                duration = float(parts[4])
            except ValueError as error:
                raise Stop("IMAGE_LABEL_SOURCE_INVALID", f"Invalid VAL annotation at line {line_number}") from error
            require(1 <= attr_id <= 312 and label in (0, 1) and certainty in certainties
                    and np.isfinite(duration) and duration >= 0,
                    "IMAGE_LABEL_SOURCE_INVALID", f"Invalid VAL attribute/value/certainty at line {line_number}")
            digest.update(line.encode("utf-8")); retained += 1
            if attr_id not in raw_to_slot:
                continue
            i, j = position[image_id], raw_to_slot[attr_id]
            seen[i, j] += 1
            if certainty in ACCEPT_CERTAINTIES:
                (trusted_one if label else trusted_zero)[i, j] += 1
    missing = seen == 0
    conflict = (trusted_zero > 0) & (trusted_one > 0)
    valid = (trusted_zero + trusted_one > 0) & ~conflict
    gt = np.where(trusted_one > 0, 1., 0.).astype(np.float32)
    counts = valid.sum(1)
    audit["image_annotations"] = {
        "status": "AUDITED_PENDING_COVERAGE_GATE",
        "source": str(source.relative_to(ROOT)), "source_bytes": source.stat().st_size,
        "source_mtime_ns": source.stat().st_mtime_ns,
        "VAL_records_sha256": digest.hexdigest(), "VAL_annotation_rows_parsed": retained,
        "non_VAL_rows_skipped_without_parsing_annotation_values": skipped,
        "source_scope": "per-image MTurk reports, NOT class_attribute_labels_continuous.txt",
        "accepted_certainties": list(ACCEPT_CERTAINTIES), "certainty_names": certainties,
        "duplicate_worker_rule": "Unanimous binary value among certainty3/4; conflicting high-certainty slots excluded",
        "missing_selected_slots": int(missing.sum()), "conflicting_selected_slots": int(conflict.sum()),
        "low_certainty_only_selected_slots": int(((seen > 0) & (trusted_zero + trusted_one == 0)).sum()),
        "valid_dimensions_union": int(valid.any(0).sum()),
        "valid_count_min": int(counts.min()), "valid_count_mean": float(counts.mean()),
        "valid_count_max": int(counts.max()), "images_with_all112_valid": int((counts == CONCEPTS).sum()),
        "diagnosable_images": int((counts > 0).sum()),
        "undiagnosable_images": int((counts == 0).sum()),
        "zero_annotation_policy": "Keep all1198 images; reuse native logits for zero-valid images; stop their concept diagnosis only",
        "zero_valid_image_ids": [row["image_id"] for i, row in enumerate(rows) if counts[i] == 0],
        "agreement_with_pickle_on_finite_binary_and_valid_slots": None,
        "per_model_slot": [{"model_slot": j, "valid_images": int(valid[:, j].sum()),
                            "missing_images": int(missing[:, j].sum()),
                            "conflicting_images": int(conflict[:, j].sum()),
                            "valid_negative_images": int((valid[:, j] & (gt[:, j] == 0)).sum()),
                            "valid_positive_images": int((valid[:, j] & (gt[:, j] == 1)).sum())}
                           for j in range(CONCEPTS)],
        "per_image": [{"val_index": i, "image_id": row["image_id"],
                       "valid_concepts": int(counts[i]), "oracle_diagnosable": bool(counts[i] > 0),
                       "diagnostic_status": "ELIGIBLE_VALID_SLOTS_ONLY" if counts[i] else "STOPPED_NO_VALID_IMAGE_LABEL_NATIVE_ONLY",
                       "valid_mask_112": "".join("1" if v else "0" for v in valid[i]),
                       "image_labels_112": "".join(str(int(gt[i, j])) if valid[i, j] else "x" for j in range(CONCEPTS)),
                       "missing_slots": np.flatnonzero(missing[i]).tolist(),
                       "conflicting_slots": np.flatnonzero(conflict[i]).tolist()}
                      for i, row in enumerate(rows)],
    }
    compared = valid & np.isfinite(proxy) & np.isin(proxy, [0, 1])
    if compared.any():
        audit["image_annotations"]["agreement_with_pickle_on_finite_binary_and_valid_slots"] = float(
            (gt[compared] == proxy[compared]).mean())
    labels = np.asarray([row["label"] for row in rows])
    varying = {}
    for c in range(CLASSES):
        subset = labels == c
        both_values = ((valid[subset] & (gt[subset] == 0)).any(0)
                       & (valid[subset] & (gt[subset] == 1)).any(0))
        varying[str(c)] = np.flatnonzero(both_values).tolist()
    audit["image_annotations"]["within_class_varying_valid_model_slots"] = varying
    audit["image_annotations"]["classes_with_observed_within_class_variation"] = sum(
        bool(slots) for slots in varying.values())
    require(not missing.any(), "IMAGE_ANNOTATION_COVERAGE_INCOMPLETE",
            "Some original VAL image/model-slot combinations have no raw annotation. Stop; never substitute class attributes.")
    require((counts > 0).any(), "IMAGE_LABEL_RELIABILITY_INSUFFICIENT",
            "No VAL image has a reliable annotated slot; stop all Oracle analysis")
    require(valid.any(0).all(), "IMAGE_LABEL_RELIABILITY_INSUFFICIENT",
            "At least one model slot has no reliable VAL annotation")
    require(any(varying.values()), "IMAGE_LABEL_SCOPE_UNPROVEN",
            "No within-class image-level variation observed; stop rather than treating a possible class proxy as image truth")
    audit["image_annotations"]["status"] = (
        "PASS_PARTIAL_WITH_UNDIAGNOSABLE_IMAGES" if (counts == 0).any() else "PASS_IMAGE_LEVEL_VALIDITY_GATE")
    audit["image_annotations"]["Oracle_scope"] = (
        "all112_image_labels" if valid.all() else "all_valid_image_labels_only_NOT_complete112_truth")
    return gt, valid


def make_conditions(valid, audit):
    rng = np.random.default_rng(SEED)
    permutations = [rng.permutation(CONCEPTS) for _ in range(REPEATS)]
    conditions = [{"id": "A_native", "budget": 0, "repeat": 0},
                  {"id": "B_all_valid_image_Oracle", "budget": "all_valid", "repeat": 0}]
    masks = {"A_native": np.zeros_like(valid), "B_all_valid_image_Oracle": valid.copy()}
    for repeat, permutation in enumerate(permutations, 1):
        ordered_valid = valid[:, permutation]
        ranks = ordered_valid.cumsum(axis=1)
        for budget in BUDGETS:
            key = f"C_random_k{budget:03d}_r{repeat:02d}"
            mask = np.zeros_like(valid)
            mask[:, permutation] = ordered_valid & (ranks <= budget)
            conditions.append({"id": key, "budget": budget, "repeat": repeat})
            masks[key] = mask
    audit["intervention_plan"] = {
        "random_seed": SEED, "budgets": list(BUDGETS), "repeats": REPEATS,
        "same_masks_for_C0_and_F0": True, "nested_budgets_within_repeat": True,
        "mask_rule": "First k valid slots of a pre-generated global random permutation; no p/y/logits/pair in selection",
        "permutations_model_slots": [v.tolist() for v in permutations],
        "full_valid_condition_evaluated_once": True,
        "primary_test": "All-valid B vs native A on original1198; zero-valid images remain native-only concordant pairs; two-sided exact McNemar; Bonferroni family=2 models, alpha=.05",
        "random_mask_metrics_are_descriptive_not_separate_model_seeds": True,
    }
    return conditions, masks



def verify_sources(audit):
    require(PROVENANCE.is_file(), "C0_PROVENANCE_MISSING", str(PROVENANCE))
    provenance = read_json(PROVENANCE)
    require(provenance.get("status") == "COMPLETE"
            and provenance.get("protocol") == "clean-sscbm-stagea-seed0-v1"
            and provenance.get("seed") == 0 and provenance.get("completed_epochs") == 100
            and provenance.get("optimizer_steps") == 7400,
            "C0_PROVENANCE_INVALID", "Require completed clean StageA seed0 epoch100 provenance")
    historical = dict(provenance["input_hashes"])
    historical.update(provenance["source_hashes"])
    verified = {}
    for relative, expected in SOURCE_PINS.items():
        require(historical.get(relative) == expected, "SOURCE_IDENTITY_MISMATCH",
                f"Historical source identity is not established: {relative}")
        actual = sha(ROOT / relative)
        verified[relative] = actual
        require(actual == expected, "SOURCE_IDENTITY_MISMATCH",
                f"Current source differs from the pinned training source: {relative}")
    audit["source_identity"] = {
        "provenance": str(PROVENANCE.relative_to(ROOT)),
        "provenance_sha256": sha(PROVENANCE),
        "verified_sha256": verified,
        "diagnostic_script_sha256": sha(Path(__file__)),
    }
    return provenance


def strict_model(name, device, audit):
    from torchvision.models import resnet34
    from clean_baseline.sscbm import CleanSSCBM

    path = CHECKPOINTS[name]
    entry = audit["models"][name]
    require(path.is_file(), "CHECKPOINT_MISSING", str(path))
    entry["actual_sha256"] = sha(path)
    require(entry["actual_sha256"] == (C0_SHA if name == "C0" else F0_SHA),
            "CHECKPOINT_IDENTITY_MISMATCH", f"{name} bytes do not match the recorded real checkpoint")
    packed = torch.load(path, map_location="cpu", weights_only=True)
    require(isinstance(packed, dict) and isinstance(packed.get("state_dict"), dict),
            "CHECKPOINT_FORMAT", "Require the original metadata-wrapped state_dict checkpoint")
    expected = (dict(protocol="clean-sscbm-stagea-seed0-v1", epoch=100, global_step=7400)
                if name == "C0" else
                dict(protocol="concept-consistent-reweight-cub-fixed-v1", arm="F0", seed=0,
                     epoch=20, global_step=1500, initial_checkpoint_sha256=C0_SHA))
    metadata = {key: packed.get(key) for key in expected}
    entry["metadata"] = metadata
    require(all(metadata[key] == value for key, value in expected.items()),
            "CHECKPOINT_METADATA_MISMATCH", f"{name} metadata does not identify the requested model")
    if name == "C0" and "seed" in packed:
        require(packed["seed"] == 0, "CHECKPOINT_METADATA_MISMATCH", "C0 seed is not zero")
    state = packed["state_dict"]
    require(len(state) == 450 and all(isinstance(v, torch.Tensor) for v in state.values()),
            "STATE_SCHEMA", "Require the historical 450-tensor CleanSSCBM state")
    require(all(torch.isfinite(v).all().item() for v in state.values()),
            "STATE_NONFINITE", "Checkpoint contains a nonfinite tensor")
    for key in ("loss_concept_labeled.weight", "loss_concept_unlabeled.weight"):
        require(key in state and tuple(state[key].shape) == (CONCEPTS,),
                "STATE_SCHEMA", "Missing or incompatible concept-loss weight buffer")

    def architecture(output_dim=None):
        require(output_dim is None, "MODEL_TYPE", "Unexpected backbone construction request")
        return resnet34(weights=None)  # No pretrained lookup or download; strictly load the whole checkpoint.

    model = CleanSSCBM(
        n_concepts=CONCEPTS, n_tasks=CLASSES, emb_size=EMB,
        c_extractor_arch=architecture, shared_prob_gen=True,
        embedding_activation="leakyrelu", training_intervention_prob=0.25,
        concept_loss_weight_labeled=1., concept_loss_weight_unlabeled=0.1,
        weight_loss=state["loss_concept_labeled.weight"].clone(),
        task_class_weights=state.get("loss_task.weight"),
        optimizer="sgd", learning_rate=0.01, weight_decay=5e-6, momentum=0.9,
    )
    result = model.load_state_dict(state, strict=True)
    entry["strict_load"] = {"strict": True, "missing_keys": list(result.missing_keys),
                            "unexpected_keys": list(result.unexpected_keys)}
    require(not result.missing_keys and not result.unexpected_keys,
            "STRICT_LOAD", "Any missing or unexpected key is a hard failure")
    linear = list(model.c2y_model.children())
    require(type(model) is CleanSSCBM and model.n_concepts == CONCEPTS
            and model.n_tasks == CLASSES and model.emb_size == EMB
            and len(model.concept_context_generators) == CONCEPTS
            and len(model.concept_prob_generators) == 1
            and len(linear) == 1 and type(linear[0]) is torch.nn.Linear
            and linear[0].in_features == CONCEPTS * EMB
            and linear[0].out_features == CLASSES
            and model.pre_concept_model.fc.out_features == 1000,
            "MODEL_TYPE", "Require ResNet34 CleanSSCBM, 112x32 native embedding, and original 3584-to-200 head")
    require(set(model.state_dict()) == set(state)
            and all(torch.equal(v, state[k]) for k, v in model.state_dict().items()),
            "STATE_RESTORE", "Full state was not restored exactly")
    require(model.intervention_policy is None, "INTERVENTION_POLICY", "No external intervention policy allowed")
    entry.update(model_type=f"{type(model).__module__}.{type(model).__name__}",
                 backbone_type=type(model.pre_concept_model).__name__,
                 backbone="torchvision.resnet34(weights=None), then full strict state restore",
                 state_tensors=len(state), native_head_input=CONCEPTS * EMB, native_head_output=CLASSES,
                 original_training_intervention_prob=float(model.training_intervention_prob),
                 pretrained_download=False, optimizer_constructed=False)
    model.training_intervention_prob = 0.
    model.eval().requires_grad_(False)
    model.to(device)
    require(all(not module.training for module in model.modules())
            and all(not p.requires_grad for p in model.parameters()),
            "EVAL_MODE", "Model or a submodule is not fixed in evaluation mode")
    require(all(p.dtype == torch.float32 for p in model.parameters()),
            "MODEL_DTYPE", "Require the original fp32 model; no mixed precision conversion")
    entry["status"] = "STRICT_LOADED_EVAL_ONLY"
    return model, state


def logit_view(logits, labels, fixed_rival=None):
    require(logits.ndim == 2 and logits.shape[1] == CLASSES
            and torch.isfinite(logits).all(), "NATIVE_LOGITS", "Invalid native logits")
    true = logits.gather(1, labels[:, None]).squeeze(1)
    rivals = logits.clone()
    rivals.scatter_(1, labels[:, None], float("-inf"))
    best, rival = rivals.max(1)
    if fixed_rival is None:
        fixed_rival = rival
    fixed = true - logits.gather(1, fixed_rival[:, None]).squeeze(1)
    return {"pred": logits.argmax(1).cpu().numpy().astype(np.int64),
            "margin": (true - best).double().cpu().numpy(),
            "rival": rival.cpu().numpy().astype(np.int64),
            "fixed_margin": fixed.double().cpu().numpy(),
            "true_logit": true.double().cpu().numpy()}, rival


def evaluate_model(name, model, state, rows, y, gt, valid, conditions, masks, device, batch_size, audit):
    from PIL import Image
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.CenterCrop(299), transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[2., 2., 2.]),
    ])
    entry = audit["models"][name]
    entry["status"] = "EVALUATING"
    started = time.perf_counter()
    keys = ("pred", "margin", "rival", "fixed_margin", "true_logit", "mae",
            "replaced_errors", "remaining_errors")
    output = {c["id"]: {key: np.empty(N, dtype=np.int64 if key in {
        "pred", "rival", "replaced_errors", "remaining_errors"} else np.float64) for key in keys}
              for c in conditions}
    native_errors = np.empty(N, dtype=np.int64)
    replay_errors = np.empty(N, dtype=np.float64)
    flat_errors = np.empty(N, dtype=np.float64)
    checked, batches = 0, 0
    with torch.no_grad():
        require(not torch.is_grad_enabled(), "GRAD_MODE", "Gradients must be disabled")
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            tensors = []
            for row in rows[start:end]:
                with Image.open(row["path"]) as image:
                    tensors.append(transform(image.convert("RGB")))
            x = torch.stack(tensors).to(device)
            labels = torch.as_tensor(y[start:end], dtype=torch.long, device=device)
            annotation = torch.as_tensor(gt[start:end], dtype=torch.float32, device=device)
            eligible = torch.as_tensor(valid[start:end], dtype=torch.bool, device=device)
            # Exactly the ordinary no-label forward. No c, y, intervention mask, or latent is passed.
            original = model(x, output_embeddings=True)
            require(isinstance(original, tuple) and len(original) == 6,
                    "FORWARD_SCHEMA", "Require native p/z/spatial/logits/positive/negative outputs")
            p, original_z, ignored_spatial, original_logits, pos, neg = original
            require(tuple(p.shape) == (end - start, CONCEPTS)
                    and tuple(pos.shape) == tuple(neg.shape) == (end - start, CONCEPTS, EMB)
                    and tuple(original_z.shape) == (end - start, CONCEPTS * EMB)
                    and tuple(original_logits.shape) == (end - start, CLASSES),
                    "FORWARD_SCHEMA", "Unexpected native tensor shape")
            require(all(torch.isfinite(t).all().item() for t in (p, original_z, original_logits, pos, neg))
                    and (p >= 0).all() and (p <= 1).all(),
                    "FORWARD_NONFINITE", "Invalid native probabilities, embeddings, or logits")
            pos_copy, neg_copy, p_copy = pos.clone(), neg.clone(), p.clone()
            replay_z, replay_logits = model.predict_task_from_concept_embedding(
                model.compute_concept_embedding(pos, neg, p))
            replay_errors[start:end] = (replay_logits - original_logits).abs().amax(1).double().cpu().numpy()
            flat_errors[start:end] = (replay_z - original_z).abs().amax(1).double().cpu().numpy()
            require(torch.isclose(replay_z, original_z, atol=1e-6, rtol=1e-5).all()
                    and torch.isclose(replay_logits, original_logits,
                                      atol=LOGIT_ATOL, rtol=LOGIT_RTOL).all()
                    and torch.equal(replay_logits.argmax(1), original_logits.argmax(1)),
                    "NATIVE_REPLAY_MISMATCH", f"{name} native replay failed for VAL rows {start}:{end}")
            base_view, base_rival = logit_view(original_logits, labels)
            error = ((p >= 0.5) != annotation.bool()) & eligible
            native_errors[start:end] = error.sum(1).cpu().numpy()
            absolute_error = (p.double() - annotation.double()).abs() * eligible
            denominator = eligible.sum(1).double()
            for condition in conditions:
                key = condition["id"]
                mask = torch.as_tensor(masks[key][start:end], dtype=torch.bool, device=device)
                require(not (mask & ~eligible).any(), "ILLEGAL_ORACLE_DIMENSION", "Mask includes an invalid annotation")
                if key == "A_native":
                    values = base_view
                else:
                    changed_p = torch.where(mask, annotation, p)
                    require(torch.equal(changed_p[~mask], p[~mask]), "NATIVE_P_MUTATION",
                            "An unselected native probability changed")
                    _, logits = model.predict_task_from_concept_embedding(
                        model.compute_concept_embedding(pos, neg, changed_p))
                    # A zero-valid image has no Oracle input. Preserve its ordinary forward exactly.
                    logits = torch.where(mask.any(1)[:, None], logits, original_logits)
                    values, _ = logit_view(logits, labels, fixed_rival=base_rival)
                for field in ("pred", "margin", "rival", "fixed_margin", "true_logit"):
                    output[key][field][start:end] = values[field]
                replaced = (error & mask).sum(1)
                output[key]["replaced_errors"][start:end] = replaced.cpu().numpy()
                output[key]["remaining_errors"][start:end] = (error & ~mask).sum(1).cpu().numpy()
                mae = (absolute_error * ~mask).sum(1) / denominator.clamp_min(1)
                output[key]["mae"][start:end] = torch.where(
                    denominator > 0, mae, torch.full_like(mae, float("nan"))).cpu().numpy()
            require(torch.equal(pos, pos_copy) and torch.equal(neg, neg_copy) and torch.equal(p, p_copy),
                    "CONTEXT_MUTATION", "Original probabilities or positive/negative contexts were modified")
            checked += end - start
            batches += 1
            print(f"{name}: VAL {checked}/{N}; all fixed native-Oracle conditions evaluated", flush=True)
    require(checked == N, "INCOMPLETE_EVALUATION", "Not all original VAL images were evaluated")
    unobservable = valid.sum(1) == 0
    for condition in conditions:
        for field in ("pred", "margin", "rival", "fixed_margin", "true_logit"):
            require(np.array_equal(output[condition["id"]][field][unobservable],
                                   output["A_native"][field][unobservable]),
                    "UNDIAGNOSABLE_IMAGE_CHANGED", "A zero-valid image changed despite having no Oracle input")
    require(all(not m.training for m in model.modules()) and all(p.grad is None for p in model.parameters()),
            "EVAL_MODE", "Training mode or parameter gradients detected")
    require(all(torch.equal(value.detach().cpu(), state[key]) for key, value in model.state_dict().items()),
            "MODEL_STATE_CHANGED", "A parameter or BN buffer changed during inference")
    entry.update(status="COMPLETE", images_evaluated=checked, batches=batches,
                 native_replay_checked_per_image=checked,
                 native_replay_max_abs_logit_error=float(replay_errors.max()),
                 native_replay_max_abs_flat_embedding_error=float(flat_errors.max()),
                 native_replay_logit_atol=LOGIT_ATOL, native_replay_logit_rtol=LOGIT_RTOL,
                 native_replay_argmax_identical=True, all_parameters_and_BN_buffers_bitwise_unchanged=True,
                 contexts_fixed_for_all_interventions=True, spatial_prediction_used_as_native_p=False,
                 zero_valid_images_native_only_checked=int(unobservable.sum()),
                 no_grad=True, model_eval=True, stochastic_intervention_disabled=True,
                 elapsed_seconds_user_run=time.perf_counter() - started)
    return {"conditions": output, "native_errors": native_errors, "valid_count": valid.sum(1),
            "replay_errors": replay_errors}


def task_metrics(labels, predictions):
    table = np.bincount(labels * CLASSES + predictions, minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
    support, predicted, correct = table.sum(1), table.sum(0), table.diagonal()
    require((support > 0).all(), "METRIC_COVERAGE", "All 200 classes must have VAL support")
    recall = correct / support
    f1 = np.divide(2. * correct, support + predicted,
                   out=np.zeros(CLASSES, dtype=np.float64), where=support + predicted > 0)
    return dict(Overall_pct=float(100. * correct.sum() / len(labels)),
                Macro_F1_pct=float(100. * f1.mean()), Balanced_pct=float(100. * recall.mean()),
                Worst_pct=float(100. * recall.min()))


def exact_mcnemar(corrected, damaged):
    # Exact two-sided binomial probability under symmetry of the discordant pairs.
    import math
    total = int(corrected + damaged)
    if not total:
        return 1.
    tail = sum(math.comb(total, k) for k in range(min(int(corrected), int(damaged)) + 1))
    return min(1., (2 * tail) / (1 << total))



def load_posthoc_pairs(audit):
    """Called only after all model predictions. No D/prototype is consumed."""
    try:
        with PAIR_FILE.open(newline="", encoding="utf-8-sig") as stream:
            raw = list(csv.DictReader(stream))
        pairs = [{"pair_id": int(row["pair_id"]), "target": int(row["target_class_id"]) - 1,
                  "base": int(row["base_class_id"]) - 1} for row in raw]
        require(tuple((p["target"] + 1, p["base"] + 1) for p in pairs) == ORIGINAL_PAIRS
                and len({p["pair_id"] for p in pairs}) == 5,
                "POSTHOC_PAIR_IDENTITY", "Original D-CGFS five pairs changed; do not use another version")
        audit["original_pair_posthoc"] = {
            "status": "AVAILABLE", "source": str(PAIR_FILE.relative_to(ROOT)),
            "source_sha256": sha(PAIR_FILE), "pairs_zero_based": pairs,
            "fields_used": ["pair_id", "target_class_id", "base_class_id"],
            "D_or_prototypes_used": False, "read_after_all_predictions": True,
            "affects_intervention_masks": False,
        }
        return pairs
    except Exception as error:
        audit["original_pair_posthoc"] = {"status": "STOPPED_POSTHOC_ONLY", "reason": str(error),
                                          "alternative_pair_file_used": False}
        return []


def categories(base_correct, condition_correct, native_errors, replaced_errors, remaining_errors, valid_count, is_native):
    result = []
    for good0, good1, errors, repaired, remaining, available in zip(
            base_correct, condition_correct, native_errors, replaced_errors, remaining_errors, valid_count):
        if not available:
            category = "not_diagnosable_no_valid_image_concepts_native_only"
        elif is_native:
            category = ("native_correct" if good0 else
                        "native_error_no_threshold_error_on_valid" if errors == 0 else
                        "native_error_with_threshold_errors_on_valid")
        elif good0:
            category = "remained_correct" if good1 else "Oracle_induced_new_error"
        elif good1:
            category = ("corrected_after_threshold_concept_error_repair" if repaired else
                        "corrected_without_threshold_error_repair_calibration_change")
        elif errors == 0:
            category = "concept_threshold_correct_on_valid_task_still_wrong"
        elif remaining == 0:
            category = "all_valid_threshold_errors_repaired_task_still_wrong"
        else:
            category = "task_still_wrong_with_unrepaired_valid_threshold_errors"
        result.append(category)
    return result


def publish_model(name, result, rows, labels, names, conditions, masks, pairs, audit):
    values = result["conditions"]
    base = values["A_native"]
    good0 = base["pred"] == labels
    base_metrics = task_metrics(labels, base["pred"])
    valid_count, concept_errors = result["valid_count"], result["native_errors"]
    diagnosable = valid_count > 0
    rates = np.divide(concept_errors, valid_count, out=np.full(N, np.nan), where=diagnosable)
    role, pair_ids, target_bases = {}, {}, {}
    for pair in pairs:
        for key, label in (("target", "Target"), ("base", "Base")):
            c = pair[key]
            role.setdefault(c, set()).add(label)
            pair_ids.setdefault(c, []).append(pair["pair_id"])
        target_bases.setdefault(pair["target"], set()).add(pair["base"])
    metric_rows, full_categories = [], {}
    for condition in conditions:
        key = condition["id"]
        current = values[key]
        good = current["pred"] == labels
        corrected, damaged = ~good0 & good, good0 & ~good
        counts = masks[key].sum(1)
        delta_margin = current["margin"] - base["margin"]
        score = task_metrics(labels, current["pred"])
        m = dict(model=name, condition=key, budget=condition["budget"], repeat=condition["repeat"],
                 annotation_scope=audit["image_annotations"]["Oracle_scope"], images=N, **score,
                 oracle_diagnosable_images=int(diagnosable.sum()),
                 oracle_undiagnosable_images=int((~diagnosable).sum()),
                 actually_intervened_images=int((counts > 0).sum()),
                 native_errors_on_diagnosable=int((~good0 & diagnosable).sum()),
                 native_correct_on_diagnosable=int((good0 & diagnosable).sum()),
                 native_accuracy_on_diagnosable_pct=pct(int((good0 & diagnosable).sum()), int(diagnosable.sum())),
                 condition_accuracy_on_diagnosable_pct=pct(int((good & diagnosable).sum()), int(diagnosable.sum())),
                 delta_accuracy_on_diagnosable_pp=pct(int((good & diagnosable).sum() - (good0 & diagnosable).sum()),
                                                    int(diagnosable.sum())),
                 correction_rate_on_diagnosable_pct=pct(int((corrected & diagnosable).sum()),
                                                       int((~good0 & diagnosable).sum())),
                 damage_rate_on_diagnosable_pct=pct(int((damaged & diagnosable).sum()),
                                                   int((good0 & diagnosable).sum())),
                 **{f"delta_{metric.removesuffix('_pct')}_pp": score[metric] - base_metrics[metric]
                    for metric in base_metrics},
                 native_correct=int(good0.sum()), condition_correct=int(good.sum()),
                 native_errors=int((~good0).sum()), corrected_errors=int(corrected.sum()),
                 introduced_errors=int(damaged.sum()), net_corrected=int(corrected.sum() - damaged.sum()),
                 prediction_changed=int((current["pred"] != base["pred"]).sum()),
                 correction_rate_pct=pct(int(corrected.sum()), int((~good0).sum())),
                 damage_rate_pct=pct(int(damaged.sum()), int(good0.sum())),
                 mean_replaced_concepts=float(counts.mean()), min_replaced_concepts=int(counts.min()),
                 max_replaced_concepts=int(counts.max()), mean_native_true_best_margin=float(base["margin"].mean()),
                 mean_condition_true_best_margin=float(current["margin"].mean()),
                 mean_delta_true_best_margin=float(delta_margin.mean()),
                 mcnemar_exact_p=None, mcnemar_bonferroni_two_models_p=None)
        if key == "B_all_valid_image_Oracle":
            m["mcnemar_exact_p"] = exact_mcnemar(int(corrected.sum()), int(damaged.sum()))
            m["mcnemar_bonferroni_two_models_p"] = min(1., 2 * m["mcnemar_exact_p"])
        metric_rows.append(m)
        category = categories(good0, good, concept_errors, current["replaced_errors"],
                              current["remaining_errors"], valid_count, key == "A_native")
        if key == "B_all_valid_image_Oracle":
            full_categories = {value: category.count(value) for value in sorted(set(category))}

        def image_rows():
            for i, row in enumerate(rows):
                yield dict(
                    model=name, condition=key, budget=condition["budget"], repeat=condition["repeat"],
                    val_index=i, image_id=row["image_id"], image_path=row["relative"], class_id=int(labels[i]),
                    native_prediction=int(base["pred"][i]), condition_prediction=int(current["pred"][i]),
                    native_correct=int(good0[i]), condition_correct=int(good[i]),
                    corrected_error=int(corrected[i]), introduced_error=int(damaged[i]),
                    prediction_changed=int(current["pred"][i] != base["pred"][i]),
                    valid_concepts=int(valid_count[i]), excluded_concepts=int(CONCEPTS - valid_count[i]),
                    oracle_diagnosable=int(diagnosable[i]),
                    native_concept_error_count=int(concept_errors[i]) if diagnosable[i] else None,
                    native_concept_error_rate=finite_or_none(rates[i]),
                    replaced_concepts=int(counts[i]),
                    replaced_native_concept_errors=int(current["replaced_errors"][i]) if diagnosable[i] else None,
                    remaining_valid_concept_errors=int(current["remaining_errors"][i]) if diagnosable[i] else None,
                    native_probability_MAE_on_valid=finite_or_none(base["mae"][i]),
                    condition_probability_MAE_on_valid=finite_or_none(current["mae"][i]),
                    native_true_best_margin=float(base["margin"][i]),
                    condition_true_best_margin=float(current["margin"][i]),
                    delta_true_best_margin=float(delta_margin[i]),
                    native_strongest_rival=int(base["rival"][i]), condition_strongest_rival=int(current["rival"][i]),
                    condition_true_vs_native_rival_margin=float(current["fixed_margin"][i]),
                    delta_fixed_rival_margin=float(current["fixed_margin"][i] - base["fixed_margin"][i]),
                    native_true_logit=float(base["true_logit"][i]), condition_true_logit=float(current["true_logit"][i]),
                    sample_category=category[i], native_replay_max_abs_error=float(result["replay_errors"][i]),
                    replaced_model_slots=";".join(map(str, np.flatnonzero(masks[key][i]))))
        append_rows("oracle_image_predictions.csv", image_rows())

        def class_rows():
            for c in range(CLASSES):
                subset = labels == c
                support = int(subset.sum())
                rivals = target_bases.get(c)
                yield dict(
                    model=name, condition=key, budget=condition["budget"], repeat=condition["repeat"],
                    class_id=c, official_class_id=c + 1, class_name=names[c], support=support,
                    oracle_diagnosable_images=int((subset & diagnosable).sum()),
                    oracle_undiagnosable_images=int((subset & ~diagnosable).sum()),
                    native_correct=int(good0[subset].sum()), condition_correct=int(good[subset].sum()),
                    native_accuracy_pct=pct(int(good0[subset].sum()), support),
                    condition_accuracy_pct=pct(int(good[subset].sum()), support),
                    delta_accuracy_pp=100. * float(good[subset].mean() - good0[subset].mean()),
                    corrected_errors=int(corrected[subset].sum()), introduced_errors=int(damaged[subset].sum()),
                    net_corrected=int(corrected[subset].sum() - damaged[subset].sum()),
                    mean_valid_concepts=float(valid_count[subset].mean()),
                    mean_native_true_best_margin=float(base["margin"][subset].mean()),
                    mean_condition_true_best_margin=float(current["margin"][subset].mean()),
                    original_DCGFS_role=";".join(sorted(role.get(c, set()))),
                    original_pair_ids=";".join(map(str, sorted(set(pair_ids.get(c, []))))),
                    native_pred_as_original_base=(int(np.isin(base["pred"][subset], list(rivals)).sum())
                                                  if rivals else None),
                    condition_pred_as_original_base=(int(np.isin(current["pred"][subset], list(rivals)).sum())
                                                     if rivals else None))
        append_rows("oracle_class_metrics.csv", class_rows())

        def error_rows():
            strata = [("annotation_eligibility", "no_valid_concept_annotations_native_only", ~diagnosable)]
            strata += [("exact_native_error_count", str(k), diagnosable & (concept_errors == k))
                       for k in sorted(set(concept_errors[diagnosable].tolist()) | {0})]
            intervals = [(-1., 0., "0"), (0., .05, "(0,.05]"), (.05, .10, "(.05,.10]"),
                         (.10, .20, "(.10,.20]"), (.20, .40, "(.20,.40]"), (.40, 1., "(.40,1]")]
            strata += [("native_error_rate_on_valid", text, diagnosable & (rates > lo) & (rates <= hi))
                       for lo, hi, text in intervals]
            for stratum_type, text, subset in strata:
                total = int(subset.sum())
                concept_subset = subset & diagnosable
                errors0, correct0 = int((~good0 & subset).sum()), int((good0 & subset).sum())
                repairs, new_errors = int((corrected & subset).sum()), int((damaged & subset).sum())
                yield dict(model=name, condition=key, budget=condition["budget"], repeat=condition["repeat"],
                           stratum_type=stratum_type, stratum=text, images=total, native_errors=errors0,
                           oracle_diagnosable_images=int(concept_subset.sum()),
                           corrected_errors=repairs, still_wrong=int((~good0 & ~good & subset).sum()),
                           native_correct=correct0, introduced_errors=new_errors, net_corrected=repairs - new_errors,
                           correction_rate_pct=pct(repairs, errors0), damage_rate_pct=pct(new_errors, correct0),
                           mean_valid_concepts=float(valid_count[subset].mean()) if total else None,
                           mean_native_concept_errors=float(concept_errors[concept_subset].mean()) if concept_subset.any() else None,
                           mean_native_concept_error_rate=float(rates[concept_subset].mean()) if concept_subset.any() else None,
                           mean_delta_true_best_margin=float(delta_margin[subset].mean()) if total else None)
        append_rows("oracle_concept_error_analysis.csv", error_rows())
    append_rows("oracle_metrics.csv", metric_rows)
    audit["models"][name]["full_Oracle_categories"] = full_categories
    audit["models"][name]["primary_metrics"] = [m for m in metric_rows if m["condition"] in {
        "A_native", "B_all_valid_image_Oracle"}]
    audit["models"][name]["prediction_transition_counts_B_vs_A"] = {
        "correct_to_correct": int((good0 & (values["B_all_valid_image_Oracle"]["pred"] == labels)).sum()),
        "wrong_to_correct": int((~good0 & (values["B_all_valid_image_Oracle"]["pred"] == labels)).sum()),
        "correct_to_wrong": int((good0 & (values["B_all_valid_image_Oracle"]["pred"] != labels)).sum()),
        "wrong_to_wrong_changed_class": int((~good0 & (values["B_all_valid_image_Oracle"]["pred"] != labels)
                                            & (base["pred"] != values["B_all_valid_image_Oracle"]["pred"])).sum()),
        "wrong_to_wrong_same_class": int((~good0 & (values["B_all_valid_image_Oracle"]["pred"] != labels)
                                         & (base["pred"] == values["B_all_valid_image_Oracle"]["pred"])).sum()),
    }
    return metric_rows



def write_summary(audit, results, metrics, labels, names, pairs):
    lines = ["# Native concept Oracle diagnostic", "",
             f"运行状态：**{audit['status']}**。数值仅来自用户本次运行；未完成模型不填结果。", "",
             "固定协议：原VAL1198 / 全200类；无训练、无TEST、无优化器、无随机训练干预。"
             "A为普通native forward，B为所有有效逐图标注维度，C为固定随机掩码。",
             "Oracle是离线概念干预结果，不能作为正常模型性能或D-CGFS合成机制有效的证据。", ""]
    for error in audit.get("errors", []):
        lines.append(f"- 停止项：{error['stage']} / {error['code']} / {error['message']}")
    if audit.get("errors"):
        lines.append("")
    annotation = audit.get("image_annotations", {})
    lines += [
        f"逐图标注门禁：{annotation.get('status', '未完成')}。"
        f"来源：{annotation.get('source', '尚未读取')}。"
        f"有效维度并集 {annotation.get('valid_dimensions_union', 'N/A')}/112；"
        f"逐图有效维度 min/mean/max = {annotation.get('valid_count_min', 'N/A')}/"
        f"{shown(annotation.get('valid_count_mean'))}/{annotation.get('valid_count_max', 'N/A')}。",
        f"可诊断图片 {annotation.get('diagnosable_images', 'N/A')} 张；"
        f"无有效标注、停止概念诊断的图片 {annotation.get('undiagnosable_images', 'N/A')} 张。"
        "主指标仍使用原1198张；无标注图片保留原生预测，不视作Oracle修复失败或概念已正确。",
        "仅使用certainty3/4且高置信标注不冲突的二值标签；不可见、猜测和冲突维度不替换。"
        "若非所有图片均112维有效，B仅为all-valid Oracle，不能称完整112维真值上界。",
        "模型训练的class_attr_data_10属性是类级监督；本诊断的原始MTurk属性是图片级报告。"
        "两者的监督定义不同。MTurk标签并非无噪声，也没有CenterCrop(299)后逐部件可见性的独立标注；"
        "本实验只能解释为符合预设可靠性规则的原图标注干预。",
        "原始标注缺失、覆盖不足、维度顺序不能核实时停止；不使用类级属性补齐。", ""]
    for name in ("C0", "F0"):
        entry = audit["models"][name]
        lines += [f"## {name}", "", f"状态：{entry['status']}。",
                  f"Checkpoint：{entry['checkpoint']}。",
                  f"SHA256：{entry.get('actual_sha256', '未加载；尚未核验')}。", ""]
        if name not in metrics:
            lines += ["尚无本次可报告数值。", ""]
            continue
        rows = metrics[name]
        a = next(r for r in rows if r["condition"] == "A_native")
        b = next(r for r in rows if r["condition"] == "B_all_valid_image_Oracle")
        lines += [
            "| 条件 | Overall % | Macro-F1 % | Balanced % | Worst % |",
            "|---|---:|---:|---:|---:|",
            f"| A native | {shown(a['Overall_pct'])} | {shown(a['Macro_F1_pct'])} | "
            f"{shown(a['Balanced_pct'])} | {shown(a['Worst_pct'])} |",
            f"| B all-valid Oracle | {shown(b['Overall_pct'])} | {shown(b['Macro_F1_pct'])} | "
            f"{shown(b['Balanced_pct'])} | {shown(b['Worst_pct'])} |",
            f"| B−A绝对百分点 | {shown(b['delta_Overall_pp'])} | {shown(b['delta_Macro_F1_pp'])} | "
            f"{shown(b['delta_Balanced_pp'])} | {shown(b['delta_Worst_pp'])} |", "",
            f"原始错误 {b['native_errors']} 张；纠正 {b['corrected_errors']} 张，"
            f"原本正确改错 {b['introduced_errors']} 张，净纠错 {b['net_corrected']} 张；"
            f"纠错率 {shown(b['correction_rate_pct'])}%（分母原始错误），"
            f"改错率 {shown(b['damage_rate_pct'])}%（分母原始正确）。"
            f"预测类别发生变化 {b['prediction_changed']} 张。",
            f"仅在具有有效标注的 {b['oracle_diagnosable_images']} 张图上："
            f"任务准确率 {shown(b['native_accuracy_on_diagnosable_pct'])}% → "
            f"{shown(b['condition_accuracy_on_diagnosable_pct'])}%，"
            f"变化 {shown(b['delta_accuracy_on_diagnosable_pp'])} 个百分点；"
            f"纠错率 {shown(b['correction_rate_on_diagnosable_pct'])}%，"
            f"改错率 {shown(b['damage_rate_on_diagnosable_pct'])}%。"
            "这是标注可用子集的描述统计，不替代1198张主结果，也不声称该子集覆盖200类。",
            f"真实类对当前最强非真实类的平均margin："
            f"{shown(b['mean_native_true_best_margin'])} → {shown(b['mean_condition_true_best_margin'])}，"
            f"变化 {shown(b['mean_delta_true_best_margin'])}。",
            f"双侧exact McNemar p={b['mcnemar_exact_p']:.6g}；"
            f"固定两模型Bonferroni p={b['mcnemar_bonferroni_two_models_p']:.6g}。", ""]
        significant = b["net_corrected"] > 0 and b["mcnemar_bonferroni_two_models_p"] < .05
        reference_matches = entry["historical_native_reference_check"]["native_correct_count_matches"]
        if not reference_matches:
            lines += ["历史native正确张数尚未复现。以上为本次固定计算的描述性数值；"
                      "先核查来源、环境和预处理差异，暂停概念瓶颈归因，不根据VAL调规则追赶历史结果。", ""]
        elif significant:
            lines += ["该固定有效标注干预条件检测到有统计证据的净纠错。"
                      "效应大小以上述百分点和纠错/改错张数为准；只支持本模型的概念概率可修复性，"
                      "不能证明特定判别概念、合成机制或新训练方法有效。", ""]
        else:
            lines += ["该固定Oracle条件未获得经预设配对检验支持的正向净纠错。"
                      "不得宣称缺失判别概念已被证明是主要瓶颈。"
                      "部分有效标注及监督定义差异也限制了反向归因。", ""]
        lines += ["B的逐图类别（仅在有效标注维度定义threshold概念正确性）：", "",
                  "| 类别 | 图片数 |", "|---|---:|"]
        for category, count in entry["full_Oracle_categories"].items():
            lines.append(f"| {category} | {count} |")
        lines += ["", "threshold正确指p>=0.5与有效二值标注一致，并不表示概率等于0/1。"
                  "无threshold错误也可能因概率校准改变而纠错；未标注或被排除维度不能判为正确。"
                  "无有效标注图片单列不可诊断；其概念错误数/率和MAE为空，不填0，不进入概念错误关系分层。", "",
                  "C固定随机掩码：10次掩码的均值±标准差，各次结果完整保留在CSV；"
                  "没有选择最佳掩码，掩码重复不是独立训练种子。", "",
                  "| 预算 | 实际替换维度均值 | ΔOverall pp | ΔMacro-F1 pp | ΔBalanced pp | ΔWorst pp |",
                  "|---|---:|---:|---:|---:|---:|"]
        for budget in BUDGETS:
            chosen = [m for m in rows if m["budget"] == budget]
            fields = []
            for field in ("delta_Overall_pp", "delta_Macro_F1_pp", "delta_Balanced_pp", "delta_Worst_pp"):
                array = np.asarray([m[field] for m in chosen])
                fields.append(f"{array.mean():.4f}±{array.std(ddof=1):.4f}")
            lines.append(f"| {budget} | {np.mean([m['mean_replaced_concepts'] for m in chosen]):.2f} | "
                         + " | ".join(fields) + " |")
        lines += ["", "原始五对Target/Base事后结果（官方类别ID从1开始；不参与干预选择）：", "",
                  "| pair | 角色/官方ID | 类名 | n | A准确率% | B准确率% | 纠正 | 改错 |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        if pairs:
            p0 = results[name]["conditions"]["A_native"]["pred"]
            p1 = results[name]["conditions"]["B_all_valid_image_Oracle"]["pred"]
            for pair in pairs:
                for key, role in (("target", "Target"), ("base", "Base")):
                    c = pair[key]
                    subset = labels == c
                    good0, good1 = p0[subset] == c, p1[subset] == c
                    lines.append(f"| {pair['pair_id']} | {role}/{c + 1} | {names[c]} | {int(subset.sum())} | "
                                 f"{100. * good0.mean():.4f} | {100. * good1.mean():.4f} | "
                                 f"{int((~good0 & good1).sum())} | {int((good0 & ~good1).sum())} |")
            lines += ["", "共享Base不能重复计作独立类别。Target→对应Base张数见class CSV，"
                      "配对预测变化见image CSV。", ""]
        else:
            lines += ["", "原始pair身份未通过核对，停止该事后分析，没有替换成其他版本。", ""]
        historical = entry.get("historical_native_reference_check", {})
        if historical and not historical["native_correct_count_matches"]:
            lines += [f"历史native复现警示：本次正确张数 {a['native_correct']} 与历史 "
                      f"{historical['historical_correct_images']} 不一致。"
                      "没有改预处理、权重或规则以追赶历史结果；解释Oracle前需核查此差异。", ""]
    lines += ["## 回传文件与读法", "",
              "- oracle_metrics.csv：全部条件四指标、百分点变化、纠错、改错、margin、B配对检验。",
              "- oracle_image_predictions.csv：逐图配对预测、有效/替换维度、概念错误、动态和固定竞争类margin、样本类别。",
              "- oracle_class_metrics.csv：全部200类及原始Target/Base角色；CSV class_id从0开始。",
              "- oracle_concept_error_analysis.csv：按原始概念错误数/固定错误率分层的纠错关系，不作因果归因。",
              "- oracle_protocol_audit.json：源文件/权重SHA、严格加载、标注来源和112维掩码、固定排列、原生重算和BN不变核对、停止原因。", "",
              "Balanced为200类平均召回，Worst为200类最小召回；Macro-F1覆盖全部200类。"
              "动态margin重新寻找最强非真实类，固定margin始终对原始最强竞争类。"
              "纠错关系是同一VAL上的描述性关联，不能用于概念选择或构建后续方法。"
              "保留原始1198张；历史TRAIN/VAL内容重复的限制仍然存在，没有借此读取TRAIN。"]
    (OUT / "ORACLE_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def record_error(audit, stage, error):
    audit.setdefault("errors", []).append({
        "stage": stage, "code": error.code if isinstance(error, Stop) else type(error).__name__,
        "message": str(error), "traceback": traceback.format_exc(),
    })



def main():
    global np, torch, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0", help="Explicit device; no automatic CPU fallback")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=OUT,
                        help="New absent directory under diagnostic_results; default is the requested path")
    args = parser.parse_args()
    require(args.batch_size > 0, "ARGUMENT", "Batch size must be positive")
    OUT = args.output_dir.expanduser().resolve()
    require(OUT.is_relative_to((ROOT / "diagnostic_results").resolve())
            and OUT != (ROOT / "diagnostic_results").resolve(),
            "OUTPUT_LOCATION", "Output must be an isolated subdirectory of diagnostic_results")
    try:
        OUT.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"REFUSE_OVERWRITE: {OUT}\nKeep prior results; choose a new --output-dir for another run.", file=sys.stderr)
        return 2
    for filename, fields in SCHEMAS.items():
        with (OUT / filename).open("x", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=fields).writeheader()
    runtime = OUT / "_runtime"
    runtime.mkdir()
    for variable, child in (("MPLCONFIGDIR", "matplotlib"), ("XDG_CACHE_HOME", "cache"),
                            ("TORCH_HOME", "torch"), ("TMPDIR", "tmp")):
        directory = runtime / child
        directory.mkdir()
        os.environ[variable] = str(directory)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    sys.path.insert(1, str(ROOT / "cem"))
    guard = AccessGuard()
    audit = {
        "protocol": "dcgfs-native-image-annotation-Oracle-seed0-fixed-v2-coverage",
        "coverage_amendment": {
            "reason": "v1 stopped globally when an image had zero valid slots; stop concept diagnosis for that image only",
            "confidence_rule_changed": False, "class_attribute_fallback": False,
            "images_removed_from_original1198": False, "model_predictions_used_for_amendment": False,
            "zero_valid_concept_error_statistics": "unobserved/blank, never zero errors",
        },
        "status": "PREPARING", "requested_device": args.device, "batch_size": args.batch_size,
        "output_directory": str(OUT), "assistant_executed_model_or_experiment": False,
        "execution": "This file runs only when the project owner executes the supplied command.",
        "models": {name: {"status": "NOT_ATTEMPTED", "checkpoint": str(path.relative_to(ROOT)),
                           "expected_sha256": C0_SHA if name == "C0" else F0_SHA}
                   for name, path in CHECKPOINTS.items()},
        "data_policy": {"split": "original VAL only", "images": N, "classes": CLASSES,
                        "TEST_opened": False, "TRAIN_opened": False,
                        "shared_official_metadata": "Filter image ID to VAL before interpreting annotation/label values",
                        "class_attribute_Oracle": False},
        "inference": {"native_path": "flatten[p*e_positive+(1-p)*e_negative] -> unchanged c2y_model",
                      "ordinary_forward_GT_arguments": False, "Oracle_recomputes_contexts": False,
                      "preprocessing": "RGB; CenterCrop299; ToTensor; Normalize(mean=.5,std=2) per channel",
                      "concept_error_threshold": "p>=0.5; only annotation-valid dimensions",
                      "annotation_visibility_scope": "original image MTurk reports; no independent crop-level GT",
                      "BN_updates": False, "training_steps": 0, "optimizer_steps": 0,
                      "mixed_precision": False, "TF32": False},
        "runtime_access_guard": guard.events, "errors": [],
    }
    results, metrics, pairs = {}, {}, []
    labels, names = None, {}
    started = time.perf_counter()
    sys.addaudithook(guard.hook)
    save_audit(audit)
    stage = "eligibility_before_model_import"
    fatal = False
    try:
        import numpy as numpy_module
        np = numpy_module
        provenance = verify_sources(audit)
        selected = source_order(audit)
        rows, labels, names, proxy = prepare_val(audit, guard, provenance)
        gt, valid = prepare_image_labels(rows, selected, proxy, audit)
        conditions, masks = make_conditions(valid, audit)
        print(f"ANNOTATION_COVERAGE: all {N} VAL images retained; "
              f"{audit['image_annotations']['diagnosable_images']} eligible for valid-slot Oracle; "
              f"{audit['image_annotations']['undiagnosable_images']} native-only/undiagnosable; "
              "certainty3/4 rule unchanged", flush=True)
        audit["status"] = "LABELS_ELIGIBLE_FIXED_PLAN_SAVED"
        save_audit(audit)

        stage = "model_dependencies_and_device"
        import torch as torch_module
        import torchvision
        import PIL
        torch = torch_module
        torch.manual_seed(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        device = torch.device(args.device)
        require(device.type in {"cpu", "cuda"}, "DEVICE", "Only explicit cpu or cuda devices supported")
        if device.type == "cuda":
            require(torch.cuda.is_available(), "DEVICE", "Requested CUDA unavailable; no automatic fallback")
            index = device.index if device.index is not None else 0
            require(0 <= index < torch.cuda.device_count(), "DEVICE", "Requested CUDA index does not exist")
            device = torch.device("cuda", index)
        audit["environment"] = dict(python=sys.version, platform=sys.platform, numpy=np.__version__,
                                    torch=str(torch.__version__), torchvision=torchvision.__version__,
                                    Pillow=PIL.__version__, device=str(device),
                                    cuda_device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
        for name in ("C0", "F0"):
            stage = name
            if name == "F0" and not CHECKPOINTS[name].is_file():
                audit["models"][name]["status"] = "SKIPPED_REAL_F0_CHECKPOINT_MISSING"
                continue
            try:
                print(f"{name}: checking recorded identity and strict full-state load", flush=True)
                model, state = strict_model(name, device, audit)
                result = evaluate_model(name, model, state, rows, labels, gt, valid,
                                        conditions, masks, device, args.batch_size, audit)
                results[name] = result
                actual_correct = int((result["conditions"]["A_native"]["pred"] == labels).sum())
                audit["models"][name]["historical_native_reference_check"] = {
                    "historical_correct_images": 867 if name == "C0" else 886,
                    "historical_reference_only_not_a_new_result": True,
                    "native_correct_count_matches": actual_correct == (867 if name == "C0" else 886),
                    "current_native_correct_images": actual_correct,
                    "no_VAL_based_adjustment_on_disagreement": True,
                }
                audit["models"][name]["interpretation_requires_native_reference_agreement"] = True
                audit["models"][name]["native_reference_agreement"] = (
                    actual_correct == (867 if name == "C0" else 886))
                del model, state
            except Exception as error:
                audit["models"][name]["status"] = "STOPPED"
                record_error(audit, name, error)
                if name == "C0":
                    break
            save_audit(audit)
        stage = "posthoc_pair_metadata_after_predictions"
        if results:
            pairs = load_posthoc_pairs(audit)
        stage = "publish_completed_models_only"
        for name, result in results.items():
            metrics[name] = publish_model(name, result, rows, labels, names, conditions, masks, pairs, audit)
        if set(results) == {"C0", "F0"}:
            audit["status"] = "COMPLETE_C0_F0"
        elif "C0" in results and audit["models"]["F0"]["status"] == "SKIPPED_REAL_F0_CHECKPOINT_MISSING":
            audit["status"] = "COMPLETE_C0_ONLY_F0_MISSING"
        elif "C0" in results:
            audit["status"] = "PARTIAL_C0_COMPLETE_F0_STOPPED"
        else:
            audit["status"] = "STOPPED_NO_MODEL_RESULTS"
        if results and audit["image_annotations"]["undiagnosable_images"]:
            audit["status"] += "_PARTIAL_ANNOTATIONS"
        if results and not pairs:
            audit["status"] += "_POSTHOC_STOPPED"
            audit["errors"].append({"stage": "posthoc_pairs", "code": "POSTHOC_PAIR_ANALYSIS_STOPPED",
                                    "message": audit["original_pair_posthoc"]["reason"], "traceback": ""})
    except Exception as error:
        fatal = True
        record_error(audit, stage, error)
        audit["status"] = "STOPPED_" + (error.code if isinstance(error, Stop) else type(error).__name__)
        if audit.get("image_annotations", {}).get("status") == "AUDITED_PENDING_COVERAGE_GATE":
            audit["image_annotations"]["status"] = "FAILED_ELIGIBILITY_GATE"
    audit["elapsed_seconds_user_run"] = time.perf_counter() - started
    audit["completed_model_result_names"] = list(metrics)
    write_summary(audit, results, metrics, labels, names, pairs)
    audit["output_sha256_excluding_self"] = {
        filename: sha(OUT / filename) for filename in list(SCHEMAS) + ["ORACLE_SUMMARY.md"]}
    save_audit(audit)
    print(json.dumps({"status": audit["status"], "output_directory": str(OUT),
                      "completed_models": list(metrics),
                      "errors": [{"stage": e["stage"], "code": e["code"], "message": e["message"]}
                                 for e in audit["errors"]]}, ensure_ascii=False, indent=2), flush=True)
    return 2 if fatal or audit["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
