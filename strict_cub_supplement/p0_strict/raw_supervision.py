"""Build strict P0 supervision from raw CUB image-level annotations only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / "data/CUB_200_2011/attributes/image_attribute_labels.txt"
DEFAULT_MANIFEST = ROOT / "c3t/runs/seed0/TRAIN_manifest.csv"
DEFAULT_CONCEPT_ORDER = ROOT / "c3t/runs/seed0/concept_order.json"
DEFAULT_MEMBERS = ROOT / "c3t/runs/seed0/TRAIN_L_attribute_members.csv"
DEFAULT_OUT = ROOT / "strict_cub_supplement/P0/runs/raw_supervision_v6"
INPUT_SHA256 = {
    "manifest": "aa54d65d439f709efdc719b591fbd2eec4ba0205e54596871156c5cc1f5e06bd",
    "concept_order": "cc958839cf3e9c74d83a0995f755786b59dd1499beb05aab0eadb1ee1fd4dd82",
    "members": "35643466623f48ea46629c17fee51310a66102237d37a148d1fefaf2a920413f",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_raw_labeled(path: Path, allowed_images: set[str], raw_attribute_ids: list[int]):
    """Read certainty=4 rows for L members only; all other slots stay masked."""
    needed = set(raw_attribute_ids)
    selected = defaultdict(dict)
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"malformed raw annotation line {line_number}")
            image_id = int(parts[0])
            attribute_id = int(parts[1])
            image_key = str(image_id)
            if image_key not in allowed_images or attribute_id not in needed:
                continue
            if len(parts) != 5:
                raise ValueError(f"malformed authorized raw annotation line {line_number}")
            certainty = int(parts[3])
            if certainty != 4:
                continue
            present = int(parts[2])
            if present not in (0, 1):
                raise ValueError(f"non-binary CUB value at line {line_number}")
            if attribute_id in selected[image_key]:
                raise ValueError(f"duplicate authorized raw label at line {line_number}")
            selected[image_key][attribute_id] = present
    return selected


def prepare(raw_path: Path, manifest_path: Path, order_path: Path, members_path: Path, output: Path):
    import numpy as np

    for name, path in (("manifest", manifest_path), ("concept_order", order_path), ("members", members_path)):
        if sha256(path) != INPUT_SHA256[name]:
            raise RuntimeError(f"STOP: frozen {name} identity/hash mismatch")
    manifest = read_rows(manifest_path)
    with members_path.open(newline="", encoding="utf-8") as stream:
        member_reader = csv.DictReader(stream)
        if "image_id" not in (member_reader.fieldnames or []):
            raise RuntimeError("STOP: membership artifact has no image_id column")
        member_ids = [str(row["image_id"]) for row in member_reader]
    members = set(member_ids)
    order = json.loads(order_path.read_text(encoding="utf-8"))
    if len(manifest) != 4796:
        raise RuntimeError(f"STOP: expected frozen TRAIN4796 manifest, got {len(manifest)}")
    if len(order.get("slots", [])) != 112:
        raise RuntimeError("STOP: concept mapping must contain exactly 112 frozen slots")
    manifest_ids = [str(row["image_id"]) for row in manifest]
    classes = {str(row["image_id"]): int(row["class_id"]) for row in manifest}
    if len(set(manifest_ids)) != len(manifest_ids):
        raise RuntimeError("STOP: duplicate image identity in frozen TRAIN manifest")
    if len(member_ids) != 600 or len(members) != 600 or not members.issubset(classes):
        raise RuntimeError("STOP: authorized membership does not match TRAIN manifest")
    member_counts = defaultdict(int)
    for image_id in members:
        member_counts[classes[image_id]] += 1
    if set(member_counts) != set(range(200)) or any(count != 3 for count in member_counts.values()):
        raise RuntimeError("STOP: authorized L membership is not exactly 3 images per class")

    raw_ids = [int(slot["raw_attribute_id_one_based"]) for slot in order["slots"]]
    if len(set(raw_ids)) != 112 or min(raw_ids) < 1 or max(raw_ids) > 312:
        raise RuntimeError("STOP: concept mapping contains duplicate or out-of-range raw attributes")
    raw = load_raw_labeled(raw_path, members, raw_ids)
    targets = np.full((4796, 112), np.nan, dtype=np.float32)
    valid = np.zeros((4796, 112), dtype=np.bool_)
    manifest_index = {image_id: index for index, image_id in enumerate(manifest_ids)}
    for image_id in members:
        index = manifest_index[image_id]
        values = raw.get(image_id, {})
        for slot, attribute_id in enumerate(raw_ids):
            value = values.get(attribute_id)
            if value is not None:
                targets[index, slot] = float(value)
                valid[index, slot] = True

    states = np.zeros((200, 112), dtype=np.float32)
    reliable = np.zeros((200, 112), dtype=np.bool_)
    for class_id in range(200):
        idx = [manifest_index[image_id] for image_id in members if classes[image_id] == class_id]
        for slot in range(112):
            labels = targets[idx, slot]
            if valid[idx, slot].all() and np.all(labels == labels[0]):
                states[class_id, slot] = labels[0]
                reliable[class_id, slot] = True

    usable = valid & (targets == states[np.asarray([int(row["class_id"]) for row in manifest])])
    reliable_slots = int(reliable.sum())
    class_pair_slots = 0
    class_pairs = set()
    for left in range(200):
        for right in range(200):
            if left == right:
                continue
            common = reliable[left] & reliable[right] & (states[left] != states[right])
            if common.any():
                class_pairs.add((left, right))
                class_pair_slots += int(common.sum())
    effective = np.zeros_like(usable)
    y = np.asarray([int(row["class_id"]) for row in manifest])
    legal = np.asarray([image_id in members for image_id in manifest_ids], dtype=np.bool_)
    for index in range(4796):
        if not legal[index]:
            continue
        own = reliable[y[index]]
        other_exists = np.any(reliable & (states != states[y[index]]), axis=0)
        effective[index] = usable[index] & own & other_exists

    class_coverage = reliable.mean(axis=1)
    summary = {
        "protocol": "p0-strict-raw-cub-v1",
        "raw_attribute_file_sha256": sha256(raw_path),
        "train_manifest_sha256": sha256(manifest_path),
        "concept_order_sha256": sha256(order_path),
        "authorized_membership_sha256": sha256(members_path),
        "images": len(manifest),
        "authorized_L_images": len(members),
        "unauthorized_U_attribute_values_used": 0,
        "certainty": 4,
        "concepts": 112,
        "reliable_class_attribute_slots": reliable_slots,
        "reliable_class_attribute_coverage": reliable_slots / (200 * 112),
        "ordered_class_pairs_with_any_opposite_reliable_attribute": len(class_pairs),
        "ordered_class_pair_coverage": len(class_pairs) / (200 * 199),
        "class_pair_reliable_polarity_slots": class_pair_slots,
        "valid_L_image_attribute_slots": int(valid.sum()),
        "C3T_effective_L_image_attribute_slots": int(effective.sum()),
        "C3T_effective_fraction_of_valid_L_slots": float(effective.sum() / valid.sum()) if valid.any() else 0.0,
        "status": "PASS_COVERAGE" if effective.any() else "STOP_NO_EFFECTIVE_SUPERVISION",
        "historical_class_attr_data_10_read": False,
        "historical_pseudolabel_or_stagea_checkpoint_read": False,
        "validation_or_test_read": False,
        "class_reference_rule": "three authorized same-class L members; all three must have certainty=4 binary labels and agree; otherwise H=0",
    }

    output.mkdir(parents=True, exist_ok=False)
    targets_path = output / "TRAIN_L_raw_targets.npz"
    with targets_path.open("xb") as stream:
        np.savez_compressed(stream, image_ids=np.asarray(manifest_ids), train_labels=y, legal_L=legal,
                            raw_attribute_ids=np.asarray(raw_ids, dtype=np.int64), targets=targets,
                            valid=valid, class_states=states, class_reliable=reliable, effective_c3t=effective)
    with (output / "class_attribute_coverage.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["class_id", "reliable_slots", "reliable_coverage"])
        writer.writeheader()
        for class_id in range(200):
            writer.writerow({"class_id": class_id,
                             "reliable_slots": int(reliable[class_id].sum()),
                             "reliable_coverage": float(class_coverage[class_id])})
    summary["raw_targets_sha256"] = sha256(targets_path)
    summary["class_coverage_csv_sha256"] = sha256(output / "class_attribute_coverage.csv")
    (output / "COVERAGE_AUDIT.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if summary["status"] != "PASS_COVERAGE":
        (output / "STOP.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--concept-order", type=Path, default=DEFAULT_CONCEPT_ORDER)
    parser.add_argument("--members", type=Path, default=DEFAULT_MEMBERS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    result = prepare(args.raw, args.manifest, args.concept_order, args.members, args.output)
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS_COVERAGE":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
