"""Owner CPU preparation: inspect metadata, seal one split, or reverify it.

The build/verify actions decode all source images for duplicate checks. They do
not construct a model, import torch, download anything, or make predictions.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
from pathlib import Path
import struct
import traceback

from .common import (PACKAGE, ROOT, PROTOCOL_PATH, StopError, budget, canonical,
                     csv_new, digest, json_new, new_directory, protocol, read_json,
                     require, resource_path, sha, source_snapshot)

MANIFEST_FIELDS = ("image_id", "class_id", "official_class_id", "class_name", "file_sha256",
                   "pixel_sha256", "width", "height", "group_id", "split", "concept_labeled")
ATTRIBUTE_FIELDS = ("image_id", "class_id", *[f"c{i:02d}" for i in range(85)])
METADATA_FILES = ("classes.txt", "predicates.txt", "predicate-matrix-binary.txt",
                  "predicate-matrix-continuous.txt", "README-attributes.txt", "README-images.txt",
                  "trainclasses.txt", "testclasses.txt")


def indexed_names(path, expected):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        require(len(parts) == 2 and parts[0].isdigit(), f"Invalid indexed name: {path}")
        index, name = int(parts[0]), parts[1].strip()
        require(index == len(rows) + 1 and name and "/" not in name and "\\" not in name
                and name not in (".", ".."), f"Noncanonical index/name: {path}")
        rows.append(name)
    require(len(rows) == expected and len(set(rows)) == expected, f"Wrong dimensions/order: {path}")
    return rows


def metadata(data_root, *, expected_images=37322, verify_identity=True):
    root = Path(data_root).resolve()
    require(root.is_dir(), f"Missing AwA2 directory: {root}")
    for name in METADATA_FILES:
        require((root / name).is_file() and not (root / name).is_symlink(), f"Missing/linked official metadata: {name}")
    source_hashes = {name: sha(root / name) for name in METADATA_FILES}
    if verify_identity:
        require(source_hashes == protocol()["dataset"]["reviewed_local_metadata_sha256"],
                "Reviewed official metadata content changed; no replacement or new threshold allowed")
    classes, concepts = indexed_names(root / "classes.txt", 50), indexed_names(root / "predicates.txt", 85)
    states = []
    for line in (root / "predicate-matrix-binary.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = line.split()
        require(len(row) == 85 and all(v in ("0", "1") for v in row), "Official binary table must contain only 50x85 literal 0/1")
        states.append([int(v) for v in row])
    require(len(states) == 50, "Official binary table must have 50 class rows")
    support = [sum(row[k] for row in states) for k in range(85)]
    require(all(v > 0 for v in support), "Zero positive attribute support: fixed StageA BCE weight policy must STOP")
    images = root / "JPEGImages"
    require(images.is_dir() and not images.is_symlink(), "Missing/linked JPEGImages directory")
    folders = sorted(images.iterdir(), key=lambda p: p.name)
    require(all(p.is_dir() and not p.is_symlink() for p in folders)
            and {p.name for p in folders} == set(classes), "JPEGImages folders must exactly match the 50 official classes")
    index = []
    counts = {}
    for class_id, name in enumerate(classes):
        candidates = sorted((images / name).iterdir(), key=lambda p: p.name)
        require(candidates and all(p.is_file() and not p.is_symlink() and p.suffix.lower() in (".jpg", ".jpeg")
                                   for p in candidates), f"Unexpected file, symlink, or empty class: {name}")
        counts[name] = len(candidates)
        index.extend(dict(image_id=p.relative_to(images).as_posix(), class_id=class_id,
                          official_class_id=class_id + 1, class_name=name) for p in candidates)
    require(len(index) == expected_images, f"Incomplete/unexpected AwA2 corpus: {len(index)} != {expected_images}; do not silently change the expectation")
    report = dict(status="METADATA_ONLY_NOT_DUPLICATE_OR_NATIVE_PASS", dataset_root=str(root),
                  classes=50, concepts=85, listed_images=len(index), per_class_images=counts,
                  official_metadata_sha256=source_hashes,
                  local_reviewed_identity_verified=verify_identity,
                  attribute_source="official_supplied_binary_no_new_threshold",
                  attributes="class_level_proxy_not_image_specific", class_positive_support=support,
                  image_decode_performed=False, image_hashes_verified=False,
                  model_loaded=False, GPU_used=False, predictions_generated=False,
                  formal_training_ready=False)
    return report, index, classes, concepts, states


def image_inventory(data_root, index):
    # Intentionally lazy: metadata-only does not open any image or import Pillow.
    from PIL import Image
    import PIL
    rows = []
    for number, item in enumerate(index, 1):
        path = Path(data_root) / "JPEGImages" / item["image_id"]
        raw = path.read_bytes()
        file_hash = hashlib.sha256(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as image:
            require(image.format == "JPEG", f"Non-JPEG source with JPEG extension: {item['image_id']}")
            image.verify()
        with Image.open(io.BytesIO(raw)) as image:
            require(getattr(image, "n_frames", 1) == 1, f"Unexpected multi-frame image: {item['image_id']}")
            rgb = image.convert("RGB")
            width, height = rgb.size
            require(width > 0 and height > 0, f"Invalid image size: {item['image_id']}")
            pixels = hashlib.sha256(b"AWA2_RGB_NO_EXIF_V1\0" + struct.pack(">QQ", width, height))
            pixels.update(rgb.tobytes())
        rows.append(dict(item, file_sha256=file_hash, pixel_sha256=pixels.hexdigest(), width=width, height=height))
        if number % 500 == 0 or number == len(index):
            print(f"CPU_HASH_AND_DECODE {number}/{len(index)}; no inference", flush=True)
    return rows, PIL.__version__


def content_groups(rows):
    """Union byte/pixel matches; cross-label connected components are fatal."""
    require(rows and len({r["image_id"] for r in rows}) == len(rows), "Duplicate/empty image IDs")
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for field in ("file_sha256", "pixel_sha256"):
            key = (field, row[field])
            require(isinstance(row[field], str) and len(row[field]) == 64
                    and all(c in "0123456789abcdef" for c in row[field]), "Invalid image digest")
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[find(i)].append(row)
    result = []
    for members in grouped.values():
        members = sorted(members, key=lambda r: r["image_id"])
        require(len({r["class_id"] for r in members}) == 1,
                "Cross-class duplicate content STOP: " + ", ".join(r["image_id"] for r in members))
        group_id = digest({field: sorted({r[field] for r in members}) for field in ("file_sha256", "pixel_sha256")})
        result.append(dict(group_id=group_id, class_id=members[0]["class_id"], members=members))
    return sorted(result, key=lambda g: (g["class_id"], g["group_id"]))


def fixed_split(rows, p=None):
    p = protocol() if p is None else p
    settings = p["split"]
    grouped = content_groups(rows)
    by_class = defaultdict(list)
    for group in grouped:
        by_class[group["class_id"]].append(group)
    require(set(by_class) == set(range(50)), "All 50 classes required")
    output = []
    for class_id in range(50):
        groups = by_class[class_id]
        ordered = sorted(groups, key=lambda g: (digest(["split", settings["seed"], class_id, g["group_id"]]), g["group_id"]))
        ntrain, nval = len(groups) * 4 // 5, len(groups) // 10
        require(ntrain >= 3 and nval > 0 and len(groups) - ntrain - nval > 0,
                f"Too few distinct content groups in class {class_id}")
        train = ordered[:ntrain]
        labeled_groups = sorted(train, key=lambda g: (digest(["labeled", settings["labeled_seed"], class_id, g["group_id"]]), g["group_id"]))[:3]
        labeled_ids = {g["members"][0]["image_id"] for g in labeled_groups}
        for j, group in enumerate(ordered):
            split = "TRAIN" if j < ntrain else "VAL" if j < ntrain + nval else "TEST"
            for row in group["members"]:
                output.append(dict(row, group_id=group["group_id"], split=split,
                                   concept_labeled=int(row["image_id"] in labeled_ids)))
    output.sort(key=lambda r: r["image_id"])
    validate_manifest_rows(output)
    return output, grouped


def validate_manifest_rows(rows):
    require(len({r["image_id"] for r in rows}) == len(rows), "Image ID overlap")
    counts = Counter((int(r["class_id"]), r["split"]) for r in rows)
    require(all(counts[c, split] > 0 for c in range(50) for split in ("TRAIN", "VAL", "TEST")), "Closed-set class support missing")
    labeled = [r for r in rows if int(r["concept_labeled"])]
    require(len(labeled) == 150 and Counter(int(r["class_id"]) for r in labeled) == Counter({i: 3 for i in range(50)})
            and all(r["split"] == "TRAIN" for r in labeled)
            and len({r["group_id"] for r in labeled}) == 150, "L150 permissions or distinct-group coverage incorrect")
    seen = {key: {} for key in ("file_sha256", "pixel_sha256", "group_id")}
    for row in rows:
        require(row["split"] in ("TRAIN", "VAL", "TEST") and int(row["concept_labeled"]) in (0, 1), "Invalid manifest flags")
        for key, values in seen.items():
            value = (row["split"], int(row["class_id"]))
            require(row[key] not in values or values[row[key]] == value, f"Cross-split/class hash overlap: {key} {row['image_id']}")
            values[row[key]] = value
    return dict(status="PASS_ID_EXACT_BYTE_AND_PIXEL_DISJOINT", images=len(rows),
                counts=dict(Counter(r["split"] for r in rows)), labeled=150,
                per_class=[dict(class_id=i, **{s: counts[i, s] for s in ("TRAIN", "VAL", "TEST")}) for i in range(50)],
                near_duplicates_excluded=False)


def labeled_attributes(rows, states):
    # The only label export. No U / VAL / TEST target arrays are written.
    return [dict(image_id=r["image_id"], class_id=r["class_id"],
                 **{f"c{k:02d}": states[r["class_id"]][k] for k in range(85)})
            for r in rows if r["concept_labeled"]]


def resource_audit(p=None):
    p = protocol() if p is None else p
    result = {}
    for name, spec in p["resources"].items():
        if not isinstance(spec, dict):
            continue
        path = resource_path(spec["path"])
        require(path.is_file(), f"Missing required resource {name}: {path}; no automatic download")
        actual = sha(path)
        require(actual == spec["sha256"], f"Changed pretrained resource: {name}")
        result[name] = dict(path=str(path), sha256=actual, bytes=path.stat().st_size,
                            verification="SHA256_only_no_tensor_loading_or_inference")
    spec = p["resources"]["dinov2_vitb14"]
    identity_path = resource_path(spec["identity"])
    require(sha(identity_path) == spec["identity_sha256"], "DINO identity file changed")
    identity = read_json(identity_path)
    require(identity["commit"] == spec["commit"] and identity["weights_sha256"] == spec["sha256"], "DINO identity mismatch")
    repo = resource_path(spec["repo"]).resolve()
    sources = identity["source_sha256"]
    require(sources, "DINO official source registry empty")
    for name, expected in sources.items():
        path = (repo / name).resolve()
        require(path.is_relative_to(repo) and sha(path) == expected, f"DINO source changed: {name}")
    result["dinov2_vitb14"].update(identity_sha256=sha(identity_path), commit=spec["commit"],
                                   verified_official_source_files=len(sources))
    return dict(status="PASS_FILE_IDENTITIES_ONLY", resources=result, no_downloads=True,
                GPU_used=False, weights_loaded=False, pretraining_overlap_excluded=False)


def assemble(root, *, fixture_images=None, check_resources=True):
    """fixture_images is an internal CPU-test seam, never exposed by the CLI."""
    p = protocol()
    meta, index, classes, concepts, states = metadata(root, expected_images=fixture_images or p["dataset"]["expected_images"],
                                                    verify_identity=fixture_images is None)
    resources = resource_audit(p) if check_resources else dict(status="NOT_CHECKED_FIXTURE_ONLY")
    inventory, pillow = image_inventory(root, index)
    rows, groups = fixed_split(inventory, p)
    audit = validate_manifest_rows(rows)
    data = {s + ".csv": (MANIFEST_FIELDS, [r for r in rows if r["split"] == s]) for s in ("TRAIN", "VAL", "TEST")}
    data["TRAIN_L_concepts.csv"] = (ATTRIBUTE_FIELDS, labeled_attributes(rows, states))
    duplicate = [dict(group_id=g["group_id"], class_id=g["class_id"], image_ids=[r["image_id"] for r in g["members"]])
                 for g in groups if len(g["members"]) > 1]
    records = dict(
        **{"METADATA.json": meta, "class_order.json": classes, "concept_order.json": concepts,
           "duplicates.json": dict(exact_content_groups=duplicate, duplicate_groups=len(duplicate),
                                   byte_and_decoded_pixel_checks=True, near_duplicates_checked=False),
           "BUDGET.json": budget(audit["counts"]["TRAIN"], p),
           "DATA_AUDIT.json": dict(audit, protocol=p["protocol"], protocol_sha256=sha(PROTOCOL_PATH),
                                   pillow_version=pillow, hash_algorithm="SHA256_RGB_no_EXIF_v1",
                                   TEST_images_read_for_hash_only=True, TEST_predictions_generated=False,
                                   concept_labels_exported_for_TRAIN_L_only=True,
                                   actual_TRAIN_L_fraction=150 / audit["counts"]["TRAIN"],
                                   fixture_only=fixture_images is not None, formal_training_ready=False),
           "RESOURCES.json": resources,
           "SOURCE_SNAPSHOT.json": source_snapshot()})
    return data, records


def csv_bytes(fields, rows):
    import csv
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def build(root, out, *, fixture_images=None, check_resources=True):
    out = new_directory(out)
    try:
        data, records = assemble(root, fixture_images=fixture_images, check_resources=check_resources)
        for name, (fields, rows) in data.items():
            csv_new(out / name, rows, fields)
        for name, value in records.items():
            json_new(out / name, value)
        files = {name: sha(out / name) for name in sorted([*data, *records])}
        json_new(out / "MANIFEST_COMPLETE.json", dict(status="PASS_DATA_PREPARATION_ONLY", artifacts_sha256=files,
                 fixture_only=fixture_images is not None, protocol_sha256=sha(PROTOCOL_PATH),
                 formal_training_ready=False, optimizer_updates=0, GPU_used=False))
    except BaseException as error:
        json_new(out / "FAILED.json", dict(status="FAIL_STOPPED", error=repr(error),
                 traceback=traceback.format_exc(), no_automatic_repair=True, formal_training_ready=False))
        raise
    print("AWA2_MANIFEST_PREPARATION_PASS; formal_training_ready=False", out, flush=True)
    return records["DATA_AUDIT.json"]


def verify(root, out, *, fixture_images=None, check_resources=True):
    out = Path(out)
    require(not (out / "FAILED.json").exists(), "Failed preparation directory cannot be used")
    seal = read_json(out / "MANIFEST_COMPLETE.json")
    require(seal["status"] == "PASS_DATA_PREPARATION_ONLY" and seal["fixture_only"] == (fixture_images is not None)
            and seal["protocol_sha256"] == sha(PROTOCOL_PATH), "Wrong/changed protocol or fixture seal")
    for name, expected in seal["artifacts_sha256"].items():
        require((out / name).resolve().is_relative_to(out.resolve()) and sha(out / name) == expected,
                f"Sealed preparation artifact changed: {name}")
    data, records = assemble(root, fixture_images=fixture_images, check_resources=check_resources)
    require(set(seal["artifacts_sha256"]) == set(data) | set(records), "Incomplete/unexpected preparation artifact registry")
    for name, (fields, rows) in data.items():
        require((out / name).read_bytes() == csv_bytes(fields, rows), f"Corpus/split/labels changed: {name}")
    for name, value in records.items():
        require(read_json(out / name) == value, f"Source/metadata/resource identity changed: {name}")
    print("AWA2_MANIFEST_REVERIFIED; formal_training_ready=False", out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("metadata", "build", "verify"))
    parser.add_argument("--data-root", type=Path, default=ROOT / protocol()["dataset"]["root"])
    parser.add_argument("--out", type=Path, default=PACKAGE / "prepared" / "closedset_v1")
    args = parser.parse_args()
    if args.action == "metadata":
        import json
        report, *_ = metadata(args.data_root)
        print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    elif args.action == "build":
        build(args.data_root, args.out)
    else:
        verify(args.data_root, args.out)


if __name__ == "__main__":
    try:
        main()
    except (StopError, OSError, ValueError) as error:
        raise SystemExit(f"AWA2_PREPARATION_STOP: {error}")
