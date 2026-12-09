"""Owner CPU duplicate diagnosis. No split, filtering, relabeling or training gate.

Unlike the production content_groups validator, this diagnostic lists all
conflicting components. It never substitutes for that validator and exits 2
when cross-class duplicates are present, after saving the full report.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import traceback

from .common import (PACKAGE, ROOT, PROTOCOL_PATH, StopError, csv_new, digest,
                     json_new, new_directory, protocol, require, sha, source_snapshot)
from .prepare import image_inventory, metadata

INVENTORY_FIELDS = ("image_id", "class_id", "official_class_id", "class_name",
                    "file_sha256", "pixel_sha256", "width", "height")
MEMBER_FIELDS = ("group_id", "cross_class", "component_images", *INVENTORY_FIELDS)


def duplicate_components(rows):
    """Deterministic diagnostic union of equal byte/pixel hashes, retaining labels."""
    require(rows and len({r["image_id"] for r in rows}) == len(rows), "Empty/duplicate image IDs")
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, row in enumerate(rows):
        require(isinstance(row["class_id"], int) and 0 <= row["class_id"] < 50, "Invalid class ID")
        for field in ("file_sha256", "pixel_sha256"):
            value = row[field]
            require(isinstance(value, str) and len(value) == 64
                    and all(c in "0123456789abcdef" for c in value), "Invalid image digest")
            key = (field, value)
            if key in first:
                parent[root(i)] = root(first[key])
            else:
                first[key] = i
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[root(i)].append(row)
    components = []
    for members in grouped.values():
        members = sorted(members, key=lambda r: r["image_id"])
        class_ids = sorted({r["class_id"] for r in members})
        group_id = digest({field: sorted({r[field] for r in members})
                           for field in ("file_sha256", "pixel_sha256")})
        components.append(dict(group_id=group_id, class_ids=class_ids,
                               cross_class=len(class_ids) > 1, members=members))
    return sorted(components, key=lambda g: (g["class_ids"], g["group_id"]))


def write_diagnosis(out, rows, context):
    """Persist findings only; a conflict is a completed diagnosis with a data STOP."""
    components = duplicate_components(rows)
    duplicates = [g for g in components if len(g["members"]) > 1]
    conflicts = [g for g in duplicates if g["cross_class"]]
    members = [dict(group_id=g["group_id"], cross_class=int(g["cross_class"]),
                    component_images=len(g["members"]), **row)
               for g in duplicates for row in g["members"]]
    summary = dict(
        status="DIAGNOSTIC_COMPLETE_DATA_STOP" if conflicts else "DIAGNOSTIC_COMPLETE_NOT_A_PREPARATION_PASS",
        images_scanned=len(rows), unique_content_components=len(components),
        duplicate_components=len(duplicates), same_class_duplicate_components=len(duplicates) - len(conflicts),
        cross_class_conflict_components=len(conflicts),
        cross_class_conflict_images=sum(len(g["members"]) for g in conflicts),
        context=context, protocol_sha256=sha(PROTOCOL_PATH),
        production_cross_class_policy="STOP_UNCHANGED", formal_training_ready=False,
        image_files_changed=False, images_excluded=0, labels_changed=False,
        TRAIN_VAL_TEST_split_created=False, TRAIN_L_created=False,
        optimizer_updates=0, GPU_used=False, models_loaded=False,
        TEST_images_read_for_hash_only=True, TEST_predictions_generated=False,
        near_duplicates_checked=False, no_automatic_repair=True)
    csv_new(out / "IMAGE_INVENTORY.csv", rows, INVENTORY_FIELDS)
    csv_new(out / "DUPLICATE_MEMBERS.csv", members, MEMBER_FIELDS)
    json_new(out / "CROSS_CLASS_CONFLICTS.json", dict(
        status="DATA_STOP" if conflicts else "NO_CROSS_CLASS_MATCHES_NOT_A_PREPARATION_PASS",
        groups=conflicts, formal_training_ready=False))
    json_new(out / "DUPLICATE_SUMMARY.json", summary)
    json_new(out / "SOURCE_SNAPSHOT.json", source_snapshot())
    files = ("IMAGE_INVENTORY.csv", "DUPLICATE_MEMBERS.csv", "CROSS_CLASS_CONFLICTS.json",
             "DUPLICATE_SUMMARY.json", "SOURCE_SNAPSHOT.json")
    json_new(out / "DIAGNOSTIC_SEAL.json", dict(status="SEALED_DIAGNOSIS_NOT_PREPARATION_PASS",
                 artifacts_sha256={name: sha(out / name) for name in files}, formal_training_ready=False))
    return summary


def scan(data_root, out, failed_run):
    p = protocol()
    require(p["split"]["cross_class_duplicates"] == "STOP", "Production duplicate STOP policy changed")
    data_root, out, failed_run = Path(data_root).resolve(), Path(out).resolve(), Path(failed_run).resolve()
    require(not out.is_relative_to(data_root) and not out.is_relative_to(failed_run),
            "Diagnostic output must be separate from the source dataset and preserved failed run")
    failure = failed_run / "FAILED.json"
    before = sha(failure) if failure.exists() else None
    out = new_directory(out)
    try:
        meta, index, *_ = metadata(data_root)
        rows, pillow = image_inventory(data_root, index)
        require((sha(failure) if failure.exists() else None) == before, "Original failure record changed during diagnosis")
        summary = write_diagnosis(out, rows, dict(
            kind="REAL_CORPUS_OWNER_CPU_DIAGNOSTIC", metadata=meta, pillow_version=pillow,
            preserved_failed_run=str(failed_run), preserved_FAILED_sha256=before))
        require(not (out / "MANIFEST_COMPLETE.json").exists(), "Diagnostic must never create a preparation PASS")
    except BaseException as error:
        json_new(out / "FAILED.json", dict(status="DIAGNOSTIC_FAILED", error=repr(error),
                 traceback=traceback.format_exc(), formal_training_ready=False))
        raise
    print("AWA2_DUPLICATE_DIAGNOSIS_COMPLETE", "cross_class_groups=" + str(summary["cross_class_conflict_components"]),
          "cross_class_images=" + str(summary["cross_class_conflict_images"]),
          "formal_training_ready=False", out, flush=True)
    return 2 if summary["cross_class_conflict_components"] else 0


def self_test():
    """Tiny hash-only fixtures; prove the production STOP remains in force."""
    from tempfile import TemporaryDirectory
    from .common import read_json
    from .prepare import content_groups

    def row(name, cls, file_id, pixels):
        return dict(image_id=name, class_id=cls, official_class_id=cls + 1, class_name=f"class{cls}",
                    file_sha256=digest(file_id), pixel_sha256=digest(pixels), width=1, height=1)

    rows = [row("a.jpg", 0, "byte_a", "pixel_a"), row("b.jpg", 1, "byte_a", "pixel_a"),
            row("c.jpg", 1, "byte_c", "pixel_a"), row("d.jpg", 2, "byte_d", "pixel_d"),
            row("e.jpg", 2, "byte_e", "pixel_d"), row("f.jpg", 3, "byte_f", "pixel_f")]
    groups = duplicate_components(rows)
    require(groups == duplicate_components(list(reversed(rows))), "Diagnostic depends on enumeration order")
    conflicts = [g for g in groups if g["cross_class"]]
    require(len(conflicts) == 1 and len(conflicts[0]["members"]) == 3, "Transitive byte/pixel conflict grouping failed")
    try:
        content_groups(rows)
    except StopError:
        pass
    else:
        raise AssertionError("Production cross-class STOP was bypassed")
    ordinary = rows[3:]
    prod = content_groups(ordinary)
    diag = duplicate_components(ordinary)
    require([(g["group_id"], g["class_id"], g["members"]) for g in prod]
            == [(g["group_id"], g["class_ids"][0], g["members"]) for g in diag],
            "Diagnostic grouping differs from production on unambiguous components")
    with TemporaryDirectory(prefix="awa2_diagnostic_fixture_") as temporary:
        folder = Path(temporary)
        summary = write_diagnosis(folder, rows, dict(kind="SYNTHETIC_HASH_FIXTURE"))
        require(summary["cross_class_conflict_components"] == 1 and summary["cross_class_conflict_images"] == 3,
                "Incorrect diagnostic counts")
        require(not summary["formal_training_ready"] and summary["images_excluded"] == 0
                and not (folder / "MANIFEST_COMPLETE.json").exists(), "Diagnostic authorized training or filtering")
        seal = read_json(folder / "DIAGNOSTIC_SEAL.json")
        require(all(sha(folder / name) == expected for name, expected in seal["artifacts_sha256"].items()),
                "Diagnostic artifact seal mismatch")
    return dict(status="PASS_SYNTHETIC_DIAGNOSTIC_TEST_ONLY", production_conflict_STOP_preserved=True,
                all_conflicts_reported=True, transitive_pixel_and_byte_groups=True,
                order_independent=True, no_preparation_PASS_created=True,
                no_images_excluded=True, no_label_changes=True, real_images_opened=0,
                formal_training_ready=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("scan", "self-test"))
    parser.add_argument("--data-root", type=Path, default=ROOT / protocol()["dataset"]["root"])
    parser.add_argument("--out", type=Path, default=PACKAGE / "diagnostics" / "exact_duplicates_v1")
    parser.add_argument("--failed-run", type=Path, default=PACKAGE / "prepared" / "closedset_v1")
    args = parser.parse_args()
    if args.action == "self-test":
        import json
        print(json.dumps(self_test(), indent=2))
        return 0
    return scan(args.data_root, args.out, args.failed_run)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (StopError, OSError, ValueError) as error:
        raise SystemExit(f"AWA2_DUPLICATE_DIAGNOSIS_STOP: {error}")
