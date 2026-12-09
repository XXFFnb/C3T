"""Approved v2 data preparation; preserve original images and the failed v1 run.

plan: construct an immutable manifest from the owner's sealed diagnostic hashes.
      This NEVER produces MANIFEST_COMPLETE.json or a data PASS.
verify: owner-only full raw-image hash/decode and resource-file identity check;
        creates a separate data-only receipt after comparison to the fixed plan.
build: owner full scan plus plan and data receipt, for a fresh output directory.

No action loads a visual model, runs inference, uses CUDA or downloads data.
"""
import argparse
from collections import Counter
from pathlib import Path
import traceback

from .common import (PACKAGE, ROOT, PROTOCOL_PATH, StopError, budget, csv_new, csv_rows,
                     json_new, new_directory, protocol, read_json, require, sha, source_snapshot)
from .diagnose import INVENTORY_FIELDS, duplicate_components
from .prepare import (ATTRIBUTE_FIELDS, MANIFEST_FIELDS, content_groups, csv_bytes,
                      fixed_split, image_inventory, labeled_attributes, metadata,
                      resource_audit, validate_manifest_rows)

V2_PATH = PACKAGE / "protocol_v2.json"
APPROVAL_PATH = PACKAGE / "APPROVAL_V2.json"
V2_NAME = "awa2-closedset-contentgroup-l150-conflict-excluded-v2"
V2_SHA = "fe83b704b61f4dfa36eb7acfa6ae2382d33cfd8b9d19a2b90f2fd3112a2df006"
DIAGNOSTIC = PACKAGE / "diagnostics" / "exact_duplicates_v1"
PROPOSAL = PACKAGE / "proposals" / "conflict_exclusion_v2"
PRESERVED_FAILURE = PACKAGE / "prepared" / "closedset_v1" / "FAILED.json"
FAILURE_SHA = "307f509aab1a89c76bb1c676b84374072c0b6d54f14d215d24526706c08f823c"
INTEGER_FIELDS = ("class_id", "official_class_id", "width", "height")
PLAN_FILES = ("TRAIN.csv", "VAL.csv", "TEST.csv", "TRAIN_L_concepts.csv", "EXCLUDED_IMAGES.csv",
              "RAW_IMAGE_INVENTORY.csv", "METADATA.json", "class_order.json", "concept_order.json",
              "POPULATION_AUDIT.json", "SPLIT_AUDIT.json", "BUDGET.json", "PLAN_AUDIT.json",
              "SOURCE_SNAPSHOT.json")


def approved_protocol():
    require(sha(V2_PATH) == V2_SHA, "Approved v2 protocol changed; STOP, no automatic revision")
    p = read_json(V2_PATH)
    parent = protocol()
    approval = read_json(APPROVAL_PATH)
    require(p["protocol"] == V2_NAME and p["proposal_approved"] is True
            and not p["formal_training_ready"] and not p["codex_gpu_execution_allowed"], "Wrong v2 approval/readiness")
    require(approval["status"] == "USER_APPROVED_FIXED_84_IMAGE_EXCLUSION_AND_INDEPENDENT_V2"
            and approval["protocol_sha256"] == V2_SHA and approval["user_message"] == "继续",
            "Missing explicit v2 authorization record")
    require(sha(PROTOCOL_PATH) == p["parent_protocol_sha256"] == approval["parent_protocol_sha256"],
            "Original v1 protocol changed")
    require(sha(PRESERVED_FAILURE) == FAILURE_SHA, "Original v1 failure must be preserved")
    for key in ("stagea", "finetune", "model", "evaluation", "resources"):
        require(p[key] == parent[key], "Unapproved scientific change: " + key)
    for key, value in parent["dataset"].items():
        require(p["dataset"][key] == value, "Original raw-data/attribute definition changed: " + key)
    expected_split = dict(parent["split"], cross_class_duplicates="STOP_IF_ANY_REMAIN_AFTER_FIXED_PRE_SPLIT_EXCLUSION")
    require(p["split"] == expected_split, "Split/L150 seeds or rules changed")
    require(p["expected_split_counts"] == dict(TRAIN=29773, VAL=3700, TEST=3765), "Unapproved population counts")
    return p


def sealed_artifacts(directory, seal_name, status):
    directory = Path(directory).resolve()
    seal = read_json(directory / seal_name)
    require(seal["status"] == status, "Incorrect sealed evidence status: " + seal_name)
    for name, expected in seal["artifacts_sha256"].items():
        path = (directory / name).resolve()
        require(path.parent == directory and sha(path) == expected, "Sealed evidence changed: " + name)
    return seal


def typed_rows(path):
    rows = csv_rows(path)
    for row in rows:
        for field in INTEGER_FIELDS:
            row[field] = int(row[field])
    return rows


def fixed_evidence(p):
    """Validate immutable historical artifacts, not mutable current documentation."""
    exclusion = p["dataset"]["pre_split_exclusion"]
    require(sha(PROPOSAL / "PROPOSAL_SEAL.json") == p["proposal_seal_sha256"], "Reviewed proposal seal changed")
    sealed_artifacts(PROPOSAL, "PROPOSAL_SEAL.json", "SEALED_UNAPPROVED_PROPOSAL_NOT_A_DATA_PASS")
    require(sha(DIAGNOSTIC / "DIAGNOSTIC_SEAL.json") == exclusion["diagnostic_seal_sha256"], "Owner diagnostic seal changed")
    sealed_artifacts(DIAGNOSTIC, "DIAGNOSTIC_SEAL.json", "SEALED_DIAGNOSIS_NOT_PREPARATION_PASS")
    require(sha(DIAGNOSTIC / "IMAGE_INVENTORY.csv") == exclusion["inventory_sha256"]
            and sha(DIAGNOSTIC / "CROSS_CLASS_CONFLICTS.json") == exclusion["conflict_groups_sha256"],
            "Fixed diagnostic inventory/conflicts changed")
    historical = read_json(DIAGNOSTIC / "SOURCE_SNAPSHOT.json")
    for name in ("awa2_c3t_generalization/prepare.py", "awa2_c3t_generalization/protocol.json",
                 "awa2_c3t_generalization/diagnose.py"):
        require(sha(ROOT / name) == historical[name], "Original preparation/diagnostic logic changed: " + name)
    exclude_path = (ROOT / exclusion["list"]).resolve()
    require(exclude_path.parent == PROPOSAL.resolve() and sha(exclude_path) == exclusion["list_sha256"],
            "Approved 84-image exclusion list changed")
    raw = typed_rows(DIAGNOSTIC / "IMAGE_INVENTORY.csv")
    excluded = typed_rows(exclude_path)
    return raw, excluded


def filter_population(raw, exclusions, *, raw_count=37322, eligible_count=37238, conflict_groups=42):
    """Pure population contract, used with tiny synthetic hash records in CPU tests."""
    require(len(raw) == raw_count, "Raw population count changed")
    by_id = {r["image_id"]: r for r in raw}
    require(len(by_id) == len(raw), "Duplicate raw image IDs")
    excluded_ids = [r["image_id"] for r in exclusions]
    require(len(exclusions) == len(set(excluded_ids)) == 2 * conflict_groups,
            "Fixed exclusion list must contain all members, without duplicate IDs")
    components = duplicate_components(raw)
    conflicts = [g for g in components if g["cross_class"]]
    require(len(conflicts) == conflict_groups and all(len(g["members"]) == 2 for g in conflicts),
            "New/changed cross-class conflict components; STOP instead of expanding the exclusion list")
    expected = {row["image_id"]: (g["group_id"], row) for g in conflicts for row in g["members"]}
    require(set(excluded_ids) == set(expected), "Approved list is not exactly all cross-class conflict members")
    for item in exclusions:
        group_id, original = expected[item["image_id"]]
        require(item["group_id"] == group_id and item["reason"] == "all_members_of_cross_class_exact_content_component"
                and all(item[key] == original[key] for key in INVENTORY_FIELDS), "Excluded image identity/class/hash changed")
    excluded_set = set(excluded_ids)
    eligible = sorted((r for r in raw if r["image_id"] not in excluded_set), key=lambda r: r["image_id"])
    require(len(eligible) == eligible_count and not (excluded_set & {r["image_id"] for r in eligible}), "Eligible population changed")
    clean = content_groups(eligible)  # Original hard STOP remains in force for the eligible corpus.
    require(len(clean) == len(eligible), "Unexpected remaining duplicates; do not silently revise fixed population")
    require({r["class_id"] for r in eligible} == set(range(50)), "A closed-set class was lost")
    return eligible, dict(status="PASS_FIXED_EXCLUSION_POPULATION_CONTRACT", raw_images=len(raw),
                         excluded_images=len(exclusions), excluded_components=len(conflicts),
                         eligible_images=len(eligible), remaining_classes=50, eligible_exact_duplicate_groups=0,
                         physical_images_deleted=0, labels_changed=False, near_duplicates_excluded=False,
                         formal_training_ready=False)


def source_snapshot_v2():
    # Pin data-producing code and the approved definition. Future training modules
    # have their own run snapshots and need not force another image decode here.
    names = ("AWa2_PROTOCOL_REVIEW.md", "AWa2_PROTOCOL_REVIEW_V2.md",
             "awa2_c3t_generalization/common.py", "awa2_c3t_generalization/prepare.py",
             "awa2_c3t_generalization/diagnose.py", "awa2_c3t_generalization/prepare_v2.py",
             "awa2_c3t_generalization/labels.py", "awa2_c3t_generalization/protocol.json",
             "awa2_c3t_generalization/protocol_v2.json", "awa2_c3t_generalization/APPROVAL_V2.json",
             "awa2_c3t_generalization/proposals/conflict_exclusion_v2/PROPOSED_EXCLUSIONS.csv",
             "awa2_c3t_generalization/proposals/conflict_exclusion_v2/PROPOSAL_SEAL.json")
    return {name: sha(ROOT / name) for name in names}


def plan_payload(p, meta, raw, exclusions, classes, concepts, states):
    eligible, population = filter_population(raw, exclusions,
        raw_count=p["dataset"]["expected_raw_images"], eligible_count=p["dataset"]["expected_eligible_images"])
    manifest, _ = fixed_split(eligible, p)
    split = validate_manifest_rows(manifest)
    require(split["counts"] == p["expected_split_counts"], "Actual fixed split counts differ from approved preview")
    from .labels import train_contract
    train_rows = [r for r in manifest if r["split"] == "TRAIN"]
    labels = labeled_attributes(manifest, states)
    contract = train_contract(train_rows, labels)
    require(int(contract["legal"].sum()) == 150, "L150 contract failed")
    data = {s + ".csv": (MANIFEST_FIELDS, [r for r in manifest if r["split"] == s]) for s in ("TRAIN", "VAL", "TEST")}
    data["TRAIN_L_concepts.csv"] = (ATTRIBUTE_FIELDS, labels)
    data["RAW_IMAGE_INVENTORY.csv"] = (INVENTORY_FIELDS, raw)
    records = {
        "METADATA.json": meta, "class_order.json": classes, "concept_order.json": concepts,
        "POPULATION_AUDIT.json": population, "SPLIT_AUDIT.json": split,
        "BUDGET.json": budget(len(train_rows), p),
        "PLAN_AUDIT.json": dict(status="MANIFEST_PLAN_ONLY_OWNER_RAW_RECHECK_REQUIRED", protocol=V2_NAME,
            protocol_sha256=sha(V2_PATH), owner_diagnostic_inventory_sha256=p["dataset"]["pre_split_exclusion"]["inventory_sha256"],
            diagnostic_seal_sha256=p["dataset"]["pre_split_exclusion"]["diagnostic_seal_sha256"],
            exclusions_sha256=p["dataset"]["pre_split_exclusion"]["list_sha256"],
            current_raw_image_hashes_reverified=False, metadata_currently_reverified=True,
            TRAIN_L_count=150, TRAIN_L_fraction=150 / len(train_rows), TRAIN_U_concept_targets="NaN_not_exported",
            class_reference_source="TRAIN_L150_only", concept_labels="class_level_proxy_not_image_truth",
            GPU_used=False, models_loaded=False, predictions_generated=False, formal_training_ready=False),
        "SOURCE_SNAPSHOT.json": source_snapshot_v2(),
    }
    return data, records


def context(data_root):
    p = approved_protocol()
    raw, exclusions = fixed_evidence(p)
    meta, index, classes, concepts, states = metadata(data_root)
    require(len(index) == len(raw) and all(
        all(a[key] == b[key] for key in ("image_id", "class_id", "official_class_id", "class_name"))
        for a, b in zip(index, raw)), "Raw filenames/classes/order differ from sealed owner diagnostic")
    return p, meta, raw, exclusions, classes, concepts, states, index


def safe_output(out, data_root):
    out = Path(out).resolve()
    require(not out.is_relative_to(Path(data_root).resolve())
            and not out.is_relative_to(PACKAGE / "prepared" / "closedset_v1")
            and not out.is_relative_to(DIAGNOSTIC) and not out.is_relative_to(PROPOSAL),
            "v2 output must be separate from raw data, v1 failure, diagnosis and proposal")
    return out


def write_plan(out, p, meta, raw, exclusions, classes, concepts, states):
    data, records = plan_payload(p, meta, raw, exclusions, classes, concepts, states)
    for name, (fields, rows) in data.items():
        csv_new(out / name, rows, fields)
    exclude_path = ROOT / p["dataset"]["pre_split_exclusion"]["list"]
    with (out / "EXCLUDED_IMAGES.csv").open("xb") as stream:
        stream.write(exclude_path.read_bytes())
    for name, value in records.items():
        json_new(out / name, value)
    require(set(data) | set(records) | {"EXCLUDED_IMAGES.csv"} == set(PLAN_FILES), "Incomplete v2 plan artifact contract")
    json_new(out / "PLAN_SEAL.json", dict(status="SEALED_V2_PLAN_NOT_RAW_REVERIFIED",
             artifacts_sha256={name: sha(out / name) for name in PLAN_FILES}, protocol_sha256=sha(V2_PATH),
             requires_owner_raw_verification=True, formal_training_ready=False))


def check_plan(out, p):
    require(not (out / "PLAN_FAILED.json").exists() and not (out / "VERIFY_FAILED.json").exists(), "Failed v2 output cannot be reused")
    seal = sealed_artifacts(out, "PLAN_SEAL.json", "SEALED_V2_PLAN_NOT_RAW_REVERIFIED")
    require(set(seal["artifacts_sha256"]) == set(PLAN_FILES) and seal["protocol_sha256"] == sha(V2_PATH), "Wrong/changed v2 plan seal")
    require(read_json(out / "SOURCE_SNAPSHOT.json") == source_snapshot_v2(), "Frozen v2 implementation or documentation changed")
    require(sha(out / "EXCLUDED_IMAGES.csv") == p["dataset"]["pre_split_exclusion"]["list_sha256"], "Plan exclusion copy changed")
    return seal


def compare_payload(out, payload):
    data, records = payload
    for name, (fields, rows) in data.items():
        require((out / name).read_bytes() == csv_bytes(fields, rows), "v2 plan/corpus/split/labels changed: " + name)
    for name, value in records.items():
        require(read_json(out / name) == value, "v2 source/metadata contract changed: " + name)


def full_raw_check(data_root, raw, index, p):
    resources = resource_audit(p)  # File hashing only, no torch.load or visual inference.
    observed, pillow = image_inventory(data_root, index)
    require(observed == raw, "Raw byte/pixel hashes differ from fixed owner diagnostic; STOP without changing exclusions")
    return resources, pillow


def data_receipt(out, p, resources, pillow):
    value = dict(status="PASS_V2_REAL_DATA_HASH_REVERIFIED", protocol=V2_NAME, protocol_sha256=sha(V2_PATH),
                 plan_seal_sha256=sha(out / "PLAN_SEAL.json"), raw_inventory_sha256=sha(out / "RAW_IMAGE_INVENTORY.csv"),
                 excluded_images_sha256=sha(out / "EXCLUDED_IMAGES.csv"), raw_images_verified=37322,
                 eligible_images=37238, excluded_images=84, split_counts=p["expected_split_counts"],
                 TRAIN_L_count=150, TRAIN_U_concept_GT_used=0, pillow_version=pillow,
                 all_raw_files_and_decoded_pixels_rehashed=True, resources=resources,
                 GPU_used=False, models_loaded=False, optimizer_updates=0,
                 TEST_images_used_for_hash_audit_only=True, TEST_predictions_generated=False,
                 native_preflight="NOT_IMPLEMENTED_NOT_EXECUTED", formal_training_ready=False)
    path = out / "MANIFEST_COMPLETE.json"
    if path.exists():
        require(read_json(path) == value, "Prior v2 data verification receipt changed")
    else:
        json_new(path, value)
    return value


def plan(data_root, out):
    out = new_directory(safe_output(out, data_root))
    try:
        p, meta, raw, exclusions, classes, concepts, states, _ = context(data_root)
        write_plan(out, p, meta, raw, exclusions, classes, concepts, states)
        require(not (out / "MANIFEST_COMPLETE.json").exists(), "Cached planning must not create a data PASS")
    except BaseException as error:
        json_new(out / "PLAN_FAILED.json", dict(status="FAIL_STOPPED", error=repr(error), traceback=traceback.format_exc(), formal_training_ready=False))
        raise
    print("AWA2_V2_MANIFEST_PLANNED_OWNER_RAW_RECHECK_REQUIRED", out, "data_PASS=False; formal_training_ready=False", flush=True)


def verify(data_root, out):
    out = safe_output(out, data_root)
    try:
        p = approved_protocol()
        check_plan(out, p)
        p, meta, raw, exclusions, classes, concepts, states, index = context(data_root)
        compare_payload(out, plan_payload(p, meta, raw, exclusions, classes, concepts, states))
        resources, pillow = full_raw_check(data_root, raw, index, p)
        data_receipt(out, p, resources, pillow)
    except BaseException as error:
        # Preserve immutable plan and earlier receipts; a failed output remains stopped.
        if out.is_dir() and not (out / "VERIFY_FAILED.json").exists():
            json_new(out / "VERIFY_FAILED.json", dict(status="FAIL_STOPPED", error=repr(error), traceback=traceback.format_exc(), formal_training_ready=False))
        raise
    print("AWA2_V2_DATA_PREPARATION_PASS", out, "optimizer_updates=0; native/training NOT READY", flush=True)


def build(data_root, out):
    out = new_directory(safe_output(out, data_root))
    try:
        p, meta, raw, exclusions, classes, concepts, states, index = context(data_root)
        resources, pillow = full_raw_check(data_root, raw, index, p)
        write_plan(out, p, meta, raw, exclusions, classes, concepts, states)
        data_receipt(out, p, resources, pillow)
    except BaseException as error:
        json_new(out / "PLAN_FAILED.json", dict(status="FAIL_STOPPED", error=repr(error), traceback=traceback.format_exc(), formal_training_ready=False))
        raise
    print("AWA2_V2_DATA_PREPARATION_PASS", out, "optimizer_updates=0; native/training NOT READY", flush=True)


def verified_train_contract(out):
    """Future TRAIN entrypoint: require real data receipt, never accept a plan alone.

    Only TRAIN CSV files and small identity receipts are read here. Source/raw/VAL/
    TEST verification belongs to the separate owner preparation action above.
    """
    from .labels import train_contract
    out = Path(out).resolve()
    p = approved_protocol()
    require(not (out / "PLAN_FAILED.json").exists() and not (out / "VERIFY_FAILED.json").exists(), "Failed v2 data output")
    receipt = read_json(out / "MANIFEST_COMPLETE.json")
    seal = read_json(out / "PLAN_SEAL.json")
    require(receipt["status"] == "PASS_V2_REAL_DATA_HASH_REVERIFIED" and receipt["protocol_sha256"] == V2_SHA
            and receipt["all_raw_files_and_decoded_pixels_rehashed"] is True
            and receipt["plan_seal_sha256"] == sha(out / "PLAN_SEAL.json")
            and receipt["split_counts"] == p["expected_split_counts"]
            and receipt["raw_images_verified"] == 37322 and receipt["eligible_images"] == 37238
            and receipt["excluded_images"] == 84 and receipt["resources"]["status"] == "PASS_FILE_IDENTITIES_ONLY",
            "Owner full raw verification receipt required")
    require(read_json(out / "SOURCE_SNAPSHOT.json") == source_snapshot_v2(), "Data-producing implementation changed")
    for name in ("TRAIN.csv", "TRAIN_L_concepts.csv"):
        require(sha(out / name) == seal["artifacts_sha256"][name], "TRAIN artifact changed: " + name)
    return train_contract(csv_rows(out / "TRAIN.csv"), csv_rows(out / "TRAIN_L_concepts.csv"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "build", "verify", "metadata"))
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/AwA2/Animals_with_Attributes2")
    parser.add_argument("--out", type=Path, default=PACKAGE / "prepared" / "closedset_v2")
    args = parser.parse_args()
    if args.action == "metadata":
        import json
        p = approved_protocol()
        meta, *_ = metadata(args.data_root)
        print(json.dumps(dict(meta, protocol=V2_NAME, expected_eligible_images=p["dataset"]["expected_eligible_images"],
                              approved_exclusions=84, raw_reverification_required=True), indent=2))
    else:
        {"plan": plan, "build": build, "verify": verify}[args.action](args.data_root, args.out)


if __name__ == "__main__":
    try:
        main()
    except (StopError, OSError, ValueError) as error:
        raise SystemExit(f"AWA2_V2_PREPARATION_STOP: {error}")
