"""CPU-only v2 approval, fixed exclusions, L150 and existing C3T math checks."""
import argparse
import ast
from copy import deepcopy
import os
from pathlib import Path
import tempfile
import time

from .common import (PACKAGE, ROOT, StopError, digest, json_new, new_directory,
                     require, sha, source_snapshot)


def check_v2_population():
    import numpy as np
    from .diagnose import duplicate_components
    from .labels import train_contract
    from .prepare import fixed_split, labeled_attributes
    from .prepare_v2 import approved_protocol, filter_population, verified_train_contract
    from .preflight import expect_stop

    def row(c, name, identity):
        return dict(image_id=f"animal_{c:02d}/{name}.jpg", class_id=c, official_class_id=c + 1,
                    class_name=f"animal_{c:02d}", width=1, height=1,
                    file_sha256=digest(["bytes", identity]), pixel_sha256=digest(["pixels", identity]))

    clean = [row(c, f"base_{j}", [c, j]) for c in range(50) for j in range(12)]
    raw = list(clean)
    for group in range(42):
        raw.append(row(group % 50, f"conflict_{group}_a", ["conflict", group]))
        raw.append(row((group + 1) % 50, f"conflict_{group}_b", ["conflict", group]))
    conflicts = [g for g in duplicate_components(raw) if g["cross_class"]]
    exclusions = [dict(group_id=g["group_id"], reason="all_members_of_cross_class_exact_content_component", **r)
                  for g in conflicts for r in g["members"]]
    eligible, audit = filter_population(raw, exclusions, raw_count=684, eligible_count=600)
    require(len(eligible) == 600 and audit["excluded_images"] == 84 and audit["physical_images_deleted"] == 0,
            "Incorrect synthetic v2 exclusion")
    again, _ = filter_population(list(reversed(raw)), list(reversed(exclusions)), raw_count=684, eligible_count=600)
    require(eligible == again, "Exclusion result depends on row ordering")
    expect_stop(filter_population, raw, exclusions[:-1], raw_count=684, eligible_count=600)
    bad = deepcopy(exclusions)
    bad[0]["file_sha256"] = "0" * 64
    expect_stop(filter_population, raw, bad, raw_count=684, eligible_count=600)
    bad = deepcopy(exclusions)
    bad[0]["class_id"] = 49
    expect_stop(filter_population, raw, bad, raw_count=684, eligible_count=600)
    changed = deepcopy(raw)
    changed[0]["file_sha256"] = changed[12]["file_sha256"]
    changed[0]["pixel_sha256"] = changed[12]["pixel_sha256"]
    expect_stop(filter_population, changed, exclusions, raw_count=684, eligible_count=600)
    expect_stop(filter_population, raw[:-1], exclusions, raw_count=684, eligible_count=600)
    p = approved_protocol()
    manifest, _ = fixed_split(eligible, p)
    repeat, _ = fixed_split(list(reversed(eligible)), p)
    require(manifest == repeat, "Fixed v2 split depends on input order")
    states = [[(c + k) % 2 for k in range(85)] for c in range(50)]
    labels = labeled_attributes(manifest, states)
    train = [r for r in manifest if r["split"] == "TRAIN"]
    contract = train_contract(train, labels)
    require(len(labels) == 150 and np.isnan(contract["targets"][~contract["legal"]]).all()
            and np.array_equal(contract["states"], states), "V2 TRAIN-L permission/reference contract changed")
    require(not ({r["image_id"] for r in exclusions} & {r["image_id"] for r in manifest}), "Excluded image reached split or labels")
    with tempfile.TemporaryDirectory(prefix="awa2_v2_pending_gate_") as temporary:
        # A directory without the owner raw-hash receipt must never be usable by TRAIN.
        expect_stop(verified_train_contract, Path(temporary))
    return dict(status="PASS_SYNTHETIC_V2_POPULATION_ONLY", raw_hash_records=684, excluded=84,
                eligible=600, exact_L150=True, U_targets_NaN=True, fixed_exclusion_order_independent=True,
                missing_partial_or_tampered_exclusions_STOP=True, additional_conflict_STOP=True,
                missing_raw_image_STOP=True, cached_plan_cannot_open_TRAIN=True,
                physical_image_deletions=0, formal_training_ready=False)


def check_cached_real_contract():
    """Light CPU records only. This is not a fresh raw-image verification."""
    import numpy as np
    from .labels import train_contract
    from .prepare_v2 import context, plan_payload
    p, meta, raw, exclusions, classes, concepts, states, _ = context(ROOT / "data/AwA2/Animals_with_Attributes2")
    data, records = plan_payload(p, meta, raw, exclusions, classes, concepts, states)
    contract = train_contract(data["TRAIN.csv"][1], data["TRAIN_L_concepts.csv"][1])
    require(np.isnan(contract["targets"][~contract["legal"]]).all(), "Real cached v2 U target leak")
    require(records["SPLIT_AUDIT.json"]["counts"] == dict(TRAIN=29773, VAL=3700, TEST=3765), "Actual v2 count mismatch")
    require(records["BUDGET.json"]["stagea_updates"] == 46500
            and records["BUDGET.json"]["finetune_updates_per_model"] == 9320, "Actual v2 budget mismatch")
    return dict(status="PASS_CACHED_RECORD_CONTRACT_ONLY_RAW_RECHECK_PENDING", raw_records=len(raw),
                excluded=len(exclusions), eligible=37238, split_counts=records["SPLIT_AUDIT.json"]["counts"],
                TRAIN_L_count=int(contract["legal"].sum()), TRAIN_U_targets_NaN=True,
                raw_images_opened=0, raw_byte_pixel_hashes_rechecked=False,
                resource_weight_files_loaded=False, formal_training_ready=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PACKAGE / "checks" / ("v2_cpu_" + str(time.time_ns())))
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU v2 preflight requires CUDA_VISIBLE_DEVICES=''")
    for path in PACKAGE.glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out = new_directory(args.out)
    try:
        import torch
        from .preflight import check_cub_equivalence, check_math, check_statistics, no_model_io
        from .prepare_v2 import V2_NAME, V2_PATH, approved_protocol
        require(not torch.cuda.is_initialized(), "CUDA initialized before v2 CPU check")
        torch.set_num_threads(1)
        approved_protocol()
        with no_model_io(torch):
            checks = dict(population=check_v2_population(), cached_real_contract=check_cached_real_contract(),
                          math_float64=check_math(torch.float64), math_float32=check_math(torch.float32),
                          CUB_formula_equivalence=check_cub_equivalence(), statistics=check_statistics())
        require(not torch.cuda.is_initialized(), "v2 CPU checks initialized CUDA")
        report = dict(status="PASS_V2_CPU_MATH_AND_MANIFEST_CONTRACT_ONLY", protocol=V2_NAME,
                      protocol_sha256=sha(V2_PATH), checks=checks, real_raw_images_opened=0,
                      raw_reverification="PENDING_OWNER_FULL_SCAN", GPU_used=False, optimizer_updates=0,
                      native_preflight="NOT_IMPLEMENTED_NOT_EXECUTED", formal_training_ready=False,
                      source_sha256=source_snapshot(), torch_version=torch.__version__)
        report["source_sha256"]["AWa2_PROTOCOL_REVIEW_V2.md"] = sha(ROOT / "AWa2_PROTOCOL_REVIEW_V2.md")
        json_new(out / "CPU_REPORT.json", report)
    except BaseException as error:
        import traceback
        json_new(out / "FAILED.json", dict(status="FAIL_STOPPED", error=repr(error), traceback=traceback.format_exc(), formal_training_ready=False))
        raise
    print("AWA2_V2_CPU_PREFLIGHT_PASS; owner raw verification and native checks pending", out, flush=True)


if __name__ == "__main__":
    main()
