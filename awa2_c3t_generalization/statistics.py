"""Strict four-seed, four-arm summary of already audited scalar VAL results.

No evaluation is performed. This module never opens images, predictions, TEST
outputs or model files. A future native evaluator must produce the input table.
"""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import statistics as stdstats

from .common import (StopError, budget, csv_new, new_directory, protocol, read_json,
                     require, json_new, sha)

METRICS = ("overall_accuracy", "task_macro_f1", "balanced_accuracy", "concept_accuracy", "concept_macro_f1")
METRIC_FIELDS = ("seed", "arm", "split", "epoch", *METRICS, "checkpoint_sha256",
                 "stagea_sha256", "train_manifest_sha256", "labeled_manifest_sha256", "cache_sha256",
                 "schedule_sha256", "protocol_sha256", "optimizer_updates", "trainable_parameters",
                 "native_gate_sha256", "training_audit_sha256", "evaluation_audit_sha256")


def summary_rows(records):
    """Records use percentages (0..100); differences are percentage points."""
    require(len(records) == 16, "Exactly 16 B/C/D/M x FT0..3 endpoints required; no seed selection")
    table = {}
    for row in records:
        seed, arm = int(row["seed"]), row["arm"]
        require(seed in range(4) and arm in ("B", "C", "D", "M") and (seed, arm) not in table,
                "Unexpected or duplicate seed/arm")
        for metric in METRICS:
            value = float(row[metric])
            require(math.isfinite(value) and 0 <= value <= 100, f"Invalid percent: {metric}")
        table[seed, arm] = row
    require(set(table) == {(seed, arm) for seed in range(4) for arm in ("B", "C", "D", "M")}, "Missing endpoint")
    by_arm = []
    for arm in ("B", "C", "D", "M"):
        for metric in METRICS:
            values = [float(table[seed, arm][metric]) for seed in range(4)]
            by_arm.append(dict(arm=arm, metric=metric, mean_percent=stdstats.mean(values),
                               sample_sd_percent=stdstats.stdev(values), seeds=4, ddof=1))
    paired, aggregate = [], []
    for lhs, rhs in (("D", "B"), ("M", "B"), ("D", "C"), ("M", "C")):
        for metric in METRICS:
            values = [float(table[seed, lhs][metric]) - float(table[seed, rhs][metric]) for seed in range(4)]
            paired.extend(dict(comparison=f"{lhs}-{rhs}", metric=metric, seed=seed, delta_pp=value)
                          for seed, value in enumerate(values))
            aggregate.append(dict(comparison=f"{lhs}-{rhs}", metric=metric, mean_delta_pp=stdstats.mean(values),
                                  sample_sd_delta_pp=stdstats.stdev(values), seeds=4, ddof=1))
    return by_arm, paired, aggregate


def validate_receipts(rows, data_audit):
    """Require native/evaluation provenance, not just plausible accuracy numbers."""
    p = protocol()
    require(data_audit["status"] == "PASS_ID_EXACT_BYTE_AND_PIXEL_DISJOINT"
            and not data_audit["fixture_only"], "Real audited manifest required")
    expected_updates = budget(data_audit["counts"]["TRAIN"], p)["finetune_updates_per_model"]
    for row in rows:
        require(set(row) == set(METRIC_FIELDS) and row["split"] == "VAL" and int(row["epoch"]) == 20
                and int(row["optimizer_updates"]) == expected_updates and int(row["trainable_parameters"]) > 0,
                "Only audited fixed-final-epoch VAL endpoints with matching real budget are permitted")
        for field in METRIC_FIELDS:
            if field.endswith("sha256"):
                value = row[field]
                require(len(value) == 64 and all(c in "0123456789abcdef" for c in value), f"Missing provenance: {field}")
    for field in ("stagea_sha256", "train_manifest_sha256", "labeled_manifest_sha256", "cache_sha256",
                  "protocol_sha256", "trainable_parameters"):
        require(len({str(row[field]) for row in rows}) == 1, f"Unpaired global identity: {field}")
    schedules = defaultdict(set)
    for row in rows:
        schedules[int(row["seed"])].add(row["schedule_sha256"])
    require(all(len(values) == 1 for values in schedules.values()), "Within-seed data/view schedule mismatch")
    # The CSV is a transport, not proof. Native audits need a future evaluator.
    raise StopError("Native AwA2 evaluator/audit validation is not implemented in this preparation release; changing a JSON flag cannot enable it")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    validate_receipts(rows, read_json(args.prepared / "DATA_AUDIT.json"))
    grouped, paired, delta = summary_rows(rows)
    out = new_directory(args.out)
    for name, values in (("seed_summary.csv", grouped), ("paired_seed_differences.csv", paired), ("paired_summary.csv", delta)):
        csv_new(out / name, values, list(values[0]))
    json_new(out / "SUMMARY.json", dict(status="COMPLETE_FOUR_SEED_VAL_SUMMARY", input_sha256=sha(args.input),
              concept_note="class_level_proxy_not_image_level_faithfulness", sample_sd_ddof=1, TEST_opened=False))


if __name__ == "__main__":
    try:
        main()
    except (StopError, OSError, ValueError) as error:
        raise SystemExit(f"AWA2_SUMMARY_STOP: {error}")
