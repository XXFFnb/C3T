#!/usr/bin/env python3
"""Aggregate the CUB Phase 1 protocol-fixed validation without changing training code."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd


SEEDS = [0, 1, 2, 3, 4]
METRICS = [
    ("overall_a_acc", "Overall Accuracy"),
    ("macro_f1", "Macro-F1"),
    ("balanced_accuracy", "Balanced Accuracy"),
    ("worst_class_acc", "Worst-Class Accuracy"),
    ("selected_target_acc", "Selected Target Accuracy"),
    ("selected_base_acc", "Selected Base Accuracy"),
    ("target_micro_target_to_base_rate", "target-micro T->B"),
    ("target_macro_target_to_base_rate", "target-macro T->B"),
    ("conditional_target_to_base_rate", "conditional T->B"),
]

METHODS = [
    ("sscbm_baseline", "SSCBM baseline", None),
    (
        "sscbm_finetune",
        "Fine-tuning",
        "checkpoints/phase1_protocol_fixed/cub_seed{seed}_sscbm_finetune.pt",
    ),
    (
        "inverse_freq_reweighting",
        "Inverse-frequency reweighting",
        "checkpoints/phase1_protocol_fixed/cub_seed{seed}_inverse_freq_reweighting.pt",
    ),
    (
        "class_balanced_effective_num",
        "Effective-number class-balanced loss",
        "checkpoints/phase1_protocol_fixed/cub_seed{seed}_class_balanced_effective_num.pt",
    ),
    (
        "dcgfs",
        "D-CGFS protocol_fixed",
        "checkpoints/phase1_protocol_fixed/cub_seed{seed}_dcgfs.pt",
    ),
]

TRAINING_METHODS = {
    "sscbm_finetune",
    "inverse_freq_reweighting",
    "class_balanced_effective_num",
    "dcgfs",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fmt(value, percent: bool = True) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    value = float(value)
    return f"{value * 100:.2f}%" if percent else f"{value:.0f}"


def fmt_pm(mean, std, percent: bool = True) -> str:
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "N/A"
    if percent:
        return f"{mean * 100:.2f}% +/- {std * 100:.2f}%"
    return f"{mean:.1f} +/- {std:.1f}"


def load_eval_rows(root: Path, seed: int, method_key: str):
    eval_dir = root / f"final_evaluation_results/phase1_cub_protocol_fixed_seed{seed}_{method_key}"
    summary_path = eval_dir / "model_summary.csv"
    metadata_path = eval_dir / "evaluation_metadata.json"
    if not summary_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"Missing evaluation output: {eval_dir}")

    summary = pd.read_csv(summary_path)
    baseline = summary[summary["model"].astype(str) == "SSCBM (Baseline)"]
    candidate = summary[summary["model"].astype(str) != "SSCBM (Baseline)"]
    if baseline.empty or candidate.empty:
        raise ValueError(f"Expected baseline and candidate rows in {summary_path}")
    with metadata_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    return baseline.iloc[0].to_dict(), candidate.iloc[0].to_dict(), metadata


def load_budget(root: Path, seed: int, method_key: str) -> dict:
    if method_key == "sscbm_baseline":
        return {
            "optimizer_steps": 0,
            "original_samples_seen": 0,
            "synthetic_samples_seen": 0,
        }

    checkpoint = root / next(
        template.format(seed=seed)
        for key, _, template in METHODS
        if key == method_key
    )
    budget_path = Path(str(checkpoint) + ".training_budget.csv")
    if not budget_path.exists():
        raise FileNotFoundError(f"Missing training budget: {budget_path}")
    budget = pd.read_csv(budget_path)
    if budget.empty:
        raise ValueError(f"Empty training budget: {budget_path}")

    return {
        "optimizer_steps": int(budget["optimizer_steps"].sum()),
        "original_samples_seen": int(budget["original_samples_seen"].sum()),
        "synthetic_samples_seen": int(budget["synthetic_samples_seen"].sum()),
    }


def legacy_summary(root: Path, filename: str, method_key: str) -> dict | None:
    path = root / "paper_tables" / filename
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    rows = frame[frame["method_key"].astype(str) == method_key]
    if rows.empty:
        return None
    return rows.iloc[0].to_dict()


def legacy_metric_key(current_metric_key: str) -> str | None:
    if current_metric_key == "target_micro_target_to_base_rate":
        return "target_to_base_rate_mean"
    if current_metric_key in {
        "target_macro_target_to_base_rate",
        "conditional_target_to_base_rate",
    }:
        return None
    return f"{current_metric_key}_mean"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", default="PHASE1_CUB_5SEED_RESULTS.md")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    records = []
    pair_records = []
    missing = []

    for seed in SEEDS:
        pair_path = root / f"data/D-CGFS_Auxiliary_phase1_protocol_fixed_seed{seed}/target_base_pairs.csv"
        step1_config_path = pair_path.parent / "step1_protocol_config.json"
        leakage_path = pair_path.parent / "split_leakage_report.json"
        if not pair_path.exists():
            missing.append(str(pair_path))
            continue

        step1_config = {}
        if step1_config_path.exists():
            with step1_config_path.open(encoding="utf-8") as handle:
                step1_config = json.load(handle)
        leakage = {}
        if leakage_path.exists():
            with leakage_path.open(encoding="utf-8") as handle:
                leakage = json.load(handle)
        pair_records.append(
            {
                "seed": seed,
                "path": str(pair_path.relative_to(root)),
                "sha256": sha256(pair_path),
                "pair_count": int(len(pd.read_csv(pair_path))),
                "source_split": step1_config.get("source_split", "unknown"),
                "protocol_mode": step1_config.get("protocol_mode", "unknown"),
                "leakage_passed": leakage.get("passed", "unknown"),
            }
        )

        baseline_row = None
        baseline_metadata = None
        for method_key, method_name, _ in METHODS:
            if method_key == "sscbm_baseline":
                continue
            try:
                candidate_baseline, candidate_row, metadata = load_eval_rows(
                    root, seed, method_key
                )
            except (FileNotFoundError, ValueError) as exc:
                missing.append(str(exc))
                continue
            if baseline_row is None:
                baseline_row = candidate_baseline
                baseline_metadata = metadata
            record = {
                "seed": seed,
                "method_key": method_key,
                "method": method_name,
                **{key: candidate_row.get(key, float("nan")) for key, _ in METRICS},
                **load_budget(root, seed, method_key),
                "pair_file": str(pair_path.relative_to(root)),
                "pair_file_hash": metadata.get("pair_file_hash", sha256(pair_path)),
                "candidate_checkpoint_hash": metadata.get("candidate_checkpoint_hash"),
            }
            records.append(record)

        if baseline_row is not None and baseline_metadata is not None:
            records.append(
                {
                    "seed": seed,
                    "method_key": "sscbm_baseline",
                    "method": "SSCBM baseline",
                    **{key: baseline_row.get(key, float("nan")) for key, _ in METRICS},
                    **load_budget(root, seed, "sscbm_baseline"),
                    "pair_file": str(pair_path.relative_to(root)),
                    "pair_file_hash": baseline_metadata.get(
                        "pair_file_hash", sha256(pair_path)
                    ),
                    "candidate_checkpoint_hash": baseline_metadata.get(
                        "baseline_checkpoint_hash"
                    ),
                }
            )

    if missing:
        raise SystemExit(
            "Phase 1 outputs are incomplete. Missing items:\n- "
            + "\n- ".join(sorted(set(missing)))
        )

    frame = pd.DataFrame(records)
    frame["method_key"] = pd.Categorical(
        frame["method_key"], categories=[key for key, _, _ in METHODS], ordered=True
    )
    frame = frame.sort_values(["seed", "method_key"])

    lines = [
        "# PHASE1_CUB_5SEED_RESULTS",
        "",
        "## Scope",
        "",
        "- Dataset: CUB-200-2011.",
        "- Seeds: 0, 1, 2, 3, 4.",
        "- Mode: `protocol_fixed` only.",
        "- This report contains observed results and budget metadata only; it does not propose a mechanism or a new algorithm.",
        "- D-CGFS configuration retained: `old_spatial`, GT concept selector, original synthetic gradient path, original Step3 objective, original quality score, and original fusion gate.",
        "- Forbidden Phase 2 changes were not enabled: boundary-aware selector, `aligned_pool`, on-the-fly synthesis, pair-margin loss, and other new controls.",
        "",
        "## Pair Files And Leakage",
        "",
        "| Seed | Pair file | SHA-256 | Pairs | Source split | Protocol | Leakage check |",
        "|---:|---|---|---:|---|---|---|",
    ]
    for row in pair_records:
        lines.append(
            f"| {row['seed']} | `{row['path']}` | `{row['sha256']}` | "
            f"{row['pair_count']} | `{row['source_split']}` | `{row['protocol_mode']}` | "
            f"{row['leakage_passed']} |"
        )

    raw_columns = [
        "method",
        *[key for key, _ in METRICS],
        "optimizer_steps",
        "original_samples_seen",
        "synthetic_samples_seen",
    ]
    for seed in SEEDS:
        lines.extend(["", f"## Seed {seed} Raw Results", ""])
        lines.append(
            "| Method | Overall Acc | Macro-F1 | Balanced Acc | Worst-Class Acc | "
            "Selected Target Acc | Selected Base Acc | target-micro T->B | "
            "target-macro T->B | conditional T->B | Optimizer steps | "
            "Original samples seen | Synthetic samples seen |"
        )
        lines.append(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        seed_frame = frame[frame["seed"] == seed]
        for _, row in seed_frame.iterrows():
            values = [row[key] for key, _ in METRICS]
            metric_text = " | ".join(fmt(value) for value in values)
            lines.append(
                f"| {row['method']} | {metric_text} | "
                f"{int(row['optimizer_steps'])} | {int(row['original_samples_seen'])} | "
                f"{int(row['synthetic_samples_seen'])} |"
            )
        lines.extend(
            [
                "",
                "Pair file: "
                f"`{pair_records[seed]['path']}`; SHA-256: "
                f"`{pair_records[seed]['sha256']}`.",
            ]
        )

    lines.extend(["", "## Mean +/- Std Across Five Seeds", ""])
    lines.append(
        "| Method | Overall Acc | Macro-F1 | Balanced Acc | Worst-Class Acc | "
        "Selected Target Acc | Selected Base Acc | target-micro T->B | "
        "target-macro T->B | conditional T->B | Optimizer steps | "
        "Original samples seen | Synthetic samples seen |"
    )
    lines.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    summary_rows = {}
    for method_key, method_name, _ in METHODS:
        method_frame = frame[frame["method_key"] == method_key]
        summary = {"method": method_name}
        for key, _ in METRICS:
            mean = float(method_frame[key].mean())
            std = float(method_frame[key].std(ddof=1))
            summary[key] = (mean, std)
        for key in [
            "optimizer_steps",
            "original_samples_seen",
            "synthetic_samples_seen",
        ]:
            summary[key] = (
                float(method_frame[key].mean()),
                float(method_frame[key].std(ddof=1)),
            )
        summary_rows[method_key] = summary
        metric_text = " | ".join(
            fmt_pm(summary[key][0], summary[key][1]) for key, _ in METRICS
        )
        lines.append(
            f"| {method_name} | {metric_text} | "
            f"{fmt_pm(summary['optimizer_steps'][0], summary['optimizer_steps'][1], False)} | "
            f"{fmt_pm(summary['original_samples_seen'][0], summary['original_samples_seen'][1], False)} | "
            f"{fmt_pm(summary['synthetic_samples_seen'][0], summary['synthetic_samples_seen'][1], False)} |"
        )

    lines.extend(
        [
            "",
            "## D-CGFS Compared With Current Baselines",
            "",
            "The following are arithmetic differences in five-seed means: "
            "`D-CGFS protocol_fixed - comparison method`. Positive and negative signs "
            "are reported without mechanism interpretation.",
            "",
            "| Comparison | Metric | Mean delta |",
            "|---|---|---:|",
        ]
    )
    dcgfs = summary_rows["dcgfs"]
    for method_key, method_name, _ in METHODS:
        if method_key in {"dcgfs", "sscbm_baseline"}:
            continue
        comparison = summary_rows[method_key]
        for key, label in METRICS:
            delta = dcgfs[key][0] - comparison[key][0]
            lines.append(f"| D-CGFS vs {method_name} | {label} | {fmt(delta)} |")

    lines.extend(["", "## Difference From Legacy AAAI-27-era Results", ""])
    lines.append(
        "The repository's archived five-seed tables are used as the legacy reference. "
        "They are reported as archived values; they are not recomputed here."
    )
    lines.extend(
        [
            "",
            "| Current method | Legacy source row | Metric | Legacy mean | Current mean | Current - legacy |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    legacy_specs = [
        (
            "sscbm_finetune",
            "Fine-tuning",
            "cub_broad_baseline_seed_summary.csv",
            "sscbm_finetune",
            "legacy SSCBM finetune",
        ),
        (
            "inverse_freq_reweighting",
            "Inverse-frequency reweighting",
            "cub_broad_baseline_seed_summary.csv",
            "reweighting",
            "legacy reweighting",
        ),
        (
            "class_balanced_effective_num",
            "Effective-number class-balanced loss",
            "cub_broad_baseline_seed_summary.csv",
            "class_balanced_loss",
            "legacy class_balanced_loss row; historical implementation",
        ),
        (
            "dcgfs",
            "D-CGFS protocol_fixed",
            "cub_three_method_seed_summary.csv",
            "dcgfs_main",
            "legacy D-CGFS main",
        ),
    ]
    for current_key, current_name, filename, legacy_key, source_label in legacy_specs:
        legacy = legacy_summary(root, filename, legacy_key)
        if legacy is None:
            lines.append(
                f"| {current_name} | {source_label} | all | N/A | N/A | N/A |"
            )
            continue
        for key, label in METRICS:
            legacy_key_name = legacy_metric_key(key)
            if legacy_key_name is None:
                continue
            if legacy_key_name not in legacy:
                continue
            legacy_value = float(legacy[legacy_key_name]) / 100.0
            current_value = summary_rows[current_key][key][0]
            lines.append(
                f"| {current_name} | {source_label} | {label} | "
                f"{fmt(legacy_value)} | {fmt(current_value)} | "
                f"{fmt(current_value - legacy_value)} |"
            )

    lines.extend(["", "## Improved, Declined, Or No Longer Leading", ""])
    lines.append(
        "These labels describe numeric mean ordering only. For each metric, "
        "`higher` means the protocol-fixed D-CGFS mean is numerically higher than "
        "the named baseline; `lower` means numerically lower."
    )
    lines.extend(["", "| Metric | vs SSCBM | vs Fine-tuning | vs Reweighting | vs Effective-number CB |"])
    lines.append("|---|---|---|---|---|")
    comparison_keys = [
        ("sscbm_baseline", "SSCBM"),
        ("sscbm_finetune", "Fine-tuning"),
        ("inverse_freq_reweighting", "Reweighting"),
        ("class_balanced_effective_num", "Effective-number CB"),
    ]
    for key, label in METRICS:
        statuses = []
        for comparison_key, _ in comparison_keys:
            delta = dcgfs[key][0] - summary_rows[comparison_key][key][0]
            if abs(delta) < 1e-12:
                status = "equal"
            elif delta > 0:
                status = "higher"
            else:
                status = "lower"
            statuses.append(status)
        lines.append(f"| {label} | {' | '.join(statuses)} |")

    lines.extend(
        [
            "",
            "## Reproducibility Metadata",
            "",
            "- Training logs: `run_logs/phase1_cub_protocol_fixed_gpu/`.",
            "- Step3 budget logs: `checkpoints/phase1_protocol_fixed/*.training_budget.csv`.",
            "- Step4 evaluation metadata: `final_evaluation_results/phase1_cub_protocol_fixed_seed*_*/evaluation_metadata.json`.",
            "- All evaluations use `protocol_fixed`; no full experiment is started by the aggregator.",
        ]
    )

    output_path = root / args.output
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
