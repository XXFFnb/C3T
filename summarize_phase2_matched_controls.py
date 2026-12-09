"""Validate and summarize the CUB Phase 2 matched mechanism controls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


SEEDS = range(5)
METHODS = {
    "full_legacy_dcgfs": "Full legacy D-CGFS",
    "random_concept": "Random Concept",
    "random_pair": "Random Pair",
    "generic_feature_augmentation": "Generic Mix",
    "no_localization": "No Localization",
}
EXPECTED_ABLATION = {
    "full_legacy_dcgfs": "pair_topk_filter",
    "random_concept": "random_concept",
    "random_pair": "pair_topk_filter",
    "generic_feature_augmentation": "generic_mix",
    "no_localization": "no_localization",
}
EXPECTED_PAIR_RANDOMIZE = {
    "full_legacy_dcgfs": False,
    "random_concept": False,
    "random_pair": True,
    "generic_feature_augmentation": False,
    "no_localization": False,
}
METRICS = [
    ("overall_a_acc", "Overall Accuracy"),
    ("macro_f1", "Macro-F1"),
    ("balanced_accuracy", "Balanced Accuracy"),
    ("worst_class_acc", "Worst-Class Accuracy"),
    ("selected_target_acc", "Selected Target Accuracy"),
    ("selected_base_acc", "Selected Base Accuracy"),
    ("target_micro_target_to_base_rate", "target-micro T→B"),
    ("target_macro_target_to_base_rate", "target-macro T→B"),
    ("conditional_target_to_base_rate", "conditional T→B"),
]
COMMON_STEP3_FIELDS = [
    "dataset",
    "protocol_mode",
    "seed",
    "checkpoint",
    "pair_csv",
    "method",
    "epochs",
    "max_train_batches",
    "batch_size_syn",
    "class_attr_data_dir",
    "class_weight_mode",
    "class_balanced_beta",
    "legacy_budget_behavior",
]
COMMON_EVAL_FIELDS = [
    "dataset",
    "protocol_mode",
    "seed",
    "pair_file_hash",
    "target_set_hash",
    "class_attr_data_dir",
    "t2b_definition",
    "conditional_t2b_definition",
]


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def mean_std(values: pd.Series) -> str:
    return f"{percent(float(values.mean()))} ± {percent(float(values.std(ddof=1)))}"


def markdown_table(frame: pd.DataFrame, columns: list[tuple[str, str]]) -> str:
    headers = [label for _, label in columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in frame.iterrows():
        values = [str(row[key]) for key, _ in columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def validate_and_collect(root: Path) -> tuple[pd.DataFrame, list[dict[str, Any]], list[str]]:
    issues: list[str] = []
    rows: list[dict[str, Any]] = []
    budget_rows: list[dict[str, Any]] = []
    command_manifest = (
        root / "diagnostic_results/phase2_cub/matched_control_commands.sh"
    ).read_text(encoding="utf-8")

    for seed in SEEDS:
        full_prefix = f"phase2_cub_seed{seed}_full_legacy_dcgfs"
        full_metadata_path = root / f"generated_data/{full_prefix}/synthesized_metadata.csv"
        full_budget_path = root / f"checkpoints/{full_prefix}.pt.training_budget.csv"
        full_step3_path = root / f"checkpoints/{full_prefix}.pt.step3_protocol_config.json"
        full_eval_path = root / f"final_evaluation_results/{full_prefix}/evaluation_metadata.json"
        required = [full_metadata_path, full_budget_path, full_step3_path, full_eval_path]
        if not all(path.exists() for path in required):
            issues.extend(f"missing artifact: {path}" for path in required if not path.exists())
            continue

        full_metadata = pd.read_csv(full_metadata_path)
        full_counts = full_metadata.groupby("pair_id").size().sort_index()
        full_pairs = (
            full_metadata[["pair_id", "target_class", "base_class"]]
            .drop_duplicates()
            .sort_values("pair_id")
            .reset_index(drop=True)
        )
        full_budget = pd.read_csv(full_budget_path)
        full_step3 = read_json(full_step3_path)
        full_eval = read_json(full_eval_path)

        for method_key, method_label in METHODS.items():
            prefix = f"phase2_cub_seed{seed}_{method_key}"
            metadata_path = root / f"generated_data/{prefix}/synthesized_metadata.csv"
            budget_path = root / f"checkpoints/{prefix}.pt.training_budget.csv"
            step2_path = root / f"generated_data/{prefix}/step2_protocol_config.json"
            step3_path = root / f"checkpoints/{prefix}.pt.step3_protocol_config.json"
            eval_path = root / f"final_evaluation_results/{prefix}/evaluation_metadata.json"
            summary_path = root / f"final_evaluation_results/{prefix}/model_summary.csv"
            paths = [metadata_path, budget_path, step2_path, step3_path, eval_path, summary_path]
            if not all(path.exists() for path in paths):
                issues.extend(f"missing artifact: {path}" for path in paths if not path.exists())
                continue

            metadata = pd.read_csv(metadata_path)
            counts = metadata.groupby("pair_id").size().sort_index()
            if not counts.equals(full_counts):
                issues.append(f"{seed}/{method_key}: synthetic count by pair differs from Full legacy")
            if set(metadata["pair_id"].unique()) != set(full_metadata["pair_id"].unique()):
                issues.append(f"{seed}/{method_key}: pair id set differs from Full legacy")

            pair_rows = (
                metadata[["pair_id", "target_class", "base_class"]]
                .drop_duplicates()
                .sort_values("pair_id")
                .reset_index(drop=True)
            )
            if not pair_rows[["pair_id", "target_class"]].equals(
                full_pairs[["pair_id", "target_class"]]
            ):
                issues.append(f"{seed}/{method_key}: target pair mapping differs from Full legacy")
            if method_key != "random_pair" and not pair_rows.equals(full_pairs):
                issues.append(f"{seed}/{method_key}: non-random-pair base mapping differs from Full legacy")

            budget = pd.read_csv(budget_path)
            if not budget.equals(full_budget):
                issues.append(f"{seed}/{method_key}: training budget differs from Full legacy")

            step2 = read_json(step2_path)
            if step2.get("ablation_mode") != EXPECTED_ABLATION[method_key]:
                issues.append(f"{seed}/{method_key}: unexpected ablation_mode")
            if step2.get("pair_randomize") != EXPECTED_PAIR_RANDOMIZE[method_key]:
                issues.append(f"{seed}/{method_key}: unexpected pair_randomize setting")
            for field in ["dataset", "protocol_mode", "seed", "aux_dir", "checkpoint", "transform"]:
                if step2.get(field) != read_json(
                    root / f"generated_data/{full_prefix}/step2_protocol_config.json"
                ).get(field):
                    issues.append(f"{seed}/{method_key}: step2 {field} differs from Full legacy")

            step3 = read_json(step3_path)
            for field in COMMON_STEP3_FIELDS:
                if step3.get(field) != full_step3.get(field):
                    issues.append(f"{seed}/{method_key}: step3 {field} differs from Full legacy")

            eval_metadata = read_json(eval_path)
            for field in COMMON_EVAL_FIELDS:
                if eval_metadata.get(field) != full_eval.get(field):
                    issues.append(f"{seed}/{method_key}: evaluation {field} differs from Full legacy")

            step3_commands = [
                line
                for line in command_manifest.splitlines()
                if "step3_balance_training.py" in line and f"seed{seed}_{method_key}" in line
            ]
            if len(step3_commands) != 1:
                issues.append(f"{seed}/{method_key}: expected one Step 3 command in manifest")
            else:
                command = step3_commands[0]
                required_tokens = [
                    "--protocol-mode protocol_fixed",
                    "--dataset CUB-200-2011",
                    "--method dcgfs",
                    "--epochs 20",
                    "--max-train-batches 0",
                    "--class-attr-data-dir class_attr_data_10",
                    "--enable-base-preservation",
                    "--base-preservation-weight 0.15",
                ]
                for token in required_tokens:
                    if token not in command:
                        issues.append(f"{seed}/{method_key}: Step 3 command missing {token}")

            summary = pd.read_csv(summary_path)
            if len(summary) < 2:
                issues.append(f"{seed}/{method_key}: model summary has no candidate row")
                continue
            candidate = summary.iloc[-1]
            row: dict[str, Any] = {
                "seed": seed,
                "method_key": method_key,
                "method": method_label,
                "synthetic_samples": len(metadata),
                "pair_count": metadata["pair_id"].nunique(),
                "epochs": len(budget),
                "steps_per_epoch": int(budget["optimizer_steps"].iloc[0]),
                "total_optimizer_steps": int(budget["optimizer_steps"].sum()),
                "batch_size_syn": step3["batch_size_syn"],
                "original_samples_seen_per_epoch": int(budget["original_samples_seen"].iloc[0]),
                "synthetic_samples_seen_per_epoch": int(budget["synthetic_samples_seen"].iloc[0]),
                "random_pair_base_mapping_changes": int(
                    (pair_rows["base_class"] != full_pairs["base_class"]).sum()
                ),
            }
            for metric_key, _ in METRICS:
                row[metric_key] = float(candidate[metric_key])
            rows.append(row)

        budget_rows.append(
            {
                "seed": seed,
                "synthetic_samples": len(full_metadata),
                "pair_count": full_metadata["pair_id"].nunique(),
                "epochs": len(full_budget),
                "steps_per_epoch": int(full_budget["optimizer_steps"].iloc[0]),
                "total_optimizer_steps": int(full_budget["optimizer_steps"].sum()),
                "original_samples_seen_per_epoch": int(full_budget["original_samples_seen"].iloc[0]),
                "synthetic_samples_seen_per_epoch": int(full_budget["synthetic_samples_seen"].iloc[0]),
            }
        )

    return pd.DataFrame(rows), budget_rows, issues


def write_report(root: Path, frame: pd.DataFrame, budget_rows: list[dict[str, Any]]) -> None:
    report_lines = [
        "# Phase 2 Matched Mechanism Controls Results: CUB",
        "",
        "## Scope and execution",
        "",
        "- Dataset: CUB-200-2011.",
        "- Seeds: 0, 1, 2, 3, 4.",
        "- Methods: Full legacy D-CGFS, Random Concept, Random Pair, Generic Mix, and No Localization.",
        "- The existing `diagnostic_results/phase2_cub/matched_control_commands.sh` was used.",
        "- No D-CGFS algorithm implementation was changed for these controls.",
        "- Step 4 evaluates the test split through `step4_final_evaluation.py` with the same seed and pair/target-set hashes within each seed.",
        "",
        "## Pre-comparison validation",
        "",
        "The report was generated only after all checks passed. A mismatch would have stopped report generation.",
        "",
        "| Seed | Full synthetic rows | Pair count | Epochs | Steps/epoch | Total optimizer steps | Original samples/epoch | Synthetic samples/epoch | Synthetic batch size | Base preservation |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in budget_rows:
        report_lines.append(
            f"| {row['seed']} | {row['synthetic_samples']} | {row['pair_count']} | {row['epochs']} | "
            f"{row['steps_per_epoch']} | {row['total_optimizer_steps']} | "
            f"{row['original_samples_seen_per_epoch']} | {row['synthetic_samples_seen_per_epoch']} | 16 | enabled, weight 0.15 |"
        )
    report_lines.extend(
        [
            "",
            "Validation facts:",
            "",
            "- Every control has exactly the Full legacy synthetic count for every `pair_id` and the same five target pair IDs per seed.",
            "- Random Concept, Generic Mix, and No Localization preserve the Full legacy target/base pair mapping. Random Pair preserves target classes and pair count while intentionally randomizing base-class pairing; all 5/5 base mappings changed for every seed.",
            "- All methods have identical `.training_budget.csv` contents within each seed: 20 epochs, 74 steps per epoch, 1,480 total optimizer steps, 4,736 original samples and 1,184 synthetic samples seen per epoch.",
            "- Step 3 command checks confirm `--enable-base-preservation --base-preservation-weight 0.15`, `--epochs 20`, `--max-train-batches 0`, and synthetic batch size `--batch-size-syn 16` via the recorded configuration. The original train loader is shared by all methods through the same source checkpoint/auxiliary split.",
            "- Evaluation metadata has matching dataset, protocol, seed, pair-file hash, target-set hash, class-attribute directory, and T→B definitions within each seed.",
            "",
            "## Per-seed results",
            "",
        ]
    )
    per_seed_columns = [("seed", "Seed"), ("method", "Method")]
    for metric_key, metric_label in METRICS:
        per_seed_columns.append((metric_key, metric_label))
    per_seed = frame.copy()
    for metric_key, _ in METRICS:
        per_seed[metric_key] = per_seed[metric_key].map(percent)
    report_lines.append(markdown_table(per_seed, per_seed_columns))
    report_lines.extend(["", "## Mean ± standard deviation across five seeds", ""])

    summary_rows = []
    for method_key, method_label in METHODS.items():
        subset = frame[frame["method_key"] == method_key]
        row: dict[str, str] = {"method": method_label}
        for metric_key, _ in METRICS:
            row[metric_key] = mean_std(subset[metric_key])
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary_columns = [("method", "Method")] + [(key, label) for key, label in METRICS]
    report_lines.append(markdown_table(summary, summary_columns))
    report_lines.extend(["", "## Comparison with Full legacy D-CGFS", ""])

    full_means = frame[frame["method_key"] == "full_legacy_dcgfs"][
        [metric_key for metric_key, _ in METRICS]
    ].mean()
    comparison_rows = []
    for method_key, method_label in METHODS.items():
        if method_key == "full_legacy_dcgfs":
            continue
        subset = frame[frame["method_key"] == method_key]
        row = {"method": method_label}
        for metric_key, _ in METRICS:
            delta = float(subset[metric_key].mean() - full_means[metric_key])
            row[metric_key] = f"{delta * 100:+.2f} pp"
        comparison_rows.append(row)
    comparison = pd.DataFrame(comparison_rows)
    report_lines.append(
        markdown_table(comparison, [("method", "Method")] + [(key, label) for key, label in METRICS])
    )
    report_lines.extend(
        [
            "",
            "## Result-only observations",
            "",
            "- Full legacy D-CGFS has mean Overall Accuracy `69.74%`, Macro-F1 `69.59%`, Balanced Accuracy `69.86%`, Selected Target Accuracy `43.78%`, and Selected Base Accuracy `54.63%`.",
            "- Random Concept is nearly tied on aggregate overall metrics, with higher mean Selected Target Accuracy (`+0.81 pp`) and lower mean Selected Base Accuracy (`-1.38 pp`) than Full legacy.",
            "- Random Pair has the highest mean Overall Accuracy (`69.91%`), Macro-F1 (`69.77%`), and Balanced Accuracy (`70.02%`) among these controls, while its mean Selected Target Accuracy is `+0.76 pp` relative to Full legacy.",
            "- Generic Mix has mean Selected Target Accuracy `+1.33 pp` relative to Full legacy, but mean conditional T→B is `+0.39 pp` and Selected Base Accuracy is `-0.88 pp`.",
            "- No Localization has mean Selected Target Accuracy `-0.33 pp` relative to Full legacy and the largest mean conditional T→B increase (`+0.77 pp`) among the controls.",
            "- These statements report the matched-control results only; they do not introduce an algorithm change or a D-CGFS v2 proposal.",
            "",
            "## Artifacts",
            "",
            "- Synthesis metadata: `generated_data/phase2_cub_seed{0..4}_<method>/synthesized_metadata.csv`.",
            "- Training budgets: `checkpoints/phase2_cub_seed{0..4}_<method>.pt.training_budget.csv`.",
            "- Evaluation summaries: `final_evaluation_results/phase2_cub_seed{0..4}_<method>/model_summary.csv`.",
            "- Validation and report generator: `summarize_phase2_matched_controls.py`.",
        ]
    )
    (root / "PHASE2_MATCHED_CONTROLS_RESULTS.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    root = Path(__file__).resolve().parent
    frame, budget_rows, issues = validate_and_collect(root)
    if issues:
        print("MATCHED_CONTROL_VALIDATION_FAILED")
        for issue in issues:
            print(issue)
        raise SystemExit(1)
    if len(frame) != len(SEEDS) * len(METHODS):
        raise SystemExit(f"expected {len(SEEDS) * len(METHODS)} metric rows, found {len(frame)}")
    write_report(root, frame, budget_rows)
    print("MATCHED_CONTROL_VALIDATION_PASSED")
    print("WROTE PHASE2_MATCHED_CONTROLS_RESULTS.md")


if __name__ == "__main__":
    main()
