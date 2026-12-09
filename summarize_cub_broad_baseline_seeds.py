from pathlib import Path

import numpy as np
import pandas as pd


SEEDS = [0, 1, 2, 3, 4]

METHOD_DIRS = {
    "sscbm_finetune": "final_evaluation_results/cub_seed{seed}_sscbm_finetune",
    "oversampling": "final_evaluation_results/cub_seed{seed}_oversampling",
    "reweighting": "final_evaluation_results/cub_seed{seed}_reweighting",
    "class_balanced_loss": "final_evaluation_results/cub_seed{seed}_class_balanced_loss",
    "feature_mixup": "final_evaluation_results/cub_seed{seed}_feature_mixup",
    "dcgfs_main": "final_evaluation_results/problem6_seed{seed}_dcgfs_target_score_w015",
    "dcgfs_best_v4": "final_evaluation_results/cub_seed{seed}_dcgfs_best_v4",
}

METHOD_NAMES = {
    "sscbm_finetune": "SSCBM finetune",
    "oversampling": "Oversampling",
    "reweighting": "Reweighting",
    "class_balanced_loss": "Class-balanced loss",
    "feature_mixup": "Feature mixup",
    "dcgfs_main": "D-CGFS main",
    "dcgfs_best_v4": "D-CGFS best v4",
}

METRICS = [
    "overall_a_acc",
    "macro_f1",
    "balanced_accuracy",
    "worst_class_acc",
    "selected_target_acc",
    "selected_base_acc",
    "target_to_base_rate",
    "overall_c_acc",
]


def percent(value):
    return float(value) * 100.0


def read_candidate_row(result_dir):
    path = Path(result_dir) / "model_summary.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if len(df) < 2:
        return None
    return df.iloc[1]


def build_detail_rows():
    rows = []
    for method_key, dir_template in METHOD_DIRS.items():
        for seed in SEEDS:
            result_dir = dir_template.format(seed=seed)
            candidate = read_candidate_row(result_dir)
            row = {
                "dataset": "CUB",
                "method_key": method_key,
                "method": METHOD_NAMES[method_key],
                "seed": seed,
                "status": "done" if candidate is not None else "pending",
                "result_dir": result_dir,
            }
            for metric in METRICS:
                row[metric] = percent(candidate[metric]) if candidate is not None else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def build_summary_rows(detail_df):
    rows = []
    for method_key, method_df in detail_df.groupby("method_key", sort=False):
        done = method_df[method_df["status"] == "done"]
        row = {
            "dataset": "CUB",
            "method_key": method_key,
            "method": METHOD_NAMES[method_key],
            "n_done": int(len(done)),
            "n_expected": len(SEEDS),
        }
        for metric in METRICS:
            values = done[metric].dropna().astype(float).to_numpy()
            row[f"{metric}_mean"] = float(np.mean(values)) if len(values) else np.nan
            row[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    output_dir = Path("paper_tables")
    output_dir.mkdir(parents=True, exist_ok=True)

    detail = build_detail_rows()
    summary = build_summary_rows(detail)

    detail_path = output_dir / "cub_broad_baseline_seed_detail.csv"
    summary_path = output_dir / "cub_broad_baseline_seed_summary.csv"

    detail.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(f"Saved detail to {detail_path}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
