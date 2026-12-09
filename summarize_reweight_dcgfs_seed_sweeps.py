from pathlib import Path

import numpy as np
import pandas as pd


SEEDS = [0, 1, 2, 3, 4]

DATASET_SPECS = [
    (
        "CUB",
        {
            "reweighting": "final_evaluation_results/cub_seed{seed}_reweighting",
            "dcgfs_main": "final_evaluation_results/problem6_seed{seed}_dcgfs_target_score_w015",
        },
    ),
    (
        "AwA2",
        {
            "reweighting": "final_evaluation_results/awa2_seed{seed}_reweighting",
            "dcgfs_main": "final_evaluation_results/awa2_seed{seed}_dcgfs_target_score_w015",
        },
    ),
    (
        "PBC",
        {
            "reweighting": "final_evaluation_results/pbc_seed{seed}_reweighting",
            "dcgfs_main": "final_evaluation_results/pbc_seed{seed}_dcgfs_target_score_w015",
        },
    ),
    (
        "7pt",
        {
            "reweighting": "final_evaluation_results/7pt_seed{seed}_reweighting",
            "dcgfs_main": "final_evaluation_results/7pt_seed{seed}_dcgfs_target_score_w015",
        },
    ),
]

METHOD_NAMES = {
    "reweighting": "Reweighting",
    "dcgfs_main": "D-CGFS main",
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
    for dataset, method_dirs in DATASET_SPECS:
        for method_key, dir_template in method_dirs.items():
            for seed in SEEDS:
                result_dir = dir_template.format(seed=seed)
                candidate = read_candidate_row(result_dir)
                row = {
                    "dataset": dataset,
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
    grouped = detail_df.groupby(["dataset", "method_key"], sort=False)
    for (dataset, method_key), method_df in grouped:
        done = method_df[method_df["status"] == "done"]
        row = {
            "dataset": dataset,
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


def build_delta_rows(detail_df):
    rows = []
    for dataset, dataset_df in detail_df.groupby("dataset", sort=False):
        reweight = dataset_df[dataset_df["method_key"] == "reweighting"].set_index("seed")
        dcgfs = dataset_df[dataset_df["method_key"] == "dcgfs_main"].set_index("seed")
        common_seeds = [
            seed
            for seed in SEEDS
            if seed in reweight.index
            and seed in dcgfs.index
            and reweight.loc[seed, "status"] == "done"
            and dcgfs.loc[seed, "status"] == "done"
        ]
        row = {
            "dataset": dataset,
            "comparison": "D-CGFS main - Reweighting",
            "n_done": len(common_seeds),
            "n_expected": len(SEEDS),
        }
        for metric in METRICS:
            values = np.array(
                [float(dcgfs.loc[seed, metric]) - float(reweight.loc[seed, metric]) for seed in common_seeds],
                dtype=float,
            )
            row[f"delta_{metric}_mean"] = float(np.mean(values)) if len(values) else np.nan
            row[f"delta_{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    output_dir = Path("paper_tables")
    output_dir.mkdir(parents=True, exist_ok=True)

    detail = build_detail_rows()
    summary = build_summary_rows(detail)
    delta = build_delta_rows(detail)

    detail_path = output_dir / "reweight_dcgfs_seed_detail.csv"
    summary_path = output_dir / "reweight_dcgfs_seed_summary.csv"
    delta_path = output_dir / "reweight_dcgfs_seed_delta_summary.csv"

    detail.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)
    delta.to_csv(delta_path, index=False)

    print(f"Saved detail to {detail_path}")
    print(f"Saved summary to {summary_path}")
    print(f"Saved delta summary to {delta_path}")


if __name__ == "__main__":
    main()
