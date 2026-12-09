import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_seed_statistics import summarize_detail_csv


METRICS = [
    "overall_a_acc",
    "overall_c_acc",
    "macro_f1",
    "balanced_accuracy",
    "worst_class_acc",
    "selected_target_acc",
    "selected_base_acc",
    "target_to_base_rate",
]


def percent(value):
    return float(value) * 100.0


def read_model_summary(seed: int, result_dir: Path):
    path = result_dir / "model_summary.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    df = pd.read_csv(path)
    if len(df) < 2:
        raise ValueError(f"{path} should contain baseline and D-CGFS rows")
    baseline = df.iloc[0]
    dcgfs = df.iloc[1]
    row = {"seed": seed}
    for metric in METRICS:
        base_value = percent(baseline[metric])
        dcgfs_value = percent(dcgfs[metric])
        row[f"base_{metric}"] = base_value
        row[f"dcgfs_{metric}"] = dcgfs_value
        row[f"delta_{metric}"] = dcgfs_value - base_value
    return row


def make_summary(detail_df: pd.DataFrame):
    records = []
    for metric in METRICS:
        base = detail_df[f"base_{metric}"].astype(float).to_numpy()
        dcgfs = detail_df[f"dcgfs_{metric}"].astype(float).to_numpy()
        delta = detail_df[f"delta_{metric}"].astype(float).to_numpy()
        records.append(
            {
                "metric": metric,
                "base_mean": float(np.mean(base)),
                "base_std": float(np.std(base, ddof=1)) if len(base) > 1 else 0.0,
                "dcgfs_mean": float(np.mean(dcgfs)),
                "dcgfs_std": float(np.std(dcgfs, ddof=1)) if len(dcgfs) > 1 else 0.0,
                "delta_mean": float(np.mean(delta)),
                "delta_std": float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.0,
            }
        )
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description="Collect seed sweep model_summary.csv files.")
    parser.add_argument("--dataset", required=True, help="Dataset label written to CI output, e.g. AwA2 or PBC.")
    parser.add_argument(
        "--result",
        action="append",
        required=True,
        help="Seed result in the form SEED:final_evaluation_results/dir",
    )
    parser.add_argument("--detail-output", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--ci-output", required=True)
    args = parser.parse_args()

    rows = []
    for item in args.result:
        seed_text, path_text = item.split(":", 1)
        rows.append(read_model_summary(int(seed_text), Path(path_text)))
    detail = pd.DataFrame(rows).sort_values("seed")

    detail_path = Path(args.detail_output)
    summary_path = Path(args.summary_output)
    ci_path = Path(args.ci_output)
    detail_path.parent.mkdir(parents=True, exist_ok=True)

    detail.to_csv(detail_path, index=False)
    make_summary(detail).to_csv(summary_path, index=False)
    summarize_detail_csv(args.dataset, detail_path).to_csv(ci_path, index=False)

    print(f"Saved detail to {detail_path}")
    print(f"Saved summary to {summary_path}")
    print(f"Saved CI statistics to {ci_path}")


if __name__ == "__main__":
    main()
