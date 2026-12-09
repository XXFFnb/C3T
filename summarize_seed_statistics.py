import argparse
from pathlib import Path

import numpy as np
import pandas as pd


METRIC_ZH = {
    "overall_a_acc": "整体任务准确率",
    "overall_c_acc": "整体概念准确率",
    "macro_f1": "Macro-F1",
    "balanced_accuracy": "Balanced Acc",
    "worst_class_acc": "最差类别准确率",
    "selected_target_acc": "自动弱势目标类准确率",
    "selected_base_acc": "自动基座类准确率",
    "target_to_base_rate": "目标类错分为基座类比例",
}


def t_critical_95(n: int) -> float:
    # Two-sided 95% t critical values for the small n used here.
    table = {
        2: 12.706,
        3: 4.303,
        4: 3.182,
        5: 2.776,
        6: 2.571,
        7: 2.447,
        8: 2.365,
        9: 2.306,
        10: 2.262,
    }
    return table.get(n, 1.96)


def paired_t_pvalue_approx(delta_values: np.ndarray) -> tuple[float, str]:
    n = len(delta_values)
    if n < 2:
        return np.nan, "n<2"
    std = float(np.std(delta_values, ddof=1))
    if std == 0:
        return np.inf, "all deltas identical; p-value not estimated"
    t_value = float(np.mean(delta_values) / (std / np.sqrt(n)))
    # Avoid adding scipy as a dependency. Report t-statistic and require scipy/R for exact p.
    return t_value, "exact p-value not computed; report t-statistic or compute with scipy/R"


def summarize_detail_csv(dataset: str, detail_path: Path) -> pd.DataFrame:
    df = pd.read_csv(detail_path)
    n = len(df)
    tcrit = t_critical_95(n)
    records = []
    for metric, metric_zh in METRIC_ZH.items():
        base = df[f"base_{metric}"].astype(float).to_numpy()
        dcgfs = df[f"dcgfs_{metric}"].astype(float).to_numpy()
        delta = df[f"delta_{metric}"].astype(float).to_numpy()
        delta_std = float(np.std(delta, ddof=1)) if n > 1 else 0.0
        delta_se = delta_std / np.sqrt(n) if n > 1 else 0.0
        delta_ci = tcrit * delta_se if n > 1 else 0.0
        t_value, note = paired_t_pvalue_approx(delta)
        records.append(
            {
                "dataset": dataset,
                "metric": metric,
                "metric_zh": metric_zh,
                "n_seeds": n,
                "base_mean": float(np.mean(base)),
                "base_std": float(np.std(base, ddof=1)) if n > 1 else 0.0,
                "dcgfs_mean": float(np.mean(dcgfs)),
                "dcgfs_std": float(np.std(dcgfs, ddof=1)) if n > 1 else 0.0,
                "delta_mean": float(np.mean(delta)),
                "delta_std": delta_std,
                "delta_ci95_half_width": delta_ci,
                "delta_ci95_low": float(np.mean(delta) - delta_ci),
                "delta_ci95_high": float(np.mean(delta) + delta_ci),
                "paired_t_stat": t_value,
                "stat_note": note,
            }
        )
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description="Summarize multi-seed D-CGFS results with 95% CI.")
    parser.add_argument("--output", default="paper_tables/seed_statistics_with_ci.csv")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[
            "CUB:paper_tables/cub_seed_sweep_detail.csv",
            "AwA2:paper_tables/awa2_seed_sweep_detail.csv",
            "PBC:paper_tables/pbc_seed_sweep_detail.csv",
            "7pt:paper_tables/7pt_seed_sweep_detail.csv",
        ],
        help="Items of the form DATASET:path/to/detail.csv",
    )
    args = parser.parse_args()

    frames = []
    for item in args.inputs:
        dataset, path = item.split(":", 1)
        frames.append(summarize_detail_csv(dataset, Path(path)))
    out = pd.concat(frames, ignore_index=True)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Saved seed statistics to {out_path}")


if __name__ == "__main__":
    main()
