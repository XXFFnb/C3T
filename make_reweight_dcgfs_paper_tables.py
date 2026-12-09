from pathlib import Path

import pandas as pd


SUMMARY_PATH = Path("paper_tables/reweight_dcgfs_seed_summary.csv")
DELTA_PATH = Path("paper_tables/reweight_dcgfs_seed_delta_summary.csv")
OUTPUT_MD = Path("paper_tables/reweight_dcgfs_paper_tables.md")
OUTPUT_TEX = Path("paper_tables/reweight_dcgfs_main_table.tex")

MAIN_DATASETS = ["CUB", "AwA2", "PBC"]
APPENDIX_DATASETS = ["7pt"]
METRICS = [
    ("overall_a_acc", "Overall"),
    ("macro_f1", "Macro-F1"),
    ("balanced_accuracy", "Bal. Acc."),
    ("worst_class_acc", "Worst"),
    ("overall_c_acc", "Concept"),
]


def fmt_mean_std(mean, std):
    return f"{mean:.2f} $\\pm$ {std:.2f}"


def fmt_delta(delta):
    return f"{delta:+.2f}"


def load_tables():
    summary = pd.read_csv(SUMMARY_PATH)
    delta = pd.read_csv(DELTA_PATH)
    return summary, delta


def method_row(summary, dataset, method_key):
    rows = summary[(summary["dataset"] == dataset) & (summary["method_key"] == method_key)]
    if rows.empty:
        raise ValueError(f"Missing summary row for {dataset}/{method_key}")
    return rows.iloc[0]


def delta_row(delta, dataset):
    rows = delta[delta["dataset"] == dataset]
    if rows.empty:
        raise ValueError(f"Missing delta row for {dataset}")
    return rows.iloc[0]


def build_markdown_table(summary, delta, datasets):
    headers = ["Dataset", "Method"] + [name for _, name in METRICS]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for dataset in datasets:
        for method_key, method_name in [("reweighting", "Reweighting"), ("dcgfs_main", "D-CGFS")]:
            row = method_row(summary, dataset, method_key)
            values = [
                fmt_mean_std(row[f"{metric}_mean"], row[f"{metric}_std"])
                for metric, _ in METRICS
            ]
            lines.append("| " + " | ".join([dataset, method_name] + values) + " |")
        drow = delta_row(delta, dataset)
        values = [fmt_delta(drow[f"delta_{metric}_mean"]) for metric, _ in METRICS]
        lines.append("| " + " | ".join([dataset, "$\\Delta$", *values]) + " |")
    return "\n".join(lines)


def build_latex_table(summary, delta, datasets):
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Five-seed comparison against the reweighting baseline. Values are mean $\\pm$ std in percentage points; $\\Delta$ denotes D-CGFS minus Reweighting.}",
        "\\label{tab:reweight-dcgfs-main}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Dataset & Method & Overall & Macro-F1 & Bal. Acc. & Worst & Concept \\\\",
        "\\midrule",
    ]
    for dataset_idx, dataset in enumerate(datasets):
        if dataset_idx:
            lines.append("\\midrule")
        for method_key, method_name in [("reweighting", "Reweighting"), ("dcgfs_main", "D-CGFS")]:
            row = method_row(summary, dataset, method_key)
            values = [
                fmt_mean_std(row[f"{metric}_mean"], row[f"{metric}_std"])
                for metric, _ in METRICS
            ]
            lines.append(f"{dataset} & {method_name} & " + " & ".join(values) + " \\\\")
        drow = delta_row(delta, dataset)
        values = [fmt_delta(drow[f"delta_{metric}_mean"]) for metric, _ in METRICS]
        lines.append(f"{dataset} & $\\Delta$ & " + " & ".join(values) + " \\\\")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table}",
        ]
    )
    return "\n".join(lines)


def build_claim_text():
    return """# Reweighting vs. D-CGFS 五随机种子结果

## 推荐主表范围

主文建议使用 CUB、AwA2、PBC 三个数据集。7pt 不建议放进“强基线全面对比”的主表结论中，因为 D-CGFS 提升 overall/target，但明显降低 macro-F1、balanced accuracy 和 worst-class accuracy。

## 可写入论文的收紧表述

D-CGFS is not positioned as a universal replacement for class reweighting. Instead, it is a concept-guided feature-space augmentation strategy that is complementary to standard imbalance learning. Across CUB, AwA2, and PBC, D-CGFS matches or improves the reweighting baseline on overall accuracy and macro-F1, with particularly clear gains on AwA2 and near-saturated performance on PBC. On 7pt, D-CGFS improves overall accuracy but hurts macro-F1 and balanced accuracy, suggesting that small medical datasets require stronger class-balancing constraints.

## 中文论文表述

D-CGFS 不应表述为“全面优于 reweighting/class-balanced loss”。更准确的结论是：D-CGFS 是一种概念引导的特征空间弱类增强方法，在 CUB、AwA2 和 PBC 上相对 reweighting 保持或提升整体性能，其中 AwA2 的整体准确率、Macro-F1 和概念准确率提升最明确；PBC 已接近饱和，主要证明方法不会破坏性能。7pt 上 D-CGFS 提升 overall，但降低 macro-F1、balanced accuracy 和 worst-class accuracy，应作为限制性结果或附录分析。
"""


def main():
    summary, delta = load_tables()
    main_md = build_markdown_table(summary, delta, MAIN_DATASETS)
    appendix_md = build_markdown_table(summary, delta, APPENDIX_DATASETS)
    latex = build_latex_table(summary, delta, MAIN_DATASETS)

    OUTPUT_MD.write_text(
        build_claim_text()
        + "\n## 主文推荐表：CUB / AwA2 / PBC\n\n"
        + main_md
        + "\n\n## 附录或限制性结果：7pt\n\n"
        + appendix_md
        + "\n",
        encoding="utf-8",
    )
    OUTPUT_TEX.write_text(latex + "\n", encoding="utf-8")

    print(f"Saved markdown table to {OUTPUT_MD}")
    print(f"Saved LaTeX table to {OUTPUT_TEX}")


if __name__ == "__main__":
    main()
