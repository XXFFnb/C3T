"""Validate complete fixed-seed results and export summaries, paired deltas, LaTeX and plots."""

import argparse
import csv
import itertools
import math
import os
import statistics
from pathlib import Path


GROUPS = {
    "P0": ("B", "C", "D", "M"),
    "P1": ("B", "C", "C3T-Top3", "Margin-Native", "Margin-Detached"),
    "P2": ("F0", "F0+C3T", "B", "M"),
}
SEEDS = (0, 1, 2, 3)
METRICS = ("Overall", "Macro_F1", "Balanced", "Worst",
           "Concept_Accuracy", "Concept_Macro_F1", "Polarity_Accuracy",
           "Polarity_Macro_F1", "Polarity_R_align")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def exact_sign_test_p(differences):
    signs = [value for value in differences if value != 0]
    count = len(signs)
    if count == 0:
        return 1.0
    positives = sum(value > 0 for value in signs)
    tail = min(positives, count - positives)
    return min(1.0, 2 * sum(math.comb(count, index) for index in range(tail + 1)) / (2 ** count))


def run(group, inputs, output):
    expected_arms = GROUPS[group]
    rows = []
    for path in inputs:
        rows.extend(read_csv(path))
    if not rows:
        raise ValueError("no result rows supplied")
    key_rows = {}
    for row in rows:
        arm = row.get("arm", "")
        seed = int(row.get("seed", row.get("finetune_seed", -1)))
        epoch = int(row.get("epoch", 20))
        updates = int(row.get("updates", row.get("optimizer_updates", 1500)))
        if epoch != 20 or updates != 1500:
            raise ValueError(f"non-fixed endpoint in {arm}/FT{seed}: epoch={epoch}, updates={updates}")
        if arm not in expected_arms or seed not in SEEDS:
            raise ValueError(f"unexpected endpoint: {arm}/FT{seed}")
        key = (arm, seed)
        if key in key_rows:
            raise ValueError(f"duplicate endpoint {arm}/FT{seed}")
        parsed = {name: float(row[name]) for name in METRICS if row.get(name, "") != ""}
        if any(not math.isfinite(value) for value in parsed.values()):
            raise ValueError(f"nonfinite metric found for {arm}/FT{seed}")
        for required in ("Overall", "Macro_F1", "Balanced", "Worst",
                         "Concept_Accuracy", "Concept_Macro_F1"):
            if row.get(required, "") == "":
                raise ValueError(f"required metric {required} is empty for {arm}/FT{seed}")
        key_rows[key] = parsed
    missing = [(arm, seed) for arm in expected_arms for seed in SEEDS if (arm, seed) not in key_rows]
    if missing:
        raise ValueError("incomplete fixed-seed result matrix: " + ", ".join(f"{a}/FT{s}" for a, s in missing))
    metric_names = [name for name in METRICS
                    if all(name in value for value in key_rows.values())]
    output.mkdir(parents=True, exist_ok=False)
    source_fields = list(dict.fromkeys(field for row in rows for field in row))
    ordered_rows = sorted(rows, key=lambda row: (expected_arms.index(row.get("arm", "")),
                                                int(row.get("seed", row.get("finetune_seed", -1)))))
    per_seed = [dict(row, arm=row.get("arm", ""),
        seed=int(row.get("seed", row.get("finetune_seed", -1))), epoch=20, updates=1500)
        for row in ordered_rows]
    per_seed_fields = list(dict.fromkeys([*source_fields, "arm", "seed", "epoch", "updates"]))
    write_csv(output / "per_seed.csv", per_seed, per_seed_fields)
    summaries = []
    for arm in expected_arms:
        arm_rows = [key_rows[(arm, seed)] for seed in SEEDS]
        record = {"arm": arm, "n_seeds": 4}
        for metric in metric_names:
            mean, sd = mean_sd([item[metric] for item in arm_rows])
            record[metric + "_mean"] = mean
            record[metric + "_sample_sd"] = sd
        summaries.append(record)
    write_csv(output / "mean_sample_sd.csv", summaries, list(summaries[0]))

    paired = []
    for candidate, reference in itertools.permutations(expected_arms, 2):
        for metric in metric_names:
            differences = [key_rows[(candidate, seed)][metric] - key_rows[(reference, seed)][metric]
                           for seed in SEEDS]
            average, sd = mean_sd(differences)
            nonzero = [value for value in differences if value != 0]
            t_statistic = (average / (sd / math.sqrt(len(differences))) if sd else
                           (0.0 if average == 0 else math.copysign(math.inf, average)))
            paired.append({"candidate": candidate, "reference": reference, "metric": metric,
                           "n_pairs": 4, "mean_delta": average, "sample_sd_delta": sd,
                           "positive_pairs": sum(value > 0 for value in differences),
                           "exact_sign_test_nonzero_pairs": len(nonzero),
                           "exact_two_sided_sign_test_p": exact_sign_test_p(differences),
                           "paired_t_statistic_descriptive": t_statistic,
                           "paired_differences": ";".join(f"{value:.10g}" for value in differences)})
    write_csv(output / "paired_differences.csv", paired, list(paired[0]))
    interaction_summary = []
    if group == "P2":
        interaction_rows = []
        for metric in metric_names:
            no_dino = [key_rows[("F0+C3T", seed)][metric] - key_rows[("F0", seed)][metric]
                       for seed in SEEDS]
            with_dino = [key_rows[("M", seed)][metric] - key_rows[("B", seed)][metric]
                         for seed in SEEDS]
            interaction = [right - left for left, right in zip(no_dino, with_dino)]
            for seed, without_adapter, with_adapter, difference in zip(
                    SEEDS, no_dino, with_dino, interaction):
                interaction_rows.append(dict(seed=seed, metric=metric,
                    gain_without_DINO=without_adapter, gain_with_DINO=with_adapter,
                    interaction=difference))
            mean, sd = mean_sd(interaction)
            interaction_summary.append(dict(metric=metric, n_seeds=4, mean=mean,
                sample_sd=sd, positive_interactions=sum(value > 0 for value in interaction),
                exact_two_sided_sign_test_p=exact_sign_test_p(interaction),
                per_seed_interaction=";".join(f"{value:.10g}" for value in interaction)))
        write_csv(output / "factorial_interaction_per_seed.csv", interaction_rows,
                  list(interaction_rows[0]))
        write_csv(output / "factorial_interaction_mean_sample_sd.csv", interaction_summary,
                  list(interaction_summary[0]))
        interaction_tex = [r"\begin{tabular}{lrrr}", r"\toprule",
            r"Metric & No-DINO gain & DINO gain & Interaction (mean $\pm$ SD) \\", r"\midrule"]
        for metric in metric_names:
            no_dino = [key_rows[("F0+C3T", seed)][metric] - key_rows[("F0", seed)][metric]
                       for seed in SEEDS]
            with_dino = [key_rows[("M", seed)][metric] - key_rows[("B", seed)][metric]
                         for seed in SEEDS]
            mean_no, sd_no = mean_sd(no_dino)
            mean_with, sd_with = mean_sd(with_dino)
            summary = next(row for row in interaction_summary if row["metric"] == metric)
            metric_label = metric.replace("_", r"\_")
            interaction_tex.append(
                f"{metric_label} & {100*mean_no:.2f} $\\pm$ {100*sd_no:.2f} "
                f"& {100*mean_with:.2f} $\\pm$ {100*sd_with:.2f} "
                f"& {100*summary['mean']:.2f} $\\pm$ {100*summary['sample_sd']:.2f} " + r"\\")
        interaction_tex += [r"\bottomrule", r"\end{tabular}", ""]
        (output / "factorial_interaction.tex").write_text("\n".join(interaction_tex), encoding="utf-8")
    latex_metrics = [metric.replace("_", "\\_") for metric in metric_names]
    latex = [r"\begin{tabular}{ll" + "r" * (2 * len(metric_names)) + "}",
             r"\toprule", "Arm & Seeds & " + " & ".join(
                 f"{metric} & SD" for metric in latex_metrics) + r" \\", r"\midrule"]
    for row in summaries:
        values = " & ".join(f"{100*row[m+'_mean']:.2f} & {100*row[m+'_sample_sd']:.2f}" for m in metric_names)
        latex.append(f"{row['arm']} & 4 & {values} " + r"\\")
    latex += [r"\bottomrule", r"\end{tabular}", ""]
    (output / "table.tex").write_text("\n".join(latex), encoding="utf-8")
    conclusion = [f"# {group} Fixed-Seed Results", "",
                  "All four FT seeds are included. Values use epoch 20 and 1500 updates.",
                  "Seeds share the StageA initialization where specified and are not independent pretraining runs.",
                  "No checkpoint or seed selection was applied by this summarizer.", "",
                  "Results are descriptive. Paired differences are reported per seed and as mean plus sample SD.", ""]
    if "Overall" in metric_names:
        overall_mean = {row["arm"]: row["Overall_mean"] for row in summaries}
        overall_sd = {row["arm"]: row["Overall_sample_sd"] for row in summaries}
        conclusion += ["## Overall accuracy", ""]
        for arm in expected_arms:
            conclusion.append(f"- {arm}: {100*overall_mean[arm]:.2f} ± {100*overall_sd[arm]:.2f}%")
        conclusion.append("")
        if group == "P0":
            comparisons = (("M", "B"), ("M", "C"))
            conclusion.append("P0 strict-protocol criterion requires positive mean M-minus-B and M-minus-C Overall deltas, with at least three positive paired seeds for each contrast.")
        elif group == "P1":
            comparisons = (("C3T-Top3", "Margin-Native"), ("C3T-Top3", "Margin-Detached"))
            conclusion.append("P1 distinguishes C3T from both margin controls only when both Overall contrasts favor C3T on mean paired delta and at least three of four seeds.")
        else:
            comparisons = (("F0+C3T", "F0"), ("M", "B"))
            conclusion.append("P2 reports the native and DINO C3T effects separately. A positive effect requires positive mean paired delta and at least three positive seeds. The interaction is descriptive.")
        conclusion.append("")
        for candidate, reference in comparisons:
            differences = [key_rows[(candidate, seed)]["Overall"] - key_rows[(reference, seed)]["Overall"]
                           for seed in SEEDS]
            mean, sd = mean_sd(differences)
            conclusion.append(f"- {candidate} − {reference}: {100*mean:.2f} ± {100*sd:.2f} percentage points; positive pairs {sum(value > 0 for value in differences)}/4")
        if group == "P2":
            conclusion.append("")
            overall_interaction = next(row for row in interaction_summary if row["metric"] == "Overall")
            conclusion.append(f"- DINO interaction: {100*overall_interaction['mean']:.2f} ± {100*overall_interaction['sample_sd']:.2f} percentage points")
        conclusion.append("")
    (output / "CONCLUSION.md").write_text("\n".join(conclusion), encoding="utf-8")
    try:
        matplotlib_config = output / ".cache" / "matplotlib"
        matplotlib_config.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))
        import matplotlib.pyplot as plt
        primary = "Overall" if "Overall" in metric_names else metric_names[0]
        fig, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        x = range(len(expected_arms))
        means = [row[primary + "_mean"] * 100 for row in summaries]
        errors = [row[primary + "_sample_sd"] * 100 for row in summaries]
        axis.bar(x, means, yerr=errors, capsize=4, color="#2878A0", edgecolor="#1E3340")
        axis.set_xticks(list(x), expected_arms)
        axis.set_ylabel(primary.replace("_", " ") + " (%)")
        axis.set_title(f"{group} fixed epoch-20 results, mean +/- sample SD")
        axis.grid(True, axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        fig.savefig(output / "primary_metric.png", dpi=180)
        plt.close(fig)
    except ImportError:
        (output / "PLOT_NOT_CREATED.txt").write_text("matplotlib is unavailable. CSV and LaTeX outputs are complete.\n")
    return len(per_seed), len(paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=tuple(GROUPS), required=True)
    parser.add_argument("--input", type=Path, action="append", required=True,
                        help="per-arm CSV with arm, seed, epoch, updates and available metric columns")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.group, args.input, args.output))


if __name__ == "__main__":
    main()
