"""Render the CUB supplement from four-seed summaries and within-seed contrasts."""
import argparse
import os
from pathlib import Path

from .common import ARMS, BUDGETS, METHOD_NAMES, PAIRS, SUBSETS, read_json, read_rows, require, sha

REPORT = "CUB_IMAGE_LEVEL_INTERVENTION_REPORT.md"
SCOPE_NAMES = {"all_selected": "All selected concepts", "proxy_agree": "Proxy agreement",
               "proxy_disagree": "Proxy disagreement"}
DESIGN = (
    "We evaluated four frozen methods at epoch 20 (1,500 updates) for each of four fine-tuning seeds "
    "from a common StageA0 initialization. VAL1196 contains 200 bird species and excludes duplicate "
    "image IDs 3310 and 10474. We mapped 112 native model slots to the original 312 CUB attributes "
    "by their training-time indices and verified the full ordered vocabulary against the release. "
    "Only binary image-level MTurk responses with certainty 4 (definitely) were eligible. Missing "
    "responses, lower certainties and conflicting certainty-4 responses were masked."
)
INTERVENTION = (
    "For each image and seed we ranked eligible slots by increasing absolute distance of the frozen B "
    "probability from 0.5, breaking ties by ascending native concept index. The four methods shared "
    "this order. At budgets 1, 3 and 5 we replaced up to that many probabilities with the image's "
    "binary annotations, retaining both context vectors, all other probabilities and the classifier. "
    "Images with no eligible concept kept their original prediction and counted in every task denominator. "
    "Only after selection did we partition the selected slots by agreement with the ground-truth "
    "species' inherited TRAIN-L600 proxy. Each diagnostic applied just its own slots to the original "
    "baseline, without refilling the budget."
)
METRICS = (
    "Concept accuracy pools valid image-slot decisions at probability >= 0.5. Concept macro-F1 averages "
    "the positive-state F1 over slots with at least one valid response, assigning zero to an undefined "
    "F1 denominator. Concept balanced accuracy averages the mean of sensitivity and specificity over "
    "slots with both states observed. Coverage uses all 1,196 x 112 image-slot pairs. Task macro-F1 "
    "uses all 200 classes with zero for an undefined denominator. Task balanced accuracy averages "
    "recall over classes with true-label support. All reported means are unweighted across FT0–FT3. "
    "SD is the sample standard deviation (divisor 3). Each paired difference subtracts the baseline "
    "within the same seed before aggregation."
)
LIMITS = (
    "The human annotations refer to the original image. The evaluated model uses a center crop. "
    "Inherited class proxies and the image annotations may share upstream CUB annotation sources. "
    "Uncertainty selection describes the eligible concepts chosen by B. All four seeds share the "
    "validation images and StageA0. These results describe frozen-model behavior under input "
    "replacement. Historical leakage and causal interpretability remain unresolved."
)

# Column headers are shared between the numerical report and the supplement.
CONCEPT = (("Concept acc.", "concept_accuracy_pct"), ("Concept macro-F1", "concept_macro_f1_pct"),
           ("Concept bal. acc.", "concept_balanced_accuracy_pct"))
TASK = (("Pre acc.", "pre_task_accuracy_pct"), ("Post acc.", "post_task_accuracy_pct"),
        ("Gain (pp)", "gain_pp"), ("Corrected", "corrected"), ("New errors", "new_errors"),
        ("Actual K", "actual_k"))
CLASS_METRICS = (("Pre macro-F1", "pre_task_macro_f1_pct"), ("Post macro-F1", "post_task_macro_f1_pct"),
                 ("Pre bal. acc.", "pre_balanced_accuracy_pct"), ("Post bal. acc.", "post_balanced_accuracy_pct"))
DIAGNOSTIC = (("Selected slots", "selected_slots"), ("Images touched", "supported_images"),
              ("Gain (pp)", "gain_pp"), ("Corrected", "corrected"), ("New errors", "new_errors"))
GAIN_NOTE = "Gain is post minus pre accuracy in percentage points. Corrected and new errors count images."
DIAG_NOTE = ("The two slot sets partition the original selection at each budget. An image may contribute to "
             "both diagnostics. Accuracy gains for the two separate interventions need not add to the joint gain.")


def number(v, digits=2, signed=False):
    if v is None or v == "":
        return "NA"
    return format(float(v), ("+" if signed else "") + f".{digits}f")


def estimate(mu, sd, signed=False):
    if mu is None or sd is None or mu == "" or sd == "":
        return "NA"
    return number(mu, signed=signed) + " ± " + number(sd)


def build_tables(summary, paired):
    values = {(r["scope"], int(r["k"]), r["method"]): r for r in summary}
    contrasts = {(r["scope"], int(r["k"]), r["target"], r["baseline"], r["metric"]): r for r in paired}

    def cells(row, columns):
        return [estimate(row[m+"_mean"], row[m+"_sd"], m == "gain_pp") for _,m in columns]

    def table(title, note, left, columns, rows):
        return title, note, [*left, *(h for h,_ in columns)], rows

    tables = [table("Image-level concept prediction", "Percentages on the common certainty-4 mask.",
                    ["Method"], CONCEPT, [[METHOD_NAMES[a], *cells(values["concept",0,a], CONCEPT)] for a in ARMS])]
    for title,note,cols in (("Task accuracy after image-level intervention", GAIN_NOTE, TASK),
                            ("Class-averaged task metrics", "All entries are percentages.", CLASS_METRICS)):
        rows = [[METHOD_NAMES[a], str(k), *cells(values["all_selected",k,a], cols)] for a in ARMS for k in BUDGETS]
        tables.append(table(title, note, ["Method","K"], cols, rows))
    for group in SUBSETS[1:]:
        rows = [[METHOD_NAMES[a], str(k), *cells(values[group,k,a], DIAGNOSTIC)] for a in ARMS for k in BUDGETS]
        tables.append(table(SCOPE_NAMES[group] + " among preselected concepts", DIAG_NOTE, ["Method","K"], DIAGNOSTIC, rows))
    delta_rows = []
    for target,base in PAIRS:
        for k in BUDGETS:
            row = [METHOD_NAMES[target] + " minus " + METHOD_NAMES[base], str(k)]
            for group in SUBSETS:
                d = contrasts[group,k,target,base,"gain_pp"]
                row.append(estimate(d["mean"], d["sample_sd"], signed=True))
            delta_rows.append(row)
    tables.append(("Paired differences in intervention gain",
                   "Positive values indicate a larger gain for the first method. Units are percentage points.",
                   ["Contrast","K","All selected","Proxy agree","Proxy disagree"],delta_rows))
    return tables


def tex_text(value):
    replacements = {"%": r"\%", "_": r"\_", "&": r"\&", "±": r"$\pm$", "–": "--",
                    ">=": r"$\geq$", " x ": r" $\times$ "}
    for original, replacement in replacements.items():
        value = value.replace(original,replacement)
    return value


def tex_table(title, note, headings, rows, index):
    # These fragments use the standard LaTeX table environments and fit a CVPR two-column page.
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{" + tex_text(title + ". " + note + " Entries are four-seed means with sample SD.") + "}",
             r"\label{tab:cub-image-intervention-" + str(index) + "}",
             r"\begin{tabular}{l" + "r"*(len(headings)-1) + "}", r"\hline",
             " & ".join(map(tex_text,headings)) + r" \\", r"\hline"]
    lines.extend(" & ".join(map(tex_text,row)) + r" \\" for row in rows)
    lines.extend([r"\hline", r"\end{tabular}",r"\end{table*}"])
    return "\n".join(lines)


def draw_curve(path, summary):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    values = {(r["scope"],int(r["k"]),r["method"]):r for r in summary}
    colors = ("#234c75", "#915417", "#18794e", "#95416e")
    markers = ("o","s","^","D")
    fig, axes = plt.subplots(1,3,figsize=(9,3.2),sharey=True)
    for ax,group in zip(axes,SUBSETS):
        ax.axhline(0,color="#777777",lw=.8,ls="--")
        for arm,color,marker in zip(ARMS,colors,markers):
            rows = [values[group,k,arm] for k in BUDGETS]
            ax.errorbar(BUDGETS,[float(r["gain_pp_mean"]) for r in rows],
                        yerr=[float(r["gain_pp_sd"]) for r in rows],label=METHOD_NAMES[arm],
                        color=color,marker=marker,markerfacecolor="white",lw=1.2,ms=4,capsize=2)
        ax.set(title=SCOPE_NAMES[group],xlabel="Intervention budget K",xticks=BUDGETS,xlim=(.65,5.35))
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Task accuracy gain (pp)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.13,1,1))
    fig.savefig(path, format="pdf",bbox_inches="tight",metadata={"Title":"CUB image-level intervention"})
    plt.close(fig)


def publish(out, summary, paired, audit):
    require(audit["status"] == "COMPLETE" and len(audit["replay"]) == 16, "all 16 baseline replays required")
    tables = build_tables(summary, paired)
    counts = next(r for r in summary if r["scope"] == "concept" and r["method"] == "B")
    def count(m):
        return f'{int(float(counts[m+"_mean"])):,}'
    coverage = (f'The common mask covers {count("valid_slots")} of {count("possible_slots")} slots '
                f'({number(counts["coverage_pct_mean"])}%). {count("valid_images")} of {int(audit["images"]):,} images '
                f'contribute at least one annotation. {count("macro_f1_concepts")} concepts contribute to macro-F1 '
                f'and {count("balanced_accuracy_concepts")} to balanced accuracy. '
                f'{audit["certainty4_conflicting_slots"]} image-slot pairs had conflicting certainty-4 responses.')
    checks = list(audit["replay"].values())
    replay = (f'For all 16 checkpoints, every pre-intervention class prediction and thresholded concept decision '
              f'matched the archived unified CPU evaluation on VAL1196. Maximum absolute differences were '
              f'{max(r["max_abs_logits"] for r in checks):.3g} for logits and '
              f'{max(r["max_abs_probabilities"] for r in checks):.3g} for concept probabilities.')
    gain = {(r["target"],r["baseline"],int(r["k"])):r["mean"] for r in paired
            if r["scope"] == "all_selected" and r["metric"] == "gain_pp"}
    def gains(arm, baseline):
        return ", ".join(number(gain[arm,baseline,k], signed=True) for k in BUDGETS)
    findings = ("At budgets 1, 3 and 5, respectively, the four-seed mean paired differences in task accuracy "
                f"gain for C3T Top-1 were {gains('D','B')} pp relative to B and {gains('D','C')} pp relative to C. "
                f"For C3T Top-3 the differences were {gains('M','B')} pp relative to B and "
                f"{gains('M','C')} pp relative to C. Positive values indicate larger gains for C3T.")
    md = ["# Image-level concept intervention with original CUB annotations", DESIGN, INTERVENTION,
          "## Intervention results", findings, "## Coverage and replay", coverage, replay, "## Metrics", METRICS]
    tex = [r"\paragraph{Image-level concept intervention with original CUB annotations.} " + tex_text(DESIGN),
           tex_text(INTERVENTION), tex_text(METRICS), tex_text(coverage + " " + replay),
           r"\paragraph{Results.} " + tex_text(findings)]
    for i,(title,note,head,rows) in enumerate(tables,1):
        md.extend(["## " + title, note + " Entries are mean ± sample SD.",
                   "\n".join(["| "+" | ".join(head)+" |", "| "+" | ".join(["---"]*len(head))+" |",
                              *["| "+" | ".join(row)+" |" for row in rows]])])
        tex.append(tex_table(title,note,head,rows,i))
    md.extend(["## Interpretation",LIMITS,
               "Per-seed values, four-seed summaries and same-seed contrasts for every metric and diagnostic "
               "are in `metrics_per_seed.csv`, `metrics_summary.csv` and `paired_comparisons.csv`. "
               "The paired CSV includes all six method pairs. "
               "`concept_support.csv` lists valid positives and negatives for each native slot. "
               "`selected_concepts.csv` records each image's ordered eligible selections per seed with -1 for "
               "unfilled positions. In the CSV files D denotes C3T Top-1 and M denotes C3T Top-3. "
               "`audit.json` records the data and checkpoint identities and replay discrepancies.",
               "![Accuracy gain across fixed budgets, with error bars showing sample SD](intervention_curve.pdf)"])
    tex.append(r"\paragraph{Scope of inference.} " + tex_text(LIMITS))
    tex.extend([r"\begin{figure*}[t]" + "\n" + r"\centering" + "\n"
                + r"\includegraphics[width=0.95\textwidth]{intervention_curve.pdf}" + "\n"
                + r"\caption{Change in task accuracy after replacing the selected probabilities with the "
                  r"original image annotations. The panels give the joint intervention and its two proxy "
                  r"diagnostics. Error bars show one sample standard deviation over four fine-tuning seeds.}" + "\n"
                + r"\label{fig:cub-image-intervention}" + "\n" + r"\end{figure*}"])
    (out/REPORT).write_text("\n\n".join(md)+"\n",encoding="utf-8")
    (out/"image_level_intervention.tex").write_text("\n\n".join(tex)+"\n",encoding="utf-8")
    draw_curve(out/"intervention_curve.pdf",summary)


def main():
    parser = argparse.ArgumentParser(description="Rebuild the English report, LaTeX and PDF from a completed run.")
    parser.add_argument("--from-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    src, out = args.from_dir.resolve(), args.output_dir.resolve()
    audit = read_json(src/"audit.json")
    for name in ("metrics_summary.csv","paired_comparisons.csv"):
        require(sha(src/name)==audit["artifact_sha256"][name], "modified input: " + name)
    require(not out.exists(), "choose a new report directory")
    out.mkdir(parents=True,exist_ok=False)
    os.environ["MPLCONFIGDIR"] = str(out/"runtime/matplotlib")
    publish(out,read_rows(src/"metrics_summary.csv"),read_rows(src/"paired_comparisons.csv"),audit)


if __name__ == "__main__":
    main()
