"""Typeset existing CUB result tables and package their numerical sources."""

import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INSERT = HERE / "c3t_additions"
POL = ROOT / "cub_heldout_polarity/runs/stagea0_ft0123"
AUD = ROOT / "cub_data_integrity/runs/audit_v1"
VAL = ROOT / "cub_val1196/runs/sensitivity_v1"
INT = ROOT / "cub_concept_intervention/runs/stagea0_ft0123"
PARTS = ("VAL1198", "VAL1197", "VAL1196")
REFS = ("fixed_B_Top1", "fixed_B_Top3")
METHODS = ("B", "C", "D", "M")
PAIRS = ("D-B", "M-B", "D-C", "M-C")
BUDGETS = ("1", "3", "5")
SEEDS = ("0", "1", "2", "3")


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(path, *fields):
    rows = records(path)
    result = {tuple(row[k] for k in fields): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate row keys in {path.name}")
    return result


def mathcell(value):
    return r"\(" + value + r"\)"


def sd(row, metric=None, digits=3, scale=1):
    mean, dev = ("mean", "sample_sd") if metric is None else (
        metric + "_mean", metric + "_sample_SD")
    return mathcell(rf"{scale * float(row[mean]):.{digits}f}\pm"
                    rf"{scale * float(row[dev]):.{digits}f}")


def sequence(row, fields, digits=3):
    return mathcell(r"\,/\, ".join(f"{float(row[k]):.{digits}f}" for k in fields))


def write_table(name, sources, columns, header, groups, caption, label=None, size="footnotesize"):
    content = ["% Data: " + ", ".join(str(p.relative_to(ROOT)) for p in sources),
               r"\begin{table*}[tp]", r"\centering", "\\" + size,
               r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}" + columns + r"@{}}",
               r"\toprule", header + r" \\", r"\midrule"]
    for index, group in enumerate(groups):
        if index:
            content.append(r"\midrule")
        content.extend(" & ".join(row) + r" \\" for row in group)
    content += [r"\bottomrule", r"\end{tabular}", r"\caption{" + caption + "}",
                r"\label{tab:c3t-add-" + (label or name) + "}", r"\end{table*}", ""]
    (INSERT / "tables" / (name + ".tex")).write_text("\n".join(content))


def audit_tables():
    scan = AUD / "duplicate_scan/duplicate_summary.csv"
    manual = AUD / "MANUAL_REVIEW_AUDIT.json"
    review = json.loads(manual.read_text())["decisions_by_split_pair"]
    columns = ("exact_visual_duplicate", "near_duplicate_same_capture", "similar_distinct", "uncertain")
    body = []
    for row in records(scan):
        a, b = row["split_a"], row["split_b"]
        counts = Counter(review.get(a + "–" + b, {}))
        if sum(counts.values()) != int(row["candidate_pairs"]):
            raise ValueError(f"Incomplete image review for {a}/{b}")
        body.append([a + "--" + b, row["candidate_pairs"], row["file_exact_pairs"],
                     row["pixel_exact_pairs"], *[str(counts[key]) for key in columns]])
    write_table("duplicates", [scan, manual], "lrrrrrrr",
                "Pair & Candidates & Byte match & Pixel match & Identical & Same capture & Distinct & Uncertain",
                [body], "All split pairs in the CUB identity review. Byte and pixel matches can overlap "
                "with each other and the four mutually exclusive visual decisions in the last columns.")

    path = INT / "NUMERICAL_AUDIT.json"
    numeric = json.loads(path.read_text())
    groups = []
    for s in SEEDS:
        block = []
        for m in METHODS:
            endpoint = numeric[f"seed{s}_{m}"]
            gpu = endpoint["historical_GPU"]
            changes = [rf"{i} (\({a}\to {b}\))" for i, a, b in zip(
                gpu["changed_image_ids"], gpu["previous_predictions"], gpu["current_predictions"], strict=True)]
            block.append([s, m, f"{gpu['max_abs_logits']:.8f}", f"{gpu['max_abs_probabilities']:.8f}",
                          f"{endpoint['analytic_margin_shift_max_abs_error']:.8f}", ", ".join(changes) or "---"])
        groups.append(block)
    write_table("replay", [path], "llrrrl",
                r"FT & Method & Max logit error & Max prob.\ error & Max margin identity error & Changed ID (GPU \(\to\) CPU)",
                groups, "Intervention numerical audit on VAL1198. Logit and probability errors compare "
                "the CPU baseline with historical GPU outputs. The margin column checks the analytic shift "
                "against the native CPU head. Prediction pairs use zero-based class indices.")


def task_tables():
    absolute = VAL / "task_summary.csv"
    paired = VAL / "task_paired_summary.csv"
    seeds = VAL / "task_paired_per_seed.csv"
    methods = indexed(absolute, "partition", "method")
    diffs = indexed(paired, "partition", "comparison")
    per_seed = indexed(seeds, "partition", "comparison", "seed")
    measures = ("overall_accuracy", "task_macro_f1", "balanced_accuracy")
    metrics = [m + "_pp" for m in measures]
    aggregate, individual = [], []
    for part in PARTS:
        block, detail = [], []
        for m, pair in zip(METHODS, PAIRS, strict=True):
            block.append([part[3:], m, *[sd(methods[part, m], x + "_percent", 2) for x in measures],
                          pair, *[sd(diffs[part, pair], x, 3) for x in metrics]])
            detail.append([part[3:], pair, *[sequence(per_seed[part, pair, s], metrics) for s in SEEDS]])
        aggregate.append(block)
        individual.append(detail)
    write_table("task", [absolute, paired], "llrrrlrrr",
                r" & & \multicolumn{3}{c}{Absolute (\%)} & & \multicolumn{3}{c}{Same-seed difference (pp)} \\"
                r"\cmidrule(lr){3-5}\cmidrule(l){7-9}"
                "VAL & Method & Acc. & Macro-F1 & Balanced & Pair & Acc. & Macro-F1 & Balanced", aggregate,
                "Task performance from historical GPU predictions. All cells show mean " + mathcell(r"\pm") +
                " sample SD across FT0--FT3. The two blocks list the four methods and the four contrasts separately.")
    write_table("task-seeds", [seeds], "llrrrr", "VAL & Pair & FT0 & FT1 & FT2 & FT3", individual,
                "Historical GPU task differences by seed. Each entry gives overall accuracy, macro-F1 and balanced "
                "accuracy, in that order, in pp. VAL1198 is the original evaluation.")


def polarity_tables():
    absolute = VAL / "polarity_summary.csv"
    counts = VAL / "polarity_per_seed.csv"
    paired = VAL / "polarity_paired_summary.csv"
    seeds = VAL / "polarity_paired_per_seed.csv"
    methods = indexed(absolute, "partition", "reference", "method")
    support = indexed(counts, "partition", "reference", "method", "seed")
    diffs = indexed(paired, "partition", "reference", "comparison")
    per_seed = indexed(seeds, "partition", "reference", "comparison", "seed")
    aggregate, individual = [], []
    for part in PARTS:
        block, detail = [], []
        for ref in REFS:
            for m in METHODS:
                r = methods[part, ref, m]
                n = [int(support[part, ref, m, s]["valid_triples"]) for s in SEEDS]
                block.append([part[3:], ref[-1], m, sd(r, "R_sign", 3, 100), sd(r, "R_align", 4),
                              sd(r, "context_delta_norm_valid_mean"), sd(r, "context_delta_norm_all_images_mean"),
                              f"{min(n):,}--{max(n):,}"])
            for pair in PAIRS:
                data = [per_seed[part, ref, pair, s] for s in SEEDS]
                d = diffs[part, ref, pair]
                detail.append([part[3:], ref[-1], pair,
                               *[f"{100 * float(x['delta_R_sign']):.3f}" for x in data], sd(d, "delta_R_sign", 3, 100),
                               *[f"{float(x['delta_R_align']):.4f}" for x in data], sd(d, "delta_R_align", 4)])
        aggregate.append(block)
        individual.append(detail)
    write_table("polarity", [absolute, counts], "lllrrrrr",
                r"VAL & B rivals & Method & \(R_{\rm sign}\) (\%) & \(R_{\rm align}\) & Valid norm & All-slot norm & Triples/seed",
                aggregate, "Held-out CPU polarity under the same-seed fixed B rivals. Norms use the full context "
                "difference. Valid norms weight triples and all-slot norms weight each image--concept slot once. "
                "The last column gives the range of valid triple counts over the four seeds.")
    write_table("polarity-pairs", [paired, seeds], "lllrrrrrrrrrr",
                r" & & & \multicolumn{5}{c}{\(\Delta R_{\rm sign}\) (pp)} & \multicolumn{5}{c}{\(\Delta R_{\rm align}\)} \\"
                r"\cmidrule(lr){4-8}\cmidrule(l){9-13}"
                r"VAL & Rivals & Pair & FT0 & FT1 & FT2 & FT3 & Mean \(\pm\) SD & FT0 & FT1 & FT2 & FT3 & Mean \(\pm\) SD",
                individual, "Paired directional changes for all three masks and both B-rival references. "
                "All rows have four positive, zero negative and zero tied seeds on both metrics.", size="scriptsize")
    train = POL / "summary.csv"
    training = indexed(train, "partition", "reference", "method")
    groups = []
    for ref in REFS:
        block = []
        for m in METHODS:
            r = training["TRAIN_L600", ref, m]
            block.append([ref[-1], m, sd(r, "R_sign", 3, 100), sd(r, "R_align", 4),
                          sd(r, "delta_norm_mean"), sd(r, "polarity_violation_rate", 3, 100)])
        groups.append(block)
    write_table("training", [train], "llrrrr",
                r"B rivals & Method & \(R_{\rm sign}\) (\%) & \(R_{\rm align}\) & Valid norm & Strict violations (\%)",
                groups, "In-sample TRAIN-L600 control. All methods share rivals selected from the same-seed "
                "B logits on the training images. Validation results use different triples.")


def subgroup_table():
    path = POL / "subgroup_paired_summary.csv"
    grouped = defaultdict(Counter)
    for row in records(path):
        if row["partition"] == "VAL1198" and row["seeds_observed"] == "4":
            counts = grouped[row["reference"], row["comparison"], row["group_type"]]
            sign_down = float(row["R_sign_mean"]) < 0
            align_down = float(row["R_align_mean"]) < 0
            counts.update(total=1, sign=int(sign_down), align=int(align_down),
                          both=int(sign_down and align_down))
    kinds = ("concept", "true_class", "rival_class", "class_pair", "rival_rank")
    groups = []
    for ref in REFS:
        block = []
        for pair in PAIRS:
            cells = []
            for kind in kinds:
                counts = grouped[ref, pair, kind]
                cells.append("/".join(str(counts[k]) for k in ("total", "sign", "align", "both")))
            block.append([ref[-1], pair, *cells])
        groups.append(block)
    write_table("subgroups", [path], "llrrrrr",
                "B rivals & Pair & Concept & True class & Rival class & Ordered class pair & Rival rank",
                groups, "VAL1198 subgroup regressions. Each cell lists groups present in all four seeds / "
                "groups with a lower mean sign agreement / lower mean alignment / both lower. "
                "The companion retains groups observed in fewer seeds and their individual support counts.")


def intervention_tables():
    absolute = INT / "summary.csv"
    paired = INT / "paired_summary.csv"
    seeds = INT / "paired_per_seed.csv"
    methods = indexed(absolute, "partition", "budget", "stratum", "method", "metric")
    diffs = indexed(paired, "partition", "budget", "stratum", "contrast", "metric")
    per_seed = indexed(seeds, "partition", "budget", "stratum", "contrast", "seed")
    outcomes = ("pre_accuracy_percent", "post_accuracy_percent", "accuracy_change_pp",
                "corrected_count", "harmed_count", "margin_change_mean")
    secondary = ("pre_macro_f1_percent", "post_macro_f1_percent", "macro_f1_change_pp",
                 "pre_balanced_accuracy_percent", "post_balanced_accuracy_percent", "balanced_accuracy_change_pp")
    strata = (("B_initial_correct", "accuracy_change_pp"), ("B_initial_wrong", "accuracy_change_pp"),
              ("model_initial_wrong", "correction_rate_initial_wrong_percent"),
              ("model_initial_correct", "harm_rate_initial_correct_percent"))
    primary_groups, secondary_groups, stratum_groups, pair_groups = [], [], [], []
    for part in PARTS:
        primary, other, by_stratum, contrasts = [], [], [], []
        for budget in BUDGETS:
            for m in METHODS:
                prefix = [part[3:], budget, m]
                primary.append(prefix + [sd(methods[part, budget, "all", m, metric],
                                            digits=2 if metric.endswith("_count") else 3) for metric in outcomes])
                other.append(prefix + [sd(methods[part, budget, "all", m, metric]) for metric in secondary])
                by_stratum.append(prefix + [sd(methods[part, budget, group, m, metric]) for group, metric in strata])
            for pair in PAIRS:
                saved = diffs[part, budget, "all", pair, "accuracy_change_pp"]
                signs = "/".join(saved[k + "_seeds"] for k in ("positive", "negative", "zero"))
                cells = []
                for s in SEEDS:
                    r = per_seed[part, budget, "all", pair, s]
                    cell = sequence(r, ["post_accuracy_percent", "accuracy_change_pp"])
                    if (pair, budget, s) == ("D-B", "1", "2"):
                        cell = mathcell(rf"{float(r['post_accuracy_percent']):.3f}\,/\,0.000^{{*}}")
                    cells.append(cell)
                contrasts.append([part[3:], budget, pair, *cells,
                                  sd(diffs[part, budget, "all", pair, "post_accuracy_percent"]),
                                  sd(saved), signs])
        primary_groups.append(primary)
        secondary_groups.append(other)
        stratum_groups.append(by_stratum)
        pair_groups.append(contrasts)
    write_table("intervention", [absolute], "lllrrrrrr",
                r"VAL & \(K\) & Method & Pre (\%) & Post (\%) & Gain (pp) & Corrected & Newly wrong & Margin gain",
                primary_groups, "Proxy-oracle interventions. Pre and post use the same CPU path. Counts are "
                "numbers of images per seed. Margin change uses the true class and the fixed B rival. "
                "All values show four-seed means and sample SDs.")
    write_table("secondary", [absolute], "lllrrrrrr",
                r" & & & \multicolumn{3}{c}{Task macro-F1} & \multicolumn{3}{c}{Balanced accuracy} \\"
                r"\cmidrule(lr){4-6}\cmidrule(l){7-9}VAL & \(K\) & Method & Pre (\%) & Post (\%) & Gain (pp) & Pre (\%) & Post (\%) & Gain (pp)",
                secondary_groups, "Secondary task metrics for every CPU intervention. Gains are computed "
                "before aggregation within the same model and seed.")
    write_table("strata", [absolute], "lllrrrr",
                r" & & & \multicolumn{2}{c}{Shared B strata, accuracy gain (pp)} & \multicolumn{2}{c}{Own-model transition rates (\%)} \\"
                r"\cmidrule(lr){4-5}\cmidrule(l){6-7}"
                r"VAL & \(K\) & Method & Initially correct & Initially wrong & Corrected / wrong & Newly wrong / correct",
                stratum_groups, "Shared B strata fix image membership before comparing methods within seed. "
                "Own-model rates condition on each model's initial decisions. Counts and denominators for "
                "all five strata, including all images, accompany the seed rows.")
    write_table("gain-pairs", [paired, seeds], "lllrrrrrrr",
                r" & & & \multicolumn{4}{c}{\(\Delta\)post / \(\Delta\)gain (pp)} & \multicolumn{2}{c}{Mean \(\pm\) SD (pp)} & Gain \\"
                r"\cmidrule(lr){4-7}\cmidrule(lr){8-9}VAL & \(K\) & Pair & FT0 & FT1 & FT2 & FT3 & \(\Delta\)post & \(\Delta\)gain & \(+/-/0\)",
                pair_groups, "Intervention contrasts between methods. The final column retains the sealed "
                "floating-point sign counts. The starred FT2 cells have identical net correction counts "
                "for D and B. Section~" + r"\ref{sec:c3t-add-intervention} gives the unrounded differences.", size="scriptsize")


FIGURES = {POL: ["heldout_polarity_overview", "heldout_paired_changes", "heldout_geometry_distributions"],
           INT: ["intervention_curves"]}
COMPANION = {
    POL: ["per_seed.csv", "summary.csv", "paired_per_seed.csv", "paired_summary.csv", "subgroups_per_seed.csv",
          "subgroup_paired_per_seed.csv", "subgroup_paired_summary.csv", "historical_GPU_geometry_crosscheck.csv",
          "REPLAY_AUDIT.json", "PROTOCOL.json", "ATTRIBUTE_AUDIT.json"],
    VAL: ["VAL1196_mask.csv", "task_per_seed.csv", "task_summary.csv", "task_paired_per_seed.csv",
          "task_paired_summary.csv", "polarity_per_seed.csv", "polarity_summary.csv",
          "polarity_paired_per_seed.csv", "polarity_paired_summary.csv", "P0_REAGGREGATION_AUDIT.json",
          "PROXY_PROVENANCE_FINDING.json", "PREDICTION_AND_MASK_AUDIT.json"],
    INT: ["per_seed.csv", "summary.csv", "paired_per_seed.csv", "paired_summary.csv", "VAL_masks.csv",
          "fixed_B_selections.csv", "polarity_behavior_consistency.csv", "historical_GPU_baseline.csv",
          "PROTOCOL.json", "NUMERICAL_AUDIT.json"],
    AUD: ["duplicate_scan/duplicate_summary.csv", "duplicate_scan/PROTOCOL.json", "MANUAL_REVIEW_AUDIT.json",
          "concept_permission_findings.csv", "historical_TEST_fixed_reviews.csv", "historical_TEST_influence_assessment.csv"],
}


def verify_sources():
    receipts = (
        (VAL / "RUN_COMPLETE.json", "input_sha256", ROOT),
        (INT / "INPUT_SHA256.json", None, ROOT),
        (AUD / "PREPARED.json", "output_sha256", AUD),
        (AUD / "duplicate_scan/COMPLETE.json", "artifact_sha256", AUD / "duplicate_scan"),
        (VAL / "RUN_COMPLETE.json", "artifact_sha256", VAL),
        (POL / "SUMMARY_COMPLETE.json", "artifact_sha256", POL),
        (INT / "EVALUATION_COMPLETE.json", "artifact_sha256", INT),
        (INT / "SUMMARY_COMPLETE.json", "artifact_sha256", INT),
    )
    expected = {}
    for receipt, key, base in receipts:
        data = json.loads(receipt.read_text())
        entries = data if key is None else data[key]
        expected.update({base / path: value for path, value in entries.items()})
    inputs = [folder / name for folder, names in COMPANION.items() for name in names]
    inputs += [folder / "figures" / (name + ".pdf") for folder, names in FIGURES.items() for name in names]
    manifest = []
    for path in sorted(inputs):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected[path]:
            raise ValueError(f"Input differs from the sealed run: {path.relative_to(ROOT)}")
        manifest.append(f"{digest}  {path.relative_to(ROOT)}")
    return "\n".join(manifest) + "\n"


def copy_sources(manifest):
    for folder, names in FIGURES.items():
        for name in names:
            relative = f"figures/{name}.pdf"
            shutil.copyfile(folder / relative, INSERT / relative)
    with ZipFile(HERE / "CUB_source_tables.zip", "w", compression=ZIP_DEFLATED) as output:
        for folder, names in COMPANION.items():
            for name in names:
                src = folder / name
                output.write(src, src.relative_to(ROOT))
    (HERE / "sources.sha256").write_text(manifest)


if __name__ == "__main__":
    manifest = verify_sources()
    (INSERT / "tables").mkdir(exist_ok=True)
    (INSERT / "figures").mkdir(exist_ok=True)
    audit_tables()
    task_tables()
    polarity_tables()
    subgroup_table()
    intervention_tables()
    copy_sources(manifest)
