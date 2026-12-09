"""Owner-only completion of saved VAL reports after evaluate.py's missing-json error.

Standard library only. No model imports, array loading, dataset access, or inference.
The registered evaluate.py and all existing run artifacts remain unchanged.
"""
import sys
sys.dont_write_bytecode = True
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
OUT = PACKAGE / "runs/stagea1_ft0"
REPORT = OUT / "evaluation"
PROTOCOL = "c3t-independent-stagea1-ft0-fixed-v1"
MODELS = ("StageA1", "B", "D")
RESULT_FILES = (
    "VAL_manifest.csv", "VAL_metrics.csv", "VAL_paired_D_minus_B.csv",
    "VAL_paired_image_changes.csv", "VAL_all_200_class_metrics.csv",
    "VAL_all_112_ClassLevel_concept_metrics.csv", "VAL_image_predictions.csv",
    "VAL_predictions.npz", "VAL1197_duplicate_sensitivity.csv", "EVALUATION_AUDIT.json",
)


def require(value, message):
    if not value:
        raise RuntimeError("STAGEA1 REPORT RECOVERY STOP: " + message)


def sha(path):
    require(path.is_file() and not path.is_symlink(), "missing/linked input: " + str(path))
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def project_file(name):
    rel = Path(name)
    require(not rel.is_absolute() and ".." not in rel.parts, "unsafe registry path")
    path = ROOT / rel
    require(path.resolve().is_relative_to(ROOT), "registry path escapes project")
    return path


def rows(name):
    with (REPORT / name).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
                "invalid CSV header: " + name)
        values = list(reader)
    require(values and all(None not in r and all(v is not None for v in r.values()) for r in values),
            "incomplete CSV: " + name)
    return values


def match(actual, expected, label):
    for key, value in expected.items():
        require(key in actual, label + " missing " + key)
        if isinstance(value, float):
            saved = float(actual[key])
            require(math.isfinite(saved) and math.isclose(saved, value, rel_tol=0, abs_tol=1e-10),
                    label + " numeric mismatch: " + key)
        else:
            require(str(actual[key]) == str(value), label + " mismatch: " + key)


def task_scores(labels, predictions):
    support, predicted, correct = Counter(labels), Counter(predictions), Counter()
    require(set(support) == set(range(200)), "saved predictions omit classes")
    for y, prediction in zip(labels, predictions):
        if y == prediction:
            correct[y] += 1
    classes = []
    for y in range(200):
        recall = correct[y] / support[y]
        classes.append(dict(class_id=y, support=support[y], predicted=predicted[y], correct=correct[y],
            errors=support[y] - correct[y], accuracy=recall, recall=recall,
            precision=correct[y] / predicted[y] if predicted[y] else 0.,
            F1=2 * correct[y] / (support[y] + predicted[y])))
    return dict(Overall=sum(correct.values()) / len(labels),
        Macro_F1=math.fsum(r["F1"] for r in classes) / 200,
        Balanced=math.fsum(r["recall"] for r in classes) / 200,
        Worst=min(r["recall"] for r in classes), images=len(labels), correct=sum(correct.values())), classes


def write_once(path, text):
    require(not path.is_symlink(), "linked output: " + str(path))
    if path.exists():
        require(path.read_text(encoding="utf-8") == text, "different existing output; preserve it: " + str(path))
    else:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def execute():
    require(OUT.resolve() == OUT and REPORT.is_dir() and not REPORT.is_symlink(), "wrong saved run")
    run, resolved = read_json(OUT / "RUN.json"), read_json(OUT / "resolved_protocol.json")
    require(run["protocol"] == PROTOCOL and run["stagea_seed"] == 1 and run["finetune_seed"] == 0,
            "not the registered independent StageA1 / FT0 run")
    require(read_json(PACKAGE / "protocol.json") == resolved["plan"], "registered protocol changed")
    inputs = [OUT / "RUN.json", OUT / "resolved_protocol.json", OUT / "ALL_TRAINING_COMPLETE.json",
              OUT / "stagea/PROVENANCE.json"] + [REPORT / name for name in RESULT_FILES]
    for name, expected in run["source_sha256"].items():
        path = project_file(name)
        rel = path.relative_to(ROOT)
        require(path.suffix in {".py", ".json", ".yaml", ".yml", ".md"}, "not a source/metadata registry entry")
        snapshot = OUT / "source_snapshot" / rel
        require(sha(path) == sha(snapshot) == expected, "registered source/snapshot changed: " + name)
        inputs.extend((path, snapshot))
    audit = read_json(REPORT / "EVALUATION_AUDIT.json")
    gate = read_json(OUT / "ALL_TRAINING_COMPLETE.json")
    require(audit["status"] == gate["status"] == "COMPLETE"
            and audit["protocol"] == gate["protocol"] == PROTOCOL
            and audit["stagea_seed"] == gate["stagea_seed"] == 1
            and audit["finetune_seed"] == gate["finetune_seed"] == 0
            and audit["TEST_opened"] is False and gate["TEST_opened"] is False
            and gate["VAL_opened"] is False and audit["GT_in_model_inputs"] is False,
            "incomplete/wrong saved evaluation or training audit")
    require(audit["RUN_sha256"] == sha(OUT / "RUN.json")
            and audit["all_training_gate_sha256"] == sha(OUT / "ALL_TRAINING_COMPLETE.json"),
            "saved evaluation is not bound to this RUN/training gate")
    provenance = read_json(OUT / "stagea/PROVENANCE.json")
    base = OUT / "stagea/clean_sscbm_seed1_final_epoch100.pt"
    require(provenance["status"] == "COMPLETE" and provenance["seed"] == 1
            and provenance["completed_epochs"] == 100 and provenance["optimizer_steps"] == 7400
            and provenance["training_source_sha256"] == run["source_sha256"]
            and provenance["historical_checkpoint_loaded"] is False
            and provenance["test_accessed"] is False and provenance["VAL_opened_during_training"] is False,
            "independent StageA1 completion identity mismatch")
    require(sha(base) == gate["initial_checkpoint_sha256"]
            == audit["StageA1_source"]["checkpoint_sha256"] == provenance["final_checkpoint"]["sha256"]
            and audit["StageA1_source"]["checkpoint"] == base.relative_to(ROOT).as_posix(),
            "StageA1 checkpoint bytes/path differ")
    inputs.append(base)
    for arm in ("B", "D"):
        path = OUT / arm / "model_epoch20.pt"
        identity = audit["student_checkpoints"][arm]
        require(identity["checkpoint"] == path.relative_to(ROOT).as_posix()
                and sha(path) == identity["sha256"] == gate["checkpoint_sha256"][arm],
                "student checkpoint bytes/path differ: " + arm)
        match(identity, dict(epoch=20, optimizer_updates=1500, stagea_seed=1, finetune_seed=0), arm)
        training = OUT / arm / "training_audit.json"
        require(sha(training) == gate["training_audit_sha256"][arm], "training audit changed: " + arm)
        inputs.extend((path, training))
    failures = []
    for path in sorted(OUT.glob("FAIL_evaluation_*.json")):
        record = read_json(path)
        if record.get("error") == 'NameError("name \'json\' is not defined")':
            require("json.dumps(paired" in record.get("traceback", "") and record["TEST_opened"] is False,
                    "not the known report-only failure")
            failures.append(path)
    require(failures, "missing original json NameError receipt; no generic completion bypass")
    inputs.extend(failures)

    manifest, metric_rows = rows("VAL_manifest.csv"), rows("VAL_metrics.csv")
    require(len(manifest) == 1198 and len({r["image_id"] for r in manifest}) == 1198
            and [int(r["global_index"]) for r in manifest] == list(range(1198)), "saved VAL identity/order mismatch")
    labels = [int(r["class_id"]) for r in manifest]
    require(set(labels) == set(range(200)), "saved VAL class IDs mismatch")
    require([r["model"] for r in metric_rows] == list(MODELS), "saved metric model identities/order mismatch")
    metrics = {r["model"]: r for r in metric_rows}
    image_rows, class_rows = rows("VAL_image_predictions.csv"), rows("VAL_all_200_class_metrics.csv")
    require(len(image_rows) == 3 * 1198 and len(class_rows) == 3 * 200, "incomplete per-image/class tables")
    predictions, scores = {}, {}
    for arm in MODELS:
        match(metrics[arm], dict(stagea_seed=1, finetune_seed="" if arm == "StageA1" else 0), arm)
        saved = [r for r in image_rows if r["model"] == arm]
        require(len(saved) == 1198, "incomplete model predictions: " + arm)
        for ref, row in zip(manifest, saved):
            match(row, {k: ref[k] for k in ("image_id", "class_id", "physical_key")}, arm + " image identity")
            require(0 <= int(row["prediction"]) < 200, "invalid predicted class")
            match(row, dict(correct=str(row["prediction"] == row["class_id"])), arm + " correctness")
        predictions[arm] = [int(r["prediction"]) for r in saved]
        scores[arm], expected_classes = task_scores(labels, predictions[arm])
        match(metrics[arm], scores[arm], arm + " task metrics")
        saved_classes = [r for r in class_rows if r["model"] == arm]
        require(len(saved_classes) == 200, "incomplete class table")
        for row, expected in zip(saved_classes, expected_classes):
            match(row, expected, arm + " per-class metrics")

    concept_rows = rows("VAL_all_112_ClassLevel_concept_metrics.csv")
    require(len(concept_rows) == 3 * 112, "incomplete concept table")
    truth_counts = {}
    for arm in MODELS:
        saved = [r for r in concept_rows if r["model"] == arm]
        require([int(r["concept_index"]) for r in saved] == list(range(112)), "concept order mismatch")
        accuracies, f1s = [], []
        for k, row in enumerate(saved):
            tp, tn, fp, fn = (int(row[n]) for n in ("TP", "TN", "FP", "FN"))
            require(min(tp, tn, fp, fn) >= 0 and tp + tn + fp + fn == 1198, "invalid saved concept counts")
            counts = (tp + fn, tn + fp)
            require(truth_counts.setdefault(k, counts) == counts, "different concept truth between models")
            accuracy, f1 = (tp + tn) / 1198, 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.
            match(row, dict(accuracy=accuracy, F1=f1, precision=tp / (tp + fp) if tp + fp else 0.,
                            recall=tp / (tp + fn) if tp + fn else 0.), arm + " concept counts")
            accuracies.append(accuracy)
            f1s.append(f1)
        match(metrics[arm], dict(ClassLevel_concept_accuracy=math.fsum(accuracies) / 112,
                                ClassLevel_concept_macro_F1=math.fsum(f1s) / 112), arm + " concept summary")

    changes, paired_rows = rows("VAL_paired_image_changes.csv"), rows("VAL_paired_D_minus_B.csv")
    require(len(changes) == 1198 and len(paired_rows) == 1, "incomplete paired tables")
    counts = Counter()
    for i, row in enumerate(changes):
        old, new = predictions["B"][i], predictions["D"][i]
        before, after = old == labels[i], new == labels[i]
        state = "corrected" if not before and after else "added_error" if before and not after else "still_correct" if after else "still_wrong"
        counts[state] += 1
        match(row, dict(candidate="D", reference="B", **{k: manifest[i][k] for k in ("image_id", "class_id", "physical_key")},
            previous_prediction=old, current_prediction=new, previous_correct=str(before), current_correct=str(after),
            paired_correctness_delta=int(after) - int(before), change=state), "paired image")
    paired = dict(candidate="D", reference="B", paired_images=1198, corrected=counts["corrected"],
        added_errors=counts["added_error"], net_correct=counts["corrected"] - counts["added_error"],
        both_correct=counts["still_correct"], both_wrong=counts["still_wrong"],
        **{k + "_delta_pp": 100 * (scores["D"][k] - scores["B"][k]) for k in ("Overall", "Macro_F1", "Balanced", "Worst")},
        Concept_accuracy_delta_pp=100 * (float(metrics["D"]["ClassLevel_concept_accuracy"]) - float(metrics["B"]["ClassLevel_concept_accuracy"])))
    paired["paired_accuracy_difference_pp"] = 100 * paired["net_correct"] / 1198
    match(paired_rows[0], paired, "paired summary")
    sensitivity = rows("VAL1197_duplicate_sensitivity.csv")
    require([r["model"] for r in sensitivity] == list(MODELS), "sensitivity model order mismatch")
    keep = [i for i, r in enumerate(manifest) if r["image_id"] != "3310"]
    require(len(keep) == 1197, "known duplicate ID missing/repeated")
    for row in sensitivity:
        expected, _ = task_scores([labels[i] for i in keep], [predictions[row["model"]][i] for i in keep])
        match(row, {k: expected[k] for k in ("images", "Overall", "Macro_F1", "Balanced", "Worst")}, "1197 sensitivity")

    fingerprints = {path.relative_to(ROOT).as_posix(): dict(bytes=path.stat().st_size, sha256=sha(path))
                    for path in inputs}
    recovery = dict(status="SAVED_OUTPUT_REPORT_COMPLETION", protocol=PROTOCOL,
        script_sha256=sha(Path(__file__)), original_RUN_sha256=sha(OUT / "RUN.json"), inputs=fingerprints,
        original_NameError_records=[str(p.relative_to(ROOT)) for p in failures],
        training_registry_and_source_snapshots_unchanged=True, original_failure_records_preserved=True,
        original_model_and_inference_code_unmodified=True, model_loaded=False, new_inference=False,
        raw_dataset_opened=False, TEST_opened=False,
        validation="source/checkpoint hashes; saved CSV IDs/order, task/class/concept counts, paired counts and task sensitivity",
        prediction_npz_validation="file hash only; arrays/logits not reopened or replayed",
        concept_validation="saved per-concept counts only; raw concept labels not reopened",
        hash_timing="recovery-time fingerprints, not retroactive signatures of the original inference",
        original_initialize_and_guard_clean_tail_reexecuted=False)
    lines = ["# Independent StageA1 / paired FT0 B vs original Top1 C3T", "",
        "Saved-output report recovery after evaluate.py raised NameError at json.dumps(paired).",
        "Predictions and metrics are the existing fixed final VAL1198 outputs; no inference or training was repeated.", "",
        "| Model | Overall % | Macro-F1 % | Balanced % | Worst % | Class concept Acc % | Class concept Macro-F1 % |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in MODELS:
        lines.append("| " + arm + " | " + " | ".join(f"{100 * float(metrics[arm][k]):.4f}" for k in
            ("Overall", "Macro_F1", "Balanced", "Worst", "ClassLevel_concept_accuracy", "ClassLevel_concept_macro_F1")) + " |")
    lines += ["", "D-B (checked against saved per-image predictions):", "", "```json", encoded(paired).rstrip(), "```", "",
        "One independently trained StageA1 with paired FT0 B/D; shared split, TRAIN-L set and pretraining.",
        "Do not pool this pair with StageA0's four fine-tuning repeats as five independent StageA seeds.",
        "Class-level concept scores measure proxy-attribute agreement, not image-specific or causal faithfulness.",
        "Full VAL1198 retains known TRAIN3340/VAL3310 same-byte overlap; the existing VAL1197 sensitivity is separate.",
        "All metrics, including Worst and concept Macro-F1, remain in the tables; no method or hyperparameter is selected here.",
        "The old RUN, source snapshots, checkpoint bytes, CSV/NPZ, EVALUATION_AUDIT and FAIL records are preserved.",
        "REPORT_RECOVERY.json records current fingerprints; it does not retroactively authenticate original saved logits.",
        "The original audit's COMPLETE field preceded the report error; final completion is separately marked as report recovery.", ""]
    # Detect input changes before writing; never replace an old artifact or old registration.
    for relative, fingerprint in fingerprints.items():
        require(sha(ROOT / relative) == fingerprint["sha256"], "input changed during reporting: " + relative)
    write_once(REPORT / "RESULTS.md", "\n".join(lines))
    write_once(REPORT / "REPORT_RECOVERY.json", encoded(recovery))
    final = dict(status="COMPLETE", protocol=PROTOCOL, TEST_opened=False,
        report=REPORT.relative_to(ROOT).as_posix(), metrics_sha256=sha(REPORT / "VAL_metrics.csv"),
        paired_sha256=sha(REPORT / "VAL_paired_D_minus_B.csv"), completion_mode="SAVED_OUTPUT_REPORT_RECOVERY",
        RUN_sha256=sha(OUT / "RUN.json"), EVALUATION_AUDIT_sha256=sha(REPORT / "EVALUATION_AUDIT.json"),
        report_recovery_sha256=sha(REPORT / "REPORT_RECOVERY.json"), RESULTS_sha256=sha(REPORT / "RESULTS.md"))
    write_once(OUT / "FINAL_VAL_COMPLETE.json", encoded(final))
    print("FIXED_FINAL_VAL_REPORT_RECOVERED no model/no inference/no raw dataset/TEST", REPORT, flush=True)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        execute()
    except Exception as error:
        print(str(error), file=sys.stderr)
        print("Preserve all old files. Do not rerun evaluation, retrain, edit RUN or delete artifacts.", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
