"""Owner-only fixed epoch100 VAL evaluation for the single CEM baseline. No TEST entry."""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import time

from .common import (PROTOCOL, settings, Guard, register, train_inputs, require,
                     read_json, json_new, csv_new, sha, failure)


def execute(p, c, out, guard, device_name):
    import numpy as np
    import torch
    from rced.method import environment
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import load_val_for_evaluation, EvalImages
    from concept_consistent_reweight.evaluation import task_metrics, concept_metrics
    from concept_consistent_reweight.audit import state_sha, npz_new
    from .method import fresh_model, concept_weights, native
    from .run import numeric
    complete = read_json(out / "training/TRAINING_COMPLETE.json")
    require(complete["status"] == "COMPLETE" and complete["protocol"] == PROTOCOL
            and complete["seed"] == 0 and complete["epoch"] == 100 and complete["optimizer_updates"] == 7400
            and complete["VAL_opened"] is False and complete["TEST_opened"] is False
            and complete["RUN_sha256"] == sha(out / "RUN.json"), "fixed final CEM endpoint is incomplete")
    train_rows, _, legal, targets, names = train_inputs(p, c, out, guard)
    require(complete["TRAIN_manifest_sha256"] == sha(out / "TRAIN_manifest.csv"), "TRAIN identity changed")
    checkpoint = out / "training/cem_seed0_final_epoch100.pt"
    require(complete["checkpoint"] == checkpoint.relative_to(out).as_posix()
            and sha(checkpoint) == complete["checkpoint_sha256"], "checkpoint identity/bytes changed")
    require(not (out / "evaluation").exists(), "evaluation already exists; preserve outputs, no automatic replay")
    device = numeric(device_name)
    require(environment(device) == complete["environment"], "final inference environment differs from completed training")
    model = fresh_model(p, concept_weights(targets, legal), device)
    packed = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(packed["protocol"] == PROTOCOL and packed["seed"] == 0 and packed["epoch"] == 100
            and packed["global_step"] == 7400 and packed["architecture"] == "cem.models.cem.ConceptEmbeddingModel"
            and packed["source_sha256"] == read_json(out / "RUN.json")["source_sha256"]
            and packed["initial_state_sha256"] == complete["initial_state_sha256"], "not this registered CEM endpoint")
    result = model.load_state_dict(packed["state_dict"], strict=True)
    require(not result.missing_keys and not result.unexpected_keys, "strict CEM restore failed")
    require(state_sha(model.state_dict()) == complete["final_state_sha256"], "restored state differs from completed model")
    model.eval().requires_grad_(False)
    before = state_sha(model.state_dict())
    guard.phase = "EVALUATION_ONLY"
    rows, truth, overlap = load_val_for_evaluation(c, {}, train_rows, names, guard)
    labels = np.asarray([r["label"] for r in rows], np.int64)
    loader = DataLoader(EvalImages(rows, c), batch_size=64, shuffle=False, num_workers=0,
                        generator=torch.Generator().manual_seed(990003))
    probabilities, logits = [], []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for step, (indices, images) in enumerate(loader):
            np.testing.assert_array_equal(indices.numpy(), np.arange(step * 64, min((step + 1) * 64, 1198)))
            probability, task = native(model, images.to(device))
            probabilities.append(probability.cpu().numpy())
            logits.append(task.cpu().numpy())
    torch.cuda.synchronize(device)
    require(state_sha(model.state_dict()) == before, "evaluation changed weights/BN")
    probability, logits = np.concatenate(probabilities), np.concatenate(logits)
    task, classes, _ = task_metrics(labels, logits)
    concept, concepts = concept_metrics(probability, truth)
    metric = dict(model="CEM_RandInt_L600_R34_E32_ImageNet_only", seed=0, epoch=100, optimizer_updates=7400,
        **{k: task[k] for k in ("Overall", "Macro_F1", "Balanced", "Worst", "images", "correct")},
        ClassLevel_concept_accuracy=concept["accuracy"], ClassLevel_concept_macro_F1=concept["macro_F1"])
    keep = np.asarray([r["image_id"] != "3310" for r in rows])
    sensitivity_task, _, _ = task_metrics(labels[keep], logits[keep])
    sensitivity_concept, _ = concept_metrics(probability[keep], truth[keep])
    report = out / "evaluation"
    report.mkdir(exist_ok=False)
    csv_new(report / "VAL_metrics.csv", [metric])
    csv_new(report / "VAL_200_class_metrics.csv", classes)
    csv_new(report / "VAL_112_ClassLevel_concept_metrics.csv", concepts)
    csv_new(report / "VAL_manifest.csv", (
        dict(global_index=i, image_id=r["image_id"], class_id=r["label"], physical_key=r["physical_key"],
             image_sha256=r["image_sha256"]) for i, r in enumerate(rows)))
    csv_new(report / "VAL_image_predictions.csv", (
        dict(image_id=r["image_id"], class_id=int(labels[i]), physical_key=r["physical_key"],
             prediction=int(logits[i].argmax()), correct=bool(logits[i].argmax() == labels[i])) for i, r in enumerate(rows)))
    csv_new(report / "VAL1197_duplicate_sensitivity.csv", [dict(
        **{k: sensitivity_task[k] for k in ("Overall", "Macro_F1", "Balanced", "Worst", "images", "correct")},
        ClassLevel_concept_accuracy=sensitivity_concept["accuracy"], ClassLevel_concept_macro_F1=sensitivity_concept["macro_F1"])])
    npz_new(report / "VAL_predictions.npz", image_ids=np.asarray([r["image_id"] for r in rows]),
            labels=labels, logits=logits, native=probability)
    guard.clean()
    register(p, c, out, guard)
    audit = dict(status="COMPLETE", protocol=PROTOCOL, checkpoint_sha256=sha(checkpoint),
        RUN_sha256=sha(out / "RUN.json"), training_completion_sha256=sha(out / "training/TRAINING_COMPLETE.json"),
        metrics_sha256=sha(report / "VAL_metrics.csv"), predictions_sha256=sha(report / "VAL_predictions.npz"),
        parameter_and_BN_unchanged=True, original_CEM_forward=True, reconstructed_head_verified_every_batch=True,
        environment=environment(device),
        native_head_input=3584, task_classes=200, GT_in_model_inputs=False, concepts_scope="class-level proxy reporting only",
        no_intervention_at_inference=True, all_parameters_frozen=True, no_best_epoch_selection=True,
        evaluation_seconds=time.perf_counter() - started, peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        overlap=overlap, TEST_opened=False, resource_tier=p["resource_tier"],
        no_claim_of_same_resources_as_C3T=True, no_claim_of_original_paper_benchmark_reproduction=True)
    lines = ["# CEM: fixed local L600 / R34 / E32 / ImageNet-only VAL", "",
        "One fresh CEM seed0; final epoch100, 7400 updates; no TEST. No DINO/SSCBM initialization.", "",
        "| Overall % | Macro-F1 % | Balanced % | Worst % | Class concept Acc % | Class concept Macro-F1 % |",
        "|---:|---:|---:|---:|---:|---:|",
        "| " + " | ".join(f"{100*metric[k]:.4f}" for k in
             ("Overall", "Macro_F1", "Balanced", "Worst", "ClassLevel_concept_accuracy", "ClassLevel_concept_macro_F1")) + " |", "",
        p["resource_tier"], "",
        "This is an official-architecture local restricted-supervision adaptation, not a published-paper score reproduction.",
        "C3T additionally uses DINO, SSCBM spatial/KNN training and a further1500-update stage; do not attribute the cross-tier gap to C3T alone.",
        "Native concept scores measure class-level proxy agreement, not image-specific faithfulness.",
        "Retain primary VAL1198 and separate known-duplicate-excluded1197 sensitivity; no model selection follows either result.", ""]
    with (report / "RESULTS.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    json_new(report / "EVALUATION_AUDIT.json", audit)
    json_new(out / "FINAL_VAL_COMPLETE.json", dict(status="COMPLETE", protocol=PROTOCOL,
        RUN_sha256=sha(out / "RUN.json"), metrics_sha256=sha(report / "VAL_metrics.csv"),
        report_sha256=sha(report / "RESULTS.md"), evaluation_audit_sha256=sha(report / "EVALUATION_AUDIT.json"),
        TEST_opened=False))
    print("CEM_FIXED_FINAL_VAL_COMPLETE", report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    p, c, out = settings()
    guard = Guard(p, c, out)
    try:
        register(p, c, out, guard)
        execute(p, c, out, guard, args.device)
        guard.clean()
    except BaseException as error:
        failure(out, "evaluation", error)
        raise


if __name__ == "__main__":
    main()
