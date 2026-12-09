"""Owner-only unified final VAL1198 evaluation after independent StageA1 and both FT endpoints."""
import sys
sys.dont_write_bytecode = True
import argparse
import time

from .common import (ROOT, PROTOCOL, settings, Guard, initialize, train_inputs, source1, make_student1,
                     owner_device, require, sha, read_json, json_new, csv_new, npz_new, fail)


def load_final(out, arm, source, c, gate, original, device):
    import torch
    from concept_consistent_reweight.audit import verify_state
    from dino_sscbe.method import assert_frozen
    path = out / arm / "model_epoch20.pt"
    require(sha(path) == gate["checkpoint_sha256"][arm], "fixed final checkpoint changed")
    packed = torch.load(path, map_location="cpu", weights_only=True)
    require(packed["protocol"] == PROTOCOL and packed["arm"] == arm
            and packed["stagea_seed"] == 1 and packed["finetune_seed"] == 0
            and packed["epoch"] == 20 and packed["global_step"] == 1500
            and packed["initial_checkpoint_sha256"] == source["checkpoint_sha256"]
            and packed["adapter_config"] == c["adapter"] and packed["fusion_interface"] == c["fusion_interface"]
            and packed["training_source_sha256"] == read_json(out / "RUN.json")["source_sha256"],
            "not the original B/Top1 D fixed StageA1 endpoint")
    model, _ = make_student1(c, source, device)
    require(len(packed["state_dict"]) == 450 and len(packed["adapter_state_dict"]) == 4,
            "native state layout differs")
    model.core.load_state_dict(packed["state_dict"], strict=True)
    model.adapter.load_state_dict(packed["adapter_state_dict"], strict=True)
    verify_state(model.core, packed["state_dict"])
    verify_state(model.adapter, packed["adapter_state_dict"])
    verify_state(model.core, original, frozen_only=True)
    model.eval().requires_grad_(False)
    assert_frozen(model, inference=True)
    return model, packed


def execute(p, c, out, guard, device_name):
    import numpy as np
    import torch
    from concept_consistent_reweight.data import load_val_for_evaluation
    from concept_consistent_reweight.native import restore_clean
    from concept_consistent_reweight.audit import verify_state, state_sha
    from concept_consistent_reweight.evaluation import task_metrics, concept_metrics, compare, infer
    from dino_sscbe.evaluate import infer_adapter
    from rced.method import environment
    from .finetune import inputs, completed, finish
    source = source1(p, out)
    train_rows, train_labels, legal, targets, names = train_inputs(p, c, out, guard)
    _, _, _, meta = inputs(p, c, out, train_rows, train_labels, legal, targets, source)
    require(finish(out, source, meta), "both fixed epoch20 endpoints must complete before VAL")
    gate = read_json(out / "ALL_TRAINING_COMPLETE.json")
    audits = [completed(out, arm, source, meta) for arm in ("B", "D")]
    require(all(sha(out / arm / "training_audit.json") == gate["training_audit_sha256"][arm]
                for arm in ("B", "D")), "training completion audit changed")
    report = out / "evaluation"
    report.mkdir(exist_ok=False)
    device = owner_device(device_name, 0)
    require(environment(device) == meta["expected_environment"],
            "final VAL backend differs from the authenticated B training environment")
    guard.phase = "EVALUATION_ONLY"
    rows, truth, overlap = load_val_for_evaluation(c, source, train_rows, names, guard)
    labels = np.asarray([r["label"] for r in rows], np.int64)
    csv_new(report / "VAL_manifest.csv", (
        dict(global_index=i, image_id=r["image_id"], class_id=r["label"], physical_key=r["physical_key"],
             image_sha256=r["image_sha256"]) for i, r in enumerate(rows)))
    origin = ROOT / p["pins"]["dino_source"] / "evaluation"
    cache_path = origin / "VAL_DINO_features.npz"
    cache_meta = read_json(origin / "VAL_DINO_cache_audit.json")
    require(sha(cache_path) == p["pins"]["dino_VAL_cache_sha256"] == cache_meta["cache_sha256"]
            and cache_meta["official_identity_sha256"] == c["dino"]["identity_sha256"]
            and cache_meta["encoder_weights_sha256"] == c["dino"]["weights_sha256"]
            and cache_meta["encoder_frozen_unchanged"] and not cache_meta["used_for_training_or_selection"],
            "original frozen DINO VAL cache changed")
    with np.load(cache_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["image_ids"], np.asarray([r["image_id"] for r in rows]))
        np.testing.assert_array_equal(archive["labels"], labels)
        np.testing.assert_array_equal(archive["image_sha256"], np.asarray([r["image_sha256"] for r in rows]))
        features = archive["features"]
    require(features.shape == (1198, 768) and features.dtype == np.float32 and np.isfinite(features).all(),
            "invalid actual DINO VAL CLS features")
    teacher, original = restore_clean(c, source, 1, device)
    base_hash = state_sha(teacher.state_dict())
    predictions, forward_audits, identities = {}, {}, {}
    predictions["StageA1"], forward_audits["StageA1"] = infer(teacher, rows, c, device)
    for arm in ("B", "D"):
        model, packed = load_final(out, arm, source, c, gate, original, device)
        before = state_sha(model.state_dict())
        predictions[arm], forward_audits[arm] = infer_adapter(model, rows, c, features, device)
        require(state_sha(model.state_dict()) == before, "evaluation changed frozen student weights/BN")
        identities[arm] = dict(checkpoint=str((out / arm / "model_epoch20.pt").relative_to(ROOT)),
                              sha256=gate["checkpoint_sha256"][arm], epoch=20, optimizer_updates=1500,
                              stagea_seed=1, finetune_seed=0)
        del model, packed
        torch.cuda.empty_cache()
    verify_state(teacher, original)
    require(state_sha(teacher.state_dict()) == base_hash, "evaluation changed StageA1")
    scores, concept_scores, metrics, classes, concepts = {}, {}, [], [], []
    for arm, values in predictions.items():
        scores[arm], per_class, _ = task_metrics(labels, values["logits"])
        concept_scores[arm], per_concept = concept_metrics(values["p"], truth)
        metrics.append(dict(model=arm, stagea_seed=1, finetune_seed=None if arm == "StageA1" else 0,
            **{k: scores[arm][k] for k in ("Overall", "Macro_F1", "Balanced", "Worst", "images", "correct")},
            ClassLevel_concept_accuracy=concept_scores[arm]["accuracy"],
            ClassLevel_concept_macro_F1=concept_scores[arm]["macro_F1"]))
        classes.extend(dict(model=arm, **r) for r in per_class)
        concepts.extend(dict(model=arm, **r) for r in per_concept)
    paired, image_changes = compare("D", "B", predictions, labels, rows, scores, concept_scores)
    csv_new(report / "VAL_metrics.csv", metrics)
    csv_new(report / "VAL_paired_D_minus_B.csv", [paired])
    csv_new(report / "VAL_paired_image_changes.csv", image_changes)
    csv_new(report / "VAL_all_200_class_metrics.csv", classes)
    csv_new(report / "VAL_all_112_ClassLevel_concept_metrics.csv", concepts)
    csv_new(report / "VAL_image_predictions.csv", (
        dict(model=arm, image_id=r["image_id"], class_id=int(labels[i]), physical_key=r["physical_key"],
             prediction=int(values["logits"][i].argmax()),
             correct=bool(values["logits"][i].argmax() == labels[i]))
        for arm, values in predictions.items() for i, r in enumerate(rows)))
    arrays = dict(image_ids=np.asarray([r["image_id"] for r in rows]), labels=labels)
    for arm, values in predictions.items():
        arrays[arm + "_p"], arrays[arm + "_logits"] = values["p"], values["logits"]
    npz_new(report / "VAL_predictions.npz", **arrays)
    keep = np.asarray([r["image_id"] != "3310" for r in rows])
    sensitivity = []
    for arm, values in predictions.items():
        task, _, _ = task_metrics(labels[keep], values["logits"][keep])
        cs, _ = concept_metrics(values["p"][keep], truth[keep])
        sensitivity.append(dict(model=arm, images=int(keep.sum()),
            **{k: task[k] for k in ("Overall", "Macro_F1", "Balanced", "Worst")},
            ClassLevel_concept_accuracy=cs["accuracy"], ClassLevel_concept_macro_F1=cs["macro_F1"]))
    csv_new(report / "VAL1197_duplicate_sensitivity.csv", sensitivity)
    json_new(report / "EVALUATION_AUDIT.json", dict(status="COMPLETE", protocol=PROTOCOL,
        stagea_seed=1, finetune_seed=0, StageA1_source=source, student_checkpoints=identities,
        official_DINO_VAL_cache_sha256=p["pins"]["dino_VAL_cache_sha256"],
        forward_audits=forward_audits, environment=environment(device), overlap=overlap,
        class_level_concepts_reporting_only=True, GT_in_model_inputs=False,
        independent_StageA_training=True, independent_L_or_data_split=False,
        writer_scope="isolated new run only; loaded artifact and source identities checked",
        no_epoch_or_seed_selection=True, TEST_opened=False, no_TEST_entry_point=True,
        RUN_sha256=sha(out / "RUN.json"), all_training_gate_sha256=sha(out / "ALL_TRAINING_COMPLETE.json")))
    lines = ["# Independent StageA1 / paired FT0 B vs original Top1 C3T", "",
        "One new independently trained StageA; the concept-L set, data split and external pretraining are shared.",
        "All results are fixed final VAL1198; TEST was not accessed. No best-epoch/seed selection.", "",
        "| Model | Overall % | Macro-F1 % | Balanced % | Worst % | Class concept Acc % |",
        "|---|---:|---:|---:|---:|---:|"]
    for r in metrics:
        lines.append("| " + r["model"] + " | " + " | ".join(f"{100*r[k]:.4f}" for k in
            ("Overall", "Macro_F1", "Balanced", "Worst", "ClassLevel_concept_accuracy")) + " |")
    lines += ["", "D-B: " + json.dumps(paired, ensure_ascii=False), "",
        "Do not pool the four StageA0 fine-tuning repeats and one StageA1 endpoint as five independent StageA seeds.",
        "Report the StageA1 pair separately beside the frozen StageA0/FT0 pair; no hyperparameter changes follow these results.",
        "Class-level concept scores are proxy-attribute agreement, not image-specific or causal faithfulness.",
        "Full VAL1198 retains the known TRAIN3340/VAL3310 same-byte duplicate; VAL1197 sensitivity is separate.",
        "Source, initialization, frozen scope, update budget and consumed-input pairing are in the run audit files.", ""]
    with (report / "RESULTS.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    initialize(p, c, out, guard)
    json_new(out / "FINAL_VAL_COMPLETE.json", dict(status="COMPLETE", protocol=PROTOCOL, TEST_opened=False,
        report=report.relative_to(ROOT).as_posix(), metrics_sha256=sha(report / "VAL_metrics.csv"),
        paired_sha256=sha(report / "VAL_paired_D_minus_B.csv")))
    guard.clean()
    print("FIXED_FINAL_VAL_COMPLETE", report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    p, c, out = settings()
    guard = Guard(p, c, out)
    try:
        initialize(p, c, out, guard)
        execute(p, c, out, guard, args.device)
    except BaseException as error:
        fail(out, "evaluation", error)
        raise


if __name__ == "__main__":
    main()
