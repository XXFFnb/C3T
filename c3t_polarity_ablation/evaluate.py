"""OWNER ONLY: fixed final VAL, four-method summary, audit and explicit lightweight ZIP."""
import csv
import zipfile
from .common import ROOT, PACKAGE, PROTOCOL, FILES, ARMS, setup, require, read_json, sha, json_new, csv_new, fail
from .runtime import context, prepare, verify_native, endpoint, completed, finish_all, variant_protocol


def load_new(out, variant, seed, data, device):
    import torch
    from c3t.method import make_student, assert_frozen
    from concept_consistent_reweight.audit import verify_state
    path = endpoint(out, variant, seed) / "model_epoch20.pt"
    audit = read_json(path.parent / "training_audit.json")
    require(sha(path) == audit["checkpoint_sha256"], "final new checkpoint changed")
    packed = torch.load(path, map_location="cpu", weights_only=True)
    require(packed["protocol"] == variant_protocol(variant) and packed["arm"] == "D"
        and packed["stagea_seed"] == 0 and packed["finetune_seed"] == seed and packed["epoch"] == 20 and packed["global_step"] == 1500
        and packed["initial_checkpoint_sha256"] == data["source"]["checkpoint_sha256"]
        and packed["attributes_sha256"] == data["attr_meta"]["attributes_sha256"]
        and packed["cache_sha256"] == data["cache_audit"]["cache_sha256"] and packed["schedule_sha256"] == data["inputs"][seed][1]["sha256"]
        and packed["adapter_config"] == data["c"]["adapter"] and packed["fusion_interface"] == data["c"]["fusion_interface"]
        and packed["training_source_sha256"] == read_json(out / "RUN.json")["training_source_sha256"]
        and len(packed["state_dict"]) == 450 and len(packed["adapter_state_dict"]) == 4, "wrong variant/checkpoint/native interface")
    model, initial = make_student(data["c"], data["source"], "B", device)
    model.core.load_state_dict(packed["state_dict"], strict=True)
    model.adapter.load_state_dict(packed["adapter_state_dict"], strict=True)
    verify_state(model.core, packed["state_dict"]); verify_state(model.adapter, packed["adapter_state_dict"])
    verify_state(model.core, initial, frozen_only=True)
    model.eval().requires_grad_(False); assert_frozen(model, inference=True)
    return model


def old_D_predictions(p, data, rows, labels, truth):
    import numpy as np
    from concept_consistent_reweight.evaluation import task_metrics, concept_metrics
    reference = data["mp"]["original_VAL_reference"]
    directory = ROOT / reference["run"] / reference["report"]
    for name, digest in reference["artifact_sha256"].items():
        require(sha(directory / name) == digest, "frozen original D VAL artifact changed: " + name)
    path = ROOT / p["historical_D_predictions"]
    require(sha(path) == p["historical_D_prediction_sha256"] == reference["artifact_sha256"]["VAL_predictions.npz"], "wrong original D prediction arrays")
    identities = read_json(directory / "checkpoint_identities.json")
    identities = {(int(r["finetune_seed"]), r["arm"]): r for r in identities.values()}
    with (directory / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        recorded = {(int(r["finetune_seed"]), r["arm"]): r for r in csv.DictReader(stream)}
    ids = np.asarray([r["image_id"] for r in rows])
    with (directory / "VAL_image_predictions.csv").open(newline="", encoding="utf-8") as stream:
        image_rows = {(int(r["finetune_seed"]), r["arm"], r["image_id"]): r for r in csv.DictReader(stream)}
    predictions = {}
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["image_ids"], ids); np.testing.assert_array_equal(saved["labels"], labels)
        for seed in range(4):
            pin = data["mp"]["original_D"][str(seed)]
            identity = identities[(seed, "D")]
            require(identity["checkpoint_sha256"] == pin["sha256"] and identity["training_audit_sha256"] == pin["training_audit_sha256"]
                and identity["stagea_seed"] == 0 and identity["epoch"] == 20 and identity["optimizer_updates"] == 1500
                and identity["strict_loaded"] and not identity["TEST_opened"], "old saved predictions/checkpoint identities differ")
            values = {k: saved[f"seed{seed}_D_" + k].copy() for k in ("p", "logits")}
            require(values["p"].shape == (1198, 112) and values["logits"].shape == (1198, 200)
                and all(np.isfinite(v).all() for v in values.values()) and ((values["p"] >= 0) & (values["p"] <= 1)).all(), "invalid old native arrays")
            for i, row in enumerate(rows):
                old = image_rows[(seed, "D", row["image_id"])]
                require(int(old["class_id"]) == row["label"] and int(old["prediction"]) == int(values["logits"][i].argmax()), "old per-image ID/prediction mismatch")
            scores, _, _ = task_metrics(labels, values["logits"])
            concepts, _ = concept_metrics(values["p"], truth)
            for key in ("Overall", "Macro_F1", "Balanced", "Worst"):
                require(scores[key] == float(recorded[(seed, "D")][key]), "original D task metric does not exactly replay")
            require(concepts["accuracy"] == float(recorded[(seed, "D")]["ClassLevel_concept_accuracy"])
                and concepts["macro_F1"] == float(recorded[(seed, "D")]["ClassLevel_concept_macro_F1"]), "original D concept metric differs")
            predictions[f"seed{seed}_D"] = values
    return predictions, dict(source=path.relative_to(ROOT).as_posix(), sha256=sha(path), all_ids_labels_predictions_metrics_exact=True,
        checkpoints={str(s): data["mp"]["original_D"][str(s)]["sha256"] for s in range(4)}, inference_replayed_from_frozen_arrays=True)


def coverage_and_gradients(out, data):
    coverage, gradient_rows = [], []
    for seed in range(4):
        for variant in ("D",) + ARMS:
            directory = data["references"][seed]["checkpoint"].parent if variant == "D" else endpoint(out, variant, seed)
            a = read_json(directory / "training_audit.json")
            identity = None if variant == "D" else read_json(directory / "ABLATION_IDENTITY.json")
            denominator = a["legal_L_BCE_exposures"] * 112
            selected = a["eligible_C3T_slot_exposures"]
            coverage.append(dict(variant=variant, ft_seed=seed, actual_auxiliary_slots=selected, legal_L_slot_exposures=denominator,
                actual_valid_fraction=selected / denominator, active_batches=a["C3T_active_batches"],
                correct_D_same_state_slots=selected if identity is None else identity["same_state_correct_D_slots"],
                changed_sign_slots=0 if identity is None else identity["changed_sign_slots"],
                unchanged_sign_batches=None if identity is None else identity["unchanged_sign_batches"],
                original_D_trajectory_slots=data["references"][seed]["audit"]["eligible_C3T_slot_exposures"],
                across_trajectory_coverage_not_claimed_matched=True))
            if variant == "D":
                continue  # Original D direction probes did not save these same-state ablation comparisons.
            magnitude = read_json(directory / "auxiliary_gradient_magnitudes.json")["probes"]
            for probe in magnitude:
                for group, values in probe["same_state_direction"].items():
                    gradient_rows.append(dict(variant=variant, ft_seed=seed, epoch=probe["epoch"], step=probe["step"], group=group,
                        **values, base_norm=probe["base_group_norms"].get(group),
                        scaled_aux_to_base=probe["extra_scaled_to_base_ratio"].get(group)))
    return coverage, gradient_rows


def package_lite(p, out, guard):
    archive = out / "C3T_POLARITY_ABLATION_RESULTS_LITE.zip"
    receipt = out / "ZIP_DELIVERY.json"
    if receipt.exists():
        old = read_json(receipt)
        require(sha(archive) == old["archive_sha256"], "existing delivery ZIP changed")
        print("POLARITY_RESULTS_LITE_ZIP", archive, "bytes", old["archive_bytes"], flush=True)
        return
    require(not archive.exists(), "partial/unregistered ZIP; preserve instead of overwrite")
    paths = [PACKAGE / n for n in FILES]
    paths += [out / n for n in ("RUN.json", "resolved_protocol.json", "ALGEBRA_PASS.json", "PREFLIGHT_PASS.json", "TECHNICAL_PASS.json", "TRAIN_INPUTS.json", "TRAIN_ONLY_PREFLIGHT.json",
        "FROZEN_TRAIN_L_IDENTITY.json", "ALL_TRAINING_COMPLETE.json", "FINAL_EVALUATION_COMPLETE.json", "TRAIN_manifest.csv", "concept_order.json")]
    if (out / "CPU_IMPORT_SMOKE.json").exists():
        paths.append(out / "CPU_IMPORT_SMOKE.json")
    paths += [x for x in (out / "evaluation").iterdir() if x.is_file() and x.suffix in (".csv", ".md", ".json")]
    source_map = read_json(out / "RUN.json")["source_sha256"]
    paths += [out / "source_snapshot" / name for name in source_map]
    for variant in ARMS:
        paths.append(out / variant / "RUN.json")
        for seed in range(4):
            directory = endpoint(out, variant, seed)
            paths += [directory / n for n in ("ABLATION_IDENTITY.json", "training_audit.json", "initialization_and_scope.json",
                "epoch_curves.csv", "auxiliary_gradient_magnitudes.json", "q_derivative_and_gradient_routes.json", "gradient_and_freeze_audit.json",
                "TRAIN_actual_class_supervision.csv", "TRAIN_actual_concept_supervision.csv", "zero_adapter_C0_replay.json")]
    unique = {str(path.relative_to(ROOT)): path for path in paths}
    manifest = dict(included=[dict(path=name, bytes=path.stat().st_size, sha256=sha(path)) for name, path in sorted(unique.items())],
        excluded=["all checkpoints and tensors", "TRAIN CLS caches", "per-batch full receipts retained locally", "VAL full p/logits NPZ retained locally", "cache/access logs", "CPU first-attempt debug archive retained locally"],
        raw_prediction_source="evaluation/VAL_predictions.npz", raw_prediction_sha256=sha(out / "evaluation/VAL_predictions.npz"),
        first_CPU_failure_archive="c3t_polarity_ablation/runs/CPU_ALGEBRA_ATTEMPT1_DTYPE_FAIL_20261116")
    json_new(out / "LITE_PACKAGE_MANIFEST.json", manifest)
    unique[str((out / "LITE_PACKAGE_MANIFEST.json").relative_to(ROOT))] = out / "LITE_PACKAGE_MANIFEST.json"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as packet:
        for name, path in sorted(unique.items()):
            packet.write(path, name)
    guard.clean()
    json_new(receipt, dict(archive=str(archive), archive_sha256=sha(archive), archive_bytes=archive.stat().st_size,
        files=len(unique), no_checkpoint_or_cache_included=True))
    print("POLARITY_RESULTS_LITE_ZIP", archive, "bytes", archive.stat().st_size, flush=True)


def run(p, out, device_name, package):
    c, source, repeat, mp, inherited, guard = context(p, out, "FINAL_VAL")
    with guard:
        data = prepare(p, out, c, source, repeat, mp, inherited, guard)
        verify_native(p, out)
        require(finish_all(out, p, data) is not None, "all12 final endpoints required before ANY VAL")
        report = out / "evaluation"
        guard.phase = "EVALUATION_ONLY"
        if (out / "FINAL_EVALUATION_COMPLETE.json").exists():
            done = read_json(out / "FINAL_EVALUATION_COMPLETE.json")
            require(sha(report / "EVALUATION_AUDIT.json") == done["audit_sha256"], "completed evaluation audit changed")
            audit = read_json(report / "EVALUATION_AUDIT.json")
            require(sha(report / "VAL_predictions.npz") == audit["predictions_sha256"] and audit["RUN_sha256"] == sha(out / "RUN.json"), "completed evaluation identity changed")
            require(all(sha(out / name) == digest for name, digest in audit["result_sha256"].items()), "completed result table changed")
            if package:
                package_lite(p, out, guard)
            print("REUSE_COMPLETE_POLARITY_EVALUATION extra_model_forwards=0", report, flush=True)
            return
        require(not report.exists(), "partial evaluation preserved; no automatic restart/overwrite")
        import numpy as np
        import torch
        from multi_competitor_c3t.method import runtime, environment
        from c3t_finetune_seeds.evaluate import val_features
        from concept_consistent_reweight.data import load_val_for_evaluation
        from concept_consistent_reweight.evaluation import task_metrics, concept_metrics, compare
        from concept_consistent_reweight.audit import state_sha, npz_new
        from dino_sscbe.evaluate import infer_adapter
        device = runtime(device_name)
        require(environment(device) == data["cache_audit"]["environment"], "original evaluation backend changed")
        rows, truth, overlap = load_val_for_evaluation(c, source, data["rows"], data["names"], guard)
        labels, ids = np.asarray([r["label"] for r in rows], np.int64), np.asarray([r["image_id"] for r in rows])
        features = val_features(repeat, rows, labels)
        predictions, D_replay = old_D_predictions(p, data, rows, labels, truth)
        inference = {}
        for variant in ARMS:
            for seed in range(4):
                model = load_new(out, variant, seed, data, device)
                before = state_sha(model.state_dict())
                key = f"seed{seed}_{variant}"
                predictions[key], inference[key] = infer_adapter(model, rows, c, features, device)
                require(state_sha(model.state_dict()) == before, "VAL changed weights or BN")
                del model
                torch.cuda.empty_cache()
        metrics, sensitivity, pairs, sensitive_pairs, changes, classes, concepts = [], [], [], [], [], [], []
        keep = ~np.isin(ids, p["duplicate_exclude_ids"])
        require(int(keep.sum()) == 1197, "fixed duplicate sensitivity ID absent")
        for size, mask in ((1198, np.ones(1198, bool)), (1197, keep)):
            scores, concept_scores = {}, {}
            sub = {key: {k: v[mask] for k, v in value.items()} for key, value in predictions.items()}
            sub_rows = [r for i, r in enumerate(rows) if mask[i]]
            for key, values in sub.items():
                seed_text, variant = key.split("_", 1); seed = int(seed_text[4:])
                scores[key], cls, _ = task_metrics(labels[mask], values["logits"])
                concept_scores[key], detail = concept_metrics(values["p"], truth[mask])
                record = dict(variant=variant, ft_seed=seed, stagea_seed=0, epoch=20, updates=1500,
                    **{k: scores[key][k] for k in ("Overall", "Macro_F1", "Balanced", "Worst", "images", "correct")},
                    ClassLevel_concept_accuracy=concept_scores[key]["accuracy"], ClassLevel_concept_macro_F1=concept_scores[key]["macro_F1"])
                if size == 1198:
                    metrics.append(record)
                    classes.extend(dict(variant=variant, ft_seed=seed, **r) for r in cls)
                    concepts.extend(dict(variant=variant, ft_seed=seed, **r) for r in detail)
                else:
                    sensitivity.append(record)
            for seed in range(4):
                for variant in ARMS:
                    candidate, reference = f"seed{seed}_{variant}", f"seed{seed}_D"
                    delta, detail = compare(candidate, reference, sub, labels[mask], sub_rows, scores, concept_scores)
                    delta.update(variant=variant, ft_seed=seed, ClassLevel_concept_macro_F1_delta_pp=100 * (concept_scores[candidate]["macro_F1"] - concept_scores[reference]["macro_F1"]))
                    if size == 1198:
                        pairs.append(delta); changes.extend(detail)
                    else:
                        sensitive_pairs.append(delta)
        metric_keys = ("Overall", "Macro_F1", "Balanced", "Worst", "ClassLevel_concept_accuracy", "ClassLevel_concept_macro_F1")
        summaries, paired_summaries = [], []
        for variant in ("D",) + ARMS:
            selected = sorted((r for r in metrics if r["variant"] == variant), key=lambda r: r["ft_seed"])
            require([r["ft_seed"] for r in selected] == [0, 1, 2, 3], "missing/selected seed in summary")
            for key in metric_keys:
                values = np.asarray([r[key] for r in selected]) * 100
                summaries.append(dict(variant=variant, metric=key, seeds="0,1,2,3", count=4,
                    mean_percent=float(values.mean()), sample_std_percent=float(values.std(ddof=1)), ddof=1))
        for variant in ARMS:
            selected = sorted((r for r in pairs if r["variant"] == variant), key=lambda r: r["ft_seed"])
            for key in ("Overall_delta_pp", "Macro_F1_delta_pp", "Balanced_delta_pp", "ClassLevel_concept_macro_F1_delta_pp"):
                values = -np.asarray([r[key] for r in selected])  # D minus ablation, all four seeds retained.
                paired_summaries.append(dict(reference="D", ablation=variant, metric="D_minus_ablation_" + key,
                    mean_pp=float(values.mean()), sample_std_pp=float(values.std(ddof=1)), all4_strictly_positive=bool((values > 0).all()),
                    positive_seeds=int((values > 0).sum()), zero_seeds=int((values == 0).sum()), ddof=1))
        coverage, gradient_rows = coverage_and_gradients(out, data)
        support = {}
        for variant in ("FLIP", "SHUFFLE"):
            main = next(r for r in paired_summaries if r["ablation"] == variant and r["metric"] == "D_minus_ablation_Overall_delta_pp")
            macro = next(r for r in paired_summaries if r["ablation"] == variant and r["metric"] == "D_minus_ablation_Macro_F1_delta_pp")
            support[variant] = main["all4_strictly_positive"] and macro["mean_pp"] > 0
        decision = dict(polarity_design_has_descriptive_stable_support=all(support.values()), comparisons=support,
            verdict="SUPPORT_CORRECT_POLARITY_IN_THIS_FIXED_SETTING" if all(support.values()) else "NO_STABLE_POLARITY_ADVANTAGE_REPORT_WITHOUT_SEARCH",
            statistical_significance_claim=False, independent_StageA_initializations=1, finetune_seeds=4,
            RANDOM_RIVAL_coverage_confounded=True, sign_arm_gradient_norms_not_matched=True, TEST_accessed=False, no_automatic_followup=True)
        report.mkdir(exist_ok=False)
        csv_new(report / "metrics_per_seed.csv", metrics); csv_new(report / "summary_mean_sample_std.csv", summaries)
        csv_new(report / "paired_vs_D_per_seed.csv", pairs); csv_new(report / "paired_D_minus_ablation_summary.csv", paired_summaries)
        csv_new(report / "paired_image_changes.csv", changes); csv_new(report / "all_200_class_metrics.csv", classes)
        csv_new(report / "all_112_concept_metrics.csv", concepts); csv_new(report / "VAL1197_metrics.csv", sensitivity)
        csv_new(report / "VAL1197_paired_vs_D.csv", sensitive_pairs); csv_new(report / "TRAIN_supervision_coverage.csv", coverage)
        csv_new(report / "TRAIN_auxiliary_gradient_direction_probes.csv", gradient_rows)
        csv_new(report / "VAL_image_predictions.csv", (dict(image_id=row["image_id"], class_id=row["label"],
            **{key: int(value["logits"][i].argmax()) for key, value in predictions.items()}) for i, row in enumerate(rows)))
        npz_new(report / "VAL_predictions.npz", image_ids=ids, labels=labels, image_sha256=np.asarray([r["image_sha256"] for r in rows]),
            **{key + "_" + name: value for key, values in predictions.items() for name, value in values.items()})
        json_new(report / "DECISION.json", decision)
        lines = ["# C3T polarity necessity ablation", "", "All four FT seeds share ONE StageA0; fixed20epoch/1500updates; VAL only.", "",
            "| Method | Overall mean ± sample std % | Macro-F1 mean ± sample std % | Balanced mean ± sample std % | Concept Macro-F1 mean ± sample std % |",
            "|---|---:|---:|---:|---:|"]
        for variant in ("D",) + ARMS:
            cells = []
            for key in ("Overall", "Macro_F1", "Balanced", "ClassLevel_concept_macro_F1"):
                item = next(r for r in summaries if r["variant"] == variant and r["metric"] == key)
                cells.append(f'{item["mean_percent"]:.4f} ± {item["sample_std_percent"]:.4f}')
            lines.append("| " + variant + " | " + " | ".join(cells) + " |")
        lines += ["", "Decision: " + decision["verdict"], "", "Read paired_vs_D_per_seed.csv and all four seeds; no best seed selection.",
            "D/FLIP/SHUFFLE masks match only at the SAME model state; training trajectories can select different current rivals.",
            "RANDOM_RIVAL changes lawful coverage; performance differences alone do not isolate rival semantics.",
            "Fixed0.1 coefficients do not match auxiliary gradient norms. Private shuffle is never retried to force changes.",
            "Concept scores use class-level proxy attributes; concept Macro-F1 averages112 positive-concept F1 values at0.5.",
            "Known TRAIN3340/VAL3310 content duplicate retained in primary1198; fixed1197 sensitivity reported separately.",
            "No TEST, epoch selection, tuning or causal-concept claim. CPU dtype fixture failure is archived and described in PREFLIGHT_REVIEW.md.", ""]
        with (report / "RESULTS.md").open("x", encoding="utf-8") as stream:
            stream.write("\n".join(lines))
        guard.clean()
        result_hashes = {str(path.relative_to(out)): sha(path) for path in report.iterdir() if path.is_file()}
        json_new(report / "EVALUATION_AUDIT.json", dict(status="COMPLETE", protocol=PROTOCOL, RUN_sha256=sha(out / "RUN.json"),
            D_replay=D_replay, new_inference=inference, overlap=overlap, predictions_sha256=sha(report / "VAL_predictions.npz"),
            result_sha256=result_hashes, concept_GT_reporting_only=True, all12_before_VAL=True, TEST_opened=False))
        json_new(out / "FINAL_EVALUATION_COMPLETE.json", dict(status="COMPLETE", protocol=PROTOCOL,
            audit_sha256=sha(report / "EVALUATION_AUDIT.json"), decision=decision, TEST_opened=False))
        print("POLARITY_FINAL_VAL_AND_SUMMARY_COMPLETE", report, flush=True)
        if package:
            package_lite(p, out, guard)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--package-lite", action="store_true")
    args = parser.parse_args()
    p, out = setup()
    try:
        run(p, out, args.device, args.package_lite)
    except BaseException as error:
        fail(out, "evaluate", error)
        raise


if __name__ == "__main__":
    main()
