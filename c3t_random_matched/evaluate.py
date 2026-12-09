"""OWNER ONLY: all-four final VAL, frozen HARD pairing, ddof1 summary and lightweight ZIP."""
import csv
import types
import zipfile
from .common import ROOT, PACKAGE, PROTOCOL, FILES, setup, require, read_json, sha, json_new, csv_new, fail
from .runtime import context, prepare, verify_native, endpoint, finish_all


def load_model(out, seed, data, device):
    from c3t_polarity_ablation.evaluate import load_new
    namespace = dict(load_new.__globals__, endpoint=lambda output, variant, ft: endpoint(output, ft),
                     variant_protocol=lambda variant: PROTOCOL)
    function = types.FunctionType(load_new.__code__, namespace, "load_RANDOM_MATCHED")
    return function(out, "RANDOM_MATCHED", seed, data, device)


def train_diagnostics(out, data):
    coverage, ranks, gradients, classes, concepts, candidates = [], [], [], [], [], []
    for seed in range(4):
        directory = endpoint(out, seed)
        actual = read_json(directory / "training_audit.json")
        identity = read_json(directory / "MATCHED_IDENTITY.json")
        old = data["references"][seed]["audit"]
        for variant, a, count, fall in (("HARD", old, old["eligible_C3T_slot_exposures"], None),
                                      ("RANDOM_MATCHED", actual, identity["actual_slots"], identity["fallback_slots"])):
            denominator = a["legal_L_BCE_elements"]
            coverage.append(dict(variant=variant, ft_seed=seed, selected_slots=count, legal_L_slot_exposures=denominator,
                coverage=count / denominator, fallback_slots=fall, fallback_fraction=fall / count if fall is not None and count else None,
                same_state_HARD_slots=count if variant == "HARD" else identity["same_state_HARD_slots"],
                original_HARD_trajectory_slots=old["eligible_C3T_slot_exposures"], active_batches=a["C3T_active_batches"],
                cross_trajectory_coverage_not_matched=True, gradient_magnitude_not_matched=True))
        for filename, target in (("TRAIN_sampled_rival_ranks.csv", ranks), ("TRAIN_matched_class_coverage.csv", classes),
                                 ("TRAIN_matched_concept_coverage.csv", concepts), ("TRAIN_candidate_pool_sizes.csv", candidates)):
            with (directory / filename).open(newline="", encoding="utf-8") as stream:
                target.extend(dict(variant="RANDOM_MATCHED", ft_seed=seed, **{k: v for k, v in row.items() if k != "ft_seed"}) for row in csv.DictReader(stream))
        probes = read_json(directory / "auxiliary_gradient_magnitudes.json")["probes"]
        for probe in probes:
            for group, values in probe["same_state_direction"].items():
                gradients.append(dict(ft_seed=seed, epoch=probe["epoch"], step=probe["step"], group=group,
                    **values, base_norm=probe["base_group_norms"].get(group),
                    scaled_aux_to_base=probe["extra_scaled_to_base_ratio"].get(group),
                    HARD_gradient_reference="same RANDOM_MATCHED model state, not original HARD training trajectory"))
    return coverage, ranks, gradients, classes, concepts, candidates


def package_lite(out, guard):
    archive = out / "C3T_RANDOM_MATCHED_RESULTS_LITE.zip"
    receipt = out / "ZIP_DELIVERY.json"
    if receipt.exists():
        value = read_json(receipt)
        require(sha(archive) == value["archive_sha256"], "registered ZIP changed")
        print("RANDOM_MATCHED_RESULTS_LITE_ZIP", archive, "bytes", value["archive_bytes"], flush=True)
        return
    require(not archive.exists(), "partial ZIP preserved; never overwrite")
    paths = [PACKAGE / name for name in FILES]
    paths += [out / name for name in ("RUN.json", "resolved_protocol.json", "ALGEBRA_PASS.json", "TECHNICAL_PASS.json", "PREFLIGHT_PASS.json",
        "TRAIN_INPUTS.json", "TRAIN_ONLY_PREFLIGHT.json", "FROZEN_TRAIN_L_IDENTITY.json", "ALL_TRAINING_COMPLETE.json",
        "FINAL_EVALUATION_COMPLETE.json", "TRAIN_manifest.csv", "concept_order.json")]
    if (out / "CPU_IMPORT_SMOKE.json").exists():
        paths.append(out / "CPU_IMPORT_SMOKE.json")
    paths += [out / "source_snapshot" / name for name in read_json(out / "RUN.json")["source_sha256"]]
    paths += [x for x in (out / "evaluation").iterdir() if x.is_file() and x.suffix in (".json", ".csv", ".md")]
    for seed in range(4):
        paths += [endpoint(out, seed) / name for name in ("MATCHED_IDENTITY.json", "training_audit.json", "initialization_and_scope.json",
            "epoch_curves.csv", "auxiliary_gradient_magnitudes.json", "q_derivative_and_gradient_routes.json", "gradient_and_freeze_audit.json",
            "zero_adapter_C0_replay.json", "TRAIN_actual_sampled_rival_pairs.csv")]
    unique = {str(path.relative_to(ROOT)): path for path in paths}
    manifest = dict(included=[dict(path=name, bytes=path.stat().st_size, sha256=sha(path)) for name, path in sorted(unique.items())],
        excluded=["checkpoints", "DINO caches", "full p/logits NPZ", "full per-batch receipts/telemetry", "runtime/cache/access logs", "per-image supervision tensors"],
        raw_prediction_source="evaluation/VAL_predictions.npz", raw_prediction_sha256=sha(out / "evaluation/VAL_predictions.npz"))
    json_new(out / "LITE_PACKAGE_MANIFEST.json", manifest)
    unique[str((out / "LITE_PACKAGE_MANIFEST.json").relative_to(ROOT))] = out / "LITE_PACKAGE_MANIFEST.json"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as packet:
        for name, path in sorted(unique.items()):
            packet.write(path, name)
    guard.clean()
    json_new(receipt, dict(archive=str(archive), archive_sha256=sha(archive), archive_bytes=archive.stat().st_size,
        files=len(unique), no_checkpoint_or_cache_included=True))
    print("RANDOM_MATCHED_RESULTS_LITE_ZIP", archive, "bytes", archive.stat().st_size, flush=True)


def run(p, out, device_name, package):
    c, source, repeat, mp, inherited, guard = context(p, out, "FINAL_VAL")
    with guard:
        data = prepare(p, out, c, source, repeat, mp, inherited, guard)
        verify_native(p, out)
        require(finish_all(out, data) is not None, "all four endpoints required before any VAL")
        guard.phase = "EVALUATION_ONLY"
        report = out / "evaluation"
        if (out / "FINAL_EVALUATION_COMPLETE.json").exists():
            done = read_json(out / "FINAL_EVALUATION_COMPLETE.json")
            require(sha(report / "EVALUATION_AUDIT.json") == done["audit_sha256"], "completed audit changed")
            audit = read_json(report / "EVALUATION_AUDIT.json")
            require(audit["RUN_sha256"] == sha(out / "RUN.json")
                and all(sha(out / name) == digest for name, digest in audit["result_sha256"].items()), "completed result identity changed")
            if package:
                package_lite(out, guard)
            print("REUSE_COMPLETE_RANDOM_MATCHED_EVALUATION extra_forwards=0", report, flush=True)
            return
        require(not report.exists(), "partial evaluation preserved; no implicit restart")
        import numpy as np
        import torch
        from multi_competitor_c3t.method import runtime, environment
        from c3t_finetune_seeds.evaluate import val_features
        from c3t_polarity_ablation.evaluate import old_D_predictions
        from concept_consistent_reweight.data import load_val_for_evaluation
        from concept_consistent_reweight.evaluation import task_metrics, concept_metrics, compare
        from concept_consistent_reweight.audit import state_sha, npz_new
        from dino_sscbe.evaluate import infer_adapter
        device = runtime(device_name)
        require(environment(device) == data["cache_audit"]["environment"], "historical final evaluation backend changed")
        rows, truth, overlap = load_val_for_evaluation(c, source, data["rows"], data["names"], guard)
        ids = np.asarray([r["image_id"] for r in rows]); labels = np.asarray([r["label"] for r in rows], np.int64)
        features = val_features(repeat, rows, labels)
        frozen, replay = old_D_predictions(p, data, rows, labels, truth)
        predictions = {key.replace("_D", "_HARD"): values for key, values in frozen.items()}
        timing = {}
        for seed in range(4):
            model = load_model(out, seed, data, device)
            before = state_sha(model.state_dict())
            key = f"seed{seed}_RANDOM_MATCHED"
            predictions[key], timing[key] = infer_adapter(model, rows, c, features, device)
            require(state_sha(model.state_dict()) == before, "VAL changed weights or BN")
            del model
            torch.cuda.empty_cache()
        metrics, sensitivity, pairs, sensitive_pairs, changes, classes, concepts = [], [], [], [], [], [], []
        keep = ~np.isin(ids, p["duplicate_exclude_ids"])
        require(int(keep.sum()) == 1197, "fixed inherited duplicate ID missing")
        for size, mask in ((1198, np.ones(1198, bool)), (1197, keep)):
            scores, cscores = {}, {}
            subset = {key: {name: value[mask] for name, value in values.items()} for key, values in predictions.items()}
            subrows = [row for i, row in enumerate(rows) if mask[i]]
            for key, values in subset.items():
                seed_text, variant = key.split("_", 1); seed = int(seed_text[4:])
                scores[key], cls, _ = task_metrics(labels[mask], values["logits"])
                cscores[key], detail = concept_metrics(values["p"], truth[mask])
                record = dict(variant=variant, ft_seed=seed, stagea_seed=0, epoch=20, optimizer_updates=1500,
                    **{name: scores[key][name] for name in ("Overall", "Macro_F1", "Balanced", "Worst", "images", "correct")},
                    ClassLevel_concept_accuracy=cscores[key]["accuracy"], ClassLevel_concept_macro_F1=cscores[key]["macro_F1"])
                if size == 1198:
                    metrics.append(record)
                    classes.extend(dict(variant=variant, ft_seed=seed, **r) for r in cls)
                    concepts.extend(dict(variant=variant, ft_seed=seed, **r) for r in detail)
                else:
                    sensitivity.append(record)
            for seed in range(4):
                candidate, reference = f"seed{seed}_RANDOM_MATCHED", f"seed{seed}_HARD"
                delta, detail = compare(candidate, reference, subset, labels[mask], subrows, scores, cscores)
                delta.update(ft_seed=seed, ClassLevel_concept_macro_F1_delta_pp=100 * (cscores[candidate]["macro_F1"] - cscores[reference]["macro_F1"]))
                if size == 1198:
                    pairs.append(delta); changes.extend(detail)
                else:
                    sensitive_pairs.append(delta)
        metric_names = ("Overall", "Macro_F1", "Balanced", "Worst", "ClassLevel_concept_accuracy", "ClassLevel_concept_macro_F1")
        summaries, paired = [], []
        for variant in ("HARD", "RANDOM_MATCHED"):
            selected = sorted((r for r in metrics if r["variant"] == variant), key=lambda r: r["ft_seed"])
            require([r["ft_seed"] for r in selected] == [0, 1, 2, 3], "all four seeds required, no best seed")
            for name in metric_names:
                values = np.asarray([r[name] for r in selected]) * 100
                summaries.append(dict(variant=variant, metric=name, seeds="0,1,2,3", count=4,
                    mean_percent=float(values.mean()), sample_std_percent=float(values.std(ddof=1)), ddof=1))
        for name in ("Overall_delta_pp", "Macro_F1_delta_pp", "Balanced_delta_pp", "ClassLevel_concept_macro_F1_delta_pp"):
            values = -np.asarray([r[name] for r in sorted(pairs, key=lambda r: r["ft_seed"])])
            paired.append(dict(metric="HARD_minus_RANDOM_MATCHED_" + name, mean_pp=float(values.mean()), sample_std_pp=float(values.std(ddof=1)),
                positive_seeds=int((values > 0).sum()), zero_seeds=int((values == 0).sum()), all4_strictly_positive=bool((values > 0).all()), ddof=1))
        overall, macro = paired[0], paired[1]
        stable = overall["all4_strictly_positive"] and macro["mean_pp"] > 0
        decision = dict(verdict="DESCRIPTIVE_STABLE_HARD_ADVANTAGE_IN_THIS_SETTING" if stable else "NO_DESCRIPTIVE_STABLE_HARD_ADVANTAGE",
            same_state_coverage_and_signs_exact=True, cross_trajectory_coverage_matched=False, gradient_magnitudes_matched=False,
            inference_from_per_concept_rivals_not_a_single_image_rival=True, statistical_significance_claim=False,
            independent_StageA_initializations=1, finetune_seeds=4, TEST_opened=False, no_automatic_followup=True)
        coverage, ranks, gradients, class_cov, concept_cov, candidates = train_diagnostics(out, data)
        report.mkdir(exist_ok=False)
        for name, values in (("metrics_per_seed.csv", metrics), ("summary_mean_sample_std.csv", summaries),
            ("paired_RANDOM_MATCHED_minus_HARD_per_seed.csv", pairs), ("paired_HARD_minus_RANDOM_MATCHED_summary.csv", paired),
            ("paired_image_changes.csv", changes), ("all_200_class_metrics.csv", classes), ("all_112_concept_metrics.csv", concepts),
            ("VAL1197_metrics.csv", sensitivity), ("VAL1197_paired_changes.csv", sensitive_pairs),
            ("TRAIN_supervision_coverage.csv", coverage), ("TRAIN_sampled_rival_rank_distribution.csv", ranks),
            ("TRAIN_auxiliary_gradient_direction_probes.csv", gradients), ("TRAIN_class_coverage.csv", class_cov),
            ("TRAIN_concept_coverage.csv", concept_cov), ("TRAIN_candidate_pool_size_distribution.csv", candidates)):
            csv_new(report / name, values)
        csv_new(report / "VAL_image_predictions.csv", (dict(image_id=row["image_id"], class_id=row["label"],
            **{key: int(value["logits"][i].argmax()) for key, value in predictions.items()}) for i, row in enumerate(rows)))
        npz_new(report / "VAL_predictions.npz", image_ids=ids, labels=labels, image_sha256=np.asarray([r["image_sha256"] for r in rows]),
            **{key + "_" + name: value for key, values in predictions.items() for name, value in values.items()})
        json_new(report / "DECISION.json", decision)
        lines = ["# C3T same-state coverage-matched random rival", "", "ONE StageA0, all four FT seeds, fixed epoch20/1500 updates; VAL only.", "",
            "| Method | Overall mean ± sample std % | Macro-F1 | Balanced | Class-level concept F1 |", "|---|---:|---:|---:|---:|"]
        for variant in ("HARD", "RANDOM_MATCHED"):
            cells = []
            for key in ("Overall", "Macro_F1", "Balanced", "ClassLevel_concept_macro_F1"):
                item = next(r for r in summaries if r["variant"] == variant and r["metric"] == key)
                cells.append(f'{item["mean_percent"]:.4f} ± {item["sample_std_percent"]:.4f}')
            lines.append("| " + variant + " | " + " | ".join(cells) + " |")
        lines += ["", "Decision: " + decision["verdict"], "",
            "Per-seed table uses RANDOM_MATCHED minus HARD; paired summary uses HARD minus RANDOM_MATCHED. Retain all seeds.",
            "Masks/signs/counts/0.1 coefficient match only at the SAME model state. Trajectories and gradient magnitudes are not matched.",
            "Sampling is per image-concept slot; different concepts can have different rivals. Fallback is measured, never forced or resampled.",
            "Rank1 is the highest nontrue score, ties use class ID. Rank diagnostics never affect selection.",
            "Read TRAIN_supervision_coverage.csv, rank/candidate/fallback tables and sparse per-epoch gradient probes before interpretation.",
            "Concept F1 averages112 positive-concept F1 scores at0.5 against class-level proxy labels, not image-level truth.",
            "Known TRAIN3340/VAL3310 same-content overlap retained in1198 main result;1197 sensitivity removes3310.",
            "No TEST, checkpoint/seed selection, tuning, causal claim or automatic follow-up. Frozen HARD uses certified historical p/logits arrays.", ""]
        with (report / "RESULTS.md").open("x", encoding="utf-8") as stream:
            stream.write("\n".join(lines))
        guard.clean()
        hashes = {str(path.relative_to(out)): sha(path) for path in report.iterdir() if path.is_file()}
        json_new(report / "EVALUATION_AUDIT.json", dict(status="COMPLETE", protocol=PROTOCOL, RUN_sha256=sha(out / "RUN.json"),
            HARD_frozen_prediction_replay=replay, matched_inference=timing, overlap=overlap, result_sha256=hashes,
            all_four_before_VAL=True, concept_GT_reporting_only=True, TEST_opened=False))
        json_new(out / "FINAL_EVALUATION_COMPLETE.json", dict(status="COMPLETE", protocol=PROTOCOL,
            audit_sha256=sha(report / "EVALUATION_AUDIT.json"), decision=decision, TEST_opened=False))
        print("RANDOM_MATCHED_FINAL_VAL_SUMMARY_COMPLETE", report, flush=True)
        if package:
            package_lite(out, guard)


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
