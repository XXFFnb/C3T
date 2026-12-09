"""Owner-only fixed VAL TTA; no calibration, member selection, training or TEST."""
import time

import numpy as np

from .common import (OUT, PROTOCOL, SOFTMAX, METRICS, Guard, obj, members, require, owner_device,
    verified_inputs, strict_student, assert_unchanged, write_csv, write_json, npz_new, artifact_sha,
    verify_artifacts, digest_file, import_boundary, import_definitions)
from .check import load_technical


def paired_row(scope, candidate, reference, cp, rp, labels, keep, cm, rm, c_models, r_models, c_views, r_views):
    cc, rc = cp == labels, rp == labels
    corrected = int((keep & cc & ~rc).sum())
    worsened = int((keep & ~cc & rc).sum())
    require(corrected - worsened == cm["correct"] - rm["correct"], "paired net differs from accuracy counts")
    return dict(scope=scope, candidate=candidate, reference=reference,
        candidate_models=c_models, reference_models=r_models, candidate_views_per_member=c_views,
        reference_views_per_member=r_views, corrected=corrected, worsened=worsened,
        net_corrected=corrected - worsened, changed_prediction=int((keep & (cp != rp)).sum()),
        **{key + "_delta_pp": 100 * (cm[key] - rm[key]) for key in ("Overall", "Macro_F1", "Balanced", "Worst")})


def execute(device_name):
    started = time.perf_counter()
    reader, data, preflight = verified_inputs()
    technical = load_technical()
    marker = OUT / "COMPLETE.json"
    destination = OUT / "results"
    if marker.exists():
        old = obj(marker)
        require(old["status"] == "COMPLETE" and old["protocol"] == PROTOCOL
                and old["technical_pass_sha256"] == digest_file(OUT / "TECHNICAL_CHECK_PASS.json")["sha256"],
                "completed TTA is bound to a different gate")
        verify_artifacts(destination, old["result_artifact_sha256"])
        print("REUSE_COMPLETE_FIXED_TTA no additional model forwards", destination, flush=True)
        return
    require(not destination.exists(), "partial formal results preserved; no automatic repeat or overwrite")
    guard = Guard(reader, data["rows"])
    import_definitions(data)
    guard.clean()
    device = owner_device(device_name, data["environment"])
    import torch
    from .views import load_flipped_cache, infer_flipped
    flipped_features, receipts = load_flipped_cache(data, OUT / "technical")
    with np.load(OUT / "technical/flipped64_technical_logits.npz", allow_pickle=False) as saved:
        require(saved["image_ids"].tolist() == data["ids"][:64]
                and np.array_equal(saved["labels"], data["labels"][:64]), "technical flip64 identity mismatch")
        smoke = {m["member"]: saved[m["member"] + "_logits"] for m in members()}
    flipped_logits, forward_audits = {}, []
    for member in members():
        name = member["member"]
        model, before = strict_student(member, data, device)
        guard.clean()
        current, timing = infer_flipped(model, data, flipped_features, receipts, device)
        np.testing.assert_allclose(current[:64], smoke[name], atol=PROTOCOL["original_logits_atol"],
                                   rtol=PROTOCOL["original_logits_rtol"])
        require(np.array_equal(current[:64].argmax(1), smoke[name].argmax(1)), "technical/formal flipped top1 drift")
        np.testing.assert_allclose(SOFTMAX(current[:64]), SOFTMAX(smoke[name]),
            atol=PROTOCOL["original_task_probability_atol"], rtol=0)
        assert_unchanged(model, before)
        guard.clean()
        flipped_logits[name] = current
        forward_audits.append(dict(member=name, group=member["group"], stagea_seed=member["stagea_seed"],
            finetune_seed=member["finetune_seed"], checkpoint_sha256=member["checkpoint_sha256"],
            full_frozen_state_sha256=before, full_state_unchanged_after_forward=True, strict_loading=True,
            technical64_max_abs_logit_error=float(np.abs(current[:64].astype(float) - smoke[name]).max()), **timing))
        del model
        torch.cuda.empty_cache()
        print("FIXED_TTA_FLIPPED_PREDICTIONS_COMPLETE", name, "1198; no interim metrics", flush=True)
    require(len(flipped_logits) == 15 and len(forward_audits) == 15, "not all fixed members completed")
    guard.clean()
    # All inference completes before any TTA accuracy is computed or exported.
    probability, meta = {}, {}
    for member in members():
        name = member["member"]
        original = SOFTMAX(data["historical"][name])
        flipped = SOFTMAX(flipped_logits[name])
        probability[(name, "single_view")] = original
        probability[(name, "TTA")] = 0.5 * original + 0.5 * flipped
        meta[name] = dict(group=member["group"], model_count=1, stagea_seed=member["stagea_seed"],
                          finetune_seed=member["finetune_seed"])
    for group in PROTOCOL["groups"]:
        names = [m["member"] for m in members() if m["group"] == group]
        require(len(names) == 5, "each group must contain exactly five pre-registered members")
        unit = group + "_ensemble"
        for mode in ("single_view", "TTA"):
            probability[(unit, mode)] = np.stack([probability[(name, mode)] for name in names]).mean(axis=0)
        meta[unit] = dict(group=group, model_count=5, stagea_seed="A0_mass0.8_A1_mass0.2", finetune_seed="0_1_2_3_0")
    for value in probability.values():
        require(value.shape == (1198, 200) and np.isfinite(value).all()
                and np.allclose(value.sum(1), 1, atol=2e-15, rtol=0), "invalid fixed probability mean")
    predictions = {key: value.argmax(1) for key, value in probability.items()}
    labels, ids = data["labels"], data["ids"]
    scopes = {"VAL1198": np.ones(1198, dtype=bool), "VAL1197_exclude3310": np.asarray(ids) != "3310"}
    require(int(scopes["VAL1197_exclude3310"].sum()) == 1197, "fixed duplicate sensitivity changed")
    class_names = {v[0]: v[1].split("/")[0] for v in data["canonical"].values()}
    metrics, classes, paired, images, changes = [], [], [], [], []
    scores = {}
    for scope, keep in scopes.items():
        for (unit, mode), prediction in predictions.items():
            metric, per_class = METRICS(labels[keep], prediction[keep])
            scores[(scope, unit, mode)] = metric
            metrics.append(dict(scope=scope, model=unit, mode=mode, views_per_member=2 if mode == "TTA" else 1,
                                **meta[unit], **metric))
            classes.extend(dict(scope=scope, model=unit, mode=mode, class_name=class_names[row["class_id"]], **row)
                           for row in per_class)
        for unit in meta:
            cp, rp = predictions[(unit, "TTA")], predictions[(unit, "single_view")]
            paired.append(paired_row(scope, unit + "/TTA", unit + "/single_view", cp, rp, labels, keep,
                scores[(scope, unit, "TTA")], scores[(scope, unit, "single_view")],
                meta[unit]["model_count"], meta[unit]["model_count"], 2, 1))
        for mode in ("single_view", "TTA"):
            for candidate, reference in (("M_ensemble", "D_ensemble"), ("M_ensemble", "B_ensemble"), ("D_ensemble", "B_ensemble")):
                paired.append(paired_row(scope, candidate + "/" + mode, reference + "/" + mode,
                    predictions[(candidate, mode)], predictions[(reference, mode)], labels, keep,
                    scores[(scope, candidate, mode)], scores[(scope, reference, mode)], 5, 5,
                    2 if mode == "TTA" else 1, 2 if mode == "TTA" else 1))
    for (unit, mode), prediction in predictions.items():
        for index, key in enumerate(ids):
            images.append(dict(model=unit, mode=mode, image_id=key, class_id=int(labels[index]),
                physical_key=data["canonical"][key][1], prediction=int(prediction[index]),
                correct=bool(prediction[index] == labels[index]), included_VAL1197=key != "3310"))
    for unit in meta:
        cp, rp = predictions[(unit, "TTA")], predictions[(unit, "single_view")]
        for index, key in enumerate(ids):
            cc, rc = bool(cp[index] == labels[index]), bool(rp[index] == labels[index])
            changes.append(dict(model=unit, image_id=key, class_id=int(labels[index]),
                original_prediction=int(rp[index]), TTA_prediction=int(cp[index]),
                original_correct=rc, TTA_correct=cc, corrected=cc and not rc, worsened=not cc and rc,
                included_VAL1197=key != "3310"))
    # No result directory or performance summary is created until every fixed model and gate passed.
    destination.mkdir()
    write_csv(destination / "all_single_and_ensemble_metrics.csv", metrics)
    write_csv(destination / "ensemble_metrics.csv", [row for row in metrics if row["model_count"] == 5])
    write_csv(destination / "paired_deltas.csv", paired)
    write_csv(destination / "paired_image_changes.csv", changes)
    write_csv(destination / "image_predictions.csv", images)
    write_csv(destination / "all_200_class_metrics.csv", classes)
    write_json(destination / "student_forward_audits.json", forward_audits)
    npz_new(destination / "VAL_flipped_logits.npz", image_ids=np.asarray(ids), labels=labels, class_ids=np.arange(200),
        **{name + "_logits": value for name, value in flipped_logits.items()})
    npz_new(destination / "ensemble_probabilities.npz", image_ids=np.asarray(ids), labels=labels, class_ids=np.arange(200),
        **{unit + "_" + mode: value for (unit, mode), value in probability.items() if meta[unit]["model_count"] == 5})
    costs = []
    for row in forward_audits:
        costs.append(dict(member=row["member"], group=row["group"], model_count=1, TTA_student_views=2,
            single_view_student_views=1, formal_new_student_image_forwards=1198,
            original_replay_student_image_forwards=1198, flipped_technical_student_image_forwards=64,
            formal_flipped_forward_seconds=row["seconds"], formal_peak_allocated_bytes=row["peak_allocated_bytes"],
            timing_scope="cached view-matched DINO; includes pixel hash checks and native head audit; not end-to-end TTA"))
    write_csv(destination / "single_model_inference_costs.csv", costs)
    write_json(destination / "INFERENCE_COST_AUDIT.json", dict(
        models_per_ensemble=5, independent_StageA_initializations=2,
        TTA_views_per_member=2, TTA_student_forwards_per_image_per_ensemble=10,
        original_student_forwards_per_image_per_ensemble=5,
        shared_DINO_actual_views_per_image_for_live_TTA=2, shared_DINO_actual_views_per_image_single_view=1,
        technical_student_image_forwards=15 * (1198 + 64), technical_DINO_image_forwards=1198 + 64,
        formal_student_image_forwards=15 * 1198, formal_DINO_image_forwards=0,
        original_probabilities_reused_only_after_all15_full_replay=True,
        all_groups_identical_views_model_count_and_forward_budgets=True,
        live_end_to_end_TTA_latency="NOT MEASURED; stages cache and share DINO and original probabilities",
        full_ensemble_peak_VRAM="NOT MEASURED; students are executed sequentially",
        total_owner_seconds_including_source_checks=time.perf_counter() - started, optimizer_updates=0))
    write_json(destination / "EVALUATION_AUDIT.json", dict(status="COMPLETE", protocol=PROTOCOL,
        preflight_sha256=digest_file(OUT / "PREFLIGHT_COMPLETE.json")["sha256"],
        technical_pass_sha256=digest_file(OUT / "TECHNICAL_CHECK_PASS.json")["sha256"],
        members=data["identities"], input_fingerprints=reader.fingerprints, environment=data["environment"],
        actual_output=str(OUT), implementation_repair=data["implementation_repair"],
        import_boundary_identity=import_boundary().identity,
        original_task_probability_source="unchanged historical full200 logits, T=1 softmax, verified all15/all1198 before formal TTA",
        flipped_DINO_provenance="../technical/DINO_VIEW_AUDIT.json; new official-encoder features for actual PIL flipped crops",
        native_path="ResNet512+LN(DINO768)->Linear512 residual; frozen FC1000; original112 contexts/p; native112x32; c2y3584x200",
        task_temperature=1, view_weights=[0.5, 0.5], five_member_weights=[0.2] * 5, probability_reduction_dtype="float64",
        no_member_weight_view_temperature_or_epoch_search=True, all15_before_TTA_metrics=True,
        model_parameters_and_buffers_unchanged=True, optimizer_updates=0, concept_GT_read=False,
        raw_split_pickles_read=False, TEST_opened=False, historical_results_written=False,
        access_violations=guard.events, opened_project_files=sorted(guard.opened),
        limitations=["VAL previously used in research; this is not a new blind test",
          "Only two independent StageA initializations; StageA0 ensemble mass0.8 and StageA1 mass0.2",
          "Primary1198 retains known TRAIN/VAL byte duplicate; fixed1197 excludes3310",
          "A1 old prediction signature limitations preserved; current full-model replay is not retroactive signing",
          "Any TTA or ensemble gain is an inference-budget effect, not evidence that the C3T training loss gained accuracy"] ))
    lines = ["# C3T fixed two-view VAL TTA", "",
        "All15 frozen models; T=1; original+horizontal flip probability weights0.5/0.5; fixed five-model weights1/5.",
        "All original models were replayed on all1198 images and all200 task probabilities before formal TTA.", "",
        "| Scope | Model | Count | Original Overall % | TTA Overall % | Delta pp | Original Macro-F1 % | TTA Macro-F1 % | Original Balanced % | TTA Balanced % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for scope in scopes:
        for unit, detail in meta.items():
            original, augmented = scores[(scope, unit, "single_view")], scores[(scope, unit, "TTA")]
            lines.append("| %s | %s | %d | %.6f | %.6f | %+.6f | %.6f | %.6f | %.6f | %.6f |" %
                (scope, unit, detail["model_count"], 100 * original["Overall"], 100 * augmented["Overall"],
                 100 * (augmented["Overall"] - original["Overall"]), 100 * original["Macro_F1"],
                 100 * augmented["Macro_F1"], 100 * original["Balanced"], 100 * augmented["Balanced"]))
    lines += ["", "All single models and ensembles are reported; no best-member selection or second-round search.",
        "See paired_deltas.csv for corrected/worsened/net changes and fixed equal-budget group comparisons.",
        "Every single TTA model uses two views; each five-model TTA ensemble uses ten student forwards per image.",
        "DINO flip features were regenerated; original CLS was never assigned to flipped student images.",
        "Inference augmentation gains cannot be attributed to the C3T loss. No TEST was accessed.",
        "This VAL was previously observed; only two independent StageA initializations; known duplicate sensitivity reported.", ""]
    with (destination / "TTA_SUMMARY.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    guard.clean()
    import_receipt = import_boundary().receipt("fixed_TTA_evaluation_complete")
    write_json(marker, dict(status="COMPLETE", protocol=PROTOCOL,
        actual_output=str(OUT), import_boundary_identity=import_boundary().identity, import_audit_receipt=import_receipt,
        technical_pass_sha256=digest_file(OUT / "TECHNICAL_CHECK_PASS.json")["sha256"],
        result_artifact_sha256=artifact_sha(destination), TEST_opened=False, optimizer_updates=0))
    print("FIXED_TTA_VAL_COMPLETE", destination, "all singles/ensembles and both fixed scopes reported; TEST unopened", flush=True)
