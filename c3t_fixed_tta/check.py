"""Owner-only source registration and all-member original-view replay gate."""
import sys
import time

import numpy as np

from .common import (OUT, PROTOCOL, Inputs, ROOT, SOFTMAX, Guard, collect, require, members,
    write_json, write_csv, npz_new, artifact_sha, verify_artifacts, obj, digest_file,
    read_preflight, verified_inputs, owner_device, strict_student, assert_unchanged,
    import_boundary, import_definitions, verify_import_receipt)


def preflight():
    if (OUT / "PREFLIGHT_COMPLETE.json").exists():
        verified_inputs()
        print("FIXED_TTA_PREFLIGHT_REUSED unchanged inputs; no model loaded", OUT, flush=True)
        return
    require(not OUT.exists() or all(p.name in ("failures", ".cache", "import_audits") for p in OUT.iterdir()),
            "unregistered partial preflight preserved; do not overwrite")
    reader = Inputs()
    started = time.perf_counter()
    data = collect(reader)
    imports = import_definitions(data)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "PREFLIGHT_AUDIT.json", dict(status="PASS_METADATA_ONLY", protocol=PROTOCOL,
        members=data["identities"], input_alignment=data["alignment"], historical_D_replays=data["replays"],
        official_DINO_weights=data["config"]["dino"]["weights_sha256"],
        official_DINO_state=data["config"]["dino"]["encoder_state_sha256"], expected_environment=data["environment"],
        original_view_full_replay="PENDING_USER_TECHNICAL_CHECK_ALL15_ALL1198",
        audited_CPU_imports=imports, implementation_repair=data["implementation_repair"],
        import_boundary_identity=import_boundary().identity,
        class_order="identical frozen TRAIN manifests, 0-based CUB200 folders and common native factory",
        new_model_forwards=0, TEST_opened=False, raw_images_opened=False,
        seconds=time.perf_counter() - started, python=sys.version, numpy=np.__version__))
    write_csv(OUT / "historical_single_model_costs.csv", data["costs"])
    import_receipt = import_boundary().receipt("preflight_imports_complete")
    write_json(OUT / "PREFLIGHT_COMPLETE.json", dict(status="PASS", protocol=PROTOCOL, members=members(),
        actual_output=str(OUT), import_boundary_identity=import_boundary().identity, import_audit_receipt=import_receipt,
        input_fingerprints=reader.fingerprints,
        preflight_artifact_sha256={name: digest_file(OUT / name)["sha256"] for name in
            ("PREFLIGHT_AUDIT.json", "historical_single_model_costs.csv")}, model_loaded=False, TEST_opened=False))
    print("FIXED_TTA_METADATA_PASS full original replay still pending; no model loaded", OUT, flush=True)


def check(device_name):
    reader, data, registered = verified_inputs()
    marker = OUT / "TECHNICAL_CHECK_PASS.json"
    if marker.exists():
        load_technical()
        print("FIXED_TTA_TECHNICAL_CHECK_REUSED no additional model forwards", OUT, flush=True)
        return
    destination = OUT / "technical"
    require(not destination.exists(), "partial technical record preserved; no implicit retry or tolerance change")
    destination.mkdir()
    guard = Guard(reader, data["rows"])
    import_definitions(data)
    guard.clean()  # Stop unknown import activity before model construction or GPU forward.
    device = owner_device(device_name, data["environment"])
    import torch
    from dino_sscbe.evaluate import infer_adapter
    from .views import build_flipped_cache, infer_flipped
    started = time.perf_counter()
    flipped, receipts = build_flipped_cache(data, device, destination)
    guard.clean()
    replay_records, original_logits, frozen_records, flip_smoke = [], {}, [], {}
    for member in members():
        name = member["member"]
        model, before = strict_student(member, data, device)
        guard.clean()
        actual, original_timing = infer_adapter(model, data["rows"], data["config"], data["primary"], device)
        expected = data["historical"][name]
        require(actual["logits"].shape == (1198, 200) and actual["logits"].dtype == np.float32,
                "invalid original-view replay logits")
        np.testing.assert_allclose(actual["logits"], expected,
            atol=PROTOCOL["original_logits_atol"], rtol=PROTOCOL["original_logits_rtol"])
        require(np.array_equal(actual["logits"].argmax(1), expected.argmax(1)), name + " original top1 not exact")
        current_probability, old_probability = SOFTMAX(actual["logits"]), SOFTMAX(expected)
        np.testing.assert_allclose(current_probability, old_probability,
            atol=PROTOCOL["original_task_probability_atol"], rtol=PROTOCOL["original_task_probability_rtol"])
        errors = np.abs(current_probability - old_probability)
        replay_records.append(dict(member=name, images=1198, class_columns=200,
            exact_top1=True, bitwise_logits_equal=bool(np.array_equal(actual["logits"], expected)),
            bitwise_task_probabilities_equal=bool(np.array_equal(current_probability, old_probability)),
            max_abs_logit_error=float(np.abs(actual["logits"].astype(float) - expected).max()),
            max_abs_task_probability_error=float(errors.max()), mean_abs_task_probability_error=float(errors.mean()),
            logit_atol=PROTOCOL["original_logits_atol"], logit_rtol=PROTOCOL["original_logits_rtol"],
            probability_atol=PROTOCOL["original_task_probability_atol"], probability_rtol=0,
            probability_scope="all1198_by_all200_task_softmax; not native112_concept_p",
            forward_source="unmodified dino_sscbe.evaluate.infer_adapter", original_inference_seconds=original_timing["elapsed_seconds"]))
        original_logits[name + "_logits"] = actual["logits"]
        # Exactly the same fixed technical budget for B, D and M. No TTA metrics are computed here.
        smoke_logits, smoke_timing = infer_flipped(model, data, flipped, receipts, device,
            images=PROTOCOL["flipped_student_technical_images_per_member"])
        flip_smoke[name + "_logits"] = smoke_logits
        assert_unchanged(model, before)
        guard.clean()
        frozen_records.append(dict(member=name, checkpoint_sha256=member["checkpoint_sha256"],
            full_state_sha256_before=before, full_state_unchanged_after_both_views=True,
            strict_core_loading=True, strict_adapter_loading=True,
            original_forward=original_timing, flipped64_forward=smoke_timing))
        del model, actual, smoke_logits
        torch.cuda.empty_cache()
        print("FIXED_TTA_ORIGINAL_REPLAY_PASS", name, "all1198/all200; flip64 technical only; no TTA metrics", flush=True)
    require(len(replay_records) == 15 and len(original_logits) == 15, "not all frozen endpoints passed")
    guard.clean()
    npz_new(destination / "original_replay_logits.npz", image_ids=np.asarray(data["ids"]), labels=data["labels"], **original_logits)
    npz_new(destination / "flipped64_technical_logits.npz", image_ids=np.asarray(data["ids"][:64]),
            labels=data["labels"][:64], **flip_smoke)
    write_csv(destination / "original_probability_replay.csv", replay_records)
    write_json(destination / "TECHNICAL_AUDIT.json", dict(status="PASS", protocol=PROTOCOL,
        original_replay_population="all 15 frozen students on all original VAL1198, all200 class probabilities",
        exact_top1_required=True, numerical_probability_atol=1e-6, numerical_probability_rtol=0,
        bitwise_equality_reported_separately=True, student_states=frozen_records,
        original_student_image_forwards=15 * 1198, flipped_student_technical_image_forwards=15 * 64,
        original_DINO_image_forwards=64, flipped_DINO_image_forwards=1198,
        flipped_DINO_cache_shared_across_all15=True, environment=data["environment"],
        import_boundary_identity=import_boundary().identity, implementation_repair=data["implementation_repair"],
        TEST_opened=False, concept_GT_read=False, optimizer_updates=0, no_TTA_metrics_computed=True,
        seconds=time.perf_counter() - started, access_violations=guard.events,
        opened_project_files=sorted(guard.opened)))
    import_receipt = import_boundary().receipt("full_technical_check_complete")
    write_json(marker, dict(status="PASS", protocol=PROTOCOL,
        actual_output=str(OUT), import_boundary_identity=import_boundary().identity, import_audit_receipt=import_receipt,
        preflight_sha256=digest_file(OUT / "PREFLIGHT_COMPLETE.json")["sha256"],
        input_fingerprints=registered["input_fingerprints"],
        technical_artifact_sha256=artifact_sha(destination), original_replay_members=15,
        original_replay_images_per_member=1198, TEST_opened=False, optimizer_updates=0,
        permits_formal_fixed_VAL_TTA_evaluation=True))
    print("FIXED_TTA_TECHNICAL_PASS all15 originals replayed; formal evaluation is a separate owner command", OUT, flush=True)


def load_technical():
    marker = OUT / "TECHNICAL_CHECK_PASS.json"
    require(marker.is_file(), "formal TTA requires --stage check PASS")
    record = obj(marker)
    preflight = read_preflight()
    require(record["status"] == "PASS" and record["protocol"] == PROTOCOL
            and record["preflight_sha256"] == digest_file(OUT / "PREFLIGHT_COMPLETE.json")["sha256"]
            and record["input_fingerprints"] == preflight["input_fingerprints"]
            and record["original_replay_members"] == 15 and record["original_replay_images_per_member"] == 1198,
            "technical PASS does not bind the current complete protocol")
    verify_artifacts(OUT / "technical", record["technical_artifact_sha256"])
    require(record["import_boundary_identity"] == import_boundary().identity, "technical import policy/SDK changed")
    verify_import_receipt(record["import_audit_receipt"], "check")
    return record
