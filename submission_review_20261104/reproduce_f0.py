"""USER RUN ONLY: reproduce existing F0, with StageA seed and FT RNG kept distinct.

No new loss, selection, reweighting, synthesis, hyperparameter search or TEST.
The assistant must not execute this module, --help, compilation or self-checks.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise RuntimeError("F0 REPRODUCTION STOP: " + message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def reproduce_one(ft_seed, config, source, review, teacher, original, rows, labels,
                  permission, concepts, output, device):
    import numpy as np
    import torch
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.audit import verify_state, state_sha, tensor_sha
    from concept_consistent_reweight.data import TrainViews, training_loader
    from concept_consistent_reweight.native import (
        restore_clean, configure_student, native_forward, assert_frozen_modes, base_objective)

    # Only the FT RNG changes. restore_clean ALWAYS validates the actual parent StageA0.
    configure_numeric(ft_seed)
    model, restored = restore_clean(config, source, seed=0, device=device)
    require(state_sha(restored) == review["initial_tensor_state_sha256"], "parent StageA tensor state changed")
    del restored
    named = configure_student(model)
    require(sum(p.numel() for _, p in named) == review["trainable_parameters"], "F0 trainable scope changed")
    optimizer = torch.optim.Adam([
        dict(params=[p for name, p in named if not name.startswith("c2y_model.")],
             lr=config["native_lr"], name="native_context_probability"),
        dict(params=[p for name, p in named if name.startswith("c2y_model.")],
             lr=config["head_lr"], name="original_c2y")],
        betas=tuple(config["betas"]), eps=config["eps"], weight_decay=config["weight_decay"])
    directory = output / f"FT{ft_seed}"
    directory.mkdir(exist_ok=False)
    write_json(directory / "initialization.json", dict(stagea_seed=0, fine_tuning_rng_seed=ft_seed,
        stagea_checkpoint=source["checkpoint"], stagea_checkpoint_sha256=source["checkpoint_sha256"],
        initial_tensor_state_sha256=review["initial_tensor_state_sha256"],
        scope=[dict(name=name, shape=list(p.shape), numel=p.numel()) for name, p in named],
        interpretation="same-parent FT RNG repeat; never an independent StageA seed",
        raw_sample_weight=1, teacher_and_backbone_BN_frozen=True))
    dataset = TrainViews(rows, labels, permission, concepts, config, seed=ft_seed)
    generator = np.random.RandomState(config["schedule_seed_offset"] + ft_seed)
    schedule = np.stack([generator.permutation(len(rows)) for _ in range(config["epochs"])]).astype(np.int64)
    with (directory / "frozen_schedule.npz").open("xb") as stream:
        np.savez_compressed(stream, schedule=schedule)
    total_steps = physical = views = labeled = 0
    started = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, config["epochs"] + 1):
        assert_frozen_modes(model)
        assert_frozen_modes(teacher, teacher=True)
        seen = np.zeros(len(rows), np.int64)
        digest = hashlib.sha256()
        first_views = None
        epoch_steps = epoch_L = 0
        losses = {name: 0. for name in ("CE", "TeacherKL", "ConceptBCE_L")}
        for step, batch in enumerate(training_loader(dataset, schedule[epoch - 1], epoch, config)):
            indices = batch["index"].numpy()
            n = len(indices)
            np.testing.assert_array_equal(indices, schedule[epoch - 1][step * 64:step * 64 + n])
            np.testing.assert_array_equal(batch["y"].numpy(), labels[indices])
            np.testing.assert_array_equal(batch["L"].numpy(), permission[indices])
            digest.update(indices.tobytes())
            digest.update(batch["view_seeds"].numpy().tobytes())
            if first_views is None:
                first_views = dict(primary=tensor_sha(batch["primary"]), secondary=tensor_sha(batch["secondary"]))
            images = torch.cat([batch["primary"], batch["secondary"]], dim=0).to(device)
            y, legal, targets = batch["y"].to(device), batch["L"].to(device), batch["c"].to(device)
            require(bool(torch.isnan(targets[~legal]).all()), "concept-U GT supplied to F0")
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                _, _, teacher_logits = native_forward(teacher, images)
            p, z, logits = native_forward(model, images)
            require(p.requires_grad and z.requires_grad and logits.requires_grad, "native graph detached")
            # EXACT existing F0 objective: canonical implementation with all-one weights.
            loss, terms, normalized = base_objective(p, logits, teacher_logits, y, targets, legal,
                                                     torch.ones(n, device=device), config)
            require(bool(torch.isfinite(loss)) and bool((normalized == 1).all()), "invalid/unit-weight F0 loss")
            loss.backward()
            require(all(param.grad is None or bool(torch.isfinite(param.grad).all()) for _, param in named),
                    "nonfinite F0 gradient")
            optimizer.step()
            seen[indices] += 1
            count_L = int(legal.sum())
            physical += n
            views += 2 * n
            labeled += count_L
            total_steps += 1
            epoch_steps += 1
            epoch_L += count_L
            for key in losses:
                losses[key] += terms[key]
        require(bool((seen == 1).all()) and epoch_steps == 75 and epoch_L == 600,
                "fixed F0 per-epoch exposure budget changed")
        verify_state(model, original, frozen_only=True)
        verify_state(teacher, original)
        write_json(directory / f"epoch{epoch:02d}.json", dict(stagea_seed=0, fine_tuning_rng_seed=ft_seed,
            epoch=epoch, sample_and_seed_sha256=digest.hexdigest(), first_batch_tensor_sha256=first_views,
            optimizer_steps=epoch_steps, physical_images=len(rows), view_images=2 * len(rows),
            primary_BCE_images=epoch_L, secondary_BCE_images=0, classes_seen=200,
            losses={key: value / epoch_steps for key, value in losses.items()}, VAL_accessed=False))
        print(f"F0 StageA=0 FT_RNG={ft_seed} epoch={epoch}/20 steps={total_steps}/1500", flush=True)
    require(total_steps == review["optimizer_steps_per_run"]
            and physical == review["physical_image_exposures_per_run"]
            and views == review["augmented_view_exposures_per_run"]
            and labeled == review["legal_L_BCE_exposures_per_run"], "final F0 budget mismatch")
    require(all(int(state["step"]) == 1500 for state in optimizer.state.values()), "Adam step count mismatch")
    verify_state(model, original, frozen_only=True)
    assert_frozen_modes(model)
    assert_frozen_modes(teacher, teacher=True)
    verify_state(teacher, original)
    torch.cuda.synchronize(device)
    checkpoint = directory / "F0_from_StageA0_epoch20.pt"
    with checkpoint.open("xb") as stream:
        torch.save(dict(state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        stagea_seed=0, fine_tuning_rng_seed=ft_seed, epoch=20, optimizer_steps=1500,
                        parent_checkpoint_sha256=source["checkpoint_sha256"],
                        protocol=review["protocol"]), stream)
    receipt = dict(stagea_seed=0, fine_tuning_rng_seed=ft_seed, checkpoint=str(checkpoint.relative_to(ROOT)),
        checkpoint_sha256=sha(checkpoint), optimizer_steps=total_steps, physical_image_exposures=physical,
        augmented_view_exposures=views, legal_L_BCE_exposures=labeled,
        total_arm_seconds=time.perf_counter() - started,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
        teacher_and_frozen_state_bitwise_unchanged=True)
    write_json(directory / "training_receipt.json", receipt)
    del model, optimizer, dataset
    torch.cuda.empty_cache()
    return receipt


def execute(mode, device_string, output):
    review = read_json(PACKAGE / "f0_reproduction.json")
    require(review["stagea_seed"] == 0 and review["modes"] == {"reproduce": [0], "conditional-repeats": [1, 2]},
            "only fixed StageA0 reproduction/conditional FT repeats are prepared")
    for path, expected in review["historical_source_sha256"].items():
        require(sha(ROOT / path) == expected, "historical F0 source changed: " + path)
    config = read_json(ROOT / review["baseline_protocol_file"])
    require(all(config[key] == value for key, value in review["settings"].items()), "fixed F0 settings changed")
    source = config["seed_sources"]["0"]
    registry = read_json(ROOT / review["source_registry"])
    parent = registry["seeds"]["0"]
    require(parent["status"] == "EXISTING_WITH_HISTORICAL_COMPLETE_PROVENANCE"
            and source["checkpoint"] == parent["checkpoint"]
            and source["checkpoint_sha256"] == parent["historical_sha256"], "uncertified StageA0")
    frozen_source_paths = set(review["historical_source_sha256"]) | {
        "submission_review_20261104/reproduce_f0.py", "submission_review_20261104/f0_reproduction.json",
        "submission_review_20261104/stagea_inventory.json"}
    frozen_hashes = {path: sha(ROOT / path) for path in sorted(frozen_source_paths)}
    write_json(output / "fixed_configuration.json", dict(review=review, actual_baseline=config,
        source_sha256=frozen_hashes, actual_parent_StageA_seed=0, FT_RNGs=review["modes"][mode],
        independent_StageA_seed_count=1, method="existing F0 only; no synthesis/selection/new loss"))
    from concept_consistent_reweight.audit import AccessGuard, verify_state, state_sha, csv_new, npz_new
    guard = AccessGuard(config, source, output)
    import numpy as np
    import torch
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.data import load_train, load_val_for_evaluation
    from concept_consistent_reweight.native import restore_clean
    device = torch.device(device_string)
    require(device.type == "cuda" and torch.cuda.is_available(), "this historical F0 reproduction requires CUDA")
    index = device.index if device.index is not None else 0
    require(0 <= index < torch.cuda.device_count(), "CUDA index out of range")
    device = torch.device("cuda", index)
    torch.cuda.init()
    torch.cuda.set_device(device)
    configure_numeric(0)
    rows, labels, permission, concepts, names = load_train(config, source, 0, guard)
    teacher, original = restore_clean(config, source, 0, device)
    require(state_sha(original) == review["initial_tensor_state_sha256"], "not the certified StageA0 tensor state")
    training = [reproduce_one(seed, config, source, review, teacher, original, rows, labels,
                              permission, concepts, output, device) for seed in review["modes"][mode]]
    write_json(output / "all_training_finished.json", dict(training=training, stagea_seed=0,
        independent_StageA_seed_count=1, all_epoch20_endpoints_written=True,
        VAL_accessed=False, TEST_accessed=False, checkpoint_selection="fixed_epoch20"))

    # No VAL labels/predictions were opened before EVERY requested run completed.
    guard.phase = "EVALUATION_ONLY"
    from concept_consistent_reweight.evaluation import infer, verify_c0_replay, task_metrics, concept_metrics
    val_rows, val_truth, limitation = load_val_for_evaluation(config, source, rows, names, guard)
    ids = np.asarray([r["image_id"] for r in val_rows])
    val_labels = np.asarray([r["label"] for r in val_rows], dtype=np.int64)
    predictions, timings = {}, {}
    predictions["C0"], timings["C0"] = infer(teacher, val_rows, config, device, verify_every_batch=True)
    replay = verify_c0_replay(predictions["C0"], val_rows, config, source, output)
    verify_state(teacher, original)
    for receipt in training:
        seed = receipt["fine_tuning_rng_seed"]
        packed = torch.load(ROOT / receipt["checkpoint"], map_location="cpu", weights_only=True)
        require(packed["stagea_seed"] == 0 and packed["fine_tuning_rng_seed"] == seed
                and packed["epoch"] == 20 and packed["optimizer_steps"] == 1500
                and packed["parent_checkpoint_sha256"] == source["checkpoint_sha256"], "F0 endpoint provenance mismatch")
        model, _ = restore_clean(config, source, 0, device)
        model.load_state_dict(packed["state_dict"], strict=True)
        verify_state(model, packed["state_dict"])
        verify_state(model, original, frozen_only=True)
        model.eval().requires_grad_(False)
        key = f"F0_StageA0_FT{seed}"
        predictions[key], timings[key] = infer(model, val_rows, config, device)
        verify_state(model, packed["state_dict"])
        del model, packed
        torch.cuda.empty_cache()
    scores, full_rows, sensitivity, class_rows, concept_rows = {}, [], [], [], []
    keep = ids != "3310"
    for arm, values in predictions.items():
        scores[arm], per_class, _ = task_metrics(val_labels, values["logits"])
        concept_score, per_concept = concept_metrics(values["p"], val_truth)
        full_rows.append(dict(arm=arm, stagea_seed=0,
            **{k: v for k, v in scores[arm].items() if k != "worst_class_ids"},
            Concept_accuracy=concept_score["accuracy"], Concept_macro_F1=concept_score["macro_F1"]))
        class_rows.extend(dict(arm=arm, **row) for row in per_class)
        concept_rows.extend(dict(arm=arm, **row) for row in per_concept)
        small, _, _ = task_metrics(val_labels[keep], values["logits"][keep])
        sensitivity.append(dict(arm=arm, excluded_VAL_image_id="3310",
            **{k: v for k, v in small.items() if k != "worst_class_ids"}))
        npz_new(output / f"{arm}_VAL_predictions.npz", image_ids=ids, labels=val_labels,
                logits=values["logits"], native=values["p"])
    changes = []
    c0_decision = predictions["C0"]["logits"].argmax(1)
    c0_correct = c0_decision == val_labels
    for arm, values in predictions.items():
        if arm == "C0":
            continue
        candidate_correct = values["logits"].argmax(1) == val_labels
        changes.append(dict(candidate=arm, reference="C0", stagea_seed=0, paired_images=len(ids),
            Overall_delta_pp=100 * (scores[arm]["Overall"] - scores["C0"]["Overall"]),
            Macro_F1_delta_pp=100 * (scores[arm]["Macro_F1"] - scores["C0"]["Macro_F1"]),
            corrected=int((candidate_correct & ~c0_correct).sum()),
            added_errors=int((~candidate_correct & c0_correct).sum()),
            evidence_scope="conditional on the SAME StageA0; no independent-StageA claim"))
    csv_new(output / "paired_metrics.csv", changes)
    csv_new(output / "full1198_metrics.csv", full_rows)
    csv_new(output / "fixed1197_sensitivity.csv", sensitivity)
    csv_new(output / "all200_class_metrics.csv", class_rows)
    csv_new(output / "all112_concept_metrics.csv", concept_rows)
    verify_state(teacher, original)
    guard.clean()
    require(all(sha(ROOT / path) == expected for path, expected in frozen_hashes.items()), "source/config changed during run")
    for path, expected in ((config["train"], config["train_sha256"]), (config["val"], config["val_sha256"]),
                           (source["checkpoint"], source["checkpoint_sha256"])):
        require(sha(ROOT / path) == expected, "input changed during run: " + path)
    result = dict(status="COMPLETE", method="Concept-Faithful F0 baseline reproduction", mode=mode,
        independent_StageA_seed_count=1, stagea_seed=0, fine_tuning_rng_seeds=review["modes"][mode],
        training=training, scores=scores, paired_deltas=changes, original_split_limitation=limitation,
        C0_strict_replay=replay, evaluation_timing=timings, source_sha256=frozen_hashes,
        access_violations=dict(guard.events), TEST_accessed=False, no_hyperparameter_or_epoch_selection=True,
        no_new_method_claim=True, no_automatic_expansion=True,
        limitation="Already developed VAL; fixed1197 sensitivity is secondary; FT repeats are not independent StageA seeds")
    write_json(output / "results.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["reproduce", "conditional-repeats"], required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    folder = "stageA0_FT0" if args.mode == "reproduce" else "stageA0_FT1_FT2"
    output = PACKAGE / "runs" / folder
    output.mkdir(parents=True, exist_ok=False)
    for variable in ("MPLCONFIGDIR", "TORCH_HOME", "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR", "TMPDIR"):
        cache = output / "runtime" / variable.lower()
        cache.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(cache)
    try:
        execute(args.mode, args.device, output)
    except Exception as error:
        write_json(output / "failure.json", dict(status="STOPPED", error=repr(error),
            traceback=traceback.format_exc(), no_auto_retry=True, no_publication_or_multiseed_claim=True))
        raise


if __name__ == "__main__":
    main()
