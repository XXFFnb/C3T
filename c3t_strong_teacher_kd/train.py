"""Fixed two endpoints; retain the StageA1 epoch/batch/Adam sequence and original losses."""
import csv
import hashlib
import time
from collections import Counter
from .common import (PROTOCOL, ARMS, MATCH_FIELDS, require, read_json, sha, json_new, csv_new, npz_new,
                     owner_device, make_student1, scope_and_optimizer, verify_gate)


def completed(out, arm, data):
    directory = out / arm
    if not directory.exists():
        return None
    a = read_json(directory / "training_audit.json")
    require(a["status"] == "COMPLETE" and a["protocol"] == PROTOCOL and a["arm"] == arm
        and a["stagea_seed"] == 1 and a["finetune_seed"] == 0 and a["epoch"] == 20
        and a["optimizer_updates"] == 1500 and a["initial_checkpoint_sha256"] == data["source"]["checkpoint_sha256"]
        and a["original_input_contract"] == data["meta"] and a["teacher_identity"] == data["teacher_identity"]
        and a["RUN_sha256"] == sha(out / "RUN.json") and a["technical_gate_sha256"] == sha(out / "TECHNICAL_PASS.json")
        and a["targets_sha256"] == sha(out / "TRAIN_TEACHER_logits_two_views.npz")
        and a["checkpoint_sha256"] == sha(directory / "model_epoch20.pt")
        and a["batch_receipts_sha256"] == sha(directory / "batch_receipts.csv")
        and not a["VAL_opened"] and not a["TEST_opened"], "partial/changed endpoint; no automatic resume")
    return a


def execute(arm, p, c, out, data, guard, device_name):
    import numpy as np
    import torch
    from concept_consistent_reweight.native import restore_clean, assert_frozen_modes
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.data import TrainViews, training_loader
    from concept_consistent_reweight.audit import state_sha, verify_state, tensor_sha, array_sha, torch_new
    from dino_sscbe.method import assert_frozen, gradient_norms
    from multi_competitor_c3t.objective import diagnostics
    from rced.method import environment, rng_sha
    from .teacher import load_targets
    from .method import forward, gradient_audit
    require(arm in ARMS, "unknown training arm")
    gate = verify_gate(out)
    if completed(out, arm, data):
        print("REUSE_COMPLETE_ENDPOINT", arm, "additional_updates=0", flush=True)
        return
    if arm == "C3T_KD":
        require(completed(out, "B_KD", data) is not None, "finish paired B_KD first")
    target_arrays = load_targets(out, data)
    device = owner_device(device_name, 0)
    require(environment(device) == data["meta"]["expected_environment"], "not historical StageA1 numerical backend")
    directory = out / arm
    directory.mkdir(exist_ok=False)
    started = time.perf_counter()
    teacher, original = restore_clean(c, data["source"], 1, device)
    configure_numeric(0)
    model, initial = make_student1(c, data["source"], device)
    require(state_sha(initial) == data["baseline"]["initial_state_sha256"] == gate["initial_state_sha256"], "initial native state differs")
    require(state_sha(model.state_dict()) == gate["checks"][0]["initial_full_student_state_sha256"], "initial adapter/student differs")
    verify_state(model.core, original)
    named, scope, scope_sha, optimizer = scope_and_optimizer(model, c, data["baseline"])
    json_new(directory / "initialization_and_scope.json", dict(protocol=PROTOCOL, arm=arm, stagea_seed=1, finetune_seed=0,
        initial_checkpoint_sha256=data["source"]["checkpoint_sha256"], initial_state_sha256=state_sha(initial),
        scope=scope, scope_sha256=scope_sha, adapter_initial_sha256=data["baseline"]["adapter_initial_sha256"],
        trainable_count=8287497, new_student_parameters=0, initial_KL_teacher_sha256=data["source"]["checkpoint_sha256"],
        external_probe_sha256=p["external_probe_sha256"], external_teacher_constructor_calls_in_formal_training=0))
    dataset = TrainViews(data["rows"], data["labels"], data["legal"], data["targets"], c, 0)
    features = tuple(torch.from_numpy(data["cache"][key]).to(device) for key in ("primary", "flipped"))
    targets = tuple(torch.from_numpy(target_arrays[key]).to(device) for key in ("primary", "flipped"))
    attrs = {key: torch.from_numpy(value).to(device) for key, value in data["attrs"].items()}
    exposures, eligible, triples = np.zeros(4796, np.int64), np.zeros((4796, 112), np.int32), np.zeros((4796, 112), np.int32)
    curves, receipts, probes = [], [], []
    total = total_L = active = triple_count = 0
    torch.cuda.reset_peak_memory_stats(device)
    from contextlib import ExitStack
    with ExitStack() as stack:
        stream = stack.enter_context((directory / "batch_receipts.csv").open("x", newline="", encoding="utf-8"))
        paired = csv.DictReader(stack.enter_context((out / "B_KD/batch_receipts.csv").open(newline="", encoding="utf-8"))) if arm == "C3T_KD" else None
        writer = None
        for epoch in range(1, 21):
            epoch_start = time.perf_counter()
            seen, L_epoch = np.zeros(4796, np.int64), 0
            sums, digest, first_pixels = Counter(), hashlib.sha256(), None
            for step, batch in enumerate(training_loader(dataset, data["schedule"][epoch - 1], epoch, c), 1):
                indices, seeds = batch["index"].numpy(), batch["view_seeds"].numpy()
                n = len(indices)
                np.testing.assert_array_equal(indices, data["schedule"][epoch - 1][(step - 1) * 64:(step - 1) * 64 + n])
                np.testing.assert_array_equal(batch["L"].numpy(), data["legal"][indices])
                np.testing.assert_array_equal(batch["y"].numpy(), data["labels"][indices])
                digest.update(indices.tobytes()); digest.update(seeds.tobytes())
                pixels = dict(primary=tensor_sha(batch["primary"]), secondary=tensor_sha(batch["secondary"]))
                if first_pixels is None:
                    first_pixels = pixels
                before_rng = rng_sha(device)
                optimizer.zero_grad(set_to_none=True)
                values = forward(arm, c, model, teacher, batch, features, targets, attrs, device)
                outputs, bundle = values["outputs"], values["bundle"]
                if step == 1:
                    probes.append(dict(epoch=epoch, **gradient_audit(model, values, named, arm)))
                diagnostic = diagnostics(outputs, bundle, n)
                require(not bundle["mask"][~values["legal"]].any(), "auxiliary TRAIN-U concept supervision leak")
                match = dict(epoch=epoch, step=step, global_step=total + 1, images=n, L_images=int(batch["L"].sum()),
                    flipped_secondary_images=int(values["flips"].sum()), indices_sha256=array_sha(indices), view_seeds_sha256=array_sha(seeds),
                    primary_pixels_sha256=pixels["primary"], secondary_pixels_sha256=pixels["secondary"],
                    flip_mask_sha256=tensor_sha(values["flips"]), DINO_actual_two_view_features_sha256=tensor_sha(values["hD"]),
                    rng_before_sha256=before_rng, rng_after_sha256=rng_sha(device))
                for name in ("B", "M"):
                    require(all(str(match[k]) == data["reference_receipts"][name][total][k] for k in MATCH_FIELDS),
                            "input/RNG differs from frozen " + name + " at step " + str(total + 1))
                target_hash = tensor_sha(values["external_logits"])
                if paired is not None:
                    other = next(paired)
                    require(all(str(match[k]) == other[k] for k in MATCH_FIELDS)
                        and other["external_teacher_logits_sha256"] == target_hash, "B_KD/C3T_KD inputs/teacher targets differ")
                values["loss"].backward()
                groups = gradient_norms(named)
                assert_frozen(model); assert_frozen_modes(teacher, teacher=True)
                optimizer.step()
                require(all(torch.isfinite(value).all() for _, value in named), "nonfinite Adam state/parameter; no loss changes")
                total += 1; L_epoch += int(batch["L"].sum()); total_L += int(batch["L"].sum())
                seen[indices] += 1; exposures[indices] += 1
                eligible[indices] += (bundle["h"] > 0).detach().cpu().numpy().astype(np.int32)
                triples[indices] += bundle["h"].detach().cpu().numpy().astype(np.int32)
                active += int(bundle["count"] > 0); triple_count += bundle["count"]
                scalar = dict(**values["terms"], loss=float(values["loss"].detach()), ExternalKD_T2=float(values["kd"].detach()),
                    C3T_unweighted_potential=float(values["c3t"].detach()), C3T_applied_weighted=.1 * float(values["c3t"].detach()) if arm == "C3T_KD" else 0.)
                for key, value in scalar.items():
                    sums[key] += value * n
                record = dict(arm=arm, **match, external_teacher_logits_sha256=target_hash, **scalar,
                    **{key + "_gradient": value for key, value in groups.items()}, **diagnostic)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record)); writer.writeheader()
                writer.writerow(record)
                del values, outputs, bundle
            require(total == epoch * 75 and L_epoch == 600 and np.all(seen == 1), "F0 epoch/update/exposure budget changed")
            receipt = dict(epoch=epoch, sample_and_seed_sha256=digest.hexdigest(), first_batch_tensor_sha256=first_pixels,
                physical_images=4796, view_images=9592, concept_L_images=600, primary_BCE_images=600,
                secondary_BCE_images=0, optimizer_steps=75, classes_seen=200)
            require(receipt == data["baseline"]["data_receipts"][epoch - 1], "epoch input receipt differs")
            receipts.append(receipt)
            verify_state(model.core, original, frozen_only=True); verify_state(teacher, original)
            torch.cuda.synchronize(device)
            curves.append(dict(epoch=epoch, optimizer_updates=total, **{key: value / 4796 for key, value in sums.items()},
                seconds=time.perf_counter() - epoch_start))
            stream.flush()
            print("STRONG_KD_TRAIN", arm, epoch, "/20 updates", total, "VAL/TEST unopened", flush=True)
        if paired is not None:
            require(next(paired, None) is None, "paired B_KD has extra batches")
    require(total == 1500 and total_L == 12000 and np.all(exposures == 20)
        and not eligible[~data["legal"]].any() and not triples[~data["legal"]].any(), "final budget/permissions mismatch")
    require(arm == "B_KD" or active > 0, "no C3T evidence throughout training")
    require(set(int(optimizer.state[value]["step"].item()) for _, value in named) == {1500}, "Adam step count mismatch")
    verify_state(model.core, original, frozen_only=True); verify_state(teacher, original)
    checkpoint = directory / "model_epoch20.pt"
    torch_new(checkpoint, dict(state_dict={key: value.detach().cpu().clone() for key, value in model.core.state_dict().items()},
        adapter_state_dict={key: value.detach().cpu().clone() for key, value in model.adapter.state_dict().items()},
        protocol=PROTOCOL, arm=arm, stagea_seed=1, finetune_seed=0, epoch=20, global_step=1500,
        initial_checkpoint_sha256=data["source"]["checkpoint_sha256"], original_input_contract=data["meta"],
        initial_KL_teacher_sha256=data["source"]["checkpoint_sha256"], external_teacher_probe_sha256=p["external_probe_sha256"],
        targets_sha256=sha(out / "TRAIN_TEACHER_logits_two_views.npz"), adapter_config=c["adapter"], fusion_interface=c["fusion_interface"],
        RUN_sha256=sha(out / "RUN.json"), training_source_sha256=read_json(out / "RUN.json")["source_sha256"]))
    csv_new(directory / "epoch_curves.csv", curves)
    json_new(directory / "loss_gradients_and_conflicts.json", dict(probes=probes, coefficient_KD=1., coefficient_C3T=.1,
        C3T_diagnostic_is_potential_only=arm == "B_KD", no_rescaling=True))
    npz_new(directory / "TRAIN_exposure_counts.npz", image_ids=np.asarray([r["image_id"] for r in data["rows"]]),
        counts=exposures, concept_L=data["legal"], unique_potential_slot_counts=eligible, potential_triple_counts=triples)
    csv_new(directory / "TRAIN_200_class_coverage.csv", (dict(class_id=y, TRAIN_images=int((data["labels"] == y).sum()),
        legal_L_images=int((data["legal"] & (data["labels"] == y)).sum()),
        physical_exposures=int(exposures[data["labels"] == y].sum()),
        potential_triple_exposures=int(triples[data["labels"] == y].sum()), C3T_applied=arm == "C3T_KD") for y in range(200)))
    guard.clean()
    audit = dict(status="COMPLETE", protocol=PROTOCOL, arm=arm, stagea_seed=1, finetune_seed=0, epoch=20,
        optimizer_updates=1500, initial_checkpoint_sha256=data["source"]["checkpoint_sha256"], initial_state_sha256=state_sha(initial),
        trainable_count=8287497, scope_sha256=scope_sha, original_input_contract=data["meta"], teacher_identity=data["teacher_identity"],
        data_receipts=receipts, physical_image_exposures=int(exposures.sum()), view_exposures=int(exposures.sum()) * 2,
        legal_L_BCE_exposures=total_L, legal_L_BCE_elements=total_L * 112, potential_triple_exposures=triple_count,
        active_potential_batches=active, C3T_applied=arm == "C3T_KD", TRAIN_U_concept_GT_used=0,
        all_BN_eval=True, frozen_backbone_fc_BN_and_initial_teacher_unchanged=True, external_teacher_live_in_training=False,
        targets_sha256=sha(out / "TRAIN_TEACHER_logits_two_views.npz"), matched_historical_batches=1500,
        seconds=time.perf_counter() - started, peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        checkpoint_sha256=sha(checkpoint), batch_receipts_sha256=sha(directory / "batch_receipts.csv"),
        RUN_sha256=sha(out / "RUN.json"), technical_gate_sha256=sha(out / "TECHNICAL_PASS.json"), VAL_opened=False, TEST_opened=False)
    json_new(directory / "training_audit.json", audit)
    print("STRONG_KD_FIXED_EPOCH20_COMPLETE", arm, directory, flush=True)


def finish(out, data, guard):
    audits = {arm: completed(out, arm, data) for arm in ARMS}
    require(all(audits.values()), "both fixed endpoints must complete")
    guard.clean()
    from c3t_stagea1.common import stable_json
    stable_json(out / "ALL_TRAINING_COMPLETE.json", dict(status="COMPLETE", protocol=PROTOCOL,
        checkpoint_sha256={arm: a["checkpoint_sha256"] for arm, a in audits.items()},
        training_audit_sha256={arm: sha(out / arm / "training_audit.json") for arm in ARMS},
        targets_sha256=sha(out / "TRAIN_TEACHER_logits_two_views.npz"), RUN_sha256=sha(out / "RUN.json"),
        VAL_opened=False, TEST_opened=False))
