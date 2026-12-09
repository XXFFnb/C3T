"""Exactly one new endpoint per initialization; reuse native KD forward and the original Adam factory."""
import csv
import time
from collections import Counter
from .common import PROTOCOL, require, read_json, sha, json_new, csv_new, make_student, match_batch, verify_gate, verify_paired_gates
from .method import (GROUP_NAMES, groups, capture, projection, assert_projection, apply_projection, clone_total,
                     assert_applied, statistics, adam_displacement, flatten_record, assert_adam_finite, assert_group_additivity)


def completed(seed, p, out, data):
    path = out / "projected"
    if not path.exists():
        return None
    require((path / "training_audit.json").exists(), "partial training exists; no automatic retry/resume")
    a = read_json(path / "training_audit.json")
    require(a["status"] == "COMPLETE" and a["protocol"] == PROTOCOL and a["stagea_seed"] == seed and a["finetune_seed"] == 0
        and a["epoch"] == 20 and a["optimizer_updates"] == 1500
        and a["initial_checkpoint_sha256"] == a["initial_KL_teacher_sha256"] == data["source"]["checkpoint_sha256"]
        and a["input_contract"] == data["meta"] and a["teacher_identity"] == data["teacher_identity"]
        and a["targets_sha256"] == p["teacher_targets_sha256"] and a["RUN_sha256"] == sha(out / "RUN.json")
        and a["technical_gate_sha256"] == sha(out / "TECHNICAL_PASS.json")
        and a["checkpoint_sha256"] == sha(path / "model_epoch20.pt")
        and a["batch_receipts_sha256"] == sha(path / "batch_receipts.csv")
        and a["gradient_projection_batches_sha256"] == sha(path / "gradient_projection_batches.csv")
        and not a["VAL_opened"] and not a["TEST_opened"], "completed new endpoint changed")
    require((out / "TRAINING_COMPLETE.json").exists(), "missing final training certification; preserve partial records")
    done = read_json(out / "TRAINING_COMPLETE.json")
    require(done["status"] == "COMPLETE" and done["stagea_seed"] == seed and done["RUN_sha256"] == sha(out / "RUN.json")
        and done["checkpoint_sha256"] == a["checkpoint_sha256"] and done["training_audit_sha256"] == sha(path / "training_audit.json"), "completion binding differs")
    return a


def execute(seed, p, c, out, data, guard, device_name):
    import numpy as np
    import torch
    from c3t_stagea1.common import owner_device
    from c3t_stagea1_top3.common import scope_and_optimizer
    from c3t_strong_teacher_kd.method import forward, gradient_audit
    from concept_consistent_reweight.native import restore_clean, assert_frozen_modes
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.data import TrainViews, training_loader
    from concept_consistent_reweight.audit import state_sha, verify_state, array_sha, torch_new
    from dino_sscbe.method import assert_frozen, gradient_norms
    from multi_competitor_c3t.objective import diagnostics
    from rced.method import environment, rng_sha, npz_new
    gate = verify_gate(seed, p, out, data)
    verify_paired_gates(seed, p, out)
    if completed(seed, p, out, data) is not None:
        guard.clean()
        print("REUSE_COMPLETE_PROJECTED_ENDPOINT", seed, "additional_updates=0", out, flush=True)
        return
    device = owner_device(device_name, 0)
    require(environment(device) == data["meta"]["expected_environment"], "historical FT0 backend differs")
    teacher, original = restore_clean(c, data["source"], seed, device)
    configure_numeric(0)
    model, initial = make_student(seed, c, data["source"], device)
    named, scope, scope_sha, optimizer = scope_and_optimizer(model, c, data["baseline"])
    shared = groups(named)["shared"]
    require(state_sha(initial) == gate["initial_native_state_sha256"] == data["baseline"]["initial_state_sha256"]
        and state_sha(model.state_dict()) == gate["initial_full_student_state_sha256"]
        and scope_sha == gate["scope_sha256"] and [named[i][0] for i in shared] == gate["shared_parameter_names"], "certified initialization/scope changed")
    verify_state(model.core, original)
    require(not optimizer.state, "formal Adam must start with empty state, never a technical copy")
    directory = out / "projected"
    directory.mkdir(exist_ok=False)
    json_new(directory / "initialization_and_scope.json", dict(protocol=PROTOCOL, stagea_seed=seed, finetune_seed=0,
        initial_checkpoint_sha256=data["source"]["checkpoint_sha256"], initial_KL_teacher_sha256=data["source"]["checkpoint_sha256"],
        initial_full_student_state_sha256=state_sha(model.state_dict()), scope=scope, scope_sha256=scope_sha,
        shared_parameter_names=[named[i][0] for i in shared], trainable_count=8287497, additional_student_parameters=0,
        optimizer_state_initially_empty=True, technical_copy_not_reused=True))
    dataset = TrainViews(data["rows"], data["labels"], data["legal"], data["targets"], c, 0)
    features = tuple(torch.from_numpy(data["cache"][k]).to(device) for k in ("primary", "flipped"))
    targets = tuple(torch.from_numpy(data["teacher_targets"][k]).to(device) for k in ("primary", "flipped"))
    attrs = {key: torch.from_numpy(value).to(device) for key, value in data["attrs"].items()}
    exposure, triple_exposure = np.zeros(4796, np.int64), np.zeros((4796, 112), np.int64)
    counts = {name: dict(batches=0, defined=0, negative=0, zero_dot=0, zero_C3T=0, zero_KD=0) for name in GROUP_NAMES}
    curves, receipts, probes = [], [], []
    total = total_L = active_batches = 0
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    with (directory / "batch_receipts.csv").open("x", newline="", encoding="utf-8") as stream, \
         (directory / "gradient_projection_batches.csv").open("x", newline="", encoding="utf-8") as grad_stream:
        writer = grad_writer = None
        for epoch in range(1, 21):
            epoch_start = time.perf_counter()
            seen, epoch_L, sums, projection_count = np.zeros(4796, np.int64), 0, Counter(), 0
            for step, batch in enumerate(training_loader(dataset, data["schedule"][epoch - 1], epoch, c), 1):
                indices = batch["index"].numpy()
                n = len(indices)
                np.testing.assert_array_equal(indices, data["schedule"][epoch - 1][(step - 1) * 64:(step - 1) * 64 + n])
                np.testing.assert_array_equal(batch["L"].numpy(), data["legal"][indices])
                np.testing.assert_array_equal(batch["y"].numpy(), data["labels"][indices])
                rng_before = rng_sha(device)
                optimizer.zero_grad(set_to_none=True)
                values = forward("C3T_KD", c, model, teacher, batch, features, targets, attrs, device)
                outputs, bundle = values["outputs"], values["bundle"]
                match = match_batch(batch, values, rng_before, epoch, step, total, device, data)
                require(not bundle["mask"][~values["legal"]].any(), "C3T TRAIN-U permission leak")
                if step == 1:
                    probes.append(dict(epoch=epoch, **gradient_audit(model, values, named, "C3T_KD")))
                gradients = capture(values, named)
                correction, projected = projection(gradients["KD"], gradients["C3T"], shared)
                proof = assert_projection(gradients["KD"], gradients["C3T"], correction, projected, shared, p["projection_residual_roundoff_factor"])
                context_diagnostic = diagnostics(outputs, bundle, n)
                values["loss"].backward()  # EXACT original total backward, including all original coefficients.
                raw = clone_total(named)
                require(all(g is not None for g in raw), "original total backward missing a trainable gradient")
                apply_projection(named, correction, projected["active"])
                assert_applied(named, raw, correction, projected["active"])
                actual = clone_total(named)
                diagnostic = statistics(named, gradients, correction, projected, raw, actual)
                assert_group_additivity(diagnostic, p["algebra_atol"], p["algebra_rtol"])
                before_parameters = tuple(v.detach().clone() for _, v in named)
                assert_frozen(model); assert_frozen_modes(teacher, teacher=True)
                module_norms = gradient_norms(named)
                optimizer.step()  # SAME Adam, SAME groups, one step per physical minibatch.
                assert_adam_finite(optimizer)
                require(all(torch.isfinite(v).all() for _, v in named), "nonfinite parameter after original Adam; no repair")
                update = adam_displacement(named, before_parameters, gradients["C3T"])
                require(rng_sha(device) == match["rng_after_sha256"], "extra VJP/projection/Adam diagnostics changed training RNG")
                total += 1
                exposure[indices] += 1; seen[indices] += 1
                epoch_L += int(batch["L"].sum()); total_L += int(batch["L"].sum())
                triple_exposure[indices] += bundle["h"].detach().cpu().numpy().astype(np.int64)
                active_batches += int(bundle["count"] > 0)
                projection_count += int(projected["active"])
                for group, record in diagnostic["groups"].items():
                    counter = counts[group]
                    counter["batches"] += 1; counter["defined"] += int(record["defined"])
                    counter["negative"] += int(record["negative"]); counter["zero_dot"] += int(record["dot"] == 0.)
                    counter["zero_C3T"] += int(record["C3T_weighted_norm"] == 0.)
                    counter["zero_KD"] += int(record["KD_norm"] == 0.)
                scalars = dict(**values["terms"], loss=float(values["loss"].detach()), ExternalKD_T2=float(values["kd"].detach()),
                    C3T_unweighted=float(values["c3t"].detach()), C3T_applied_weighted=.1 * float(values["c3t"].detach()))
                for key, value in scalars.items():
                    sums[key] += value * n
                record = dict(**match, **scalars, **{key + "_gradient": value for key, value in module_norms.items()}, **context_diagnostic)
                flat = flatten_record(dict(epoch=epoch, step=step, global_step=total, images=n, legal_L_images=int(batch["L"].sum()),
                    valid_triples=bundle["count"], empty_C3T=bundle["count"] == 0, **diagnostic, roundoff=proof,
                    Adam_displacement=update, running_shared_conflict_batches=counts["shared"]["negative"],
                    running_shared_defined_batches=counts["shared"]["defined"],
                    running_conflict_fraction_all_batches=counts["shared"]["negative"] / total,
                    running_conflict_fraction_defined=counts["shared"]["negative"] / counts["shared"]["defined"] if counts["shared"]["defined"] else None))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record)); writer.writeheader()
                    grad_writer = csv.DictWriter(grad_stream, fieldnames=list(flat)); grad_writer.writeheader()
                writer.writerow(record); grad_writer.writerow(flat)
                del values, outputs, bundle, gradients, correction, raw, actual, before_parameters
            require(total == epoch * 75 and epoch_L == 600 and np.all(seen == 1), "fixed epoch exposure/update budget changed")
            reference_receipt = data["baseline"]["data_receipts"][epoch - 1]
            require(reference_receipt["optimizer_steps"] == 75 and reference_receipt["physical_images"] == 4796
                and reference_receipt["concept_L_images"] == 600 and reference_receipt["secondary_BCE_images"] == 0, "historical epoch contract changed")
            receipts.append(reference_receipt)  # All constituent batch receipts were checked above, including RNG and actual pixels.
            verify_state(model.core, original, frozen_only=True); verify_state(teacher, original)
            torch.cuda.synchronize(device)
            curves.append(dict(epoch=epoch, optimizer_updates=total, **{key: value / 4796 for key, value in sums.items()},
                projection_batches=projection_count, seconds=time.perf_counter() - epoch_start))
            stream.flush(); grad_stream.flush()
            print("JOINT_PROJECTION_TRAIN", seed, epoch, "/20 updates", total, "TRAIN-only; no VAL/TEST", flush=True)
    require(total == 1500 and total_L == 12000 and np.all(exposure == 20) and active_batches > 0
        and not triple_exposure[~data["legal"]].any(), "final exposure/permission budget differs")
    require({int(optimizer.state[v]["step"].item()) for _, v in named} == {1500}, "Adam update count changed")
    for counter in counts.values():
        counter["conflict_fraction_all_batches"] = counter["negative"] / counter["batches"]
        counter["conflict_fraction_defined"] = counter["negative"] / counter["defined"] if counter["defined"] else None
    checkpoint = directory / "model_epoch20.pt"
    torch_new(checkpoint, dict(state_dict={k: v.detach().cpu().clone() for k, v in model.core.state_dict().items()},
        adapter_state_dict={k: v.detach().cpu().clone() for k, v in model.adapter.state_dict().items()},
        protocol=PROTOCOL, stagea_seed=seed, finetune_seed=0, epoch=20, global_step=1500,
        initial_checkpoint_sha256=data["source"]["checkpoint_sha256"], initial_KL_teacher_sha256=data["source"]["checkpoint_sha256"],
        external_probe_sha256=p["external_probe_sha256"], targets_sha256=p["teacher_targets_sha256"], input_contract=data["meta"],
        adapter_config=c["adapter"], fusion_interface=c["fusion_interface"], RUN_sha256=sha(out / "RUN.json"),
        training_source_sha256=read_json(out / "RUN.json")["source_sha256"]))
    csv_new(directory / "epoch_curves.csv", curves)
    json_new(directory / "conflict_summary.json", dict(groups=counts, steps=1500, scope="one joint shared space; groups diagnostic only",
        no_VAL_or_TEST_selection=True, Adam_displacement_sign_interpretation="negative delta_theta_dot_C3T is locally descending weighted C3T"))
    json_new(directory / "loss_gradients_and_conflicts.json", dict(probes=probes, samples="epoch first batch, PRE-projection only",
        full_batch_projection_statistics="gradient_projection_batches.csv"))
    npz_new(directory / "TRAIN_exposures.npz", image_ids=np.asarray([r["image_id"] for r in data["rows"]]),
        counts=exposure, concept_L=data["legal"], valid_triples=triple_exposure)
    guard.clean()
    audit = dict(status="COMPLETE", protocol=PROTOCOL, stagea_seed=seed, finetune_seed=0, epoch=20, optimizer_updates=1500,
        initial_checkpoint_sha256=data["source"]["checkpoint_sha256"], initial_KL_teacher_sha256=data["source"]["checkpoint_sha256"],
        input_contract=data["meta"], teacher_identity=data["teacher_identity"], targets_sha256=p["teacher_targets_sha256"],
        trainable_count=8287497, additional_student_parameters=0, scope_sha256=scope_sha, data_receipts=receipts,
        physical_image_exposures=int(exposure.sum()), view_exposures=int(exposure.sum()) * 2, legal_L_BCE_exposures=total_L,
        legal_L_BCE_elements=total_L * 112, TRAIN_U_concept_GT_used=0, matched_historical_C3T_KD_batches=1500,
        all_BN_eval=True, frozen_backbone_FC_and_initial_teacher_unchanged=True, external_teacher_constructed_during_training=False,
        seconds=time.perf_counter() - started, peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        checkpoint_sha256=sha(checkpoint), batch_receipts_sha256=sha(directory / "batch_receipts.csv"),
        gradient_projection_batches_sha256=sha(directory / "gradient_projection_batches.csv"),
        RUN_sha256=sha(out / "RUN.json"), technical_gate_sha256=sha(out / "TECHNICAL_PASS.json"), VAL_opened=False, TEST_opened=False)
    json_new(directory / "training_audit.json", audit)
    json_new(out / "TRAINING_COMPLETE.json", dict(status="COMPLETE", protocol=PROTOCOL, stagea_seed=seed, finetune_seed=0,
        epoch=20, optimizer_updates=1500, checkpoint_sha256=sha(checkpoint), training_audit_sha256=sha(directory / "training_audit.json"),
        RUN_sha256=sha(out / "RUN.json"), VAL_opened=False, TEST_opened=False))
    print("JOINT_PROJECTION_FIXED_EPOCH20_COMPLETE", seed, out, "VAL remains unopened", flush=True)
