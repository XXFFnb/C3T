"""Same fixed KD epoch/batch/Adam schedule; StageA0 and honest A/B endpoint metadata."""
import csv
import hashlib
import time
from collections import Counter
from .common import (PROTOCOL, ARMS, MATCH_FIELDS, require, read_json, sha, json_new, csv_new, npz_new,
                     stable_json, make_student, owner_device, scope_and_optimizer, batch_match, verify_gate)


def completed(out, arm, data, p):
    directory = out / arm
    if not directory.exists():
        return None
    a = read_json(directory / "training_audit.json")
    require(a["status"] == "COMPLETE" and a["protocol"] == PROTOCOL and a["arm"] == arm
        and (a["stagea_seed"], a["finetune_seed"], a["epoch"], a["optimizer_updates"]) == (0, 0, 20, 1500)
        and a["initial_checkpoint_sha256"] == a["initial_KL_teacher_sha256"] == data["source"]["checkpoint_sha256"]
        and a["input_contract"] == data["meta"] and a["teacher_identity"] == data["teacher_identity"]
        and a["targets_sha256"] == p["stagea1_targets_sha256"] and a["RUN_sha256"] == sha(out / "RUN.json")
        and a["technical_gate_sha256"] == sha(out / "TECHNICAL_PASS.json")
        and a["checkpoint_sha256"] == sha(directory / "model_epoch20.pt")
        and a["batch_receipts_sha256"] == sha(directory / "batch_receipts.csv")
        and not a["VAL_opened"] and not a["TEST_opened"], "partial/changed endpoint; no automatic resume")
    return a


def execute(arm, p, c, source, out, data, guard, device_name):
    import numpy as np
    import torch
    from contextlib import ExitStack
    from concept_consistent_reweight.native import restore_clean, assert_frozen_modes
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.data import TrainViews, training_loader
    from concept_consistent_reweight.audit import state_sha, tensor_sha, verify_state, torch_new
    from dino_sscbe.method import gradient_norms, assert_frozen
    from multi_competitor_c3t.objective import diagnostics
    from rced.method import environment, rng_sha
    from .method import forward, gradient_audit
    gate = verify_gate(out, p)
    if completed(out, arm, data, p):
        print("REUSE_COMPLETE_CROSS_KD", arm, "updates=0", flush=True)
        return
    if arm == "B":
        require(completed(out, "A", data, p) is not None, "complete paired A first")
    device = owner_device(device_name, 0)
    require(environment(device) == data["meta"]["expected_environment"], "historical FT0 backend differs")
    directory = out / arm
    directory.mkdir(exist_ok=False)
    started = time.perf_counter()
    teacher, original = restore_clean(c, source, 0, device)
    configure_numeric(0)
    model, initial = make_student(c, source, device)
    require(state_sha(initial) == data["baseline"]["initial_state_sha256"]
        and state_sha(model.state_dict()) == gate["checks"][0]["full_initial_state_sha256"], "StageA0/adapter initialization differs")
    named, scope, scope_sha, optimizer = scope_and_optimizer(model, c, data["baseline"])
    json_new(directory / "initialization_and_scope.json", dict(protocol=PROTOCOL, arm=arm, stagea_seed=0, finetune_seed=0,
        initial_checkpoint_sha256=source["checkpoint_sha256"], initial_KL_teacher_sha256=source["checkpoint_sha256"],
        initial_state_sha256=state_sha(initial), scope=scope, scope_sha256=scope_sha, trainable_count=8287497,
        external_probe_sha256=p["external_probe_sha256"], target_cache_sha256=p["stagea1_targets_sha256"], new_student_parameters=0))
    dataset = TrainViews(data["rows"], data["labels"], data["legal"], data["targets"], c, 0)
    features = tuple(torch.from_numpy(data["cache"][k]).to(device) for k in ("primary", "flipped"))
    targets = tuple(torch.from_numpy(data["teacher_targets"][k]).to(device) for k in ("primary", "flipped"))
    attrs = {k: torch.from_numpy(v).to(device) for k, v in data["attrs"].items()}
    exposure = np.zeros(4796, np.int64)
    triples = np.zeros((4796, 112), np.int32)
    curves, receipts, probes = [], [], []
    total = total_L = active = 0
    torch.cuda.reset_peak_memory_stats(device)
    with ExitStack() as stack:
        stream = stack.enter_context((directory / "batch_receipts.csv").open("x", newline="", encoding="utf-8"))
        paired = csv.DictReader(stack.enter_context((out / "A/batch_receipts.csv").open(newline="", encoding="utf-8"))) if arm == "B" else None
        writer = None
        for epoch in range(1, 21):
            t0 = time.perf_counter()
            seen, L_epoch, sums, digest, first = np.zeros(4796, np.int64), 0, Counter(), hashlib.sha256(), None
            for step, batch in enumerate(training_loader(dataset, data["schedule"][epoch - 1], epoch, c), 1):
                indices, seeds = batch["index"].numpy(), batch["view_seeds"].numpy()
                n = len(indices)
                np.testing.assert_array_equal(indices, data["schedule"][epoch - 1][(step - 1) * 64:(step - 1) * 64 + n])
                np.testing.assert_array_equal(batch["L"].numpy(), data["legal"][indices])
                np.testing.assert_array_equal(batch["y"].numpy(), data["labels"][indices])
                digest.update(indices.tobytes()); digest.update(seeds.tobytes())
                if first is None:
                    first = dict(primary=tensor_sha(batch["primary"]), secondary=tensor_sha(batch["secondary"]))
                before_rng = rng_sha(device)
                optimizer.zero_grad(set_to_none=True)
                values = forward(arm, c, model, teacher, batch, features, targets, attrs, device)
                outputs, bundle = values["outputs"], values["bundle"]
                if step == 1:
                    probes.append(dict(epoch=epoch, **gradient_audit(model, values, named, arm)))
                diag = diagnostics(outputs, bundle, n)
                require(not bundle["mask"][~values["legal"]].any(), "C3T TRAIN-U supervision leak")
                match = batch_match(batch, values, before_rng, epoch, step, total, device)
                for key in ("B", "M"):
                    require(all(str(match[k]) == data["reference_receipts"][key][total][k] for k in MATCH_FIELDS), "historical StageA0 input/RNG differs")
                target_hash = tensor_sha(values["external_logits"])
                if paired is not None:
                    other = next(paired)
                    require(all(str(match[k]) == other[k] for k in MATCH_FIELDS)
                        and other["external_logits_sha256"] == target_hash, "A/B inputs or teacher targets differ")
                values["loss"].backward()
                norms = gradient_norms(named)
                assert_frozen(model); assert_frozen_modes(teacher, teacher=True)
                optimizer.step()
                require(all(torch.isfinite(v).all() for _, v in named), "nonfinite parameters; no coefficient changes")
                total += 1; total_L += int(batch["L"].sum()); L_epoch += int(batch["L"].sum())
                seen[indices] += 1; exposure[indices] += 1
                triples[indices] += bundle["h"].detach().cpu().numpy().astype(np.int32)
                active += int(bundle["count"] > 0)
                scalar = dict(**values["terms"], loss=float(values["loss"].detach()), ExternalKD_T2=float(values["kd"].detach()),
                    C3T_unweighted_potential=float(values["c3t"].detach()), C3T_applied_weighted=.1 * float(values["c3t"].detach()) if arm == "B" else 0.)
                for key, value in scalar.items():
                    sums[key] += value * n
                record = dict(arm=arm, **match, external_logits_sha256=target_hash, **scalar,
                    **{k + "_gradient": v for k, v in norms.items()}, **diag)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record)); writer.writeheader()
                writer.writerow(record)
                del values, outputs, bundle
            require(total == epoch * 75 and L_epoch == 600 and np.all(seen == 1), "epoch exposure/budget changed")
            receipt = dict(epoch=epoch, sample_and_seed_sha256=digest.hexdigest(), first_batch_tensor_sha256=first,
                physical_images=4796, view_images=9592, concept_L_images=600, primary_BCE_images=600,
                secondary_BCE_images=0, optimizer_steps=75, classes_seen=200)
            require(receipt == data["baseline"]["data_receipts"][epoch - 1], "historical epoch receipt differs")
            receipts.append(receipt)
            verify_state(model.core, original, frozen_only=True); verify_state(teacher, original)
            torch.cuda.synchronize(device)
            curves.append(dict(epoch=epoch, optimizer_updates=total, **{k: v / 4796 for k, v in sums.items()}, seconds=time.perf_counter() - t0))
            stream.flush()
            print("CROSS_KD_STAGEA0_TRAIN", arm, epoch, "/20 updates", total, "VAL/TEST unopened", flush=True)
        if paired is not None:
            require(next(paired, None) is None, "paired A has additional batches")
    require(total == 1500 and total_L == 12000 and np.all(exposure == 20) and not triples[~data["legal"]].any()
        and (arm == "A" or active > 0), "final budget or permissions invalid")
    require(set(int(optimizer.state[v]["step"].item()) for _, v in named) == {1500}, "Adam step count changed")
    verify_state(model.core, original, frozen_only=True); verify_state(teacher, original)
    checkpoint = directory / "model_epoch20.pt"
    torch_new(checkpoint, dict(state_dict={k: v.detach().cpu().clone() for k, v in model.core.state_dict().items()},
        adapter_state_dict={k: v.detach().cpu().clone() for k, v in model.adapter.state_dict().items()}, protocol=PROTOCOL,
        arm=arm, stagea_seed=0, finetune_seed=0, epoch=20, global_step=1500,
        initial_checkpoint_sha256=source["checkpoint_sha256"], initial_KL_teacher_sha256=source["checkpoint_sha256"],
        external_probe_sha256=p["external_probe_sha256"], targets_sha256=p["stagea1_targets_sha256"], input_contract=data["meta"],
        adapter_config=c["adapter"], fusion_interface=c["fusion_interface"], RUN_sha256=sha(out / "RUN.json"),
        training_source_sha256=read_json(out / "RUN.json")["source_sha256"]))
    csv_new(directory / "epoch_curves.csv", curves)
    json_new(directory / "loss_gradients_and_conflicts.json", dict(probes=probes, C3T_potential_only=arm == "A", no_rescaling=True))
    npz_new(directory / "TRAIN_exposures.npz", image_ids=np.asarray([r["image_id"] for r in data["rows"]]),
        counts=exposure, concept_L=data["legal"], potential_triples=triples)
    csv_new(directory / "TRAIN_200_class_coverage.csv", (dict(class_id=y, TRAIN_images=int((data["labels"] == y).sum()),
        physical_exposures=int(exposure[data["labels"] == y].sum()), potential_triples=int(triples[data["labels"] == y].sum()),
        C3T_applied=arm == "B") for y in range(200)))
    guard.clean()
    json_new(directory / "training_audit.json", dict(status="COMPLETE", protocol=PROTOCOL, arm=arm, stagea_seed=0, finetune_seed=0,
        epoch=20, optimizer_updates=1500, initial_checkpoint_sha256=source["checkpoint_sha256"], initial_KL_teacher_sha256=source["checkpoint_sha256"],
        input_contract=data["meta"], teacher_identity=data["teacher_identity"], targets_sha256=p["stagea1_targets_sha256"], scope_sha256=scope_sha,
        trainable_count=8287497, data_receipts=receipts, legal_L_BCE_exposures=total_L, legal_L_BCE_elements=total_L * 112,
        physical_image_exposures=int(exposure.sum()), view_exposures=int(exposure.sum()) * 2, TRAIN_U_concept_GT_used=0,
        all_BN_eval=True, frozen_backbone_FC_and_StageA0_teacher_unchanged=True, external_probe_constructed_during_training=False,
        seconds=time.perf_counter() - started, peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        checkpoint_sha256=sha(checkpoint), batch_receipts_sha256=sha(directory / "batch_receipts.csv"),
        RUN_sha256=sha(out / "RUN.json"), technical_gate_sha256=sha(out / "TECHNICAL_PASS.json"), VAL_opened=False, TEST_opened=False))
    print("CROSS_KD_STAGEA0_EPOCH20_COMPLETE", arm, directory, flush=True)


def finish(out, data, p, guard):
    audits = {arm: completed(out, arm, data, p) for arm in ARMS}
    require(all(audits.values()), "both fixed endpoints must complete before VAL")
    guard.clean()
    stable_json(out / "ALL_TRAINING_COMPLETE.json", dict(status="COMPLETE", protocol=PROTOCOL, stagea_seed=0, finetune_seed=0,
        checkpoint_sha256={arm: a["checkpoint_sha256"] for arm, a in audits.items()},
        training_audit_sha256={arm: sha(out / arm / "training_audit.json") for arm in ARMS},
        RUN_sha256=sha(out / "RUN.json"), teacher_targets_sha256=p["stagea1_targets_sha256"], VAL_opened=False, TEST_opened=False))
