"""One fixed Top-3 endpoint from StageA1. Existing Top-1 D is never trained or overwritten."""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import hashlib
import time
from collections import Counter
from .common import (ROOT, PROTOCOL, MATCH_FIELDS, setup, Guard, prepare, register, require, read_json,
    sha, json_new, csv_new, npz_new, stable_json, owner_device, make_student1,
    scope_and_optimizer, forward, verify_gate, fail)


def completed(out, source, meta):
    directory = out / "M"
    if not directory.exists():
        return None
    audit = read_json(directory / "training_audit.json")
    require(audit["status"] == "COMPLETE" and audit["protocol"] == PROTOCOL and audit["arm"] == "M"
        and audit["stagea_seed"] == 1 and audit["finetune_seed"] == 0 and audit["epoch"] == 20
        and audit["optimizer_updates"] == 1500 and audit["initial_checkpoint_sha256"] == source["checkpoint_sha256"]
        and audit["original_input_contract"] == meta and audit["RUN_sha256"] == sha(out / "RUN.json")
        and audit["checkpoint_sha256"] == sha(directory / "model_epoch20.pt")
        and audit["batch_receipts_sha256"] == sha(directory / "batch_receipts.csv"), "partial/changed M endpoint; no resume")
    return audit


def train(c, out, data, device_name):
    import numpy as np
    import torch
    from concept_consistent_reweight.native import restore_clean, assert_frozen_modes
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.data import TrainViews, training_loader
    from concept_consistent_reweight.audit import state_sha, verify_state, tensor_sha, array_sha, torch_new
    from dino_sscbe.method import assert_frozen, gradient_norms
    from multi_competitor_c3t.objective import route_gate, gradient_probe, diagnostics
    from rced.method import environment, rng_sha
    source, rows, labels, legal, targets, _, cache, schedule, attribute, meta, baseline, reference_rows = data
    gate = verify_gate(out)
    if completed(out, source, meta):
        print("REUSE_COMPLETE_M additional_updates=0", out, flush=True)
        return
    device = owner_device(device_name, 0)
    require(environment(device) == meta["expected_environment"], "original D numerical environment differs")
    directory = out / "M"
    directory.mkdir(exist_ok=False)
    started = time.perf_counter()
    teacher, original = restore_clean(c, source, 1, device)
    configure_numeric(0)
    model, initial = make_student1(c, source, device)
    require(state_sha(initial) == baseline["initial_state_sha256"] == gate["initial_state_sha256"], "D/M native initial state differs")
    verify_state(model.core, original)
    named, scope, scope_sha, optimizer = scope_and_optimizer(model, c, baseline)
    json_new(directory / "initialization_and_scope.json", dict(protocol=PROTOCOL, arm="M", stagea_seed=1,
        finetune_seed=0, initial_checkpoint_sha256=source["checkpoint_sha256"], initial_state_sha256=state_sha(initial),
        scope=scope, scope_sha256=scope_sha, adapter_initial_sha256=baseline["adapter_initial_sha256"],
        trainable_count=8287497, new_parameters=0, reference_D_retrained=False))
    dataset = TrainViews(rows, labels, legal, targets, c, 0)
    tensors = tuple(torch.from_numpy(cache[key]).to(device) for key in ("primary", "flipped"))
    attrs = {key: torch.from_numpy(value).to(device) for key, value in attribute.items()}
    exposure = np.zeros(4796, np.int64)
    eligible = np.zeros((4796, 112), np.int32)
    triple_exposure = np.zeros((4796, 112), np.int32)
    curves, data_receipts, routes, probes = [], [], [], []
    total = total_L = active = slots_total = 0
    torch.cuda.reset_peak_memory_stats(device)
    with (directory / "batch_receipts.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = None
        for epoch in range(1, 21):
            epoch_start = time.perf_counter()
            seen, L_epoch = np.zeros(4796, np.int64), 0
            sums, digest, first_pixels = Counter(), hashlib.sha256(), None
            for step, batch in enumerate(training_loader(dataset, schedule[epoch - 1], epoch, c), 1):
                indices, seeds = batch["index"].numpy(), batch["view_seeds"].numpy()
                n = len(indices)
                np.testing.assert_array_equal(indices, schedule[epoch - 1][(step - 1) * 64:(step - 1) * 64 + n])
                np.testing.assert_array_equal(batch["L"].numpy(), legal[indices])
                np.testing.assert_array_equal(batch["y"].numpy(), labels[indices])
                digest.update(indices.tobytes()); digest.update(seeds.tobytes())
                pixels = dict(primary=tensor_sha(batch["primary"]), secondary=tensor_sha(batch["secondary"]))
                if first_pixels is None:
                    first_pixels = pixels
                before_rng = rng_sha(device)
                optimizer.zero_grad(set_to_none=True)
                values = forward(c, model, teacher, batch, tensors, attrs, device)
                outputs, bundle = values["outputs"], values["bundle"]
                require(torch.isfinite(values["loss"]), "nonfinite M objective")
                if step == 1:
                    routes.append(dict(epoch=epoch, **route_gate(model, outputs, values["y"], bundle, named, "M")))
                    probes.append(dict(epoch=epoch, **gradient_probe(values["base"], bundle, named, .1)))
                diagnostic = diagnostics(outputs, bundle, n)
                require(not bundle["mask"][~values["legal"]].any(), "M auxiliary TRAIN-U leak")
                match = dict(epoch=epoch, step=step, global_step=total + 1, images=n, L_images=int(batch["L"].sum()),
                    flipped_secondary_images=int(values["flips"].sum()), indices_sha256=array_sha(indices),
                    view_seeds_sha256=array_sha(seeds), primary_pixels_sha256=pixels["primary"],
                    secondary_pixels_sha256=pixels["secondary"], flip_mask_sha256=tensor_sha(values["flips"]),
                    DINO_actual_two_view_features_sha256=tensor_sha(values["hD"]),
                    rng_before_sha256=before_rng, rng_after_sha256=rng_sha(device))
                expected = reference_rows[total]
                require(all(str(match[key]) == expected[key] for key in MATCH_FIELDS), "M input/RNG differs from existing StageA1 D")
                # Check before Adam: the only optimization difference is the frozen historical M objective.
                values["loss"].backward()
                groups = gradient_norms(named)
                assert_frozen(model)
                assert_frozen_modes(teacher, teacher=True)
                optimizer.step()
                require(all(torch.isfinite(value).all() for _, value in named), "nonfinite Adam parameter")
                total += 1; L_epoch += int(batch["L"].sum()); total_L += int(batch["L"].sum())
                seen[indices] += 1; exposure[indices] += 1
                eligible[indices] += (bundle["h"] > 0).detach().cpu().numpy().astype(np.int32)
                triple_exposure[indices] += bundle["h"].detach().cpu().numpy().astype(np.int32)
                slots_total += bundle["count"]; active += int(bundle["count"] > 0)
                scalar = dict(**values["terms"], loss=float(values["loss"].detach()), auxiliary_loss=float(values["extra"].detach()))
                for key, value in scalar.items():
                    sums[key] += value * n
                record = dict(arm="M", **match, **scalar, **{key + "_gradient": value for key, value in groups.items()}, **diagnostic)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record)); writer.writeheader()
                writer.writerow(record)
                del values, outputs, bundle
            require(total == epoch * 75 and L_epoch == 600 and np.all(seen == 1), "F0 epoch exposure/update budget changed")
            receipt = dict(epoch=epoch, sample_and_seed_sha256=digest.hexdigest(), first_batch_tensor_sha256=first_pixels,
                physical_images=4796, view_images=9592, concept_L_images=600, primary_BCE_images=600,
                secondary_BCE_images=0, optimizer_steps=75, classes_seen=200)
            require(receipt == baseline["data_receipts"][epoch - 1], "M/D epoch input receipt differs")
            data_receipts.append(receipt)
            verify_state(model.core, original, frozen_only=True); verify_state(teacher, original)
            torch.cuda.synchronize(device)
            curves.append(dict(epoch=epoch, optimizer_updates=total, **{key: value / 4796 for key, value in sums.items()},
                               seconds=time.perf_counter() - epoch_start))
            stream.flush()
            print("STAGEA1_TOP3_M", epoch, "/20 updates", total, "VAL unopened", flush=True)
    require(total == 1500 and total_L == 12000 and np.all(exposure == 20) and not eligible[~legal].any()
        and not triple_exposure[~legal].any() and active > 0, "final M budget/permissions mismatch")
    require(set(int(optimizer.state[value]["step"].item()) for _, value in named) == {1500}, "Adam step budget differs")
    require(any(row["group_norms"]["context"] > 0 for row in routes), "no verified M auxiliary Context gradient")
    verify_state(model.core, original, frozen_only=True); verify_state(teacher, original)
    checkpoint = directory / "model_epoch20.pt"
    torch_new(checkpoint, dict(state_dict={key: value.detach().cpu().clone() for key, value in model.core.state_dict().items()},
        adapter_state_dict={key: value.detach().cpu().clone() for key, value in model.adapter.state_dict().items()},
        protocol=PROTOCOL, arm="M", stagea_seed=1, finetune_seed=0, epoch=20, global_step=1500,
        initial_checkpoint_sha256=source["checkpoint_sha256"], original_input_contract=meta,
        adapter_config=c["adapter"], fusion_interface=c["fusion_interface"], RUN_sha256=sha(out / "RUN.json"),
        training_source_sha256=read_json(out / "RUN.json")["source_sha256"]))
    csv_new(directory / "epoch_curves.csv", curves)
    json_new(directory / "q_derivative_and_gradient_routes.json", dict(probes=routes))
    json_new(directory / "auxiliary_gradient_magnitudes.json", dict(probes=probes))
    npz_new(directory / "TRAIN_exposure_counts.npz", image_ids=np.asarray([row["image_id"] for row in rows]),
        counts=exposure, concept_L=legal, unique_slot_counts=eligible, valid_triple_counts=triple_exposure)
    audit = dict(status="COMPLETE", protocol=PROTOCOL, arm="M", stagea_seed=1, finetune_seed=0, epoch=20,
        optimizer_updates=1500, initial_checkpoint_sha256=source["checkpoint_sha256"], initial_state_sha256=state_sha(initial),
        scope_sha256=scope_sha, adapter_initial_sha256=baseline["adapter_initial_sha256"], trainable_count=8287497,
        original_input_contract=meta, data_receipts=data_receipts, physical_image_exposures=int(exposure.sum()),
        view_exposures=int(exposure.sum()) * 2, legal_L_BCE_exposures=total_L, legal_L_BCE_elements=total_L * 112,
        valid_triple_exposures=slots_total, active_batches=active, matched_D_batches=1500,
        top_k=3, extra_weight=.1, reference_D_retrained=False, TRAIN_U_concept_GT_used=0,
        all_BN_eval=True, frozen_backbone_fc_BN_and_teacher_unchanged=True, VAL_opened=False, TEST_opened=False,
        seconds=time.perf_counter() - started, peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        checkpoint_sha256=sha(checkpoint), batch_receipts_sha256=sha(directory / "batch_receipts.csv"),
        RUN_sha256=sha(out / "RUN.json"), technical_gate_sha256=sha(out / "TECHNICAL_PASS.json"))
    json_new(directory / "training_audit.json", audit)
    stable_json(out / "TRAINING_COMPLETE.json", dict(status="COMPLETE", protocol=PROTOCOL,
        checkpoint_sha256=audit["checkpoint_sha256"], training_audit_sha256=sha(directory / "training_audit.json"),
        reference_D_checkpoint_sha256=read_json(out / "resolved_protocol.json")["experiment"]["reference_D_checkpoint_sha256"],
        RUN_sha256=sha(out / "RUN.json"), VAL_opened=False, TEST_opened=False))
    print("M_EPOCH20_COMPLETE", directory, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "train"), default="preflight")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    p, old, c, reference, out = setup()
    guard = Guard(old, c, out, p, reference)
    try:
        require(not (out / "FAIL_LOCK.json").exists(), "failure lock present")
        data = prepare(p, old, c, reference, out, guard)
        if args.stage == "preflight":
            print("PREFLIGHT_PASS TRAIN-only file/data identities; no model or CUDA calls", out, flush=True)
        else:
            train(c, out, data, args.device)
        register(p, old, c, reference, out)
        guard.clean()
    except BaseException as error:
        fail(out, args.stage, error)
        raise


if __name__ == "__main__":
    main()
