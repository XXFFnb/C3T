"""Owner-run paired original B / Top1 C3T D from independent StageA1; no TEST."""
import sys
sys.dont_write_bytecode = True
import argparse
from collections import Counter
import csv
import hashlib
import json
import time
from unittest.mock import patch

from .common import (ROOT, PROTOCOL, settings, Guard, initialize, train_inputs, source1,
                     make_student1, require, sha, read_json, json_new, csv_new, npz_new,
                     stable_json, owner_device, fail)


MATCH_FIELDS = ("epoch", "step", "global_step", "images", "L_images", "flipped_secondary_images",
    "indices_sha256", "view_seeds_sha256", "primary_pixels_sha256", "secondary_pixels_sha256",
    "flip_mask_sha256", "DINO_actual_two_view_features_sha256", "rng_before_sha256", "rng_after_sha256")


def inputs(p, c, out, rows, labels, legal, targets, source):
    import numpy as np
    from c3t.method import attributes
    from dino_sscbe.method import load_feature_cache
    origin = ROOT / p["pins"]["dino_source"]
    require(sha(out / "TRAIN_manifest.csv") == sha(origin / "TRAIN_manifest.csv"),
            "original B TRAIN identity/order differs")
    cache, cache_meta = load_feature_cache(origin, c, rows, labels)
    require(cache_meta["cache_sha256"] == p["pins"]["dino_TRAIN_cache_sha256"]
            and cache_meta["frozen_encoder_unchanged"]
            and not cache_meta["VAL_opened"] and not cache_meta["TEST_opened"],
            "uncertified frozen DINO TRAIN cache")
    identity = ROOT / "rced/runs/seed0/teacher/assets/official_identity.json"
    require(sha(identity) == c["dino"]["identity_sha256"]
            and read_json(identity)["weights_sha256"] == c["dino"]["weights_sha256"],
            "official DINO identity changed")
    schedule_meta = read_json(origin / "TRAIN_schedule_audit.json")
    require(sha(origin / "TRAIN_schedule.npz") == schedule_meta["sha256"]
            == p["pins"]["FT0_schedule_sha256"], "original FT0 schedule changed")
    with np.load(origin / "TRAIN_schedule.npz", allow_pickle=False) as archive:
        schedule = archive["schedule"]
    require(schedule.shape == (20, 4796) and schedule.dtype == np.int64, "invalid FT0 schedule")
    for order in schedule:
        np.testing.assert_array_equal(np.sort(order), np.arange(4796))
    # Change only the output record's protocol name; original attributes/mask computation is unchanged.
    with patch("c3t.method.PROTOCOL", PROTOCOL):
        attribute, attr_meta = attributes(out, c, source, rows, labels, legal, targets)
    meta = dict(protocol=PROTOCOL, stagea_seed=1, finetune_seed=0, arms=["B", "D"],
        initial_checkpoint_sha256=source["checkpoint_sha256"],
        manifest_sha256=sha(out / "TRAIN_manifest.csv"), cache_sha256=cache_meta["cache_sha256"],
        schedule_sha256=schedule_meta["sha256"], attributes_sha256=attr_meta["attributes_sha256"],
        expected_environment=cache_meta["environment"],
        frozen_OFFICIAL_DINO_CLS_only=True, VAL_opened=False, TEST_opened=False)
    stable_json(out / "FINETUNE_INPUTS.json", meta)
    return cache, schedule, attribute, meta


def forward_loss(arm, c, model, teacher, batch, cache_tensors, attribute, device):
    import torch
    from dino_sscbe.method import flip_mask, assert_frozen
    from concept_consistent_reweight.native import native_forward, base_objective, assert_frozen_modes
    from c3t.method import extra_loss
    n = len(batch["index"])
    indices = batch["index"].to(device)
    flips = flip_mask(batch, c)
    flags = flips.to(device)
    primary, flipped = cache_tensors
    hD = torch.cat((primary[indices], torch.where(flags[:, None], flipped[indices], primary[indices])), 0)
    images = torch.cat((batch["primary"], batch["secondary"]), 0).to(device)
    y, legal, targets = batch["y"].to(device), batch["L"].to(device), batch["c"].to(device)
    require(torch.isnan(targets[~legal]).all() and not hD.requires_grad, "illegal U concepts/trainable DINO")
    assert_frozen(model)
    assert_frozen_modes(teacher, teacher=True)
    with torch.no_grad():
        tp, tz, teacher_logits = native_forward(teacher, images)
    outputs = model(images, hD)
    base, terms, normalized = base_objective(outputs["p"], outputs["logits"], teacher_logits, y,
        targets, legal, torch.ones(n, device=device), c)
    require(torch.equal(normalized, torch.ones_like(normalized)), "sample reweighting was introduced")
    potential, bundle = extra_loss("D", model, outputs, y, targets, legal, attribute)
    extra = potential if arm == "D" else (outputs["positive"].sum() + outputs["negative"].sum()) * 0
    loss = base + .1 * extra if arm == "D" else base
    require(torch.isfinite(loss), "nonfinite objective; no automatic loss changes")
    return dict(outputs=outputs, base=base, extra=extra, potential=potential, bundle=bundle,
        loss=loss, terms=terms, y=y, legal=legal, teacher=(tp, tz, teacher_logits),
        images=images, hD=hD, flips=flips)


def technical(p, c, out, source, rows, labels, legal, targets, cache, schedule, attribute, meta, device):
    import numpy as np
    import torch
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.native import restore_clean, check_original_path
    from concept_consistent_reweight.audit import verify_state, state_sha
    from concept_consistent_reweight.data import TrainViews, training_loader
    from dino_sscbe.method import gradient_norms
    from c3t.method import derivative_and_route_gate
    teacher, original = restore_clean(c, source, 1, device)
    attr = {k: torch.from_numpy(v).to(device) for k, v in attribute.items()}
    tensors = tuple(torch.from_numpy(cache[k]).to(device) for k in ("primary", "flipped"))
    results = []
    for arm in ("B", "D"):
        configure_numeric(0)
        model, initial = make_student1(c, source, device)
        verify_state(model.core, original)
        named = [(name, v) for name, v in model.named_parameters() if v.requires_grad]
        require(sum(v.numel() for _, v in named) == 8287497, "B trainable parameter count changed")
        dataset = TrainViews(rows, labels, legal, targets, c, 0)
        batch = next(iter(training_loader(dataset, schedule[0], 1, c)))
        values = forward_loss(arm, c, model, teacher, batch, tensors, attr, device)
        outputs, (tp, tz, tl) = values["outputs"], values["teacher"]
        with torch.no_grad():
            torch.testing.assert_close(outputs["p"], tp, atol=c["replay_p_atol"], rtol=0)
            torch.testing.assert_close(outputs["z"], tz, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(outputs["logits"], tl, atol=c["replay_logits_atol"], rtol=c["replay_logits_rtol"])
            require(torch.equal(outputs["logits"].argmax(1), tl.argmax(1)), "zero adapter changed StageA1 decisions")
            replay = check_original_path(teacher, values["images"], (tp, tz, tl), c)
        route = derivative_and_route_gate(model, outputs, values["y"], values["bundle"], named)
        require(not values["bundle"]["mask"][~values["legal"]].any(), "C3T U supervision leak")
        values["loss"].backward()
        groups = gradient_norms(named)
        require(all(v.grad is None for name, v in model.core.named_parameters()
                    if not name.startswith(("concept_context_generators.", "concept_prob_generators.", "c2y_model."))),
                "frozen backbone/fc/spatial has gradient")
        require(all(groups[key] > 0 for key in ("context", "probability", "head", "adapter_linear")),
                "effective native gradient path missing")
        verify_state(model.core, original)
        verify_state(teacher, original)
        results.append(dict(arm=arm, initial_state_sha256=state_sha(initial), groups=groups,
            zero_adapter_replay_error=replay, q_derivative_and_routes=route, optimizer_updates=0))
        del values, outputs, model, named
    require(results[0]["initial_state_sha256"] == results[1]["initial_state_sha256"], "B/D initialization mismatch")
    stable_json(out / "FINETUNE_TECHNICAL_PASS.json", dict(status="PASS_TRAIN_ONLY_TECHNICAL",
        protocol=PROTOCOL, RUN_sha256=sha(out / "RUN.json"), input_identity=meta,
        checks=results, optimizer_updates=0, VAL_opened=False, TEST_opened=False))
    torch.cuda.empty_cache()
    print("B_D_STAGEA1_TECHNICAL_PASS optimizer_updates=0; VAL/TEST unopened", flush=True)


def completed(out, arm, source, meta):
    directory = out / arm
    if not directory.exists():
        return None
    a = read_json(directory / "training_audit.json")
    require(a["status"] == "COMPLETE" and a["protocol"] == PROTOCOL and a["arm"] == arm
            and a["stagea_seed"] == 1 and a["finetune_seed"] == 0 and a["optimizer_updates"] == 1500
            and a["epoch"] == 20 and a["input_identity"] == meta
            and a["initial_checkpoint_sha256"] == source["checkpoint_sha256"]
            and sha(directory / "model_epoch20.pt") == a["checkpoint_sha256"]
            and sha(directory / "batch_receipts.csv") == a["batch_receipts_sha256"], "partial/changed endpoint")
    return a


def train_arm(arm, p, c, out, source, rows, labels, legal, targets, cache, schedule, attribute, meta, device):
    import numpy as np
    import torch
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.native import restore_clean, assert_frozen_modes, check_original_path
    from concept_consistent_reweight.data import TrainViews, training_loader
    from concept_consistent_reweight.audit import verify_state, state_sha, tensor_sha, array_sha, torch_new
    from dino_sscbe.method import assert_frozen, gradient_norms
    from rced.method import rng_sha
    from c3t.method import derivative_and_route_gate, magnitude_probe, diagnostics
    gate = read_json(out / "FINETUNE_TECHNICAL_PASS.json")
    require(gate["status"] == "PASS_TRAIN_ONLY_TECHNICAL" and gate["RUN_sha256"] == sha(out / "RUN.json")
            and gate["input_identity"] == meta and gate["optimizer_updates"] == 0,
            "valid B/D TRAIN-only technical gate required")
    if completed(out, arm, source, meta):
        print("REUSE_COMPLETED", arm, "additional_updates=0", flush=True)
        return
    if arm == "D":
        require(completed(out, "B", source, meta) is not None, "complete paired B first")
    directory = out / arm
    directory.mkdir(exist_ok=False)
    started = time.perf_counter()
    teacher, original = restore_clean(c, source, 1, device)
    configure_numeric(0)
    model, initial = make_student1(c, source, device)
    require(state_sha(initial) == state_sha(original) == gate["checks"][0]["initial_state_sha256"],
            "not the certified common StageA1 initialization")
    named = [(name, v) for name, v in model.named_parameters() if v.requires_grad]
    require(sum(v.numel() for _, v in named) == 8287497
            and sum(v.numel() for v in model.adapter.parameters()) == 395264, "B parameter scope changed")
    scope = [dict(name=name, shape=list(v.shape), numel=v.numel(),
                  lr=c["adapter_lr"] if name.startswith("adapter.") else
                  c["head_lr"] if name.startswith("core.c2y_model.") else c["native_lr"]) for name, v in named]
    scope_sha = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
    adapter_initial_sha = state_sha(model.adapter.state_dict())
    json_new(directory / "initialization_and_scope.json", dict(stagea_seed=1, finetune_seed=0, arm=arm,
        initial_checkpoint_sha256=source["checkpoint_sha256"], initial_state_sha256=state_sha(initial),
        adapter_initial_sha256=adapter_initial_sha, scope=scope, scope_sha256=scope_sha))
    optimizer = torch.optim.Adam([
        dict(params=[v for name, v in named if name.startswith("core.") and not name.startswith("core.c2y_model.")],
             lr=c["native_lr"], name="original_native_context_probability"),
        dict(params=[v for name, v in named if name.startswith("core.c2y_model.")], lr=c["head_lr"], name="original_c2y"),
        dict(params=list(model.adapter.parameters()), lr=c["adapter_lr"], name="residual_adapter_and_LayerNorm")],
        betas=tuple(c["betas"]), eps=c["eps"], weight_decay=c["weight_decay"])
    dataset = TrainViews(rows, labels, legal, targets, c, 0)
    tensors = tuple(torch.from_numpy(cache[k]).to(device) for k in ("primary", "flipped"))
    attr = {k: torch.from_numpy(v).to(device) for k, v in attribute.items()}
    exposures, flips_seen = np.zeros(4796, np.int64), np.zeros(4796, np.int64)
    eligible_counts = np.zeros((4796, 112), np.int32)
    curves, receipts, routes, probes = [], [], [], []
    total = L_total = active = 0
    route_active_checked = False
    original_dir = ROOT / p["pins"]["dino_source"]
    historical = read_json(original_dir / "B/training_audit.json")
    files = [original_dir / "B/batch_receipts.csv"]
    if arm == "D":
        files.append(out / "B/batch_receipts.csv")
    import contextlib
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    with contextlib.ExitStack() as stack:
        readers = [csv.DictReader(stack.enter_context(path.open(newline="", encoding="utf-8"))) for path in files]
        stream = stack.enter_context((directory / "batch_receipts.csv").open("x", newline="", encoding="utf-8"))
        writer = None
        for epoch in range(1, 21):
            t0 = time.perf_counter()
            sums = Counter()
            seen = np.zeros(4796, np.int64)
            digest = hashlib.sha256()
            first_pixels = None
            L_epoch = batches = 0
            for step, batch in enumerate(training_loader(dataset, schedule[epoch - 1], epoch, c), 1):
                indices, seeds = batch["index"].numpy(), batch["view_seeds"].numpy()
                n = len(indices)
                np.testing.assert_array_equal(indices, schedule[epoch - 1][(step - 1) * 64:(step - 1) * 64 + n])
                digest.update(indices.tobytes())
                digest.update(seeds.tobytes())
                pixels = dict(primary=tensor_sha(batch["primary"]), secondary=tensor_sha(batch["secondary"]))
                if first_pixels is None:
                    first_pixels = pixels
                before_rng = rng_sha(device)
                optimizer.zero_grad(set_to_none=True)
                values = forward_loss(arm, c, model, teacher, batch, tensors, attr, device)
                outputs, bundle = values["outputs"], values["bundle"]
                if epoch == 1 and step == 1:
                    with torch.no_grad():
                        tp, tz, tl = values["teacher"]
                        torch.testing.assert_close(outputs["p"], tp, atol=c["replay_p_atol"], rtol=0)
                        torch.testing.assert_close(outputs["z"], tz, atol=1e-5, rtol=1e-5)
                        torch.testing.assert_close(outputs["logits"], tl,
                            atol=c["replay_logits_atol"], rtol=c["replay_logits_rtol"])
                        check_original_path(teacher, values["images"], (tp, tz, tl), c)
                if step == 1 or bool(bundle["mask"].any()) and not route_active_checked:
                    route = derivative_and_route_gate(model, outputs, values["y"], bundle, named)
                    routes.append(dict(epoch=epoch, hypothetical_C3T_only_for_B=arm == "B", **route))
                    route_active_checked = route_active_checked or bool(bundle["mask"].any())
                if step == 1:
                    probes.append(dict(epoch=epoch, **magnitude_probe(
                        arm, values["base"], values["extra"], outputs, values["legal"], named, .1 if arm == "D" else 0)))
                diagnostic = diagnostics(outputs, bundle, n)
                mask = bundle["mask"].detach().cpu().numpy()
                require(not mask[~batch["L"].numpy()].any(), "non-L C3T mask")
                eligible_counts[indices] += mask.astype(np.int32)
                active += int(bool(mask.any()))
                values["loss"].backward()
                groups = gradient_norms(named)
                assert_frozen(model)
                assert_frozen_modes(teacher, teacher=True)
                optimizer.step()
                require(all(torch.isfinite(v).all() for _, v in named), "nonfinite Adam parameter")
                total += 1
                batches += 1
                L_epoch += int(batch["L"].sum())
                L_total += int(batch["L"].sum())
                seen[indices] += 1
                exposures[indices] += 1
                flips_seen[indices] += values["flips"].numpy().astype(np.int64)
                scalars = dict(**values["terms"], loss=float(values["loss"].detach()),
                    auxiliary_loss=float(values["extra"].detach()), C3T_potential_loss=float(values["potential"].detach()))
                for key, value in scalars.items():
                    sums[key] += value * n
                record = dict(arm=arm, epoch=epoch, step=step, global_step=total, images=n,
                    L_images=int(batch["L"].sum()), flipped_secondary_images=int(values["flips"].sum()),
                    indices_sha256=array_sha(indices), view_seeds_sha256=array_sha(seeds),
                    primary_pixels_sha256=pixels["primary"], secondary_pixels_sha256=pixels["secondary"],
                    flip_mask_sha256=tensor_sha(values["flips"]),
                    DINO_actual_two_view_features_sha256=tensor_sha(values["hD"]),
                    rng_before_sha256=before_rng, rng_after_sha256=rng_sha(device),
                    **scalars, **{k + "_gradient": v for k, v in groups.items()}, **diagnostic)
                for reader in readers:
                    expected = next(reader, None)
                    require(expected is not None and all(str(record[k]) == expected[k] for k in MATCH_FIELDS),
                            "B/D or historical FT0 data/views/features/RNG do not match")
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
                del values, outputs, bundle
            require(batches == 75 and total == epoch * 75 and L_epoch == 600 and np.all(seen == 1),
                    "original F0 epoch exposure/update budget changed")
            receipt = dict(epoch=epoch, sample_and_seed_sha256=digest.hexdigest(),
                first_batch_tensor_sha256=first_pixels, physical_images=4796, view_images=9592,
                concept_L_images=600, primary_BCE_images=600, secondary_BCE_images=0, optimizer_steps=75, classes_seen=200)
            require(receipt == historical["data_receipts"][epoch - 1], "not the authenticated FT0 input stream")
            receipts.append(receipt)
            verify_state(model.core, original, frozen_only=True)
            verify_state(teacher, original)
            torch.cuda.synchronize(device)
            curves.append(dict(epoch=epoch, optimizer_updates=total, **{k: v / 4796 for k, v in sums.items()},
                               seconds=time.perf_counter() - t0))
            stream.flush()
            print("STAGEA1_FT0", arm, epoch, "/20 updates", total, "VAL unopened", flush=True)
        require(all(next(reader, None) is None for reader in readers), "reference contains extra input batches")
    require(total == 1500 and L_total == 12000 and np.all(exposures == 20)
            and not eligible_counts[~legal].any(), "final F0 permission/budget mismatch")
    require(set(int(optimizer.state[v]["step"].item()) for _, v in named) == {1500},
            "Adam per-parameter update budget changed")
    require(arm != "D" or active > 0 and route_active_checked
            and any(r["unscaled_C3T_group_norms"]["context"] > 0 for r in routes),
            "D had no verified effective C3T supervision")
    checkpoint = directory / "model_epoch20.pt"
    torch_new(checkpoint, dict(state_dict={k: v.detach().cpu().clone() for k, v in model.core.state_dict().items()},
        adapter_state_dict={k: v.detach().cpu().clone() for k, v in model.adapter.state_dict().items()},
        protocol=PROTOCOL, arm=arm, stagea_seed=1, finetune_seed=0, epoch=20, global_step=1500,
        initial_checkpoint_sha256=source["checkpoint_sha256"], input_identity=meta,
        adapter_config=c["adapter"], fusion_interface=c["fusion_interface"],
        training_source_sha256=read_json(out / "RUN.json")["source_sha256"]))
    csv_new(directory / "epoch_curves.csv", curves)
    json_new(directory / "q_derivative_and_gradient_routes.json", dict(probes=routes))
    json_new(directory / "auxiliary_gradient_magnitudes.json", dict(probes=probes))
    npz_new(directory / "TRAIN_exposure_counts.npz", image_ids=np.asarray([r["image_id"] for r in rows]),
        counts=exposures, secondary_flip_counts=flips_seen, concept_L=legal, C3T_potential_counts=eligible_counts)
    audit = dict(status="COMPLETE", protocol=PROTOCOL, arm=arm, stagea_seed=1, finetune_seed=0, epoch=20,
        optimizer_updates=1500, initial_checkpoint_sha256=source["checkpoint_sha256"],
        initial_state_sha256=state_sha(original), scope_sha256=scope_sha, adapter_initial_sha256=adapter_initial_sha,
        trainable_count=8287497, adapter_trainable_count=395264, input_identity=meta, data_receipts=receipts,
        checkpoint_sha256=sha(checkpoint), batch_receipts_sha256=sha(directory / "batch_receipts.csv"),
        physical_image_exposures=int(exposures.sum()), legal_L_BCE_exposures=L_total,
        TRAIN_U_concept_GT_used=0, all_BN_eval=True, frozen_backbone_fc_BN_unchanged=True,
        frozen_StageA1_teacher_unchanged=True, VAL_opened=False, TEST_opened=False,
        seconds=time.perf_counter() - started, peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))
    json_new(directory / "training_audit.json", audit)
    del model, teacher, optimizer, named, tensors
    torch.cuda.empty_cache()


def finish(out, source, meta):
    audits = [completed(out, arm, source, meta) for arm in ("B", "D")]
    if any(a is None for a in audits):
        return False
    for key in ("initial_state_sha256", "scope_sha256", "adapter_initial_sha256", "trainable_count",
                "input_identity", "data_receipts", "physical_image_exposures", "legal_L_BCE_exposures"):
        require(audits[0][key] == audits[1][key], "paired B/D protocol differs: " + key)
    stable_json(out / "ALL_TRAINING_COMPLETE.json", dict(status="COMPLETE", protocol=PROTOCOL,
        stagea_seed=1, finetune_seed=0, checkpoint_sha256={a["arm"]: a["checkpoint_sha256"] for a in audits},
        training_audit_sha256={a["arm"]: sha(out / a["arm"] / "training_audit.json") for a in audits},
        initial_checkpoint_sha256=source["checkpoint_sha256"], VAL_opened=False, TEST_opened=False))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "check", "train"), default="preflight")
    parser.add_argument("--arm", choices=("all", "B", "D"), default="all")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    p, c, out = settings()
    guard = Guard(p, c, out)
    try:
        initialize(p, c, out, guard)
        source = source1(p, out)
        rows, labels, legal, targets, _ = train_inputs(p, c, out, guard)
        cache, schedule, attribute, meta = inputs(p, c, out, rows, labels, legal, targets, source)
        if args.stage == "preflight":
            print("B_D_STAGEA1_METADATA_READY no model/CUDA calls; VAL/TEST unopened", flush=True)
        else:
            device = owner_device(args.device, 0)
            from rced.method import environment
            require(environment(device) == meta["expected_environment"],
                    "backend differs from the authenticated original B environment")
            if args.stage == "check":
                technical(p, c, out, source, rows, labels, legal, targets, cache, schedule, attribute, meta, device)
            else:
                for arm in (("B", "D") if args.arm == "all" else (args.arm,)):
                    train_arm(arm, p, c, out, source, rows, labels, legal, targets,
                              cache, schedule, attribute, meta, device)
                initialize(p, c, out, guard)
                print("ALL_TRAINING_COMPLETE" if finish(out, source, meta) else "ONE_ARM_COMPLETE", out, flush=True)
        guard.clean()
    except BaseException as error:
        fail(out, "finetune", error)
        raise


if __name__ == "__main__":
    main()
