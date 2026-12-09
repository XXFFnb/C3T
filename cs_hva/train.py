"""Owner-run CS-HVA training: C -> B -> A, fixed20epochs/1500updates per arm."""
import sys
sys.dont_write_bytecode = True

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import time
import traceback

from .method import (
    ROOT, PACKAGE, PROTOCOL, PREFIXES, require, sha, read_json, json_new, csv_new, npz_new,
    configure_paths, load_protocol, sources, training_sources, snapshot, AccessGuard, rng_digest,
    native_outputs, select_hard_slots, random_slot_mask, auxiliary_branch, gradient_probes)

SHARED = ("epoch", "step", "global_step", "images", "indices_sha256", "view_seeds_sha256",
          "primary_pixels_sha256", "secondary_pixels_sha256", "permission_sha256", "labels_sha256",
          "rng_before", "rng_after", "native_lr", "head_lr")


def mild_dataset(rows, labels, permission, concepts, config):
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    from concept_consistent_reweight.data import TrainViews

    class MildViews(TrainViews):
        def __init__(self):
            super().__init__(rows, labels, permission, concepts, config, 0)
            augmentation = config["secondary_augmentation"]
            # Inherited __getitem__, primary crop/normalization and stateless seeded_view are unchanged.
            self.secondary = transforms.Compose([
                transforms.RandomHorizontalFlip(p=augmentation["flip_p"]),
                transforms.RandomAffine(degrees=augmentation["affine_degrees"],
                    translate=tuple(augmentation["affine_translate"]), scale=tuple(augmentation["affine_scale"]),
                    interpolation=InterpolationMode.BILINEAR, fill=tuple(augmentation["affine_fill"]))
            ] + list(self.primary.transforms))
    return MildViews()


def environment(device):
    import numpy as np
    import torch
    import torchvision
    import PIL
    return dict(python=sys.version, torch=str(torch.__version__), torchvision=torchvision.__version__,
        numpy=np.__version__, Pillow=PIL.__version__, CUDA=torch.version.cuda,
        GPU=torch.cuda.get_device_name(device), device=str(device), CPU_threads=torch.get_num_threads(),
        cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
        AMP=False, gradient_clipping=False)


def prepare(output, config, source, guard):
    import numpy as np
    from concept_consistent_reweight.data import load_train
    current = sources()
    marker = output / "PREPARED.json"
    if marker.is_file():
        before = read_json(marker)
        require(before["status"] == "PREPARED"
                and before["training_source_sha256"] == training_sources(current), "training source/config changed")
        require(read_json(output / "resolved_protocol.json") == config, "frozen run protocol changed")
    else:
        require(all(p.name == ".cache" for p in output.iterdir()), "incomplete run; use a new --run-tag")
        require((ROOT / config["historical_F0"]["checkpoint"]).is_file(), "authentic historical F0 is unavailable")
        snapshot(output, current)
        json_new(output / "resolved_protocol.json", config)
    rows, labels, permission, concepts, names = load_train(config, source, 0, guard)
    require(np.isnan(concepts[~permission]).all(), "TRAIN-U concepts escaped original F0 permissions")
    if marker.is_file():
        require(sha(output / "schedule_plan.npz") == before["schedule_sha256"]
                and sha(output / "train_manifest.csv") == before["manifest_sha256"], "frozen plan/identities changed")
        with np.load(output / "schedule_plan.npz", allow_pickle=False) as archive:
            schedule = archive["schedule"]
            np.testing.assert_array_equal(labels, archive["labels"])
            np.testing.assert_array_equal(permission, archive["concept_L"])
    else:
        generator = np.random.RandomState(config["schedule_seed_offset"])
        schedule = np.stack([generator.permutation(len(labels)) for _ in range(20)]).astype(np.int64)
        npz_new(output / "schedule_plan.npz", schedule=schedule, labels=labels, concept_L=permission)
        csv_new(output / "train_manifest.csv", (
            dict(global_index=i, image_id=r["image_id"], class_id=r["label"], physical_key=r["physical_key"],
                 image_sha256=r["image_sha256"], concept_L=r["concept_L"]) for i, r in enumerate(rows)))
        before = dict(status="PREPARED", protocol=PROTOCOL, source_sha256=current,
            training_source_sha256=training_sources(current), schedule_sha256=sha(output / "schedule_plan.npz"),
            manifest_sha256=sha(output / "train_manifest.csv"), train_sha256=config["train_sha256"],
            C0_sha256=source["checkpoint_sha256"], legal_concept_L=600, TRAIN_U_concept_GT_extracted=0,
            VAL_opened=False, TEST_opened=False, label_permission_source=source["provenance"])
        json_new(marker, before)
    require(schedule.shape == (20, 4796)
            and all(np.array_equal(np.sort(order), np.arange(4796)) for order in schedule), "invalid original F0 schedule")
    return rows, labels, permission, concepts, names, schedule, before


def completed_arm(output, arm, prepared):
    directory = output / arm
    audit_file = directory / "training_audit.json"
    require(audit_file.is_file(), "missing COMPLETE arm " + arm)
    audit = read_json(audit_file)
    require(audit["status"] == "COMPLETE" and audit["arm"] == arm and audit["optimizer_steps"] == 1500
            and audit["epochs"] == 20 and audit["schedule_sha256"] == prepared["schedule_sha256"]
            and audit["training_source_sha256"] == prepared["training_source_sha256"], "invalid arm completion")
    require(sha(directory / "model_epoch20.pt") == audit["checkpoint_sha256"]
            and sha(directory / "batch_receipts.csv") == audit["batch_receipts_sha256"], "arm artifact changed")
    for name, digest in audit["selection_trace_sha256"].items():
        require(sha(output / name) == digest, "shared selection trace changed")
    return audit


def c_reference(output, prepared):
    audit = completed_arm(output, "C", prepared)
    with (output / "C/batch_receipts.csv").open(newline="", encoding="utf-8") as stream:
        receipts = list(csv.DictReader(stream))
    require(len(receipts) == 1500, "C reference does not have1500data receipts")
    return audit, receipts


def train_arm(arm, output, config, source, guard, teacher, original, rows, labels, permission, concepts,
              names, schedule, prepared, device):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.audit import array_sha, tensor_sha, state_sha, verify_state, torch_new
    from concept_consistent_reweight.data import training_loader, view_seed
    from concept_consistent_reweight.native import (
        restore_clean, configure_student, assert_frozen_modes, base_objective, group_gradient_norms, check_original_path)

    reference, reference_receipts = c_reference(output, prepared) if arm != "C" else (None, None)
    directory = output / arm
    directory.mkdir(exist_ok=False)  # No mid-epoch resume, overwrite, extra epochs or checkpoint continuation.
    configure_numeric(0)
    model, restored = restore_clean(config, source, 0, device)
    initial = state_sha(restored)
    require(initial == state_sha(original), "student did not start from identical clean C0")
    del restored
    named = configure_student(model)
    scope = [dict(name=name, shape=list(p.shape), numel=p.numel(),
        lr=config["head_lr"] if name.startswith("c2y_model.") else config["native_lr"]) for name, p in named]
    scope_sha = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
    history = read_json(ROOT / config["historical_F0"]["training_audit"])
    require(initial == history["initial_state_sha256"] and scope_sha == history["scope_sha256"]
            and sum(p.numel() for _, p in named) == history["trainable_count"] == 7892233
            and history["actual_weight2_exposures"] == 0, "initialization/scope is not ordinary F0")
    if reference:
        require(reference["initial_state_sha256"] == initial and reference["scope_sha256"] == scope_sha
                and reference["environment"] == environment(device), "arm environment/initialization differs from C")
    optimizer = torch.optim.Adam([
        dict(params=[p for name, p in named if not name.startswith("c2y_model.")],
             lr=config["native_lr"], name="native_context_probability"),
        dict(params=[p for name, p in named if name.startswith("c2y_model.")],
             lr=config["head_lr"], name="original_c2y")],
        betas=tuple(config["betas"]), eps=config["eps"], weight_decay=config["weight_decay"])
    dataset = mild_dataset(rows, labels, permission, concepts, config)
    json_new(directory / "initialization_and_scope.json", dict(arm=arm, strict=True,
        C0_checkpoint=source["checkpoint"], C0_sha256=source["checkpoint_sha256"], initial_state_sha256=initial,
        scope_sha256=scope_sha, trainable_scope=scope, historical_F0_loaded=False, all_modules_eval=True,
        inherited_F0_loss=True, only_allowed_additions="common mild secondary geometry plus .25 auxiliary native CE"))
    exposures = np.zeros(4796, np.int64)
    curves, class_rows, probes, receipts, traces = [], [], [], [], {}
    minimum_groups = {prefix[:-1]: float("inf") for prefix in PREFIXES}
    steps = 0
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    with (directory / "batch_receipts.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = None
        for epoch in range(1, 21):
            require(sha(output / "schedule_plan.npz") == prepared["schedule_sha256"]
                    and training_sources(sources()) == prepared["training_source_sha256"], "frozen inputs changed")
            assert_frozen_modes(model)
            assert_frozen_modes(teacher, teacher=True)
            seen, stats = np.zeros(4796, np.int64), np.zeros((4796, 9), np.int64)
            stable_epoch = np.zeros((4796, 112), bool)
            chosen_epoch = np.zeros_like(stable_epoch)
            rival_epoch = np.zeros(4796, np.uint16)
            if reference:
                trace_name = "C/selection_epoch" + str(epoch).zfill(2) + ".npz"
                require(sha(output / trace_name) == reference["selection_trace_sha256"][trace_name], "C choice trace changed")
                with np.load(output / trace_name, allow_pickle=False) as archive:
                    stable_reference, chosen_reference = archive["stable"], archive["selected"]
                    count_reference = archive["count"]
                require(stable_reference.shape == chosen_reference.shape == (4796, 112)
                        and stable_reference.dtype == chosen_reference.dtype == np.dtype("bool")
                        and np.array_equal(chosen_reference.sum(1), count_reference)
                        and not (chosen_reference & ~stable_reference).any(), "invalid shared C pool/budget")
            losses, legal_seen, batches, sample_seed_digest = Counter(), 0, 0, hashlib.sha256()
            epoch_started = time.perf_counter()
            loader = training_loader(dataset, schedule[epoch - 1], epoch, config)
            for step, batch in enumerate(loader, 1):
                indices = batch["index"].numpy()
                n = len(indices)
                np.testing.assert_array_equal(indices, schedule[epoch - 1][(step - 1) * 64:(step - 1) * 64 + n])
                seeds = batch["view_seeds"].numpy()
                np.testing.assert_array_equal(seeds, np.asarray([
                    [view_seed(0, epoch, int(i), v, config) for v in (0, 1)] for i in indices], dtype=np.int64))
                np.testing.assert_array_equal(batch["y"].numpy(), labels[indices])
                np.testing.assert_array_equal(batch["L"].numpy(), permission[indices])
                sample_seed_digest.update(indices.tobytes())
                sample_seed_digest.update(seeds.tobytes())
                match = dict(epoch=epoch, step=step, global_step=steps + 1, images=n,
                    indices_sha256=array_sha(indices), view_seeds_sha256=array_sha(seeds),
                    primary_pixels_sha256=tensor_sha(batch["primary"]),
                    secondary_pixels_sha256=tensor_sha(batch["secondary"]),
                    permission_sha256=tensor_sha(batch["L"]), labels_sha256=tensor_sha(batch["y"]),
                    rng_before=rng_digest(device), native_lr=optimizer.param_groups[0]["lr"], head_lr=optimizer.param_groups[1]["lr"])
                if step == 1:
                    require(match["primary_pixels_sha256"] == history["data_receipts"][epoch - 1]["first_batch_tensor_sha256"]["primary"],
                            "primary pixels differ from authenticated F0")
                expected = reference_receipts[steps] if reference_receipts else None
                if expected:
                    require(all(str(v) == expected[k] for k, v in match.items()), "different images/views/RNG/order before update")
                images = torch.cat([batch["primary"], batch["secondary"]]).to(device)
                y, legal, target = batch["y"].to(device), batch["L"].to(device), batch["c"].to(device)
                require(torch.isnan(target[~legal]).all(), "U concept targets entered training")
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    teacher_values = native_outputs(teacher, images)
                values = native_outputs(model, images)
                require(all(torch.isfinite(t).all() for t in values.values())
                        and all(t.requires_grad for t in values.values()), "nonfinite/detached native graph")
                if steps == 0:
                    with torch.no_grad():
                        path_error = check_original_path(model, images, (values["p"], values["z"], values["logits"]), config)
                        check_original_path(teacher, images, (teacher_values["p"], teacher_values["z"], teacher_values["logits"]), config)
                live = select_hard_slots(model, values, y, config)
                if arm == "C":
                    pool, count = live["stable"], live["count"]
                else:
                    pool = torch.as_tensor(stable_reference[indices], device=device)
                    count = torch.as_tensor(count_reference[indices], device=device, dtype=torch.long)
                mask_b = random_slot_mask(pool, count, indices, epoch, config, device) if arm == "B" else None
                auxiliary_logits, actual_mask, active = auxiliary_branch(model, values, y, arm, live, config, mask_b)
                if arm in {"B", "C"}:
                    require(torch.equal(actual_mask.sum(1), count) and not (actual_mask & ~pool).any(),
                            "B/C actual pools or per-image counts differ")
                base, terms, _ = base_objective(values["p"], values["logits"], teacher_values["logits"], y,
                    target, legal, torch.ones(n, device=device), config)  # Exact ordinary F0, no reweighting.
                auxiliary_ce = F.cross_entropy(auxiliary_logits, y)
                total = base + config["auxiliary_weight"] * auxiliary_ce
                require(torch.isfinite(total), "nonfinite total loss")
                if step == 1:
                    probes.append(dict(epoch=epoch, auxiliary_CE_coefficient_in_total=config["auxiliary_weight"], **gradient_probes(
                        model, values, auxiliary_ce, y, target, legal, named, arm, active)))
                # The probes above cannot contaminate retained main-backward receipts.
                values["p"].retain_grad()
                values["z"].retain_grad()
                total.backward()
                require(all(p.grad is not None for _, p in named), "a native parameter has no total gradient")
                norms = group_gradient_norms(named, [p.grad for _, p in named])
                require(all(v > 0 for v in norms.values()) and values["p"].grad is not None
                        and values["z"].grad is not None and torch.isfinite(values["p"].grad).all()
                        and torch.isfinite(values["z"].grad).all(), "nonfinite/missing total gradient")
                require(all(p.grad is None for p in model.parameters() if not p.requires_grad), "frozen parameter received gradients")
                assert_frozen_modes(model)
                assert_frozen_modes(teacher, teacher=True)
                optimizer.step()
                require(all(torch.isfinite(p).all() for _, p in named), "nonfinite Adam parameter")
                match["rng_after"] = rng_digest(device)
                if expected:
                    require(all(str(match[k]) == expected[k] for k in SHARED), "RNG streams diverged after optimizer update")
                receipts.append({k: str(match[k]) for k in SHARED})
                own_stable, own_eligible = live["stable"].sum(1), live["eligible"].sum(1)
                own_count = live["count"]
                unstable_selected = (actual_mask & ~live["stable"]).sum(1)
                selected_negative = (actual_mask & (live["contribution"] < 0)).sum(1)
                stats[indices] = np.stack([own_stable.cpu().numpy(), own_eligible.cpu().numpy(),
                    pool.sum(1).cpu().numpy(), count.cpu().numpy(), actual_mask.sum(1).cpu().numpy(),
                    active.cpu().numpy(), own_count.cpu().numpy(), unstable_selected.cpu().numpy(),
                    selected_negative.cpu().numpy()], 1)
                stable_epoch[indices] = pool.cpu().numpy()
                chosen_epoch[indices] = actual_mask.cpu().numpy()
                rival_epoch[indices] = live["rival"].cpu().numpy().astype(np.uint16)
                seen[indices] += 1
                exposures[indices] += 1
                legal_seen += int(legal.sum())
                steps += 1
                batches += 1
                for key, value in norms.items():
                    minimum_groups[key] = min(minimum_groups[key], value)
                with torch.no_grad():
                    probability = values["logits"][:n].softmax(1)
                    selected_d = live["contribution"][actual_mask]
                    selected_p_difference = (values["p"][:n] - values["p"][n:]).abs()[actual_mask]
                    fixed_rival = live["rival"]
                    positions = torch.arange(n, device=device)
                    auxiliary_margin_change = (auxiliary_logits[positions, y] - auxiliary_logits[positions, fixed_rival]) - (
                        values["logits"][positions, y] - values["logits"][positions, fixed_rival])
                    batch_scalars = dict(task_CE=terms["CE"], TeacherKL=terms["TeacherKL"],
                        primary_L_concept_BCE=terms["ConceptBCE_L"], auxiliary_CE=float(auxiliary_ce),
                        total_loss=float(total), online_primary_task_accuracy=float((values["logits"][:n].argmax(1) == y).float().mean()),
                        online_primary_true_probability=float(probability[torch.arange(n, device=device), y].mean()))
                for key, value in batch_scalars.items():
                    losses[key] += float(value) * n
                record = dict(arm=arm, **match, legal_L_images=int(legal.sum()), primary_BCE_images=int(legal.sum()),
                    secondary_BCE_images=0, reference_stable_slots=int(pool.sum()), reference_C_selected_slots=int(count.sum()),
                    actual_interpolated_slots=int(actual_mask.sum()), interpolation_images=int(active.sum()),
                    secondary_control_images=n if arm == "A" else 0, fallback_images=int((~active).sum()) if arm != "A" else 0,
                    own_stable_slots=int(own_stable.sum()), own_negative_stable_slots=int(own_eligible.sum()),
                    B_selected_unstable_in_own_model=int(unstable_selected.sum()) if arm == "B" else 0,
                    selected_d_min=float(selected_d.min()) if selected_d.numel() else None,
                    selected_d_max=float(selected_d.max()) if selected_d.numel() else None,
                    selected_native_probability_delta_max=float(selected_p_difference.max()) if selected_p_difference.numel() else None,
                    active_fixed_rival_margin_change_mean=float(auxiliary_margin_change[active].mean()) if bool(active.any()) else None,
                    **batch_scalars, context_gradient=norms["concept_context_generators"],
                    probability_gradient=norms["concept_prob_generators"], head_gradient=norms["c2y_model"])
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
                if step % 10 == 0 or step == len(loader):
                    stream.flush()
                    print(f"{arm} epoch={epoch}/20 step={step}/75 total={steps}/1500 auxCE={float(auxiliary_ce):.6f}; VAL unopened", flush=True)
                del images, teacher_values, values, auxiliary_logits, total, base, auxiliary_ce
            require(batches == 75 and steps == epoch * 75 and np.all(seen == 1) and legal_seen == 600
                    and np.all(exposures == epoch), "F0 sample/step budget mismatch")
            require(sample_seed_digest.hexdigest() == history["data_receipts"][epoch - 1]["sample_and_seed_sha256"],
                    "sample/view seed sequence differs from F0")
            if arm in {"B", "C"}:
                require(np.array_equal(stats[:, 3], stats[:, 4]), "B/C auxiliary slot count mismatch")
            if arm == "C":
                name = "C/selection_epoch" + str(epoch).zfill(2) + ".npz"
                npz_new(output / name, stable=stable_epoch, selected=chosen_epoch,
                    count=chosen_epoch.sum(1).astype(np.uint8), rival=rival_epoch)
            elif arm == "B":
                name = "B/random_epoch" + str(epoch).zfill(2) + ".npz"
                npz_new(output / name, selected=chosen_epoch)
            else:
                name = None
            if name:
                traces[name] = sha(output / name)
            for cls in range(200):
                mask = labels == cls
                part = stats[mask]
                class_rows.append(dict(arm=arm, epoch=epoch, class_id=cls, class_name=names[cls], TRAIN_images=int(mask.sum()),
                    own_stable_slots=int(part[:, 0].sum()), own_negative_stable_slots=int(part[:, 1].sum()),
                    reference_C_stable_slots=int(part[:, 2].sum()), reference_C_selected_slots=int(part[:, 3].sum()),
                    actual_interpolated_slots=int(part[:, 4].sum()), interpolation_images=int(part[:, 5].sum()),
                    own_hard_candidate_images=int((part[:, 6] > 0).sum()),
                    reference_C_candidate_images=int((part[:, 3] > 0).sum()),
                    reference_C_candidate_fraction=float((part[:, 3] > 0).mean()),
                    B_selected_unstable_in_own_model=int(part[:, 7].sum()) if arm == "B" else 0,
                    actual_negative_contribution_slots=int(part[:, 8].sum())))
            verify_state(model, original, frozen_only=True)
            verify_state(teacher, original)
            curve = dict(arm=arm, epoch=epoch, optimizer_steps=steps, physical_images=4796, augmented_views=9592,
                legal_primary_BCE_images=600, auxiliary_images=4796,
                interpolation_images=int(stats[:, 5].sum()), interpolation_coverage=float(stats[:, 5].mean()),
                reference_C_candidate_fraction=float((stats[:, 3] > 0).mean()),
                fallback_images=int((stats[:, 5] == 0).sum()) if arm != "A" else 0,
                seconds=time.perf_counter() - epoch_started, **{k: v / 4796 for k, v in losses.items()})
            curves.append(curve)
            print(f"{arm} EPOCH_COMPLETE {epoch}/20; frozen state and Teacher unchanged", flush=True)
    require(steps == 1500 and np.all(exposures == 20), "incorrect final1500update budget")
    adam_steps = [int(optimizer.state[p]["step"].item()) for _, p in named]
    require(len(optimizer.state) == len(named) and set(adam_steps) == {1500}, "Adam per-parameter update mismatch")
    verify_state(model, original, frozen_only=True)
    verify_state(teacher, original)
    changed = {prefix: sum(not torch.equal(value.detach().cpu(), original[name])
               for name, value in model.state_dict().items() if name.startswith(prefix)) for prefix in PREFIXES}
    require(all(value > 0 for value in changed.values()), "a native trainable group never updated")
    if reference:
        require(all(sha(output / name) == digest for name, digest in reference["selection_trace_sha256"].items()),
                "C trace modified during paired control")
    checkpoint = directory / "model_epoch20.pt"
    torch_new(checkpoint, dict(state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        protocol=PROTOCOL, arm=arm, seed=0, epoch=20, global_step=1500,
        initial_checkpoint_sha256=source["checkpoint_sha256"], schedule_sha256=prepared["schedule_sha256"],
        training_source_sha256=prepared["training_source_sha256"], scope_sha256=scope_sha,
        C_selection_trace_sha256=reference["selection_trace_sha256"] if reference else traces))
    csv_new(directory / "epoch_curves.csv", curves)
    csv_new(directory / "TRAIN_200_class_slot_coverage.csv", class_rows)
    npz_new(directory / "image_exposure_counts.npz", counts=exposures, labels=labels, concept_L=permission)
    audit = dict(status="COMPLETE", arm=arm, seed=0, epochs=20, optimizer_steps=steps,
        initial_state_sha256=initial, scope_sha256=scope_sha, trainable_parameters=7892233,
        schedule_sha256=prepared["schedule_sha256"], training_source_sha256=prepared["training_source_sha256"],
        physical_image_exposures=int(exposures.sum()), augmented_view_exposures=int(exposures.sum()) * 2,
        auxiliary_image_exposures=int(exposures.sum()), primary_L_BCE_exposures=12000, secondary_BCE_exposures=0,
        selection_trace_sha256=traces, C_reference_trace_sha256=reference["selection_trace_sha256"] if reference else traces,
        C_reference_receipts_sha256=reference["batch_receipts_sha256"] if reference else None,
        B_pool_definition="same online-C stable pool; B own stability is reported separately" if arm == "B" else None,
        Adam_min_steps=min(adam_steps), Adam_max_steps=max(adam_steps), minimum_total_gradient_norms=minimum_groups,
        changed_native_state_tensors=changed,
        auxiliary_gradient_probes=probes, original_native_path_max_logit_error=path_error,
        teacher_bitwise_unchanged=True, frozen_parameters_and_BN_bitwise_unchanged=True,
        historical_F0_loaded_for_training=False, TRAIN_U_concept_GT_used=0, VAL_opened=False, TEST_opened=False,
        training_seconds=time.perf_counter() - started, peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        checkpoint_sha256=sha(checkpoint), batch_receipts_sha256=sha(directory / "batch_receipts.csv"),
        environment=environment(device))
    json_new(directory / "training_audit.json", audit)
    guard.clean()
    del optimizer, model, named
    torch.cuda.empty_cache()
    return audit


def training_gate(output, config, prepared):
    import numpy as np
    audits = {arm: completed_arm(output, arm, prepared) for arm in config["arms"]}
    equal = ("initial_state_sha256", "scope_sha256", "schedule_sha256", "epochs", "optimizer_steps",
             "physical_image_exposures", "augmented_view_exposures", "auxiliary_image_exposures",
             "primary_L_BCE_exposures", "training_source_sha256", "environment")
    require(all(all(audits[arm][key] == audits["C"][key] for key in equal) for arm in config["arms"]),
            "paired training budgets/environments differ")
    for arm in ("A", "B"):
        require(audits[arm]["C_reference_trace_sha256"] == audits["C"]["selection_trace_sha256"]
                and audits[arm]["C_reference_receipts_sha256"] == audits["C"]["batch_receipts_sha256"],
                "control was paired to a different C trajectory")
    for epoch in range(1, 21):
        with np.load(output / ("C/selection_epoch" + str(epoch).zfill(2) + ".npz"), allow_pickle=False) as c_trace:
            stable, counts = c_trace["stable"], c_trace["count"]
        with np.load(output / ("B/random_epoch" + str(epoch).zfill(2) + ".npz"), allow_pickle=False) as b_trace:
            selected = b_trace["selected"]
        require(selected.shape == stable.shape == (4796, 112) and not (selected & ~stable).any()
                and np.array_equal(selected.sum(1), counts), "B/C per-image pool or budget mismatch in saved traces")
    c_receipts = None
    for arm in config["arms"]:
        with (output / arm / "batch_receipts.csv").open(newline="", encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        require(len(records) == 1500, "incomplete batch receipts")
        if c_receipts is None:
            c_receipts = records
        else:
            require(all(all(x[k] == y[k] for k in SHARED) for x, y in zip(c_receipts, records)),
                    "actual image/RNG/step receipts differ across arms")
    with (output / "C/batch_receipts.csv").open(newline="", encoding="utf-8") as stream:
        c = list(csv.DictReader(stream))
    with (output / "B/batch_receipts.csv").open(newline="", encoding="utf-8") as stream:
        b = list(csv.DictReader(stream))
    require(all(x["reference_stable_slots"] == y["reference_stable_slots"]
                and x["reference_C_selected_slots"] == y["actual_interpolated_slots"]
                and x["interpolation_images"] == y["interpolation_images"] for x, y in zip(c, b)),
            "B/C actual auxiliary budgets mismatch")
    return dict(status="ALL_THREE_COMPLETE_FIXED_EPOCH20", arms=audits, steps_per_arm=1500,
        training_source_sha256=prepared["training_source_sha256"], schedule_sha256=prepared["schedule_sha256"],
        paired_batches_per_arm=1500, same_actual_pixels_seeds_and_CPU_CUDA_RNG=True,
        B_C_identical_reference_pools_and_per_sample_slot_counts=True,
        VAL_used_for_training=False, TEST_opened=False)


def execute(args, output):
    import torch
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.native import restore_clean
    config, source = load_protocol()
    guard = AccessGuard(config, source, output)
    require(torch.cuda.is_available(), "CUDA required; no CPU fallback")
    device = torch.device(args.device)
    require(device.type == "cuda", "fixed training requires CUDA")
    device = torch.device("cuda", device.index if device.index is not None else 0)
    torch.cuda.set_device(device)
    configure_numeric(0)
    rows, labels, permission, concepts, names, schedule, prepared = prepare(output, config, source, guard)
    teacher, original = restore_clean(config, source, 0, device)
    requested = config["execution_order"] if args.arm == "all" else [args.arm]
    for arm in requested:
        if (output / arm / "training_audit.json").is_file():
            completed_arm(output, arm, prepared)
            print("REUSE_COMPLETE_ARM", arm, "additional_updates=0", flush=True)
            continue
        require(not (output / arm).exists(), "failed/partial arm cannot be resumed; use a new --run-tag")
        if arm != "C":
            c_reference(output, prepared)
        train_arm(arm, output, config, source, guard, teacher, original, rows, labels, permission, concepts,
                  names, schedule, prepared, device)
    guard.clean()
    if all((output / arm / "training_audit.json").is_file() for arm in config["arms"]):
        gate = training_gate(output, config, prepared)
        marker = output / "ALL_TRAINING_COMPLETE.json"
        if marker.is_file():
            require(read_json(marker) == gate, "completion marker changed")
        else:
            json_new(marker, gate)
    if args.evaluate:
        require((output / "ALL_TRAINING_COMPLETE.json").is_file(), "finish C,B,A before any VAL evaluation")
        # Import only after the complete training gate.
        from .evaluate import evaluate_run
        guard.phase = "EVALUATION_ONLY"
        evaluate_run(output, args.device, allow_val_concepts=args.allow_val_class_concepts,
                     guard=guard, runtime=(config, source, teacher, original, rows, names))
    print("OWNER_RUN_FINISHED", output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["A", "B", "C", "all"], default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--run-tag")
    parser.add_argument("--evaluate", action="store_true", help="one final evaluation only after all3arms")
    parser.add_argument("--allow-val-class-concepts", action="store_true",
                        help="owner opt-in: class-level VAL concept metrics ONLY after all training")
    args = parser.parse_args()
    require(not args.allow_val_class_concepts or args.evaluate, "concept metric permission only applies to final evaluation")
    output = configure_paths(args.run_tag)
    print("OWNER_EXECUTION_ONLY", output, flush=True)
    try:
        execute(args, output)
    except BaseException as error:
        traceback.print_exc()
        json_new(output / ("failure_" + args.arm + "_" + str(time.time_ns()) + ".json"),
                 dict(status="STOPPED", error=repr(error), traceback=traceback.format_exc(), no_auto_resume=True))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
