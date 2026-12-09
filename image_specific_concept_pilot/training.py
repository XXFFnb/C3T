"""Two fixed, paired fine-tuning arms. Called only by the owner's command."""
from collections import Counter
import csv
import hashlib
import json
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .common import ROOT, require, read_json, json_new, csv_new, npz_new, sha, PROTOCOL
from concept_consistent_reweight.audit import array_sha, tensor_sha, state_sha, verify_state, TRAINABLE_PREFIXES
from concept_consistent_reweight.data import TrainViews, training_loader, view_seed
from concept_consistent_reweight.native import (
    restore_clean, configure_student, native_forward, assert_frozen_modes,
    group_gradient_norms, check_original_path)
from concept_consistent_reweight.run import configure_numeric


def rng_digest(device):
    digest = hashlib.sha256(repr(random.getstate()).encode())
    numpy_state = np.random.get_state()
    digest.update(numpy_state[0].encode())
    digest.update(array_sha(numpy_state[1]).encode())
    digest.update(repr(numpy_state[2:]).encode())
    digest.update(tensor_sha(torch.random.get_rng_state()).encode())
    digest.update(tensor_sha(torch.cuda.get_rng_state(device)).encode())
    return digest.hexdigest()


def masked_objective(p, logits, teacher_logits, labels, targets, valid, config):
    """Exact F0 unit-weight CE and KL, replacing only primary-L BCE with valid-element BCE."""
    n = len(labels)
    ce_primary = F.cross_entropy(logits[:n], labels, reduction="none")
    ce_secondary = F.cross_entropy(logits[n:], labels, reduction="none")
    unit = torch.ones(n, device=logits.device, dtype=logits.dtype)
    ce = ((ce_primary * unit).mean() + (ce_secondary * unit).mean()) / 2
    t = config["teacher_temperature"]
    kl = F.kl_div(F.log_softmax(logits / t, dim=1), F.softmax(teacher_logits / t, dim=1),
                  reduction="batchmean") * (t * t)
    count = int(valid.sum().item())
    if count:
        selected_target = targets[valid]  # Gather first: never multiply NaN targets by a zero mask.
        require(torch.isfinite(selected_target).all() and ((selected_target == 0) | (selected_target == 1)).all(),
                "Invalid target entered masked BCE")
        bce = F.binary_cross_entropy(p[:n][valid], selected_target, reduction="sum") / count
    else:
        bce = p[:n].sum() * 0
    total = ce + config["teacher_weight"] * kl + config["concept_weight"] * bce
    return total, dict(CE=float(ce.detach()), TeacherKL=float(kl.detach()), MaskedConceptBCE=float(bce.detach())), bce


def audit_BCE_scope(bce, p, mask):
    gradient, = torch.autograd.grad(bce, p, retain_graph=True)
    full_mask = torch.cat([mask, torch.zeros_like(mask)])
    require(torch.isfinite(gradient).all() and (gradient[~full_mask] == 0).all(),
            "Concept BCE gradient escaped authorized valid primary slots")
    return dict(valid_elements=int(mask.sum()), outside_mask_max_abs_gradient=0.,
                secondary_BCE_max_abs_gradient=0., p_gradient_norm=float(gradient.norm()),
                invalid_or_U_or_secondary_GT_contribution=0)


def train_arm(arm, config, source, teacher, original, rows, labels, permission, plan, output, device,
              expected_receipts=None):
    directory = output / arm
    directory.mkdir()
    configure_numeric(0)  # Same actual F0 RNGs/backend; reset before EACH fresh C0 student.
    model, restored = restore_clean(config, source, 0, device)
    initial_hash = state_sha(restored)
    require(initial_hash == state_sha(original), "FM/FI initialization is not the identical clean StageA endpoint")
    del restored
    named = configure_student(model)
    scope = [dict(name=name, shape=list(p.shape), numel=p.numel(),
                  lr=config["head_lr"] if name.startswith("c2y_model.") else config["native_lr"]) for name, p in named]
    scope_hash = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
    reference = config["historical_F0"]
    require(sha(ROOT / reference["training_audit"]) == reference["training_audit_sha256"],
            "Historical F0 TRAIN-only receipt identity mismatch")
    historical = read_json(ROOT / reference["training_audit"])
    require(initial_hash == historical["initial_state_sha256"] and scope_hash == historical["scope_sha256"]
            and sum(p.numel() for _, p in named) == historical["trainable_count"]
            and historical["actual_weight2_exposures"] == 0,
            "Initialization/parameter groups differ from real ordinary F0")
    optimizer = torch.optim.Adam([
        dict(params=[p for name, p in named if not name.startswith("c2y_model.")],
             lr=config["native_lr"], name="native_context_probability"),
        dict(params=[p for name, p in named if name.startswith("c2y_model.")],
             lr=config["head_lr"], name="original_c2y")],
        betas=tuple(config["betas"]), eps=config["eps"], weight_decay=config["weight_decay"])
    dataset = TrainViews(rows, labels, permission, plan["targets_" + arm], config, 0)
    plan_hash = sha(output / "supervision_plan.npz")
    exposures = np.zeros(len(rows), np.int64)
    concept_exposures = np.zeros(len(rows), np.int64)
    receipts, curves, scope_audits = [], [], []
    total_steps = 0
    minima = {group: float("inf") for group in ("concept_context_generators", "concept_prob_generators", "c2y_model", "secondary_z")}
    json_new(directory / "initialization_and_scope.json", dict(
        arm=arm, initialized_from=source["checkpoint"], checkpoint_sha256=source["checkpoint_sha256"],
        state_sha256=initial_hash, strict=True, historical_F0_loaded_for_training=False,
        trainable_scope=scope, scope_sha256=scope_hash, optimizer="Adam", betas=config["betas"],
        eps=config["eps"], weight_decay=config["weight_decay"], scheduler=None, all_modules_eval=True))
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)  # Model already on an explicitly initialized CUDA device.
    started = time.perf_counter()
    with (directory / "batch_receipts.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = None
        for epoch in range(1, 21):
            require(sha(output / "supervision_plan.npz") == plan_hash, "Frozen supervision/schedule plan changed")
            assert_frozen_modes(model)
            assert_frozen_modes(teacher, teacher=True)
            loader = training_loader(dataset, plan["schedule"][epoch - 1], epoch, config)
            seen = np.zeros(len(rows), np.int64)
            valid_seen = np.zeros(len(rows), np.int64)
            losses = Counter()
            valid_total = legal_total = batches = 0
            BCE_scope_checked = False
            sample_seed_digest = hashlib.sha256()
            epoch_started = time.perf_counter()
            for step, batch in enumerate(loader, 1):
                indices = batch["index"].numpy()
                n = len(indices)
                expected = plan["schedule"][epoch - 1][(step - 1) * 64:(step - 1) * 64 + n]
                require(np.array_equal(indices, expected), "Batch order differs from fixed F0 schedule")
                seeds = batch["view_seeds"].numpy()
                require(np.array_equal(seeds, np.asarray([
                    [view_seed(0, epoch, int(i), v, config) for v in (0, 1)] for i in indices], dtype=np.int64)),
                    "View seed drift")
                require(np.array_equal(batch["y"].numpy(), labels[indices])
                        and np.array_equal(batch["L"].numpy(), permission[indices]), "Batch identity/permission drift")
                sample_seed_digest.update(indices.tobytes())
                sample_seed_digest.update(seeds.tobytes())
                batch_mask = plan["mask"][indices]
                match = dict(epoch=epoch, step=step, images=n, indices_sha256=array_sha(indices),
                    view_seeds_sha256=array_sha(seeds), primary_pixels_sha256=tensor_sha(batch["primary"]),
                    secondary_pixels_sha256=tensor_sha(batch["secondary"]),
                    L_permission_sha256=tensor_sha(batch["L"]), valid_mask_sha256=array_sha(batch_mask),
                    valid_elements=int(batch_mask.sum()), rng_before=rng_digest(device),
                    native_lr=optimizer.param_groups[0]["lr"], head_lr=optimizer.param_groups[1]["lr"])
                if step == 1:
                    original_first = historical["data_receipts"][epoch - 1]["first_batch_tensor_sha256"]
                    require(match["primary_pixels_sha256"] == original_first["primary"]
                            and match["secondary_pixels_sha256"] == original_first["secondary"],
                            "Actual pixel augmentation differs from historical F0 TRAIN receipts")
                reference = expected_receipts[total_steps] if expected_receipts is not None else None
                if reference is not None:
                    require(all(reference[k] == v for k, v in match.items()),
                            "FM/FI sample, pixel, seed, RNG, mask or learning-rate mismatch BEFORE optimizer step")
                images = torch.cat([batch["primary"], batch["secondary"]]).to(device)
                y, legal, targets = batch["y"].to(device), batch["L"].to(device), batch["c"].to(device)
                mask = torch.as_tensor(batch_mask, dtype=torch.bool, device=device)
                require(not (mask & ~legal[:, None]).any() and torch.isnan(targets[~mask]).all(),
                        "Unauthorized/invalid concept targets reached the objective")
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    teacher_p, teacher_z, teacher_logits = native_forward(teacher, images)
                    if total_steps == 0:
                        path_error = check_original_path(teacher, images, (teacher_p, teacher_z, teacher_logits), config)
                p, z, logits = native_forward(model, images)
                require(p.requires_grad and z.requires_grad and logits.requires_grad
                        and all(torch.isfinite(v).all() for v in (p, z, logits, teacher_logits)),
                        "Nonfinite or detached native graph")
                loss, terms, bce = masked_objective(p, logits, teacher_logits, y, targets, mask, config)
                require(torch.isfinite(loss), "Nonfinite loss")
                if not BCE_scope_checked and bool(mask.any()):
                    check = audit_BCE_scope(bce, p, mask)
                    require(all(param.grad is None for _, param in named), "BCE audit accumulated parameter gradients")
                    scope_audits.append(dict(epoch=epoch, step=step, **check))
                    BCE_scope_checked = True
                # Retain only AFTER the read-only BCE probe; the probe cannot contaminate these receipts.
                p.retain_grad()
                z.retain_grad()
                loss.backward()
                require(all(param.grad is not None for _, param in named), "Trainable parameter has no gradient")
                norms = group_gradient_norms(named, [param.grad for _, param in named])
                require(z.grad is not None and p.grad is not None, "Native p/z has no retained gradient")
                secondary_z = float(z.grad[n:].norm())
                require(all(value > 0 for value in norms.values()) and secondary_z > 0
                        and p.grad is not None and torch.isfinite(p.grad).all() and torch.isfinite(z.grad).all(),
                        "Invalid/missing context, probability, head or secondary-view gradient")
                require(all(param.grad is None for param in model.parameters() if not param.requires_grad),
                        "Frozen parameter received a gradient")
                assert_frozen_modes(model)
                assert_frozen_modes(teacher, teacher=True)
                optimizer.step()
                require(all(torch.isfinite(param).all() for _, param in named), "Nonfinite parameter after Adam")
                match["rng_after"] = rng_digest(device)
                if reference is not None:
                    require(match == reference, "FM/FI RNG stream changed after optimizer step")
                receipts.append(match)
                for group, value in dict(norms, secondary_z=secondary_z).items():
                    minima[group] = min(minima[group], value)
                exposures[indices] += 1
                seen[indices] += 1
                amount = batch_mask.sum(1)
                concept_exposures[indices] += amount
                valid_seen[indices] += amount
                valid_total += match["valid_elements"]
                legal_total += int(legal.sum())
                total_steps += 1
                batches += 1
                for key, value in dict(terms, loss=float(loss.detach())).items():
                    losses[key] += value * n
                losses["BCE_element_sum"] += terms["MaskedConceptBCE"] * match["valid_elements"]
                record = dict(arm=arm, global_step=total_steps, **match, legal_L_images=int(legal.sum()),
                    concept_supervised_images=int(batch_mask.any(1).sum()),
                    concept_skipped_L_images=int((permission[indices] & ~batch_mask.any(1)).sum()),
                    target_positive=int((targets[mask] == 1).sum()), target_negative=int((targets[mask] == 0).sum()),
                    CE=terms["CE"], TeacherKL=terms["TeacherKL"], MaskedConceptBCE=terms["MaskedConceptBCE"],
                    loss=float(loss.detach()), context_gradient=norms["concept_context_generators"],
                    probability_gradient=norms["concept_prob_generators"], head_gradient=norms["c2y_model"],
                    secondary_z_gradient=secondary_z)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
                if step % 10 == 0 or step == len(loader):
                    print(f"{arm} epoch={epoch}/20 step={step}/75 total={total_steps}/1500; VAL unopened", flush=True)
            require(batches == 75 and BCE_scope_checked and np.all(seen == 1)
                    and np.array_equal(valid_seen, plan["mask"].sum(1))
                    and legal_total == 600 and valid_total == int(plan["mask"].sum()),
                    "Per-epoch exposure or effective supervision budget mismatch")
            require(sample_seed_digest.hexdigest() == historical["data_receipts"][epoch - 1]["sample_and_seed_sha256"],
                    "Full epoch sample/augmentation seed stream differs from historical F0")
            verify_state(model, original, frozen_only=True)
            verify_state(teacher, original)
            curve = dict(epoch=epoch, optimizer_steps=total_steps, physical_images=4796, augmented_views=9592,
                legal_L_images=legal_total, valid_supervised_elements=valid_total,
                BCE_valid_element_mean=losses["BCE_element_sum"] / valid_total,
                seconds=time.perf_counter() - epoch_started,
                **{k: losses[k] / len(rows) for k in ("CE", "TeacherKL", "MaskedConceptBCE", "loss")})
            curves.append(curve)
            print(f"{arm} EPOCH_COMPLETE {epoch}/20; frozen tensors and Teacher unchanged", flush=True)
    require(total_steps == 1500 and np.all(exposures == 20)
            and np.array_equal(concept_exposures, plan["mask"].sum(1) * 20), "Final budget mismatch")
    steps = [int(optimizer.state[p]["step"].item()) for _, p in named]
    require(len(optimizer.state) == len(named) and set(steps) == {1500}, "Adam parameter step mismatch")
    verify_state(model, original, frozen_only=True)
    verify_state(teacher, original)
    changed = {prefix: sum(not torch.equal(v.detach().cpu(), original[k])
                           for k, v in model.state_dict().items() if k.startswith(prefix))
               for prefix in TRAINABLE_PREFIXES}
    require(all(count > 0 for count in changed.values()), "A native trainable group never updated")
    checkpoint = directory / "model_epoch20.pt"
    with checkpoint.open("xb") as stream:
        torch.save(dict(state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            protocol=PROTOCOL, arm=arm, seed=0, epoch=20, global_step=1500,
            initial_checkpoint_sha256=source["checkpoint_sha256"], supervision_plan_sha256=plan_hash,
            trainable_scope_sha256=scope_hash), stream)
    csv_new(directory / "epoch_curves.csv", curves)
    npz_new(directory / "image_exposure_counts.npz", task=exposures, concept_elements=concept_exposures)
    audit = dict(status="COMPLETE", arm=arm, epochs=20, steps_per_epoch=75, optimizer_steps=1500,
        initial_state_sha256=initial_hash, scope_sha256=scope_hash, plan_sha256=plan_hash,
        physical_image_exposures=int(exposures.sum()), augmented_view_exposures=int(exposures.sum()) * 2,
        concept_element_exposures=int(concept_exposures.sum()), legal_L_image_exposures=12000,
        native_minimum_gradient_norms=minima, BCE_scope_audits=scope_audits,
        Adam_parameter_steps_min=min(steps), Adam_parameter_steps_max=max(steps),
        changed_native_tensors=changed, frozen_parameters_and_BN_bitwise_unchanged=True,
        teacher_all_tensors_bitwise_unchanged=True, concept_U_or_invalid_BCE_gradient=0,
        original_teacher_path_max_logit_error=path_error,
        historical_F0_initialization_scope_sample_and_view_receipts_verified=True,
        historical_F0_training_audit_sha256=config["historical_F0"]["training_audit_sha256"],
        training_seconds=time.perf_counter() - started, peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        checkpoint_sha256=sha(checkpoint), VAL_opened_during_training=False, TEST_opened=False)
    json_new(directory / "training_audit.json", audit)
    del optimizer, model, named
    torch.cuda.empty_cache()
    return audit, receipts
