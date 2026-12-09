"""Four-arm P0 fixed-budget fine-tuning from the new raw-label StageA endpoint."""
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .objectives import masked_bce, topk_c3t
from .runner import (ARMS, FT_SEEDS, FT_UPDATES, PACKAGE, PROTOCOL, RAW_RUN, ROOT,
                     atomic_torch_save, capture_rng, csv_write, json_read, json_write,
                     require, restore_rng, sha256)


def load_stagea_model(checkpoint_path, device):
    import torch
    from torchvision.models import resnet34
    from clean_baseline.sscbm import CleanSSCBM

    packed = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    require(packed["protocol"] == PROTOCOL and packed["epoch"] == 100
            and packed["global_step"] == 7400, "P0 StageA checkpoint identity/budget mismatch")
    state = packed["state_dict"]

    def architecture(output_dim=None):
        require(output_dim is None, "P0 StageA backbone interface changed")
        return resnet34(weights=None)

    model = CleanSSCBM(n_concepts=112, n_tasks=200, emb_size=32,
        c_extractor_arch=architecture, shared_prob_gen=True, embedding_activation="leakyrelu",
        training_intervention_prob=.25, concept_loss_weight_labeled=1,
        concept_loss_weight_unlabeled=.1, weight_loss=state["loss_concept_labeled.weight"].clone(),
        task_class_weights=state.get("loss_task.weight"),
        optimizer="sgd", learning_rate=.01, weight_decay=5e-6, momentum=.9)
    incompatible = model.load_state_dict(state, strict=True)
    require(not incompatible.missing_keys and not incompatible.unexpected_keys and len(state) == 450,
            "P0 StageA native checkpoint failed strict restore")
    return model.to(device).eval(), packed


def load_feature_cache(rows, labels):
    origin = ROOT / "dino_sscbe/runs/seed0"
    path = origin / "TRAIN_DINO_views.npz"
    audit_path = origin / "TRAIN_DINO_cache_audit.json"
    audit = json_read(audit_path)
    require(audit["status"] == "COMPLETE" and audit["images"] == 4796 and audit["feature_dim"] == 768
            and audit["manifest_sha256"] == sha256(ROOT / "c3t/runs/seed0/TRAIN_manifest.csv")
            and audit["certified_original_TRAIN_feature_audit"]["VAL_opened"] is False
            and audit["certified_original_TRAIN_feature_audit"]["TEST_opened"] is False
            and audit["certified_original_TRAIN_feature_audit"]["official_identity_sha256"] ==
                "da376d07a1cee6ec044457cefeacbecaf5b267140fade9cf493887a85cd4fb7f",
            "P0 requires the certified frozen generic DINO TRAIN feature cache")
    digest = sha256(path)
    require(digest == audit["cache_sha256"], "DINO TRAIN feature cache hash mismatch")
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["image_ids"], np.asarray([row["image_id"] for row in rows]))
        np.testing.assert_array_equal(archive["labels"], labels)
        np.testing.assert_array_equal(archive["image_sha256"], np.asarray([row["image_sha256"] for row in rows]))
        features = {key: archive[key] for key in ("primary", "flipped")}
        require(set(archive.files) == {"image_ids", "labels", "image_sha256", "primary", "flipped"},
                "DINO cache contains undeclared feature/target arrays")
    require(all(value.shape == (4796, 768) and value.dtype == np.float32 and np.isfinite(value).all()
                for value in features.values()), "P0 DINO feature cache shape/dtype differs")
    return features, dict(cache_sha256=digest, audit_sha256=sha256(audit_path),
        features="frozen generic official DINOv2 CLS; no concept labels or StageA checkpoint")


def load_attributes(class_states, class_reliable, device):
    import torch

    return {"states": torch.as_tensor(class_states, dtype=torch.float32, device=device),
            "reliable": torch.as_tensor(class_reliable, dtype=torch.bool, device=device)}


def make_student(c, source, device):
    from unittest.mock import patch
    from dino_sscbe.method import make_student as dino_make_student
    from concept_consistent_reweight.native import restore_clean as original_restore

    def restore_p0(config, requested_source, requested_seed, actual_device):
        require(requested_seed == 0 and requested_source == source,
                "P0 student factory requested an unregistered initialization")
        return load_stagea_model(ROOT / source["checkpoint"], actual_device)

    with patch("concept_consistent_reweight.native.restore_clean", restore_p0):
        student, _ = dino_make_student(c, source, "B", device)
    require(student.core.training_intervention_prob == .25 and student.adapter[1].weight.count_nonzero() == 0,
            "P0 DINO residual adapter initialization differs")
    return student


def assert_training_scope(model):
    import torch

    require(not model.training and all(not module.training for module in model.modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)), "P0 FT model/BN must stay eval")
    for name, parameter in model.named_parameters():
        expected = name.startswith(("adapter.", "core.concept_context_generators.",
                                    "core.concept_prob_generators.", "core.c2y_model."))
        require(parameter.requires_grad == expected, "P0 trainable scope changed at " + name)


def grouped_gradient_norms(named):
    import math
    import torch

    groups = {key: 0.0 for key in ("context", "probability", "head", "adapter")}
    for name, parameter in named:
        require(parameter.grad is not None and torch.isfinite(parameter.grad).all(),
                "P0 missing/nonfinite optimizer gradient " + name)
        if name.startswith("core.concept_context_generators."):
            group = "context"
        elif name.startswith("core.concept_prob_generators."):
            group = "probability"
        elif name.startswith("core.c2y_model."):
            group = "head"
        else:
            group = "adapter"
        groups[group] += float(parameter.grad.detach().double().square().sum())
    return {key: math.sqrt(value) for key, value in groups.items()}


def source_config(output):
    stagea = output / "stagea/COMPLETE.json"
    require(stagea.is_file(), "complete P0 StageA before fine-tuning")
    record = json_read(stagea)
    checkpoint = output / "stagea" / record["checkpoint"]
    require(record["status"] == "COMPLETE" and record["updates"] == 7400
            and sha256(checkpoint) == record["checkpoint_sha256"], "P0 StageA endpoint changed")
    source = dict(checkpoint=checkpoint.relative_to(ROOT).as_posix(), checkpoint_sha256=sha256(checkpoint))
    c = json_read(ROOT / "dino_sscbe/protocol.json")
    return source, c, record


def seed_schedule(seed, c):
    generator = np.random.RandomState(int(c["schedule_seed_offset"]) + int(seed))
    return np.stack([generator.permutation(4796) for _ in range(20)]).astype(np.int64)


def train_arm(output, seed, arm, device):
    import torch
    from torch.nn import functional as F
    from concept_consistent_reweight.native import native_forward
    from concept_consistent_reweight.audit import state_sha
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.data import TrainViews, training_loader, view_seed
    from dino_sscbe.method import flip_mask, frozen_resnet_pool
    from .runner import train_rows_and_raw_targets
    from .objectives import topk_c3t

    require(seed in FT_SEEDS and arm in ARMS, "unregistered P0 fine-tuning endpoint")
    source, c, stagea_record = source_config(output)
    (rows, labels, legal, targets, valid, class_states,
     class_reliable, effective) = train_rows_and_raw_targets(output)
    features, feature_audit = load_feature_cache(rows, labels)
    target_dir = output / ("FT" + str(seed)) / arm
    target_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = target_dir / "checkpoint_latest.pt"
    complete_path = target_dir / "training_audit.json"
    if complete_path.exists():
        saved = json_read(complete_path)
        require(saved["status"] == "COMPLETE" and saved["seed"] == seed and saved["arm"] == arm
                and saved["updates"] == FT_UPDATES and sha256(target_dir / "model_epoch20.pt") ==
                    saved["checkpoint_sha256"], "P0 completed arm identity changed")
        return saved

    configure_numeric(seed)
    student = make_student(c, source, device)
    teacher, teacher_packed = load_stagea_model(ROOT / source["checkpoint"], device)
    teacher.requires_grad_(False).eval()
    require(state_sha(teacher.state_dict()) == state_sha(student.core.state_dict()),
            "P0 teacher and student do not share the new StageA initialization")
    named = [(name, parameter) for name, parameter in student.named_parameters() if parameter.requires_grad]
    assert_training_scope(student)
    optimizer = torch.optim.Adam([
        dict(params=[p for n, p in named if n.startswith("core.") and not n.startswith("core.c2y_model.")],
             lr=c["native_lr"], name="native_context_probability"),
        dict(params=[p for n, p in named if n.startswith("core.c2y_model.")],
             lr=c["head_lr"], name="native_classifier"),
        dict(params=list(student.adapter.parameters()), lr=c["adapter_lr"], name="DINO_residual_adapter")],
        betas=tuple(c["betas"]), eps=c["eps"], weight_decay=c["weight_decay"])
    schedule = seed_schedule(seed, c)
    schedule_path = output / ("FT" + str(seed)) / "TRAIN_schedule.npz"
    if schedule_path.exists():
        with np.load(schedule_path, allow_pickle=False) as archive:
            require(np.array_equal(archive["schedule"], schedule), "P0 fixed schedule changed")
    else:
        with schedule_path.open("xb") as stream:
            np.savez_compressed(stream, schedule=schedule)
    schedule_sha = sha256(schedule_path)
    input_identity = dict(protocol=PROTOCOL, stagea_sha256=source["checkpoint_sha256"],
        raw_targets_sha256=sha256(RAW_RUN / "TRAIN_L_raw_targets.npz"),
        DINO_cache_sha256=feature_audit["cache_sha256"], schedule_sha256=schedule_sha,
        seed=seed, arm=arm, certainty=4, C3T_weight=.1, epoch_endpoint=20, updates=1500)
    input_path = target_dir / "INPUT_IDENTITY.json"
    if input_path.exists():
        require(json_read(input_path) == input_identity, "P0 arm input identity changed")
    else:
        json_write(input_path, input_identity)

    raw = torch.from_numpy(features["primary"]).to(device)
    flipped = torch.from_numpy(features["flipped"]).to(device)
    attribute = load_attributes(class_states, class_reliable, device)
    dataset = TrainViews(rows, labels, legal, targets, c, seed)
    stagea_hash = state_sha(student.core.state_dict())
    start_epoch, updates = 1, 0
    curves, receipts = [], []
    exposure = np.zeros(4796, dtype=np.int64)
    gradient_log = []
    if checkpoint_path.exists():
        resume = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        require(resume["input_identity"] == input_identity and resume["stagea_hash"] == stagea_hash
                and resume["updates"] == (resume["epoch"] - 1) * 75,
                "P0 fine-tuning recovery identity/cursor mismatch")
        student.load_state_dict(resume["student"], strict=True)
        optimizer.load_state_dict(resume["optimizer"])
        start_epoch, updates = resume["epoch"], resume["updates"]
        curves, receipts, exposure = resume["curves"], resume["receipts"], resume["exposure"]
        gradient_log = resume["gradient_log"]
        restore_rng(resume["rng"])

    for epoch in range(start_epoch, 21):
        loader = training_loader(dataset, schedule[epoch - 1], epoch, c)
        epoch_loss, seen, legal_seen, active_triples = [], np.zeros(4796, dtype=np.int64), 0, 0
        epoch_valid_slots = epoch_pseudo_slots = 0
        for step, batch in enumerate(loader, 1):
            indices_cpu = batch["index"].numpy()
            expected = schedule[epoch - 1][(step - 1) * 64:(step - 1) * 64 + len(indices_cpu)]
            np.testing.assert_array_equal(indices_cpu, expected)
            image_seeds = batch["view_seeds"].numpy()
            expected_seeds = np.asarray([[view_seed(seed, epoch, int(index), view, c)
                for view in (0, 1)] for index in indices_cpu], dtype=np.int64)
            np.testing.assert_array_equal(image_seeds, expected_seeds)
            pixels = dict(primary=hashlib.sha256(batch["primary"].contiguous().numpy().tobytes()).hexdigest(),
                          secondary=hashlib.sha256(batch["secondary"].contiguous().numpy().tobytes()).hexdigest())
            flips = flip_mask(batch, c)
            indices = torch.as_tensor(indices_cpu, dtype=torch.long, device=device)
            flip_device = flips.to(device)
            dino_views = torch.cat((raw[indices], torch.where(flip_device[:, None], flipped[indices], raw[indices])), 0)
            images = torch.cat((batch["primary"], batch["secondary"]), 0).to(device)
            y = batch["y"].to(device)
            permission = batch["L"].to(device)
            target = batch["c"].to(device)
            valid_target = torch.as_tensor(valid[indices_cpu], device=device)
            require(torch.isnan(target[~valid_target]).all() and not valid_target[~permission].any(),
                    "P0 FT received masked or unauthorized concept targets")
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                _, _, teacher_logits = native_forward(teacher, images)
            outputs = student(images, dino_views)
            n = len(y)
            primary_logits, secondary_logits = outputs["logits"][:n], outputs["logits"][n:]
            primary_p = outputs["p"][:n]
            task = (F.cross_entropy(primary_logits, y) + F.cross_entropy(secondary_logits, y)) / 2
            temperature = float(c["teacher_temperature"])
            kl = F.kl_div(F.log_softmax(outputs["logits"] / temperature, dim=1),
                          F.softmax(teacher_logits / temperature, dim=1), reduction="batchmean") * temperature ** 2
            concept_weights = student.core.loss_concept_labeled.weight
            bce = masked_bce(primary_p, target, valid_target, permission, concept_weights)
            base = task + float(c["teacher_weight"]) * kl + float(c["concept_weight"]) * bce
            zero = (outputs["positive"].sum() + outputs["negative"].sum()) * 0
            extra = zero
            bundle = None
            if arm == "C":
                extra = masked_bce(primary_p, target, valid_target, permission)
            elif arm in ("D", "M"):
                k = 1 if arm == "D" else 3
                extra, bundle = topk_c3t(outputs["logits"][:n], outputs["positive"][:n],
                    outputs["negative"][:n], y, target, valid_target, permission,
                    attribute["states"], attribute["reliable"], student.core.c2y_model[0].weight, k)
                active_triples += bundle["valid_triples"]
                if step == 1:
                    gradient_log.append(dict(epoch=epoch, step=step, arm=arm,
                        valid_triples=bundle["valid_triples"], active_slots=bundle["active_image_concept_slots"],
                        coefficient=.1, same_coefficient_is_not_gradient_scale_matching=True))
            loss = base + (.1 * extra if arm != "B" else 0.)
            require(torch.isfinite(loss), "nonfinite P0 objective")
            loss.backward()
            gradient_norms = grouped_gradient_norms(named)
            require(all(value > 0 for value in gradient_norms.values()), "P0 expected trainable gradient group is zero")
            optimizer.step()
            updates += 1
            seen[indices_cpu] += 1
            exposure[indices_cpu] += 1
            legal_seen += int(permission.sum())
            epoch_valid_slots += int(valid_target.sum())
            epoch_pseudo_slots += int(valid_target.sum())
            epoch_loss.append(float(loss.detach()))
            receipts.append(dict(epoch=epoch, step=step, global_step=updates, images=n,
                L_images=int(permission.sum()), valid_L_slots=int(valid_target.sum()),
                active_C3T_triples=0 if bundle is None else bundle["valid_triples"],
                active_C3T_slots=0 if bundle is None else bundle["active_image_concept_slots"],
                indices_sha256=hashlib.sha256(indices_cpu.tobytes()).hexdigest(),
                view_seeds_sha256=hashlib.sha256(image_seeds.tobytes()).hexdigest(),
                primary_pixels_sha256=pixels["primary"], secondary_pixels_sha256=pixels["secondary"],
                native_loss=float(base.detach()), auxiliary_loss=float(extra.detach()),
                auxiliary_coefficient=0. if arm == "B" else .1,
                total_loss=float(loss.detach()), gradient_groups=json.dumps(gradient_norms, sort_keys=True)))
        require(len(loader) == 75 and updates == epoch * 75 and legal_seen == 600
                and np.all(seen == 1), "P0 fine-tuning epoch schedule/exposure changed")
        curve = dict(seed=seed, arm=arm, epoch=epoch, optimizer_updates=updates,
            images=4796, L_images=legal_seen, valid_L_raw_slots=epoch_valid_slots,
            C3T_valid_triples=active_triples, mean_loss=float(np.mean(epoch_loss)),
            training_sample_weight="unit", no_U_image_level_GT=True)
        curves.append(curve)
        state = {key: value.detach().cpu().clone() for key, value in student.state_dict().items()}
        resume = dict(input_identity=input_identity, stagea_hash=stagea_hash,
            student=state, optimizer=optimizer.state_dict(), epoch=epoch + 1, updates=updates,
            curves=curves, receipts=receipts, exposure=exposure, gradient_log=gradient_log,
            rng=capture_rng(device))
        atomic_torch_save(checkpoint_path, resume)
        csv_write(target_dir / "batch_receipts.csv", receipts)
        csv_write(target_dir / "epoch_curves.csv", curves)
        json_write(target_dir / "gradient_support.json", dict(records=gradient_log,
            last_update_group_norms=gradient_norms, C3T_slots_in_current_batch=active_triples,
            extra_coefficient=.1, same_coefficient_is_not_gradient_scale_matching=True))
        print("P0_FT", seed, arm, "epoch", epoch, "/20", "updates", updates,
              "VAL unopened", flush=True)

    require(updates == FT_UPDATES and np.all(exposure == 20), "P0 endpoint must be fixed epoch20/update1500")
    checkpoint = target_dir / "model_epoch20.pt"
    atomic_torch_save(checkpoint, dict(state_dict={key: value.detach().cpu().clone()
        for key, value in student.core.state_dict().items()},
        adapter_state_dict={key: value.detach().cpu().clone() for key, value in student.adapter.state_dict().items()},
        protocol=PROTOCOL, arm=arm, stagea_sha256=source["checkpoint_sha256"], seed=seed,
        epoch=20, global_step=updates, raw_targets_sha256=input_identity["raw_targets_sha256"],
        DINO_cache_sha256=feature_audit["cache_sha256"], schedule_sha256=schedule_sha,
        trainable_count=sum(parameter.numel() for _, parameter in named)))
    record = dict(status="COMPLETE", protocol=PROTOCOL, arm=arm, seed=seed,
        stagea_sha256=source["checkpoint_sha256"], epoch=20, updates=updates,
        checkpoint_sha256=sha256(checkpoint), raw_targets_sha256=input_identity["raw_targets_sha256"],
        DINO_cache_sha256=feature_audit["cache_sha256"], schedule_sha256=schedule_sha,
        training_receipts_sha256=sha256(target_dir / "batch_receipts.csv"),
        actual_C3T_valid_triples=sum(int(row["active_C3T_triples"]) for row in receipts),
        actual_C3T_valid_slots=sum(int(row["active_C3T_slots"]) for row in receipts),
        trainable_parameters=sum(parameter.numel() for _, parameter in named),
        new_adapter_parameters=sum(parameter.numel() for parameter in student.adapter.parameters()),
        historical_class_attr_data_10_read=False, historical_pseudolabels_or_StageA_read=False,
        VAL_opened=False, TEST_opened=False)
    json_write(complete_path, record)
    print("P0_FT_COMPLETE", seed, arm, "updates", updates, flush=True)
    del student, teacher
    torch.cuda.empty_cache()
    return record


def run(output, device, seeds=None, arms=None):
    import torch

    seeds = FT_SEEDS if seeds is None else tuple(seeds)
    arms = ARMS if arms is None else tuple(arms)
    require(set(seeds).issubset(FT_SEEDS) and set(arms).issubset(ARMS), "unregistered P0 subset request")
    for seed in seeds:
        for arm in arms:
            train_arm(output, seed, arm, device)
    endpoints = {}
    for seed in FT_SEEDS:
        seed_records = {}
        for arm in ARMS:
            path = output / ("FT" + str(seed)) / arm / "training_audit.json"
            if not path.exists():
                return False
            record = json_read(path)
            require(record["status"] == "COMPLETE" and record["epoch"] == 20
                    and record["updates"] == FT_UPDATES, "incomplete P0 endpoint")
            seed_records[arm] = record["checkpoint_sha256"]
        endpoints[str(seed)] = seed_records
    json_write(output / "ALL_TRAINING_COMPLETE.json", dict(status="COMPLETE", protocol=PROTOCOL,
        StageA_runs=1, fine_tune_seeds=list(FT_SEEDS), endpoints=endpoints,
        VAL_opened=False, TEST_opened=False))
    return True
