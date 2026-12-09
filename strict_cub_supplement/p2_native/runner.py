"""Owner-run P2 native-SSCBM x DINO factorial with fixed history reuse gates."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parents[1]
MULTI_RUN = ROOT / "multi_competitor_c3t/runs/stagea0_ft0123"
PROTOCOL = "cvpr27-p2-native-sscbm-factorial-v1"
SEEDS = (0, 1, 2, 3)
ARMS = ("F0", "F0+C3T", "B", "M")
NEW_ARMS = ("F0", "F0+C3T")
UPDATES = 1500
COEFFICIENT = 0.1


def require(condition, message):
    if not bool(condition):
        raise RuntimeError("P2 STOP: " + message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path, rows, fields=None):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def output_directory(run_tag):
    require(run_tag and all(ch.isascii() and (ch.isalnum() or ch in "_-") for ch in run_tag),
            "run tag must contain only ASCII letters, digits, underscore or hyphen")
    output = PACKAGE / "P2/runs" / run_tag
    output.mkdir(parents=True, exist_ok=True)
    for variable, name in (("TORCH_HOME", "torch"), ("MPLCONFIGDIR", "matplotlib"),
                           ("XDG_CACHE_HOME", "xdg"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                           ("TMPDIR", "tmp")):
        cache = output / ".cache" / name
        cache.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(cache)
    return output


def initialize_run(output, c, source, p):
    files = ["strict_cub_supplement/p2_native/runner.py",
        "multi_competitor_c3t/method.py", "multi_competitor_c3t/objective.py",
        "multi_competitor_c3t/protocol.json", "dino_sscbe/method.py", "dino_sscbe/protocol.json",
        "rced/method.py",
        "c3t_finetune_seeds/method.py", "c3t_finetune_seeds/protocol.json",
        "bp1_finetune_seeds/protocol.json", "concept_consistent_reweight/native.py",
        "concept_consistent_reweight/data.py", "concept_consistent_reweight/audit.py",
        "concept_consistent_reweight/run.py"]
    sources = {name: sha(ROOT / name) for name in files}
    record = dict(protocol=PROTOCOL, source_sha256=sources,
        stagea_checkpoint_sha256=source["checkpoint_sha256"],
        fixed=dict(seeds=list(SEEDS), arms=list(ARMS), top_k=3, coefficient=COEFFICIENT,
            epochs=20, updates=UPDATES, TEST_opened=False, validation_used_for_selection=False))
    run_path = output / "RUN.json"
    if run_path.exists():
        require(read_json(run_path) == record, "registered P2 source/protocol changed. Use a new run tag")
        return record
    require(all(item.name == ".cache" for item in output.iterdir()),
            "unregistered P2 partial output. Preserve it and use a new run tag")
    write_json(run_path, record)
    return record


def history_paths(repeat, multi, seed):
    if seed == 0:
        b = ROOT / repeat["original_B_run"] / "B"
    else:
        b = ROOT / repeat["B_seeds"][str(seed)]["directory"] / "B"
    m = MULTI_RUN / f"finetune_seed{seed}" / "M"
    return {"B": b, "M": m}


def verify_reused_arms(output, repeat, multi, inputs):
    def comparable_value(record, key):
        if key == "cache_sha256":
            return record.get("cache_sha256") or record.get("cache_audit", {}).get("CLS_sha256")
        return record[key]

    metric_path = ROOT / "multi_competitor_c3t/runs/stagea0_ft0123/summary/VAL_metrics.csv"
    multi_rows = {}
    with metric_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            multi_rows[(int(row["finetune_seed"]), row["arm"])] = row
    baseline_metrics = ROOT / "c3t_finetune_seeds/runs/stagea0_ft123/evaluation/metrics.csv"
    b_rows = {}
    with baseline_metrics.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["arm"] == "B":
                b_rows[int(row["finetune_seed"])] = row

    records = []
    for seed in SEEDS:
        _, _, baseline = inputs[seed]
        require(baseline["status"] == "COMPLETE" and baseline["epoch"] == 20
                and baseline["optimizer_updates"] == UPDATES,
                f"historical B/FT{seed} incomplete")
        for arm, row_key in (("B", "B"), ("M", "M")):
            directory = history_paths(repeat, multi, seed)[arm]
            audit_path = directory / "training_audit.json"
            checkpoint = directory / "model_epoch20.pt"
            require(audit_path.is_file() and checkpoint.is_file(), f"missing reusable {arm}/FT{seed}")
            audit = read_json(audit_path)
            require(audit["status"] == "COMPLETE" and audit["epoch"] == 20
                    and audit["optimizer_updates"] == UPDATES
                    and audit["initial_checkpoint_sha256"] == multi["initialization"]["checkpoint_sha256"]
                    and audit["TRAIN_U_concept_GT_used"] == 0
                    and sha(checkpoint) == audit["checkpoint_sha256"],
                    f"historical {arm}/FT{seed} identity/budget mismatch")
            for key in ("initial_state_sha256", "adapter_initial_sha256", "native_scope_sha256",
                        "scope_sha256", "trainable_count", "adapter_trainable_count", "cache_sha256",
                        "schedule_sha256", "data_receipts", "legal_L_BCE_exposures"):
                require(comparable_value(audit, key) == comparable_value(baseline, key),
                        f"historical {arm}/FT{seed} differs from B on {key}")
            if arm == "B":
                metric = b_rows.get(seed)
            else:
                metric = multi_rows.get((seed, row_key))
            require(metric is not None and int(metric["epoch"]) == 20
                    and int(metric["optimizer_updates"]) == UPDATES,
                    f"fixed epoch-20 VAL record missing for {arm}/FT{seed}")
            records.append(dict(arm=arm, seed=seed, epoch=20, updates=UPDATES,
                checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=sha(checkpoint),
                training_audit_sha256=sha(audit_path), batch_receipts_sha256=sha(directory / "batch_receipts.csv"),
                schedule_sha256=audit["schedule_sha256"], cache_sha256=comparable_value(audit, "cache_sha256"),
                Overall=float(metric["Overall"]), Macro_F1=float(metric["Macro_F1"]),
                Balanced=float(metric["Balanced"]), Worst=float(metric["Worst"]),
                Concept_Accuracy=float(metric["ClassLevel_concept_accuracy"]),
                Concept_Macro_F1=float(metric["ClassLevel_concept_macro_F1"]),
                historical_VAL_opened=True, reused_read_only=True))
    write_json(output / "HISTORY_REUSE_AUDIT.json", dict(status="PASS_EXACT_MATCH",
        endpoint_count=len(records), arms=["B", "M"], fields_checked=[
            "StageA0 checkpoint", "initial model/adapter state", "trainable scope", "DINO feature cache",
            "TRAIN schedule", "all 1500 data receipts", "optimizer budget", "epoch-20 checkpoint"],
        historical_VAL_already_opened=True, TEST_opened=False, endpoints=records))
    return records


class ContextCapture:
    def __init__(self, core):
        self.values = {}
        self.handles = []
        for index, module in enumerate(core.concept_context_generators):
            def capture(_module, _inputs, output, index=index):
                self.values[index] = output
            self.handles.append(module.register_forward_hook(capture))

    def forward(self, core, images, native_forward):
        import torch

        self.values.clear()
        p, z, logits = native_forward(core, images)
        require(len(self.values) == 112, "P2 native Context capture is incomplete")
        context = torch.cat([self.values[index].unsqueeze(1) for index in range(112)], dim=1)
        return dict(p=p, z=z, logits=logits, positive=context[:, :, :32], negative=context[:, :, 32:])

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def state_hash(state):
    from concept_consistent_reweight.audit import state_sha
    return state_sha(state)


def capture_rng(device):
    import torch
    state = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def train_arm(output, seed, arm, c, source, repeat, multi, data, device):
    import torch
    from torch.nn import functional as F
    from concept_consistent_reweight.audit import tensor_sha
    from concept_consistent_reweight.data import TrainViews, training_loader, view_seed
    from concept_consistent_reweight.native import (restore_clean, configure_student, native_forward,
        base_objective, assert_frozen_modes)
    from concept_consistent_reweight.run import configure_numeric
    from multi_competitor_c3t.objective import evidence, route_gate, diagnostics, gradient_probe

    rows, labels, legal, targets, attribute, cache, inputs = data
    schedule, schedule_audit, baseline = inputs[seed]
    directory = output / f"finetune_seed{seed}" / arm
    directory.mkdir(parents=True, exist_ok=True)
    complete_path = directory / "training_audit.json"
    checkpoint = directory / "model_epoch20.pt"
    latest = directory / "checkpoint_latest.pt"
    if complete_path.exists():
        audit = read_json(complete_path)
        require(audit["status"] == "COMPLETE" and audit["updates"] == UPDATES
                and sha(checkpoint) == audit["checkpoint_sha256"], "completed P2 endpoint changed")
        return audit

    configure_numeric(seed)
    model, original = restore_clean(c, source, 0, device)
    named = configure_student(model)
    named = [("core." + name, parameter) for name, parameter in named]
    teacher, teacher_state = restore_clean(c, source, 0, device)
    require(state_hash(original) == state_hash(teacher_state), "P2 model/teacher StageA0 mismatch")
    teacher.eval().requires_grad_(False)
    capture = ContextCapture(model)
    class NativeProxy:
        def __init__(self, core):
            self.core = core
        def __call__(self, images, _features=None):
            return capture.forward(self.core, images, native_forward)
    student = SimpleNamespace(core=model, forward=NativeProxy(model))
    optimizer = torch.optim.Adam([
        dict(params=[parameter for name, parameter in named if not name.startswith("core.c2y_model.")],
             lr=c["native_lr"]),
        dict(params=[parameter for name, parameter in named if name.startswith("core.c2y_model.")],
             lr=c["head_lr"])], betas=tuple(c["betas"]), eps=c["eps"], weight_decay=c["weight_decay"])
    dataset = TrainViews(rows, labels, legal, targets, c, seed)
    attr = {key: torch.from_numpy(value).to(device) for key, value in attribute.items()}
    input_identity = dict(protocol=PROTOCOL, seed=seed, arm=arm,
        StageA_checkpoint_sha256=source["checkpoint_sha256"], schedule_sha256=schedule_audit["sha256"],
        TRAIN_manifest_sha256=sha(output / "TRAIN_manifest.csv"),
        attributes_sha256=sha(output / "TRAIN_L_attributes.npz"),
        coefficient=COEFFICIENT if arm == "F0+C3T" else 0.0, epochs=20, updates=UPDATES)
    identity_path = directory / "INPUT_IDENTITY.json"
    if identity_path.exists():
        require(read_json(identity_path) == input_identity, "P2 input identity changed")
    else:
        write_json(identity_path, input_identity)

    initial_hash = state_hash(model.state_dict())
    start_epoch, updates = 1, 0
    receipts, curves, gradient_rows, exposure = [], [], [], np.zeros(4796, dtype=np.int64)
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        require(saved["input_identity"] == input_identity and saved["initial_hash"] == initial_hash
                and saved["updates"] == (saved["epoch"] - 1) * 75,
                "P2 checkpoint recovery identity/cursor mismatch")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch, updates = saved["epoch"], saved["updates"]
        receipts, curves, gradient_rows, exposure = (saved["receipts"], saved["curves"],
            saved["gradient_rows"], saved["exposure"])
        restore_rng(saved["rng"])

    baseline_dir = history_paths(repeat, multi, seed)["B"]
    with (baseline_dir / "batch_receipts.csv").open(newline="", encoding="utf-8") as stream:
        baseline_receipts = list(csv.DictReader(stream))
    require(len(baseline_receipts) == UPDATES, f"historical B receipts incomplete for FT{seed}")

    try:
        for epoch in range(start_epoch, 21):
            epoch_rows, losses, active_triples = [], [], 0
            loader = training_loader(dataset, schedule[epoch - 1], epoch, c)
            for step, batch in enumerate(loader, 1):
                indices = batch["index"].numpy()
                n = len(indices)
                np.testing.assert_array_equal(indices,
                    schedule[epoch - 1][(step - 1) * 64:(step - 1) * 64 + n])
                seeds = batch["view_seeds"].numpy()
                expected_seeds = np.asarray([[view_seed(seed, epoch, int(index), view, c)
                    for view in (0, 1)] for index in indices], dtype=np.int64)
                np.testing.assert_array_equal(seeds, expected_seeds)
                images = torch.cat((batch["primary"], batch["secondary"]), 0).to(device)
                y, permission, concept = batch["y"].to(device), batch["L"].to(device), batch["c"].to(device)
                require(torch.isnan(concept[~permission]).all(), "P2 TRAIN-U concept GT escaped sanitization")
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    _, _, teacher_logits = native_forward(teacher, images)
                outputs = student.forward(images)
                base, _, _ = base_objective(outputs["p"], outputs["logits"], teacher_logits,
                    y, concept, permission, torch.ones(n, device=device), c)
                bundle = evidence(student, outputs, y, concept, permission, attr, k=3)
                extra = bundle["M"]
                if step == 1 and epoch == 1 and arm == "F0+C3T":
                    from multi_competitor_c3t.objective import route_gate as c3t_route
                    gate = c3t_route(student, outputs, y, bundle, named, "M")
                    require(gate["direct_head_probability_p_z_logits_gradients_absent"],
                            "P2 C3T gradient route changed")
                    gradient_rows.append(dict(epoch=epoch, step=step, route=gate,
                        gradient_probe=gradient_probe(base, bundle, named, COEFFICIENT)))
                elif step == 1 and epoch == 1:
                    gradient_rows.append(dict(epoch=epoch, step=step, route=None,
                        gradient_probe=None))
                auxiliary = extra if arm == "F0+C3T" else (outputs["positive"].sum()
                    + outputs["negative"].sum()) * 0
                total = base + COEFFICIENT * auxiliary
                require(torch.isfinite(total), "nonfinite P2 loss")

                receipt_index = (epoch - 1) * 75 + step - 1
                reference = baseline_receipts[receipt_index]
                from concept_consistent_reweight.audit import array_sha
                view_receipt = dict(epoch=str(epoch), step=str(step), global_step=str(updates + 1),
                    images=str(n), L_images=str(int(permission.sum())),
                    indices_sha256=array_sha(indices),
                    view_seeds_sha256=array_sha(seeds),
                    primary_pixels_sha256=tensor_sha(batch["primary"]),
                    secondary_pixels_sha256=tensor_sha(batch["secondary"]))
                for key, value in view_receipt.items():
                    require(reference[key] == value,
                        f"P2 {arm}/FT{seed} TRAIN stream differs from paired B at E{epoch}/S{step}: {key}")
                total.backward()
                for name, parameter in named:
                    require(parameter.grad is not None and torch.isfinite(parameter.grad).all(),
                            "P2 missing/nonfinite gradient " + name)
                optimizer.step()
                updates += 1
                exposure[indices] += 1
                active_triples += bundle["count"] if arm == "F0+C3T" else 0
                losses.append(float(total.detach()))
                epoch_rows.append(dict(arm=arm, seed=seed, epoch=epoch, step=step,
                    global_step=updates, images=n, L_images=int(permission.sum()),
                    valid_C3T_triples=bundle["count"] if arm == "F0+C3T" else 0,
                    rank1=int(bundle["mask"][:, 0].sum()) if arm == "F0+C3T" else 0,
                    rank2=int(bundle["mask"][:, 1].sum()) if arm == "F0+C3T" else 0,
                    rank3=int(bundle["mask"][:, 2].sum()) if arm == "F0+C3T" else 0,
                    indices_sha256=view_receipt["indices_sha256"],
                    view_seeds_sha256=view_receipt["view_seeds_sha256"],
                    primary_pixels_sha256=view_receipt["primary_pixels_sha256"],
                    secondary_pixels_sha256=view_receipt["secondary_pixels_sha256"],
                    base_loss=float(base.detach()), auxiliary_loss=float(auxiliary.detach()),
                    coefficient=COEFFICIENT if arm == "F0+C3T" else 0., total_loss=float(total.detach())))
            require(len(loader) == 75 and updates == epoch * 75 and np.all(exposure == epoch),
                    "P2 fixed schedule/exposure mismatch")
            receipts.extend(epoch_rows)
            curves.append(dict(arm=arm, seed=seed, epoch=epoch, updates=updates,
                valid_C3T_triples=active_triples, mean_total_loss=float(np.mean(losses))))
            state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            checkpoint_payload = dict(input_identity=input_identity, initial_hash=initial_hash,
                model=state, optimizer=optimizer.state_dict(), epoch=epoch + 1,
                updates=updates, receipts=receipts, curves=curves, gradient_rows=gradient_rows,
                exposure=exposure, rng=capture_rng(device))
            temporary = latest.with_name(latest.name + ".tmp")
            torch.save(checkpoint_payload, temporary)
            os.replace(temporary, latest)
            write_csv(directory / "batch_receipts.csv", receipts)
            write_csv(directory / "epoch_curves.csv", curves)
            write_json(directory / "gradient_audit.json", dict(records=gradient_rows,
                coefficient=COEFFICIENT, coefficient_is_not_gradient_scale_matching=True,
                active_C3T_triples_seen=sum(int(row["valid_C3T_triples"]) for row in receipts)))
            print("P2_NATIVE", seed, arm, "epoch", epoch, "/20", "updates", updates,
                  "VAL unopened", flush=True)
    finally:
        capture.close()

    require(updates == UPDATES and np.all(exposure == 20), "P2 endpoint must be epoch20/update1500")
    if arm == "F0+C3T":
        require(sum(int(row["valid_C3T_triples"]) for row in receipts) > 0,
                "no valid C3T triples in this fixed P2 endpoint; report STOP without tuning")
    model.eval()
    endpoint_payload = dict(state_dict={key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()}, protocol=PROTOCOL, arm=arm,
        seed=seed, stagea_seed=0, epoch=20, global_step=updates,
        initial_checkpoint_sha256=source["checkpoint_sha256"],
        schedule_sha256=schedule_audit["sha256"], coefficient=COEFFICIENT if arm == "F0+C3T" else 0.)
    temporary = checkpoint.with_name(checkpoint.name + ".tmp")
    torch.save(endpoint_payload, temporary)
    os.replace(temporary, checkpoint)
    audit = dict(status="COMPLETE", protocol=PROTOCOL, arm=arm, seed=seed,
        stagea_seed=0, epoch=20, updates=updates, coefficient=COEFFICIENT if arm == "F0+C3T" else 0.,
        initial_checkpoint_sha256=source["checkpoint_sha256"], initial_state_sha256=initial_hash,
        schedule_sha256=schedule_audit["sha256"], checkpoint_sha256=sha(checkpoint),
        batch_receipts_sha256=sha(directory / "batch_receipts.csv"),
        valid_C3T_triples=sum(int(row["valid_C3T_triples"]) for row in receipts),
        trainable_parameters=sum(parameter.numel() for _, parameter in named),
        TRAIN_U_concept_GT_used=0, VAL_opened=False, TEST_opened=False)
    write_json(complete_path, audit)
    del model, teacher
    torch.cuda.empty_cache()
    return audit


def classification_metrics(labels, logits):
    predicted = logits.argmax(1)
    confusion = np.zeros((200, 200), dtype=np.int64)
    np.add.at(confusion, (labels, predicted), 1)
    support, predicted_support = confusion.sum(1), confusion.sum(0)
    true_positive = confusion.diagonal()
    recall = np.divide(true_positive, support, out=np.zeros(200, float), where=support > 0)
    f1 = np.divide(2 * true_positive, support + predicted_support,
                   out=np.zeros(200, float), where=(support + predicted_support) > 0)
    return dict(Overall=float(true_positive.sum() / support.sum()), Macro_F1=float(f1.mean()),
        Balanced=float(recall.mean()), Worst=float(recall.min()), images=int(support.sum()),
        correct=int(true_positive.sum()))


def concept_metrics(probabilities, truth):
    prediction = probabilities >= .5
    accuracy = float((prediction == truth).mean())
    per_concept = []
    for concept in range(112):
        target, pred = truth[:, concept].astype(bool), prediction[:, concept]
        tp = int((target & pred).sum())
        fp = int((~target & pred).sum())
        fn = int((target & ~pred).sum())
        per_concept.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.)
    return dict(Concept_Accuracy=accuracy, Concept_Macro_F1=float(np.mean(per_concept)),
        Concept_evaluation="historical class-level attribute proxy")


def model_for_arm(output, seed, arm, c, source, multi, device):
    import torch
    from concept_consistent_reweight.native import restore_clean, configure_student
    from multi_competitor_c3t.method import make_student
    if arm in ("B", "M"):
        directory = history_paths(read_json(ROOT / "c3t_finetune_seeds/protocol.json"), multi, seed)[arm]
        checkpoint_path = directory / "model_epoch20.pt"
        if arm == "B":
            model, _ = make_student(c, source, "B", device)
            packed = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model.core.load_state_dict(packed["state_dict"], strict=True)
            model.adapter.load_state_dict(packed["adapter_state_dict"], strict=True)
        else:
            model, packed, _ = __import__("multi_competitor_c3t.evaluate", fromlist=["load_model"]).load_model(
                seed, "M", MULTI_RUN, c, source,
                read_json(ROOT / "c3t_finetune_seeds/protocol.json"), multi,
                read_json(MULTI_RUN / "ALL_TRAINING_COMPLETE.json"), device)
        return model, packed, checkpoint_path
    core, _ = restore_clean(c, source, 0, device)
    configure_student(core)
    checkpoint_path = output / f"finetune_seed{seed}" / arm / "model_epoch20.pt"
    packed = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    require(packed["protocol"] == PROTOCOL and packed["arm"] == arm
            and packed["seed"] == seed and packed["epoch"] == 20
            and packed["global_step"] == UPDATES, "wrong P2 native checkpoint metadata")
    core.load_state_dict(packed["state_dict"], strict=True)
    class NativeEvalModel(torch.nn.Module):
        def __init__(self, wrapped_core):
            super().__init__()
            self.core = wrapped_core
        def forward(self, images):
            from concept_consistent_reweight.native import native_forward
            p, z, logits = native_forward(self.core, images)
            return dict(p=p, z=z, logits=logits)
    return NativeEvalModel(core), packed, checkpoint_path


def calculate_macs(model, images, features=None):
    """Count SSCBM/adapter Conv2d and Linear MACs for one fixed input."""
    import torch
    from torch.nn import Conv2d, Linear

    totals = {"macs": 0}
    handles = []
    def conv_hook(module, _inputs, output):
        kernel = module.kernel_size[0] * module.kernel_size[1]
        totals["macs"] += int(output.numel() * (module.in_channels // module.groups) * kernel)
    def linear_hook(module, inputs, _output):
        batch = int(inputs[0].numel() // module.in_features)
        totals["macs"] += batch * module.in_features * module.out_features
    forward_model = model if hasattr(model, "modules") else model.core
    for module in forward_model.modules():
        if isinstance(module, Conv2d):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, Linear):
            handles.append(module.register_forward_hook(linear_hook))
    try:
        with torch.no_grad():
            if features is None:
                from concept_consistent_reweight.native import native_forward
                native_forward(model.core, images)
            else:
                model(images, features)
    finally:
        for handle in handles:
            handle.remove()
    parameters = sum(parameter.numel() for parameter in forward_model.parameters())
    return int(parameters), totals["macs"]


def dino_encoder_costs(config, output, device):
    """Count official ViT-B/14 parameters and Linear/Conv plus attention MACs."""
    import torch
    from torch.nn import Conv2d, Linear
    from dino_sscbe.method import load_dino

    encoder, _ = load_dino(config, output, device)
    require(int(encoder.embed_dim) == 768 and int(encoder.patch_size) == 14
            and len(encoder.blocks) == 12, "DINO compute audit expects the certified ViT-B/14")
    heads = int(encoder.blocks[0].attn.num_heads)
    require(int(encoder.blocks[0].mlp.fc1.out_features) == 3072 and heads == 12,
            "DINO ViT-B/14 block dimensions changed")
    totals = {"macs": 0}
    handles = []

    def conv_hook(module, _inputs, result):
        kernel = module.kernel_size[0] * module.kernel_size[1]
        totals["macs"] += int(result.numel() * (module.in_channels // module.groups) * kernel)

    def linear_hook(module, inputs, _result):
        batch = int(inputs[0].numel() // module.in_features)
        totals["macs"] += batch * module.in_features * module.out_features

    for module in encoder.modules():
        if isinstance(module, Conv2d):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, Linear):
            handles.append(module.register_forward_hook(linear_hook))
    image_size = 224
    token_count = (image_size // int(encoder.patch_size)) ** 2 + 1
    try:
        with torch.no_grad():
            encoder.forward_features(torch.zeros(1, 3, image_size, image_size, device=device))
    finally:
        for handle in handles:
            handle.remove()
    attention_macs = 2 * len(encoder.blocks) * heads * token_count * token_count * (encoder.embed_dim // heads)
    total_macs = totals["macs"] + attention_macs
    parameters = sum(parameter.numel() for parameter in encoder.parameters())
    del encoder
    torch.cuda.empty_cache()
    return int(parameters), int(total_macs), dict(
        input="RGB CenterCrop299 then bicubic resize to 224x224",
        attention_MACs_included=True, linear_and_patch_projection_MACs_included=True,
        elementwise_normalization_MACs_excluded=True)


def evaluate_all(output, c, source, repeat, multi, rows, names, guard, device):
    import torch
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import load_val_for_evaluation, EvalImages
    from concept_consistent_reweight.native import native_forward

    require(all((output / f"finetune_seed{seed}" / arm / "training_audit.json").is_file()
                for seed in SEEDS for arm in NEW_ARMS), "all eight new endpoints required before VAL")
    for name in ("ALL_TRAINING_COMPLETE.json", "TECHNICAL_CHECK_COMPLETE.json", "RUN.json"):
        guard.final.add((MULTI_RUN / name).resolve())
    guard.phase = "EVALUATION_ONLY"
    val_rows, truth, overlap = load_val_for_evaluation(c, source, rows, names, guard)
    labels = np.asarray([row["label"] for row in val_rows], dtype=np.int64)
    cache_path = ROOT / repeat["original_B_run"] / "evaluation/VAL_DINO_features.npz"
    require(sha(cache_path) == repeat["seed0_reference_B"]["VAL_cache_sha256"], "fixed VAL DINO cache changed")
    with np.load(cache_path, allow_pickle=False) as archive:
        cache_ids = archive["image_ids"].astype(str)
        cache_labels = archive["labels"].astype(np.int64)
        cache_hashes = archive["image_sha256"].astype(str)
        features = archive["features"]
    lookup = {image_id: index for index, image_id in enumerate(cache_ids)}
    feature_rows = []
    for row in val_rows:
        index = lookup[row["image_id"]]
        require(cache_labels[index] == row["label"] and cache_hashes[index] == row["image_sha256"],
                "VAL DINO feature identity differs")
        feature_rows.append(features[index])
    feature_rows = torch.from_numpy(np.stack(feature_rows)).to(device)
    loader = DataLoader(EvalImages(val_rows, c), batch_size=64, shuffle=False, num_workers=0)
    result_rows = []
    interaction_rows = []
    cost_rows = []
    dino_parameters, dino_macs, dino_cost_definition = dino_encoder_costs(c, output, device)
    for seed in SEEDS:
        seed_metrics = {}
        for arm in ARMS:
            model, packed, checkpoint_path = model_for_arm(output, seed, arm, c, source, multi, device)
            core = model.core
            model.eval().requires_grad_(False)
            probabilities, logits = [], []
            with torch.no_grad():
                for batch_index, (indices, images) in enumerate(loader):
                    start = batch_index * 64
                    require(torch.equal(indices, torch.arange(start, start + len(indices))),
                            "P2 fixed VAL order changed")
                    images = images.to(device)
                    if arm in ("B", "M"):
                        values = model(images, feature_rows[indices.to(device)])
                    else:
                        values = model(images)
                    probabilities.append(values["p"].cpu().numpy())
                    logits.append(values["logits"].cpu().numpy())
            probability_values, logit_values = np.concatenate(probabilities), np.concatenate(logits)
            metrics = dict(**classification_metrics(labels, logit_values),
                **concept_metrics(probability_values, truth))
            if arm in NEW_ARMS:
                metrics.update(seed=seed, arm=arm, epoch=20, updates=UPDATES,
                    checkpoint_sha256=sha(checkpoint_path), historical_VAL_opened=False)
            else:
                history_row = next(row for row in read_json(output / "HISTORY_REUSE_AUDIT.json")["endpoints"]
                                   if row["seed"] == seed and row["arm"] == arm)
                require(abs(metrics["Overall"] - history_row["Overall"]) <= 1e-10
                        and abs(metrics["Macro_F1"] - history_row["Macro_F1"]) <= 1e-10,
                        f"read-only {arm}/FT{seed} replay differs from its historical VAL record")
                metrics.update(seed=seed, arm=arm, epoch=20, updates=UPDATES,
                    checkpoint_sha256=sha(checkpoint_path), historical_VAL_opened=True)
            result_rows.append(metrics)
            seed_metrics[arm] = metrics
            # Report fixed-input model parameter count and single-image MACs for every arm.
            fixed_image = next(iter(loader))[1][:1].to(device)
            if arm in ("B", "M"):
                fixed_feature = feature_rows[:1]
                parameters, macs = calculate_macs(model, fixed_image, fixed_feature)
            else:
                native_model = SimpleNamespace(core=core)
                parameters, macs = calculate_macs(native_model, fixed_image)
            uses_dino = arm in ("B", "M")
            cost_rows.append(dict(seed=seed, arm=arm,
                student_parameters=int(parameters),
                DINO_encoder_parameters=dino_parameters if uses_dino else 0,
                total_parameters=int(parameters) + (dino_parameters if uses_dino else 0),
                trainable_parameters=int(read_json(output / f"finetune_seed{seed}" / arm / "training_audit.json")[
                    "trainable_parameters"]) if arm in NEW_ARMS else int(
                    read_json(history_paths(repeat, multi, seed)[arm] / "training_audit.json")["trainable_count"]),
                student_MACs_per_image=int(macs),
                DINO_encoder_MACs_per_image=dino_macs if uses_dino else 0,
                total_MACs_per_image=int(macs) + (dino_macs if uses_dino else 0),
                cost_definition=json.dumps(dino_cost_definition, sort_keys=True)))
            del model, packed
            torch.cuda.empty_cache()
        for metric in ("Overall", "Macro_F1", "Balanced", "Worst", "Concept_Accuracy", "Concept_Macro_F1"):
            no_dino = seed_metrics["F0+C3T"][metric] - seed_metrics["F0"][metric]
            with_dino = seed_metrics["M"][metric] - seed_metrics["B"][metric]
            interaction_rows.append(dict(seed=seed, metric=metric,
                gain_without_DINO=no_dino, gain_with_DINO=with_dino,
                interaction=with_dino - no_dino))
    per_seed = output / "per_seed_metrics.csv"
    write_csv(per_seed, result_rows)
    write_csv(output / "interaction_per_seed.csv", interaction_rows)
    write_csv(output / "compute_costs.csv", cost_rows)
    write_json(output / "FINAL_P2_COMPLETE.json", dict(status="COMPLETE", protocol=PROTOCOL,
        val_images=1198, endpoints=16, interaction_sha256=sha(output / "interaction_per_seed.csv"),
        compute_costs_sha256=sha(output / "compute_costs.csv"), validation_used_for_selection=False,
        historical_VAL_metrics_reused_for_B_M=True, TEST_opened=False, overlap=overlap))
    guard.clean()
    return result_rows, interaction_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "check", "train", "evaluate", "all"),
                        default="preflight")
    parser.add_argument("--run-tag", default="native_factorial_v1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", choices=("all", "0", "1", "2", "3"), default="all")
    parser.add_argument("--arm", choices=("all", *NEW_ARMS), default="all")
    args = parser.parse_args()
    output = output_directory(args.run_tag)
    try:
        from multi_competitor_c3t import method as multi_method
        c, source, repeat, multi = multi_method.config()
        initialize_run(output, c, source, multi)
        guard = multi_method.Guard(c, source, output, repeat, multi)
        # Reused B/M epoch-20 records are fixed historical inputs to the
        # exact-match gate, never inputs to model or checkpoint selection.
        guard.allowed.add((ROOT / "multi_competitor_c3t/runs/stagea0_ft0123/summary/VAL_metrics.csv").resolve())
        guard.allowed.add((ROOT / "c3t_finetune_seeds/runs/stagea0_ft123/evaluation/metrics.csv").resolve())
        for seed in SEEDS:
            for directory in history_paths(repeat, multi, seed).values():
                for name in ("training_audit.json", "model_epoch20.pt", "batch_receipts.csv"):
                    guard.allowed.add((directory / name).resolve())
        rows, labels, legal, targets, names, attribute, metadata, cache, cache_audit, inputs = \
            multi_method.data_bundle(output, c, source, repeat, multi, guard)
        reused = verify_reused_arms(output, repeat, multi, inputs)
        write_csv(output / "REUSED_B_M_ENDPOINTS.csv", reused)
        guard.clean()
        data = (rows, labels, legal, targets, attribute, cache, inputs)
        if args.stage == "preflight":
            print("P2_TRAIN_ONLY_HISTORY_MATCH_PASS", "reuse=B/M", "rerun=F0/F0+C3T",
                  "VAL/TEST unopened", flush=True)
            return 0
        import torch
        require(torch.cuda.is_available() and args.device.startswith("cuda"),
                "owner CUDA device is required for P2 check/train/evaluation")
        device = torch.device(args.device)
        torch.cuda.set_device(device)
        if args.stage in ("check", "all"):
            run_check(output, c, source, repeat, multi, data, device)
        if args.stage in ("train", "all"):
            gate = read_json(output / "TECHNICAL_CHECK_COMPLETE.json")
            require(gate["status"] == "PASS_TRAIN_ONLY_ZERO_UPDATES" and gate["protocol"] == PROTOCOL,
                    "P2 zero-update TRAIN check required before optimization")
            seeds = SEEDS if args.seed == "all" else (int(args.seed),)
            arms = NEW_ARMS if args.arm == "all" else (args.arm,)
            for seed in seeds:
                for arm in arms:
                    train_arm(output, seed, arm, c, source, repeat, multi, data, device)
            complete = all((output / f"finetune_seed{seed}" / arm / "training_audit.json").is_file()
                           for seed in SEEDS for arm in NEW_ARMS)
            if complete:
                write_json(output / "ALL_NEW_NATIVE_ENDPOINTS_COMPLETE.json", dict(
                    status="COMPLETE", endpoints=8, stagea_seed=0, seeds=list(SEEDS),
                    arms=list(NEW_ARMS), epoch=20, updates=UPDATES,
                    TEST_opened=False, VAL_opened=False))
        if args.stage in ("evaluate", "all"):
            write_json(output / "P2_RESULTS_PREPARED.json", dict(
                status="READY_FOR_FIXED_EVALUATION", reused_history=sha(output / "HISTORY_REUSE_AUDIT.json"),
                new_endpoints=sha(output / "ALL_NEW_NATIVE_ENDPOINTS_COMPLETE.json"),
                VAL_opened=False, TEST_opened=False))
            evaluate_all(output, c, source, repeat, multi, rows, names, guard, device)
        return 0
    except BaseException as error:
        write_json(output / ("FAIL_" + args.stage + "_" + str(time.time_ns()) + ".json"),
            dict(status="STOPPED", error=repr(error), traceback=traceback.format_exc(),
                 may_have_opened_VAL=args.stage == "evaluate", TEST_opened=False,
                 recovery="resume only matching immutable source/config epoch checkpoint"))
        raise


def run_check(output, c, source, repeat, multi, data, device):
    import torch
    from concept_consistent_reweight.native import restore_clean, configure_student, native_forward
    from concept_consistent_reweight.data import TrainViews, training_loader
    from multi_competitor_c3t.objective import evidence, route_gate

    rows, labels, legal, targets, attribute, cache, inputs = data
    model, _ = restore_clean(c, source, 0, device)
    configure_student(model)
    wrapped = SimpleNamespace(core=model)
    teacher, original = restore_clean(c, source, 0, device)
    schedule, _, _ = inputs[0]
    dataset = TrainViews(rows, labels, legal, targets, c, 0)
    attr = {key: torch.from_numpy(value).to(device) for key, value in attribute.items()}
    support_count, support_rank = 0, np.zeros(3, dtype=np.int64)
    route = None
    capture = ContextCapture(model)
    try:
        for batch in training_loader(dataset, schedule[0], 1, c):
            indices = batch["index"].numpy()
            n = len(indices)
            images = torch.cat((batch["primary"], batch["secondary"]), 0).to(device)
            y, permission, concept = batch["y"].to(device), batch["L"].to(device), batch["c"].to(device)
            values = capture.forward(model, images, native_forward)
            bundle = evidence(wrapped, values, y, concept, permission, attr, k=3)
            support_count += bundle["count"]
            support_rank += bundle["mask"].sum((0, 2)).detach().cpu().numpy()
            if route is None and bundle["count"]:
                named = [("core." + name, value) for name, value in model.named_parameters()
                         if value.requires_grad]
                route = route_gate(wrapped, values, y, bundle, named, "M")
        require(support_count > 0 and route is not None, "fixed Top-3 support is empty on TRAIN; STOP")
        require(all(parameter.grad is None for parameter in model.parameters()),
                "P2 zero-update route check accumulated parameter gradients")
    finally:
        capture.close()
    record = dict(status="PASS_TRAIN_ONLY_ZERO_UPDATES", protocol=PROTOCOL,
        support_triples_first_epoch=support_count, support_by_rank=support_rank.tolist(),
        C3T_gradient_route=route, optimizer_updates=0, VAL_opened=False, TEST_opened=False)
    write_json(output / "TECHNICAL_CHECK_COMPLETE.json", record)
    del model, teacher
    torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
