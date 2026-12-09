"""CS-HVA and small shared I/O helpers. No model/data work on import."""
from pathlib import Path
import csv
import hashlib
import json
import os
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = "cs-hva-cub-seed0-fixed-v1"
PREFIXES = ("concept_context_generators.", "concept_prob_generators.", "c2y_model.")
PINS = {
    "concept_consistent_reweight/native.py": "90ae8cc97e1a220dc01d54f4413190a0b256c7801d508afc2556e51b2d834740",
    "concept_consistent_reweight/data.py": "36827b68790d51623c84965d36fa045bd49e98a791f94f22dc1d95328774ce10",
    "concept_consistent_reweight/audit.py": "1a7aca931a1c4bef6bd795a4221044c02cbeb1c3d594ed4d379efcb07638a1d3",
    "concept_consistent_reweight/run.py": "8ac8742e8ab248e0111e1e058a0a6ed948cdc8406a091b9cbc4548f461ac6081",
    "concept_consistent_reweight/evaluation.py": "b5ab8bb934a562b7903588856d54f9ed443c179bc798efbf01ec6935208be1fb",
    "concept_consistent_reweight/reference/F0_protocol.json": "496dd3184b311ffb50828c94eddce5b73bb526e0b939562a691656f16c7aa753",
    "concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/training_audit.json": "2c1ab582b6556fb33aea4d81059c1c38ad7a4dd3da19dce3014b3a190ba0c33c",
    "models/sscbm.py": "b392ce469babdc23f73e6d5a4d9d29badb8ce7a20966dc5d1e57ef5ef8a06bac",
    "models/cbm.py": "b146fcf94803bf7612b5404a2982a7455ccda1b2db7a7011c4da0e4f88a59d3e",
    "clean_baseline/sscbm.py": "8614a9d8cafd359401611c0a197c72e81ba1c0ccdf6c431d93072e4a959db924",
    "clean_baseline/cub.py": "72cf9ab49cf1175d4fa8486ee55ef1d6323a877b5e32812efb3490305d674f44",
    "train/utils.py": "c9339ad0aded2f24008906945456e6eaf02378ae36423fd13e2d710d14664411",
    "utils.py": "d9de9b9e434773f4834f3902ff736c1b739c1b951c2ddd16cb7fed2ea19b0756",
    "cem/cem/metrics/accs.py": "09a0719c75f3db4dbc20f82468273f80aaca3a963d6495a67152d35ecd85d358",
}


def require(condition, message):
    if not bool(condition):
        raise RuntimeError("CS-HVA STOP: " + message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def json_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def csv_new(path, records):
    records = iter(records)
    first = next(records, None)
    require(first is not None, "empty CSV without schema: " + str(path))
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(records)


def npz_new(path, **arrays):
    import numpy as np
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def configure_paths(run_tag=None, run_dir=None):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "cem"))
    if run_dir is None:
        if run_tag:
            require(len(run_tag) <= 64 and all(c.isascii() and (c.isalnum() or c in "_-") for c in run_tag),
                    "run-tag must be a simple new output name")
        output = PACKAGE / "runs" / ("seed0" + ("_" + run_tag if run_tag else ""))
    else:
        output = Path(run_dir)
        if not output.is_absolute():
            output = ROOT / output
    output = output.resolve()
    require(output.parent == (PACKAGE / "runs").resolve(), "run must be a child of cs_hva/runs")
    if run_dir is not None:
        require((output / "PREPARED.json").is_file(), "missing prepared run")
    output.mkdir(parents=True, exist_ok=True)
    for variable, name in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"),
                           ("XDG_CACHE_HOME", "xdg"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TMPDIR", "tmp")):
        path = output / ".cache" / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    return output


def load_protocol():
    for relative, expected in PINS.items():
        require(sha(ROOT / relative) == expected, "authenticated F0 source changed: " + relative)
    baseline = read_json(ROOT / "concept_consistent_reweight/reference/F0_protocol.json")
    config = read_json(PACKAGE / "protocol.json")
    changed = {"protocol", "arms", "secondary_augmentation"}
    require(all(config.get(k) == v for k, v in baseline.items() if k not in changed), "F0 baseline contract changed")
    extra = dict(protocol=PROTOCOL, seed=0, arms=["A", "B", "C"], execution_order=["C", "B", "A"],
        auxiliary_weight=.25, alpha=.75, stable_probability_tolerance=.1, max_selected_slots=12,
        selection_source="online_C_student_trace_replayed_by_B", random_slot_seed=730091,
        slot_ties="stable_lowest_concept_index", no_eligible_fallback="secondary_native_z_for_the_same_image",
        steps_per_epoch=75, total_steps_per_arm=1500,
        concept_metric_permission="explicit_owner_opt_in_after_all_three_arms_only")
    require(all(config.get(k) == v for k, v in extra.items()), "fixed CS-HVA setting changed")
    require(config["secondary_augmentation"] == dict(same_primary_center_crop=True, flip_p=.5, affine_degrees=5,
        affine_translate=[.02, .02], affine_scale=[.98, 1.02], affine_interpolation="BILINEAR", affine_fill=[128, 128, 128]),
        "fixed mild view changed")
    reference = config["historical_F0"]
    require(reference == dict(
        checkpoint="concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt",
        checkpoint_sha256="95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5",
        protocol="concept-consistent-reweight-cub-fixed-v1",
        training_audit="concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/training_audit.json",
        training_audit_sha256="2c1ab582b6556fb33aea4d81059c1c38ad7a4dd3da19dce3014b3a190ba0c33c",
        predictions="concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0_VAL_predictions.npz",
        predictions_sha256="89661f3c46c41d060e6c63e22cf50bf3afbdf76fbb51bdfb76e44984ef4490ce"),
        "wrong historical ordinary F0")
    require(config["decision"] == dict(C_minus_A_Overall_pp_strict_min=0, C_minus_B_Overall_pp_strict_min=0,
        C_minus_A_Macro_F1_pp_strict_min=0, C_minus_B_Macro_F1_pp_strict_min=0,
        C_minus_F0_Overall_pp_min=1, C_minus_F0_Macro_F1_pp_strict_min=0, no_search_on_failure=True),
        "registered decision rule changed")
    require(set(config) == set(baseline) | set(extra) | {"historical_F0", "decision"}, "undeclared configuration key")
    require((config["train_count"] + 63) // 64 == 75 and config["epochs"] * 75 == 1500, "wrong update budget")
    return config, config["seed_sources"]["0"]


def sources():
    paths = [ROOT / name for name in PINS]
    paths += [PACKAGE / name for name in ("train.py", "method.py", "protocol.json", "evaluate.py", "README_RUN_BY_OWNER.md")]
    return {path.relative_to(ROOT).as_posix(): sha(path) for path in paths}


def training_sources(identities):
    return {k: v for k, v in identities.items() if k not in
            {"cs_hva/evaluate.py", "cs_hva/README_RUN_BY_OWNER.md"}}


def snapshot(output, identities):
    for relative, expected in identities.items():
        require(sha(ROOT / relative) == expected, "source changed before snapshot")
        target = output / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write((ROOT / relative).read_bytes())


class AccessGuard:
    def __init__(self, config, source, output):
        self.output = output.resolve()
        self.phase, self.images, self.events = "TRAIN_ONLY", set(), []
        self.image_root = (ROOT / config["images"]).resolve()
        self.always = {(ROOT / config["train"]).resolve(), (ROOT / config["image_reference"]).resolve(),
            (ROOT / source["checkpoint"]).resolve(), (ROOT / source["provenance"]).resolve(),
            (ROOT / source["permission_reference"]).resolve(),
            (ROOT / "concept_consistent_reweight/reference/F0_protocol.json").resolve(),
            (ROOT / config["historical_F0"]["training_audit"]).resolve()}
        self.evaluation = {(ROOT / config["val"]).resolve(), (ROOT / source["reference_predictions"]).resolve(),
            (ROOT / config["historical_F0"]["checkpoint"]).resolve(),
            (ROOT / config["historical_F0"]["predictions"]).resolve()}
        sys.addaudithook(self.audit)

    def deny(self, path, reason):
        self.events.append(dict(path=str(path), reason=reason))
        raise PermissionError("CS-HVA access denied: " + str(path) + " " + reason)

    def audit(self, event, args):
        if event in {"socket.connect", "socket.getaddrinfo"}:
            raise PermissionError("No network access")
        if event != "open" or not args or isinstance(args[0], int):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode = args[1] if len(args) > 1 else ""
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool(
            flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing:
            if path != Path(os.devnull) and not path.is_relative_to(self.output):
                self.deny(path, "write outside isolated run")
            return
        if path.is_relative_to(self.output) or path in self.always:
            return
        if path in self.evaluation:
            if self.phase != "EVALUATION_ONLY":
                self.deny(path, "VAL/historical model before all training")
            return
        if path.is_relative_to(self.image_root):
            if path not in self.images:
                self.deny(path, "image outside registered TRAIN/authorized final VAL")
            return
        if not path.is_relative_to(ROOT):
            return
        relative = path.relative_to(ROOT)
        if path.suffix.lower() in {".py", ".pyc", ".so", ".yaml", ".yml"}:
            return
        if path.is_relative_to(ROOT / "data") or path.suffix.lower() in {".pt", ".pth", ".pkl", ".npz"} \
                or "runs" in relative.parts or relative.parts[0] in {
                    "diagnostic_results", "generated_data", "final_evaluation_results", "synthesis_gradient_final"}:
            self.deny(path, "unregistered data/checkpoint/history")

    def clean(self):
        require(not self.events, "access violation occurred")


def rng_digest(device):
    import numpy as np
    import torch
    from concept_consistent_reweight.audit import array_sha, tensor_sha
    digest = hashlib.sha256(repr(random.getstate()).encode())
    state = np.random.get_state()
    digest.update(state[0].encode())
    digest.update(array_sha(state[1]).encode())
    digest.update(repr(state[2:]).encode())
    digest.update(tensor_sha(torch.random.get_rng_state()).encode())
    digest.update(tensor_sha(torch.cuda.get_rng_state(device)).encode())
    return digest.hexdigest()


def native_outputs(model, images):
    """F0 native_forward arithmetic, exposing the contexts needed by the requested mechanism."""
    import torch
    with torch.no_grad():
        features = model.pre_concept_model(images)
    probabilities, contexts = [], []
    for k, generator in enumerate(model.concept_context_generators):
        context = generator(features)
        probability = model.concept_prob_generators[0 if model.shared_prob_gen else k]
        contexts.append(context.unsqueeze(1))
        probabilities.append(model.sigmoid(probability(context)))
    p, contexts = torch.cat(probabilities, -1), torch.cat(contexts, 1)
    positive, negative = contexts[:, :, :model.emb_size], contexts[:, :, model.emb_size:]
    z = model.compute_concept_embedding(positive, negative, p)
    _, logits = model.predict_task_from_concept_embedding(z)
    require(z.shape[1:] == (112, 32) and logits.shape[1] == 200, "not the original native classifier")
    return dict(p=p, positive=positive, negative=negative, z=z, logits=logits)


def select_hard_slots(model, outputs, labels, config):
    """Selection is detached; selected z blocks will be gathered from the LIVE student graph."""
    import torch
    n = len(labels)
    with torch.no_grad():
        p, z, logits = outputs["p"].detach(), outputs["z"].detach(), outputs["logits"].detach()
        other = logits[:n].clone()
        other[torch.arange(n, device=labels.device), labels] = -torch.inf
        rival = other.argmax(1)
        weight = model.c2y_model[0].weight.detach().reshape(200, 112, 32)
        contribution = ((weight[labels] - weight[rival]) * (z[n:] - z[:n])).sum(-1)
        require(torch.isfinite(contribution).all(), "nonfinite concept contribution")
        stable = (p[:n] - p[n:]).abs() <= config["stable_probability_tolerance"]
        eligible = stable & (contribution < 0)
        score = torch.where(eligible, contribution, torch.full_like(contribution, torch.inf))
        indices = torch.argsort(score, dim=1, stable=True)[:, :config["max_selected_slots"]]
        selected = torch.zeros_like(stable)
        selected.scatter_(1, indices, eligible.gather(1, indices))
        require(not (selected & ~eligible).any(), "selected an unstable or nonnegative slot")
    return dict(stable=stable, eligible=eligible, selected=selected, count=selected.sum(1),
                rival=rival, contribution=contribution)


def random_slot_mask(stable, counts, indices, epoch, config, device):
    """Private per-image RNG; never advances the training/augmentation RNG stream."""
    import numpy as np
    import torch
    pool, amount = stable.cpu().numpy(), counts.cpu().numpy()
    selected = np.zeros_like(pool)
    for row, index in enumerate(indices):
        generator = np.random.RandomState(config["random_slot_seed"] + (epoch - 1) * config["train_count"] + int(index))
        choices = np.flatnonzero(pool[row])
        require(0 <= int(amount[row]) <= min(len(choices), config["max_selected_slots"]), "invalid shared slot budget")
        selected[row, generator.choice(choices, int(amount[row]), replace=False)] = True
    result = torch.as_tensor(selected, device=device)
    require(torch.equal(result.sum(1), counts) and not (result & ~stable).any(), "B/C pool or count mismatch")
    return result


def auxiliary_branch(model, outputs, labels, arm, selection, config, random_mask=None):
    import torch
    n = len(labels)
    a, b = outputs["z"][:n], outputs["z"][n:]
    if arm == "A":
        selected = torch.zeros((n, 112), dtype=torch.bool, device=a.device)
        active = torch.zeros(n, dtype=torch.bool, device=a.device)
        auxiliary = b
    else:
        selected = selection["selected"] if arm == "C" else random_mask
        require(selected is not None and not selected.requires_grad, "missing/differentiable auxiliary mask")
        active = selected.any(1)
        mixture = a + config["alpha"] * selected[:, :, None] * (b - a)
        auxiliary = torch.where(active[:, None, None], mixture, b)
    _, logits = model.predict_task_from_concept_embedding(auxiliary)
    if arm == "A":
        with torch.no_grad():
            torch.testing.assert_close(logits, outputs["logits"][n:], atol=.0003, rtol=.00001)
    if arm == "C" and bool(active.any()):
        with torch.no_grad():
            rival = selection["rival"]
            positions = torch.arange(n, device=a.device)
            observed = (logits[positions, labels] - logits[positions, rival]) - (
                outputs["logits"][positions, labels] - outputs["logits"][positions, rival])
            expected = config["alpha"] * (selection["contribution"] * selected).sum(1)
            torch.testing.assert_close(observed[active], expected[active], atol=.0003, rtol=.0001)
            require((selection["contribution"][selected] < 0).all(), "C is not negative-contribution selection")
    return logits, selected, active


def gradient_probes(model, outputs, auxiliary_ce, labels, targets, legal, named, arm, active):
    """Read-only VJPs BEFORE retaining p/z gradients and before the unique optimizer backward."""
    import torch
    from torch.nn import functional as F
    from concept_consistent_reweight.native import group_gradient_norms
    n = len(labels)
    p, z = outputs["p"], outputs["z"]
    requested = [p, z, outputs["positive"], outputs["negative"]] + [param for _, param in named]
    gradients = torch.autograd.grad(auxiliary_ce, requested, retain_graph=True, allow_unused=False)
    require(all(torch.isfinite(g).all() for g in gradients), "nonfinite auxiliary gradient")
    groups = group_gradient_norms(named, gradients[4:])
    require(all(value > 0 for value in groups.values()) and gradients[1][n:].norm() > 0,
            "auxiliary CE has no effective native generator/head/secondary gradient")
    if arm in {"B", "C"} and bool(active.any()):
        require(gradients[1][:n][active].norm() > 0, "active mixed samples lost primary-z gradients")
    if arm == "A" or not bool(active.any()):
        require((gradients[1][:n] == 0).all(), "secondary-only fallback unexpectedly uses primary z")
    bce = F.binary_cross_entropy(p[:n][legal], targets[legal]) if bool(legal.any()) else p[:n].sum() * 0
    bce_gradient, = torch.autograd.grad(bce, p, retain_graph=True)
    allowed = torch.zeros_like(p, dtype=torch.bool)
    allowed[:n] = legal[:, None]
    require(torch.isfinite(bce_gradient).all() and (bce_gradient[~allowed] == 0).all(),
            "concept BCE escaped legal primary TRAIN-L")
    require(all(parameter.grad is None for _, parameter in named), "VJP probe accumulated parameter gradients")
    return dict(arm=arm, auxiliary_group_norms=groups, primary_z_norm=float(gradients[1][:n].norm()),
        secondary_z_norm=float(gradients[1][n:].norm()), probability_norm=float(gradients[0].norm()),
        positive_context_norm=float(gradients[2].norm()), negative_context_norm=float(gradients[3].norm()),
        concept_BCE_U_secondary_gradient_max=0., probe_added_optimizer_steps=0)
