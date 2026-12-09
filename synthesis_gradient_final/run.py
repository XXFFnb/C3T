"""User-run only. Prepare legal sources, regenerate exact legacy CE inputs, analyze.

No optimizer, parameter update, VAL/TEST loader, legacy feature loader or training.
The assistant must not execute this module, including --help or syntax checks.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
import traceback

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
OUT = PACKAGE / "runs" / "seed0"


def require(condition, message):
    if not condition:
        raise RuntimeError("FINAL SYNTHESIS STOP: " + message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows):
    require(bool(rows), "empty CSV: " + str(path))
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class AccessGuard:
    """Accidental-access guard, not a security sandbox for hostile code."""

    def __init__(self, config):
        self.config = config
        self.images = set()
        self.violations = []

    def __call__(self, event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode = args[1] if len(args) > 1 else "r"
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool(
            flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        reason = None
        if writing and path.is_relative_to(ROOT) and not path.is_relative_to(OUT):
            reason = "write outside isolated output"
        if not writing and path.is_relative_to(ROOT):
            if path.suffix == ".pkl" and path != (ROOT / self.config["train"]).resolve():
                reason = "non-TRAIN pickle"
            if path.suffix in {".pt", ".pth", ".ckpt"} and path != (ROOT / self.config["checkpoint"]).resolve():
                reason = "undeclared/legacy checkpoint or payload"
            if path.suffix in {".npz", ".npy"} and not path.is_relative_to(OUT):
                reason = "external feature cache"
            if path.is_relative_to((ROOT / self.config["images"]).resolve()) and path not in self.images:
                reason = "image outside declared TRAIN manifest"
            if any(part in path.parts for part in ("generated_data", "final_evaluation_results")):
                reason = "historical synthetic/evaluation artifact"
        if reason:
            self.violations.append(dict(path=str(path), reason=reason))
            raise RuntimeError(reason + ": " + str(path))


def sources():
    paths = list(PACKAGE.glob("*.py")) + [PACKAGE / "protocol.json"]
    paths += [ROOT / name for name in (
        "models/sscbm.py", "models/cbm.py", "clean_baseline/sscbm.py",
        "train/utils.py", "utils.py", "cem/cem/metrics/accs.py")]
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}


def legal_train(config, guard):
    """Only TRAIN-L concepts are indexed; TRAIN-U concept fields are discarded."""
    import numpy as np
    provenance = read_json(ROOT / config["provenance"])
    require(provenance["status"] == "COMPLETE" and provenance["seed"] == 0
            and provenance["protocol"] == "clean-sscbm-stagea-seed0-v1"
            and provenance["completed_epochs"] == 100 and provenance["optimizer_steps"] == 7400
            and provenance["test_accessed"] is False and provenance["historical_checkpoint_loaded"] is False,
            "not the legally trained clean StageA endpoint")
    endpoint = provenance["final_checkpoint"]
    require(endpoint["path"] == config["checkpoint"] and endpoint["sha256"] == config["checkpoint_sha256"],
            "provenance/checkpoint mismatch")
    chosen = list(map(int, provenance["L_membership"]))
    require(len(chosen) == len(set(chosen)) == 600, "invalid concept-L membership")
    require(sha(ROOT / config["permission_reference"]) == config["permission_reference_sha256"],
            "permission reference changed")
    require(chosen == read_json(ROOT / config["permission_reference"])["dataset"]["chosen_global_indices"],
            "concept permission mismatch")
    require(sha(ROOT / config["train"]) == config["train_sha256"], "TRAIN split changed")
    with (ROOT / config["train"]).open("rb") as stream:
        raw = pickle.load(stream)
    require(len(raw) == 4796 and all(0 <= i < len(raw) for i in chosen), "TRAIN size/membership mismatch")
    chosen_set, rows, legal = set(chosen), [], {}
    image_root = (ROOT / config["images"]).resolve()
    for index, row in enumerate(raw):
        label = int(row["class_label"])
        old = str(row["img_path"])
        require("/images/" in old, "unrecognized CUB image path")
        relative = old.split("/images/", 1)[1]
        path = (image_root / relative).resolve()
        require(path.is_relative_to(image_root) and 0 <= label < 200, "invalid TRAIN identity")
        require(int(relative.split("/", 1)[0].split(".", 1)[0]) - 1 == label, "label/path mismatch")
        stat = path.stat()
        rows.append(dict(global_index=index, image_id=str(row["id"]), label=label,
                         physical_key=relative, path=str(path), inode=[stat.st_dev, stat.st_ino],
                         concept_L=index in chosen_set))
        if index in chosen_set:
            value = np.asarray(row["attribute_label"], dtype=np.float32)
            require(value.shape == (112,) and np.isfinite(value).all() and np.isin(value, [0, 1]).all(),
                    "invalid authorized TRAIN-L concepts")
            legal[index] = value
    del raw
    for field in ("image_id", "physical_key", "path"):
        require(len({row[field] for row in rows}) == 4796, "duplicate TRAIN identity: " + field)
    counts, first_three = Counter(), []
    for row in rows:
        label = row["label"]
        if counts[label] < 3:
            first_three.append(row["global_index"])
        counts[label] += 1
    require(chosen == first_three and set(counts) == set(range(200)), "first3/class permission mismatch")
    guard.images = {Path(row["path"]).resolve() for row in rows}
    historical = read_json(ROOT / config["image_reference"])["input_sha256"]
    for row in rows:
        row["image_sha256"] = sha(row["path"])
        require(historical.get(str(Path(row["path"]).relative_to(ROOT))) == row["image_sha256"],
                "TRAIN image bytes differ from clean StageA")
    prototypes = []
    for label in range(200):
        indices = [i for i in chosen if rows[i]["label"] == label]
        require(len(indices) == 3, "not three legal concept rows/class")
        prototypes.append(np.stack([legal[i] for i in indices]).mean(0))
    return rows, np.stack(prototypes), chosen


def prepare(config, guard):
    """Deterministic, prediction-independent identities and cost counts; no model."""
    import numpy as np
    start = time.perf_counter()
    destination = OUT / "plan"
    destination.mkdir(parents=True, exist_ok=False)
    rows, prototypes, chosen = legal_train(config, guard)
    pair_reference = read_json(ROOT / config["pair_reference"])
    require(pair_reference["rule"] == "train-only frozen-feature NN5 class overlap; exclude identical physical IDs; distance/index tie break",
            "pair reference is not the pre-existing TRAIN-only rule")
    pairs = [[int(p["target"]), int(p["base"])] for p in pair_reference["pairs"]]
    require(pairs == config["pairs_zero_based"], "TRAIN-only fixed five pairs changed")
    require(pairs == [[int(p["target"]), int(p["base"])] for p in
                     read_json(ROOT / config["provenance"])["overlap_diagnosis"]["pairs"]],
            "pairs not bound to the clean StageA provenance")
    rng = np.random.default_rng(0)
    panels, anchor_hashes, anchor_inodes = {"A": [], "B": []}, set(), set()
    prototype_hashes = {rows[i]["image_sha256"] for i in chosen}
    prototype_inodes = {tuple(rows[i]["inode"]) for i in chosen}
    for label in range(200):
        available = [r for r in rows if r["label"] == label and not r["concept_L"]]
        available = [available[int(i)] for i in rng.permutation(len(available))]
        picked = []
        for row in available:
            digest, inode = row["image_sha256"], tuple(row["inode"])
            if (digest in anchor_hashes or inode in anchor_inodes
                    or digest in prototype_hashes or inode in prototype_inodes):
                continue
            picked.append(row["global_index"])
            anchor_hashes.add(digest)
            anchor_inodes.add(inode)
            if len(picked) == 8:
                break
        require(len(picked) == 8, "insufficient identity-disjoint TRAIN-U anchors: class " + str(label))
        panels["A"].extend(picked[:4])
        panels["B"].extend(picked[4:])
    anchors = set(panels["A"] + panels["B"])
    require(not anchors.intersection(chosen), "concept prototype contributors overlap anchors")
    candidates, definitions = [], []
    for pair_id, (target, base) in enumerate(pairs):
        gap = prototypes[target].astype(np.float64) - prototypes[base]
        positive = np.flatnonzero(gap > 0)
        selected = positive[np.lexsort((positive, -gap[positive]))[:10]]
        require(len(selected) > 0, "empty original-rule positive D; do not substitute a new D")
        definition = dict(pair_id=pair_id, target=target, base=base, D=selected.tolist(),
                          rule=config["D_rule"], target_prototype=prototypes[target].tolist(),
                          base_prototype=prototypes[base].tolist(),
                          target_L=[i for i in chosen if rows[i]["label"] == target],
                          base_L=[i for i in chosen if rows[i]["label"] == base])
        definitions.append(definition)
        pools = []
        for label in (target, base):
            pool, seen_hashes, seen_inodes = [], set(), set()
            for row in rows:
                digest, inode = row["image_sha256"], tuple(row["inode"])
                if (row["label"] != label or digest in anchor_hashes or inode in anchor_inodes
                        or digest in seen_hashes or inode in seen_inodes):
                    continue
                pool.append(row["global_index"])
                seen_hashes.add(digest)
                seen_inodes.add(inode)
            pools.append(pool)
        combinations = [(t, b) for t in pools[0] for b in pools[1]
                        if rows[t]["image_sha256"] != rows[b]["image_sha256"]
                        and rows[t]["inode"] != rows[b]["inode"]]
        keep = min(config["candidate_cap_per_pair"], len(combinations))
        require(keep >= config["minimum_unique_candidates_per_pair"],
                "too few unique physical source combinations; no resampling/relaxation")
        sampled = sorted(map(int, rng.choice(len(combinations), size=keep, replace=False)))
        for index in sampled:
            t, b = combinations[index]
            candidates.append(dict(candidate_id=len(candidates), pair_id=pair_id, label=target,
                                   base_label=base, target_index=t, base_index=b))
    source_indices = sorted({c[k] for c in candidates for k in ("target_index", "base_index")})
    require(not anchors.intersection(source_indices), "source/anchor identity overlap")
    needed = sorted(anchors.union(source_indices))
    input_names = ["train", "provenance", "permission_reference", "image_reference", "pair_reference"]
    receipt = dict(protocol_sha256=sha(PACKAGE / "protocol.json"), checkpoint_sha256=config["checkpoint_sha256"],
                   input_sha256={str((ROOT / config[k]).relative_to(ROOT)): sha(ROOT / config[k]) for k in input_names},
                   source_sha256=sources(), rows=rows, panels=panels, source_indices=source_indices,
                   needed_indices=needed, candidates=candidates, D=definitions,
                   concept_L_indices=chosen, source_anchor_identity_and_bytes_disjoint=True,
                   legacy_features_loaded=False, legacy_pairs_or_quality_scores_loaded=False,
                   VAL_opened=False, TEST_opened=False, gradient_values_computed=False)
    write_json(destination / "manifest.json", receipt)
    n, a, s, d, c = len(needed), 1600, len(candidates), 3584, 200
    cost = dict(status="PLAN_ONLY_NO_MODEL_LOADED", clean_candidate_cache="ABSENT_REGENERATION_REQUIRED",
                unique_image_forwards=n, source_image_count=len(source_indices), anchor_count=a,
                anchor_panels=2, anchors_per_class_per_panel=4, prototype_GT_contributors=600,
                candidates=s, candidates_per_pair=dict(Counter(str(r["pair_id"]) for r in candidates)),
                image_forward_batches_at_batch64=(n + 63) // 64,
                extra_original_path_comparison_batches=1, extra_gradient_scope_image_forwards=1,
                optimizer_steps=0, full_spatial_synthesis_or_quality_filter_generated=False,
                approximate_native_array_bytes_fp32=n * (3 * d + 112 + c) * 4,
                synthetic_input_bytes_fp32=s * d * 4,
                raw_dot_matrix_bytes_fp64=s * a * 8,
                prohibited_dense_per_sample_gradient_bytes_fp32=s * c * (d + 1) * 4,
                dot_contraction_multiply_adds=s * a * d,
                wall_time_measured=False, wall_time_note="See COST.md; exact seconds require the user's run",
                file_preparation_seconds=time.perf_counter() - start)
    write_json(destination / "cost.json", cost)
    write_csv(destination / "candidate_identities.csv", candidates)
    print(json.dumps(cost, ensure_ascii=False, indent=2), flush=True)


def restore_model(config, device):
    import torch
    from torchvision.models import resnet34
    from clean_baseline.sscbm import CleanSSCBM
    require(sha(ROOT / config["checkpoint"]) == config["checkpoint_sha256"], "clean checkpoint SHA mismatch")
    packed = torch.load(ROOT / config["checkpoint"], map_location="cpu", weights_only=True)
    require(packed["epoch"] == 100 and packed["global_step"] == 7400
            and packed["protocol"] == "clean-sscbm-stagea-seed0-v1", "wrong StageA endpoint")
    state = packed["state_dict"]
    require(len(state) == 450 and all(isinstance(v, torch.Tensor) for v in state.values()), "incomplete clean state")

    def architecture(output_dim=None):
        require(output_dim is None, "backbone architecture changed")
        return resnet34(weights=None)

    model = CleanSSCBM(n_concepts=112, n_tasks=200, emb_size=32, c_extractor_arch=architecture,
        shared_prob_gen=True, embedding_activation="leakyrelu", training_intervention_prob=.25,
        concept_loss_weight_labeled=1, concept_loss_weight_unlabeled=.1,
        weight_loss=state["loss_concept_labeled.weight"].clone(), task_class_weights=state.get("loss_task.weight"),
        optimizer="sgd", learning_rate=.01, weight_decay=5e-6, momentum=.9)
    model.load_state_dict(state, strict=True)
    verify_state(model, state)
    require(len(model.c2y_model) == 1 and isinstance(model.c2y_model[0], torch.nn.Linear)
            and model.c2y_model[0].in_features == 3584 and model.c2y_model[0].out_features == 200,
            "factorized gradient requires the original 200 x 3584 linear head with bias")
    require(model.c2y_model[0].bias is not None, "head bias missing")
    model.eval().requires_grad_(True)
    # Match original Step3's trainable scope, then demonstrate detached CE only reaches head.
    model.pre_concept_model.requires_grad_(False)
    return model.to(device), state


def verify_state(model, state):
    import torch
    actual = model.state_dict()
    require(set(actual) == set(state), "state schema changed")
    for name, before in state.items():
        after = actual[name].detach().cpu()
        require(after.dtype == before.dtype and after.shape == before.shape and torch.equal(after, before),
                "state changed or not restored: " + name)


def transform_image(path, transform):
    from PIL import Image
    with Image.open(path) as image:
        return transform(image.convert("RGB"))


def cache_sources(model, manifest, device, batch_size):
    import numpy as np
    import torch
    from torchvision import transforms
    transform = transforms.Compose([transforms.CenterCrop(299), transforms.ToTensor(),
                                    transforms.Normalize([.5] * 3, [2.] * 3)])
    needed, buffers = manifest["needed_indices"], {k: [] for k in ("p", "pos", "neg", "z", "logits")}
    reference_max_error = 0.
    with torch.no_grad():
        for offset in range(0, len(needed), batch_size):
            indices = needed[offset:offset + batch_size]
            images = torch.stack([transform_image(manifest["rows"][i]["path"], transform) for i in indices]).to(device)
            features = model.pre_concept_model(images)
            contexts = torch.stack([module(features) for module in model.concept_context_generators], dim=1)
            p = torch.cat([model.sigmoid(model.concept_prob_generators[0](contexts[:, i])) for i in range(112)], dim=1)
            pos, neg = contexts[:, :, :32], contexts[:, :, 32:]
            z = model.compute_concept_embedding(pos, neg, p)
            _, logits = model.predict_task_from_concept_embedding(z)
            if offset == 0:
                original = model._forward(images, train=False, output_embeddings=True)
                for left, right in ((p, original[0]), (z.flatten(1), original[1]), (logits, original[3])):
                    torch.testing.assert_close(left, right, atol=3e-4, rtol=1e-5)
                    reference_max_error = max(reference_max_error, float((left - right).abs().max()))
                require(torch.equal(logits.argmax(1), original[3].argmax(1)), "native/original decisions differ")
            for name, tensor in (("p", p), ("pos", pos), ("neg", neg), ("z", z), ("logits", logits)):
                require(bool(torch.isfinite(tensor).all()), "nonfinite native cache: " + name)
                buffers[name].append(tensor.detach().cpu().numpy())
            print(f"native cache: {offset + len(indices)}/{len(needed)} TRAIN images", flush=True)
    arrays = {k: np.concatenate(v, axis=0) for k, v in buffers.items()}
    return arrays, {i: j for j, i in enumerate(needed)}, transform, reference_max_error


def build_CE_inputs(model, manifest, cache, positions, device, batch_size):
    import numpy as np
    import torch
    synthetic, logits = [], []
    with torch.no_grad():
        for candidate in manifest["candidates"]:
            t, b = positions[candidate["target_index"]], positions[candidate["base_index"]]
            mask = torch.zeros(112, 1, dtype=torch.float32)
            mask[manifest["D"][candidate["pair_id"]]["D"]] = 1
            # Same operations as Step2 mix_discriminative_embeddings, then base p.
            pos = torch.from_numpy(cache["pos"][b]) * (1 - mask) + torch.from_numpy(cache["pos"][t]) * mask
            neg = torch.from_numpy(cache["neg"][b]) * (1 - mask) + torch.from_numpy(cache["neg"][t]) * mask
            p = torch.from_numpy(cache["p"][b:b + 1])
            z = model.compute_concept_embedding(pos[None], neg[None], p)
            synthetic.append(z.flatten(1).numpy()[0])
        synthetic = np.stack(synthetic)
        for offset in range(0, len(synthetic), batch_size):
            x = torch.from_numpy(synthetic[offset:offset + batch_size]).to(device)
            logits.append(model.c2y_model(x).cpu().numpy())
    return synthetic, np.concatenate(logits)


def gradient_scope(model, manifest, xs, cache, positions, transform, device):
    """Actual autograd on the original model, not inferred trainability from names."""
    import torch
    from torch.nn import functional as F
    named = list(model.named_parameters())
    eligible = [(name, p) for name, p in named if p.requires_grad]
    first = manifest["candidates"][0]
    base_index = first["base_index"]
    with torch.no_grad():
        image = transform_image(manifest["rows"][base_index]["path"], transform)[None].to(device)
        spatial = model._forward(image, train=False, output_embeddings=True, output_feature_map=True)[-1]
    rows = []
    for definition in manifest["D"]:
        candidate = next(c for c in manifest["candidates"] if c["pair_id"] == definition["pair_id"])
        i = candidate["candidate_id"]
        x = torch.tensor(xs[i:i + 1], device=device)
        _, logits = model.predict_task_from_concept_embedding(x.reshape(1, 112, 32))
        loss = F.cross_entropy(logits, torch.tensor([candidate["label"]], device=device))
        gradients = torch.autograd.grad(loss, [p for _, p in eligible], allow_unused=True)
        norms = {}
        for (name, _), gradient in zip(eligible, gradients):
            if gradient is not None:
                require(bool(torch.isfinite(gradient).all()), "nonfinite synthetic CE gradient")
                require(name.startswith("c2y_model."), "unexpected upstream CE gradient: stop rather than claim head-only")
                norms[name] = float(gradient.double().norm())
        require(set(norms) == {"c2y_model.0.weight", "c2y_model.0.bias"}, "synthetic CE has missing head gradient")
        # A direct call to the original API proves the omitted spatial branch cannot alter CE.
        t, b = positions[candidate["target_index"]], positions[candidate["base_index"]]
        mask = torch.zeros(1, 112, 1, device=device)
        mask[:, definition["D"]] = 1
        pos = torch.tensor(cache["pos"][[b, t]], device=device)
        neg = torch.tensor(cache["neg"][[b, t]], device=device)
        mixed_pos = pos[0:1] * (1 - mask) + pos[1:2] * mask
        mixed_neg = neg[0:1] * (1 - mask) + neg[1:2] * mask
        base_p = torch.tensor(cache["p"][b:b + 1], device=device)
        with torch.no_grad():
            for features in (spatial, spatial * .5):
                _, canonical_logits = model.predict_from_features(features, mixed_pos, mixed_neg, base_p)
                torch.testing.assert_close(logits, canonical_logits, atol=3e-4, rtol=1e-5)
        # Validate factorization and its sign against actual CE and real margin gradients.
        anchor_index = manifest["panels"]["A"][4 * candidate["label"]]
        a = positions[anchor_index]
        xa = torch.tensor(cache["z"][a:a + 1].reshape(1, -1), device=device)
        ya = manifest["rows"][anchor_index]["label"]
        real_logits = model.c2y_model(xa)
        competing = real_logits.detach().clone()
        competing[0, ya] = -torch.inf
        rival = int(competing.argmax(1))
        margin = real_logits[0, ya] - real_logits[0, rival]
        head = list(model.c2y_model.parameters())
        h = torch.autograd.grad(margin, head)
        g = [gradient for (name, _), gradient in zip(eligible, gradients) if name.startswith("c2y_model.")]
        actual_dot = sum(float((left.double() * right.double()).sum()) for left, right in zip(g, h))
        residual = logits.detach().softmax(1).double()[0]
        residual[candidate["label"]] -= 1
        predicted_dot = float((residual[ya] - residual[rival]) * ((x.double() * xa.double()).sum() + 1))
        require(abs(actual_dot - predicted_dot) <= 1e-5 + 1e-4 * abs(actual_dot), "factorized dot/autograd mismatch")
        rows.append(dict(pair_id=definition["pair_id"], actual_dot=actual_dot, factorized_dot=predicted_dot,
                         head_weight_gradient_norm=norms["c2y_model.0.weight"],
                         head_bias_gradient_norm=norms["c2y_model.0.bias"],
                         eligible_parameter_tensors=len(eligible), connected_tensors=len(norms),
                         upstream_connected_tensors=0, spatial_CE_invariance=True))
    require(all(p.grad is None for _, p in named), "analysis accumulated parameter .grad")
    return rows


def analyze(config, guard, device, batch_size):
    import numpy as np
    import torch
    from .influence import compute_report
    start = time.perf_counter()
    destination = OUT / "analysis"
    destination.mkdir(parents=True, exist_ok=False)
    manifest = read_json(OUT / "plan" / "manifest.json")
    require(manifest["protocol_sha256"] == sha(PACKAGE / "protocol.json"), "protocol changed since planning")
    require(manifest["source_sha256"] == sources(), "source code changed since planning")
    for name, expected in manifest["input_sha256"].items():
        require(sha(ROOT / name) == expected, "planned input changed: " + name)
    guard.images = {Path(r["path"]).resolve() for r in manifest["rows"]}
    for row in manifest["rows"]:
        stat = Path(row["path"]).stat()
        require([stat.st_dev, stat.st_ino] == row["inode"] and sha(row["path"]) == row["image_sha256"],
                "TRAIN image identity/bytes changed after planning")
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(device)
    if device.type == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable; no implicit CPU fallback")
        device_index = device.index if device.index is not None else 0
        require(0 <= device_index < torch.cuda.device_count(), "CUDA device index out of range")
        device = torch.device("cuda", device_index)
        # is_available() does not initialize CUDA's caching allocator. The local
        # reset_peak_memory_stats implementation calls into C++ without lazy init.
        torch.cuda.init()
        torch.cuda.set_device(device)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    model, original_state = restore_model(config, device)
    checkpoint_seconds = time.perf_counter() - start
    extract_start = time.perf_counter()
    cache, positions, transform, path_error = cache_sources(model, manifest, device, batch_size)
    xs, synthetic_logits = build_CE_inputs(model, manifest, cache, positions, device, batch_size)
    image_seconds = time.perf_counter() - extract_start
    scope = gradient_scope(model, manifest, xs, cache, positions, transform, device)
    write_csv(destination / "gradient_scope.csv", scope)
    with (destination / "clean_native_cache.npz").open("xb") as stream:
        np.savez_compressed(stream, global_indices=manifest["needed_indices"], **cache)
    with (destination / "clean_CE_candidates.npz").open("xb") as stream:
        np.savez_compressed(stream, x=xs, logits=synthetic_logits,
                            labels=np.array([c["label"] for c in manifest["candidates"]]),
                            W=model.c2y_model[0].weight.detach().cpu().numpy(),
                            bias=model.c2y_model[0].bias.detach().cpu().numpy())
    report = compute_report(config, manifest, cache, positions, xs, synthetic_logits, destination)
    verify_state(model, original_state)
    require(not guard.violations, "access guard violation")
    require(sources() == manifest["source_sha256"], "source code changed during analysis")
    require(all(p.grad is None for p in model.parameters()), "parameter .grad unexpectedly populated")
    report.update(status="COMPLETE", optimizer_steps=0, model_and_BN_state_exactly_unchanged=True,
                  original_native_path_max_error=path_error, access_violations=guard.violations,
                  VAL_opened=False, TEST_opened=False, checkpoint_sha256=config["checkpoint_sha256"],
                  protocol_sha256=manifest["protocol_sha256"], plan_sha256=sha(OUT / "plan" / "manifest.json"),
                  generated_cache_sha256={p.name: sha(p) for p in destination.glob("*.npz")},
                  source_sha256=sources(), interpreter=sys.executable, torch=torch.__version__,
                  device=str(device), AMP=False, checkpoint_restore_seconds=checkpoint_seconds,
                  image_and_candidate_seconds=image_seconds, total_seconds=time.perf_counter() - start,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if str(device).startswith("cuda") else None)
    write_json(destination / "summary.json", report)
    with (destination / "RESULTS.md").open("x", encoding="utf-8") as stream:
        stream.write("# Final TRAIN-only synthesis gradient result\n\n")
        stream.write("Decision: **" + report["decision"] + "**\n\n")
        stream.write("No training or parameter update was performed. See summary.json for every fixed gate, "
                     "and crossfit_comparison.csv / class_effects.csv for matched random comparisons.\n\n")
        stream.write("TRAIN anchors were already seen by StageA. This is a local first-order estimate, "
                     "not evidence of VAL generalization or a guarantee about Adam updates.\n\n")
        stream.write("Failed gates: " + ", ".join(k for k, v in report["gates"].items() if not v) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["plan", "analyze", "all"], default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64, choices=[8, 16, 32, 64])
    parser.add_argument("--run-name", choices=["seed0", "seed0_cuda_init_repair"], default="seed0",
                        help="Output namespace only; both choices use the identical fixed seed0 protocol")
    args = parser.parse_args()
    OUT = PACKAGE / "runs" / args.run_name
    config = read_json(PACKAGE / "protocol.json")
    require(config["seed"] == 0 and config["training_enabled"] is False
            and config["VAL_access_enabled"] is False and config["TEST_access_enabled"] is False,
            "only the fixed seed0 TRAIN-only analysis is permitted")
    OUT.mkdir(parents=True, exist_ok=True)
    runtime = OUT / "runtime"
    runtime.mkdir(exist_ok=True)
    for variable in ("MPLCONFIGDIR", "TORCH_HOME", "XDG_CACHE_HOME", "TMPDIR"):
        path = runtime / variable.lower()
        path.mkdir(exist_ok=True)
        os.environ[variable] = str(path)
    guard = AccessGuard(config)
    sys.addaudithook(guard)
    try:
        if args.stage in {"plan", "all"}:
            prepare(config, guard)
        if args.stage in {"analyze", "all"}:
            analyze(config, guard, args.device, args.batch_size)
    except Exception as error:
        failure_path = OUT / ("failure_" + str(time.time_ns()) + ".json")
        write_json(failure_path, dict(status="STOPPED", decision="NO_GO_CURRENT_EVIDENCE",
                                     scientific_gradient_result_available=False,
                                     error=repr(error), traceback=traceback.format_exc(),
                                     access_violations=guard.violations, optimizer_steps=0))
        raise


if __name__ == "__main__":
    main()
