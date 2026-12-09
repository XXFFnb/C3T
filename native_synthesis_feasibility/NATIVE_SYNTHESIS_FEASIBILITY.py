"""Owner-run TRAIN-only native synthesis diagnostic. No optimizer or parameter update."""
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
PINS = {
    "concept_consistent_reweight/native.py": "90ae8cc97e1a220dc01d54f4413190a0b256c7801d508afc2556e51b2d834740",
    "concept_consistent_reweight/data.py": "36827b68790d51623c84965d36fa045bd49e98a791f94f22dc1d95328774ce10",
    "concept_consistent_reweight/audit.py": "1a7aca931a1c4bef6bd795a4221044c02cbeb1c3d594ed4d379efcb07638a1d3",
    "concept_consistent_reweight/run.py": "8ac8742e8ab248e0111e1e058a0a6ed948cdc8406a091b9cbc4548f461ac6081",
    "concept_consistent_reweight/reference/F0_protocol.json": "496dd3184b311ffb50828c94eddce5b73bb526e0b939562a691656f16c7aa753",
    "models/sscbm.py": "b392ce469babdc23f73e6d5a4d9d29badb8ce7a20966dc5d1e57ef5ef8a06bac",
    "models/cbm.py": "b146fcf94803bf7612b5404a2982a7455ccda1b2db7a7011c4da0e4f88a59d3e",
    "clean_baseline/sscbm.py": "8614a9d8cafd359401611c0a197c72e81ba1c0ccdf6c431d93072e4a959db924",
    "clean_baseline/cub.py": "72cf9ab49cf1175d4fa8486ee55ef1d6323a877b5e32812efb3490305d674f44",
    "train/utils.py": "c9339ad0aded2f24008906945456e6eaf02378ae36423fd13e2d710d14664411",
    "utils.py": "d9de9b9e434773f4834f3902ff736c1b739c1b951c2ddd16cb7fed2ea19b0756",
    "cem/cem/metrics/accs.py": "09a0719c75f3db4dbc20f82468273f80aaca3a963d6495a67152d35ecd85d358",
}
PREFIXES = ("concept_context_generators.", "concept_prob_generators.", "c2y_model.")


def require(condition, message):
    if not bool(condition):
        raise RuntimeError("NATIVE FEASIBILITY STOP: " + message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def csv_new(path, records):
    records = iter(records)
    first = next(records, None)
    require(first is not None, "empty CSV without schema: " + str(path))
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "xt", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(records)


def npz_new(path, **values):
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **values)


class TrainOnlyGuard:
    """Deny VAL/TEST, old predictions/features, extra checkpoints, and writes outside this run."""
    def __init__(self, config, source, output):
        self.output, self.images = output.resolve(), set()
        self.events = []
        self.allowed = {
            (ROOT / config["train"]).resolve(), (ROOT / config["image_reference"]).resolve(),
            (ROOT / source["checkpoint"]).resolve(), (ROOT / source["provenance"]).resolve(),
            (ROOT / source["permission_reference"]).resolve(),
            (ROOT / "concept_consistent_reweight/reference/F0_protocol.json").resolve(),
        }
        self.image_root = (ROOT / config["images"]).resolve()
        sys.addaudithook(self.audit)

    def reject(self, path, action):
        self.events.append(dict(path=str(path), action=action))
        raise PermissionError("TRAIN-only diagnostic access denied: " + str(path))

    def audit(self, event, args):
        if event in {"socket.connect", "socket.getaddrinfo"}:
            raise PermissionError("No network access in fixed diagnostic")
        if event != "open" or not args or isinstance(args[0], int):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode = args[1] if len(args) > 1 else ""
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        writing = (isinstance(mode, str) and any(x in mode for x in "wax+")) or bool(
            flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing:
            if path != Path(os.devnull) and not path.is_relative_to(self.output):
                self.reject(path, "WRITE")
            return
        if path.is_relative_to(self.output) or path in self.allowed:
            return
        if path.is_relative_to(self.image_root):
            if path not in self.images:
                self.reject(path, "NON_TRAIN_IMAGE")
            return
        if not path.is_relative_to(ROOT):
            return
        relative = path.relative_to(ROOT)
        if path.suffix.lower() in {".py", ".pyc", ".so", ".yaml", ".yml"}:
            return
        if (path.is_relative_to(ROOT / "data") or path.suffix.lower() in {".pt", ".pth", ".pkl", ".npz"}
                or "runs" in relative.parts or relative.parts[0] in {
                    "diagnostic_results", "generated_data", "final_evaluation_results", "synthesis_gradient_final"}):
            self.reject(path, "UNREGISTERED_DATA_OR_MODEL")


def read_protocol():
    with (PACKAGE / "FEASIBILITY_PROTOCOL.json").open(encoding="utf-8") as stream:
        protocol = json.load(stream)
    require(protocol["protocol"] == "native-target-anchored-feasibility-seed0-v1", "wrong protocol")
    fixed = dict(seed=0, alpha=.25, top_k=10, source_images_per_class=4, anchor_panels=2,
                 anchors_per_class_per_panel=4, random_concept_repeats=5,
                 source_partition_seed=601103, random_mask_seed=601109,
                 image_batch_size=64, gradient_batch_size=32, contraction_block=64,
                 bootstrap_seed=601117, bootstrap_repeats=2000, parameter_updates=0,
                 numeric_resolution_safety_factor=10)
    require(all(protocol.get(k) == v for k, v in fixed.items()), "registered fixed setting changed")
    require(sha(ROOT / protocol["F0_reference_protocol"]) == protocol["F0_reference_protocol_sha256"],
            "F0 protocol identity mismatch")
    with (ROOT / protocol["F0_reference_protocol"]).open(encoding="utf-8") as stream:
        config = json.load(stream)
    source = config["seed_sources"]["0"]
    require(source["checkpoint"] == protocol["checkpoint"]
            and source["checkpoint_sha256"] == protocol["checkpoint_sha256"], "wrong C0 identity")
    require(config["train_count"] == 4796 and config["concept_L_count"] == 600
            and config["epochs"] == 20 and config["batch_size"] == 64
            and config["bce_views"] == "unweighted_primary_L_only", "actual F0 contract changed")
    return protocol, config, source


def snapshot(output):
    hashes = {}
    for relative, expected in PINS.items():
        actual = sha(ROOT / relative)
        require(actual == expected, "historically recorded source SHA mismatch: " + relative)
        hashes[relative] = actual
    for path in sorted(PACKAGE.iterdir()):
        if path.suffix in {".py", ".json", ".md"}:
            hashes[path.relative_to(ROOT).as_posix()] = sha(path)
    for relative in hashes:
        destination = output / "source_snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / relative).read_bytes())
    json_new(output / "source_sha256.json", hashes)
    return hashes


def partitions(rows, labels, protocol, output):
    hosts, donors, panels, references = [], [], [[], []], {}
    manifest = []
    used_hashes = set()
    for y in range(200):
        indices = np.flatnonzero(labels == y)
        order = np.random.RandomState(protocol["source_partition_seed"] + y).permutation(indices)
        unique, local = [], set()
        for index in order:
            key = rows[int(index)]["image_sha256"]
            if key not in local:
                unique.append(int(index))
                local.add(key)
        require(len(unique) >= 14, "class needs 4 sources, 8 anchors and >=2 residual physical images: " + str(y))
        selected = unique[:12]
        for index in selected:
            key = rows[index]["image_sha256"]
            require(key not in used_hashes, "physical image overlaps diagnostic classes/panels")
            used_hashes.add(key)
        cls_hosts = selected[:4]
        hosts.extend(cls_hosts)
        donors.extend(cls_hosts[1:] + cls_hosts[:1])
        for panel in range(2):
            panels[panel].extend(selected[4 + panel * 4:8 + panel * 4])
        references[y] = unique[12:]
        for role, group in [("source", cls_hosts), ("anchor_panel0", selected[4:8]),
                            ("anchor_panel1", selected[8:12]), ("distance_reference", unique[12:])]:
            for index in group:
                manifest.append(dict(role=role, class_id=y, global_index=index,
                                     image_id=rows[index]["image_id"], physical_key=rows[index]["physical_key"],
                                     image_sha256=rows[index]["image_sha256"]))
    require(len(hosts) == 800 and all(labels[i] == labels[j] and i != j
                                    and rows[i]["image_sha256"] != rows[j]["image_sha256"]
                                    for i, j in zip(hosts, donors)), "invalid same-class pairing")
    source_hashes = {rows[i]["image_sha256"] for i in hosts}
    all_anchor_hashes = [{rows[i]["image_sha256"] for i in p} for p in panels]
    require(not source_hashes & (all_anchor_hashes[0] | all_anchor_hashes[1])
            and not all_anchor_hashes[0] & all_anchor_hashes[1], "source/anchor physical overlap")
    references = {y: [i for i in indices if rows[i]["image_sha256"] not in used_hashes]
                  for y, indices in references.items()}
    require(all(len(indices) >= 2 for indices in references.values()), "distance reference overlaps diagnostic identities")
    manifest = [r for r in manifest if r["role"] != "distance_reference" or r["image_sha256"] not in used_hashes]
    csv_new(output / "TRAIN_partition_manifest.csv", manifest)
    plan = dict(host=np.asarray(hosts, np.int64), donor=np.asarray(donors, np.int64),
                anchors=np.asarray(panels, np.int64), references=references)
    npz_new(output / "physical_partition_plan.npz", host=plan["host"], donor=plan["donor"], anchors=plan["anchors"])
    return plan


def native_from_features(model, features):
    contexts, probabilities = [], []
    for k, generator in enumerate(model.concept_context_generators):
        context = generator(features)
        prob_generator = model.concept_prob_generators[0 if model.shared_prob_gen else k]
        contexts.append(context.unsqueeze(1))
        probabilities.append(model.sigmoid(prob_generator(context)))
    context, p = torch.cat(contexts, 1), torch.cat(probabilities, -1)
    z = model.compute_concept_embedding(context[:, :, :32], context[:, :, 32:], p)
    _, logits = model.predict_task_from_concept_embedding(z)
    return p, z, logits


def cache_native(model, rows, config, protocol, device, output):
    from torch.utils.data import DataLoader
    from concept_consistent_reweight.data import EvalImages
    loader = DataLoader(EvalImages(rows, config), batch_size=64, shuffle=False, num_workers=0,
                        generator=torch.Generator().manual_seed(601121))
    cache = {key: [] for key in ("features", "p", "z", "logits")}
    path_errors = []
    with torch.no_grad():
        for batch, (indices, images) in enumerate(loader):
            require(indices.tolist() == list(range(batch * 64, batch * 64 + len(images))), "image order drift")
            images = images.to(device)
            features = model.pre_concept_model(images)
            p, z, logits = native_from_features(model, features)
            require(all(torch.isfinite(v).all() for v in (features, p, z, logits)), "invalid native output")
            if batch == 0:
                original = model._forward(images, train=False, output_embeddings=True)
                torch.testing.assert_close(p, original[0], atol=config["replay_p_atol"], rtol=0)
                torch.testing.assert_close(z.flatten(1), original[1], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(logits, original[3], atol=config["replay_logits_atol"],
                                           rtol=config["replay_logits_rtol"])
                require(torch.equal(logits.argmax(1), original[3].argmax(1)), "original/native top1 mismatch")
                path_errors.append(float((logits - original[3]).abs().max()))
            for key, value in zip(cache, (features, p, z, logits)):
                cache[key].append(value.cpu().numpy())
            if (batch + 1) % 10 == 0 or batch + 1 == len(loader):
                print("TRAIN_NATIVE", min((batch + 1) * 64, len(rows)), "/", len(rows), flush=True)
    cache = {key: np.concatenate(values) for key, values in cache.items()}
    require(cache["z"].shape == (4796, 112, 32) and cache["features"].shape == (4796, 1000),
            "native cache shape mismatch")
    npz_new(output / "fresh_C0_TRAIN_native.npz", **cache)
    return cache, path_errors


def strongest(logits, labels):
    other = logits.copy()
    other[np.arange(len(labels)), labels] = -np.inf
    return other.argmax(1).astype(np.int64)


def construct_masks(model, cache, labels, plan, protocol, output):
    host, donor = plan["host"], plan["donor"]
    y = labels[host]
    rival = strongest(cache["logits"][host], y)
    w = model.c2y_model[0].weight.detach().cpu().double().numpy().reshape(200, 112, 32)
    difference = cache["z"][donor].astype(np.float64) - cache["z"][host].astype(np.float64)
    contribution = np.einsum("nkd,nkd->nk", w[y] - w[rival], difference)
    selected = np.zeros((800, 112), bool)
    for i, values in enumerate(contribution):
        positive = np.flatnonzero(values > 0)
        order = positive[np.argsort(-values[positive], kind="stable")]
        selected[i, order[:protocol["top_k"]]] = True
    masks = {"A": selected}
    for repeat in range(protocol["random_concept_repeats"]):
        random = np.random.RandomState(protocol["random_mask_seed"] + repeat)
        mask = np.zeros_like(selected)
        for i, count in enumerate(selected.sum(1)):
            mask[i, random.choice(112, int(count), replace=False)] = True
        require(np.array_equal(mask.sum(1), selected.sum(1)), "A/B per-image concept budget mismatch")
        masks["B" + str(repeat)] = mask
    masks["C"] = np.ones_like(selected)
    npz_new(output / "candidate_masks_and_contributions.npz", y=y, rival=rival,
            contribution=contribution, **masks)
    return masks, contribution, rival


def distribution_summary(values, atol=1e-10):
    values = np.asarray(values, np.float64).reshape(-1)
    require(np.isfinite(values).all() and values.size > 0, "invalid summary")
    return dict(count=int(values.size), mean=float(values.mean()), median=float(np.median(values)),
                min=float(values.min()), max=float(values.max()), positive_fraction=float((values > atol).mean()),
                negative_fraction=float((values < -atol).mean()), near_zero_fraction=float((np.abs(values) <= atol).mean()))


def feature_geometry(z, host, references, cache):
    flat = z.reshape(len(z), -1).astype(np.float64)
    reference = cache["z"][references].reshape(len(references), -1).astype(np.float64)
    center = reference.mean(0)
    candidate_distances = np.linalg.norm(flat[:, None, :] - reference[None, :, :], axis=-1)
    real_distances = np.linalg.norm(reference[:, None, :] - reference[None, :, :], axis=-1)
    np.fill_diagonal(real_distances, np.inf)
    real_nn = real_distances.min(1)
    radius = np.linalg.norm(reference - center, axis=1)
    baseline = cache["z"][host].reshape(len(host), -1).astype(np.float64)
    return dict(nearest_same_class_residual=candidate_distances.min(1),
                nearest_reference_q95=np.full(len(z), np.quantile(real_nn, .95)),
                centroid_distance=np.linalg.norm(flat - center, axis=1),
                centroid_reference_q95=np.full(len(z), np.quantile(radius, .95)),
                host_displacement=np.linalg.norm(flat - baseline, axis=1))


def candidate_report(model, cache, rows, labels, plan, masks, contribution, rival, protocol, output, device):
    host, donor = plan["host"], plan["donor"]
    y, before = labels[host], cache["logits"][host]
    true_before = before[np.arange(800), y]
    before_all_margin = true_before[:, None] - before
    predictions, embeddings, all_delta, records, class_records, difficulty_records = {}, {}, {}, [], [], []
    train_rival = strongest(cache["logits"], labels)
    train_margin = cache["logits"][np.arange(4796), labels] - cache["logits"][np.arange(4796), train_rival]
    difficulty = np.empty(800, np.int64)
    for cls in range(200):
        lo, hi = np.quantile(train_margin[labels == cls], [1 / 3, 2 / 3])
        m = train_margin[host[cls * 4:cls * 4 + 4]]
        difficulty[cls * 4:cls * 4 + 4] = np.where(m <= lo, 0, np.where(m <= hi, 1, 2))
    for arm, mask in masks.items():
        z = cache["z"][host] + np.float32(protocol["alpha"]) * mask[:, :, None] * (
            cache["z"][donor] - cache["z"][host])
        values = []
        with torch.no_grad():
            for start in range(0, 800, 64):
                tensor = torch.from_numpy(z[start:start + 64]).to(device)
                _, logits = model.predict_task_from_concept_embedding(tensor)
                values.append(logits.cpu().numpy())
        logits = np.concatenate(values)
        require(np.isfinite(logits).all(), "nonfinite candidate logits")
        delta = (logits[np.arange(800), y][:, None] - logits) - before_all_margin
        delta[np.arange(800), y] = 0  # This self-class column is never a competitor.
        selector_change = delta[np.arange(800), rival]
        expected = protocol["alpha"] * (contribution * mask).sum(1)
        np.testing.assert_allclose(selector_change, expected, atol=.0003, rtol=.0001,
                                   err_msg="linear-head decomposition failed")
        predicted = logits.argmax(1)
        new_rival = strongest(logits, y)
        true_margin = logits[np.arange(800), y] - logits[np.arange(800), new_rival]
        old_margin = true_before - before[np.arange(800), rival]
        geometry = {}
        for cls in range(200):
            sl = slice(cls * 4, cls * 4 + 4)
            part = feature_geometry(z[sl], host[sl], plan["references"][cls], cache)
            for key, value in part.items():
                geometry.setdefault(key, []).extend(value.tolist())
        for i in range(800):
            competitors = np.arange(200) != y[i]
            record = dict(arm=arm, candidate=i, class_id=int(y[i]), host_index=int(host[i]),
                donor_index=int(donor[i]), host_image_id=rows[host[i]]["image_id"],
                donor_image_id=rows[donor[i]]["image_id"], difficulty_tertile=int(difficulty[i]),
                selected_slots=int(mask[i].sum()), positive_contribution_slots=int((contribution[i] > 0).sum()),
                active_change=bool(np.any(z[i] != cache["z"][host[i]])),
                host_prediction=int(before[i].argmax()), donor_prediction=int(cache["logits"][donor[i]].argmax()),
                synthetic_prediction=int(predicted[i]), label_retained=bool(predicted[i] == y[i]),
                corrected_host=bool(before[i].argmax() != y[i] and predicted[i] == y[i]),
                added_host_error=bool(before[i].argmax() == y[i] and predicted[i] != y[i]),
                strongest_rival_before=int(rival[i]), strongest_rival_after=int(new_rival[i]),
                true_margin_before=float(old_margin[i]), true_margin_after=float(true_margin[i]),
                true_margin_delta=float(true_margin[i] - old_margin[i]),
                fixed_rival_margin_delta=float(selector_change[i]),
                other_competitor_margin_delta_mean=float(delta[i, competitors].mean()),
                other_competitor_margin_delta_min=float(delta[i, competitors].min()),
                other_competitors_worsened=int((delta[i, competitors] < -1e-6).sum()),
                **{key: float(value[i]) for key, value in geometry.items()})
            records.append(record)
        arm_rows = records[-800:]
        for cls in range(200):
            part = arm_rows[cls * 4:cls * 4 + 4]
            class_records.append(dict(arm=arm, class_id=cls, candidates=4,
                active_candidates=sum(r["active_change"] for r in part),
                label_retained=sum(r["label_retained"] for r in part),
                corrected=sum(r["corrected_host"] for r in part), added_errors=sum(r["added_host_error"] for r in part),
                true_margin_delta_mean=float(np.mean([r["true_margin_delta"] for r in part])),
                fixed_rival_margin_delta_mean=float(np.mean([r["fixed_rival_margin_delta"] for r in part])),
                nearest_same_class_residual_mean=float(np.mean([r["nearest_same_class_residual"] for r in part])),
                outside_reference_nn_q95=sum(r["nearest_same_class_residual"] > r["nearest_reference_q95"] for r in part)))
        for group in range(3):
            part = [r for r in arm_rows if r["difficulty_tertile"] == group]
            difficulty_records.append(dict(arm=arm, difficulty_tertile=group, candidates=len(part),
                classes=len({r["class_id"] for r in part}), label_retained=sum(r["label_retained"] for r in part),
                corrected=sum(r["corrected_host"] for r in part), added_errors=sum(r["added_host_error"] for r in part)))
        predictions[arm], embeddings[arm], all_delta[arm] = logits, z, delta
    csv_new(output / "candidate_image_metrics.csv", records)
    csv_new(output / "candidate_200_class_metrics.csv", class_records)
    csv_new(output / "difficulty_coverage.csv", difficulty_records)
    npz_new(output / "all_199_competitor_margin_deltas.npz", y=y, **all_delta)
    return predictions, embeddings, records, class_records


def head_influence(cache, labels, plan, predictions, embeddings, protocol, output, device):
    host, anchor = plan["host"], plan["anchors"].reshape(-1)
    y, ay = labels[host], labels[anchor]
    ar = strongest(cache["logits"][anchor], ay)
    az = torch.from_numpy(cache["z"][anchor].reshape(1600, -1)).to(device=device, dtype=torch.float64)
    az_norm = (az.square().sum(1) + 1).sqrt().cpu().numpy()
    impacts, cosines, summaries, conflicts, raw = {}, {}, [], [], {}
    for arm, logits in predictions.items():
        shifted = logits.astype(np.float64) - logits.max(1, keepdims=True)
        probability = np.exp(shifted)
        probability /= probability.sum(1, keepdims=True)
        residual = probability.copy()
        residual[np.arange(800), y] -= 1
        sz = torch.from_numpy(embeddings[arm].reshape(800, -1)).to(device=device, dtype=torch.float64)
        norms = np.linalg.norm(residual, axis=1) * (sz.square().sum(1) + 1).sqrt().cpu().numpy()
        predicted = np.empty((800, 1600), np.float64)
        for start in range(0, 800, 64):
            similarity = (sz[start:start + 64] @ az.T + 1).cpu().numpy()
            coefficients = residual[start:start + 64, ay] - residual[start:start + 64, ar]
            predicted[start:start + 64] = -coefficients * similarity
        denominator = norms[:, None] * (math.sqrt(2) * az_norm[None, :])
        cosine = np.divide(predicted, denominator, out=np.zeros_like(predicted),
                           where=denominator > protocol["gradient_tiny_norm"] ** 2)
        raw[arm] = -predicted  # raw dot = grad CE . grad margin; negative predicts improvement.
        impacts[arm], cosines[arm] = predicted, cosine
        for panel in range(2):
            sl = slice(panel * 800, (panel + 1) * 800)
            same = y[:, None] == ay[sl][None, :]
            summaries.append(dict(arm=arm, panel=panel, quantity="minus_dot_per_unit_SGD_eta",
                parameter_scope="c2y_weight_and_bias", anchor_scope="all",
                synthetic_CE_gradient_norm_min=float(norms.min()), synthetic_CE_gradient_norm_median=float(np.median(norms)),
                tiny_candidate_gradients=int((norms <= protocol["gradient_tiny_norm"]).sum()),
                **distribution_summary(predicted[:, sl])))
            for source_class in range(200):
                candidate_sl = slice(source_class * 4, source_class * 4 + 4)
                for anchor_class in range(200):
                    anchor_sl = slice(panel * 800 + anchor_class * 4, panel * 800 + anchor_class * 4 + 4)
                    block = predicted[candidate_sl, anchor_sl]
                    unit = block / np.maximum(norms[candidate_sl, None], protocol["gradient_tiny_norm"])
                    conflicts.append(dict(arm=arm, panel=panel, source_class=source_class, anchor_class=anchor_class,
                        same_class=source_class == anchor_class, mean_predicted_margin_per_unit_eta=float(block.mean()),
                        mean_predicted_margin_unit_individual_gradient=float(unit.mean()),
                        harm_fraction=float((block < -protocol["sign_zero_atol"]).mean())))
            for name, selected in (("same_source_class", same), ("other_source_classes", ~same)):
                summaries.append(dict(arm=arm, panel=panel, quantity="minus_dot_per_unit_SGD_eta",
                    parameter_scope="c2y_weight_and_bias", anchor_scope=name,
                    synthetic_CE_gradient_norm_min=float(norms.min()), synthetic_CE_gradient_norm_median=float(np.median(norms)),
                    tiny_candidate_gradients=int((norms <= protocol["gradient_tiny_norm"]).sum()),
                    **distribution_summary(predicted[:, sl][selected])))
        print("HEAD_INFLUENCE", arm, flush=True)
    csv_new(output / "head_influence_distributions.csv", summaries)
    csv_new(output / "head_source_to_anchor_class.csv.gz", conflicts)
    npz_new(output / "head_raw_gradient_dots.npz", anchor_index=anchor, anchor_y=ay, anchor_rival=ar, **raw)
    npz_new(output / "head_margin_gradient_cosines.npz", **cosines)
    return impacts, cosines, conflicts, summaries


def mean_synthetic_gradient(model, cache, labels, plan, mask, config, protocol, device):
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    sums = [torch.zeros_like(p, dtype=torch.float64) for _, p in named]
    probes = []
    for start in range(0, 800, 32):
        host, donor = plan["host"][start:start + 32], plan["donor"][start:start + 32]
        features = torch.from_numpy(np.concatenate([cache["features"][host], cache["features"][donor]])).to(device)
        p, z, _ = native_from_features(model, features)
        n = len(host)
        selected = torch.as_tensor(mask[start:start + n], device=device).unsqueeze(-1)
        synthetic = z[:n] + protocol["alpha"] * selected * (z[n:] - z[:n])
        _, logits = model.predict_task_from_concept_embedding(synthetic)
        target = torch.as_tensor(labels[host], device=device)
        loss = F.cross_entropy(logits, target, reduction="sum") / 800
        gradients = torch.autograd.grad(loss, [p, z] + [param for _, param in named], allow_unused=False)
        require(all(torch.isfinite(g).all() for g in gradients), "nonfinite actual native CE gradient")
        for total, gradient in zip(sums, gradients[2:]):
            total.add_(gradient.detach().double())
        if start == 0:
            probes.append(dict(native_p_gradient_norm=float(gradients[0].norm()),
                               native_z_gradient_norm=float(gradients[1].norm()),
                               synthetic_CE=float(loss.detach()) * 800 / n))
    mean = {name: value.to(dtype=parameter.dtype).detach()
            for (name, parameter), value in zip(named, sums)}
    norms = {prefix: math.sqrt(sum(float(v.double().square().sum())
             for name, v in mean.items() if name.startswith(prefix))) for prefix in PREFIXES}
    require(all(p.grad is None for p in model.parameters()), "diagnostic accumulated parameter .grad")
    require(all(math.isfinite(v) for v in norms.values()), "nonfinite gradient norm")
    return mean, norms, probes


def directional_logits(model, features, direction):
    """Exact chain rule for this verified Linear-LeakyReLU/shared-Linear-sigmoid native architecture."""
    contexts, tangents = [], []
    for k, generator in enumerate(model.concept_context_generators):
        require(len(generator) == 2 and isinstance(generator[0], torch.nn.Linear)
                and isinstance(generator[1], torch.nn.LeakyReLU), "unregistered context architecture")
        linear, activation = generator[0], generator[1]
        prefix = "concept_context_generators." + str(k) + ".0."
        pre = linear(features)
        dot_pre = F.linear(features, direction[prefix + "weight"], direction[prefix + "bias"])
        context = activation(pre)
        dot_context = torch.where(pre > 0, dot_pre, activation.negative_slope * dot_pre)
        contexts.append(context.unsqueeze(1))
        tangents.append(dot_context.unsqueeze(1))
    context, dot_context = torch.cat(contexts, 1), torch.cat(tangents, 1)
    require(model.shared_prob_gen and len(model.concept_prob_generators) == 1, "unregistered probability sharing")
    probability = model.concept_prob_generators[0]
    require(isinstance(probability, torch.nn.Linear), "unregistered probability generator")
    p = model.sigmoid(probability(context)).squeeze(-1)
    dp_input = F.linear(dot_context, probability.weight, None) + F.linear(
        context, direction["concept_prob_generators.0.weight"], direction["concept_prob_generators.0.bias"])
    dp = p * (1 - p) * dp_input.squeeze(-1)
    positive, negative = context[:, :, :32], context[:, :, 32:]
    dpositive, dnegative = dot_context[:, :, :32], dot_context[:, :, 32:]
    z = model.compute_concept_embedding(positive, negative, p)
    dz = dp[:, :, None] * (positive - negative) + p[:, :, None] * dpositive + (1 - p[:, :, None]) * dnegative
    _, logits = model.predict_task_from_concept_embedding(z)
    direct_head = F.linear(z.flatten(1), direction["c2y_model.0.weight"], direction["c2y_model.0.bias"])
    native_effect = F.linear(dz.flatten(1), model.c2y_model[0].weight, None)
    return logits, direct_head + native_effect, direct_head, native_effect


def full_native_influence(model, original, cache, labels, plan, masks, head_impacts, config, protocol, output, device):
    from concept_consistent_reweight.native import assert_frozen_modes
    from concept_consistent_reweight.audit import verify_state
    anchor = plan["anchors"].reshape(-1)
    ay = labels[anchor]
    rival = strongest(cache["logits"][anchor], ay)
    rows, probes, comparisons, effects, unit_effects, all_margin_effects = [], [], [], {}, {}, {}
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    for arm, mask in masks.items():
        gradient, norms, graph_probes = mean_synthetic_gradient(model, cache, labels, plan, mask, config, protocol, device)
        total_norm = math.sqrt(sum(value * value for value in norms.values()))
        direction = {name: -value for name, value in gradient.items()}
        effects_logits, head_logits = [], []
        with torch.no_grad():
            for start in range(0, 1600, 64):
                indices = anchor[start:start + 64]
                features = torch.from_numpy(cache["features"][indices]).to(device)
                logits, tangent, head, native = directional_logits(model, features, direction)
                torch.testing.assert_close(logits, torch.from_numpy(cache["logits"][indices]).to(device),
                                           atol=config["replay_logits_atol"], rtol=config["replay_logits_rtol"])
                require(torch.isfinite(tangent).all() and torch.isfinite(native).all(), "nonfinite native derivative")
                effects_logits.append(tangent.cpu().numpy())
                head_logits.append(head.cpu().numpy())
        tangent, head = np.concatenate(effects_logits), np.concatenate(head_logits)
        full_margins = tangent[np.arange(1600), ay][:, None] - tangent
        full_margins[np.arange(1600), ay] = 0
        predicted = full_margins[np.arange(1600), rival].astype(np.float64)
        head_margin = (head[np.arange(1600), ay] - head[np.arange(1600), rival]).astype(np.float64)
        reference_head = head_impacts[arm].mean(0)
        np.testing.assert_allclose(head_margin, reference_head, atol=protocol["jvp_check_atol"],
                                   rtol=protocol["jvp_check_rtol"], err_msg="full/native head contraction disagreement")
        checks = []
        for position in (0, 800):
            index = int(anchor[position])
            features = torch.from_numpy(cache["features"][[index]]).to(device)
            _, _, logits = native_from_features(model, features)
            margin = logits[0, int(ay[position])] - logits[0, int(rival[position])]
            margin_gradient = torch.autograd.grad(margin, [p for _, p in named], allow_unused=False)
            exact = sum(float((g.double() * direction[name].double()).sum())
                        for (name, _), g in zip(named, margin_gradient))
            error = abs(exact - predicted[position])
            require(error <= protocol["jvp_check_atol"] + protocol["jvp_check_rtol"] * abs(exact),
                    "manual native directional derivative disagrees with autograd")
            checks.append(dict(anchor_index=index, autograd_dot=exact, directional_chain_rule=float(predicted[position]),
                               absolute_error=error))
        effects[arm] = predicted
        unit_effects[arm] = predicted / max(total_norm, protocol["gradient_tiny_norm"])
        all_margin_effects[arm] = full_margins
        probes.append(dict(arm=arm, group_gradient_norms=norms, total_gradient_norm=total_norm,
            all_native_groups_have_nonzero_gradient=all(v > protocol["gradient_tiny_norm"] for v in norms.values()),
            tiny_aggregate_gradient=total_norm <= protocol["gradient_tiny_norm"], graph=graph_probes,
            actual_parameter_gradients_accumulated=False, autograd_checks=checks,
            head_contraction_max_absolute_error=float(np.abs(reference_head - head_margin).max())))
        for panel in range(2):
            for cls in range(200):
                sl = slice(panel * 800 + cls * 4, panel * 800 + cls * 4 + 4)
                rows.append(dict(arm=arm, panel=panel, anchor_class=cls, images=4,
                    mean_margin_change_per_unit_eta=float(predicted[sl].mean()),
                    mean_margin_change_unit_pool_gradient=float(unit_effects[arm][sl].mean()),
                    head_component_mean=float(head_margin[sl].mean()),
                    context_probability_component_mean=float((predicted[sl] - head_margin[sl]).mean()),
                    negative_anchor_fraction=float((predicted[sl] < -protocol["sign_zero_atol"]).mean()),
                    gradient_norm=total_norm))
        assert_frozen_modes(model)
        verify_state(model, original)
        print("FULL_NATIVE_INFLUENCE", arm, "gradient_norm", total_norm, flush=True)
    csv_new(output / "native_pooled_200_class_effects.csv", rows)
    json_new(output / "native_gradient_scope_and_numeric_audit.json", probes)
    npz_new(output / "native_pooled_all_competitor_derivatives.npz", anchor_index=anchor, y=ay, rival=rival,
            **all_margin_effects)
    return effects, unit_effects, rows, probes


def class_bootstrap(values, protocol):
    require(np.asarray(values).shape == (200,), "bootstrap unit must be class, not candidate or mask replicate")
    generator = np.random.RandomState(protocol["bootstrap_seed"])
    samples = generator.randint(0, 200, size=(protocol["bootstrap_repeats"], 200))
    means = np.asarray(values)[samples].mean(1)
    return dict(mean=float(np.mean(values)), descriptive_class_bootstrap_95_lower=float(np.quantile(means, .025)),
                descriptive_class_bootstrap_95_upper=float(np.quantile(means, .975)))


def matched_candidate_comparisons(records, output):
    grouped = {arm: [r for r in records if r["arm"] == arm]
               for arm in ("A", "B0", "B1", "B2", "B3", "B4", "C")}
    comparisons = []
    for control in ("B0", "B1", "B2", "B3", "B4", "C"):
        for a, b in zip(grouped["A"], grouped[control]):
            require((a["candidate"], a["host_index"], a["donor_index"]) ==
                    (b["candidate"], b["host_index"], b["donor_index"]), "unmatched candidate control")
            comparisons.append(dict(candidate=a["candidate"], class_id=a["class_id"], control=control,
                identical_pair_count_and_alpha=True, identical_slot_budget=control != "C",
                A_label_retained=a["label_retained"], control_label_retained=b["label_retained"],
                A_minus_control_label_agreement=int(a["label_retained"]) - int(b["label_retained"]),
                A_minus_control_true_margin_delta=a["true_margin_delta"] - b["true_margin_delta"],
                A_minus_control_nearest_reference=a["nearest_same_class_residual"] - b["nearest_same_class_residual"],
                A_minus_control_centroid_distance=a["centroid_distance"] - b["centroid_distance"],
                A_minus_control_competitors_worsened=a["other_competitors_worsened"] - b["other_competitors_worsened"]))
    csv_new(output / "matched_A_vs_B_and_C_candidate_changes.csv", comparisons)


def comparisons_and_screening(records, class_records, conflicts, head_cosines, head_summaries,
                              native_effects, unit_effects, gradient_probes, protocol, output):
    arms = ["A", "B0", "B1", "B2", "B3", "B4", "C"]
    image = {arm: [r for r in records if r["arm"] == arm] for arm in arms}
    classes = {arm: [r for r in class_records if r["arm"] == arm] for arm in arms}
    matched_candidate_comparisons(records, output)
    b = ["B" + str(i) for i in range(5)]
    rows, checks = [], {}
    observed_numeric_error = max(max(p["head_contraction_max_absolute_error"],
        max(item["absolute_error"] for item in p["autograd_checks"])) for p in gradient_probes)
    native_resolution = max(protocol["sign_zero_atol"],
                            protocol["numeric_resolution_safety_factor"] * observed_numeric_error)
    non_source_sum, non_source_count = np.zeros((2, 200), np.float64), np.zeros((2, 200), np.int64)
    for record in conflicts:
        if record["arm"] == "A" and not record["same_class"]:
            cell = (record["panel"], record["anchor_class"])
            non_source_sum[cell] += record["mean_predicted_margin_unit_individual_gradient"]
            non_source_count[cell] += 1
    require((non_source_count == 199).all(), "incomplete non-source class protection matrix")
    non_source_mean = non_source_sum / non_source_count
    csv_new(output / "A_head_non_source_200_class_protection.csv", (
        dict(panel=panel, anchor_class=cls, other_source_classes=199,
             mean_unit_individual_gradient_margin_effect=float(non_source_mean[panel, cls]))
        for panel in range(2) for cls in range(200)))
    checks["all_200_classes_active"] = all(r["active_candidates"] > 0 for r in classes["A"])
    agreement = np.mean([r["label_retained"] for r in image["A"]])
    random_agreement = np.mean([[r["label_retained"] for r in image[arm]] for arm in b])
    checks["label_agreement_at_least_95_percent_and_no_worse_than_random"] = bool(
        agreement >= protocol["screening"]["label_agreement_min"] and agreement >= random_agreement)
    checks["every_class_at_least_3_of_4_labels_agree"] = all(r["label_retained"] >= 3 for r in classes["A"])
    checks["native_all_groups_non_tiny"] = all(p["all_native_groups_have_nonzero_gradient"] for p in gradient_probes)
    checks["individual_synthetic_head_gradients_non_tiny"] = all(
        r["tiny_candidate_gradients"] == 0 for r in head_summaries if r["arm"] == "A")
    # Random masks are repeated controls of the SAME 800 pairs, not 4000 independent samples.
    for panel in range(2):
        sl = slice(panel * 800, (panel + 1) * 800)
        a_native = native_effects["A"][sl].reshape(200, 4).mean(1)
        b_native = np.mean([native_effects[arm][sl].reshape(200, 4).mean(1) for arm in b], 0)
        a_head = head_cosines["A"][:, sl].reshape(800, 200, 4).mean((0, 2))
        b_head = np.mean([head_cosines[arm][:, sl].reshape(800, 200, 4).mean((0, 2)) for arm in b], 0)
        for scope, difference in (("pooled_full_native_raw_derivative_A_minus_meanB", a_native - b_native),
                                  ("individual_head_margin_cosine_A_minus_meanB", a_head - b_head)):
            result = class_bootstrap(difference, protocol)
            required_lower = 2 * native_resolution if scope.startswith("pooled_full_native") else 0.
            rows.append(dict(panel=panel, contrast=scope, required_lower_bound=required_lower, **result))
            checks[scope + "_panel" + str(panel)] = result["descriptive_class_bootstrap_95_lower"] > required_lower
        for control in b:
            control_native = native_effects[control][sl].reshape(200, 4).mean(1)
            control_head = head_cosines[control][:, sl].reshape(800, 200, 4).mean((0, 2))
            checks["native_A_beats_" + control + "_mean_panel" + str(panel)] = bool((a_native - control_native).mean() > 2 * native_resolution)
            checks["head_cosine_A_beats_" + control + "_mean_panel" + str(panel)] = bool((a_head - control_head).mean() > 0)
        checks["native_positive_pool_margin_panel" + str(panel)] = float(a_native.mean()) > native_resolution
        a_unit = unit_effects["A"][sl].reshape(200, 4).mean(1)
        checks["no_observable_native_pool_class_harm_panel" + str(panel)] = bool(
            a_unit.min() >= -protocol["screening"]["pooled_native_class_unit_margin_tolerance"])
        # Protection is assessed per recipient class after averaging the other199 source classes.
        # The full ordered source/recipient matrix is retained to expose cancellation.
        other = non_source_mean[panel]
        checks["no_observable_head_other_class_mean_harm_panel" + str(panel)] = bool(
            min(other) >= -protocol["screening"]["non_source_head_unit_margin_tolerance"])
    csv_new(output / "A_vs_random_independent_comparisons.csv", rows)
    passed = all(checks.values())
    decision = dict(status="COMPLETE", screening_checks=checks, all_prespecified_screening_checks_pass=passed,
        observed_derivative_numeric_error=observed_numeric_error, native_effect_resolution_floor=native_resolution,
        recommendation="REVIEW_ONLY_NO_TRAINING_AUTHORIZED" if passed else "NO_GO_CURRENT_FIXED_CANDIDATES",
        scientific_scope="TRAIN-only local first-order screening; never a VAL performance or innovation claim",
        selected_rival_margin_increase_is_by_construction=True,
        full_native_scope="pooled balanced 800-candidate gradient; does NOT identify each source-class native influence",
        source_class_conflict_scope="head-only exact factorized per-candidate gradient dots, not upstream contribution",
        Adam_or_F0_total_update_predicted=False, parameter_updates=0, VAL_opened=False, TEST_opened=False,
        automatic_training=False, automatic_hyperparameter_search=False,
        finite_random_masks_not_independent_models=True, class_bootstrap_is_descriptive=True,
        limitations=["All anchors were seen by StageA", "Native slot interpolation is not guaranteed on-manifold",
                     "Classifier label agreement is not independent semantic ground truth",
                     "Full interpolation C changes112 slots; A/B share only up-to10 slots",
                     "No formal training module supplied"])
    json_new(output / "feasibility_decision.json", decision)
    return decision


def execute(protocol, config, source, output, requested_device):
    global np, torch, F
    guard = TrainOnlyGuard(config, source, output)
    hashes = snapshot(output)
    json_new(output / "resolved_protocol.json", protocol)
    import numpy as np
    import torch
    from torch.nn import functional as F
    import torchvision
    from concept_consistent_reweight.data import load_train
    from concept_consistent_reweight.native import restore_clean, configure_student, assert_frozen_modes
    from concept_consistent_reweight.run import configure_numeric
    from concept_consistent_reweight.audit import verify_state

    require(torch.cuda.is_available(), "CUDA is required; no silent CPU fallback")
    device = torch.device(requested_device)
    require(device.type == "cuda", "fixed diagnostic requires CUDA")
    device = torch.device("cuda", device.index if device.index is not None else 0)
    require(device.index < torch.cuda.device_count(), "invalid CUDA index")
    torch.cuda.set_device(device)
    configure_numeric(0)
    rows, labels, permission, targets, names = load_train(config, source, 0, guard)
    require(np.isnan(targets[~permission]).all(), "TRAIN-U concept truth extracted")
    del targets  # No concept GT is used by candidates, scoring, gradients, distance or masks.
    plan = partitions(rows, labels, protocol, output)
    json_new(output / "cost_plan.json", dict(
        unique_TRAIN_images=len(rows), image_forward_batches_at64=math.ceil(len(rows) / 64),
        extra_original_path_image_batch=64, original_path_backbone_passes_per_image=2,
        candidate_pairs_per_arm=800, arms_or_random_mask_instances=7,
        candidate_head_batches=7 * math.ceil(800 / 64),
        synthetic_CE_native_gradient_batches=7 * math.ceil(800 / 32),
        anchor_native_directional_batches=7 * math.ceil(1600 / 64),
        full_native_autograd_margin_checks=14, optimizer_steps=0,
        no_dense_per_sample_parameter_gradients=True,
        prohibited_dense800_by_trainable_fp32_bytes=800 * 7892233 * 4,
        head_dot_contraction_multiply_adds=7 * 800 * 1600 * 3584,
        wall_time_measured=False, wall_time_note="Actual seconds and peak memory are recorded only by owner execution"))
    started = time.perf_counter()
    model, original = restore_clean(config, source, 0, device)
    named = configure_student(model)
    require(sum(p.numel() for _, p in named) == 7892233, "actual F0 trainable parameter count changed")
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    cache, path_errors = cache_native(model, rows, config, protocol, device, output)
    masks, contribution, rival = construct_masks(model, cache, labels, plan, protocol, output)
    predictions, embeddings, records, class_records = candidate_report(
        model, cache, rows, labels, plan, masks, contribution, rival, protocol, output, device)
    head, cosine, conflicts, head_summaries = head_influence(
        cache, labels, plan, predictions, embeddings, protocol, output, device)
    native, unit, native_rows, probes = full_native_influence(
        model, original, cache, labels, plan, masks, head, config, protocol, output, device)
    decision = comparisons_and_screening(records, class_records, conflicts, cosine, head_summaries,
                                        native, unit, probes, protocol, output)
    assert_frozen_modes(model)
    verify_state(model, original)
    require(all(p.grad is None for p in model.parameters()), "diagnostic retained parameter .grad")
    require(not guard.events, "access violation occurred")
    require(all(sha(ROOT / path) == value for path, value in hashes.items()), "source modified during owner run")
    require(sha(ROOT / source["checkpoint"]) == source["checkpoint_sha256"]
            and sha(ROOT / config["train"]) == config["train_sha256"], "checkpoint/TRAIN changed")
    json_new(output / "protocol_audit.json", dict(
        status="COMPLETE", protocol=protocol["protocol"], checkpoint=source, strict_load=True,
        model_type=type(model).__name__, native_parameters=sum(p.numel() for _, p in named),
        full_state_and_BN_bitwise_unchanged=True, optimizer_constructed=False, optimizer_steps=0,
        native_original_path_max_errors=path_errors, access_violations=guard.events,
        TRAIN_images=4796, source_images=800, candidates_per_arm=800, anchors_per_panel=800,
        anchor_panels=2, physical_source_anchor_disjoint=True, random_mask_repeats=5,
        concept_GT_for_candidate_construction=0, TRAIN_U_concept_GT_consumed=0,
        raw_image_attribute_file_opened=False, VAL_opened=False, TEST_opened=False,
        no_old_target_base_or_D_used=True, no_old_feature_cache_loaded=True,
        elapsed_seconds=time.perf_counter() - started,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
        environment=dict(python=sys.version, torch=str(torch.__version__), torchvision=torchvision.__version__,
                         CUDA=torch.version.cuda, device=str(device), GPU=torch.cuda.get_device_name(device)),
        source_sha256=hashes, decision=decision))
    summary = [
        "# Owner-run native synthesis feasibility",
        "",
        "Status: COMPLETE; recommendation: **" + decision["recommendation"] + "**.",
        "",
        "800 matched TRAIN pairs/arm; all200 source and anchor classes; two disjoint800-image TRAIN panels.",
        "B0..B4 are five random masks on the same pairs. A and C are not five independent repeats.",
        "Selected-rival margin gain is by construction and is excluded from independent screening.",
        "See candidate_image_metrics.csv, candidate_200_class_metrics.csv, difficulty_coverage.csv;",
        "head_source_to_anchor_class.csv.gz is HEAD ONLY;",
        "native_pooled_200_class_effects.csv includes actual native context/probability/head gradients.",
        "",
        "All anchors were seen by StageA. Derivatives are local SGD directions, not measured updates,",
        "Adam/F0 predictions, generalization, reliable semantic truth or evidence of innovation.",
        "A passing screen requires independent review and never starts training.",
        "",
        "## Registered screening checks",
        "",
    ]
    summary.extend("- " + name + ": " + ("PASS" if value else "FAIL")
                   for name, value in decision["screening_checks"].items())
    summary.extend(["", "No FI follow-up, new loss, formal training, VAL/TEST access or parameter search was executed."])
    with (output / "FEASIBILITY_SUMMARY.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(summary) + "\n")
    print("FEASIBILITY_COMPLETE", decision["recommendation"], flush=True)


def return_bundle(output):
    files = [p for p in sorted(output.rglob("*")) if p.is_file()
             and ".cache" not in p.relative_to(output).parts and p.name != "REPORT_BUNDLE.zip"]
    json_new(output / "artifact_sha256.json", {p.relative_to(output).as_posix(): sha(p) for p in files})
    files.append(output / "artifact_sha256.json")
    target = output / "REPORT_BUNDLE.zip"
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(output).as_posix())
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--run-tag", help="New output name only; no setting override/resume")
    args = parser.parse_args()
    if args.run_tag:
        require(len(args.run_tag) <= 64 and all(c.isascii() and (c.isalnum() or c in "_-") for c in args.run_tag),
                "run-tag must be simple ASCII")
    protocol, config, source = read_protocol()
    output = PACKAGE / "runs" / ("seed0" + ("_" + args.run_tag if args.run_tag else ""))
    require(not output.exists(), "output already exists; never overwrite prior records")
    output.mkdir(parents=True)
    for variable, child in (("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch"),
                            ("XDG_CACHE_HOME", "xdg"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TMPDIR", "tmp")):
        path = output / ".cache" / child
        path.mkdir(parents=True)
        os.environ[variable] = str(path)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "cem"))
    failed = False
    print("OWNER_EXECUTION_ONLY", output, flush=True)
    try:
        execute(protocol, config, source, output, args.device)
    except BaseException as error:
        failed = True
        traceback.print_exc()
        json_new(output / "failure.json", dict(status="STOPPED", error=repr(error),
                 traceback=traceback.format_exc(), no_auto_retry=True, no_training=True))
    bundle = return_bundle(output)
    print("RETURN_FILE", bundle, flush=True)
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
