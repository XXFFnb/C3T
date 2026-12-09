"""Final P0 VAL1196 evaluation from original image-level certainty-4 labels."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .runner import (ARMS, FT_SEEDS, PACKAGE, PROTOCOL, RAW_RUN, ROOT, json_read, json_write,
                     require, sha256, csv_write)
from .trainer import load_attributes, make_student, source_config


VAL_IMAGE_MANIFEST = ROOT / "multi_competitor_c3t/runs/stagea0_ft0123/evaluation/image_manifest.csv"
VAL1196_MASK = ROOT / "cub_val1196/runs/sensitivity_v1/VAL1196_mask.csv"
VAL_DINO_FEATURES = ROOT / "dino_sscbe/runs/seed0/evaluation/VAL_DINO_features.npz"
VAL_DINO_AUDIT = ROOT / "dino_sscbe/runs/seed0/evaluation/VAL_DINO_cache_audit.json"


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def val_inputs(output):
    import torch
    from PIL import Image
    from torch.utils.data import Dataset
    from torchvision import transforms

    base_rows = read_csv(VAL_IMAGE_MANIFEST)
    mask_rows = read_csv(VAL1196_MASK)
    require(len(base_rows) == 1198 and len(mask_rows) == 1198,
            "frozen original VAL1198 identity/mask incomplete")
    mask_by_id = {row["image_id"]: row for row in mask_rows}
    require(set(mask_by_id) == {row["image_id"] for row in base_rows},
            "fixed VAL1196 mask does not align with VAL manifest")
    rows = []
    for item in base_rows:
        selection = mask_by_id[item["image_id"]]
        require(selection["include_VAL1196"] in ("True", "False"), "invalid frozen VAL1196 bit")
        if selection["include_VAL1196"] != "True":
            continue
        path = (ROOT / "data/CUB_200_2011/images" / item["physical_key"]).resolve()
        require(path.is_file() and sha256(path) == item["image_sha256"],
                "VAL image identity/hash changed " + item["image_id"])
        rows.append(dict(image_id=item["image_id"], label=int(item["class_id"]),
                         physical_key=item["physical_key"], image_sha256=item["image_sha256"], path=path))
    require(len(rows) == 1196 and {row["label"] for row in rows} == set(range(200)),
            "fixed VAL1196 must retain all 200 classes")

    order = json_read(ROOT / "c3t/runs/seed0/concept_order.json")
    raw_ids = [int(slot["raw_attribute_id_one_based"]) for slot in order["slots"]]
    from .raw_supervision import load_raw_labeled
    raw = load_raw_labeled(ROOT / "data/CUB_200_2011/attributes/image_attribute_labels.txt",
                           {row["image_id"] for row in rows}, raw_ids)
    targets = np.full((len(rows), 112), np.nan, dtype=np.float32)
    valid = np.zeros_like(targets, dtype=bool)
    for index, row in enumerate(rows):
        values = raw.get(row["image_id"], {})
        for slot, attribute_id in enumerate(raw_ids):
            if attribute_id in values:
                targets[index, slot] = float(values[attribute_id])
                valid[index, slot] = True
    require(valid.any() and np.isnan(targets[~valid]).all(),
            "VAL raw certainty-4 annotation mask is empty/invalid")

    audit = json_read(VAL_DINO_AUDIT)
    require(audit["images"] == 1198 and audit["feature_dim"] == 768
            and audit["cache_sha256"] == sha256(VAL_DINO_FEATURES)
            and audit["official_identity_sha256"] ==
                "da376d07a1cee6ec044457cefeacbecaf5b267140fade9cf493887a85cd4fb7f"
            and audit["encoder_frozen_unchanged"] is True
            and audit["TEST_opened"] is False, "frozen generic DINO VAL feature cache changed")
    with np.load(VAL_DINO_FEATURES, allow_pickle=False) as archive:
        cache_ids = archive["image_ids"].astype(str)
        cache_labels = archive["labels"].astype(np.int64)
        cache_hashes = archive["image_sha256"].astype(str)
        features = archive["features"]
    lookup = {image_id: index for index, image_id in enumerate(cache_ids)}
    require(len(lookup) == 1198 and features.shape == (1198, 768)
            and features.dtype == np.float32 and np.isfinite(features).all(),
            "fixed generic DINO VAL cache layout changed")
    for row in rows:
        at = lookup[row["image_id"]]
        require(cache_labels[at] == row["label"] and cache_hashes[at] == row["image_sha256"],
                "DINO VAL cache image identity differs from VAL1196 manifest")
    selected_features = np.stack([features[lookup[row["image_id"]]] for row in rows])

    class EvalDataset(Dataset):
        def __init__(self):
            self.transform = transforms.Compose([transforms.CenterCrop(299), transforms.ToTensor(),
                transforms.Normalize(mean=[.5, .5, .5], std=[2., 2., 2.])])

        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            with Image.open(rows[index]["path"]) as stream:
                image = stream.convert("RGB")
            return index, self.transform(image)

    json_write(output / "VAL1196_INPUT_IDENTITY.json", dict(
        source_manifest_sha256=sha256(VAL_IMAGE_MANIFEST), mask_sha256=sha256(VAL1196_MASK),
        DINO_feature_cache_sha256=sha256(VAL_DINO_FEATURES), image_level_raw_attribute_file_sha256=
            sha256(ROOT / "data/CUB_200_2011/attributes/image_attribute_labels.txt"),
        images=1196, valid_certainty4_slots=int(valid.sum()),
        excluded_ids=["3310", "10474"], evaluation_only_after_all_16_endpoints=True,
        used_for_checkpoint_or_seed_selection=False, TEST_opened=False))
    return rows, np.asarray([row["label"] for row in rows], dtype=np.int64), targets, valid, selected_features, EvalDataset


def task_metrics(labels, logits):
    predicted = logits.argmax(1)
    confusion = np.zeros((200, 200), dtype=np.int64)
    np.add.at(confusion, (labels, predicted), 1)
    support, pred_support = confusion.sum(1), confusion.sum(0)
    tp = confusion.diagonal()
    recall = np.divide(tp, support, out=np.zeros(200, dtype=float), where=support > 0)
    f1 = np.divide(2 * tp, support + pred_support, out=np.zeros(200, dtype=float),
                   where=(support + pred_support) > 0)
    return dict(Overall=float(tp.sum() / support.sum()), Macro_F1=float(f1.mean()),
                Balanced=float(recall.mean()), Worst=float(recall.min()),
                images=int(support.sum()), correct=int(tp.sum()))


def concept_metrics(probabilities, targets, valid):
    prediction = probabilities >= .5
    actual = np.nan_to_num(targets, nan=0.0) >= .5
    metric_rows = []
    tp = np.zeros(112, dtype=np.int64)
    fp = np.zeros(112, dtype=np.int64)
    fn = np.zeros(112, dtype=np.int64)
    tn = np.zeros(112, dtype=np.int64)
    for concept in range(112):
        mask = valid[:, concept]
        if not mask.any():
            metric_rows.append(dict(concept_index=concept, support=0, accuracy=None, F1=None))
            continue
        p, t = prediction[mask, concept], actual[mask, concept]
        tp[concept] = int((p & t).sum())
        fp[concept] = int((p & ~t).sum())
        fn[concept] = int((~p & t).sum())
        tn[concept] = int((~p & ~t).sum())
        denom = 2 * tp[concept] + fp[concept] + fn[concept]
        metric_rows.append(dict(concept_index=concept, support=int(mask.sum()),
            accuracy=float((p == t).mean()), F1=float(2 * tp[concept] / denom) if denom else 0.0))
    valid_total = int(valid.sum())
    f1_values = [row["F1"] for row in metric_rows if row["support"]]
    return dict(Concept_Accuracy=float(((prediction == actual) & valid).sum() / valid_total),
        Concept_Macro_F1=float(np.mean(f1_values)), raw_valid_slots=valid_total,
        raw_image_level_certainty4_only=True), metric_rows


def polarity_metrics(logits, positive, negative, labels, targets, valid, states, reliable, head_weight):
    n = len(labels)
    scores = logits.copy()
    scores[np.arange(n), labels] = -np.inf
    rivals = np.argsort(-scores, axis=1, kind="stable")[:, :3]
    blocks = head_weight.reshape(200, 112, -1)
    delta = positive - negative
    sign_values, alignment_values = [], []
    per_concept_signs = [[] for _ in range(112)]
    per_concept_predictions = [[] for _ in range(112)]
    state_y = states[labels]
    reliable_y = reliable[labels]
    for rank in range(3):
        rival = rivals[:, rank]
        state_r = states[rival]
        mask = reliable_y & reliable[rival] & (state_y != state_r)
        mask &= valid & (targets == state_y)
        weight = blocks[labels] - blocks[rival]
        q = np.einsum("nkd,nkd->nk", weight, delta)
        t = state_y - state_r
        denom = np.linalg.norm(weight, axis=-1) * np.linalg.norm(delta, axis=-1)
        defined = mask & (denom > 0)
        if mask.any():
            aligned = (t * q) > 0
            sign_values.extend(aligned[mask].astype(float).tolist())
            for concept in range(112):
                selected = mask[:, concept]
                if selected.any():
                    per_concept_signs[concept].extend((t[selected, concept] > 0).astype(bool).tolist())
                    per_concept_predictions[concept].extend((q[selected, concept] > 0).astype(bool).tolist())
        cosine = np.divide(q, denom, out=np.zeros_like(q, dtype=np.float64), where=denom > 0)
        if defined.any():
            alignment_values.extend((t[defined] * cosine[defined]).tolist())
    macro_f1 = []
    for truth, prediction in zip(per_concept_signs, per_concept_predictions):
        if not truth:
            continue
        truth = np.asarray(truth, dtype=bool)
        prediction = np.asarray(prediction, dtype=bool)
        direction_f1 = []
        for direction in (True, False):
            target_direction = truth == direction
            predicted_direction = prediction == direction
            true_positive = int((target_direction & predicted_direction).sum())
            false_positive = int((~target_direction & predicted_direction).sum())
            false_negative = int((target_direction & ~predicted_direction).sum())
            support = int(target_direction.sum())
            if support:
                denominator = 2 * true_positive + false_positive + false_negative
                direction_f1.append(2 * true_positive / denominator if denominator else 0.)
        macro_f1.append(float(np.mean(direction_f1)))
    return dict(Polarity_Accuracy=float(np.mean(sign_values)) if sign_values else None,
        Polarity_Macro_F1=float(np.mean(macro_f1)) if macro_f1 else None,
        Polarity_R_align=float(np.mean(alignment_values)) if alignment_values else None,
        Polarity_valid_triples=len(sign_values),
        polarity_definition="sign(t*q) agreement; macro F1 averages supported positive/negative directions within each attribute then across attributes; R_align excludes zero norms")


def evaluate_arm(output, seed, arm, device, rows, labels, targets, valid, features, EvalDataset, states, reliable):
    import torch
    from torch.utils.data import DataLoader
    from .trainer import load_stagea_model, load_feature_cache
    from .runner import sha256

    directory = output / ("FT" + str(seed)) / arm
    audit_path = directory / "training_audit.json"
    audit = json_read(audit_path)
    checkpoint_path = directory / "model_epoch20.pt"
    require(audit["status"] == "COMPLETE" and audit["seed"] == seed and audit["arm"] == arm
            and audit["epoch"] == 20 and audit["updates"] == 1500
            and sha256(checkpoint_path) == audit["checkpoint_sha256"], "P0 fixed endpoint identity changed")
    source, c, _ = source_config(output)
    model = make_student(c, source, device)
    packed = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    require(packed["protocol"] == PROTOCOL and packed["arm"] == arm and packed["seed"] == seed
            and packed["stagea_sha256"] == source["checkpoint_sha256"]
            and packed["epoch"] == 20 and packed["global_step"] == 1500,
            "wrong P0 student checkpoint metadata")
    model.core.load_state_dict(packed["state_dict"], strict=True)
    model.adapter.load_state_dict(packed["adapter_state_dict"], strict=True)
    model.eval().requires_grad_(False)
    loader = DataLoader(EvalDataset(), batch_size=64, shuffle=False, num_workers=0)
    probabilities, logits_all, positives, negatives = [], [], [], []
    feature = torch.from_numpy(features).to(device)
    with torch.no_grad():
        for batch_index, (indices, images) in enumerate(loader):
            start = batch_index * 64
            expected = torch.arange(start, start + len(indices))
            require(torch.equal(indices, expected), "P0 VAL image order changed")
            ix = indices.numpy()
            values = model(images.to(device), feature[indices.to(device)])
            require(torch.isfinite(values["p"]).all() and torch.isfinite(values["logits"]).all(),
                    "nonfinite P0 VAL output")
            probabilities.append(values["p"].cpu().numpy())
            logits_all.append(values["logits"].cpu().numpy())
            positives.append(values["positive"].cpu().numpy())
            negatives.append(values["negative"].cpu().numpy())
    p = np.concatenate(probabilities)
    logits = np.concatenate(logits_all)
    positive, negative = np.concatenate(positives), np.concatenate(negatives)
    task = task_metrics(labels, logits)
    concept, concept_rows = concept_metrics(p, targets, valid)
    weight = model.core.c2y_model[0].weight.detach().cpu().numpy().reshape(200, 112, 32)
    polarity = polarity_metrics(logits, positive, negative, labels, targets, valid,
                                np.asarray(states), np.asarray(reliable), weight)
    result = dict(arm=arm, seed=seed, epoch=20, updates=1500, **task, **concept, **polarity,
        stagea_sha256=source["checkpoint_sha256"], checkpoint_sha256=sha256(checkpoint_path),
        training_audit_sha256=sha256(audit_path), TEST_opened=False)
    target_dir = output / "evaluation/per_seed" / ("FT" + str(seed)) / arm
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_write(target_dir / "raw_image_level_concept_metrics.csv", concept_rows)
    arrays = target_dir / "predictions.npz"
    with arrays.open("xb") as stream:
        np.savez_compressed(stream, image_ids=np.asarray([row["image_id"] for row in rows]),
            labels=labels, probabilities=p, logits=logits, positive=positive, negative=negative,
            raw_targets=targets, valid_raw_mask=valid)
    json_write(target_dir / "metrics.json", result)
    del model
    torch.cuda.empty_cache()
    return result


def run(output, device):
    import torch

    gate = json_read(output / "ALL_TRAINING_COMPLETE.json")
    require(gate["status"] == "COMPLETE" and gate["protocol"] == PROTOCOL,
            "all 16 fixed P0 training endpoints must complete before VAL")
    rows, labels, targets, valid, features, EvalDataset = val_inputs(output)
    with np.load(RAW_RUN / "TRAIN_L_raw_targets.npz", allow_pickle=False) as archive:
        states, reliable = archive["class_states"], archive["class_reliable"]
    result_rows = []
    for seed in FT_SEEDS:
        for arm in ARMS:
            path = output / "evaluation/per_seed" / ("FT" + str(seed)) / arm / "metrics.json"
            if path.exists():
                record = json_read(path)
                require(record["seed"] == seed and record["arm"] == arm
                        and record["checkpoint_sha256"] ==
                            json_read(output / ("FT" + str(seed)) / arm / "training_audit.json")["checkpoint_sha256"],
                        "completed P0 evaluation identity changed")
            else:
                record = evaluate_arm(output, seed, arm, device, rows, labels, targets, valid,
                                      features, EvalDataset, states, reliable)
            result_rows.append(record)
    per_seed_path = output / "per_seed_metrics.csv"
    csv_write(per_seed_path, result_rows)
    json_write(output / "FINAL_VAL_COMPLETE.json", dict(status="COMPLETE", protocol=PROTOCOL,
        val_images=1196, raw_valid_slots=int(valid.sum()), endpoints=gate["endpoints"],
        per_seed_metrics_sha256=sha256(per_seed_path), TEST_opened=False,
        validation_used_for_model_or_checkpoint_selection=False))
    print("P0_VAL1196_COMPLETE", output, "TEST unopened", flush=True)

