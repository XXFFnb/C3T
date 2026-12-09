"""TRAIN-only construction and stateless, matched real-image views. No KNN/synthesis."""
from collections import Counter
import json
from pathlib import Path
import pickle
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from .audit import ROOT, PACKAGE, require, sha, json_new, npz_new, array_sha
from .native import native_forward, check_original_path


def load_protocol(seed):
    config = json.loads((PACKAGE / "protocol.json").read_text(encoding="utf-8"))
    baseline = json.loads((PACKAGE / "reference/F0_protocol.json").read_text(encoding="utf-8"))
    for key, value in baseline.items():
        if key not in ("protocol", "arms", "seed_sources"):
            require(config.get(key) == value, "Concept-Faithful F0 protocol changed: " + key)
    fixed = dict(protocol="concept-consistent-reweight-cub-fixed-v1", arms=["F0", "RW", "CW"],
        hard_margin_quantile=.25, quantile_method="linear", low_margin_comparison="less_than_or_equal",
        concept_distance="mean_squared_euclidean_all112_float64",
        consistency_comparison="strict_true_distance_less_than_rival", upweight=2, ordinary_weight=1,
        batch_weight_normalization="raw_sample_weight_divided_by_batch_mean", random_weight_seed=390041,
        weight_teacher_view="original_C0_CenterCrop299", weight_plan_selection="TRAIN_only_once_before_all_training")
    require(all(config.get(k) == v for k, v in fixed.items()), "fixed reweighting protocol changed")
    require(set(config) == set(baseline) | set(fixed), "undeclared configuration key")
    require(not {"rho", "rival_weight", "contrast_temperature", "top_concepts", "report_pairs_zero_based", "anchor_policy"}.intersection(config),
            "no contrastive mechanism, selected VAL class list or historical anchor dependency is allowed")
    require(str(seed) in config["seed_sources"], "seed requires its own clean checkpoint/provenance; no fallback")
    source = config["seed_sources"][str(seed)]
    require(source["checkpoint"].startswith("clean_baseline/runs/")
            and Path(source["checkpoint"]).name == f"clean_sscbm_seed{seed}_final_epoch100.pt", "wrong seed/clean checkpoint")
    require("anchor_run" not in source, "do not consume historical contrastive anchors or trained models")
    if seed == 0:
        require(source == baseline["seed_sources"]["0"], "seed0 must use the original clean StageA source")
    else:
        require(source["checkpoint_sha256"] != baseline["seed_sources"]["0"]["checkpoint_sha256"], "cannot relabel seed0 weights")
    return config, source


def provenance_membership(source, seed):
    provenance = json.loads((ROOT / source["provenance"]).read_text(encoding="utf-8"))
    require(provenance["seed"] == seed and provenance["status"] == "COMPLETE"
            and provenance["protocol"] == f"clean-sscbm-stagea-seed{seed}-v1"
            and provenance["completed_epochs"] == 100 and provenance["optimizer_steps"] == 7400
            and provenance["test_accessed"] is False
            and provenance["historical_checkpoint_loaded"] is False,
            "not an independently trained clean Stage A seed")
    checkpoint = provenance["final_checkpoint"]
    require(checkpoint["path"] == source["checkpoint"] and checkpoint["sha256"] == source["checkpoint_sha256"],
            "checkpoint/provenance binding mismatch")
    chosen = list(map(int, provenance["L_membership"]))
    require(len(chosen) == len(set(chosen)) == 600, "invalid clean TRAIN concept-L membership")
    if source.get("permission_reference"):
        require(sha(ROOT / source["permission_reference"]) == source["permission_reference_sha256"],
                "permission reference SHA mismatch")
        reference = json.loads((ROOT / source["permission_reference"]).read_text(encoding="utf-8"))
        require(chosen == reference["dataset"]["chosen_global_indices"], "clean permission reference mismatch")
    return chosen


def identity(row, index, config, concept_L=False):
    label = int(row["class_label"])
    require(0 <= label < 200, "non-zero-based/invalid task label")
    old = str(row["img_path"])
    relative = old.split("CUB_200_2011/images/")[-1] if "CUB_200_2011/images/" in old else old.split("/images/")[-1]
    image_root = (ROOT / config["images"]).resolve()
    path = (image_root / relative).resolve()
    require(path.is_relative_to(image_root), "image path escapes declared root")
    key = path.relative_to(image_root).as_posix()
    folder = key.split("/")[0]
    require(int(folder.split(".", 1)[0]) - 1 == label, "TRAIN-defined class ID/path mismatch")
    return dict(global_index=index, image_id=str(row["id"]), label=label, physical_key=key,
                class_name=folder.split(".", 1)[1], path=str(path), concept_L=bool(concept_L))


def check_unique(rows):
    for field in ("image_id", "physical_key", "path"):
        require(len({row[field] for row in rows}) == len(rows), "duplicate split identity: " + field)


def load_train(config, source, seed, guard):
    require(sha(ROOT / config["train"]) == config["train_sha256"], "original TRAIN bytes changed")
    chosen = provenance_membership(source, seed)
    chosen_set = set(chosen)
    with (ROOT / config["train"]).open("rb") as stream:
        raw = pickle.load(stream)
    require(len(raw) == config["train_count"] and all(0 <= i < len(raw) for i in chosen), "TRAIN count/permission range mismatch")
    rows = []
    targets = np.full((len(raw), 112), np.nan, np.float32)
    # Pickle deserializes the original record file; attribute_label is indexed ONLY here for L.
    # U concepts are never extracted, converted, cached, supplied to a model, or used as prototypes.
    for index, row in enumerate(raw):
        rows.append(identity(row, index, config, index in chosen_set))
        if index in chosen_set:
            values = np.asarray(row["attribute_label"], dtype=np.float32)
            require(values.shape == (112,) and np.isfinite(values).all() and np.isin(values, [0, 1]).all(),
                    "illegal concept-L vector")
            targets[index] = values
    del raw
    check_unique(rows)
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    permission = np.asarray([row["concept_L"] for row in rows], dtype=bool)
    require(set(labels.tolist()) == set(range(200)) and int(permission.sum()) == 600, "TRAIN must cover all 200 classes")
    require(np.isnan(targets[~permission]).all(), "concept-U values escaped sanitization")
    for y in range(200):
        require(int(((labels == y) & permission).sum()) == 3, "legal concept-L support must be three/class")
    if seed == 0:
        seen, first_three = Counter(), []
        for i, y in enumerate(labels):
            if seen[int(y)] < 3:
                first_three.append(i); seen[int(y)] += 1
        require(chosen == first_three, "seed0 historical first-three membership mismatch")
    class_names = {y: next(row["class_name"] for row in rows if row["label"] == y) for y in range(200)}
    guard.images = {Path(row["path"]).resolve() for row in rows}
    historical = json.loads((ROOT / config["image_reference"]).read_text(encoding="utf-8"))["input_sha256"]
    for row in rows:
        key = str(Path(row["path"]).relative_to(ROOT))
        row["image_sha256"] = sha(row["path"])
        require(historical.get(key) == row["image_sha256"], "TRAIN image differs from clean C0 input: " + key)
    return rows, labels, permission, targets, class_names


def eval_transform(config):
    return transforms.Compose([transforms.CenterCrop(config["eval_crop_size"]), transforms.ToTensor(),
        transforms.Normalize(config["normalization_mean"], config["normalization_std"])])


def make_views(config):
    # Reuse the exact C0 CenterCrop/ToTensor/Normalize components, not new defaults.
    inference = eval_transform(config)
    crop = inference.transforms[0]
    primary = transforms.Compose(inference.transforms[1:])
    secondary = transforms.Compose([
        transforms.RandomHorizontalFlip(p=config["secondary_augmentation"]["flip_p"])
    ] + inference.transforms[1:])
    return crop, primary, secondary


def view_seed(seed, epoch, index, view, config):
    return int((config["augmentation_seed_offset"] + seed * 10000019
                + (((epoch - 1) * config["train_count"] + index) * 2 + view)) % (2 ** 32))


def seeded_view(image, transform, seed):
    # Save/restore CPU RNGs. Do not call torch.manual_seed here (it also seeds CUDA).
    state = (random.getstate(), np.random.get_state(), torch.random.get_rng_state())
    try:
        random.seed(seed); np.random.seed(seed); torch.random.default_generator.manual_seed(seed)
        return transform(image.copy())
    finally:
        random.setstate(state[0]); np.random.set_state(state[1]); torch.random.set_rng_state(state[2])


class TrainViews(Dataset):
    def __init__(self, rows, labels, permission, targets, config, seed):
        self.rows, self.labels, self.permission, self.targets = rows, labels, permission, targets
        self.config, self.seed = config, seed
        self.crop, self.primary, self.secondary = make_views(config)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        epoch, index = key
        seeds = [view_seed(self.seed, epoch, index, view, self.config) for view in (0, 1)]
        with Image.open(self.rows[index]["path"]) as file:
            image = file.convert("RGB")
        cropped = self.crop(image)
        primary = self.primary(cropped.copy())
        secondary = seeded_view(cropped, self.secondary, seeds[1])
        return dict(index=index, y=int(self.labels[index]), L=bool(self.permission[index]),
                    c=torch.from_numpy(self.targets[index].copy()), primary=primary, secondary=secondary,
                    view_seeds=torch.tensor(seeds, dtype=torch.int64))


class EvalImages(Dataset):
    def __init__(self, rows, config):
        self.rows, self.transform = rows, eval_transform(config)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.rows[index]["path"]) as image:
            x = self.transform(image.convert("RGB"))
        return index, x


def training_loader(dataset, order, epoch, config):
    size = config["batch_size"]
    batches = [[(epoch, int(i)) for i in order[start:start + size]] for start in range(0, len(order), size)]
    return DataLoader(dataset, batch_sampler=batches, num_workers=config["num_workers"],
                      pin_memory=True, generator=torch.Generator().manual_seed(840001 + epoch))


def cache_train_teacher(teacher, rows, config, output, device):
    loader = DataLoader(EvalImages(rows, config), batch_size=64, shuffle=False,
                        num_workers=0, generator=torch.Generator().manual_seed(990001))
    values = {key: [] for key in ("p", "logits")}
    with torch.no_grad():
        for step, (_, images) in enumerate(loader):
            images = images.to(device)
            p, z, logits = native_forward(teacher, images)
            if step == 0:
                check_original_path(teacher, images, (p, z, logits), config)
            for key, value in (("p", p), ("logits", logits)):
                require(torch.isfinite(value).all(), "nonfinite TRAIN Teacher output")
                values[key].append(value.cpu().numpy())
            if (step + 1) % 10 == 0 or step + 1 == len(loader):
                print(f"TRAIN_TEACHER {min((step+1)*64, len(rows))}/{len(rows)}", flush=True)
    cache = {key: np.concatenate(value) for key, value in values.items()}
    npz_new(output / "teacher_train_native.npz", **cache)
    return cache


def load_val_for_evaluation(config, source, train_rows, class_names, guard):
    require(guard.phase == "EVALUATION_ONLY", "VAL is evaluation-only after all three arms finish")
    require(sha(ROOT / config["val"]) == config["val_sha256"], "original VAL bytes changed")
    with (ROOT / config["val"]).open("rb") as stream:
        raw = pickle.load(stream)
    require(len(raw) == config["val_count"], "VAL count changed")
    rows = [identity(row, i, config) for i, row in enumerate(raw)]
    # GT is for reporting only. EvalImages yields no labels/concepts to the model.
    concepts = np.asarray([row["attribute_label"] for row in raw], dtype=np.float32)
    del raw
    require(concepts.shape == (1198, 112) and np.isin(concepts, [0, 1]).all(), "invalid evaluation concept GT")
    check_unique(rows)
    for field in ("image_id", "physical_key", "path"):
        require(not {r[field] for r in train_rows}.intersection(r[field] for r in rows), "TRAIN/VAL identity overlap: " + field)
    require(all(r["class_name"] == class_names[r["label"]] for r in rows), "VAL disagrees with TRAIN class mapping")
    guard.images = {Path(r["path"]).resolve() for r in train_rows + rows}
    historical = json.loads((ROOT / config["image_reference"]).read_text(encoding="utf-8"))["input_sha256"]
    for row in rows:
        row["image_sha256"] = sha(row["path"])
        require(historical.get(str(Path(row["path"]).relative_to(ROOT))) == row["image_sha256"], "VAL image differs from original C0")
    train_by_hash, val_by_hash = {}, {}
    for row in train_rows:
        train_by_hash.setdefault(row["image_sha256"], []).append(row)
    for row in rows:
        val_by_hash.setdefault(row["image_sha256"], []).append(row)
    shared = set(train_by_hash) & set(val_by_hash)
    known_sha = "96c64ec1d30fa7071f3809feea6caadd89b941ea5cbcde7133af4c89e27583a4"
    require(shared == {known_sha}, "original known content overlap changed; refuse silently altered split")
    left, right = train_by_hash[known_sha], val_by_hash[known_sha]
    require(len(left) == len(right) == 1 and left[0]["image_id"] == "3340" and right[0]["image_id"] == "3310"
            and left[0]["global_index"] == 4458 and right[0]["global_index"] == 732
            and left[0]["label"] == right[0]["label"] == 57, "not the previously established same-class duplicate")
    limitation = dict(TRAIN_VAL_identity_disjoint=True, TRAIN_VAL_content_independent=False,
        new_VAL_labels_used_for_training=False, new_VAL_concepts_used_for_training=False,
        inherited_same_bytes=dict(sha256=known_sha, train_image_id="3340", val_image_id="3310", class_id=57),
        primary_val_images=1198, secondary_exclude_val_ids=["3310"],
        policy="retain original splits and full VAL primary result; report 1197-image sensitivity; never claim content independence")
    return rows, concepts, limitation
