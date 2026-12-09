"""TRAIN-only construction and stateless, matched real-image views. No KNN/synthesis."""
from collections import Counter
import json
from pathlib import Path
import pickle
import random
import shutil

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from .audit import ROOT, PACKAGE, require, sha, json_new, npz_new, array_sha
from .native import native_forward, check_original_path


def load_protocol(seed):
    config = json.loads((PACKAGE / "protocol.json").read_text(encoding="utf-8"))
    fixed = dict(protocol="nacr-concept-faithful-cub-fixed-v1", classes=200, concepts=112, embedding_size=32,
        train_count=4796, val_count=1198, concept_L_count=600, concept_L_per_class=3,
        arms=["F0", "FR", "FN"], epochs=20, batch_size=64, drop_last=False, num_workers=0,
        optimizer="Adam", head_lr=1e-4, native_lr=1e-5, betas=[.9, .999], eps=1e-8,
        weight_decay=0., rival_weight=.2, teacher_weight=.05, concept_weight=.1,
        contrast_temperature=.1, teacher_temperature=1., top_concepts=10, negative_classes=5,
        scheduler=None, epoch_selection="fixed_epoch20_only_after_all_training",
        ce_views="mean_primary_secondary", kl_views="mean_same_view_teacher_primary_secondary",
        bce_views="unweighted_primary_L_only", contrast_view="secondary_only",
        primary_augmentation=dict(type="C0_eval_CenterCrop299_ToTensor_Normalize", randomness=False),
        secondary_augmentation=dict(same_primary_center_crop=True, flip_p=.5),
        normalization_mean=[.5, .5, .5], normalization_std=[2., 2., 2.], eval_crop_size=299,
        anchor_policy="reuse_original_frozen_TRAIN_plan_exactly")
    require(all(config.get(k) == v for k, v in fixed.items()), "fixed first-round protocol changed")
    require("rho" not in config and "weak_augmentation" not in config and "strong_augmentation" not in config,
            "no rho or legacy appearance-changing augmentation in this protocol")
    require(str(seed) in config["seed_sources"],
            "seed is not registered with its own clean checkpoint/provenance; no legacy checkpoint fallback")
    source = config["seed_sources"][str(seed)]
    require(source["anchor_run"] == f"nacr/runs/seed{seed}", "must use this seed's original frozen TRAIN plan")
    require(source["checkpoint"].startswith("clean_baseline/runs/")
            and Path(source["checkpoint"]).name == f"clean_sscbm_seed{seed}_final_epoch100.pt",
            "seed/checkpoint naming or clean origin mismatch")
    if seed != 0:
        require(source["checkpoint_sha256"] != config["seed_sources"]["0"]["checkpoint_sha256"],
                "cannot reuse seed0 checkpoint as a new seed")
    else:
        require(source["checkpoint"] == "clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt"
                and source["checkpoint_sha256"] == "84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c",
                "seed0 must use the specified numeric-repair clean checkpoint")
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
    values = {key: [] for key in ("p", "z", "logits")}
    with torch.no_grad():
        for step, (_, images) in enumerate(loader):
            images = images.to(device)
            p, z, logits = native_forward(teacher, images)
            if step == 0:
                check_original_path(teacher, images, (p, z, logits), config)
            for key, value in (("p", p), ("z", z), ("logits", logits)):
                require(torch.isfinite(value).all(), "nonfinite TRAIN Teacher output")
                values[key].append(value.cpu().numpy())
            if (step + 1) % 10 == 0 or step + 1 == len(loader):
                print(f"TRAIN_TEACHER {min((step+1)*64, len(rows))}/{len(rows)}", flush=True)
    cache = {key: np.concatenate(value) for key, value in values.items()}
    npz_new(output / "teacher_train_native.npz", **cache)
    return cache


def build_frozen_train(labels, permission, concepts, cache, config, seed, output):
    require(cache["z"].shape == (len(labels), 112, 32) and cache["logits"].shape == (len(labels), 200),
            "unexpected TRAIN native cache")
    concept_prototypes = np.stack([concepts[(labels == y) & permission].astype(np.float64).mean(0) for y in range(200)])
    native_prototypes = np.stack([cache["z"][labels == y].astype(np.float64).mean(0) for y in range(200)]).astype(np.float32)
    scores = cache["logits"].astype(np.float64).copy()
    scores[np.arange(len(labels)), labels] = -np.inf
    # Stable ties use original zero-based class/concept IDs, never VAL information.
    rivals = np.argsort(-scores, axis=1, kind="stable")[:, :5].astype(np.int64)
    gap = concept_prototypes[labels] - concept_prototypes[rivals[:, 0]]
    fn_mask = np.argsort(-np.abs(gap), axis=1, kind="stable")[:, :10].astype(np.int64)
    rng = np.random.RandomState(config["random_mask_seed"] + seed)
    fr_mask = np.stack([rng.choice(112, 10, replace=False) for _ in labels]).astype(np.int64)
    generator = np.random.RandomState(config["schedule_seed_offset"] + seed)
    schedule = np.stack([generator.permutation(len(labels)) for _ in range(config["epochs"])]).astype(np.int64)
    require(np.isfinite(concept_prototypes).all() and np.isfinite(native_prototypes).all(), "nonfinite TRAIN prototype")
    require(not (rivals == labels[:, None]).any() and all(len(set(row)) == 5 for row in rivals), "invalid frozen rivals")
    require(all(len(set(row)) == 10 for mask in (fn_mask, fr_mask) for row in mask), "mask slots must be distinct")
    require(all(np.array_equal(np.sort(order), np.arange(len(labels))) for order in schedule), "incomplete TRAIN schedule")
    signed_selected = np.take_along_axis(gap, fn_mask, axis=1).astype(np.float32)
    frozen = dict(labels=labels, concept_L=permission, concept_prototypes=concept_prototypes.astype(np.float32),
        native_prototypes=native_prototypes, rivals=rivals, fn_mask=fn_mask, fr_mask=fr_mask,
        fn_signed_gap=signed_selected, schedule=schedule,
        class_counts=np.bincount(labels, minlength=200),
        concept_L_counts=np.bincount(labels[permission], minlength=200))
    npz_new(output / "frozen_train_plan.npz", **frozen)
    json_new(output / "train_construction_checks.json", dict(status="PASS", constructed_from="TRAIN_ONLY",
        class_ids=list(range(200)), concept_L_rows=int(permission.sum()), concept_U_GT_consumed=0,
        negative_slots=5, concept_slots=10, signed_selected_positive=int((signed_selected > 0).sum()),
        signed_selected_negative=int((signed_selected < 0).sum()), signed_selected_zero=int((signed_selected == 0).sum()),
        selection="Top10 abs(mu_y - mu_strongest_rival), preserve signed differences",
        concept_prototypes_source="authorized TRAIN concept-L only", native_prototypes_source="all frozen Teacher TRAIN native z",
        normalization=config["mask_normalization"], rival_source="frozen Teacher TRAIN logits; true class excluded",
        schedule_sha256=array_sha(schedule), student_embedding_detached=False, VAL_accessed=False, TEST_accessed=False))
    return frozen


def reuse_frozen_train_plan(config, source, seed, rows, labels, permission, concepts, initial_hash, output):
    """Copy the original sealed TRAIN-only arrays byte-for-byte; never load an old trained model.

    No fallback rebuild: a missing historical plan is a missing input, not permission
    to choose new rivals, masks, schedules or numerical prototype values.
    """
    historical = ROOT / source["anchor_run"]
    filenames = ("frozen_train_plan.npz", "preparation_audit.json", "train_manifest.json",
                 "train_construction_checks.json", "resolved_protocol.json")
    for name in filenames:
        require((historical / name).is_file(), "missing original TRAIN-only anchor input: " + str(historical / name))
    input_hashes = {str((historical / name).relative_to(ROOT)): sha(historical / name) for name in filenames}
    prep = json.loads((historical / "preparation_audit.json").read_text(encoding="utf-8"))
    membership = json.loads((historical / "train_manifest.json").read_text(encoding="utf-8"))
    construction = json.loads((historical / "train_construction_checks.json").read_text(encoding="utf-8"))
    old_protocol = json.loads((historical / "resolved_protocol.json").read_text(encoding="utf-8"))
    require(old_protocol["seed"] == seed and old_protocol["config"]["protocol"] == "nacr-cub-fixed-v1",
            "historical TRAIN plan belongs to another experiment/seed")
    require(old_protocol["source"] == {key: value for key, value in source.items() if key != "anchor_run"},
            "historical Teacher/clean seed provenance differs")
    baseline = json.loads((PACKAGE / "history_reference/protocol.json.txt").read_text(encoding="utf-8"))
    require({k: v for k, v in old_protocol["config"].items() if k != "seed_sources"}
            == {k: v for k, v in baseline.items() if k != "seed_sources"}, "historical fixed protocol differs from reference")
    require(prep["status"] == "PASS" and prep["checkpoint_sha256"] == source["checkpoint_sha256"]
            and prep["native_teacher_state_sha256"] == initial_hash and prep["strict_tensor_count"] == 450
            and prep["VAL_accessed"] is False and prep["TEST_accessed"] is False
            and prep["native_teacher_parameters_and_BN_unchanged"] is True,
            "historical anchors were not sealed under this exact clean Teacher")
    require(construction["status"] == "PASS" and construction["constructed_from"] == "TRAIN_ONLY"
            and construction["concept_U_GT_consumed"] == 0 and construction["concept_L_rows"] == 600
            and construction["VAL_accessed"] is False and construction["TEST_accessed"] is False,
            "historical anchor data permissions are not the approved TRAIN-only construction")
    require(prep["frozen_train_plan_sha256"] == input_hashes[str((historical / "frozen_train_plan.npz").relative_to(ROOT))],
            "original frozen TRAIN plan checksum does not match its preparation seal")
    require(membership["authorized_L_global_indices"] == np.flatnonzero(permission).tolist()
            and membership["U_GT_not_extracted"] is True and len(membership["rows"]) == len(rows),
            "historical TRAIN permission/identity scope differs")
    for old, current in zip(membership["rows"], rows):
        require(all(old[key] == current[key] for key in ("global_index", "image_id", "label", "physical_key", "concept_L", "image_sha256")),
                "historical TRAIN image identity/content differs")
    with np.load(historical / "frozen_train_plan.npz", allow_pickle=False) as packed:
        frozen = {key: packed[key] for key in packed.files}
    shapes = dict(labels=(4796,), concept_L=(4796,), concept_prototypes=(200, 112),
        native_prototypes=(200, 112, 32), rivals=(4796, 5), fn_mask=(4796, 10), fr_mask=(4796, 10),
        fn_signed_gap=(4796, 10), schedule=(20, 4796), class_counts=(200,), concept_L_counts=(200,))
    require(set(frozen) == set(shapes), "historical frozen plan array schema changed")
    for key, shape in shapes.items():
        require(frozen[key].shape == shape and np.isfinite(frozen[key]).all(), "invalid historical array: " + key)
    np.testing.assert_array_equal(frozen["labels"], labels)
    np.testing.assert_array_equal(frozen["concept_L"], permission)
    np.testing.assert_array_equal(frozen["class_counts"], np.bincount(labels, minlength=200))
    np.testing.assert_array_equal(frozen["concept_L_counts"], np.bincount(labels[permission], minlength=200))
    expected_concepts = np.stack([concepts[(labels == y) & permission].astype(np.float64).mean(0) for y in range(200)])
    np.testing.assert_array_equal(frozen["concept_prototypes"], expected_concepts.astype(np.float32))
    for name, size, maximum in (("rivals", 5, 200), ("fn_mask", 10, 112), ("fr_mask", 10, 112)):
        indices = frozen[name]
        require(indices.dtype == np.int64 and ((indices >= 0) & (indices < maximum)).all()
                and all(len(set(row)) == size for row in indices), "invalid historical indices: " + name)
    require(not (frozen["rivals"] == labels[:, None]).any(), "true class included among old rivals")
    gap = expected_concepts[labels] - expected_concepts[frozen["rivals"][:, 0]]
    np.testing.assert_array_equal(frozen["fn_mask"], np.argsort(-np.abs(gap), axis=1, kind="stable")[:, :10])
    np.testing.assert_array_equal(frozen["fn_signed_gap"], np.take_along_axis(gap, frozen["fn_mask"], axis=1).astype(np.float32))
    rng = np.random.RandomState(config["random_mask_seed"] + seed)
    np.testing.assert_array_equal(frozen["fr_mask"], np.stack([rng.choice(112, 10, replace=False) for _ in labels]))
    schedule_rng = np.random.RandomState(config["schedule_seed_offset"] + seed)
    expected_schedule = np.stack([schedule_rng.permutation(len(labels)) for _ in range(20)])
    np.testing.assert_array_equal(frozen["schedule"], expected_schedule)
    require(array_sha(frozen["schedule"]) == construction["schedule_sha256"], "historical schedule seal mismatch")
    shutil.copyfile(historical / "frozen_train_plan.npz", output / "frozen_train_plan.npz")
    require(sha(output / "frozen_train_plan.npz") == prep["frozen_train_plan_sha256"], "copied TRAIN plan is not byte-identical")
    for name, before in input_hashes.items():
        require(sha(ROOT / name) == before, "historical input changed during import: " + name)
    receipt = dict(status="PASS", seed=seed, historical_run=source["anchor_run"], historical_input_sha256=input_hashes,
        frozen_train_plan_sha256=prep["frozen_train_plan_sha256"], native_teacher_state_sha256=initial_hash,
        same_native_prototypes=True, same_concept_prototypes=True, same_FN_FR_masks=True, same_five_rivals=True,
        same_train_labels_permissions_and_schedule=True, byte_identical_frozen_plan=True,
        historical_trained_F0_FR_FN_checkpoints_loaded=False, anchor_rebuild=False, VAL_accessed=False, TEST_accessed=False)
    json_new(output / "historical_TRAIN_anchor_reuse.json", receipt)
    return frozen, receipt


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
