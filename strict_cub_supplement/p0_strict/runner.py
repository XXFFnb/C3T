"""Owner-run strict raw-label P0 experiment. No VAL/TEST access before collection."""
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

import numpy as np

from .objectives import authorized_neighbor_pseudolabels, masked_bce, topk_c3t


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parents[1]
RAW_RUN = PACKAGE / "P0/runs/raw_supervision_v6"
TRAIN_MANIFEST = ROOT / "c3t/runs/seed0/TRAIN_manifest.csv"
VAL_MANIFEST = ROOT / "multi_competitor_c3t/runs/stagea0_ft0123/evaluation/image_manifest.csv"
VAL_MASK = ROOT / "cub_val1196/runs/sensitivity_v1/VAL1196_mask.csv"
IMAGE_ROOT = ROOT / "data/CUB_200_2011/images"
STAGEA_UPDATES = 7400
FT_UPDATES = 1500
FT_SEEDS = (0, 1, 2, 3)
ARMS = ("B", "C", "D", "M")
PROTOCOL = "cvpr27-p0-strict-raw-cub-v1"
RAW_ANNOTATION_SHA256 = "5ebb9782d589f41a9c046bc7c5b1365e01839308e7cf88cbe83c0fb6d5362d98"
RESNET34_SHA256 = "b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f"
RESNET50_SHA256 = "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a"
DINO_CONFIG_PATH = ROOT / "dino_sscbe/protocol.json"
DINO_ORIGIN = ROOT / "dino_sscbe/runs/seed0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_read(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_write(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def csv_write(path: Path, rows, fields=None):
    rows = list(rows)
    if fields is None:
        fields = list(rows[0]) if rows else []
    temporary = Path(path).with_name(Path(path).name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def require(condition, message):
    if not bool(condition):
        raise RuntimeError("P0 STRICT STOP: " + message)


def atomic_torch_save(path, value):
    import torch

    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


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


def configured_output(run_tag):
    require(run_tag and all(c.isascii() and (c.isalnum() or c in "_-") for c in run_tag),
            "run tag must contain only ASCII letters, digits, underscore or hyphen")
    output = PACKAGE / "P0/runs" / run_tag
    output.mkdir(parents=True, exist_ok=True)
    for variable, name in (("TORCH_HOME", "torch"), ("MPLCONFIGDIR", "matplotlib"),
                           ("XDG_CACHE_HOME", "xdg"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                           ("TMPDIR", "tmp")):
        cache = output / ".cache" / name
        cache.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(cache)
    return output


def read_manifest(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def train_rows_and_raw_targets(output):
    audit = json_read(RAW_RUN / "COVERAGE_AUDIT.json")
    require(audit["raw_attribute_file_sha256"] == RAW_ANNOTATION_SHA256,
        "raw annotation audit is not pinned to the reviewed source")
    require(audit["train_manifest_sha256"] == sha256(TRAIN_MANIFEST)
            and audit["concept_order_sha256"] == sha256(ROOT / "c3t/runs/seed0/concept_order.json")
            and audit["authorized_membership_sha256"] ==
                sha256(ROOT / "c3t/runs/seed0/TRAIN_L_attribute_members.csv"),
            "frozen TRAIN identity, concept mapping, or authorized L membership changed")
    require(audit["status"] == "PASS_COVERAGE" and audit["certainty"] == 4
            and audit["images"] == 4796 and audit["authorized_L_images"] == 600
            and audit["concepts"] == 112 and audit["C3T_effective_L_image_attribute_slots"] > 0,
            "raw audit did not pass the frozen support gate")
    targets_path = RAW_RUN / "TRAIN_L_raw_targets.npz"
    require(sha256(targets_path) == audit["raw_targets_sha256"], "raw target artifact SHA mismatch")
    manifest = read_manifest(TRAIN_MANIFEST)
    require(len(manifest) == 4796, "frozen TRAIN manifest is not TRAIN4796")
    with np.load(targets_path, allow_pickle=False) as archive:
        ids = archive["image_ids"].astype(str)
        labels = archive["train_labels"].astype(np.int64)
        legal = archive["legal_L"].astype(bool)
        targets = archive["targets"].astype(np.float32)
        valid = archive["valid"].astype(bool)
        class_states = archive["class_states"].astype(np.float32)
        class_reliable = archive["class_reliable"].astype(bool)
        effective = archive["effective_c3t"].astype(bool)
    require(np.array_equal(ids, np.asarray([row["image_id"] for row in manifest]))
            and np.array_equal(labels, np.asarray([int(row["class_id"]) for row in manifest]))
            and np.array_equal(legal, np.asarray([row["concept_L"] == "True" for row in manifest])),
            "raw target identity/order differs from frozen TRAIN manifest")
    require(np.isnan(targets[~valid]).all() and not valid[~legal].any()
            and np.isnan(targets[~legal]).all(), "TRAIN-U or invalid raw values entered supervision")
    require(int(legal.sum()) == 600 and np.array_equal(valid, np.isfinite(targets)),
            "raw certainty mask and authorized membership differ")
    rows = []
    for index, row in enumerate(manifest):
        relative = row["physical_key"]
        path = (IMAGE_ROOT / relative).resolve()
        require(path.is_relative_to(IMAGE_ROOT.resolve()), "TRAIN image path escaped CUB root")
        require(path.is_file() and sha256(path) == row["image_sha256"],
                "TRAIN image identity/hash differs at global index " + str(index))
        rows.append(dict(global_index=index, image_id=ids[index], label=int(labels[index]),
                         concept_L=bool(legal[index]), path=str(path), physical_key=relative,
                         image_sha256=row["image_sha256"]))
    json_write(output / "TRAIN_RAW_INPUT_IDENTITY.json", dict(
        manifest_sha256=sha256(TRAIN_MANIFEST), raw_targets_sha256=sha256(targets_path),
        raw_annotation_sha256=audit["raw_attribute_file_sha256"], authorized_images=600,
        valid_raw_slots=int(valid.sum()), unauthorized_U_attribute_values_used=0,
        historical_class_attr_data_10_read=False, historical_pseudolabels_read=False,
        historical_StageA_checkpoint_read=False, VAL_opened=False, TEST_opened=False))
    return rows, labels, legal, targets, valid, class_states, class_reliable, effective


def fixed_source_record():
    source_paths = {
        "train_manifest": TRAIN_MANIFEST,
        "raw_targets": RAW_RUN / "TRAIN_L_raw_targets.npz",
        "raw_audit": RAW_RUN / "COVERAGE_AUDIT.json",
        "concept_order": ROOT / "c3t/runs/seed0/concept_order.json",
        "train_members": ROOT / "c3t/runs/seed0/TRAIN_L_attribute_members.csv",
        "dino_train_feature_cache": ROOT / "dino_sscbe/runs/seed0/TRAIN_DINO_views.npz",
        "dino_train_cache_audit": ROOT / "dino_sscbe/runs/seed0/TRAIN_DINO_cache_audit.json",
        "p0_objectives": Path(__file__).with_name("objectives.py"),
        "p0_runner": Path(__file__),
        "p0_trainer": Path(__file__).with_name("trainer.py"),
        "p0_evaluator": Path(__file__).with_name("evaluator.py"),
        "sscbm_parent": ROOT / "models/sscbm.py",
        "clean_sscbm": ROOT / "clean_baseline/sscbm.py",
        "clean_construction": ROOT / "clean_baseline/construction.py",
        "cub_config": ROOT / "configs/CUB-200-2011.yaml",
        "dino_method": ROOT / "dino_sscbe/method.py",
        "native_data": ROOT / "concept_consistent_reweight/data.py",
        "native_forward": ROOT / "concept_consistent_reweight/native.py",
        "numeric_config": ROOT / "concept_consistent_reweight/run.py",
    }
    result = {name: sha256(path) for name, path in source_paths.items()}
    result["raw_annotation_file"] = json_read(RAW_RUN / "COVERAGE_AUDIT.json")["raw_attribute_file_sha256"]
    require(sha256(DINO_CONFIG_PATH) == "90fdc9ef63f9271032022926b95186224a112d575c2451dcbd824d958470ce44",
            "certified official DINO training protocol changed")
    result["dino_protocol"] = sha256(DINO_CONFIG_PATH)
    return result


def initialize_run(output):
    sources = fixed_source_record()
    resolved = dict(protocol=PROTOCOL, strict_raw_labels=True, StageA_epochs=100,
        StageA_updates=STAGEA_UPDATES, FT_epochs=20, FT_updates=FT_UPDATES,
        fine_tune_seeds=list(FT_SEEDS), arms=list(ARMS), C3T_weight=.1,
        concept_order_source="inherited verified data/cub_loader.py SELECTED_CONCEPTS; 112 selection provenance unresolved",
        no_VAL_selection=True, no_TEST_access=True, independent_StageA_runs=1)
    path = output / "RUN.json"
    if path.exists():
        old = json_read(path)
        require(old["source_sha256"] == sources and old["resolved_protocol"] == resolved,
                "registered source/protocol changed. Preserve this run and use a new --run-tag")
        return old
    require(all(item.name == ".cache" for item in output.iterdir()),
            "unregistered partial run directory. Preserve it and use a new --run-tag")
    record = dict(source_sha256=sources, resolved_protocol=resolved,
                  started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  TEST_opened=False, VAL_opened=False)
    json_write(path, record)
    return record


class RawImageDataset:
    """Dataset implementation is defined lazily so module import stays CPU-light."""
    def __new__(cls, *args, **kwargs):
        from PIL import Image
        import torch
        from torch.utils.data import Dataset
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode

        class DatasetImpl(Dataset):
            def __init__(self, rows, targets, valid, pseudo, pseudo_valid, stagea, seed):
                self.rows, self.targets, self.valid = rows, targets, valid
                self.pseudo, self.pseudo_valid, self.stagea, self.seed = pseudo, pseudo_valid, stagea, seed
                if stagea:
                    self.transform = transforms.Compose([
                        transforms.ColorJitter(brightness=32 / 255, saturation=(.5, 1.5)),
                        transforms.RandomResizedCrop(299, interpolation=InterpolationMode.BILINEAR),
                        transforms.RandomHorizontalFlip(), transforms.ToTensor(),
                        transforms.Normalize(mean=[.5] * 3, std=[2.] * 3)])
                else:
                    self.crop = transforms.CenterCrop(299)
                    self.primary = transforms.Compose([transforms.ToTensor(),
                        transforms.Normalize(mean=[.5] * 3, std=[2.] * 3)])
                    self.secondary = transforms.RandomHorizontalFlip(p=.5)

            def __len__(self):
                return len(self.rows)

            @staticmethod
            def seeded(call, image, seed):
                py_state, np_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
                try:
                    random.seed(seed)
                    np.random.seed(seed % (2 ** 32))
                    torch.manual_seed(seed % (2 ** 32))
                    return call(image)
                finally:
                    random.setstate(py_state)
                    np.random.set_state(np_state)
                    torch.set_rng_state(torch_state)

            def __getitem__(self, key):
                epoch, index = int(key[0]), int(key[1])
                with Image.open(self.rows[index]["path"]) as stream:
                    image = stream.convert("RGB")
                if self.stagea:
                    x = self.seeded(self.transform, image, self.seed + epoch * 1000003 + index * 17)
                else:
                    cropped = self.crop(image)
                    x = self.primary(cropped.copy())
                    seed = self.seed + epoch * 1000003 + index * 17 + 1
                    flipped = self.seeded(self.secondary, cropped, seed)
                    x_flip = self.primary(flipped)
                    return dict(index=index, primary=x, secondary=x_flip,
                        y=int(self.rows[index]["label"]), L=bool(self.rows[index]["concept_L"]),
                        c=torch.from_numpy(self.targets[index].copy()),
                        valid=torch.from_numpy(self.valid[index].copy()))
                pseudo = self.pseudo[index] if self.pseudo is not None else self.targets[index]
                pseudo_mask = self.pseudo_valid[index] if self.pseudo_valid is not None else self.valid[index]
                return (x, int(self.rows[index]["label"]), torch.from_numpy(self.targets[index].copy()),
                        torch.from_numpy(self.valid[index].copy()), torch.from_numpy(pseudo.copy()),
                        torch.from_numpy(pseudo_mask.copy()), bool(self.rows[index]["concept_L"]), index)

        return DatasetImpl(*args, **kwargs)


def raw_neighbor_cache(rows, targets, valid, legal, device, output):
    """Fresh ImageNet-ResNet50 cosine KNN. No historical feature or pseudo-label cache."""
    import torch
    from PIL import Image
    from sklearn.neighbors import NearestNeighbors
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from torchvision.models import resnet50

    path = output / "fresh_imagenet50_knn.npz"
    marker = output / "fresh_imagenet50_knn.json"
    if path.exists() and marker.exists():
        record = json_read(marker)
        require(record["status"] == "COMPLETE" and sha256(path) == record["sha256"]
                and record["raw_targets_sha256"] == sha256(RAW_RUN / "TRAIN_L_raw_targets.npz"),
                "fresh KNN cache differs from its immutable receipt")
        with np.load(path, allow_pickle=False) as data:
            return data["neighbors"], data["weights"]
    require(not path.exists() and not marker.exists(), "partial fresh KNN cache. Use a new run tag")
    weight_path = Path.home() / ".cache/torch/hub/checkpoints/resnet50-0676ba61.pth"
    require(weight_path.is_file() and sha256(weight_path) == RESNET50_SHA256,
            "original generic ImageNet ResNet50 weights unavailable or changed")
    raw = torch.load(weight_path, map_location="cpu", weights_only=True)
    model = resnet50(weights=None)
    incompatible = model.load_state_dict(raw, strict=True)
    require(not incompatible.missing_keys and not incompatible.unexpected_keys,
            "generic ResNet50 pretrained state did not load strictly")
    model.eval().to(device)
    transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])

    class FeatureDataset(Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            with Image.open(rows[index]["path"]) as stream:
                image = stream.convert("RGB")
            return index, transform(image)

    features = []
    loader = DataLoader(FeatureDataset(), batch_size=64, shuffle=False, num_workers=0)
    with torch.no_grad():
        for indices, images in loader:
            require(indices.tolist() == list(range(int(indices[0]), int(indices[0]) + len(indices))),
                    "fresh KNN TRAIN image order changed")
            features.append(model(images.to(device)).float().cpu().numpy())
    features = np.concatenate(features)
    reference = np.flatnonzero(legal)
    knn = NearestNeighbors(n_neighbors=3, metric="cosine")
    knn.fit(features[reference])
    distances, local = knn.kneighbors(features)
    # sklearn preserves the float32 feature dtype in its distance output.
    # Normalize the fixed inverse-distance weights in float64 so the audited
    # row-sum tolerance reflects arithmetic precision, not float32 rounding.
    distances = distances.astype(np.float64)
    weights = 1 / (distances + 1e-6)
    weights /= weights.sum(1, keepdims=True)
    neighbors = reference[local]
    require(np.isin(neighbors, reference).all(),
            "fresh KNN includes a non-authorized TRAIN source")
    require(np.isfinite(features).all(), "fresh KNN contains nonfinite generic-image features")
    require(np.isfinite(weights).all() and (weights >= 0).all()
            and np.allclose(weights.sum(1), 1, atol=1e-12, rtol=0),
            "fresh KNN inverse-distance weights are nonfinite or not normalized")
    pseudo, pseudo_valid = authorized_neighbor_pseudolabels(targets, valid, legal, neighbors, weights)
    with path.open("xb") as stream:
        np.savez_compressed(stream, features=features, reference_global_indices=reference,
                            neighbors=neighbors, weights=weights, pseudo_targets=pseudo,
                            pseudo_valid=pseudo_valid)
    record = dict(status="COMPLETE", protocol=PROTOCOL, images=4796, labeled_reference_images=600,
        K=3, metric="cosine", weighting="inverse_distance_plus_1e-6_normalized",
        pretrained_weight_sha256=sha256(weight_path), raw_targets_sha256=sha256(RAW_RUN / "TRAIN_L_raw_targets.npz"),
        source_membership="TRAIN-L only", certainty_mask_respected=True,
        normalized_over_neighbors_with_valid_raw_slot=True, historical_KNN_or_pseudolabels_read=False,
        sha256=sha256(path), VAL_opened=False, TEST_opened=False)
    json_write(marker, record)
    del model
    return neighbors, weights


def build_stagea_model(device, valid_targets, legal):
    import torch
    import yaml
    from torchvision.models import resnet34
    from clean_baseline.construction import construct_clean_model
    from clean_baseline.sscbm import CleanSSCBM
    from clean_baseline.pretrained_verification import verify_pretrained_state

    weight_path = Path.home() / ".cache/torch/hub/checkpoints/resnet34-b627a593.pth"
    require(weight_path.is_file() and sha256(weight_path) == RESNET34_SHA256,
            "original generic ImageNet ResNet34 weights unavailable or changed")
    pretrained = torch.load(weight_path, map_location="cpu", weights_only=True)
    support = valid_targets[legal].sum(0).astype(np.float32)
    positive = np.nansum(valid_targets[legal], axis=0)
    element_weights = np.ones(112, dtype=np.float32)
    valid_counts = np.isfinite(valid_targets[legal]).sum(0)
    observed = valid_counts > 0
    positive_present = positive > 0
    element_weights[observed & positive_present] = (
        valid_counts[observed & positive_present] / positive[observed & positive_present] - 1).astype(np.float32)
    element_weights[observed & ~positive_present] = 1.0
    raw_config = yaml.safe_load((ROOT / "configs/CUB-200-2011.yaml").read_text(encoding="utf-8"))
    cfg = {key: value for key, value in raw_config.items()
           if key not in {"dataset_config", "runs", "intervention_config"}}
    cfg.update(raw_config["runs"][0])
    cfg.update(c_extractor_arch="resnet34", model_pretrain_path=None)

    def local_resnet34(pretrained=True):
        require(pretrained is True, "StageA did not request generic pretrained ResNet34")
        model = resnet34(weights=None)
        incompatible = model.load_state_dict(pretrained_state, strict=True)
        require(not incompatible.missing_keys and not incompatible.unexpected_keys,
                "generic pretrained ResNet34 state did not load strictly")
        verify_pretrained_state(model, pretrained_state)
        return model

    pretrained_state = pretrained
    model = construct_clean_model(112, 200, dict(cfg, c_extractor_arch=local_resnet34),
                                  imbalance=element_weights.tolist())
    require(type(model) is CleanSSCBM and len(model.state_dict()) == 450
            and all(parameter.requires_grad for parameter in model.parameters()),
            "fresh StageA native layout or trainable scope changed")
    verify_pretrained_state(model.pre_concept_model, pretrained)
    model.training_intervention_prob = .25
    return model.to(device), element_weights


def state_sha(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def train_stagea(output, rows, labels, legal, targets, valid, class_states, class_reliable, effective, device):
    import torch
    import yaml
    from torch.utils.data import DataLoader
    from torchvision.models import resnet34

    stage = output / "stagea"
    stage.mkdir(exist_ok=True)
    dataset_meta = stage / "INPUTS.json"
    audit = json_read(RAW_RUN / "COVERAGE_AUDIT.json")
    neighbors, weights = raw_neighbor_cache(rows, targets, valid, legal, device, output)
    pseudo, pseudo_valid = authorized_neighbor_pseudolabels(targets, valid, legal, neighbors, weights)
    order_rng = np.random.RandomState(20261126)
    order = np.stack([order_rng.permutation(len(rows)) for _ in range(100)]).astype(np.int64)
    npz_path = stage / "epoch_orders.npz"
    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as saved:
            saved_order = saved["order"]
        require(np.array_equal(order, saved_order), "StageA frozen epoch order changed")
    else:
        with npz_path.open("xb") as stream:
            np.savez_compressed(stream, order=order)
    stable_inputs = dict(raw_targets_sha256=sha256(RAW_RUN / "TRAIN_L_raw_targets.npz"),
        raw_audit_sha256=sha256(RAW_RUN / "COVERAGE_AUDIT.json"),
        knn_sha256=sha256(output / "fresh_imagenet50_knn.npz"),
        train_manifest_sha256=sha256(TRAIN_MANIFEST), epochs=100, updates=7400,
        L_valid_BCE_only=True, U_pseudo_source="fresh generic ImageNet ResNet50 cosine KNN over authorized L only",
        H_references_used_by_StageA=False, historical_class_attr_data_10_read=False,
        historical_pseudolabels_or_StageA_checkpoint_read=False, VAL_opened=False, TEST_opened=False)
    if dataset_meta.exists():
        require(json_read(dataset_meta) == stable_inputs, "StageA input protocol changed")
    else:
        json_write(dataset_meta, stable_inputs)
    ckpt_path = stage / "checkpoint_latest.pt"
    completed_path = stage / "COMPLETE.json"
    if completed_path.exists():
        record = json_read(completed_path)
        require(record["status"] == "COMPLETE" and record["updates"] == STAGEA_UPDATES
                and sha256(stage / record["checkpoint"]) == record["checkpoint_sha256"],
                "StageA completion record changed")
        return stage / record["checkpoint"]

    model, element_weights = build_stagea_model(device, targets, legal)
    settings = model.configure_optimizers()
    optimizer, scheduler = settings["optimizer"], settings["lr_scheduler"]
    start_epoch, next_batch, total_updates = 1, 0, 0
    curves, batch_rows, exposure = [], [], np.zeros(len(rows), dtype=np.int64)
    initial_hash = state_sha(model.state_dict())
    if ckpt_path.exists():
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        require(saved["input_identity"] == stable_inputs and saved["initial_state_sha256"] == initial_hash,
                "StageA recovery checkpoint does not match this source/config")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch, total_updates = saved["epoch"], saved["global_step"]
        curves, batch_rows, exposure = saved["curves"], saved["batch_rows"], saved["exposure"]
        restore_rng(saved["rng"])
        require(total_updates == (start_epoch - 1) * 74,
                "StageA recovery cursor and optimizer update count differ")

    dataset = RawImageDataset(rows, targets, valid, pseudo, pseudo_valid, True, 711031)
    for epoch in range(start_epoch, 101):
        model.train()
        epoch_order = order[epoch - 1]
        batches = [epoch_order[index:index + 64] for index in range(0, 4736, 64)]
        require(len(batches) == 74, "StageA original fixed batch schedule differs")
        for batch_index in range(74):
            selected = batches[batch_index]
            items = [dataset[(epoch, int(index))] for index in selected]
            images = torch.stack([item[0] for item in items]).to(device)
            y = torch.as_tensor([item[1] for item in items], dtype=torch.long, device=device)
            targets_batch = torch.stack([item[2] for item in items]).to(device)
            valid_batch = torch.stack([item[3] for item in items]).to(device)
            pseudo_batch = torch.stack([item[4] for item in items]).to(device)
            pseudo_valid_batch = torch.stack([item[5] for item in items]).to(device)
            legal_batch = torch.as_tensor([item[6] for item in items], dtype=torch.bool, device=device)
            indices = np.asarray([item[7] for item in items], dtype=np.int64)
            safe_targets = torch.where(valid_batch, targets_batch, torch.zeros_like(targets_batch))
            shared_intervention = torch.bernoulli(torch.full((112,), .25, device=device)).bool()
            intervention = shared_intervention[None, :] & legal_batch[:, None] & valid_batch
            require(not intervention[~legal_batch].any()
                    and not (intervention & ~valid_batch).any(),
                    "StageA intervention exceeded authorized certainty-4 slots")
            optimizer.zero_grad(set_to_none=True)
            # CleanSSCBM rejects external interventions. Bypass that wrapper
            # only after the targets and intervention mask have been bounded
            # to the authorized, certainty-4 raw-label cells above.
            from models.sscbm import SSCBM
            c_sem, _, c_unlabeled, logits = SSCBM._forward(
                model, images, c=safe_targets, y=y, l=legal_batch, train=True,
                intervention_idxs=intervention)
            task = torch.nn.functional.cross_entropy(logits, y)
            labeled_bce = masked_bce(c_sem, targets_batch, valid_batch, legal_batch,
                                     torch.as_tensor(element_weights, device=device))
            pseudo_mask = pseudo_valid_batch & (~legal_batch[:, None])
            unlabeled_bce = masked_bce(c_unlabeled, pseudo_batch, pseudo_mask)
            loss = task + labeled_bce + .1 * unlabeled_bce
            require(torch.isfinite(loss), "nonfinite StageA loss")
            loss.backward()
            gradients = []
            for name, parameter in model.named_parameters():
                require(parameter.grad is not None and torch.isfinite(parameter.grad).all(),
                        "missing/nonfinite StageA gradient " + name)
                gradients.append(float(parameter.grad.detach().double().square().sum()))
            gradient_norm = float(np.sqrt(sum(gradients)))
            optimizer.step()
            total_updates += 1
            exposure[indices] += 1
            batch_rows.append(dict(epoch=epoch, batch=batch_index + 1, global_step=total_updates,
                images=64, L_images=int(legal_batch.sum()), valid_L_slots=int(valid_batch.sum()),
                pseudo_U_slots=int(pseudo_mask.sum()), C3T_training_slots=0,
                intervention_slots=int(intervention.sum()), intervention_probability=.25,
                intervention_mask_restricted_to_valid_raw_L=True,
                task_CE=float(task.detach()),
                raw_L_BCE=float(labeled_bce.detach()), fresh_L_neighbor_U_BCE=float(unlabeled_bce.detach()),
                loss=float(loss.detach()), gradient_norm=gradient_norm,
                image_indices_sha256=hashlib.sha256(indices.tobytes()).hexdigest()))
            if batch_index == 73:
                scheduler.step(float(loss.detach()))
        epoch_rows = batch_rows[-74:]
        curves.append(dict(epoch=epoch, optimizer_updates=total_updates, images=4736,
            L_images=sum(row["L_images"] for row in epoch_rows),
            raw_valid_L_slots=sum(row["valid_L_slots"] for row in epoch_rows),
            pseudo_U_slots=sum(row["pseudo_U_slots"] for row in epoch_rows),
            mean_loss=float(np.mean([row["loss"] for row in epoch_rows])),
            last_TRAIN_loss=float(loss.detach()), lr=optimizer.param_groups[0]["lr"]))
        saved = dict(input_identity=stable_inputs, initial_state_sha256=initial_hash,
            model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            epoch=epoch + 1, global_step=total_updates, curves=curves,
            batch_rows=batch_rows, exposure=exposure, rng=capture_rng(device))
        atomic_torch_save(ckpt_path, saved)
        csv_write(stage / "batch_receipts.csv", batch_rows)
        csv_write(stage / "epoch_curves.csv", curves)
        print("P0_STAGEA", epoch, "/100", "updates", total_updates, "VAL unopened", flush=True)

    require(total_updates == STAGEA_UPDATES and int(exposure.sum()) == 473600
            and int(exposure.max()) <= 100,
            "StageA did not meet the fixed 7400-update/drop-last exposure budget")
    checkpoint = stage / "stagea_epoch100.pt"
    atomic_torch_save(checkpoint, dict(state_dict={k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()}, epoch=100, global_step=7400,
        protocol=PROTOCOL, imageNet_resnet34_sha256=RESNET34_SHA256,
        raw_targets_sha256=stable_inputs["raw_targets_sha256"],
        KNN_sha256=stable_inputs["knn_sha256"], class_attribute_weights=torch.as_tensor(element_weights)))
    record = dict(status="COMPLETE", protocol=PROTOCOL, checkpoint=checkpoint.name,
        checkpoint_sha256=sha256(checkpoint), initial_state_sha256=initial_hash,
        final_state_sha256=state_sha(model.state_dict()), epochs=100, updates=total_updates,
        StageA_seeds=1, labeled_BCE_valid_raw_slots_only=True,
        U_pseudo_labels_from_fresh_generic_ImageNet_KNN_L_only=True,
        historical_class_attr_data_10_read=False, historical_pseudolabel_or_StageA_read=False,
        sample_weights_derived_from_valid_raw_L_only=True, VAL_opened=False, TEST_opened=False)
    json_write(completed_path, record)
    print("P0_STAGEA_COMPLETE", checkpoint, "updates", total_updates, flush=True)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "stagea", "ft", "evaluate", "all"),
                        default="preflight")
    parser.add_argument("--run-tag", default="strict_raw_v1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", choices=("all", "0", "1", "2", "3"), default="all")
    parser.add_argument("--arm", choices=("all", "B", "C", "D", "M"), default="all")
    args = parser.parse_args()
    output = configured_output(args.run_tag)
    try:
        initialize_run(output)
        rows, labels, legal, targets, valid, states, reliable, effective = train_rows_and_raw_targets(output)
        if args.stage == "preflight":
            print("P0_TRAIN_ONLY_PREFLIGHT_PASS", "reliable_H_slots", int(reliable.sum()),
                  "ordered_opposing_class_pairs", json_read(RAW_RUN / "COVERAGE_AUDIT.json")[
                      "ordered_class_pairs_with_any_opposite_reliable_attribute"],
                  "potential_C3T_L_slots", int(effective.sum()), "VAL/TEST unopened", flush=True)
            return 0
        import torch
        require(torch.cuda.is_available() and args.device.startswith("cuda"), "owner GPU is required")
        device = torch.device(args.device)
        torch.cuda.set_device(device)
        if args.stage in ("stagea", "all"):
            np.random.seed(711031)
            random.seed(711031)
            torch.manual_seed(711031)
            torch.cuda.manual_seed_all(711031)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            train_stagea(output, rows, labels, legal, targets, valid, states, reliable, effective, device)
        if args.stage in ("ft", "all"):
            from .trainer import run as train_finetunes
            seeds = FT_SEEDS if args.seed == "all" else (int(args.seed),)
            arms = ARMS if args.arm == "all" else (args.arm,)
            train_finetunes(output, device, seeds, arms)
        if args.stage == "evaluate":
            from .evaluator import run as evaluate
            evaluate(output, device)
        if args.stage == "all":
            gate = output / "ALL_TRAINING_COMPLETE.json"
            require(gate.exists(), "all fine-tuning endpoints must finish before evaluation")
            from .evaluator import run as evaluate
            evaluate(output, device)
        return 0
    except BaseException as error:
        json_write(output / ("FAIL_" + args.stage + "_" + str(time.time_ns()) + ".json"),
                   dict(status="STOPPED", error=repr(error), traceback=traceback.format_exc(),
                        VAL_opened=False, TEST_opened=False, checkpoint_recovery="same RUN/config only"))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
