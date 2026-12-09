import os
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd


PBC_LABEL_MAP = {
    "Neutrophil": 0,
    "Eosinophil": 1,
    "Basophil": 2,
    "Monocyte": 3,
    "Lymphocyte": 4,
}

DERM7PT_GROUPS = {
    "basal cell carcinoma": 0,
    "blue nevus": 1,
    "clark nevus": 1,
    "combined nevus": 1,
    "congenital nevus": 1,
    "dermal nevus": 1,
    "recurrent nevus": 1,
    "reed or spitz nevus": 1,
    "melanoma": 2,
    "melanoma (in situ)": 2,
    "melanoma (less than 0.76 mm)": 2,
    "melanoma (0.76 to 1.5 mm)": 2,
    "melanoma (more than 1.5 mm)": 2,
    "melanoma metastasis": 2,
    "dermatofibroma": 3,
    "lentigo": 3,
    "melanosis": 3,
    "miscellaneous": 3,
    "vascular lesion": 3,
    "seborrheic keratosis": 4,
}


def normalize_cub_rel_path(img_path):
    if "CUB_200_2011/images/" in img_path:
        return img_path.split("CUB_200_2011/images/")[-1]
    if "/images/" in img_path:
        return img_path.split("/images/")[-1]
    return img_path


def make_sample_id(dataset, image_path, raw_id=None):
    if raw_id is not None and dataset == "CUB-200-2011":
        return f"cub:{raw_id}"
    return f"{dataset}:{str(image_path).replace(os.sep, '/')}"


def _cub_samples(root_dir, split, class_attr_data_dir):
    split_path = Path(root_dir) / class_attr_data_dir / f"{split}.pkl"
    with split_path.open("rb") as f:
        data = pickle.load(f)
    rows = []
    for item in data:
        rel_path = normalize_cub_rel_path(str(item["img_path"]))
        raw_id = item.get("id")
        rows.append({
            "sample_id": make_sample_id("CUB-200-2011", rel_path, raw_id),
            "image_path": rel_path,
            "class_label": int(item["class_label"]),
            "split": split,
        })
    return rows


def _awa2_samples(root_dir, split, seed):
    classes_path = Path(root_dir) / "classes.txt"
    classes = []
    with classes_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                classes.append(parts[1])
    cls_to_idx = {name: idx for idx, name in enumerate(classes)}

    img_paths = []
    labels = []
    for class_name in classes:
        class_dir = Path(root_dir) / "JPEGImages" / class_name
        names = sorted(name for name in os.listdir(class_dir) if name.endswith("jpg"))
        img_paths.extend(str(class_dir / name) for name in names)
        labels.extend([cls_to_idx[class_name]] * len(names))

    indices = list(range(len(img_paths)))
    random.seed(seed)
    indices = random.sample(indices, len(indices))
    random.shuffle(indices)

    train_size = int(len(indices) * 0.8)
    val_size = int(len(indices) * 0.1)
    if split == "train":
        selected = indices[:train_size]
    elif split in {"val", "valid"}:
        selected = indices[train_size:train_size + val_size]
        split = "val"
    elif split == "test":
        selected = indices[train_size + val_size:]
    else:
        raise ValueError(f"Unsupported AwA2 split: {split}")

    image_root = Path(root_dir) / "JPEGImages"
    rows = []
    for idx in selected:
        rel_path = os.path.relpath(img_paths[idx], image_root)
        rows.append({
            "sample_id": make_sample_id("AwA2", rel_path),
            "image_path": rel_path,
            "class_label": int(labels[idx]),
            "split": split,
        })
    return rows


def _pbc_samples(root_dir, split):
    csv_name = {
        "train": "pbc_attr_v1_train.csv",
        "val": "pbc_attr_v1_val.csv",
        "valid": "pbc_attr_v1_val.csv",
        "test": "pbc_attr_v1_test.csv",
    }[split]
    canonical_split = "val" if split == "valid" else split
    csv_path = Path(root_dir) / "PBC_dataset_normal_DIB" / csv_name
    df = pd.read_csv(csv_path)
    rows = []
    for _, row in df.iterrows():
        image_path = str(row["path"])
        rows.append({
            "sample_id": make_sample_id("PBC", image_path),
            "image_path": image_path,
            "class_label": int(PBC_LABEL_MAP[row["label"]]),
            "split": canonical_split,
        })
    return rows


def _build_file_mapping(image_dir):
    mapping = {}
    for root, _, files in os.walk(image_dir):
        for filename in files:
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                full_path = os.path.join(root, filename)
                rel_path = os.path.relpath(full_path, image_dir)
                mapping[rel_path.lower()] = rel_path
    return mapping


def _derm7pt_samples(root_dir, split):
    index_name = {
        "train": "train_indexes.csv",
        "val": "valid_indexes.csv",
        "valid": "valid_indexes.csv",
        "test": "test_indexes.csv",
    }[split]
    canonical_split = "val" if split == "valid" else split
    meta_path = Path(root_dir) / "meta" / "meta.csv"
    index_path = Path(root_dir) / "meta" / index_name
    image_dir = Path(root_dir) / "images"
    file_mapping = _build_file_mapping(str(image_dir))
    meta = pd.read_csv(meta_path)
    split_indexes = pd.read_csv(index_path)["indexes"].values
    data = meta[meta["case_num"].isin(split_indexes)].copy()
    rows = []
    for _, row in data.iterrows():
        image_name = str(row["derm"])
        image_path = file_mapping.get(image_name.lower(), image_name)
        rows.append({
            "sample_id": make_sample_id("7pt", image_path),
            "image_path": image_path,
            "class_label": int(DERM7PT_GROUPS[row["diagnosis"]]),
            "split": canonical_split,
        })
    return rows


def get_split_samples(
        dataset,
        root_dir,
        split="train",
        seed=42,
        class_attr_data_dir="class_attr_data_10",
):
    """Return split-specific samples with sample_id, image_path, class_label, split."""
    if dataset == "CUB-200-2011":
        return _cub_samples(root_dir, split, class_attr_data_dir)
    if dataset == "AwA2":
        return _awa2_samples(root_dir, split, seed)
    if dataset == "PBC":
        return _pbc_samples(root_dir, split)
    if dataset == "7pt":
        return _derm7pt_samples(root_dir, split)
    raise ValueError(f"Unsupported dataset: {dataset}")


def samples_by_class(samples, class_id, class_id_base=0):
    target_label = int(class_id) - int(class_id_base)
    return [sample for sample in samples if int(sample["class_label"]) == target_label]


def sample_id_set(samples):
    return {sample["sample_id"] for sample in samples}


def write_manifest_csv(samples, output_path):
    columns = ["sample_id", "image_path", "class_label", "split"]
    pd.DataFrame(samples, columns=columns).to_csv(output_path, index=False)
