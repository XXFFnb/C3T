"""CUB overlay: unchanged records, quotas, transforms and sampling order."""

import numpy as np
from torch.utils.data import DataLoader

from data import cub_loader as legacy


def map_neighbor_indices(neighbors, labeled_global_indices):
    reference = np.asarray(labeled_global_indices, dtype=np.int64)
    mapped = []
    for info in neighbors:
        local = np.asarray(info["indices"], dtype=np.int64)
        if (local < 0).any() or (local >= len(reference)).any():
            raise ValueError("Neighbor index is outside the labeled reference")
        mapped.append(dict(indices=reference[local], weights=info["weights"]))
    return mapped


class CleanCUBDataset(legacy.CUBDataset):
    def __init__(self, pkl_file_paths, image_dir, labeled_ratio, training, **kwargs):
        if bool(training) != any("train" in str(path) for path in pkl_file_paths):
            raise ValueError("Training permission and split path must agree")
        self.clean_training = training
        super().__init__(pkl_file_paths=pkl_file_paths, image_dir=image_dir,
                         labeled_ratio=labeled_ratio, training=training, **kwargs)

    def nearest_neighbors_resnet(self, k=3):
        # Called by the original __init__ after it computes its unchanged quota.
        self.labeled_global_indices = [i for i in range(len(self.data)) if self.l_choice[i]]
        if not self.clean_training:
            # Eval forward never needs neighbor GT or a new feature extraction.
            return [dict(indices=np.array([i]), weights=np.array([1.0]))
                    for i in range(len(self.data))]
        if not self.labeled_global_indices or k <= 0:
            raise ValueError("KNN pseudo supervision requires a nonempty labeled reference")
        self.data = [dict(row, attribute_label=(row["attribute_label"] if self.l_choice[i]
                                               else [0.0] * len(row["attribute_label"])))
                     for i, row in enumerate(self.data)]
        local_neighbors = super().nearest_neighbors_resnet(k=k)
        return map_neighbor_indices(local_neighbors, self.labeled_global_indices)

    def __getitem__(self, idx):
        if self.clean_training:
            if any(not self.l_choice[int(i)] for i in self.neighbor[idx]["indices"]):
                raise ValueError("Neighbor concepts must come from authorized training rows")
            return super().__getitem__(idx)
        # Preserve GT for external eval metrics, but provide no GT neighbors.
        item = list(super().__getitem__(idx))
        item[4] = item[4].new_zeros(item[4].shape)
        return tuple(item)


def labeled_concept_imbalance(dataset):
    """Keep the original negative/positive BCE weight formula; use L only."""
    concepts = np.asarray([dataset.data[i]["attribute_label"]
                           for i in dataset.labeled_global_indices], dtype=float)
    if concepts.size == 0 or not np.isfinite(concepts).all():
        raise ValueError("Finite authorized concepts are required for BCE weights")
    positives = concepts.sum(axis=0)
    if (positives == 0).any():
        raise ValueError("Zero positive support: predeclare a fixed weight policy before training")
    return (len(concepts) / positives - 1).tolist()


def load_clean_data(pkl_paths, batch_size, labeled_ratio, training, seed=42,
                    root_dir="./data/CUB_200_2011", num_workers=1):
    # Exactly the transforms, shuffle and drop_last used by legacy.load_data.
    transforms = legacy.transforms
    if training:
        transform = transforms.Compose([
            transforms.ColorJitter(brightness=32 / 255, saturation=(0.5, 1.5)),
            transforms.RandomResizedCrop(299), transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5] * 3, std=[2] * 3),
        ])
    else:
        transform = transforms.Compose([
            transforms.CenterCrop(299), transforms.ToTensor(),
            transforms.Normalize(mean=[0.5] * 3, std=[2] * 3),
        ])
    dataset = CleanCUBDataset(pkl_file_paths=pkl_paths, image_dir="images",
                              labeled_ratio=labeled_ratio, training=training,
                              seed=seed, root_dir=root_dir, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=training,
                      drop_last=training, num_workers=num_workers)


def load_clean_train_validation(config, labeled_ratio=0.1, seed=42):
    """Explicit preparation API. It neither opens nor constructs a test split."""
    if config.get("sampling_percent", 1) != 1 or config.get("sampling_groups", False):
        raise ValueError("This minimal CUB baseline supports the unchanged 112-concept protocol")
    base = legacy.os.path.join(config["root_dir"], config.get("class_attr_data_dir", "class_attr_data_10"))
    legacy.seed_everything(seed)
    common = dict(batch_size=config["batch_size"], labeled_ratio=labeled_ratio,
                  seed=seed, root_dir=config["root_dir"], num_workers=config["num_workers"])
    train = load_clean_data([legacy.os.path.join(base, "train.pkl")], training=True, **common)
    val = load_clean_data([legacy.os.path.join(base, "val.pkl")], training=False, **common)
    imbalance = labeled_concept_imbalance(train.dataset) if config.get("weight_loss", False) else None
    return train, val, imbalance, (len(legacy.SELECTED_CONCEPTS), legacy.N_CLASSES,
                                   legacy.CONCEPT_GROUP_MAP.copy())
