from torchvision import transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SSCBM_MEAN = [0.5, 0.5, 0.5]
SSCBM_STD = [2, 2, 2]


def build_model_transform(
        dataset,
        split="eval",
        protocol_mode="legacy",
        resol=299,
        deterministic=True,
):
    """Build image transforms for D-CGFS protocol steps.

    legacy mode preserves the AAAI-27 Step1/Step2 ImageNet-normalized path.
    protocol_fixed mode matches the current SSCBM data loaders for deterministic
    evaluation/synthesis use.
    """
    if protocol_mode == "legacy":
        return transforms.Compose([
            transforms.Resize((resol, resol)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    if protocol_mode != "protocol_fixed":
        raise ValueError(f"Unknown protocol_mode: {protocol_mode}")

    if dataset == "AwA2":
        return transforms.Compose([
            transforms.Resize((resol, resol)),
            transforms.ToTensor(),
        ])

    if deterministic or split != "train":
        return transforms.Compose([
            transforms.CenterCrop(resol),
            transforms.ToTensor(),
            transforms.Normalize(mean=SSCBM_MEAN, std=SSCBM_STD),
        ])

    return transforms.Compose([
        transforms.ColorJitter(brightness=32 / 255, saturation=(0.5, 1.5)),
        transforms.RandomResizedCrop(resol),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=SSCBM_MEAN, std=SSCBM_STD),
    ])


def describe_transform(dataset, split="eval", protocol_mode="legacy", resol=299, deterministic=True):
    """Return a compact serializable transform description for metadata logs."""
    if protocol_mode == "legacy":
        return {
            "protocol_mode": protocol_mode,
            "resize": [resol, resol],
            "normalize_mean": IMAGENET_MEAN,
            "normalize_std": IMAGENET_STD,
        }
    if dataset == "AwA2":
        return {
            "protocol_mode": protocol_mode,
            "dataset": dataset,
            "resize": [resol, resol],
            "normalize_mean": None,
            "normalize_std": None,
        }
    return {
        "protocol_mode": protocol_mode,
        "dataset": dataset,
        "split": split,
        "deterministic": deterministic,
        "crop": "CenterCrop" if deterministic or split != "train" else "RandomResizedCrop",
        "resolution": resol,
        "normalize_mean": SSCBM_MEAN,
        "normalize_std": SSCBM_STD,
    }
