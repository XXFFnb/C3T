import argparse
import json
import os

import pandas as pd

from data.split_manifest import get_split_samples, sample_id_set
from dataset_specs import load_dataset_config, load_dataset_spec


def _load_mapping_ids(aux_dir):
    ids = set()
    paths = [
        os.path.join(aux_dir, "concept_region_mapping.csv"),
        os.path.join(aux_dir, "base_sample_regions.csv"),
    ]
    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing mapping file: {path}")
        df = pd.read_csv(path)
        if "sample_id" in df.columns:
            ids.update(df["sample_id"].dropna().astype(str).tolist())
        elif "img_path" in df.columns:
            ids.update(df["img_path"].dropna().astype(str).tolist())
        else:
            raise ValueError(f"{path} has neither sample_id nor img_path column.")
    return ids


def check_aux_dir(
        dataset,
        aux_dir,
        split="train",
        seed=42,
        class_attr_data_dir="class_attr_data_10",
        output_json=None,
):
    spec = load_dataset_spec(dataset=dataset, aux_dir=aux_dir)
    config = load_dataset_config(spec)
    root_dir = config["dataset_config"]["root_dir"]

    train_ids = sample_id_set(get_split_samples(
        dataset=dataset,
        root_dir=root_dir,
        split="train",
        seed=seed,
        class_attr_data_dir=class_attr_data_dir,
    ))
    val_ids = sample_id_set(get_split_samples(
        dataset=dataset,
        root_dir=root_dir,
        split="val",
        seed=seed,
        class_attr_data_dir=class_attr_data_dir,
    ))
    test_ids = sample_id_set(get_split_samples(
        dataset=dataset,
        root_dir=root_dir,
        split="test",
        seed=seed,
        class_attr_data_dir=class_attr_data_dir,
    ))
    source_ids = _load_mapping_ids(aux_dir)

    split_sets = {
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
    }
    if split not in split_sets:
        raise ValueError(f"Unsupported source split for leakage check: {split}")
    allowed_ids = split_sets[split]

    report = {
        "dataset": dataset,
        "aux_dir": aux_dir,
        "source_split": split,
        "seed": seed,
        "class_attr_data_dir": class_attr_data_dir if dataset == "CUB-200-2011" else None,
        "source_count": len(source_ids),
        "train_count": len(train_ids),
        "val_count": len(val_ids),
        "test_count": len(test_ids),
        "source_not_in_declared_split_count": len(source_ids - allowed_ids),
        "source_val_overlap_count": len(source_ids & val_ids),
        "source_test_overlap_count": len(source_ids & test_ids),
        "train_val_overlap_count": len(train_ids & val_ids),
        "train_test_overlap_count": len(train_ids & test_ids),
        "val_test_overlap_count": len(val_ids & test_ids),
    }
    report["passed"] = (
        report["source_not_in_declared_split_count"] == 0
        and report["source_val_overlap_count"] == 0
        and report["source_test_overlap_count"] == 0
        and report["train_val_overlap_count"] == 0
        and report["train_test_overlap_count"] == 0
        and report["val_test_overlap_count"] == 0
    )

    if output_json:
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    if not report["passed"]:
        raise SystemExit(
            "Split leakage check failed: "
            f"source_not_in_{split}={report['source_not_in_declared_split_count']}, "
            f"source_val_overlap={report['source_val_overlap_count']}, "
            f"source_test_overlap={report['source_test_overlap_count']}, "
            f"train_val_overlap={report['train_val_overlap_count']}, "
            f"train_test_overlap={report['train_test_overlap_count']}, "
            f"val_test_overlap={report['val_test_overlap_count']}"
        )
    return report


def parse_args():
    parser = argparse.ArgumentParser(description="Check D-CGFS synthesis source split leakage.")
    parser.add_argument("--dataset", default="CUB-200-2011", choices=["CUB-200-2011", "AwA2", "PBC", "7pt"])
    parser.add_argument("--aux-dir", default=None)
    parser.add_argument("--source-split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-attr-data-dir", default="class_attr_data_10")
    parser.add_argument("--output-json", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    spec = load_dataset_spec(dataset=args.dataset, aux_dir=args.aux_dir)
    output_json = args.output_json or os.path.join(spec.aux_dir, "split_leakage_report.json")
    report = check_aux_dir(
        dataset=args.dataset,
        aux_dir=spec.aux_dir,
        split=args.source_split,
        seed=args.seed,
        class_attr_data_dir=args.class_attr_data_dir,
        output_json=output_json,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
