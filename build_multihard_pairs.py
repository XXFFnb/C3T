import argparse
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from dataset_specs import load_dataset_config, load_dataset_spec


def parse_args():
    parser = argparse.ArgumentParser(description="Build multi-hard-negative target-base pairs for D-CGFS v7.")
    parser.add_argument("--dataset", default="CUB-200-2011", choices=["CUB-200-2011", "AwA2", "PBC", "7pt"])
    parser.add_argument("--pair-csv", default=None, help="Original target_base_pairs.csv.")
    parser.add_argument("--breakdown-csv", required=True, help="step4 target_prediction_breakdown.csv.")
    parser.add_argument("--breakdown-model", default="", help="Model name in breakdown CSV; empty uses last non-baseline model.")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--hard-negative-top-k", type=int, default=3)
    parser.add_argument("--disc-top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-attr-data-dir", default="class_attr_data_10")
    return parser.parse_args()


def format_concept_indices(indices):
    return ";".join(str(int(idx)) for idx in indices)


def format_float_values(values):
    return ";".join(f"{float(value):.6f}" for value in values)


def load_validation_loader(spec, class_attr_data_dir, seed):
    config = load_dataset_config(spec)
    if spec.name == "CUB-200-2011":
        config["dataset_config"]["class_attr_data_dir"] = class_attr_data_dir
    config["dataset_config"]["num_workers"] = 0
    _, val_dl, _, _, _ = spec.data_module.generate_data(
        config=config["dataset_config"],
        seed=seed,
        labeled_ratio=1.0,
    )
    return val_dl


def collect_concept_proto(spec, loader, max_batches=0):
    concept_sum = np.zeros((spec.n_classes, spec.n_concepts), dtype=np.float64)
    class_total = np.zeros(spec.n_classes, dtype=np.float64)

    for batch_idx, data_tuple in enumerate(tqdm(loader, desc="collect concept proto")):
        if max_batches and batch_idx >= max_batches:
            break
        labels = data_tuple[1].detach().cpu().numpy()
        concept_labels = data_tuple[2].detach().cpu().numpy()
        for label, concepts in zip(labels, concept_labels):
            label = int(label)
            class_total[label] += 1
            concept_sum[label] += concepts

    denom = np.maximum(class_total[:, None], 1.0)
    return concept_sum / denom


def select_discriminative_concepts(concept_proto, target_idx, negative_idx, top_k):
    concept_gap = concept_proto[target_idx] - concept_proto[negative_idx]
    positive_indices = np.where(concept_gap > 0)[0]
    if len(positive_indices) == 0:
        return np.array([], dtype=int), concept_gap
    selected_order = np.argsort(-concept_gap[positive_indices])[: min(top_k, len(positive_indices))]
    return positive_indices[selected_order], concept_gap


def choose_breakdown_model(breakdown_df, requested_model):
    if requested_model:
        return requested_model
    non_baseline = [
        str(model)
        for model in breakdown_df["model"].dropna().tolist()
        if str(model) != "SSCBM (Baseline)"
    ]
    if not non_baseline:
        raise ValueError("breakdown CSV 中没有非 baseline 模型行。")
    return non_baseline[-1]


def get_hard_negative_ids(breakdown_df, target_class_id, top_k):
    target_df = breakdown_df[breakdown_df["target_class_id"].astype(int) == int(target_class_id)].copy()
    if target_df.empty:
        return []
    target_df["is_correct_target"] = (
        target_df["is_correct_target"].astype(str).str.lower().isin(["true", "1"])
    )
    target_df = target_df[~target_df["is_correct_target"]].sort_values("pred_rank")

    hard_negative_ids = []
    for pred_class_id in target_df["pred_class_id"].tolist():
        pred_class_id = int(pred_class_id)
        if pred_class_id == int(target_class_id) or pred_class_id in hard_negative_ids:
            continue
        hard_negative_ids.append(pred_class_id)
        if len(hard_negative_ids) >= top_k:
            break
    return hard_negative_ids


def build_multihard_pairs(args):
    spec = load_dataset_spec(dataset=args.dataset)
    pair_csv = args.pair_csv or os.path.join(spec.aux_dir, "target_base_pairs.csv")
    pair_df = pd.read_csv(pair_csv)
    breakdown_df = pd.read_csv(args.breakdown_csv)
    selected_model = choose_breakdown_model(breakdown_df, args.breakdown_model)
    breakdown_df = breakdown_df[breakdown_df["model"] == selected_model].copy()
    if breakdown_df.empty:
        raise ValueError(f"breakdown CSV 中找不到模型: {selected_model}")

    loader = load_validation_loader(spec, args.class_attr_data_dir, args.seed)
    concept_proto = collect_concept_proto(spec, loader)

    rows = []
    for _, row in pair_df.iterrows():
        target_class_id = int(row["target_class_id"])
        target_idx = target_class_id - spec.class_id_base
        hard_negative_ids = get_hard_negative_ids(
            breakdown_df=breakdown_df,
            target_class_id=target_class_id,
            top_k=args.hard_negative_top_k,
        )
        if not hard_negative_ids:
            hard_negative_ids = [int(row["base_class_id"])]

        for hard_rank, negative_class_id in enumerate(hard_negative_ids, start=1):
            negative_idx = negative_class_id - spec.class_id_base
            disc_concepts, concept_gap = select_discriminative_concepts(
                concept_proto=concept_proto,
                target_idx=target_idx,
                negative_idx=negative_idx,
                top_k=args.disc_top_k,
            )
            if len(disc_concepts) == 0:
                continue

            new_row = row.copy()
            new_row["pair_id"] = len(rows)
            new_row["source_pair_id"] = row["pair_id"]
            new_row["hard_negative_rank"] = hard_rank
            new_row["hard_negative_source_model"] = selected_model
            new_row["base_class_id"] = negative_class_id
            new_row["base_class_name"] = spec.class_names[negative_idx]
            new_row["base_rank"] = hard_rank
            new_row["score"] = float("nan")
            new_row["score_conf"] = float("nan")
            new_row["score_visual"] = float("nan")
            new_row["score_concept"] = float("nan")
            new_row["discriminative_concepts"] = format_concept_indices(disc_concepts)
            new_row["discriminative_concept_gaps"] = format_float_values(concept_gap[disc_concepts])
            new_row["target_concept_proto"] = format_float_values(concept_proto[target_idx])
            new_row["base_concept_proto"] = format_float_values(concept_proto[negative_idx])
            new_row["disc_top_k"] = args.disc_top_k
            rows.append(new_row)

    if not rows:
        raise ValueError("未生成任何 multi-hard-negative pair。")

    output_df = pd.DataFrame(rows)
    output_dir = os.path.dirname(args.output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    output_df.to_csv(args.output_csv, index=False)
    print(f"已写入 multi-hard-negative pair CSV: {args.output_csv}")
    print(f"source_model={selected_model}, rows={len(output_df)}")
    return output_df


if __name__ == "__main__":
    build_multihard_pairs(parse_args())
