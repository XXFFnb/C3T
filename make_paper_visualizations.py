import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def find_image(images_root: Path, filename: str) -> Path | None:
    matches = list(images_root.glob(f"*/*{filename}"))
    matches = [p for p in matches if not p.name.startswith("._")]
    return matches[0] if matches else None


def load_rgb(path: Path, size=(256, 256)) -> Image.Image:
    return Image.open(path).convert("RGB").resize(size)


def load_mask(path: Path, size=(256, 256)) -> Image.Image:
    return Image.open(path).convert("L").resize(size)


def overlay_mask(image: Image.Image, mask: Image.Image, color=(255, 48, 48), alpha=0.42) -> Image.Image:
    image_arr = np.asarray(image).astype(np.float32)
    mask_arr = np.asarray(mask).astype(np.float32) / 255.0
    color_arr = np.array(color, dtype=np.float32)
    overlay = image_arr * (1 - alpha * mask_arr[..., None]) + color_arr * (alpha * mask_arr[..., None])
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))


def load_image_index(cub_root: Path) -> dict[str, int]:
    index = {}
    image_file = cub_root / "images.txt"
    if not image_file.exists():
        return index
    for line in image_file.read_text().splitlines():
        if not line.strip():
            continue
        image_id, rel_path = line.split(maxsplit=1)
        index[Path(rel_path).name] = int(image_id)
    return index


def load_bboxes(cub_root: Path) -> dict[int, tuple[float, float, float, float]]:
    bboxes = {}
    bbox_file = cub_root / "bounding_boxes.txt"
    if not bbox_file.exists():
        return bboxes
    for line in bbox_file.read_text().splitlines():
        if not line.strip():
            continue
        image_id, x, y, w, h = line.split()
        bboxes[int(image_id)] = (float(x), float(y), float(w), float(h))
    return bboxes


def load_attribute_names(cub_root: Path) -> dict[int, str]:
    attr_file = cub_root / "attributes.txt"
    names = {}
    if not attr_file.exists():
        return names
    for line in attr_file.read_text().splitlines():
        if not line.strip():
            continue
        attr_id, name = line.split(maxsplit=1)
        names[int(attr_id) - 1] = name.replace("::", ": ").replace("_", " ")
    return names


def crop_box_for_image(
    image: Image.Image,
    image_name: str,
    image_index: dict[str, int],
    bboxes: dict[int, tuple[float, float, float, float]],
    pad_ratio: float = 0.18,
) -> tuple[int, int, int, int]:
    image_id = image_index.get(Path(image_name).name)
    if image_id is None or image_id not in bboxes:
        return (0, 0, image.width, image.height)
    x, y, w, h = bboxes[image_id]
    pad = max(w, h) * pad_ratio
    left = max(0, int(x - pad))
    top = max(0, int(y - pad))
    right = min(image.width, int(x + w + pad))
    bottom = min(image.height, int(y + h + pad))
    return (left, top, right, bottom)


def crop_image_and_mask(
    image_path: Path,
    mask_path: Path,
    image_index: dict[str, int],
    bboxes: dict[int, tuple[float, float, float, float]],
    size=(280, 280),
) -> tuple[Image.Image, Image.Image]:
    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L").resize(image.size)
    crop_box = crop_box_for_image(image, image_path.name, image_index, bboxes)
    return image.crop(crop_box).resize(size), mask.crop(crop_box).resize(size)


def format_concepts(concepts: str, attribute_names: dict[int, str], max_items: int = 5) -> str:
    concept_ids = [int(c) for c in str(concepts).replace(",", ";").split(";") if str(c).strip()]
    labels = [f"{cid}: {attribute_names.get(cid, 'concept')}" for cid in concept_ids]
    if len(labels) > max_items:
        labels = labels[:max_items] + [f"... +{len(concept_ids) - max_items} more"]
    return "\n".join(labels)


def get_row_by_basename(df: pd.DataFrame, pair_id: int, filename: str):
    rows = df[df["pair_id"].astype(int).eq(pair_id)].copy()
    rows = rows[rows["img_path"].map(lambda p: Path(str(p)).name == filename)]
    if rows.empty:
        return None
    return rows.iloc[0]


def pick_representative_synthetic(metadata: pd.DataFrame, pair_id: int):
    rows = metadata[metadata["pair_id"].astype(int).eq(pair_id)].copy()
    if rows.empty:
        return None
    rows["rank_score"] = rows["pair_quality_score"].astype(float)
    return rows.sort_values("rank_score", ascending=False).iloc[0]


def mask_bbox_focus(
    image_path: Path,
    mask_path: Path,
    image_index: dict[str, int],
    bboxes: dict[int, tuple[float, float, float, float]],
) -> float:
    if image_path is None or not image_path.exists() or not mask_path.exists():
        return 0.0
    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L").resize(image.size)
    mask_arr = np.asarray(mask).astype(np.float32) / 255.0
    total = float(mask_arr.sum())
    if total <= 1e-6:
        return 0.0
    left, top, right, bottom = crop_box_for_image(image, image_path.name, image_index, bboxes, pad_ratio=0.1)
    inside = float(mask_arr[top:bottom, left:right].sum())
    bbox_area = max(1, (bottom - top) * (right - left))
    inside_density = inside / bbox_area
    return 0.7 * (inside / total) + 0.3 * min(inside_density * 4.0, 1.0)


def pick_visual_synthetic(
    metadata: pd.DataFrame,
    pair_id: int,
    target_regions: pd.DataFrame,
    base_regions: pd.DataFrame,
    images_root: Path,
    aux_dir: Path,
    image_index: dict[str, int],
    bboxes: dict[int, tuple[float, float, float, float]],
):
    rows = metadata[metadata["pair_id"].astype(int).eq(pair_id)].copy()
    if rows.empty:
        return None

    rows["quality_rank"] = rows["pair_quality_score"].astype(float).rank(pct=True)
    rows["delta_rank"] = rows["concept_delta"].astype(float).rank(pct=True)
    candidates = rows.sort_values("pair_quality_score", ascending=False).head(80)

    scored = []
    for _, row in candidates.iterrows():
        target_region = get_row_by_basename(target_regions, pair_id, str(row["target_src"]))
        base_region = get_row_by_basename(base_regions, pair_id, str(row["base_src"]))
        target_path = find_image(images_root, str(row["target_src"]))
        base_path = find_image(images_root, str(row["base_src"]))
        if target_region is None or base_region is None or target_path is None or base_path is None:
            continue
        target_focus = mask_bbox_focus(
            target_path,
            aux_dir / str(target_region["mask_path"]),
            image_index,
            bboxes,
        )
        base_focus = mask_bbox_focus(
            base_path,
            aux_dir / str(base_region["mask_path"]),
            image_index,
            bboxes,
        )
        visual_score = (
            0.45 * target_focus
            + 0.35 * base_focus
            + 0.10 * float(row["quality_rank"])
            + 0.10 * float(row["delta_rank"])
        )
        scored.append((visual_score, row))

    if not scored:
        return pick_representative_synthetic(metadata, pair_id)
    return sorted(scored, key=lambda item: item[0], reverse=True)[0][1]


def make_pair_figure(
    pair,
    synth_row,
    target_region,
    base_region,
    images_root: Path,
    aux_dir: Path,
    gen_dir: Path,
    output_dir: Path,
):
    pair_id = int(pair["pair_id"])
    target_src = str(synth_row["target_src"])
    base_src = str(synth_row["base_src"])
    target_path = find_image(images_root, target_src)
    base_path = find_image(images_root, base_src)
    synth_path = gen_dir / str(synth_row["img_path"])

    if target_path is None or base_path is None or not synth_path.exists():
        return None

    target_img = load_rgb(target_path)
    base_img = load_rgb(base_path)
    synth_img = load_rgb(synth_path)
    target_mask = load_mask(aux_dir / str(target_region["mask_path"]))
    base_mask = load_mask(aux_dir / str(base_region["mask_path"]))

    target_overlay = overlay_mask(target_img, target_mask)
    base_overlay = overlay_mask(base_img, base_mask, color=(64, 128, 255))

    fig, axes = plt.subplots(2, 3, figsize=(12, 8), dpi=180)
    panels = [
        (target_img, f"Target image\nclass {pair['target_class_id']}: {pair['target_class_name']}"),
        (target_overlay, "Target discriminative mask"),
        (base_img, f"Base image\nclass {pair['base_class_id']}: {pair['base_class_name']}"),
        (base_overlay, "Base mask / removed region"),
        (synth_img, "Synthesized feature visualization"),
        (None, "Pair evidence"),
    ]
    for ax, (image, title) in zip(axes.ravel(), panels):
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        if image is not None:
            ax.imshow(image)

    info = (
        f"pair_id: {pair_id}\n"
        f"target -> base: {pair['target_class_id']} -> {pair['base_class_id']}\n"
        f"disc concepts: {pair['discriminative_concepts']}\n"
        f"target_prob: {float(synth_row['target_prob']):.3e}\n"
        f"base_prob: {float(synth_row['base_prob']):.3e}\n"
        f"concept_delta: {float(synth_row['concept_delta']):+.4f}\n"
        f"quality_score: {float(synth_row['pair_quality_score']):+.4f}\n"
        f"target src: {target_src}\n"
        f"base src: {base_src}"
    )
    axes.ravel()[-1].text(0.02, 0.98, info, va="top", ha="left", fontsize=9, family="monospace")
    fig.tight_layout()

    out_path = output_dir / f"cub_pair{pair_id}_evidence_chain.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_compact_pair_figure(
    pair,
    synth_row,
    target_region,
    base_region,
    images_root: Path,
    aux_dir: Path,
    output_dir: Path,
    image_index: dict[str, int],
    bboxes: dict[int, tuple[float, float, float, float]],
    attribute_names: dict[int, str],
):
    pair_id = int(pair["pair_id"])
    target_src = str(synth_row["target_src"])
    base_src = str(synth_row["base_src"])
    target_path = find_image(images_root, target_src)
    base_path = find_image(images_root, base_src)
    if target_path is None or base_path is None:
        return None

    target_crop, target_mask = crop_image_and_mask(
        target_path,
        aux_dir / str(target_region["mask_path"]),
        image_index,
        bboxes,
    )
    base_crop, base_mask = crop_image_and_mask(
        base_path,
        aux_dir / str(base_region["mask_path"]),
        image_index,
        bboxes,
    )
    target_overlay = overlay_mask(target_crop, target_mask, color=(220, 54, 60), alpha=0.35)
    base_overlay = overlay_mask(base_crop, base_mask, color=(45, 105, 210), alpha=0.35)

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(11.5, 6.8),
        dpi=200,
        gridspec_kw={"width_ratios": [1, 1, 1.15], "height_ratios": [1, 1]},
    )
    image_panels = [
        (target_crop, f"Target crop\n{pair['target_class_name']}"),
        (target_overlay, "Target discriminative region"),
        (base_crop, f"Base crop\n{pair['base_class_name']}"),
        (base_overlay, "Base region used for gating"),
    ]
    for ax, (image, title) in zip([axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]], image_panels):
        ax.imshow(image)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    concepts = format_concepts(pair["discriminative_concepts"], attribute_names)
    evidence_text = (
        f"Pair {pair_id}: {pair['target_class_id']} -> {pair['base_class_id']}\n"
        f"Discriminative concepts\n{concepts}\n\n"
        f"Kept sample score\n"
        f"target prob: {float(synth_row['target_prob']):.2e}\n"
        f"base prob:   {float(synth_row['base_prob']):.2e}\n"
        f"concept delta: {float(synth_row['concept_delta']):+.3f}\n"
        f"quality score: {float(synth_row['pair_quality_score']):+.3f}"
    )
    axes[0, 2].text(0.02, 0.98, evidence_text, va="top", ha="left", fontsize=8.4)
    axes[0, 2].axis("off")

    metric_names = ["target_prob", "base_prob", "concept_delta"]
    values = [
        float(synth_row["target_prob"]),
        float(synth_row["base_prob"]),
        float(synth_row["concept_delta"]),
    ]
    plot_values = [np.log10(max(values[0], 1e-12)), np.log10(max(values[1], 1e-12)), values[2]]
    colors = ["#d9363e", "#2d69d2", "#34823f"]
    axes[1, 2].bar(metric_names, plot_values, color=colors, alpha=0.85)
    axes[1, 2].axhline(0, color="#333333", linewidth=0.7)
    axes[1, 2].set_title("Selection evidence", fontsize=9)
    axes[1, 2].set_ylabel("log10 prob / delta", fontsize=8)
    axes[1, 2].tick_params(axis="x", labelrotation=18, labelsize=8)
    axes[1, 2].tick_params(axis="y", labelsize=8)
    axes[1, 2].spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "D-CGFS pair evidence: concept-guided feature synthesis uses feature-space samples, not image generation",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path = output_dir / f"cub_pair{pair_id}_evidence_compact.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_quality_distribution(metadata: pd.DataFrame, candidates: pd.DataFrame, output_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=180)

    axes[0].hist(
        np.log10(candidates["target_prob"].astype(float).clip(lower=1e-30)),
        bins=50,
        alpha=0.55,
        label="all candidates",
    )
    axes[0].hist(
        np.log10(metadata["target_prob"].astype(float).clip(lower=1e-30)),
        bins=50,
        alpha=0.75,
        label="kept pair-topk",
    )
    axes[0].set_title("Target probability")
    axes[0].set_xlabel("log10 target probability")
    axes[0].set_ylabel("count")
    axes[0].legend(fontsize=8)

    axes[1].hist(candidates["concept_delta"].astype(float), bins=50, alpha=0.55, label="all candidates")
    axes[1].hist(metadata["concept_delta"].astype(float), bins=50, alpha=0.75, label="kept pair-topk")
    axes[1].set_title("Concept similarity delta")
    axes[1].set_xlabel("sim(target proto) - sim(base proto)")
    axes[1].legend(fontsize=8)

    pair_summary = metadata.groupby("pair_id").agg(
        concept_delta_mean=("concept_delta", "mean"),
        target_prob_median=("target_prob", "median"),
        pair_quality_score_mean=("pair_quality_score", "mean"),
    )
    x = np.arange(len(pair_summary))
    axes[2].bar(x, pair_summary["concept_delta_mean"].values)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([str(int(i)) for i in pair_summary.index])
    axes[2].set_title("Kept samples by pair")
    axes[2].set_xlabel("pair_id")
    axes[2].set_ylabel("mean concept_delta")

    fig.tight_layout()
    out_path = output_dir / "cub_synthetic_quality_distribution.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    pair_summary.to_csv(output_dir / "cub_visual_quality_summary.csv")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Create paper-ready D-CGFS visualization figures.")
    parser.add_argument("--images-root", default="data/CUB_200_2011/images")
    parser.add_argument("--aux-dir", default="data/D-CGFS_Auxiliary")
    parser.add_argument("--gen-dir", default="generated_data/problem6_target_score_w015")
    parser.add_argument("--output-dir", default="paper_figures")
    parser.add_argument("--max-pairs", type=int, default=5)
    args = parser.parse_args()

    images_root = Path(args.images_root)
    cub_root = images_root.parent
    aux_dir = Path(args.aux_dir)
    gen_dir = Path(args.gen_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_csv(aux_dir / "target_base_pairs.csv")
    target_regions = pd.read_csv(aux_dir / "concept_region_mapping.csv")
    base_regions = pd.read_csv(aux_dir / "base_sample_regions.csv")
    metadata = pd.read_csv(gen_dir / "synthesized_metadata.csv")
    candidates = pd.read_csv(gen_dir / "candidate_filter_diagnostics.csv")
    image_index = load_image_index(cub_root)
    bboxes = load_bboxes(cub_root)
    attribute_names = load_attribute_names(cub_root)

    records = []
    for _, pair in pairs.head(args.max_pairs).iterrows():
        pair_id = int(pair["pair_id"])
        synth_row = pick_visual_synthetic(
            metadata=metadata,
            pair_id=pair_id,
            target_regions=target_regions,
            base_regions=base_regions,
            images_root=images_root,
            aux_dir=aux_dir,
            image_index=image_index,
            bboxes=bboxes,
        )
        if synth_row is None:
            continue
        target_region = get_row_by_basename(target_regions, pair_id, str(synth_row["target_src"]))
        base_region = get_row_by_basename(base_regions, pair_id, str(synth_row["base_src"]))
        if target_region is None or base_region is None:
            continue
        out_path = make_pair_figure(
            pair=pair,
            synth_row=synth_row,
            target_region=target_region,
            base_region=base_region,
            images_root=images_root,
            aux_dir=aux_dir,
            gen_dir=gen_dir,
            output_dir=output_dir,
        )
        compact_path = make_compact_pair_figure(
            pair=pair,
            synth_row=synth_row,
            target_region=target_region,
            base_region=base_region,
            images_root=images_root,
            aux_dir=aux_dir,
            output_dir=output_dir,
            image_index=image_index,
            bboxes=bboxes,
            attribute_names=attribute_names,
        )
        if out_path:
            records.append(
                {
                    "pair_id": pair_id,
                    "target_class": pair["target_class_name"],
                    "base_class": pair["base_class_name"],
                    "discriminative_concepts": pair["discriminative_concepts"],
                    "figure_path": str(out_path),
                    "compact_figure_path": str(compact_path) if compact_path else "",
                    "target_src": synth_row["target_src"],
                    "base_src": synth_row["base_src"],
                    "synthetic_image": synth_row["img_path"],
                    "target_prob": synth_row["target_prob"],
                    "base_prob": synth_row["base_prob"],
                    "concept_delta": synth_row["concept_delta"],
                    "pair_quality_score": synth_row["pair_quality_score"],
                }
            )

    quality_path = make_quality_distribution(metadata, candidates, output_dir)
    pd.DataFrame(records).to_csv(output_dir / "cub_pair_visualization_index.csv", index=False)
    print(f"Saved {len(records)} pair evidence figures to {output_dir}")
    print(f"Saved quality distribution figure to {quality_path}")


if __name__ == "__main__":
    main()
