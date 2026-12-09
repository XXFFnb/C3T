# ==========================================================================================
# SSCBM + D-CGFS 研究项目 - 步骤 3: 混合数据平衡微调
#
# 核心目标：
# 利用步骤 2 生成的合成数据，对预训练的 SSCBM 模型进行平衡微调 (Fine-tuning)，
# 以增强模型对少数类的识别能力。
#
# 工作流程：
# 1. 加载在步骤 2 中生成的合成特征数据集。
# 2. 同时加载原始的训练数据集。
# 3. 采用“混合训练 (Hybrid Training)”策略：在每个训练批次中，一部分数据来自原始
#    数据集（通过完整的模型骨干网），另一部分数据来自合成数据集（直接输入特征）。
# 4. 冻结 SSCBM 模型的特征提取器 (Backbone)，只对后续的分类层和概念层进行训练。
#    - 目的：保留模型强大的通用特征提取能力，避免其在微调过程中被破坏，同时
#      加快训练速度，降低过拟合风险。
# 5. 计算来自原始数据和合成数据的损失，并将它们加权合并，共同用于模型优化。
#    - 目的：确保模型在学习新知识（识别合成样本）的同时，不会忘记旧知识（识别
#      原始样本），达到“温故知新”的效果。
#    - 对合成样本，使用问题三和问题五方案：
#      L_syn = L_task(y_syn, y_target) + lambda_c * L_concept(c_syn, c_target^D)
#      其中概念损失只在判别概念集合 D 上计算。
#      同时加入原型约束 L_proto = ||c_syn - p_target||_2，使合成样本概念预测接近目标类概念原型。
# 6. 按问题八补强论文级损失：
#    - teacher-student consistency：防止微调后模型遗忘原始 SSCBM 的稳定决策。
#    - distribution regularization：约束合成 batch 的预测分布接近目标标签分布，避免合成监督坍缩。
# 7. 训练完成后，保存微调后的新模型权重，供最终评估使用。
#
# 作者：[肖凡]
# 日期：[2026年4月20日]
# ==========================================================================================

import torch
import os
import argparse
import json
from itertools import cycle
import pandas as pd
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from dataset_specs import build_sscbm, load_dataset_config, load_dataset_spec
from data.transforms import build_model_transform
from dcgfs_config import (
    BASE_PRESERVATION_WEIGHT,
    METHOD_ACRONYM,
    SYN_CONCEPT_LOSS_WEIGHT,
    SYN_PROTO_LOSS_WEIGHT,
    TEACHER_CONSISTENCY_WEIGHT,
    DISTRIBUTION_REG_WEIGHT,
    TEACHER_TEMPERATURE,
    normalize_method_name,
)
from models.dcgfs_modules import (
    ConceptGatedFuser,
    ConceptLocator,
    differentiable_synthetic_forward,
)
from models.dcgfs_concept_repair import (
    concept_repair_losses,
    differentiable_concept_repair_forward,
)
from models.dcgfs_selective_repair import native_concept_forward, selective_repair_forward, selective_repair_losses

# --- 1. 全局配置 ---
# 步骤 2 生成的合成数据目录
GEN_DATA_DIR = "generated_data"
# 预训练 SSCBM 模型权重路径
CHECKPOINT_PATH = "checkpoints/CUB-200-2011_22-56/SemiSupervisedConceptEmbeddingModel.pt"
# 运行设备
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PAIR_CSV_PATH = "data/D-CGFS_Auxiliary/target_base_pairs.csv"
N_CLASSES = 200
CLASS_ID_OFFSET = 1
SYNTHESIS_MASK_RES = (10, 10)


def parse_args():
    """
    解析问题六实验所需的训练阶段参数。

    method 用于强 baseline 对比：
        - dcgfs: 完整 D-CGFS，使用原始数据 + 合成数据混合训练。
          历史别名 cgens 仍可识别，但内部会自动映射为 dcgfs。
        - sscbm_finetune: 只用原始数据微调，作为公平的 fine-tuning baseline。
        - oversampling: 对训练集按类别重采样，作为经典不平衡学习 baseline。
        - reweighting/class_balanced_loss: 对分类损失加类别权重。
        - feature_mixup: 在 SSCBM 的空间特征和概念上下文上做 mixup。

    disable_* 参数用于 D-CGFS 的训练损失消融：
        - disable_syn_concept_loss: 去掉判别概念一致性损失。
        - disable_syn_proto_loss: 去掉目标类概念原型约束。
        - disable_teacher_consistency: 去掉 teacher-student consistency。
        - disable_distribution_reg: 去掉合成预测分布正则。

    base preservation 参数用于 pair_topk_filter 后续补强：
        - enable_base_preservation: 对自动基座类原始样本加额外 teacher 约束。
        - base_preservation_weight: 该约束的权重。

    synthetic_loss_weight 用于诊断当前 D-CGFS target accuracy 低于 strong baseline 的原因：
        - 默认仍为 0.5，保持当前论文主配置不变。
        - 若调高该权重，模型会更重视合成样本的目标类任务损失和概念约束，
          用于验证“合成样本对目标类分类边界推动不足”这一假设。

    enable_class_balanced_task_loss 用于把 strong baseline 中有效的类别重加权思想
    融合进 D-CGFS，而不是只作为外部对照。它会同时影响原始样本任务损失和合成样本
    任务损失，是当前最值得验证的 target accuracy 补强方向。

    enable-target-class-weighted-loss 是比 class-balanced 更贴合 D-CGFS 的补强：
    它只给 find_weak_classes.py 自动选出的目标类加权，而不抬高所有少样本类别。
    这样可以验证“目标类边界推动不足”是否能被定向任务损失缓解，同时避免普通
    class-balanced loss 把优化目标带偏到全局少数类重加权。

    synthetic_task_concept_source 控制合成样本任务 logits 使用哪一组概念概率：
        - base: 复现旧实现，使用基座样本原始概念概率。
        - predicted: 使用合成特征预测出的概念概率。
        - target_proto: 使用目标类概念原型，直接强化目标语义。
        - target_disc_mix: 只在判别概念上使用目标原型，其余保留基座概念概率。
        - predicted_disc_mix: 只在判别概念上使用合成特征预测概念，其余保留基座概念概率。

    allow_synthetic_task_concept_grad 只用于诊断 predicted / predicted_disc_mix 路径：
        - 默认关闭，保持旧实验中任务分支不反传到合成概念预测的行为。
        - 开启后，合成样本任务损失可以通过预测概念路径推动概念层和任务层，
          用于验证当前实现是否因为 detach 过强而削弱了目标类边界学习。

    enable_synthetic_hard_negative_loss 用于 v6 诊断：
        - 从 step4 的 target_prediction_breakdown.csv 读取每个目标类最常错到的相似负类。
        - 对合成样本施加 margin loss，显式要求 target logit 高于这些 hard negatives。
        - 它只作用于合成样本，不改变原始样本监督。
    """
    parser = argparse.ArgumentParser(description=f"SSCBM + {METHOD_ACRONYM} 平衡训练和顶会级实验")
    parser.add_argument("--dataset", default="CUB-200-2011", choices=["CUB-200-2011", "AwA2", "PBC", "7pt"])
    parser.add_argument("--checkpoint", default=None, help="Baseline SSCBM checkpoint；不填使用数据集默认路径。")
    parser.add_argument("--pair-csv", default=None, help="target_base_pairs.csv 路径；不填使用数据集默认路径。")
    parser.add_argument("--seed", type=int, default=42, help="随机种子；控制训练数据划分、采样和 mixup。")
    parser.add_argument("--protocol-mode", default="legacy", choices=["legacy", "protocol_fixed"])
    parser.add_argument("--method", default="dcgfs", choices=[
        "dcgfs",
        "cgens",
        "sscbm_finetune",
        "oversampling",
        "reweighting",
        "inverse_freq_reweighting",
        "class_balanced_loss",
        "class_balanced_effective_num",
        "feature_mixup",
    ])
    parser.add_argument("--gen-data-dir", default=GEN_DATA_DIR)
    parser.add_argument("--metadata-name", default="synthesized_metadata.csv")
    parser.add_argument("--output-checkpoint", default="checkpoints/best_sscbm_dcgfs_hybrid.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--diagnostic-save-epochs", nargs="*", type=int, default=[],
        help="仅留存指定 epoch 的 state_dict 供诊断；不改变训练、损失或优化预算。",
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=0,
        help="仅用于快速冒烟测试；>0 时每个 epoch 最多训练指定 batch 数，正式实验保持 0。",
    )
    parser.add_argument("--batch-size-syn", type=int, default=16)
    parser.add_argument(
        "--synthetic-path",
        choices=["detached", "on_the_fly", "concept_repair", "selective_repair"],
        default="detached",
        help="detached 复现 legacy 特征载荷；on_the_fly 通过当前 student model 重建 synthetic forward。",
    )
    parser.add_argument(
        "--fusion-mode",
        choices=["old_spatial", "aligned_pool", "none"],
        default="old_spatial",
        help="on_the_fly synthetic forward 使用的特征融合方式。",
    )
    parser.add_argument("--concept-repair-version", choices=["b0", "b1", "b2", "b3"], default="b0")
    parser.add_argument("--concept-transport-alpha", type=float, default=0.725)
    parser.add_argument("--repair-loss-weight", type=float, default=SYN_CONCEPT_LOSS_WEIGHT)
    parser.add_argument("--non-d-preservation-weight", type=float, default=SYN_PROTO_LOSS_WEIGHT)
    parser.add_argument("--pair-repair-weight", type=float, default=0.1)
    parser.add_argument("--pair-repair-margin", type=float, default=1.0)
    parser.add_argument("--selective-repair-version", choices=["none", "c0", "c1", "c2", "c3"], default="none")
    parser.add_argument("--non-d-teacher-weight", type=float, default=0.0)
    parser.add_argument("--train-source-only", action="store_true")
    parser.add_argument("--labeled-ratio", type=float, default=0.1)
    parser.add_argument("--class-attr-data-dir", default="class_attr_data_10")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--disable-syn-concept-loss", action="store_true")
    parser.add_argument("--disable-syn-proto-loss", action="store_true")
    parser.add_argument("--disable-teacher-consistency", action="store_true")
    parser.add_argument("--disable-distribution-reg", action="store_true")
    parser.add_argument("--teacher-consistency-weight", type=float, default=TEACHER_CONSISTENCY_WEIGHT)
    parser.add_argument("--distribution-reg-weight", type=float, default=DISTRIBUTION_REG_WEIGHT)
    parser.add_argument("--teacher-temperature", type=float, default=TEACHER_TEMPERATURE)
    parser.add_argument(
        "--enable-base-preservation",
        action="store_true",
        help="对 target-base pair 中的基座类原始样本施加额外 teacher 约束，缓解 base accuracy 下降。",
    )
    parser.add_argument("--base-preservation-weight", type=float, default=BASE_PRESERVATION_WEIGHT)
    parser.add_argument(
        "--synthetic-loss-weight",
        type=float,
        default=0.5,
        help="D-CGFS 中合成样本总损失 loss_s 的权重；默认 0.5 保持当前主实验配置。",
    )
    parser.add_argument(
        "--enable-class-balanced-task-loss",
        action="store_true",
        help="在 D-CGFS 中启用类别均衡任务损失，用于吸收 reweighting/class-balanced baseline 的有效成分。",
    )
    parser.add_argument(
        "--class-weight-mode",
        default="auto",
        choices=["auto", "inverse_freq", "effective_num"],
        help="protocol_fixed 下分开 inverse-frequency 与 effective-number；legacy 默认保持 inverse-frequency。",
    )
    parser.add_argument("--class-balanced-beta", type=float, default=0.9999)
    parser.add_argument(
        "--enable-target-class-weighted-loss",
        action="store_true",
        help="只对自动选择的目标弱势类加任务损失权重，避免退化成普通全局 class-balanced loss。",
    )
    parser.add_argument(
        "--target-class-loss-weight",
        type=float,
        default=2.0,
        help="启用 target-class weighted loss 时，自动目标类的任务损失权重。",
    )
    parser.add_argument(
        "--synthetic-task-concept-source",
        choices=["base", "predicted", "target_proto", "target_disc_mix", "predicted_disc_mix"],
        default="base",
        help="合成样本任务 logits 的概念概率来源；默认 base 复现旧实现。",
    )
    parser.add_argument(
        "--synthetic-disc-mix-weight",
        type=float,
        default=1.0,
        help=(
            "判别概念任务概率的软注入权重，仅作用于 target_disc_mix/predicted_disc_mix。"
            "1.0 表示完全使用目标/合成判别概念，0.0 退化为基座概念概率。"
        ),
    )
    parser.add_argument(
        "--allow-synthetic-task-concept-grad",
        action="store_true",
        help="允许 predicted/predicted_disc_mix 的合成任务损失反传到合成概念预测路径；默认关闭以复现旧实现。",
    )
    parser.add_argument(
        "--enable-synthetic-hard-negative-loss",
        action="store_true",
        help="启用合成样本 hard-negative margin loss，用于压低 selected target 的常见错分类。",
    )
    parser.add_argument(
        "--hard-negative-breakdown-csv",
        default="",
        help="step4 生成的 target_prediction_breakdown.csv；用于读取每个目标类的 hard negatives。",
    )
    parser.add_argument(
        "--hard-negative-breakdown-model",
        default="",
        help="breakdown CSV 中用于抽取错分类的模型名；为空时使用最后一个非 SSCBM baseline 模型。",
    )
    parser.add_argument("--hard-negative-top-k", type=int, default=3)
    parser.add_argument("--hard-negative-margin", type=float, default=0.5)
    parser.add_argument("--hard-negative-loss-weight", type=float, default=0.5)
    parser.add_argument("--mixup-alpha", type=float, default=0.4)
    return parser.parse_args()


class SyntheticFeatureDataset(Dataset):
    """
    自定义数据集，专门用于加载步骤 2 生成的 .pt 特征文件。
    它直接加载特征，跳过了图像预处理和模型骨干网的计算，效率更高。
    """
    def __init__(
            self,
            metadata_csv,
            gen_data_dir=GEN_DATA_DIR,
            synthetic_path="detached",
            protocol_mode="protocol_fixed",
    ):
        self.metadata = pd.read_csv(metadata_csv)
        self.gen_data_dir = gen_data_dir
        self.synthetic_path = synthetic_path
        self.protocol_mode = protocol_mode
        self.transform = None
        if synthetic_path in {"on_the_fly", "concept_repair", "selective_repair"}:
            self.transform = build_model_transform(
                "CUB-200-2011",
                split="eval",
                protocol_mode=protocol_mode,
                deterministic=True,
            )

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        data = torch.load(
            os.path.join(self.gen_data_dir, self.metadata.iloc[idx]['feat_path']),
            map_location="cpu",
        )
        if self.synthetic_path == "detached":
            return (
                data['feature'],
                data['label'],
                data['concepts'],
                data['concept_mask'],
                data['pos_embedding'],
                data['neg_embedding'],
                data['concept_probs_base'],
                data['target_concept_proto'],
            )

        if self.synthetic_path in {"concept_repair", "selective_repair"}:
            base_image = self.transform(Image.open(data["base_src_path"]).convert("RGB"))
            result = (
                base_image,
                data["label"],
                data["target_concept_proto"],
                data["concept_mask"],
                torch.tensor(int(data["base_class"]) - CLASS_ID_OFFSET, dtype=torch.long),
            )
            return (*result, data["concept_strengths"]) if self.synthetic_path == "selective_repair" else result

        required_keys = {
            "target_src_path",
            "base_src_path",
            "target_mask_path",
            "base_mask_path",
            "base_concept_proto",
        }
        missing = sorted(required_keys - set(data))
        if missing:
            raise ValueError(
                f"on_the_fly payload 缺少字段 {missing}。请使用 --synthetic-path on_the_fly 重新运行 step2。"
            )

        target_image = self.transform(Image.open(data["target_src_path"]).convert("RGB"))
        base_image = self.transform(Image.open(data["base_src_path"]).convert("RGB"))
        target_mask = Image.open(data["target_mask_path"]).convert("L").resize(SYNTHESIS_MASK_RES)
        base_mask = Image.open(data["base_mask_path"]).convert("L").resize(SYNTHESIS_MASK_RES)
        target_mask = torch.from_numpy(np.asarray(target_mask, dtype=np.float32) / 255.0).unsqueeze(0)
        base_mask = torch.from_numpy(np.asarray(base_mask, dtype=np.float32) / 255.0).unsqueeze(0)
        return (
            target_image,
            target_mask,
            base_image,
            base_mask,
            data['label'],
            data['concepts'],
            data['concept_mask'],
            data['target_concept_proto'],
            data['base_concept_proto'],
        )


def extract_class_labels_from_dataset(dataset):
    """
    从项目内不同数据集实现中提取训练标签。

    CUB 使用 list[dict] + class_label，AwA2 包装在 dataset.ds.labels，
    PBC 使用 DataFrame + label/label_map，7pt 使用 DataFrame + diagnosis/diagnosis_groups。
    """
    labels = None
    if hasattr(dataset, "data") and isinstance(dataset.data, pd.DataFrame):
        if "label" in dataset.data.columns and hasattr(dataset, "label_map"):
            labels = [int(dataset.label_map[label]) for label in dataset.data["label"].tolist()]
        elif "diagnosis" in dataset.data.columns and hasattr(dataset, "diagnosis_groups"):
            labels = [int(dataset.diagnosis_groups[label]) for label in dataset.data["diagnosis"].tolist()]
    elif hasattr(dataset, "data") and len(dataset.data) > 0 and isinstance(dataset.data[0], dict):
        labels = [int(item["class_label"]) for item in dataset.data]
    elif hasattr(dataset, "ds") and hasattr(dataset.ds, "labels"):
        labels = [int(label) for label in dataset.ds.labels]

    if labels is None:
        raise ValueError("当前数据集不支持类别重加权：无法读取训练标签。")
    if getattr(dataset, "label_transform", None):
        labels = [int(dataset.label_transform(label)) for label in labels]
    return labels


def get_class_weights_from_dataset(dataset, n_classes=None):
    """
    根据原始训练集类别频次构造类别权重。

    少数类样本越少，权重越大；权重最后归一到均值约为 1，避免整体 loss 尺度剧烈变化。
    这对应问题六中的 reweighting / class-balanced loss baseline。
    """
    n_classes = n_classes or N_CLASSES
    labels = extract_class_labels_from_dataset(dataset)
    counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def get_effective_number_class_weights_from_dataset(dataset, beta=0.9999, n_classes=None):
    """
    Cui et al. effective-number class-balanced weights.

    w_c proportional to (1 - beta) / (1 - beta ** n_c), normalized to mean 1.
    Empty classes use count 1 to avoid infinite weights in smoke/partial splits.
    """
    n_classes = n_classes or N_CLASSES
    labels = extract_class_labels_from_dataset(dataset)
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    safe_counts = np.maximum(counts, 1.0)
    beta = float(beta)
    weights = (1.0 - beta) / (1.0 - np.power(beta, safe_counts))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def resolve_class_weight_mode(args):
    if args.class_weight_mode != "auto":
        return args.class_weight_mode
    if args.protocol_mode == "legacy":
        return "inverse_freq"
    if args.method in {"reweighting", "inverse_freq_reweighting"}:
        return "inverse_freq"
    if args.method in {"class_balanced_loss", "class_balanced_effective_num"}:
        return "effective_num"
    if args.method == "dcgfs" and args.enable_class_balanced_task_loss:
        return "effective_num"
    return "inverse_freq"


def build_oversampling_loader(train_loader):
    """
    构造类别均衡重采样 DataLoader。

    oversampling baseline 不改变模型和损失，只改变原始训练样本出现频率，
    用来证明 D-CGFS 的提升不是普通重复采样就能替代的。
    """
    dataset = train_loader.dataset
    labels = extract_class_labels_from_dataset(dataset)
    counts = np.bincount(labels, minlength=N_CLASSES).astype(np.float32)
    sample_weights = [1.0 / max(counts[label], 1.0) for label in labels]
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )
    return DataLoader(
        dataset,
        batch_size=train_loader.batch_size,
        sampler=sampler,
        drop_last=True,
        num_workers=train_loader.num_workers,
    )


def soft_cross_entropy(logits, soft_targets):
    """支持 mixup 软标签的交叉熵。"""
    log_probs = torch.nn.functional.log_softmax(logits, dim=1)
    return -(soft_targets * log_probs).sum(dim=1).mean()


def load_base_labels_from_pairs(pair_csv_path=PAIR_CSV_PATH):
    """
    读取自动 target-base pair 中的基座类标签。

    CUB 的 pair 文件使用 1-based 类别 id，AwA2 使用 0-based 类别 id；
    CLASS_ID_OFFSET 会把它们统一转换成模型训练标签。base preservation 只作用于这些
    基座类的原始训练样本，避免目标类增强把基座类决策边界整体推坏。
    """
    if not os.path.exists(pair_csv_path):
        raise FileNotFoundError(f"未找到 {pair_csv_path}，无法启用 base preservation。")
    pair_df = pd.read_csv(pair_csv_path)
    if "base_class_id" not in pair_df.columns:
        raise ValueError(f"{pair_csv_path} 缺少 base_class_id 列，无法启用 base preservation。")
    base_labels = sorted({int(class_id) - CLASS_ID_OFFSET for class_id in pair_df["base_class_id"].dropna().tolist()})
    if not base_labels:
        raise ValueError(f"{pair_csv_path} 中没有可用基座类，无法启用 base preservation。")
    return torch.tensor(base_labels, dtype=torch.long, device=DEVICE)


def load_target_labels_from_pairs(pair_csv_path=PAIR_CSV_PATH):
    """
    读取自动 target-base pair 中的目标类标签。

    与 base preservation 一样，该函数会根据当前数据集的 CLASS_ID_OFFSET 把
    pair 文件中的类别 id 转成训练标签。它服务于 target-class weighted loss：
    只给这些自动识别出的弱势目标类加权，保持 D-CGFS 的优化目标聚焦。
    """
    if not os.path.exists(pair_csv_path):
        raise FileNotFoundError(f"未找到 {pair_csv_path}，无法启用 target-class weighted loss。")
    pair_df = pd.read_csv(pair_csv_path)
    if "target_class_id" not in pair_df.columns:
        raise ValueError(f"{pair_csv_path} 缺少 target_class_id 列，无法启用 target-class weighted loss。")
    target_labels = sorted({int(class_id) - CLASS_ID_OFFSET for class_id in pair_df["target_class_id"].dropna().tolist()})
    if not target_labels:
        raise ValueError(f"{pair_csv_path} 中没有可用目标类，无法启用 target-class weighted loss。")
    return torch.tensor(target_labels, dtype=torch.long, device=DEVICE)


def build_target_class_weights(target_labels, target_weight, n_classes=None):
    """
    构造只强调自动目标弱势类的任务损失权重。

    所有非目标类权重保持 1.0，目标类权重设为 target_weight。
    这比全局 class-balanced loss 更温和，因为它不会同时改变所有类别的损失比例；
    对当前问题来说，它更直接地检验 D-CGFS 是否只是“目标类边界推动不够”。
    """
    n_classes = n_classes or N_CLASSES
    weights = torch.ones(n_classes, dtype=torch.float32, device=DEVICE)
    weights[target_labels] = float(target_weight)
    return weights


def load_hard_negative_map(
        breakdown_csv_path,
        model_name="",
        top_k=3,
):
    """
    从 target_prediction_breakdown.csv 构建 target_label -> hard negative labels。

    只读取 is_correct_target=False 的预测项，并按 pred_rank 取前 top_k。若 model_name
    为空，则使用 CSV 中最后一个非 SSCBM baseline 模型，便于直接复用最新候选模型
    的错误去向。
    """
    if not breakdown_csv_path:
        raise ValueError("启用 hard-negative loss 时必须提供 --hard-negative-breakdown-csv。")
    if not os.path.exists(breakdown_csv_path):
        raise FileNotFoundError(f"未找到 hard-negative breakdown 文件: {breakdown_csv_path}")

    breakdown_df = pd.read_csv(breakdown_csv_path)
    required_cols = {"model", "target_class_id", "pred_class_id", "pred_rank", "is_correct_target"}
    missing = required_cols - set(breakdown_df.columns)
    if missing:
        raise ValueError(f"{breakdown_csv_path} 缺少必要列: {sorted(missing)}")

    if model_name:
        selected_model = model_name
    else:
        non_baseline_models = [
            str(name)
            for name in breakdown_df["model"].dropna().tolist()
            if str(name) != "SSCBM (Baseline)"
        ]
        if not non_baseline_models:
            raise ValueError(f"{breakdown_csv_path} 中没有非 baseline 模型行。")
        selected_model = non_baseline_models[-1]

    model_df = breakdown_df[breakdown_df["model"] == selected_model].copy()
    if model_df.empty:
        raise ValueError(f"{breakdown_csv_path} 中找不到模型: {selected_model}")

    model_df["is_correct_target"] = model_df["is_correct_target"].astype(str).str.lower().isin(["true", "1"])
    model_df = model_df[~model_df["is_correct_target"]]
    model_df = model_df.sort_values(["target_class_id", "pred_rank"])

    hard_negative_map = {}
    for target_class_id, group in model_df.groupby("target_class_id"):
        target_label = int(target_class_id) - CLASS_ID_OFFSET
        negative_labels = []
        for pred_class_id in group["pred_class_id"].tolist():
            negative_label = int(pred_class_id) - CLASS_ID_OFFSET
            if negative_label == target_label or negative_label in negative_labels:
                continue
            negative_labels.append(negative_label)
            if len(negative_labels) >= top_k:
                break
        if negative_labels:
            hard_negative_map[target_label] = torch.tensor(negative_labels, dtype=torch.long, device=DEVICE)

    if not hard_negative_map:
        raise ValueError(f"{breakdown_csv_path} 没有可用 hard negative。")

    return selected_model, hard_negative_map


def compute_synthetic_hard_negative_loss(logits, labels, hard_negative_map, margin):
    """
    对合成样本施加 target-vs-hard-negative margin loss。

    L_hn = mean max(0, logit_negative - logit_target + margin)
    """
    if not hard_negative_map:
        return torch.tensor(0.0, device=logits.device)

    losses = []
    for target_label, negative_labels in hard_negative_map.items():
        sample_mask = labels == int(target_label)
        if not bool(sample_mask.any().item()):
            continue
        target_logits = logits[sample_mask, int(target_label)].unsqueeze(1)
        negative_logits = logits[sample_mask][:, negative_labels]
        losses.append(torch.relu(negative_logits - target_logits + float(margin)).mean())

    if not losses:
        return torch.tensor(0.0, device=logits.device)
    return torch.stack(losses).mean()


def compute_base_preservation_loss(student_logits, teacher_logits, labels, base_labels, temperature):
    """
    计算基座类保护损失。

    只挑出当前原始 batch 中属于自动基座类集合的样本，然后让 student 的输出分布
    贴近冻结 baseline teacher。它比全局 teacher consistency 更聚焦，因为 pair_topk
    的主要副作用集中在 base class accuracy 下降。
    """
    if base_labels is None or base_labels.numel() == 0:
        return torch.tensor(0.0, device=student_logits.device)

    is_base_sample = (labels[:, None] == base_labels[None, :]).any(dim=1)
    if not bool(is_base_sample.any().item()):
        return torch.tensor(0.0, device=student_logits.device)

    teacher_prob = torch.softmax(teacher_logits[is_base_sample] / temperature, dim=1)
    student_log_prob = torch.log_softmax(student_logits[is_base_sample] / temperature, dim=1)
    return (
        torch.nn.functional.kl_div(student_log_prob, teacher_prob, reduction="batchmean")
        * (temperature ** 2)
    )


def run_feature_mixup_loss(model, imgs, labels, alpha):
    """
    在 SSCBM 特征空间执行 mixup baseline。

    为了和 D-CGFS 的“特征空间合成”公平对比，这里不是简单图像级 MixUp，
    而是在 SSCBM 已提取出的空间特征图、正/负概念 embedding、概念概率上做线性混合。
    它不使用概念 mask、target-base selection 或概念门控，因此是一个强但不具备
    D-CGFS 语义约束的 baseline。
    """
    if imgs.size(0) < 2:
        outputs = model(imgs)
        return torch.nn.functional.cross_entropy(outputs[3], labels)

    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    perm = torch.randperm(imgs.size(0), device=imgs.device)

    res = model._forward(imgs, output_embeddings=True, output_feature_map=True)
    c_sem = res[0]
    pos_emb = res[-3]
    neg_emb = res[-2]
    feat = res[-1]

    mixed_feat = lam * feat + (1 - lam) * feat[perm]
    mixed_pos = lam * pos_emb + (1 - lam) * pos_emb[perm]
    mixed_neg = lam * neg_emb + (1 - lam) * neg_emb[perm]
    mixed_c_sem = lam * c_sem + (1 - lam) * c_sem[perm]

    _, logits = model.predict_from_features(mixed_feat, mixed_pos, mixed_neg, mixed_c_sem)
    hard_onehot = torch.nn.functional.one_hot(labels, num_classes=N_CLASSES).float()
    soft_targets = lam * hard_onehot + (1 - lam) * hard_onehot[perm]
    return soft_cross_entropy(logits, soft_targets)


def predict_synthetic_with_task_concepts(
        model,
        feat_s,
        pos_emb_s,
        neg_emb_s,
        concept_probs_base_s,
        target_proto_s,
        concept_mask_s,
        task_concept_source,
        disc_mix_weight=1.0,
        allow_task_concept_grad=False,
):
    """
    预测合成特征的概念概率和任务 logits。

    旧实现中，合成样本的任务 logits 使用 base concept probabilities 组合正/负概念
    embedding。这会让合成样本任务监督更像是在把“基座概念表示”强行映射到目标标签，
    合成特征本身对分类边界的推动偏弱。

    这里保留旧实现作为 base，同时新增更目标导向的选项：
        - predicted: 用合成空间特征预测出的概念概率构造任务 logits。
        - target_proto: 用目标类概念原型构造任务 logits。
        - target_disc_mix: 只在判别概念 D 上使用目标原型，非判别概念仍保留基座概率。
        - predicted_disc_mix: 只在判别概念 D 上使用合成预测概念，非判别概念仍保留基座概率。

    这几个选项用于验证“合成监督是否真正把目标概念语义注入分类头”。
    默认对 predicted 概念 detach，复现旧诊断行为；开启 allow_task_concept_grad
    后，任务损失可沿合成概念预测路径反传。
    """
    c_probs_s, _ = model.predict_from_features(
        feat_s,
        pos_emb_s,
        neg_emb_s,
        concept_probs_base_s,
    )

    mix_weight = float(max(0.0, min(1.0, disc_mix_weight)))
    predicted_task_probs = c_probs_s if allow_task_concept_grad else c_probs_s.detach()
    if task_concept_source == "base":
        task_concept_probs = concept_probs_base_s
    elif task_concept_source == "predicted":
        task_concept_probs = predicted_task_probs
    elif task_concept_source == "target_proto":
        task_concept_probs = target_proto_s
    elif task_concept_source == "target_disc_mix":
        mixed_disc_probs = (
                concept_probs_base_s * (1.0 - mix_weight)
                + target_proto_s * mix_weight
        )
        task_concept_probs = (
                concept_probs_base_s * (1.0 - concept_mask_s)
                + mixed_disc_probs * concept_mask_s
        )
    elif task_concept_source == "predicted_disc_mix":
        mixed_disc_probs = (
                concept_probs_base_s * (1.0 - mix_weight)
                + predicted_task_probs * mix_weight
        )
        task_concept_probs = (
                concept_probs_base_s * (1.0 - concept_mask_s)
                + mixed_disc_probs * concept_mask_s
        )
    else:
        raise ValueError(f"未知 synthetic_task_concept_source: {task_concept_source}")

    synthetic_embedding = model.compute_concept_embedding(
        pos_emb_s,
        neg_emb_s,
        task_concept_probs,
    )
    _, t_logits_s = model.predict_task_from_concept_embedding(synthetic_embedding)
    return c_probs_s, t_logits_s


def hybrid_balance_train(args=None):
    """主函数：执行混合数据平衡微调流程。"""
    global CHECKPOINT_PATH, PAIR_CSV_PATH, N_CLASSES, CLASS_ID_OFFSET

    if args is None:
        args = parse_args()
    if args.synthetic_path == "selective_repair":
        if args.selective_repair_version not in {"c0", "c1", "c2", "c3"} or args.concept_repair_version != "b1" or args.fusion_mode != "none":
            raise ValueError("Phase 3C selective repair requires C0/C1/C2/C3 on the B1 non-spatial trunk")
        if args.protocol_mode != "protocol_fixed" or args.dataset != "CUB-200-2011" or args.method != "dcgfs":
            raise ValueError("Selective repair is restricted to protocol_fixed CUB D-CGFS")
        if args.non_d_teacher_weight < 0 or (args.selective_repair_version != "c3" and args.non_d_teacher_weight != 0):
            raise ValueError("Native non-D teacher loss is only enabled in C3")
        if args.non_d_preservation_weight != 0 or args.pair_repair_weight != 0 or not args.disable_syn_proto_loss:
            raise ValueError("Phase 3C forbids literal non-D, pair hinge and all-concept prototype losses")
        if args.enable_class_balanced_task_loss or args.enable_target_class_weighted_loss or args.enable_synthetic_hard_negative_loss:
            raise ValueError("Phase 3C does not add imbalance or hard-negative modules")
    elif args.synthetic_path == "concept_repair":
        if args.concept_repair_version == "b0" or args.fusion_mode != "none":
            raise ValueError("Concept repair requires B1/B2/B3 and --fusion-mode none")
        if args.protocol_mode != "protocol_fixed" or args.dataset != "CUB-200-2011" or args.method != "dcgfs":
            raise ValueError("Phase 3B concept repair is restricted to protocol_fixed CUB D-CGFS")
        if args.enable_class_balanced_task_loss or args.enable_target_class_weighted_loss or args.enable_synthetic_hard_negative_loss:
            raise ValueError("Phase 3B does not allow new imbalance or hard-negative mechanisms")
        if not 0 <= args.concept_transport_alpha <= 1 or min(args.repair_loss_weight, args.non_d_preservation_weight, args.pair_repair_weight, args.pair_repair_margin) < 0:
            raise ValueError("Invalid preregistered concept repair hyperparameters")
    elif args.concept_repair_version != "b0" or args.fusion_mode == "none":
        raise ValueError("B1/B2/B3 and fusion-mode none require the concept_repair synthetic path")
    if args.synthetic_path != "selective_repair" and args.non_d_teacher_weight != 0:
        raise ValueError("Native non-D teacher weight requires selective repair")
    args.method = normalize_method_name(args.method)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    spec = load_dataset_spec(dataset=args.dataset, checkpoint_path=args.checkpoint)
    CHECKPOINT_PATH = spec.checkpoint_path
    PAIR_CSV_PATH = args.pair_csv or os.path.join(spec.aux_dir, "target_base_pairs.csv")
    N_CLASSES = spec.n_classes
    CLASS_ID_OFFSET = spec.class_id_base
    print(f"当前训练设备: {DEVICE}")
    print(f"当前数据集: {spec.name}")
    print(f"当前 baseline checkpoint: {CHECKPOINT_PATH}")
    print(f"当前 target-base pair 文件: {PAIR_CSV_PATH}")

    # 1. 加载预训练的 SSCBM 模型
    print("步骤 1: 正在加载预训练的 SSCBM 模型...")
    model = build_sscbm(spec, DEVICE)
    print("模型加载成功。")

    # 冻结的 teacher model 用于问题八提出的 teacher-student consistency。
    # teacher 保持原始 SSCBM 权重，student 是正在微调的模型。
    # 该损失只约束原始训练样本上的任务输出，目的是防止 D-CGFS 只追求弱势类提升而破坏整体决策边界。
    teacher_model = None
    need_teacher_model = (
            args.method == "dcgfs"
            and (not args.disable_teacher_consistency or args.enable_base_preservation or args.non_d_teacher_weight > 0)
    )
    if need_teacher_model:
        teacher_model = build_sscbm(spec, DEVICE)
        teacher_model.eval()
        for param in teacher_model.parameters():
            param.requires_grad = False
        print(f"已加载冻结 teacher model，用于 {METHOD_ACRONYM} 一致性正则。")

    # base preservation 只在完整 D-CGFS 训练中生效。
    # 它读取 find_weak_classes.py 自动选择出的基座类，而不是硬编码某个类别。
    base_labels_for_preservation = None
    if args.method == "dcgfs" and args.enable_base_preservation:
        base_labels_for_preservation = load_base_labels_from_pairs(PAIR_CSV_PATH)
        print(
            "已启用 base preservation，保护基座类标签(0-based): "
            f"{base_labels_for_preservation.detach().cpu().tolist()}，"
            f"权重={args.base_preservation_weight}"
        )

    # 2. 冻结骨干网络 (Backbone)
    # 这是微调的关键策略：我们相信模型的特征提取能力已经足够好，只需要调整后续的
    # 决策层来适应新的数据分布。
    print("\n步骤 2: 正在冻结模型的特征提取器 (pre_concept_model)...")
    for param in model.pre_concept_model.parameters():
        param.requires_grad = False
    print("特征提取器已冻结，只训练后续层。")

    # 3. 准备原始数据和合成数据的加载器
    print("\n步骤 3: 正在准备原始训练集和合成特征集...")
    config = load_dataset_config(spec)
    if spec.name == "CUB-200-2011":
        config["dataset_config"]["class_attr_data_dir"] = args.class_attr_data_dir
    config["dataset_config"]["num_workers"] = 0
    # 复用项目原有的数据加载逻辑，获取原始训练集
    if args.train_source_only:
        if spec.name != "CUB-200-2011" or config["dataset_config"].get("sampling_percent", 1) != 1:
            raise ValueError("Train-only loader is limited to the unchanged 112-concept CUB protocol")
        spec.data_module.seed_everything(args.seed)
        train_loader_orig = spec.data_module.load_data(
            pkl_paths=[os.path.join(config["dataset_config"]["root_dir"], args.class_attr_data_dir, "train.pkl")],
            labeled_ratio=args.labeled_ratio, seed=args.seed, training=True,
            batch_size=config["dataset_config"]["batch_size"], image_dir="images", resampling=False,
            root_dir=config["dataset_config"]["root_dir"], num_workers=0,
        )
    else:
        train_loader_orig, _, _, _, _ = spec.data_module.generate_data(
            config=config['dataset_config'], seed=args.seed, labeled_ratio=args.labeled_ratio
        )

    if args.method == "oversampling":
        train_loader_orig = build_oversampling_loader(train_loader_orig)

    # 只有完整 D-CGFS 才需要加载步骤 2 生成的合成特征数据集。
    train_loader_syn = None
    if args.method == "dcgfs":
        metadata_csv = os.path.join(args.gen_data_dir, args.metadata_name)
        syn_dataset = SyntheticFeatureDataset(
            metadata_csv,
            gen_data_dir=args.gen_data_dir,
            synthetic_path=args.synthetic_path,
            protocol_mode=args.protocol_mode,
        )
        train_loader_syn = DataLoader(syn_dataset, batch_size=args.batch_size_syn, shuffle=True)
    print("数据加载器准备完毕。")

    synthesis_locator = ConceptLocator().to(DEVICE) if args.synthetic_path == "on_the_fly" else None
    synthesis_fuser = ConceptGatedFuser().to(DEVICE) if args.synthetic_path == "on_the_fly" else None

    # 4. 定义优化器和损失函数
    # 只将需要更新的参数（即未被冻结的参数）传入优化器。
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    use_class_balanced_task_loss = (
            args.method in {
                "reweighting",
                "inverse_freq_reweighting",
                "class_balanced_loss",
                "class_balanced_effective_num",
            }
            or (args.method == "dcgfs" and args.enable_class_balanced_task_loss)
    )
    use_target_class_weighted_loss = (
            args.method == "dcgfs"
            and args.enable_target_class_weighted_loss
    )
    if use_target_class_weighted_loss and use_class_balanced_task_loss:
        raise ValueError("target-class weighted loss 和 class-balanced task loss 不能同时启用，避免损失权重含义混乱。")

    if use_class_balanced_task_loss:
        class_weight_mode = resolve_class_weight_mode(args)
        if class_weight_mode == "effective_num":
            class_weights = get_effective_number_class_weights_from_dataset(
                train_loader_orig.dataset,
                beta=args.class_balanced_beta,
            ).to(DEVICE)
        else:
            class_weights = get_class_weights_from_dataset(train_loader_orig.dataset).to(DEVICE)
        criterion_task = torch.nn.CrossEntropyLoss(weight=class_weights)
        print(
            "已启用类别加权任务损失: "
            f"mode={class_weight_mode}, beta={args.class_balanced_beta}, "
            f"protocol_mode={args.protocol_mode}"
        )
        if args.method == "dcgfs":
            print("已启用 D-CGFS class-balanced task loss：原始样本和合成样本任务损失都会使用类别权重。")
    elif use_target_class_weighted_loss:
        target_labels_for_weighting = load_target_labels_from_pairs(PAIR_CSV_PATH)
        target_class_weights = build_target_class_weights(
            target_labels=target_labels_for_weighting,
            target_weight=args.target_class_loss_weight,
        )
        criterion_task = torch.nn.CrossEntropyLoss(weight=target_class_weights)
        print(
            "已启用 D-CGFS target-class weighted loss："
            f"目标类标签(0-based)={target_labels_for_weighting.detach().cpu().tolist()}，"
            f"权重={args.target_class_loss_weight}"
        )
    else:
        criterion_task = torch.nn.CrossEntropyLoss()
    hard_negative_map = {}
    if args.method == "dcgfs" and args.enable_synthetic_hard_negative_loss:
        selected_hn_model, hard_negative_map = load_hard_negative_map(
            breakdown_csv_path=args.hard_negative_breakdown_csv,
            model_name=args.hard_negative_breakdown_model,
            top_k=args.hard_negative_top_k,
        )
        printable_hn_map = {
            int(target_label): labels.detach().cpu().tolist()
            for target_label, labels in hard_negative_map.items()
        }
        print(
            "已启用 D-CGFS synthetic hard-negative loss："
            f"source_model={selected_hn_model}，top_k={args.hard_negative_top_k}，"
            f"margin={args.hard_negative_margin}，weight={args.hard_negative_loss_weight}，"
            f"hard_negative_map(0-based)={printable_hn_map}"
        )
    # predict_from_features 返回的是已经 sigmoid 后的概念概率，因此这里使用 BCELoss。
    # reduction='none' 是为了只在判别概念 mask=1 的位置计算损失。
    criterion_concept = torch.nn.BCELoss(reduction='none')

    print("\n步骤 4: 开始混合平衡训练...")
    model.train()  # 确保模型处于训练模式
    budget_rows = []
    repair_training_rows = []
    global_optimizer_steps = 0
    diagnostic_epochs = set(args.diagnostic_save_epochs)
    if any(epoch < 0 or epoch > args.epochs for epoch in diagnostic_epochs):
        raise ValueError("diagnostic checkpoint epochs must be between 0 and training epochs")
    if diagnostic_epochs:
        os.makedirs(os.path.dirname(args.output_checkpoint) or ".", exist_ok=True)
    if 0 in diagnostic_epochs:
        torch.save(model.state_dict(), f"{args.output_checkpoint}.epoch0.pt")

    for epoch in range(args.epochs):  # 微调通常不需要太多轮次
        total_loss = 0
        num_batches = 0
        epoch_optimizer_steps = 0
        epoch_orig_samples_seen = 0
        epoch_syn_samples_seen = 0
        repair_epoch_components = {key: 0.0 for key in ("synthetic_task_loss", "repair_D_loss", "non_D_preservation_loss", "pair_margin_loss", "base_preservation_loss")}
        if args.synthetic_path == "selective_repair":
            repair_epoch_components = {key: 0.0 for key in ("synthetic_task_loss", "repair_D_loss", "non_D_teacher_loss", "base_preservation_loss")}
        # 完整 D-CGFS 使用原始数据和合成数据混合训练；其他 baseline 只用原始数据。
        if args.method == "dcgfs" and args.protocol_mode == "protocol_fixed":
            syn_iter = cycle(train_loader_syn)
            iterator = ((batch_orig, next(syn_iter)) for batch_orig in train_loader_orig)
        elif args.method == "dcgfs":
            iterator = zip(train_loader_orig, train_loader_syn)
        else:
            iterator = ((batch_orig, None) for batch_orig in train_loader_orig)
        for batch_idx, (batch_orig, batch_syn) in enumerate(iterator):
            if args.max_train_batches and batch_idx >= args.max_train_batches:
                break
            optimizer.zero_grad()

            # --- a. 处理原始数据 (经过完整的模型路径) ---
            # batch_orig 的格式: (img, label, concept, is_labeled, nbr_concept, nbr_weight)
            imgs_o, labels_o = batch_orig[0].to(DEVICE), batch_orig[1].to(DEVICE)
            epoch_orig_samples_seen += int(labels_o.size(0))
            if args.method == "feature_mixup":
                loss_o = run_feature_mixup_loss(model, imgs_o, labels_o, args.mixup_alpha)
            else:
                outputs_o = model(imgs_o)
                # outputs_o[3] 是任务预测的 logits
                loss_o = criterion_task(outputs_o[3], labels_o)

            loss_teacher_consistency = torch.tensor(0.0, device=DEVICE)
            loss_base_preservation = torch.tensor(0.0, device=DEVICE)
            if args.method == "dcgfs" and teacher_model is not None:
                # teacher-student consistency:
                # student 在原始样本上的输出分布应接近冻结 baseline teacher。
                # 使用温度缩放 KL，比直接约束 hard label 更平滑。
                with torch.no_grad():
                    teacher_logits = teacher_model(imgs_o)[3]
                student_logits = outputs_o[3]
                temperature = args.teacher_temperature
                if not args.disable_teacher_consistency:
                    teacher_prob = torch.softmax(teacher_logits / temperature, dim=1)
                    student_log_prob = torch.log_softmax(student_logits / temperature, dim=1)
                    loss_teacher_consistency = (
                        torch.nn.functional.kl_div(student_log_prob, teacher_prob, reduction="batchmean")
                        * (temperature ** 2)
                    )
                if args.enable_base_preservation:
                    # 额外聚焦基座类样本。全局 teacher consistency 会平均到所有类别，
                    # 对 Herring_Gull 等受影响基座类的保护力度不够，因此这里单独加权。
                    loss_base_preservation = compute_base_preservation_loss(
                        student_logits=student_logits,
                        teacher_logits=teacher_logits,
                        labels=labels_o,
                        base_labels=base_labels_for_preservation,
                        temperature=temperature,
                    )

            # --- b. 处理合成数据 (直接从特征开始) ---
            if args.method != "dcgfs":
                loss = loss_o
                loss.backward()
                optimizer.step()
                epoch_optimizer_steps += 1
                global_optimizer_steps += 1
                total_loss += loss.item()
                num_batches += 1
                continue

            if args.synthetic_path == "selective_repair":
                base_imgs_s, labels_s, target_proto_s, concept_mask_s, base_labels_s, strengths_s = [value.to(DEVICE) for value in batch_syn]
                epoch_syn_samples_seen += int(labels_s.size(0))
                synthetic_forward = selective_repair_forward(model, base_imgs_s, target_proto_s.float(), concept_mask_s.float(), strengths_s.float())
                c_probs_s = synthetic_forward["synthetic_concept_probs"]
                t_logits_s = synthetic_forward["synthetic_task_logits"]
                concepts_s = target_proto_s * concept_mask_s
            elif args.synthetic_path == "concept_repair":
                base_imgs_s, labels_s, target_proto_s, concept_mask_s, base_labels_s = [value.to(DEVICE) for value in batch_syn]
                epoch_syn_samples_seen += int(labels_s.size(0))
                synthetic_forward = differentiable_concept_repair_forward(
                    model, base_imgs_s, target_proto_s.float(), concept_mask_s.float(), args.concept_transport_alpha,
                )
                c_probs_s = synthetic_forward["synthetic_concept_probs"]
                t_logits_s = synthetic_forward["synthetic_task_logits"]
                concepts_s = target_proto_s * concept_mask_s
            elif args.synthetic_path == "on_the_fly":
                (
                    target_imgs_s,
                    target_masks_s,
                    base_imgs_s,
                    base_masks_s,
                    labels_s,
                    concepts_s,
                    concept_mask_s,
                    target_proto_s,
                    base_proto_s,
                ) = batch_syn
                target_imgs_s = target_imgs_s.to(DEVICE)
                target_masks_s = target_masks_s.to(DEVICE)
                base_imgs_s = base_imgs_s.to(DEVICE)
                base_masks_s = base_masks_s.to(DEVICE)
                labels_s = labels_s.to(DEVICE)
                concepts_s = concepts_s.to(DEVICE).float()
                concept_mask_s = concept_mask_s.to(DEVICE).float()
                target_proto_s = target_proto_s.to(DEVICE).float()
                base_proto_s = base_proto_s.to(DEVICE).float()
                epoch_syn_samples_seen += int(labels_s.size(0))
                synthetic_forward = differentiable_synthetic_forward(
                    model=model,
                    target_images=target_imgs_s,
                    base_images=base_imgs_s,
                    target_masks=target_masks_s,
                    base_masks=base_masks_s,
                    target_proto=target_proto_s,
                    base_proto=base_proto_s,
                    concept_mask=concept_mask_s,
                    fusion_mode=args.fusion_mode,
                    locator=synthesis_locator,
                    fuser=synthesis_fuser,
                )
                c_probs_s = synthetic_forward["synthetic_concept_probs"]
                t_logits_s = synthetic_forward["synthetic_task_logits"]
            else:
                (
                    feat_s,
                    labels_s,
                    concepts_s,
                    concept_mask_s,
                    pos_emb_s,
                    neg_emb_s,
                    concept_probs_base_s,
                    target_proto_s,
                ) = batch_syn
                feat_s = feat_s.to(DEVICE)
                labels_s = labels_s.to(DEVICE)
                epoch_syn_samples_seen += int(labels_s.size(0))
                concepts_s = concepts_s.to(DEVICE).float()
                concept_mask_s = concept_mask_s.to(DEVICE).float()
                pos_emb_s = pos_emb_s.to(DEVICE)
                neg_emb_s = neg_emb_s.to(DEVICE)
                concept_probs_base_s = concept_probs_base_s.to(DEVICE)
                target_proto_s = target_proto_s.to(DEVICE).float()
                c_probs_s, t_logits_s = predict_synthetic_with_task_concepts(
                    model=model,
                    feat_s=feat_s,
                    pos_emb_s=pos_emb_s,
                    neg_emb_s=neg_emb_s,
                    concept_probs_base_s=concept_probs_base_s,
                    target_proto_s=target_proto_s,
                    concept_mask_s=concept_mask_s,
                    task_concept_source=args.synthetic_task_concept_source,
                    disc_mix_weight=args.synthetic_disc_mix_weight,
                    allow_task_concept_grad=args.allow_synthetic_task_concept_grad,
                )

            # 合成样本任务损失：标签来自目标类先验，而不是 baseline argmax。
            loss_s_task = criterion_task(t_logits_s, labels_s)

            # 合成样本概念损失：只监督目标类相对基座类更强的判别概念 D。
            # 数值保护：BCELoss 要求输入在 [0, 1]，这里避免极端概率导致 log(0)。
            c_probs_s = c_probs_s.clamp(1e-6, 1 - 1e-6)
            concept_loss_matrix = criterion_concept(c_probs_s, concepts_s)
            mask_sum = concept_mask_s.sum().clamp_min(1.0)
            loss_s_concept = (concept_loss_matrix * concept_mask_s).sum() / mask_sum

            # 原型约束融合：让合成样本的整体概念预测靠近目标类概念原型。
            # 这对应问题五中的 L_proto = ||c_syn - p_target||_2，进一步区别于普通 feature mixup。
            loss_s_proto = (
                torch.tensor(0.0, device=DEVICE) if args.synthetic_path in {"concept_repair", "selective_repair"}
                else torch.nn.functional.mse_loss(c_probs_s, target_proto_s)
            )
            loss_s_hard_negative = compute_synthetic_hard_negative_loss(
                logits=t_logits_s,
                labels=labels_s,
                hard_negative_map=hard_negative_map,
                margin=args.hard_negative_margin,
            )

            # Distribution regularization:
            # 合成 batch 的平均预测分布应接近该 batch 的目标标签分布。
            # 这可以抑制合成样本全部被 student 压到少数几个类别的坍缩现象，
            # 也对应问题八中“distribution regularization”的论文叙事。
            task_probs_s = torch.softmax(t_logits_s, dim=1)
            pred_distribution = task_probs_s.mean(dim=0).clamp_min(1e-8)
            target_distribution = torch.nn.functional.one_hot(labels_s, num_classes=N_CLASSES).float().mean(dim=0)
            target_distribution = target_distribution.to(DEVICE).clamp_min(1e-8)
            pred_distribution = pred_distribution / pred_distribution.sum()
            target_distribution = target_distribution / target_distribution.sum()
            loss_distribution = torch.nn.functional.kl_div(
                pred_distribution.log(),
                target_distribution,
                reduction="sum",
            )

            if args.synthetic_path == "selective_repair":
                teacher_probs_s = None
                if args.non_d_teacher_weight > 0:
                    with torch.no_grad():
                        teacher_probs_s = native_concept_forward(teacher_model, base_imgs_s)["base_concept_probs"]
                repair_losses = selective_repair_losses(synthetic_forward, target_proto_s, concept_mask_s, teacher_probs_s)
                loss_s = (
                    loss_s_task + args.repair_loss_weight * repair_losses["repair_D_loss"]
                    + args.non_d_teacher_weight * repair_losses["non_D_teacher_loss"]
                    + (0.0 if args.disable_distribution_reg else args.distribution_reg_weight) * loss_distribution
                )
                repair_epoch_components["synthetic_task_loss"] += float(loss_s_task.detach())
                for key in ("repair_D_loss", "non_D_teacher_loss"):
                    repair_epoch_components[key] += float(repair_losses[key].detach())
                repair_epoch_components["base_preservation_loss"] += float(loss_base_preservation.detach())
            elif args.synthetic_path == "concept_repair":
                repair_losses = concept_repair_losses(
                    synthetic_forward, target_proto_s, concept_mask_s, labels_s, base_labels_s,
                    pair_margin=args.pair_repair_margin,
                )
                loss_s = (
                    loss_s_task + args.repair_loss_weight * repair_losses["repair_D_loss"]
                    + (args.non_d_preservation_weight if args.concept_repair_version in {"b2", "b3"} else 0.0) * repair_losses["non_D_preservation_loss"]
                    + (args.pair_repair_weight if args.concept_repair_version == "b3" else 0.0) * repair_losses["pair_margin_loss"]
                    + (0.0 if args.disable_distribution_reg else args.distribution_reg_weight) * loss_distribution
                )
                repair_epoch_components["synthetic_task_loss"] += float(loss_s_task.detach())
                for key in ("repair_D_loss", "non_D_preservation_loss", "pair_margin_loss"):
                    repair_epoch_components[key] += float(repair_losses[key].detach())
                repair_epoch_components["base_preservation_loss"] += float(loss_base_preservation.detach())
            else:
                loss_s = (
                    loss_s_task
                    + (0.0 if args.disable_syn_concept_loss else SYN_CONCEPT_LOSS_WEIGHT) * loss_s_concept
                    + (0.0 if args.disable_syn_proto_loss else SYN_PROTO_LOSS_WEIGHT) * loss_s_proto
                    + (0.0 if args.disable_distribution_reg else args.distribution_reg_weight) * loss_distribution
                    + (
                        args.hard_negative_loss_weight
                        if args.enable_synthetic_hard_negative_loss
                        else 0.0
                    ) * loss_s_hard_negative
                )

            # --- c. 合并损失并反向传播 ---
            # 将原始损失和合成损失加权相加。
            # synthetic_loss_weight 默认保持 0.5，对应当前固定主结果；
            # 后续诊断实验可以适度调高它，观察目标类准确率能否追近 strong baseline。
            loss = (
                    loss_o
                    + args.synthetic_loss_weight * loss_s
                    + args.teacher_consistency_weight * loss_teacher_consistency
                    + args.base_preservation_weight * loss_base_preservation
            )
            loss.backward()
            optimizer.step()
            epoch_optimizer_steps += 1
            global_optimizer_steps += 1
            total_loss += loss.item()
            num_batches += 1

        if epoch + 1 in diagnostic_epochs:
            torch.save(model.state_dict(), f"{args.output_checkpoint}.epoch{epoch + 1}.pt")
        if args.synthetic_path in {"concept_repair", "selective_repair"}:
            repair_training_rows.append({"epoch": epoch + 1, "version": args.selective_repair_version if args.synthetic_path == "selective_repair" else args.concept_repair_version, **{key: value / max(num_batches, 1) for key, value in repair_epoch_components.items()}})
        budget_rows.append({
            "epoch": epoch + 1,
            "protocol_mode": args.protocol_mode,
            "method": args.method,
            "optimizer_steps": epoch_optimizer_steps,
            "global_optimizer_steps": global_optimizer_steps,
            "original_samples_seen": epoch_orig_samples_seen,
            "synthetic_samples_seen": epoch_syn_samples_seen,
        })
        print(
            f"Epoch {epoch + 1}/{args.epochs}, 平均损失 (Avg Loss): {total_loss / max(num_batches, 1):.4f}, "
            f"steps={epoch_optimizer_steps}, orig_seen={epoch_orig_samples_seen}, syn_seen={epoch_syn_samples_seen}"
        )

    # 5. 保存微调后的模型
    checkpoint_dir = os.path.dirname(args.output_checkpoint)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
    metadata_dir = checkpoint_dir or "."
    if repair_training_rows:
        pd.DataFrame(repair_training_rows).to_csv(f"{args.output_checkpoint}.concept_repair_losses.csv", index=False)
    pd.DataFrame(budget_rows).to_csv(
        os.path.join(metadata_dir, f"{os.path.basename(args.output_checkpoint)}.training_budget.csv"),
        index=False,
    )
    with open(
            os.path.join(metadata_dir, f"{os.path.basename(args.output_checkpoint)}.step3_protocol_config.json"),
            "w",
            encoding="utf-8",
    ) as f:
        json.dump(
            {
                "script": "step3_balance_training.py",
                "dataset": spec.name,
                "protocol_mode": args.protocol_mode,
                "method": args.method,
                "seed": args.seed,
                "checkpoint": CHECKPOINT_PATH,
                "pair_csv": PAIR_CSV_PATH,
                "gen_data_dir": args.gen_data_dir,
                "metadata_name": args.metadata_name,
                "synthetic_path": args.synthetic_path,
                "fusion_mode": args.fusion_mode,
                "concept_repair_version": args.concept_repair_version,
                "selective_repair_version": args.selective_repair_version,
                "non_d_teacher_weight": args.non_d_teacher_weight,
                "train_source_only": args.train_source_only,
                "concept_transport_alpha": args.concept_transport_alpha,
                "repair_loss_weight": args.repair_loss_weight,
                "non_d_preservation_weight": args.non_d_preservation_weight,
                "pair_repair_weight": args.pair_repair_weight,
                "pair_repair_margin": args.pair_repair_margin,
                "epochs": args.epochs,
                "max_train_batches": args.max_train_batches,
                "batch_size_syn": args.batch_size_syn,
                "class_attr_data_dir": args.class_attr_data_dir if spec.name == "CUB-200-2011" else None,
                "class_weight_mode": resolve_class_weight_mode(args) if use_class_balanced_task_loss else None,
                "class_balanced_beta": args.class_balanced_beta,
                "legacy_budget_behavior": args.protocol_mode == "legacy",
                "enable_base_preservation": bool(args.enable_base_preservation),
                "base_preservation_weight": args.base_preservation_weight,
                "lr": args.lr,
                "labeled_ratio": args.labeled_ratio,
                "teacher_temperature": args.teacher_temperature,
                "teacher_consistency_weight": args.teacher_consistency_weight,
                "distribution_reg_weight": args.distribution_reg_weight,
                "synthetic_loss_weight": args.synthetic_loss_weight,
                "disable_syn_concept_loss": bool(args.disable_syn_concept_loss),
                "disable_syn_proto_loss": bool(args.disable_syn_proto_loss),
                "disable_teacher_consistency": bool(args.disable_teacher_consistency),
                "disable_distribution_reg": bool(args.disable_distribution_reg),
                "enable_class_balanced_task_loss": bool(args.enable_class_balanced_task_loss),
                "enable_target_class_weighted_loss": bool(args.enable_target_class_weighted_loss),
                "enable_synthetic_hard_negative_loss": bool(args.enable_synthetic_hard_negative_loss),
                "synthetic_task_concept_source": args.synthetic_task_concept_source,
                "synthetic_disc_mix_weight": args.synthetic_disc_mix_weight,
                "allow_synthetic_task_concept_grad": bool(args.allow_synthetic_task_concept_grad),
                "frozen_pre_concept_model": True,
                "arguments": vars(args),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    torch.save(model.state_dict(), args.output_checkpoint)
    print(f"\n成功！步骤 3 完成。模型已保存为 '{args.output_checkpoint}'")


if __name__ == "__main__":
    hybrid_balance_train()
