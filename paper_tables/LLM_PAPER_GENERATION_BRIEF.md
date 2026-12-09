# D-CGFS 论文生成事实包

> 用途：把本文件直接交给大模型，用于生成完整、准确、边界清楚的论文初稿。  
> 核心要求：论文必须严格基于本文件事实写作，不得自行夸大实验结论，不得把 7pt 写成主文强证据。

## 0. 写作任务

请基于本文件生成一篇机器学习/计算机视觉论文初稿，主题为：

```text
D-CGFS: Discriminative Concept-Guided Feature Synthesis for Imbalanced Semi-Supervised Concept Bottleneck Models
```

中文名称：

```text
判别概念引导的特征合成方法
```

目标会议风格可按 AAAI/ICLR/CVPR 通用论文结构组织：

1. Abstract
2. Introduction
3. Related Work
4. Method
5. Experiments
6. Ablation / Analysis
7. Limitations
8. Conclusion

如果篇幅有限，优先保证 Method、Experiments、Limitations 的准确性。

## 1. 一句话贡献

D-CGFS 利用半监督概念瓶颈模型（SSCBM）内部学习到的概念原型、概念响应和 target-base confusion，自动发现弱势目标类，选择语义相近的基座类，并在特征空间合成带有目标类判别概念证据的增强样本，从而补充普通 reweighting 无法提供的概念级样本覆盖。

## 2. 论文核心定位

必须这样定位：

```text
D-CGFS is a concept-guided feature-space augmentation method that complements reweighting, rather than universally replacing class reweighting or other imbalance-learning baselines.
```

中文表述：

```text
D-CGFS 并不试图替代所有不平衡学习方法，而是利用概念瓶颈模型内部概念结构，提供一种可解释、可追踪、面向 target-base confusion 的弱势类增强机制。
```

不要写：

- D-CGFS 全面优于 reweighting。
- D-CGFS 显著超过所有强基线。
- D-CGFS 在所有数据集和所有指标上都提升。
- 7pt 证明 D-CGFS 全面优越。

应该写：

- 在 CUB、AwA2、PBC 上，D-CGFS 相对 reweighting 保持或小幅提升整体准确率和 Macro-F1。
- AwA2 是最清楚的跨数据集正证据。
- CUB 多强基线 5-seed 证明 D-CGFS main 的 aggregate/concept 均值最强，但提升幅度小且 selected-target recovery 存在 trade-off。
- PBC baseline 已近饱和，主要证明 D-CGFS 不破坏高性能模型。
- 7pt 提升 overall accuracy，但损伤 Macro-F1、Balanced Accuracy 和 worst-class accuracy，应作为 limitation 或 appendix。

## 3. 背景与问题

SSCBM（Semi-Supervised Concept Bottleneck Model）先预测人类可理解概念，再通过概念表示进行分类。相比普通黑盒分类器，SSCBM 能提供：

1. 类别预测。
2. 概念概率。
3. 概念 embedding。
4. 概念区域响应。
5. 概念级解释和干预接口。

但在细粒度、类别不均衡或弱势类别场景中，SSCBM 仍会出现：

1. 弱势目标类判别概念学习不足。
2. 关键概念区域定位不稳定。
3. 弱势目标类容易被语义相近的强势基座类吸走。
4. 重采样只是重复已有样本，无法补充新判别概念证据。
5. 重加权只改变损失权重，无法改变弱势类在概念特征空间中的覆盖不足。

因此本文研究问题是：

```text
How can we use the internal concept structure learned by an SSCBM to synthesize discriminative, concept-grounded feature samples for weak target classes, while preserving base-class and concept prediction stability?
```

## 4. 方法直觉

细粒度类别之间往往共享大量非判别结构，例如轮廓、姿态、背景和局部布局。真正决定 target 与 base 边界的是少量判别概念。

D-CGFS 不从零生成完整图像，也不做普通 MixUp/CutMix，而是：

```text
base structural feature + target discriminative concept evidence -> synthetic target feature
```

合成样本是 feature-space sample，不是 photorealistic image。论文中不能把 D-CGFS 描述成图像生成方法。

## 5. 方法流程

### 5.1 弱势目标类发现

在验证集上评估 baseline SSCBM，统计每个类别的准确率、混淆矩阵、视觉原型和概念原型。选择表现较弱或容易被混淆的类别作为 target class。

记目标类集合为：

```text
Y_target = {y_t^1, y_t^2, ..., y_t^m}
```

该过程是自动的，不依赖人工指定少数类。

### 5.2 基座类选择

对每个目标类 `y_t`，自动选择一个语义兼容的基座类 `y_b`。基座类需要满足：

1. 与目标类视觉或概念相似，能够提供可复用结构。
2. 与目标类存在混淆关系，接近决策边界。

综合分数：

```text
S(y_t, y_b) =
    alpha * S_confusion(y_t, y_b)
  + beta  * S_visual(y_t, y_b)
  + gamma * S_concept(y_t, y_b)
```

其中：

- `S_confusion`：baseline 将目标类误分为基座类的倾向。
- `S_visual`：视觉特征原型相似度。
- `S_concept`：概念原型相似度。

输出文件通常为：

```text
data/D-CGFS_Auxiliary_*/target_base_pairs.csv
```

### 5.3 判别概念集合

对每个 target-base pair，计算目标类和基座类的概念原型差：

```text
gap_k = proto_target[k] - proto_base[k]
```

判别概念集合为目标类相对基座类更强的 Top-K 概念：

```text
D(target, base) = Top-K concepts where gap_k > 0
```

该集合表示 target 相对 base 的关键概念证据。

### 5.4 判别概念区域定位

利用 SSCBM 的概念响应图定位判别概念区域。对判别概念集合 `D`：

```text
M_D(i, j) = max_{k in D} H_k(i, j)
```

其中 `H_k` 为概念 `k` 的空间响应。阈值化后：

```text
R_D(i, j) = 1[M_D(i, j) > tau]
```

该 mask 表示 target 相对 base 更关键的局部语义区域。

### 5.5 判别概念门控特征合成

D-CGFS 在 SSCBM 中间特征图上合成样本。设：

- `F_t`：目标类特征图。
- `F_b`：基座类特征图。
- `M_t`：目标类判别概念区域 mask。
- `M_b`：基座类对应区域 mask。

目标判别区域特征：

```text
F_t^D = F_t * M_t
```

门控强度：

```text
G_D = sigmoid(temperature * mean(proto_target[D] - proto_base[D]))
```

合成特征：

```text
F_syn = F_b * (1 - M_b)
      + Fuse(F_b * M_b, F_t^D, G_D)
```

直观含义：保留基座类整体结构，在判别概念区域注入目标类证据。

### 5.6 Pair 内质量筛选

由于弱势目标类本身难以被 baseline 高置信识别，不能用绝对 target confidence 阈值简单过滤。因此主方法采用 pair-wise top-k filtering：每个 target-base pair 内独立选择质量最高的合成样本。

质量分数：

```text
score = concept_delta
      + lambda_t * log P(y_target | F_syn)
      - lambda_b * log P(y_base | F_syn)
```

其中：

```text
concept_delta =
    sim(c_syn, proto_target) - sim(c_syn, proto_base)
```

当前主配置：

```text
pair_topk = 500
lambda_t = 0.15
lambda_b = 0.05
quality_fallback = disabled
```

这一步同时鼓励：

1. 合成样本概念表示更接近 target。
2. 合成样本保留一定 target 分类证据。
3. 合成样本不要过度停留在 base 决策边界内。

### 5.7 平衡训练与 base preservation

合成样本用于训练 SSCBM 的后半部分。特征提取器 `pre_concept_model` 冻结，避免少量合成特征破坏底层视觉表示。

训练损失可概括为：

```text
L = L_original
  + L_synthetic
  + lambda_concept * L_concept
  + lambda_proto * L_proto
  + lambda_preserve * L_base_preserve
```

其中：

- `L_original`：原始训练数据任务损失。
- `L_synthetic`：合成特征目标类监督。
- `L_concept`：合成样本概念约束。
- `L_proto`：合成概念表示靠近目标原型。
- `L_base_preserve`：基座类 preservation，用冻结 teacher 约束基座类样本预测，避免 target 增强伤害 base 类。

当前主配置：

```text
base_preservation_weight = 0.15
epochs = 20
lr = 1e-4
```

## 6. 主方法配置

正式主方法：

```text
D-CGFS target_score_w015 + base preservation
```

核心配置：

```text
baseline = SSCBM
ablation_mode = pair_topk_filter
pair_topk = 500
pair_score_target_weight = 0.15
pair_score_base_weight = 0.05
base_preservation_weight = 0.15
fusion_mode = old_spatial
synthesis_task_concept_source = base
```

以下分支只作为历史诊断或消融，不作为主方法：

- feature refinement
- retrieval residual
- model-aware D
- hybrid pair refinement
- stronger target push variants
- aggressive feature optimization variants

## 7. 实验设置

### 7.1 数据集

实验覆盖四个数据集：

1. CUB-200-2011：细粒度鸟类识别，主实验数据集。
2. AwA2：动物属性识别，用于跨数据集泛化验证。
3. PBC / WBCatt：白细胞图像数据集，baseline 接近饱和。
4. 7-point：皮肤病变数据集，小型医学数据集；作为限制性结果或附录分析。

### 7.2 Baseline

基础模型为 SSCBM。强基线为 class reweighting / reweighting baseline。

论文主结论必须优先使用：

```text
5-seed Reweighting vs D-CGFS
```

不要用单次 SSCBM baseline vs D-CGFS 结果替代强基线表。

### 7.3 随机种子

强基线结果使用 5 个 seed：

```text
seed = 0, 1, 2, 3, 4
```

### 7.4 评价指标

必须解释并报告以下指标：

| 指标 | 含义 |
| --- | --- |
| Overall / overall_a_acc | 全部测试样本上的类别预测准确率。 |
| Concept / overall_c_acc | 全部测试样本、全部概念上的概念预测准确率。 |
| Macro-F1 | 类别 F1 的宏平均，减轻类别不平衡影响。 |
| Balanced Accuracy | 类别召回率平均值，反映均衡识别能力。 |
| Worst-class Accuracy | 测试集中表现最差类别准确率，反映尾部风险。 |
| Selected target accuracy | 自动弱势目标类集合上的准确率。 |
| Selected base accuracy | 被选为基座类集合上的准确率，用于检查副作用。 |
| Target-to-base rate | 目标类样本被错分为对应基座类的比例，越低越好。 |

主表可报告 Overall、Macro-F1、Balanced Accuracy、Worst-class Accuracy、Concept Accuracy。正文可补充 target/base 和 target-to-base 分析。

## 8. 主表：Reweighting vs D-CGFS，5 seeds

主文推荐只放 CUB、AwA2、PBC。数值为 mean ± std，单位是百分点。Δ 表示 D-CGFS 减 Reweighting。

| Dataset | Method | Overall | Macro-F1 | Bal. Acc. | Worst | Concept |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CUB | Reweighting | 69.60 ± 0.53 | 69.43 ± 0.61 | 69.70 ± 0.59 | 8.00 ± 6.91 | 90.30 ± 0.25 |
| CUB | D-CGFS | 69.79 ± 0.85 | 69.66 ± 0.85 | 69.90 ± 0.85 | 8.67 ± 6.06 | 90.56 ± 0.08 |
| CUB | Δ | +0.19 | +0.23 | +0.21 | +0.67 | +0.27 |
| AwA2 | Reweighting | 89.88 ± 0.34 | 85.96 ± 0.60 | 85.89 ± 0.82 | 32.64 ± 2.99 | 93.42 ± 0.35 |
| AwA2 | D-CGFS | 90.47 ± 0.27 | 86.50 ± 0.30 | 86.13 ± 0.45 | 30.51 ± 8.59 | 95.93 ± 0.16 |
| AwA2 | Δ | +0.59 | +0.54 | +0.24 | -2.12 | +2.51 |
| PBC | Reweighting | 99.63 ± 0.04 | 99.52 ± 0.06 | 99.56 ± 0.06 | 98.58 ± 0.45 | 93.11 ± 0.20 |
| PBC | D-CGFS | 99.65 ± 0.04 | 99.55 ± 0.06 | 99.56 ± 0.06 | 98.58 ± 0.45 | 93.18 ± 0.59 |
| PBC | Δ | +0.02 | +0.02 | +0.00 | +0.00 | +0.07 |

可直接写进论文的英文解读：

```text
Across CUB, AwA2, and PBC, D-CGFS matches or slightly improves the reweighting baseline in overall accuracy and macro-F1. The improvement is clearest on AwA2, where D-CGFS improves overall accuracy by 0.59 points, macro-F1 by 0.54 points, and concept accuracy by 2.51 points. On CUB, the gains are consistent but small, indicating competitive performance rather than a decisive win. On PBC, where the baseline is already near saturation, D-CGFS preserves reweighting-level task performance while slightly improving macro-F1 and concept accuracy.
```

中文解读：

```text
在 CUB、AwA2 和 PBC 上，D-CGFS 相对 reweighting 在整体准确率和 Macro-F1 上保持或小幅提升。AwA2 的证据最清楚，整体准确率提升 0.59 个百分点，Macro-F1 提升 0.54 个百分点，概念准确率提升 2.51 个百分点。CUB 上提升方向一致但幅度较小，应描述为具有竞争力而非显著胜出。PBC baseline 已接近饱和，D-CGFS 主要证明在不破坏任务性能的情况下仍能保持或略微改善概念预测。
```

### 8.1 CUB 多强基线补充表：5 seeds

来源文件：

```text
paper_tables/cub_broad_baseline_seed_summary.csv
```

该表用于回应“只和 reweighting 比较不够”的审稿质疑。数值为 mean ± std，单位为百分点。

| Method | Overall | Macro-F1 | Bal. Acc. | Worst | Target | Base | T->B | Concept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SSCBM finetune | 69.70 ± 0.60 | 69.53 ± 0.67 | 69.79 ± 0.67 | 10.00 ± 7.07 | 46.72 ± 9.87 | 50.15 ± 4.18 | 8.81 ± 2.50 | 90.28 ± 0.24 |
| Oversampling | 69.10 ± 0.79 | 68.97 ± 0.81 | 69.21 ± 0.84 | 8.00 ± 3.80 | 39.87 ± 5.95 | 48.48 ± 6.41 | 10.92 ± 4.39 | 90.28 ± 0.15 |
| Reweighting / class-balanced CE | 69.60 ± 0.53 | 69.43 ± 0.61 | 69.70 ± 0.59 | 8.00 ± 6.91 | 46.32 ± 9.99 | 49.09 ± 5.09 | 8.82 ± 2.88 | 90.30 ± 0.25 |
| Feature mixup | 69.01 ± 0.83 | 68.93 ± 0.92 | 69.12 ± 0.88 | 7.33 ± 4.35 | 46.21 ± 8.69 | 51.23 ± 8.14 | 9.22 ± 2.39 | 89.69 ± 0.15 |
| D-CGFS main | 69.79 ± 0.85 | 69.66 ± 0.85 | 69.90 ± 0.85 | 8.67 ± 6.06 | 41.84 ± 8.92 | 54.19 ± 7.38 | 12.39 ± 3.57 | 90.56 ± 0.08 |
| D-CGFS best v4 | 69.28 ± 0.63 | 69.10 ± 0.71 | 69.39 ± 0.64 | 6.00 ± 4.35 | 49.22 ± 6.92 | 47.57 ± 2.36 | 8.91 ± 3.29 | 90.32 ± 0.15 |

注意：`Reweighting` 与 `Class-balanced loss` 在当前实现中使用同一个类别频次权重交叉熵，因此数值完全一致。论文表格应合并成 `Reweighting / class-balanced CE` 一行，或在表注中说明二者 implementation-equivalent；不要把它们当作两个独立 baseline 计数。

准确解读：

1. `D-CGFS main` 在 CUB 多强基线 5-seed 中取得最高 mean overall accuracy、Macro-F1、Balanced Accuracy 和 Concept Accuracy。
2. `D-CGFS main` 的 selected target accuracy 不是最高，target-to-base rate 也不是最低，说明 target recovery 与 base preservation 仍存在 trade-off。
3. `D-CGFS best v4` selected target accuracy 最高，但整体、Macro-F1、Balanced Accuracy 和 worst-class 不如 main；它适合作为补充 trade-off 变体，不应替代 conservative main method。
4. 该表允许论文把 CUB 结论从“只比 reweighting 小幅提升”加强为“在多个 SSCBM-based imbalance baselines 中取得最好的平均 aggregate/concept 指标”，但仍不能写成显著胜出或所有指标最优。
5. 写作时应说明 reweighting 与 class-balanced CE 是当前代码中的等价实现，不要把它们写成两个独立有效 baseline。

推荐英文写法：

```text
On CUB, D-CGFS main achieves the best mean overall accuracy, macro-F1, balanced accuracy, and concept accuracy among the evaluated SSCBM-based imbalance baselines. The gains are modest, and selected-target recovery remains a trade-off, but this broader comparison shows that the method is not merely tuned against reweighting.
```

推荐中文写法：

```text
在 CUB 多强基线 5-seed 对比中，D-CGFS main 在整体准确率、Macro-F1、Balanced Accuracy 和概念准确率的均值上均为最高。需要注意的是，它的 selected target accuracy 并非最高，target-to-base rate 也不是最低，因此该结果应被解释为 aggregate/concept 指标上的竞争优势，而不是所有弱势类指标的全面胜出。
```

## 9. 7pt：附录或限制性结果

7pt 不建议放入主文强基线主表。可放在 appendix 或 limitation。

| Dataset | Method | Overall | Macro-F1 | Bal. Acc. | Worst | Concept |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 7pt | Reweighting | 61.42 ± 1.50 | 48.70 ± 4.03 | 52.39 ± 4.58 | 30.65 ± 8.86 | 69.24 ± 0.91 |
| 7pt | D-CGFS | 65.62 ± 1.86 | 45.79 ± 3.79 | 45.45 ± 3.79 | 11.11 ± 5.56 | 69.11 ± 1.06 |
| 7pt | D-CGFS + class-balanced loss | 62.53 ± 1.65 | 47.62 ± 3.53 | 49.89 ± 3.61 | 21.11 ± 7.24 | 69.17 ± 0.99 |
| 7pt | D-CGFS Δ vs Reweighting | +4.20 | -2.91 | -6.94 | -19.54 | -0.14 |
| 7pt | D-CGFS + CB Δ vs Reweighting | +1.11 | -1.08 | -2.50 | -9.54 | -0.08 |
| 7pt | D-CGFS + CB Δ vs D-CGFS | -3.09 | +1.83 | +4.44 | +10.00 | +0.06 |

必须这样解释：

```text
On 7-point, D-CGFS improves overall accuracy but degrades macro-F1, balanced accuracy, and worst-class accuracy compared with reweighting. Adding class-balanced task loss partially mitigates this failure mode: compared with the original D-CGFS, it improves macro-F1 by 1.83 points, balanced accuracy by 4.44 points, and worst-class accuracy by 10.00 points. However, it still remains below reweighting on the class-balanced metrics. Therefore, 7-point should be discussed as a limitation with partial mitigation evidence, rather than as primary evidence of superiority.
```

中文解释：

```text
在 7pt 上，D-CGFS 相比 reweighting 提升整体准确率，但降低 Macro-F1、Balanced Accuracy 和 worst-class accuracy。加入 class-balanced task loss 后，相比原始 D-CGFS，Macro-F1 提升 1.83 个百分点，Balanced Accuracy 提升 4.44 个百分点，worst-class accuracy 提升 10.00 个百分点，说明类别均衡约束确实能部分缓解失败模式。但该修复仍低于 reweighting 的类别均衡指标，因此 7pt 仍应作为 limitation / appendix，而不能作为主文“全面超过强基线”的证据。
```

## 10. 每个数据集的准确叙事

### 10.1 CUB

相对 reweighting 的事实：

- Overall：69.60 -> 69.79，+0.19。
- Macro-F1：69.43 -> 69.66，+0.23。
- Balanced Accuracy：69.70 -> 69.90，+0.21。
- Worst-class Accuracy：8.00 -> 8.67，+0.67。
- Concept Accuracy：90.30 -> 90.56，+0.27。

结论边界：

- 可以说 D-CGFS matches or slightly improves reweighting。
- 可以说 D-CGFS main 在 CUB 多强基线 5-seed 中取得最高 mean overall、Macro-F1、Balanced Accuracy 和 Concept Accuracy。
- 不能说 D-CGFS 显著超过所有强基线，因为提升幅度较小且标准差有重叠。
- 不能说 selected target recovery 全面最好，因为 `D-CGFS best v4`、finetune 和 reweighting 的 selected target accuracy 更高。
- CUB 的价值是证明概念引导合成在强 baseline 下仍保持竞争力，并在 aggregate/concept 指标上形成最强均值结果。

### 10.2 AwA2

事实：

- Overall：89.88 -> 90.47，+0.59。
- Macro-F1：85.96 -> 86.50，+0.54。
- Balanced Accuracy：85.89 -> 86.13，+0.24。
- Worst-class Accuracy：32.64 -> 30.51，-2.12。
- Concept Accuracy：93.42 -> 95.93，+2.51。

结论边界：

- AwA2 是最清楚的正证据。
- 可以强调 overall、macro-F1 和 concept accuracy 提升。
- 不能说 worst-class 也提升；它下降且波动较大。

### 10.3 PBC

事实：

- Overall：99.63 -> 99.65，+0.02。
- Macro-F1：99.52 -> 99.55，+0.02。
- Balanced Accuracy：99.56 -> 99.56，基本持平。
- Worst-class Accuracy：98.58 -> 98.58，持平。
- Concept Accuracy：93.11 -> 93.18，+0.07。

结论边界：

- PBC 已近饱和。
- 不能夸大提升。
- 应强调 D-CGFS 不破坏高性能模型，并保持或略微改善任务/概念指标。

### 10.4 7pt

事实：

- Overall：61.42 -> 65.62，+4.20。
- Macro-F1：48.70 -> 45.79，-2.91。
- Balanced Accuracy：52.39 -> 45.45，-6.94。
- Worst-class Accuracy：30.65 -> 11.11，-19.54。
- Concept Accuracy：69.24 -> 69.11，-0.14。

结论边界：

- 只能说 D-CGFS 提升 overall。
- 必须承认类别均衡指标变差。
- 必须放 limitation / appendix。

## 11. 可解释性、消融和补充实验

本节包含写论文时需要的补充实验。主结论仍以第 8 节的 5-seed `Reweighting vs D-CGFS` 为准；本节用于解释为什么方法设计合理、方法有什么可追踪性、以及 7pt 的边界在哪里。

### 11.1 CUB 主组件消融

来源文件：

```text
paper_tables/main_component_ablation.csv
```

该消融是 CUB 上的主组件诊断，用于解释 pair-topk、base preservation 和最终主配置的作用。数值单位为百分点。

| Method | Overall | Concept | Macro-F1 | Bal. Acc. | Worst | Target | Base | T->B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SSCBM baseline | 57.80 | 89.72 | 57.23 | 57.99 | 0.00 | 19.29 | 82.91 | 48.57 |
| no confidence / pair quality filtering | 65.62 | 89.38 | 65.58 | 65.67 | 6.67 | 43.57 | 66.67 | 16.43 |
| pair-topk without base preservation | 65.98 | 89.36 | 65.97 | 65.99 | 6.67 | 44.29 | 66.67 | 12.86 |
| pair-topk + weak base preservation w005 | 66.02 | 89.41 | 65.90 | 66.03 | 6.67 | 42.86 | 71.79 | 17.14 |
| pair-topk + base preservation w015 | 65.74 | 89.46 | 65.72 | 65.80 | 6.67 | 44.29 | 77.78 | 17.86 |
| main target_score_w015 + base preservation | 65.65 | 89.49 | 65.65 | 65.72 | 10.00 | 42.86 | 77.78 | 20.71 |

消融应这样解释：

1. 所有 D-CGFS 变体相对 SSCBM baseline 都明显改善 CUB 的 overall、Macro-F1、Balanced Accuracy 和 selected target accuracy。
2. Pair-topk without base preservation 的 target-to-base rate 最低，但 base accuracy 从 82.91 降到 66.67，说明只推 target 会损伤相似 base 类。
3. Base preservation w015 将 base accuracy 恢复到 77.78，同时保持较高 target accuracy。
4. 最终主方法 `target_score_w015 + base preservation` 不是单一指标最优，而是在 target 提升、base 保护、worst-class 和概念稳定之间折中；尤其 worst-class accuracy 达到 10.00，是该表中最高。

不要把该表解释为“最终主方法在所有消融指标上最优”。正确解释是：最终主方法是综合 tradeoff 最合理的配置。

### 11.2 CUB 可解释性分析

来源文件：

```text
paper_tables/cub_main_explainability.csv
```

#### 概念准确率

| Metric | Baseline | D-CGFS | Delta |
| --- | ---: | ---: | ---: |
| overall concept accuracy | 0.8972 | 0.8949 | -0.0023 |
| target concept accuracy | 0.9054 | 0.9104 | +0.0050 |
| target discriminative concept accuracy | 0.2164 | 0.3110 | +0.0945 |

解释：

1. 整体概念准确率略降。
2. 弱势目标类概念准确率略升。
3. 弱势目标类判别概念准确率明显提升，从 21.64% 到 31.10%。

可写结论：

```text
D-CGFS does not simply improve all concepts. Instead, it primarily strengthens the target-discriminative concepts that define the target-base decision boundary.
```

#### Heatmap / mask 质量

| Metric | Baseline | D-CGFS | Delta |
| --- | ---: | ---: | ---: |
| heatmap entropy | 0.9308 | 0.9399 | +0.0090 |
| mask compactness | 0.1143 | 0.1071 | -0.0071 |
| bbox energy ratio | 0.6228 | 0.5983 | -0.0244 |

解释必须谨慎：

1. Heatmap 指标没有全面改善。
2. D-CGFS 的主要收益不是更紧凑的 spatial localization。
3. 不能声称 concept heatmaps 全面提升。

可写结论：

```text
D-CGFS mainly improves discriminative concept prediction and task-level behavior; spatial heatmap compactness is not consistently improved.
```

#### 概念干预

| Metric | Baseline | D-CGFS | Delta |
| --- | ---: | ---: | ---: |
| original target accuracy | 0.1929 | 0.4286 | +0.2357 |
| intervention accuracy | 0.7786 | 0.8143 | +0.0357 |
| intervention gain | 0.5857 | 0.3857 | -0.2000 |

解释：

1. 未干预目标类准确率大幅提升。
2. 干预后准确率也提升。
3. intervention gain 下降不是坏事，主要因为 D-CGFS 后未干预准确率已经更高，留给人工干预的提升空间变小。

可写结论：

```text
After D-CGFS, the model relies less on external intervention to reach higher weak-target accuracy, suggesting that discriminative concept evidence has been partially internalized.
```

### 11.3 论文级可视化

来源目录：

```text
paper_figures/
```

主要文件：

```text
paper_figures/cub_pair0_evidence_chain.png
paper_figures/cub_pair1_evidence_chain.png
paper_figures/cub_pair2_evidence_chain.png
paper_figures/cub_pair3_evidence_chain.png
paper_figures/cub_pair4_evidence_chain.png
paper_figures/cub_pair_visualization_index.csv
paper_figures/cub_synthetic_quality_distribution.png
paper_figures/cub_visual_quality_summary.csv
```

这些图可以用于展示：

1. D-CGFS 的每个合成样本来自明确的 target-base pair。
2. 每个 pair 有明确的判别概念集合 `D`。
3. 合成区域由概念响应 mask 决定。
4. 质量筛选记录 concept_delta、target probability、base probability。
5. 因此 D-CGFS 比普通 reweighting 更可追踪：可以追踪“增强了哪个目标类、借用了哪个基座类、注入了哪些判别概念”。

注意：这些图是 feature-space synthesis 的证据链可视化，不能写成真实合成图像或 photorealistic generated samples。可用术语：

- evidence-chain visualization
- feature-space synthesis visualization
- diagnostic pixel proxy

不要使用：

- generated synthetic images
- photorealistic synthesized samples
- image generation results

### 11.4 7pt 相对 SSCBM baseline 的补充稳定性

来源文件：

```text
paper_tables/7pt_seed_sweep_summary.csv
```

这是较早的 `SSCBM baseline vs D-CGFS` 3-seed 结果，不是强 reweighting baseline。它可以作为补充稳定性材料，但不能替代第 9 节的 5-seed reweighting limitation。

| Metric | SSCBM mean | D-CGFS mean | Delta |
| --- | ---: | ---: | ---: |
| overall accuracy | 62.28 | 64.98 | +2.70 |
| concept accuracy | 69.03 | 68.69 | -0.33 |
| Macro-F1 | 42.37 | 44.03 | +1.66 |
| Balanced Accuracy | 43.06 | 44.01 | +0.95 |
| Worst-class Accuracy | 9.26 | 7.41 | -1.85 |
| selected target accuracy | 62.28 | 64.98 | +2.70 |
| selected base accuracy | 68.85 | 72.11 | +3.26 |
| target-to-base rate | 23.88 | 23.38 | -0.51 |

正确解释：

```text
Compared with the plain SSCBM baseline, D-CGFS shows average gains on 7-point in overall accuracy, macro-F1, balanced accuracy, and selected target accuracy. However, compared with the stronger reweighting baseline, D-CGFS hurts macro-F1, balanced accuracy, and worst-class accuracy. Therefore, 7-point should still be written as a limitation under the strong-baseline setting.
```

### 11.5 7pt 标注比例敏感性

来源文件：

```text
paper_tables/7pt_labeled_ratio_sweep.csv
```

该实验比较 `SSCBM baseline vs D-CGFS`，不是 reweighting baseline。它用于说明 D-CGFS 在不同 labeled ratio 下相对 SSCBM 仍有收益，但不改变 7pt 强基线 limitation。

| Labeled ratio | Metric | SSCBM | D-CGFS | Delta |
| --- | --- | ---: | ---: | ---: |
| 0.05 | overall accuracy | 67.09 | 70.38 | +3.29 |
| 0.05 | concept accuracy | 68.78 | 68.33 | -0.45 |
| 0.05 | Macro-F1 | 49.02 | 55.36 | +6.34 |
| 0.05 | Balanced Accuracy | 48.03 | 52.22 | +4.19 |
| 0.05 | Worst-class Accuracy | 21.95 | 27.78 | +5.83 |
| 0.05 | target-to-base rate | 25.06 | 22.28 | -2.78 |
| 0.20 | overall accuracy | 57.47 | 65.82 | +8.35 |
| 0.20 | concept accuracy | 71.41 | 72.83 | +1.43 |
| 0.20 | Macro-F1 | 39.20 | 44.67 | +5.47 |
| 0.20 | Balanced Accuracy | 37.80 | 46.26 | +8.46 |
| 0.20 | Worst-class Accuracy | 9.76 | 11.11 | +1.36 |
| 0.20 | target-to-base rate | 33.92 | 22.78 | -11.14 |

正确解释：

1. 相对 SSCBM baseline，D-CGFS 在 7pt 的 0.05 和 0.20 labeled ratio 下均提升 overall、Macro-F1、Balanced Accuracy 和 target accuracy。
2. 0.20 baseline 低于 0.10/0.05，说明该数据集划分和训练波动明显；不要写成单调 labeled-ratio 规律。
3. 这只是敏感性补充，不改变“7pt 在 reweighting 强基线下是 limitation”的结论。

### 11.6 CUB 相对 SSCBM baseline 的早期多 seed 稳定性

来源文件：

```text
paper_tables/cub_seed_sweep_summary.csv
paper_tables/seed_statistics_with_ci.csv
```

这是较早的 `SSCBM baseline vs D-CGFS` 3-seed 结果。它可以作为补充稳定性分析，但主结论应以第 8 节 5-seed reweighting 表为准。

| Metric | SSCBM mean | D-CGFS mean | Delta |
| --- | ---: | ---: | ---: |
| overall accuracy | 65.17 | 68.59 | +3.42 |
| concept accuracy | 91.05 | 90.19 | -0.86 |
| Macro-F1 | 64.80 | 68.50 | +3.70 |
| Balanced Accuracy | 65.27 | 68.66 | +3.39 |
| Worst-class Accuracy | 4.44 | 5.56 | +1.11 |
| selected target accuracy | 36.72 | 47.24 | +10.53 |
| selected base accuracy | 65.66 | 63.42 | -2.24 |
| target-to-base rate | 22.74 | 13.45 | -9.29 |

`seed_statistics_with_ci.csv` 中只计算了 t-statistic 和 95% CI 区间，没有精确 p-value。论文中不要写显著性 p-value，除非另外计算。

### 11.7 CUB 单次强 baseline 上下文

来源文件：

```text
paper_tables/final_strong_baseline_context.csv
```

这是 CUB 单次 seed 的强 baseline 上下文，不能替代第 8 节 5-seed 主表，但可用于讨论为什么只看 SSCBM baseline 不够。

| Method | Overall | Macro-F1 | Bal. Acc. | Worst | Target | Base | T->B | Concept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SSCBM baseline | 57.80 | 57.23 | 57.99 | 0.00 | 19.29 | 82.91 | 48.57 | 89.72 |
| SSCBM finetune | 66.76 | 66.62 | 66.87 | 3.33 | 56.43 | 71.79 | 16.43 | 89.56 |
| Oversampling | 66.48 | 66.06 | 66.53 | 13.33 | 50.71 | 64.10 | 10.71 | 89.51 |
| Reweighting / class-balanced CE | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| Feature mixup | 66.69 | 66.65 | 66.87 | 3.33 | 57.14 | 68.38 | 15.00 | 88.92 |
| D-CGFS target_score_w015 | 65.65 | 65.65 | 65.72 | 10.00 | 42.86 | 77.78 | 20.71 | 89.49 |

正确解释：

1. 单次 CUB 强 baseline 中，D-CGFS 不超过 reweighting 的 overall/Macro-F1。
2. D-CGFS 的价值不是单次分数最高，而是概念引导、target-base 可追踪、worst-class 改善和可解释增强机制。
3. 这也是为什么论文主结论应使用 5-seed `Reweighting vs D-CGFS`，而不是只用单次 SSCBM baseline 或单次强 baseline。

### 11.8 消融可围绕的模块

消融和分析可以围绕以下模块组织：

- target-base pair discovery。
- discriminative concept selection。
- concept-guided spatial fusion。
- pair-wise top-k filtering。
- base preservation。

如果大模型需要写更多消融，不得编造不存在的数字；只能使用本节列出的表格或项目中明确存在的 CSV。

## 12. 相关工作应该覆盖

建议 Related Work 分成四类：

1. Concept Bottleneck Models and Semi-supervised CBMs
   - 概念瓶颈模型。
   - 半监督概念学习。
   - 概念解释与概念干预。

2. Long-tailed / Imbalanced Recognition
   - reweighting。
   - resampling。
   - class-balanced loss；注意当前实现中它与 reweighting 等价，论文应合并或加表注。
   - hard example mining。

3. Feature-space Augmentation
   - MixUp/CutMix 的限制。
   - feature interpolation。
   - representation-level augmentation。

4. Concept-guided or Interpretable Data Augmentation
   - 用概念指导增强。
   - 可解释样本生成。
   - target-base confusion aware augmentation。

注意：不要把 D-CGFS 写成 GAN/diffusion/image generation 方法。它是 feature-space synthesis。

## 13. Abstract 推荐内容

英文 abstract 应包含：

1. SSCBM 在概念可解释性上有优势，但弱势类仍会被相似强势类混淆。
2. 现有 reweighting 改变损失权重，但不能补充缺失的判别概念证据。
3. D-CGFS 自动发现 target-base confusion，选择判别概念，定位概念区域，在特征空间合成 target-consistent samples。
4. Pair-wise top-k filtering 和 base preservation 控制合成质量和副作用。
5. 5-seed 强基线结果：CUB 多强基线下 D-CGFS main 的 aggregate/concept 均值最好；AwA2 相对 reweighting 收益最清楚；PBC 近饱和；7pt 是 limitation，class-balanced 修复只能部分缓解。

不能在 abstract 中写：

- “D-CGFS consistently outperforms reweighting on all datasets.”
- “D-CGFS solves imbalance learning.”
- “D-CGFS significantly improves every weak class.”

可用 abstract 草稿：

```text
Semi-supervised concept bottleneck models provide human-interpretable intermediate concepts, but they can still suffer from class imbalance and target-base confusion in fine-grained recognition. Standard reweighting improves the training objective but does not introduce new discriminative concept evidence for weak classes. We propose D-CGFS, a discriminative concept-guided feature synthesis method that turns the internal concept structure of an SSCBM into a weak-class augmentation mechanism. D-CGFS automatically identifies weak target classes and semantically compatible base classes, selects target-discriminative concepts, localizes their concept-responsive regions, and synthesizes target-consistent feature samples by injecting discriminative target evidence into base structural features. Pair-wise top-k filtering and base preservation are used to control synthesis quality and reduce side effects on base classes. Across five random seeds, D-CGFS achieves the best mean overall accuracy, macro-F1, balanced accuracy, and concept accuracy among evaluated SSCBM-based imbalance baselines on CUB, and matches or slightly improves reweighting on AwA2 and PBC, with the clearest gains on AwA2 in overall accuracy, macro-F1, and concept accuracy. Results on 7-point reveal a limitation: D-CGFS improves overall accuracy but hurts class-balanced metrics; adding class-balanced loss partially mitigates but does not eliminate this gap. These results position D-CGFS as a complementary, interpretable feature-space augmentation strategy for concept bottleneck models.
```

## 14. Introduction 推荐逻辑

Introduction 可以按以下顺序写：

1. CBM/SSCBM 提供可解释概念，但可解释性不自动解决不平衡。
2. 细粒度类别中的 weak target class 往往不是随机错，而是被相似 base class 吸走。
3. Reweighting/resampling 有用但不生成新的判别概念证据。
4. SSCBM 内部已经有概念原型、概念响应和混淆结构，可以反过来指导增强。
5. D-CGFS 的核心是从 target-base confusion 中提取判别概念，在 feature space 合成 target-consistent samples。
6. 实验表明它不是替代所有 imbalance baseline，而是补充 reweighting：CUB 多强基线下 aggregate/concept 均值最好，AwA2 相对 reweighting 收益最清楚，PBC 近饱和，7pt 暴露限制且 class-balanced 修复只能部分缓解。

Contributions 建议写 3 点：

```text
1. We introduce D-CGFS, a concept-guided feature-space synthesis framework for imbalanced semi-supervised concept bottleneck models.
2. We propose a target-base confusion-aware pipeline that automatically selects weak target classes, compatible base classes, target-discriminative concepts, and concept-responsive synthesis regions.
3. We evaluate D-CGFS across five seeds against reweighting on multiple datasets and against multiple SSCBM-based imbalance baselines on CUB, showing the best mean aggregate/concept metrics on CUB, clear gains over reweighting on AwA2, near-saturated behavior on PBC, and a partially mitigated but unresolved limitation on 7-point.
```

## 15. Method 章节建议结构

Method 可写成：

### 15.1 Problem Formulation

- 输入图像 `x`。
- 概念标签 `c`，类别标签 `y`。
- SSCBM 学习 `p(c|x)` 和 `p(y|c)`。
- 目标是在不平衡/弱势类场景中增强目标类。

### 15.2 Weak Target and Base Class Discovery

- 使用 per-class accuracy、confusion、visual prototype、concept prototype。
- 选择 target-base pair。

### 15.3 Discriminative Concept Selection

- 原型差 `gap_k`。
- Top-K positive gap concepts。

### 15.4 Concept-guided Feature Synthesis

- 概念区域 mask。
- feature fusion 公式。
- 说明是 feature-space synthesis。

### 15.5 Pair-wise Quality Filtering

- score 公式。
- pair top-k。
- 当前 `lambda_t=0.15`，`lambda_b=0.05`。

### 15.6 Balanced Training with Base Preservation

- 冻结 feature extractor。
- 训练后半部分。
- base preservation teacher loss。

## 16. Experiments 章节建议结构

Experiments 可写成：

### 16.1 Experimental Setup

- 数据集：CUB、AwA2、PBC、7pt。
- 跨数据集 baseline：SSCBM + reweighting。
- CUB 补充 baseline：SSCBM finetune、oversampling、reweighting / class-balanced CE、feature mixup、D-CGFS best v4。注意 reweighting 和 class-balanced CE 当前实现等价，应合并报告。
- Seeds：0-4。
- Metrics：Overall、Macro-F1、Balanced Acc、Worst、Concept。

### 16.2 Main Results Against Reweighting

放主表：CUB/AwA2/PBC。

### 16.3 Dataset-wise Analysis

- CUB：multi-baseline aggregate/concept best mean, but selected-target trade-off remains。
- AwA2：clearest positive evidence。
- PBC：near-saturated, no degradation。

### 16.4 Limitation on 7-point

放 7pt 小表或 appendix 引用。

### 16.5 Explainability / Qualitative Analysis

写 target-base pair、判别概念、concept mask、quality filtering 的可追踪性。

## 17. Limitations 必须包含

Limitations 至少写：

1. D-CGFS 不是 universal replacement for reweighting 或所有 imbalance baselines。
2. 7pt 上虽然 overall 提升，但 macro-F1、balanced accuracy、worst-class accuracy 明显下降；class-balanced loss 能部分恢复这些指标，但仍低于 reweighting。
3. 合成质量依赖 baseline SSCBM 的概念预测和概念区域响应；若 baseline 概念不可靠，合成可能引入噪声。
4. 当前方法在 feature space 合成，不生成真实图像；像素可视化仅用于诊断，不能作为 photorealistic evidence。
5. 小型医学数据集可能需要更强的 class-balanced constraints 或 target/base tradeoff 控制。

可用英文段落：

```text
D-CGFS has several limitations. First, it should not be interpreted as a universal replacement for imbalance-learning baselines such as reweighting. Its main advantage is to provide concept-guided, traceable feature-space augmentation. Second, on 7-point, D-CGFS improves overall accuracy but reduces macro-F1, balanced accuracy, and worst-class accuracy. Adding class-balanced task loss partially recovers these metrics but remains below reweighting, indicating that small medical datasets require stronger class-balancing constraints. Third, the quality of synthesized features depends on the reliability of the underlying SSCBM concept predictions and concept-response maps. Finally, D-CGFS synthesizes intermediate features rather than photorealistic images; pixel-level visualizations are diagnostic tools rather than generated image samples.
```

## 18. Conclusion 推荐内容

Conclusion 应收束到：

```text
D-CGFS turns the concept structure of an SSCBM into an interpretable weak-class augmentation mechanism. By modeling target-base confusion, selecting discriminative concepts, localizing concept regions, and synthesizing target-consistent features, it complements reweighting with concept-grounded feature evidence. Five-seed results show the best mean aggregate and concept metrics among evaluated SSCBM-based imbalance baselines on CUB, clear gains over reweighting on AwA2, and near-saturated performance on PBC, while 7-point exposes the need for stronger class-balanced constraints in small medical datasets. A class-balanced D-CGFS variant partially mitigates this 7-point failure mode but does not remove it.
```

中文结论：

```text
D-CGFS 将 SSCBM 的概念解释能力转化为弱势类增强能力。通过自动发现 target-base confusion、选择判别概念、定位概念区域并在特征空间合成目标类证据，它在 CUB 多强基线下取得最好的 aggregate/concept 均值，在 AwA2 上相对 reweighting 收益最清楚，并在近饱和 PBC 上保持性能，但在 7pt 上暴露出类别均衡不足的限制。D-CGFS + class-balanced loss 能部分缓解该失败模式，但不能消除。
```

## 19. 可引用的项目文件

这些文件是本事实包的来源或补充材料：

```text
paper_tables/reweight_dcgfs_paper_tables.md
paper_tables/reweight_dcgfs_main_table.tex
paper_tables/reweight_dcgfs_seed_detail.csv
paper_tables/reweight_dcgfs_seed_summary.csv
paper_tables/reweight_dcgfs_seed_delta_summary.csv
paper_tables/cub_broad_baseline_seed_detail.csv
paper_tables/cub_broad_baseline_seed_summary.csv
paper_tables/7pt_balancing_repair_seed_detail.csv
paper_tables/7pt_balancing_repair_seed_summary.csv
paper_tables/7pt_balancing_repair_seed_delta_summary.csv
paper_tables/paper_draft_materials.md
baseline/current_idea_D-CGFS.md
README.md
step1_generate_mapping.py
step2_synthesize_data.py
step3_balance_training.py
step4_final_evaluation.py
find_weak_classes.py
```

## 20. 禁止大模型自行添加的内容

除非另有数据支持，否则不要添加：

1. 显著性检验 p-value。
2. 未运行过的 baseline，例如 LDAM、focal loss、BBN、MiSLAS 等具体数字。
3. 未验证的数据集结果。
4. 真实图像生成质量评价。
5. “state-of-the-art” 声称。
6. “所有指标均提升” 声称。
7. “7pt 证明方法在医学数据上全面有效” 声称。

如果需要写相关工作，可以引用通用方向，但不要编造具体实验对比数字。

## 21. 最终论文主张

最终主张应控制在以下范围：

```text
D-CGFS is an interpretable, concept-guided feature-space augmentation method for SSCBMs. It complements reweighting by synthesizing target-consistent feature evidence based on target-base confusion and discriminative concepts. Across five seeds, D-CGFS achieves the best mean aggregate and concept metrics among evaluated SSCBM-based imbalance baselines on CUB, clearly improves over reweighting on AwA2, and preserves near-saturated performance on PBC. Its failure mode on 7-point shows that small medical datasets require stronger class-balancing constraints; class-balanced D-CGFS partially mitigates but does not eliminate this issue.
```

对应中文：

```text
D-CGFS 是一种面向 SSCBM 的可解释概念引导特征空间增强方法。它通过 target-base confusion 和判别概念合成目标类一致的特征证据，从而补充 reweighting 只改变损失权重的不足。五随机种子结果显示，D-CGFS 在 CUB 多强基线中取得最好的 aggregate/concept 均值，在 AwA2 上相对 reweighting 提升最明确，并在 PBC 上保持近饱和性能；7pt 上的失败模式说明小型医学数据集还需要更强的类别均衡约束，class-balanced D-CGFS 只能部分缓解这一问题。
```
