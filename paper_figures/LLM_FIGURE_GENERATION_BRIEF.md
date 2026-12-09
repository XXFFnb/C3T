# D-CGFS 论文图生成事实包

> 用途：把本文件交给大模型或绘图代理，用于准确生成 D-CGFS AAAI 2027 论文所需图。  
> 来源：`paper_figures/D-CGFS_AAAI2027_论文图配置方案.docx`、本项目真实 CSV、图片、脚本和实验结果。  
> 硬性要求：不得编造实验数值、不得把 feature-space synthesis 画成图像生成、不得把 concept-responsive region 画成像素级分割。

## 0. 总体图表配置

正文建议使用 4 幅图：

| 编号 | 内容 | 位置 | 状态 |
| --- | --- | --- | --- |
| Figure 1 | 问题动机与核心思想 | Introduction，Contributions 前 | 需要新绘制 schematic |
| Figure 2 | D-CGFS 完整方法框架 | Method 开头 | 需要新绘制 framework |
| Figure 3 | CUB target-base 证据链 | Experiments / Explainability Analysis | 有素材，需重组 |
| Figure 4 | Pair-wise 质量筛选机制 | Experiments / Quality Filtering Analysis | 有数据，需重绘 |

主结果和消融优先使用表格，不要画成大图：

| 表格 | 内容 | 来源 |
| --- | --- | --- |
| Table 1 | CUB/AwA2/PBC 五随机种子 Reweighting vs D-CGFS | `paper_tables/reweight_dcgfs_main_table.tex` |
| Table 2 | CUB 主组件消融 | `paper_tables/main_component_ablation.csv` |
| Table 3 | 概念预测与干预分析 | `paper_tables/cub_main_explainability.csv` |
| Small Table | 7pt 限制性结果 | `paper_tables/reweight_dcgfs_paper_tables.md` |

## 1. 全局视觉与术语要求

### 1.1 必须使用的术语

- `feature-space synthesis`
- `synthesized feature-space sample`
- `intermediate synthetic feature`
- `concept-responsive region`
- `target-base confusion`
- `discriminative concepts`
- `pair-wise top-k filtering`
- `base preservation`

### 1.2 禁止使用的术语

- `generated image`
- `photorealistic synthesized sample`
- `segmentation mask`
- `object segmentation`
- `image generation result`
- `CutMix generated sample`

### 1.3 颜色编码

| 颜色 | 含义 |
| --- | --- |
| 红色 | target evidence / target-discriminative concept evidence |
| 蓝色 | base structure / base feature |
| 绿色 | retained synthetic features / selected pair-topk samples |
| 灰色 | frozen baseline / reference / unchanged modules |

### 1.4 箭头编码

| 箭头 | 含义 |
| --- | --- |
| 实线箭头 | 训练或特征数据流 |
| 虚线箭头 | 统计、诊断、原型、混淆信息流 |
| 雪花图标 | 冻结模块 |
| 高亮边框 | 训练时更新的模块 |

## 2. Figure 1：问题动机与核心思想

### 2.1 目标

让审稿人立即理解：

1. SSCBM 中弱势 target 类会被语义相似 base 类吸收。
2. Reweighting 只提高已有样本权重，不能补充缺失的判别概念证据。
3. D-CGFS 使用 base structural feature 作为结构载体，注入 target-discriminative concept evidence，得到 target-consistent feature-space sample。

### 2.2 放置位置

Introduction 前两至三段之后、Contributions 之前。建议双栏横跨图。

### 2.3 版式

三面板横向结构：

```text
(a) Target-base confusion in SSCBM
(b) Limitation of reweighting
(c) D-CGFS concept-guided feature synthesis
```

### 2.4 Panel (a)：Target-base confusion in SSCBM

画面内容：

- 左侧：简化 SSCBM 流程 `Image -> Visual Features -> Concepts -> Class Prediction`。
- 右侧：二维 schematic concept-feature space。
- target 类样本稀疏且靠近 base 类边界，部分 target 点被预测为 base。
- base 类样本较密集，形成相邻决策区域。

可用示例类别：

```text
California Gull -> Herring Gull
```

必须标注：

```text
Schematic illustration, not a real 2-D embedding.
```

不得虚构具体准确率或样本数量。

### 2.5 Panel (b)：Limitation of reweighting

画面内容：

- target 样本点加粗或权重标记变大。
- 但 target 样本覆盖范围不变。
- 决策边界附近仍缺少判别概念证据。

核心说明文字：

```text
Reweighting strengthens existing samples but does not supply missing concept evidence.
```

必须表达三点：

1. 不产生新的目标类特征。
2. 不增加缺失的判别概念。
3. 不能直接修复 target-base 决策边界。

### 2.6 Panel (c)：D-CGFS

画面内容：

```text
Base structural feature + Target-discriminative concept evidence
    -> Target-consistent feature-space sample
```

视觉表达：

- base structure 用蓝色 feature map。
- target-discriminative evidence 用红色局部高亮。
- synthesized feature-space sample 用绿色边框或绿色点。
- 合成后样本在概念空间中向 target 区域移动。
- 旁边放 base preservation 小约束，表示避免 base 类漂移。

禁止：

- 不要画真实拼贴合成图像。
- 不要写 generated image。
- 不要把 D-CGFS 画成 GAN/diffusion。

### 2.7 Figure 1 图注

```text
Figure 1: Motivation of D-CGFS. Reweighting increases the influence of existing weak-class samples but cannot expand their coverage in the concept-feature space. D-CGFS instead identifies target-base confusion and synthesizes target-consistent features by combining reusable base structure with target-discriminative concept evidence.
```

## 3. Figure 2：D-CGFS 完整方法框架

### 3.1 目标

展示完整数据流、诊断信息流、冻结/更新模块、特征合成、pair-wise top-k 和 base-preserved training。

### 3.2 放置位置

Method 开头，Problem Formulation 之后，各模块详细介绍之前。建议双栏横跨图。

### 3.3 总体布局

从左到右，分两阶段：

```text
Stage I: Baseline diagnosis and feature synthesis
Stage II: Base-preserved model training
```

### 3.4 模块 A：Baseline SSCBM

输入：

```text
image x, concept annotation c, class label y
```

内部结构：

```text
Pre-concept feature extractor -> Concept predictor -> Concept representation -> Class predictor
```

输出给后续模块的信息：

- visual features
- concept probabilities
- concept prototypes
- concept-response maps
- confusion matrix

视觉要求：

- `pre-concept feature extractor` 后续训练中冻结，用雪花标记。
- baseline diagnosis 输出用虚线箭头。

### 3.5 模块 B：Weak target discovery

输入：

- per-class accuracy
- confusion matrix
- visual prototypes
- concept prototypes

输出：

```text
Y_target
```

必须标注：

```text
Automatically discovered, not manually specified.
```

### 3.6 模块 C：Target-base pair selection

对每个目标类 `y_t` 选择语义兼容且存在混淆关系的基座类 `y_b`。

公式：

```text
S(y_t,y_b)=αS_conf+βS_vis+γS_con
```

可以放真实示例：

```text
California Gull -> Herring Gull
```

### 3.7 模块 D：Discriminative concept discovery

展示 target concept prototype、base concept prototype 和差值向量。

公式：

```text
g_k = p_t^(k) - p_b^(k)
D(t,b) = TopK_{g_k>0}(g_k)
```

视觉表达：

- target prototype 用红色条。
- base prototype 用蓝色条。
- positive gap 的 Top-K 概念高亮。

### 3.8 模块 E：Concept-responsive localization

展示 target/base feature maps 和 concept-response maps。

公式：

```text
M_D(i,j)=max_{k∈D} H_k(i,j)
```

必须标注：

```text
Concept-responsive region, not object segmentation.
```

### 3.9 模块 F：Gated feature synthesis

这是 Figure 2 的视觉中心。

公式：

```text
F_syn = F_b⊙(1-M_b) + Fuse(F_b⊙M_b, F_t^D, G_D)
```

输出必须标为：

```text
Synthesized feature-space sample
```

不得标为：

```text
Generated image
```

### 3.10 模块 G：Pair-wise top-k filtering

展示每个 target-base pair 内生成多个候选 feature，独立排序选 Top-k。

质量分数：

```text
q = Δ_concept + λ_t log P(y_t|F_syn) - λ_b log P(y_b|F_syn)
```

当前主配置：

```text
λ_t = 0.15
λ_b = 0.05
pair_topk = 500
```

必须写：

```text
Ranking is performed independently within each target-base pair.
```

### 3.11 模块 H：Base-preserved training

训练输入：

- original samples
- retained synthetic target features

训练机制：

- 冻结 baseline reference 约束 base-class prediction drift。
- 更新 SSCBM 后半部分。

损失可简写：

```text
L = L_original + L_synthetic + λ_cL_concept + λ_pL_proto + λ_bL_preserve
```

注意：图中可写 `frozen baseline reference`，不建议突出 `teacher` 一词。

### 3.12 Figure 2 图注

```text
Figure 2: Overview of D-CGFS. The baseline SSCBM is first used to identify weak target classes, semantically compatible base classes, and target-discriminative concepts. Concept-responsive regions guide feature-space synthesis, after which candidates are ranked independently within each target-base pair. The retained features are used to update the latter part of the SSCBM, while a frozen baseline reference constrains prediction drift on base-class samples.
```

## 4. Figure 3：CUB target-base 证据链

### 4.1 目标

证明 D-CGFS 的增强过程可追踪：

- 增强哪个目标类。
- 借用哪个基座类。
- 使用哪些判别概念。
- 为什么该候选被 pair-wise top-k 保留。

### 4.2 放置位置

Experiments 的 `Explainability and Target-Base Evidence Analysis` 小节。建议双栏横跨图，放在主结果表和 CUB 消融表之后。

### 4.3 必须使用的真实来源文件

已有 compact 图：

```text
paper_figures/cub_pair1_evidence_compact.png
paper_figures/cub_pair4_evidence_compact.png
paper_figures/cub_pair3_evidence_compact.png
```

索引：

```text
paper_figures/cub_pair_visualization_index.csv
```

原图和 mask 来源：

```text
data/CUB_200_2011/images/
data/D-CGFS_Auxiliary/concept_region_mapping.csv
data/D-CGFS_Auxiliary/base_sample_regions.csv
data/D-CGFS_Auxiliary/masks/
```

生成脚本参考：

```text
make_paper_visualizations.py
```

### 4.4 正文只选三组案例

不要把 5 张 compact 图全部塞进正文。正文推荐三行：

| Row | Pair | 作用 | compact 素材 |
| --- | --- | --- | --- |
| 1 | California Gull -> Herring Gull | 成功案例，分类和概念证据一致 | `paper_figures/cub_pair1_evidence_compact.png` |
| 2 | Prairie Warbler -> Cape May Warbler | 细粒度概念案例，判别概念丰富 | `paper_figures/cub_pair4_evidence_compact.png` |
| 3 | Florida Jay -> Lazuli Bunting | 困难案例，concept delta 高但分类器仍不确定 | `paper_figures/cub_pair3_evidence_compact.png` |

补充材料可放：

- `paper_figures/cub_pair0_evidence_compact.png`
- `paper_figures/cub_pair2_evidence_compact.png`

### 4.5 3 × 5 面板布局

采用 3 行 × 5 列：

| 列 | 内容 |
| --- | --- |
| 1 | Target image crop |
| 2 | Target concept-responsive region |
| 3 | Base image crop |
| 4 | Base gating region |
| 5 | Discriminative concepts and selection evidence |

### 4.6 三个案例的真实数值

#### Row 1：California Gull -> Herring Gull

```text
pair_id = 1
target_src = California_Gull_0001_40786.jpg
base_src = Herring_Gull_0068_46392.jpg
compact_figure_path = paper_figures/cub_pair1_evidence_compact.png
target_prob = 1.04072e-04
base_prob = 3.43065e-07
target-base log-probability margin = 5.7149
concept_delta = +0.0150
quality_score = -0.6163
```

Discriminative concepts:

```text
33: has upperparts color: pink
34: has upperparts color: orange
108: has breast color: purple
```

#### Row 2：Prairie Warbler -> Cape May Warbler

```text
pair_id = 4
target_src = Prairie_Warbler_0007_173081.jpg
base_src = Cape_May_Warbler_0113_163130.jpg
compact_figure_path = paper_figures/cub_pair4_evidence_compact.png
target_prob = 4.40300e-09
base_prob = 1.15575e-11
target-base log-probability margin = 5.9427
concept_delta = +0.0398
quality_score = -1.5871
```

Discriminative concepts:

```text
6: has bill shape: all-purpose
12: has wing color: purple
13: has wing color: rufous
27: has upperparts color: purple
31: has upperparts color: olive
33: has upperparts color: pink
34: has upperparts color: orange
56: has breast pattern: striped
60: has back color: iridescent
80: has upper tail color: brown
```

显示时只保留 Top 3-5 个概念，其余写 `+N more`。

#### Row 3：Florida Jay -> Lazuli Bunting

```text
pair_id = 3
target_src = Florida_Jay_0109_64558.jpg
base_src = Lazuli_Bunting_0107_14705.jpg
compact_figure_path = paper_figures/cub_pair3_evidence_compact.png
target_prob = 2.81563e-06
base_prob = 6.12564e-05
target-base log-probability margin = -3.0799
concept_delta = +0.1854
quality_score = -1.2467
```

Discriminative concepts:

```text
2: has bill shape: hooked
22: has wing color: red
86: has upper tail color: olive
100: has head pattern: eyering
108: has breast color: purple
```

解释：该案例 concept_delta 很高，但 target-base log margin 为负，说明分类器仍不确定；它用于解释为什么不能只用统一 target confidence 阈值，而需要 pair-wise ranking。

### 4.7 Mask 视觉要求

- 红色 overlay：target concept-responsive region。
- 蓝色 overlay：base gating region。
- 透明度约 25%–35%。
- 优先半透明填充 + 边界线。
- 不得人工删除背景区域制造精确分割效果。
- 必须写 `concept-responsive region`，不要写 `segmentation mask`。

### 4.8 第五列保留信息

保留：

- Target -> Base 类名。
- Top 3-5 个判别概念。
- `concept_delta`。
- `target-base log-probability margin`。
- `retained by pair-wise top-k`。

不要保留：

- 原始图像路径。
- 完整运行日志。
- 十几个概念 ID 全量堆叠。
- 负数 `quality_score` 作为主要视觉指标。

### 4.9 Figure 3 图注

```text
Figure 3: Representative target-base evidence chains on CUB. Each row shows a target sample, its target-discriminative concept response, a semantically compatible base sample, and the corresponding base gating region. The rightmost column reports the concepts and evidence used for within-pair candidate ranking. These responses are concept-responsive regions rather than pixel-level segmentations. D-CGFS synthesizes intermediate features; no displayed panel represents a photorealistic generated image.
```

## 5. Figure 4：Pair-wise 质量筛选机制分析

### 5.1 目标

证明 pair-wise top-k 筛选确实改变了保留样本的分类证据与概念证据分布，并解释为什么不能使用统一绝对阈值。

### 5.2 放置位置

Figure 3 之后，`Analysis of Pair-wise Quality Filtering` 小节。

### 5.3 真实数据文件

候选池：

```text
generated_data/problem6_target_score_w015/candidate_filter_diagnostics.csv
```

保留样本：

```text
generated_data/problem6_target_score_w015/synthesized_metadata.csv
```

已有旧图：

```text
paper_figures/cub_synthetic_quality_distribution.png
```

旧图仅作参考，需要按本节要求重绘。

### 5.4 数据字段

`candidate_filter_diagnostics.csv` 字段：

```text
candidate_id, pair_id, target_class, base_class, target_prob, base_prob,
concept_sim_target, concept_sim_base, concept_delta, pair_quality_score,
fusion_gate, pass_conf_filter, pass_concept_filter, pass_strict_filter,
target_src, base_src
```

`synthesized_metadata.csv` 字段：

```text
feat_path, img_path, pair_id, target_class, base_class,
discriminative_concepts, target_prob, base_prob,
concept_sim_target, concept_sim_base, concept_delta, pair_quality_score,
fusion_gate, target_src, base_src, label, filter_mode
```

### 5.5 Panel (a)：Target classification evidence

推荐横轴：

```text
m_cls = log P(y_t|F) - log P(y_b|F)
```

计算方式：

```text
m_cls = log(max(target_prob, eps)) - log(max(base_prob, eps))
eps = 1e-30
```

对比：

- All candidates：来自 `candidate_filter_diagnostics.csv`。
- Retained pair-top-k：来自 `synthesized_metadata.csv`。

绘图要求：

- 使用 probability density 或 normalized frequency。
- 不要用未经归一化的 count。
- 加 `m_cls = 0` 竖虚线。
- 标注两组 median。

如果绘图工具无法稳定计算 margin，可退化使用：

```text
log10 target probability
```

但仍必须归一化并标注中位数。

### 5.6 Panel (b)：Concept similarity delta

横轴：

```text
Δ_c = sim(c_syn,p_t) - sim(c_syn,p_b)
```

对应字段：

```text
concept_delta
```

对比：

- All candidates。
- Retained pair-top-k。

绘图要求：

- 归一化分布。
- 加 `Δ_c = 0` 竖虚线。
- 标注两组 mean 或 median。
- 可以说保留样本整体更偏向 target prototype。
- 不能说所有保留样本 `Δ_c` 都为正。

### 5.7 Panel (c)：Pair-specific retained quality

标题必须改为：

```text
Mean concept delta of retained samples by target-base pair
```

不要使用旧标题：

```text
Kept samples by pair
```

横轴优先使用类别缩写，不要只写 pair_id：

| pair_id | 标签 |
| --- | --- |
| 0 | Slaty-backed -> Herring |
| 1 | California -> Herring |
| 2 | Common Tern -> Arctic Tern |
| 3 | Florida Jay -> Lazuli Bunting |
| 4 | Prairie -> Cape May |

纵轴：

```text
mean concept_delta among retained samples
```

真实汇总值来自 `paper_figures/cub_visual_quality_summary.csv`：

| pair_id | mean concept_delta | median target_prob | mean pair_quality_score |
| --- | ---: | ---: | ---: |
| 0 | 0.0163 | 2.4008e-07 | -1.7144 |
| 1 | 0.0190 | 6.6418e-07 | -1.3619 |
| 2 | 0.0354 | 6.1919e-16 | -2.5009 |
| 3 | 0.0539 | 1.6897e-08 | -2.0381 |
| 4 | 0.0535 | 8.1557e-10 | -1.9727 |

解释：

- 不同 pair 的 retained concept_delta 明显不同。
- 这支持 within-pair ranking，而不是共享绝对置信度阈值。

### 5.8 Figure 4 图注

```text
Figure 4: Effect of pair-wise quality filtering on CUB. The retained pair-top-k features exhibit stronger target-oriented classification evidence and a more favorable concept-similarity delta than the complete candidate pool. The right panel shows that the magnitude of concept improvement differs across target-base pairs, motivating independent within-pair ranking rather than a shared absolute confidence threshold.
```

### 5.9 Figure 4 绘图伪代码

```python
import numpy as np
import pandas as pd

eps = 1e-30
candidates = pd.read_csv("generated_data/problem6_target_score_w015/candidate_filter_diagnostics.csv")
retained = pd.read_csv("generated_data/problem6_target_score_w015/synthesized_metadata.csv")

for df in [candidates, retained]:
    df["m_cls"] = np.log(df["target_prob"].clip(lower=eps)) - np.log(df["base_prob"].clip(lower=eps))

# Panel A: normalized hist / KDE of m_cls for candidates vs retained
# Panel B: normalized hist / KDE of concept_delta for candidates vs retained
# Panel C: retained.groupby("pair_id")["concept_delta"].mean()
```

## 6. 不进入正文的现有图

### 6.1 不使用完整 chain 图作为正文主图

不建议正文使用：

```text
paper_figures/cub_pair0_evidence_chain.png
paper_figures/cub_pair1_evidence_chain.png
paper_figures/cub_pair2_evidence_chain.png
paper_figures/cub_pair3_evidence_chain.png
paper_figures/cub_pair4_evidence_chain.png
```

原因：

- 包含 `Synthesized feature visualization` 这类诊断性像素代理图。
- 容易被误解为 CutMix、图像空间生成或真正训练输入。
- 正文应使用 compact evidence 素材并重排。

如放补充材料，必须改名：

```text
Diagnostic pixel-space proxy of feature composition
```

并明确它不是模型训练使用的真实输入。

### 6.2 不把五张 compact 图全部放正文

正文只用三组案例：

- California Gull -> Herring Gull
- Prairie Warbler -> Cape May Warbler
- Florida Jay -> Lazuli Bunting

其余两组可放 supplement：

- Slaty-backed Gull -> Herring Gull
- Common Tern -> Arctic Tern

## 7. 论文图表顺序

推荐顺序：

| 顺序 | 内容 | 建议位置 |
| --- | --- | --- |
| Figure 1 | 问题动机与核心思想 | Introduction，Contributions 前 |
| Figure 2 | D-CGFS 完整框架 | Method 开头 |
| Table 1 | 五随机种子主结果 | Experiments 主结果 |
| Table 2 | CUB 组件消融 | 主结果分析后 |
| Figure 3 | 三组 target-base 证据链 | Explainability Analysis |
| Figure 4 | Pair-wise 质量筛选分布 | Quality Filtering Analysis |
| Table 3 | 概念与干预分析 | Figure 4 附近 |
| Small Table | 7pt 限制性结果 | 实验末尾或 Limitations 前 |

## 8. 页面分配建议

| 页面 | 内容 |
| --- | --- |
| 第 1 页 | Abstract、Introduction、Figure 1 |
| 第 2 页 | Related Work、Method 开始 |
| 第 3 页 | Figure 2、方法公式 |
| 第 4 页 | Experimental Setup、Table 1 |
| 第 5 页 | 主结果分析、Table 2、Figure 3 开始 |
| 第 6 页 | Figure 3、Figure 4、概念分析 |
| 第 7 页 | 7pt、Limitations、Conclusion |
| 第 8-9 页 | References |

## 9. 给绘图大模型的直接指令

可以把以下指令连同本文件一起交给绘图大模型：

```text
请严格根据本报告生成 D-CGFS 论文图。不要自行添加未提供的实验数值。Figure 1 和 Figure 2 是 schematic/framework 图，必须标明 feature-space synthesis，不得画成图像生成。Figure 3 必须基于 paper_figures/cub_pair_visualization_index.csv 和指定 compact 素材重组三个 CUB target-base evidence chain；概念区域只能标为 concept-responsive region，不得标为 segmentation mask。Figure 4 必须基于 generated_data/problem6_target_score_w015/candidate_filter_diagnostics.csv 和 synthesized_metadata.csv 重绘 normalized distributions，包含 target-base log-probability margin、concept_delta 和 pair-specific retained mean concept_delta。所有图应适合 AAAI 双栏论文，字体清晰，黑白打印可辨。
```

## 10. 最终检查清单

生成图之前逐项检查：

- Figure 1 是否解释“为什么做 D-CGFS”。
- Figure 2 是否解释“D-CGFS 怎么工作”。
- Figure 3 是否证明“过程可追踪”。
- Figure 4 是否证明“pair-wise top-k 有必要”。
- 是否没有把 feature-space sample 说成 generated image。
- 是否没有把 concept-responsive region 说成 segmentation mask。
- 是否没有虚构准确率、p-value、SOTA 或额外 baseline。
- 是否所有真实数值都能追溯到本项目 CSV。
- 是否 Figure 3 只用三组正文案例，其余放 supplement。
- 是否 Figure 4 使用归一化分布，而不是原始 count。
