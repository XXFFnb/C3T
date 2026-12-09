# D-CGFS AAAI 审稿防御事实包

> 用途：写 rebuttal、修改论文叙事、或把材料交给大模型生成“审稿防御型”论文版本。  
> 原则：不夸大性能；把 D-CGFS 定位为可解释、可追踪的概念证据增强范式，而不是通用不平衡学习最优解。

## 1. 核心定位

不要把论文说成：

```text
D-CGFS significantly outperforms all imbalance baselines.
```

应该说成：

```text
D-CGFS introduces a concept-guided feature-space augmentation paradigm for imbalanced SSCBMs. It complements reweighting by synthesizing traceable target-discriminative concept evidence for specific target-base confusions.
```

中文：

```text
D-CGFS 的核心贡献不是刷新所有总体准确率，而是提出一种利用 SSCBM 内部混淆关系、概念原型和概念响应来修复弱势类概念证据不足的可解释增强范式。
```

## 2. 可能质疑一：总体提升太小

### 质疑

```text
The overall accuracy gain on CUB is only +0.19 over reweighting. Why is this contribution meaningful?
```

### 回答

承认总体提升小，但强调本文目标不是单纯追 overall：

1. CUB 5-seed 上 D-CGFS 相对 reweighting 在 overall、Macro-F1、Balanced Accuracy、Worst-class 和 Concept Accuracy 方向均为正。
2. 机制指标更直接对应方法目标：target discriminative concept accuracy 从 21.64% 提升到 31.10%，绝对提升 9.45 个百分点。
3. D-CGFS 的优势是提供可追踪的 target-base 修复过程，而 reweighting 只改变损失权重。

### 可引用证据

```text
paper_tables/reweight_dcgfs_seed_summary.csv
paper_tables/cub_main_explainability.csv
paper_figures/LLM_FIGURE_GENERATION_BRIEF.md
```

### 推荐写法

```text
The gain in overall accuracy is modest, but this is expected because most non-target classes already dominate the aggregate metric. D-CGFS is designed to provide target-discriminative concept evidence for specific target-base confusions. This is reflected in the discriminative concept accuracy and evidence-chain analysis rather than only in the global accuracy.
```

## 3. 可能质疑二：只和 reweighting 比不够

### 质疑

```text
The main comparison only includes reweighting. How do we know D-CGFS is competitive with other imbalance baselines?
```

### 当前回答

CUB 多强基线 5-seed 已完成：

```text
paper_tables/cub_broad_baseline_seed_detail.csv
paper_tables/cub_broad_baseline_seed_summary.csv
```

其中所有方法均为 `n_done=5, n_expected=5`：

- SSCBM finetune
- Oversampling
- Reweighting / class-balanced CE
- Feature mixup
- D-CGFS main
- D-CGFS best v4

注意：当前代码中 `reweighting` 和 `class_balanced_loss` 都调用同一套类别频次权重交叉熵，因此 CUB 汇总中二者数值完全一致。论文和 rebuttal 中应合并成一项，不能把它们当成两个独立 baseline。

关键事实：

```text
D-CGFS main:
overall accuracy      69.79 ± 0.85
Macro-F1              69.66 ± 0.85
Balanced Accuracy     69.90 ± 0.85
Concept Accuracy      90.56 ± 0.08
```

D-CGFS main 在 CUB 多强基线中取得最高 mean overall accuracy、Macro-F1、Balanced Accuracy 和 Concept Accuracy。  
但 selected target accuracy 不是最高，target-to-base rate 也不是最低，因此只能说 aggregate/concept 指标最强，不能说所有弱势类指标全面最优。

### 推荐写法

```text
We compare D-CGFS with multiple imbalance and feature-level baselines under the same SSCBM backbone. On CUB, D-CGFS achieves the best mean overall accuracy, macro-F1, balanced accuracy, and concept accuracy among the evaluated SSCBM-based imbalance baselines. The gains are modest and selected-target recovery remains a trade-off, but the result shows that D-CGFS is not merely tuned against reweighting.
```

## 4. 可能质疑三：7pt 是失败还是方法无效？

### 质疑

```text
On 7-point, D-CGFS improves overall accuracy but hurts macro-F1, balanced accuracy, and worst-class accuracy. Does the method simply sacrifice hard classes?
```

### 回答

必须承认这是 limitation，不要硬拗成成功：

1. 7pt 在强 reweighting baseline 下 overall +4.20。
2. 但 Macro-F1 -2.91，Balanced Accuracy -6.94，Worst-class Accuracy -19.54。
3. D-CGFS + class-balanced task loss 可以部分修复：相对原始 D-CGFS，Macro-F1 +1.83，Balanced Accuracy +4.44，Worst-class Accuracy +10.00。
4. 但该修复仍低于 reweighting：Macro-F1 -1.08，Balanced Accuracy -2.50，Worst-class Accuracy -9.54。
5. 说明小型医学数据集需要更强 class-balancing constraints。
6. 这不是主成功案例，而是适用边界和部分补救证据。

### 可引用证据

```text
paper_tables/reweight_dcgfs_seed_summary.csv
paper_tables/reweight_dcgfs_seed_delta_summary.csv
paper_tables/7pt_balancing_repair_seed_summary.csv
paper_tables/7pt_balancing_repair_seed_delta_summary.csv
paper_tables/LLM_PAPER_GENERATION_BRIEF.md
```

### 推荐写法

```text
The 7-point result reveals a limitation rather than a primary success case. D-CGFS can increase overall accuracy, but without additional balancing constraints it harms class-balanced metrics on this small medical dataset. Adding class-balanced task loss partially recovers macro-F1, balanced accuracy, and worst-class accuracy, but the repaired variant still remains below reweighting on these metrics. We therefore report 7-point as an explicit boundary condition and use the repair result as evidence that the failure is linked to insufficient balancing constraints rather than to concept-guided synthesis alone.
```

## 5. 可能质疑四：方法太复杂，哪个模块真正有用？

### 质疑

```text
D-CGFS contains target discovery, base selection, concept selection, localization, synthesis, filtering, and preservation. Which components matter?
```

### 回答

用 CUB 主组件消融回答：

```text
paper_tables/main_component_ablation.csv
```

关键事实：

1. 所有 D-CGFS 变体相对 SSCBM baseline 都明显提升 overall、Macro-F1、Balanced Accuracy 和 selected target accuracy。
2. Pair-topk without base preservation 有较低 target-to-base rate，但 base accuracy 明显下降。
3. Base preservation w015 恢复 base accuracy，同时维持 target 改善。
4. 最终主方法不是所有单项最优，而是在 target 提升、base 保护、worst-class 和概念稳定之间折中。

### 推荐写法

```text
The ablation shows that the modules play different roles. Pair-wise filtering improves the target-base operating point, while base preservation reduces adverse drift on semantically similar base classes. The final configuration is chosen as a conservative trade-off rather than as an oracle tuned for a single metric.
```

## 6. 可能质疑五：这和普通 mixup / CutMix 有什么区别？

### 质疑

```text
Is D-CGFS just feature mixup with extra notation?
```

### 回答

D-CGFS 与普通 feature mixup 的关键区别：

1. mixup 不知道哪个 target 类被哪个 base 类吸收。
2. mixup 不选择 target 相对 base 的判别概念。
3. mixup 不用概念响应定位合成区域。
4. mixup 不进行 pair-wise top-k 质量筛选。
5. mixup 不提供 target-base-concept-sample 级审计链。

### 可引用证据

```text
paper_figures/LLM_FIGURE_GENERATION_BRIEF.md
paper_tables/problem6_strong_baseline_comparison.csv
```

### 推荐写法

```text
Unlike generic feature mixing, D-CGFS is conditional on an automatically discovered target-base confusion pair and injects only target-discriminative concept evidence into concept-responsive feature regions. Each retained feature can be traced back to its target class, base class, discriminative concepts, response regions, and quality score.
```

## 7. 可能质疑六：概念响应图是不是分割？

### 质疑

```text
Are the masks pixel-level segmentations? If not, how reliable are they?
```

### 回答

必须明确：

1. 它们不是 segmentation masks。
2. 它们是 SSCBM 内部概念响应诱导的 concept-responsive regions。
3. 它们用于 feature-space synthesis 的空间引导，不作为像素级监督。
4. Heatmap compactness 并未全面提升，论文不能声称 localization 全面改善。

### 可引用证据

```text
paper_tables/cub_main_explainability.csv
paper_figures/LLM_FIGURE_GENERATION_BRIEF.md
```

### 推荐写法

```text
The regions are concept-responsive regions rather than segmentation masks. We use them as internal feature-space guidance, not as pixel-level annotations. Our analysis also shows that spatial compactness is not consistently improved, so the main interpretability evidence lies in target-discriminative concept prediction and traceable target-base evidence chains.
```

## 8. 可能质疑七：为什么不把 7pt 放主表？

### 回答

7pt 可以报告，但不能作为主文强证据。

推荐安排：

1. 主表：CUB、AwA2、PBC。
2. 小表或 limitation：7pt。
3. 文字明确说明小型医学数据集需要更强 balancing constraints。

### 推荐写法

```text
We report 7-point separately because it exposes a different failure mode. Including it as a limitation provides a more accurate picture of the method's operating boundary than presenting it as a uniformly positive result.
```

## 9. 论文主线应如何改

弱主线：

```text
D-CGFS improves accuracy.
```

强主线：

```text
D-CGFS turns the internal concept structure of SSCBMs into a traceable weak-class repair mechanism. It identifies target-base confusions, selects discriminative concepts, localizes concept-responsive regions, synthesizes target-consistent feature-space samples, and filters them within each target-base pair.
```

## 10. 投稿前仍需补齐的证据

按优先级：

1. `paper_tables/LLM_PAPER_GENERATION_BRIEF.md` 保持与 CUB 多强基线和 7pt 修复结论一致。
2. Figure 3/4 按 `paper_figures/LLM_FIGURE_GENERATION_BRIEF.md` 重绘。

已完成：

```text
paper_tables/cub_broad_baseline_seed_summary.csv
paper_tables/7pt_balancing_repair_seed_summary.csv
```

CUB 多强基线 5-seed 已足以回答“只和 reweighting 比不够”的核心质疑。7pt class-balanced 修复实验已完成，结论是“部分缓解但仍是 limitation”。

## 11. 最终防御口径

```text
D-CGFS is not presented as a universal imbalance-learning solution. It addresses a more specific gap: standard reweighting changes the objective but does not provide missing target-discriminative concept evidence. D-CGFS complements such baselines by using the interpretable structure of an SSCBM to synthesize traceable feature-space evidence for weak target-base confusions. Its strongest evidence is therefore not only aggregate accuracy, but the combination of competitive multi-seed performance, improved target-discriminative concept prediction, concept intervention behavior, and sample-level target-base evidence chains.
```
