# Reweighting vs. D-CGFS 五随机种子结果

## 推荐主表范围

主文建议使用 CUB、AwA2、PBC 三个数据集。7pt 不建议放进“强基线全面对比”的主表结论中，因为 D-CGFS 提升 overall/target，但明显降低 macro-F1、balanced accuracy 和 worst-class accuracy。

CUB 另有多强基线 5-seed 补充表 `paper_tables/cub_broad_baseline_seed_summary.csv`。该表用于回应“只和 reweighting 比较不够”的质疑：D-CGFS main 在 CUB 上取得最高 mean overall accuracy、Macro-F1、Balanced Accuracy 和 Concept Accuracy，但 selected target accuracy 不是最高，target-to-base rate 也不是最低。

注意：当前实现中 `reweighting` 和 `class_balanced_loss` 都是类别频次权重交叉熵，CUB 5-seed 数值完全一致。论文表格中应合并为 `Reweighting / class-balanced CE`，不能把二者当成两个独立 baseline。

## 可写入论文的收紧表述

D-CGFS is not positioned as a universal replacement for class reweighting. Instead, it is a concept-guided feature-space augmentation strategy that is complementary to standard imbalance learning. Across CUB, AwA2, and PBC, D-CGFS matches or improves the reweighting baseline on overall accuracy and macro-F1, with particularly clear gains on AwA2 and near-saturated performance on PBC. On 7pt, D-CGFS improves overall accuracy but hurts macro-F1 and balanced accuracy, suggesting that small medical datasets require stronger class-balancing constraints.

## 中文论文表述

D-CGFS 不应表述为“全面优于 reweighting/class-balanced loss”。更准确的结论是：D-CGFS 是一种概念引导的特征空间弱类增强方法，在 CUB、AwA2 和 PBC 上相对 reweighting 保持或提升整体性能，其中 AwA2 的整体准确率、Macro-F1 和概念准确率提升最明确；PBC 已接近饱和，主要证明方法不会破坏性能。7pt 上 D-CGFS 提升 overall，但降低 macro-F1、balanced accuracy 和 worst-class accuracy，应作为限制性结果或附录分析。

## 主文推荐表：CUB / AwA2 / PBC

| Dataset | Method | Overall | Macro-F1 | Bal. Acc. | Worst | Concept |
| --- | --- | --- | --- | --- | --- | --- |
| CUB | Reweighting | 69.60 $\pm$ 0.53 | 69.43 $\pm$ 0.61 | 69.70 $\pm$ 0.59 | 8.00 $\pm$ 6.91 | 90.30 $\pm$ 0.25 |
| CUB | D-CGFS | 69.79 $\pm$ 0.85 | 69.66 $\pm$ 0.85 | 69.90 $\pm$ 0.85 | 8.67 $\pm$ 6.06 | 90.56 $\pm$ 0.08 |
| CUB | $\Delta$ | +0.19 | +0.23 | +0.21 | +0.67 | +0.27 |
| AwA2 | Reweighting | 89.88 $\pm$ 0.34 | 85.96 $\pm$ 0.60 | 85.89 $\pm$ 0.82 | 32.64 $\pm$ 2.99 | 93.42 $\pm$ 0.35 |
| AwA2 | D-CGFS | 90.47 $\pm$ 0.27 | 86.50 $\pm$ 0.30 | 86.13 $\pm$ 0.45 | 30.51 $\pm$ 8.59 | 95.93 $\pm$ 0.16 |
| AwA2 | $\Delta$ | +0.59 | +0.54 | +0.24 | -2.12 | +2.51 |
| PBC | Reweighting | 99.63 $\pm$ 0.04 | 99.52 $\pm$ 0.06 | 99.56 $\pm$ 0.06 | 98.58 $\pm$ 0.45 | 93.11 $\pm$ 0.20 |
| PBC | D-CGFS | 99.65 $\pm$ 0.04 | 99.55 $\pm$ 0.06 | 99.56 $\pm$ 0.06 | 98.58 $\pm$ 0.45 | 93.18 $\pm$ 0.59 |
| PBC | $\Delta$ | +0.02 | +0.02 | +0.00 | +0.00 | +0.07 |

## 附录或限制性结果：7pt

| Dataset | Method | Overall | Macro-F1 | Bal. Acc. | Worst | Concept |
| --- | --- | --- | --- | --- | --- | --- |
| 7pt | Reweighting | 61.42 $\pm$ 1.50 | 48.70 $\pm$ 4.03 | 52.39 $\pm$ 4.58 | 30.65 $\pm$ 8.86 | 69.24 $\pm$ 0.91 |
| 7pt | D-CGFS | 65.62 $\pm$ 1.86 | 45.79 $\pm$ 3.79 | 45.45 $\pm$ 3.79 | 11.11 $\pm$ 5.56 | 69.11 $\pm$ 1.06 |
| 7pt | D-CGFS + CB | 62.53 $\pm$ 1.65 | 47.62 $\pm$ 3.53 | 49.89 $\pm$ 3.61 | 21.11 $\pm$ 7.24 | 69.17 $\pm$ 0.99 |
| 7pt | D-CGFS $\Delta$ vs Reweighting | +4.20 | -2.91 | -6.94 | -19.54 | -0.14 |
| 7pt | D-CGFS + CB $\Delta$ vs Reweighting | +1.11 | -1.08 | -2.50 | -9.54 | -0.08 |

`D-CGFS + CB` 指 `D-CGFS + class-balanced task loss`。它相对原始 D-CGFS 明显恢复 Macro-F1、Balanced Accuracy 和 worst-class accuracy，但仍低于 reweighting，因此 7pt 仍应作为 limitation，而不是主成功案例。
