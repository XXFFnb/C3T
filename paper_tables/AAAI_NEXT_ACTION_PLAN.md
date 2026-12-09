# D-CGFS AAAI 投稿下一步执行清单

## 0. 当前判断

根据 `docs/D-CGFS_AAAI投稿竞争力分析.docx`、最新 CUB 多强基线 5-seed 结果和 7pt balancing 修复结果，当前稿件的主要风险不是方法讲不清，而是：

1. 总体性能提升幅度偏小。
2. 7pt 在强 reweighting baseline 下暴露类别均衡失败模式；class-balanced 修复只能部分缓解。
3. 方法模块较多，需要更清楚地说明每个实验回答什么质疑。

CUB 多强基线证据和 7pt 最小 balancing 修复证据已经补齐；下一步不应继续盲目调参，而应定稿论文叙事和图表。

## 1. 已完成：CUB 多强基线 5-seed

### 1.1 目的

解决评审可能提出的质疑：

```text
The method is only compared with reweighting and the gain is small.
```

### 1.2 当前状态

CUB 多强基线 5-seed 已完成，结果文件：

```text
paper_tables/cub_broad_baseline_seed_detail.csv
paper_tables/cub_broad_baseline_seed_summary.csv
```

所有方法均为：

```text
n_done = 5
n_expected = 5
```

方法列表：

```text
SSCBM finetune
Oversampling
Reweighting / class-balanced CE
Feature mixup
D-CGFS main
D-CGFS best v4
```

注意：`Reweighting` 和 `Class-balanced loss` 在当前实现中等价，结果完全一致。论文表格应合并展示或加脚注，不能把它们当成两个独立 baseline 计数。

### 1.3 关键结论

D-CGFS main 在 CUB 多强基线中取得最高 mean aggregate/concept 指标：

```text
overall accuracy      69.79 ± 0.85
Macro-F1              69.66 ± 0.85
Balanced Accuracy     69.90 ± 0.85
Concept Accuracy      90.56 ± 0.08
```

写作边界：

1. 可以说 D-CGFS main 在 CUB 多强基线 5-seed 中取得最高 mean overall、Macro-F1、Balanced Accuracy 和 Concept Accuracy。
2. 不能说显著超过所有强基线，因为标准差有重叠。
3. 不能说所有弱势类指标最优，因为 selected target accuracy 最高的是 D-CGFS best v4，target-to-base rate 也不是 main 最低。
4. CUB 结论应写成 aggregate/concept 指标上的竞争优势，而不是全面胜出。

## 2. 已完成：7pt 联合均衡修复实验

### 2.1 目的

解决评审可能提出的质疑：

```text
On 7-point, D-CGFS improves overall accuracy by sacrificing class-balanced metrics.
```

### 2.2 当前事实

7pt 5-seed 强基线结果：

```text
Overall: +4.20
Macro-F1: -2.91
Balanced Accuracy: -6.94
Worst-class Accuracy: -19.54
Concept Accuracy: -0.14
```

结论：7pt 不能作为主成功案例，必须作为 limitation。

### 2.3 修复结果

`D-CGFS + class-balanced task loss` 已完成 5-seed：

```text
Overall: 62.53 ± 1.65
Macro-F1: 47.62 ± 3.53
Balanced Accuracy: 49.89 ± 3.61
Worst-class Accuracy: 21.11 ± 7.24
Concept Accuracy: 69.17 ± 0.99
```

相对原始 D-CGFS：

```text
Overall: -3.09
Macro-F1: +1.83
Balanced Accuracy: +4.44
Worst-class Accuracy: +10.00
Concept Accuracy: +0.06
```

相对 reweighting：

```text
Overall: +1.11
Macro-F1: -1.08
Balanced Accuracy: -2.50
Worst-class Accuracy: -9.54
Concept Accuracy: -0.08
```

最终判断：

1. class-balanced 约束确实部分缓解 D-CGFS 在 7pt 上的类别均衡失败。
2. 但它仍未超过 reweighting 的 Macro-F1、Balanced Accuracy 和 Worst-class Accuracy。
3. 7pt 仍然只能作为 limitation / appendix，不能作为主成功案例。

### 2.4 不建议继续扩展 7pt 搜索

不建议继续跑 target_weight_w15 / target_weight_w20，除非论文需要更完整的附录。原因：

1. class-balanced loss 已经回答核心问题：能缓解，但不能翻盘。
2. 继续搜索容易变成调参，不会显著提高论文主张可信度。
3. 当前更需要把 limitation 写准确。

### 2.5 相关脚本和结果文件

```text
run_missing_7pt_balancing_repair_seed_sweeps.py
summarize_7pt_balancing_repair_sweeps.py
```

汇总结果：

```bash
.venv/bin/python summarize_7pt_balancing_repair_sweeps.py
cat paper_tables/7pt_balancing_repair_seed_summary.csv
cat paper_tables/7pt_balancing_repair_seed_delta_summary.csv
```

输出文件：

```text
paper_tables/7pt_balancing_repair_seed_detail.csv
paper_tables/7pt_balancing_repair_seed_summary.csv
paper_tables/7pt_balancing_repair_seed_delta_summary.csv
```

## 3. 第三优先级：把机制证据移到论文主线

当前最强证据不是 CUB overall +0.19，而是机制指标：

```text
target discriminative concept accuracy: 21.64% -> 31.10%
CUB selected target accuracy in single-run analysis: 19.29% -> 42.86%
AwA2 concept accuracy over reweighting: +2.51
Figure 3 target-base evidence chains
Figure 4 pair-wise quality filtering distributions
```

论文主线应从：

```text
D-CGFS improves overall accuracy.
```

改成：

```text
D-CGFS provides traceable discriminative concept evidence for weak target-base confusions while maintaining competitive overall performance.
```

## 4. 第四优先级：更新论文事实包

```text
paper_tables/LLM_PAPER_GENERATION_BRIEF.md
paper_tables/reweight_dcgfs_paper_tables.md
paper_tables/reweight_dcgfs_main_table.tex
```

当前状态：

1. `paper_tables/LLM_PAPER_GENERATION_BRIEF.md` 已纳入 CUB 多强基线结论。
2. `paper_tables/reweight_dcgfs_paper_tables.md` 和 `paper_tables/reweight_dcgfs_main_table.tex` 仍是 Reweighting vs D-CGFS 主表，可继续作为跨数据集主表。
3. 如果 7pt 修复实验完成，再更新：

```text
paper_tables/LLM_PAPER_GENERATION_BRIEF.md
paper_tables/AAAI_REVIEWER_DEFENSE_BRIEF.md
```

## 5. 当前不建议做的事

1. 不建议现在继续盲目调 D-CGFS 主方法。
2. 不建议把 7pt 包装成主成功案例。
3. 不建议先写完整论文再补实验。
4. 不建议继续增加复杂模块，除非能明确回答审稿质疑。
5. 不建议再扩展 CUB 大规模搜索；CUB 防御证据已经够用。

## 6. 最短执行路径

下一步不再是跑实验，而是定稿论文材料：

```bash
cat paper_tables/LLM_PAPER_GENERATION_BRIEF.md
cat paper_tables/AAAI_REVIEWER_DEFENSE_BRIEF.md
cat paper_figures/LLM_FIGURE_GENERATION_BRIEF.md
```

然后让大模型生成完整论文初稿。生成时必须明确：

1. CUB 是多强基线 aggregate/concept 最强。
2. AwA2 是跨数据集 reweighting 对比中最清楚的正证据。
3. PBC 是近饱和不破坏性能。
4. 7pt 是 limitation，class-balanced 修复只能部分缓解。
