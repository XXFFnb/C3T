# paper_tables

存放论文和报告使用的结果表、汇总 CSV 和 Markdown 草稿。该目录不直接参与训练，但论文初稿应优先参考这里的最终汇总。

## 论文初稿入口

```text
paper_draft_materials.md
LLM_PAPER_GENERATION_BRIEF.md
AAAI_NEXT_ACTION_PLAN.md
AAAI_REVIEWER_DEFENSE_BRIEF.md
```

`paper_draft_materials.md` 汇总研究动机、方法、实验设置、主结果、补充实验、消融、可解释性分析和写作边界。`LLM_PAPER_GENERATION_BRIEF.md` 是交给大模型生成完整论文的权威事实包。
`AAAI_NEXT_ACTION_PLAN.md` 记录投稿前最小补强路线；`AAAI_REVIEWER_DEFENSE_BRIEF.md` 记录审稿质疑与证据回答。

## 当前主结果表

```text
multi_dataset_results.csv
final_report_summary.md
final_main_results.csv
metric_glossary_zh.csv
seed_statistics_with_ci.csv
reweight_dcgfs_paper_tables.md
reweight_dcgfs_main_table.tex
LLM_PAPER_GENERATION_BRIEF.md
AAAI_NEXT_ACTION_PLAN.md
AAAI_REVIEWER_DEFENSE_BRIEF.md
```

跨数据集强基线写作优先使用 `reweight_dcgfs_paper_tables.md` 和
`reweight_dcgfs_main_table.tex`。CUB 直接回应“只和 reweighting 比不够”的证据使用
`cub_broad_baseline_seed_summary.csv`。如需让大模型生成完整论文，优先使用
`LLM_PAPER_GENERATION_BRIEF.md`。主文建议报告 CUB、AwA2、PBC；7pt 只作为附录或
limitation，因为 D-CGFS 在 7pt 上提升 overall，但降低 macro-F1、balanced accuracy
和 worst-class accuracy。

## 补充实验表

```text
cub_seed_sweep_detail.csv
cub_seed_sweep_summary.csv
7pt_seed_sweep_detail.csv
7pt_seed_sweep_summary.csv
seed_statistics_with_ci.csv
7pt_labeled_ratio_sweep.csv
main_component_ablation.csv
cub_main_explainability.csv
final_strong_baseline_context.csv
reweight_dcgfs_seed_detail.csv
reweight_dcgfs_seed_summary.csv
reweight_dcgfs_seed_delta_summary.csv
cub_broad_baseline_seed_detail.csv
cub_broad_baseline_seed_summary.csv
7pt_balancing_repair_seed_detail.csv
7pt_balancing_repair_seed_summary.csv
7pt_balancing_repair_seed_delta_summary.csv
```

`reweight_dcgfs_seed_*` 是当前最重要的强基线证据，汇总 CUB、AwA2、PBC、7pt
五个 seed 的 Reweighting vs D-CGFS 对比。`seed_statistics_with_ci.csv` 是较早的
SSCBM baseline vs D-CGFS 稳定性统计，适合作为补充，不应替代强基线表。
`cub_broad_baseline_seed_*` 是 CUB 多强基线 5-seed 结果，包含 SSCBM finetune、
oversampling、reweighting / class-balanced CE、feature mixup、D-CGFS main 和
D-CGFS best v4。当前实现中 reweighting 与 class-balanced loss 等价，论文表格应合并
或加脚注说明。
`7pt_balancing_repair_seed_*` 是 7pt D-CGFS + balancing 修复实验汇总；当前结论是
class-balanced loss 能部分缓解 D-CGFS 的类别均衡失败，但 7pt 仍应作为 limitation。

## 论文级可视化

论文图统一放在：

```text
../paper_figures/
```

其中包括 CUB target-base pair evidence chain、合成特征质量分布图和图索引。该目录是从辅助映射、合成元数据和诊断 CSV 生成的论文级小文件；原始合成特征仍保存在 `generated_data/`，不建议提交。这里的图是 feature-space synthesis 的证据链，不是图像生成结果。

## CUB 全局分析

```text
cub_global_analysis.md
cub_global_metrics.csv
cub_global_metric_deltas.csv
cub_class_group_summary.csv
cub_classwise_global_detail.csv
cub_target_base_detail.csv
cub_top_improved_classes.csv
cub_top_dropped_classes.csv
cub_metric_glossary.csv
```

`cub_global_analysis.md` 是 CUB 全局分析入口，包含中文指标解释、整体指标、全类别分组、target-base pair 细节，以及提升/下降最多的类别。

## 历史诊断和探索表

这些文件保留用于解释方法选择，但不作为论文主方法结果：

```text
final_archived_diagnostics.csv
problem6_*_comparison.csv
second_dataset_plan.md
second_dataset_results.csv
explainability_results.csv
problem6_target_score_explainability_comparison.csv
```

写论文时，以 `paper_draft_materials.md` 中明确引用的表为准。
