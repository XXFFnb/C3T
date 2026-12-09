# paper_figures

存放论文级可视化图。

当前图由以下命令生成：

```bash
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python make_paper_visualizations.py
```

## 当前文件

```text
D-CGFS_AAAI2027_论文图配置方案.docx
LLM_FIGURE_GENERATION_BRIEF.md
cub_pair0_evidence_chain.png
cub_pair0_evidence_compact.png
cub_pair1_evidence_chain.png
cub_pair1_evidence_compact.png
cub_pair2_evidence_chain.png
cub_pair2_evidence_compact.png
cub_pair3_evidence_chain.png
cub_pair3_evidence_compact.png
cub_pair4_evidence_chain.png
cub_pair4_evidence_compact.png
cub_pair_visualization_index.csv
cub_synthetic_quality_distribution.png
cub_visual_quality_summary.csv
```

`LLM_FIGURE_GENERATION_BRIEF.md` 是交给大模型或绘图代理生成正式论文图的权威事实包；它已经把 docx 图配置方案和本项目真实 CSV、图片、脚本对应起来。

## 图的含义

论文中优先使用 `cub_pair*_evidence_compact.png`。每张图对应一个 CUB target-base pair，包含：

1. 根据 CUB bounding box 裁剪后的 target 样本。
2. target 判别概念区域 overlay。
3. 根据 CUB bounding box 裁剪后的 base 样本。
4. base gating 区域 overlay。
5. 判别概念 ID 和 CUB attribute 名称。
6. 当前保留样本的 target probability、base probability、concept delta 和 quality score。

这些图强调：D-CGFS 做的是特征空间合成，不是图像生成。因此 compact 图不再展示拼贴式“合成图像”，避免误导读者。

`cub_pair*_evidence_chain.png` 每张图对应一个 CUB target-base pair，包含：

1. target 原图。
2. target 判别概念 mask overlay。
3. base 原图。
4. base mask overlay。
5. 诊断性像素代理图。
6. pair_id、类别、判别概念、质量分数等信息。

这组旧图保留为调试归档，不建议作为论文主图。原因是合成样本本质上是 feature-space sample，拼贴式像素代理图容易被误解为 image generation；同时原始 mask 覆盖整图背景较多，视觉说服力不如 compact 版。

`cub_synthetic_quality_distribution.png` 展示：

1. 候选样本与 pair-topk 保留样本的 target probability 分布。
2. 候选样本与 pair-topk 保留样本的 concept similarity delta 分布。
3. 每个 pair 保留样本的平均 concept delta。

这些图用于补强 AAAI 投稿中的可视化证据链，但不能过度解释为精确分割结果。当前 concept localization 仍然偏粗，应作为方法动机和辅助证据，而不是核心性能证明。
