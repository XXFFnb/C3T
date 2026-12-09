# Strong Teacher KD StageA1 FT0：轻量结果交付包

原运行目录：`c3t_strong_teacher_kd/runs/stagea1_ft0/`。

此包用于审阅已有实验结果。没有重新训练、推理、评价或修改任何历史文件。

保留：

- `evaluation/`中的Markdown、JSON和全部CSV：四模型指标、逐图预测、配对纠错、200类、112概念及1197敏感性结果。
- 两个新训练臂的末轮训练审计、参数范围、epoch曲线、梯度范数/冲突和类别覆盖记录。
- RUN、固定配置、preflight/technical/teacher目标认证及训练/评价完成记录。
- TRAIN身份、合法L成员、类级属性CSV、概念顺序及监督覆盖摘要。
- `source_snapshot/`冻结源码、预审和实现审查报告，以及`access_audits/`访问审计。

为减小体积，排除所有checkpoint、NPZ数组、视觉特征、教师目标数组、缓存、逐批长日志`batch_receipts.csv`及大类对覆盖明细。完整200类logits/probabilities数组未包含，已有离散逐图预测和配对CSV保留。

这些被排除的文件全部仍在原项目中，未删除。其SHA256及来源仍由原审计记录保留；本包不等于包含权重和全部缓存的独立运行环境。

先阅读`c3t_strong_teacher_kd/runs/stagea1_ft0/evaluation/RESULTS.md`，再结合`DECISION.json`、`EVALUATION_AUDIT.json`及两臂`loss_gradients_and_conflicts.json`审阅。数值均来自原有导出，本次打包不重新计算指标。
