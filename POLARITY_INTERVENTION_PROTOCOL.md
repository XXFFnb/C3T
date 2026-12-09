# Phase 2 · Semantic Polarity Intervention Audit

## 第一阶段复核

使用已封存的 Geometry Audit v2 `cross_seed_summary.csv`，SHA-256 为 `6c0b871530a2e22e0dce72f7dc3956cef311d0bbef06a9b6b5bddd961dc0eead`。取 K=3、n=all，用每个图像的几何量先在 FT 内平均，再对 FT0–FT3 等权平均。下表均为端点自身的绝对值。B 的两行采用相应 B→D 或 B→M 的共同结局分组。[原汇总](geometry_audit/runs/stagea0_ft0123_v2/cross_seed_summary.csv) · [全部绝对值、逐 FT 数值、图像数与分层](polarity_intervention/phase1_absolute.csv)

|转移分组／端点|持续错误 rho|持续错误 worst_signed|持续错误 gap|持续正确 rho|持续正确 worst_signed|持续正确 gap|
|---|---:|---:|---:|---:|---:|---:|
|B→M／M|0.85449|0.19166|0.66283|0.84459|0.18625|0.65833|
|B→M／B|0.85586|0.09463|0.76123|0.84634|0.08813|0.75821|
|B→D／D|0.85462|0.18309|0.67152|0.84480|0.17784|0.66696|
|B→D／B|0.85613|0.09417|0.76197|0.84641|0.08820|0.75821|

|B margin 四分位|M 持续错误图像数 FT0/1/2/3|M 持续错误 rho / worst_signed / gap|M 持续正确图像数 FT0/1/2/3|M 持续正确 rho / worst_signed / gap|
|---|---|---|---|---|
|Q1|237/239/248/231|0.85449 / 0.19166 / 0.66283|4/9/4/10|0.84376 / 0.19902 / 0.64475|
|Q2|0/0/0/0|—|279/279/276/273|0.84844 / 0.18635 / 0.66209|
|Q3|0/0/0/0|—|299/298/297/299|0.84583 / 0.18549 / 0.66035|
|Q4|0/0/0/0|—|300/300/300/300|0.83979 / 0.18674 / 0.65305|

M 的持续错误组总体 worst_signed 略高于持续正确组，两组 gap 都约为 0.66。在唯一有两组图像的 Q1，持续错误组的 worst_signed 较低、gap 较大。Q1 的持续正确图像很少。D 在 Q1 的持续错误三项为 0.85462 / 0.18309 / 0.67152，持续正确为 0.84273 / 0.21709 / 0.62563，后者仅 7/9/3/10 张。Q2–Q4 同样缺少持续错误图像。该分层受 B 正误和 margin 符号的结构性关联限制。现有差距支持直接检验方向干预能否改变分类，无法从这些组均值推出分类收益。

## 冻结条件

沿用 CUB StageA0、FT0–FT3 的 12 个 B（DINO-Adapter）、D（C3T Top-1）、M（C3T Top-3）端点，epoch 20、1,500 次更新。主分析为 **M、语义旋转、比例 0.25、重新计算概念概率**。每个端点均运行全套对照。预先固定 0、0.1、0.25、0.5，所有比例均报告。Phase 1 归档的 original positive/negative context、p、logits 和 W 通过完成回执验签。权重读取原 checkpoint，要求 W 与归档逐元素相同，原生读出须通过逐图回放检查。[端点预检](polarity_intervention/common.py) · [原生回放参考](cub_heldout_polarity/native.py)

|条件|每个图像 × 概念位置的操作|
|---|---|
|A 原始|原正负 context 直接进入 checkpoint 的原生读出|
|B 语义|在单位球面上向本端点的全局概念方向转动角度 fθ|
|C 随机|在同一位置转动相同角度 fθ，切向从单位切平面均匀采样|
|D 反向|沿 B 的反向切向转动相同角度 fθ|

C 使用五个预设随机种子 101、211、307、401、503。PCG64 按随机种子及封存图像行号生成标准高斯向量，再投影到该概念的切平面。同一方向用于全部比例。各端点共享基础噪声流，各自使用其原始半差确定切平面和角度。A 只计算一次。B、C、D 各自验证零比例的端点恒等映射，并执行概率与分类回放。每个端点共 29 个条件，同时输出 native_p 和 fixed_p 两条读出路径。

## 方向、读出与权限

- 每个概念只纳入原 TRAIN-L600 代理对该概念可靠的类别。分别对正类和负类的 W 块做类别等权平均，取正减负并单位化。无正类、无负类或差向量为零时，该概念跳过旋转，报告类别支持数。各自的语义方向只依赖该模型的 W 与封存的代理。
- 每个图像使用全部几何上可旋转的位置。零角度与退化位置逐位复制原始 FP32 端点。发生旋转的位置按 m ± d′ 重建。每个位置可以记录多个异常原因。按实际送入读出层的端点检查中心、半差范数、旋转角和有向弧误差。数值失败即停止。[公式与容限](POLARITY_INTERVENTION_MATH_CHECK.md)
- 正负 context 为原生 context 生成器激活后的端点。重建后按原顺序拼接，进入原共享 `concept_prob_generators.0` 及 sigmoid，再经过概率混合与 `c2y_model.0`。固定原 p 的辅助路径使用相同的重建端点和原分类头。正式预测为 FP32 CPU、batch 16、四线程、inference mode。
- 预测进程的项目数据白名单包含算方向所需的 TRAIN-L 代理、权重及匹配回执、带原模型输出的 Phase 1 端点归档。VAL 真实类别、image-level concept 真值和包含任务标签的 Phase 1 配置都在该进程的允许输入之外。12 个端点的输出统一封存为 `PREDICTIONS_COMPLETE.json` 后，独立的评分进程才获得评价输入。图像行号仅用于对齐、随机流与异常记录。[预测入口](polarity_intervention/predict.py) · [评分入口](polarity_intervention/score.py)

## 离线评价与筛选

任务指标使用全部 1,198 张固定 VAL 图像。Overall Accuracy、200 类 Macro-F1、支持类平均召回率（Balanced Accuracy）按百分数报告，变化按百分点。分类 margin 为真实类 logit 减最高非真实类 logit。纠正与恶化逐图相对同 FT、同模型的 A 判定，数量之差必须与准确率变化一致。

极性评价同时给出全局语义余弦及其正比例、固定同 seed 历史 B Top-3 非真实竞争类上的 R_sign 和 R_align。后两项使用可靠且相反的 TRAIN-L 属性符号、该端点自己的头差和实际半差。另对至少有两个有效 rival 的概念报告实际 worst_signed。一个端点内全部旋转共享头、rival 与支持集，rho 固定，故 Δgap = −Δworst_signed。Rival 和真实类只在离线评价使用。各项先在每图可定义位置或三元组内平均，再跨可用图像等权平均；CSV 保留分母。评分器独立重放几何，并核对实际正负端点字节摘要，使所评几何与已封存预测一致。语义余弦也用于检验规定的旋转是否实现。

概念评价使用已有、独立于类别代理的原始图像级 MTurk 回答。VAL1196 的封存字节区间排除 ID 3310、10474；仅 certainty=4、二元且无冲突的回答有效。历史回执覆盖 1,047 张有合格回答的图像和 73,435 个图像–概念位置。评分按固定区间 `pread`，逐块验签，并核对目标和 mask 数组摘要；混合标注源不做整文件读取。Concept Accuracy 为原生 p≥0.5 与这些回答的一致比例，另报概念 Macro-F1、Balanced Accuracy 和覆盖率。任务分母仍为 VAL1198。冻结模型看中心裁剪，人工回答描述原图。[既有图像级评价](CUB_IMAGE_LEVEL_INTERVENTION_REPORT.md) · [有界读取实现](cub_image_level_intervention/annotations.py)

主比较预设为 M、native_p、B 对照、f=0.25 相对 A。四个 FT 等权，各 FT 内将 5 个 C 方向的准确率取均值，然后计算语义减随机。另列每个随机种子、语义减反向、逐 FT 绝对成绩和配对差。筛选要求平均准确率提升 ≥0.5 pp、至少 3/4 FT 提升、平均语义减随机 >0。对于“概念预测性能不存在明显退化”，原请求未指定非劣界值；四个 FT 的概念准确率均不降时自动满足此项，任一 FT 下降时保留幅度和覆盖率待判。四个 FT 使用相同图像；随机方向是对照重复。筛选结论仅用于后续研究决策。

## 本机执行

在终端执行下列一行。启动脚本在子 Bash 中设置项目路径、CPU 环境和线程数，依次进行人工测试、输入预检、正式预测、离线评分和汇总。末尾的错误处理让已启用 errexit 的交互终端也能保留提示符。

```bash
bash /home/ubuntu/PycharmProjects/C3T/polarity_intervention/run_owner.sh || echo '运行已停止，日志路径见上方。'
```

每次调用的标准输出、错误和退出码保存在 `polarity_intervention/runs/logs/` 下的独立日志，终端会打印完整路径。给脚本传入 `--check-only` 可单独执行人工测试和输入预检。[本机启动脚本](polarity_intervention/run_owner.sh)

正式输出目录为 `polarity_intervention/runs/stagea0_ft0123/`。如果上一次预测已记录 STOP 且缺少整批预测完成回执，启动脚本先把整次尝试移到同级 `stopped-*/stagea0_ft0123/`，再从 12 个端点重新生成预测。已有阶段完成回执时从后续阶段继续，评分与汇总核验其输入摘要。预测数组约 0.85 GB。最终报告为 `POLARITY_INTERVENTION_REPORT.md`。

|产物|内容|
|---|---|
|config.json、prediction_audit.json、position_exceptions.csv|条件顺序、源代码与端点指纹、每概念正负类支持、几何残差、逐位置异常及各条件的端点摘要|
|FT*_*.npz、PREDICTIONS_COMPLETE.json|12 个端点的原生概率、原生 logits、固定 p 的 logits，及统一完成回执|
|per_seed_metrics.csv、evaluation_access.json|696 个端点／条件／读出组合的指标、覆盖、异常分母和评价权限|
|phase1_absolute.csv|K=3、5、10 持续错误／正确的绝对几何指标，含 B 端点、margin 分层、逐 FT 和样本 SD|
|paired_per_seed.csv、cross_seed_summary.csv、primary_M_comparisons.csv|同 FT 配对、跨 FT 样本 SD 与方向计数、主分析的逐 FT 随机及反向对照|
|SCREEN.json、POLARITY_INTERVENTION_REPORT.md、SUMMARY_COMPLETE.json|预设筛选项、正式报告及最终产物摘要|
