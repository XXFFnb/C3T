# 固定强教师KD：StageA0 FT0配对复现

代码：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_kd_cross_initialization/`。

新结果：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_kd_cross_initialization/runs/stagea0_ft0/`。

本实现只经人工静态阅读，未由助手执行。当前没有新的数值PASS或StageA0 KD结果。所有阶段由所有者执行，禁止跳过技术检查、覆盖历史文件、换教师、调整超参数或读取TEST。

## 两个端点

- **A = B_KD**：成功的DINO-Adapter B架构 + 固定强教师KD。
- **B = C3T_KD**：相同架构、基础损失和KD + 原始Top-3 C3T，权重0.1。

这里A是实验组名，**不是**旧`dino_sscbe`的Self-Adapter A。两个新端点均调用原工厂的DINO-Adapter模式`make_student(..., "B", ...)`。

学生初始化和基础0.05×KL教师均为认证clean StageA0 epoch100。外部DINO probe、T2/系数1/T²/双视图均值与成功StageA1 KD完全相同。原生CE、主视图合法L600概念BCE、Adam、学习率、冻结范围、BN及20epoch/1500updates保持不变。

只复用StageA1的**TRAIN双视图教师目标**，不复用其学生权重或TECHNICAL_PASS。该缓存由固定DINO/probe及同一批TRAIN视图决定，与学生StageA初始化无关；代码仍会核对身份、全部ID/label/图片SHA及实际视图目标。

## 依赖与原始文件

使用项目现有`.venv`，环境必须与历史FT0审计精确一致；不自动安装、下载或CPU降级。保留当前项目已有F0、DINO-Adapter、C3T/Top-3及StageA1 KD源码和各自注册快照。

必须保留：

- `clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`及其认证来源/合法L成员记录。
- `dino_sscbe/runs/seed0/`的原B权重、训练审计和1500批receipt、TRAIN双视图CLS/schedule及审计。它的VAL CLS仅在最后评价读取。
- `multi_competitor_c3t/runs/stagea0_ft0123/`的FT0 M权重/审计/receipt、TRAIN-L属性与概念顺序、完成记录及源码快照。
- **完整**`c3t_strong_teacher_kd/runs/stagea1_ft0/`的RUN/source_snapshot、两臂权重/训练审计/receipt、TECHNICAL_PASS、TEACHER_TARGETS_AUDIT、`TRAIN_TEACHER_logits_two_views.npz`和最终VAL预测/审计。轻量ZIP没有这些大数组/权重，不能代替本机原目录。
- 原`rced/runs/seed0/teacher/`的官方权重/身份、probe epoch100、TRAIN特征/logits及其认证记录。

不会重新生成DINO视觉特征或训练probe。技术检查仅在真实TRAIN首批上重放固定probe目标并验证RNG隔离；StageA1 VAL结果不进入训练阶段。

## 四阶段命令

每一阶段成功后再手动执行下一条。

1. **Preflight**：原始TRAIN、StageA0来源、教师目标、源码与历史输入合同认证；不构建模型。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_kd_cross_initialization.run --stage preflight
```

成功标记：`CROSS_KD_STAGEA0_PREFLIGHT_PASS`。

2. **Technical check**：新StageA0专属认证，零optimizer更新，无VAL/TEST。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_kd_cross_initialization.run --stage check --device cuda:0
```

成功标记：`CROSS_KD_STAGEA0_TECHNICAL_PASS`。检查初始原生输出、原B/M去掉新KD时的首批loss/梯度重放、K1/Top-3数学与mask、KD解析梯度、教师detach、实际翻转目标、U监督污染不变性及冻结参数/BN/RNG。**没有这个新PASS，不允许训练。**

3. **Train**：A、B分别从同一StageA0和FT0初始化，各1500updates；全程不读VAL。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_kd_cross_initialization.run --stage train --arm all --device cuda:0
```

也可依次将`--arm all`换成`--arm A`和`--arm B`分开执行同一对实验；B要求A已经完成。已完成且身份未变的端点只读复用，部分端点不自动续训。没有其他seed/K/温度/权重参数。

4. **Evaluate**：两个epoch20端点完成后，原VAL1198一次统一评价，并认证、复用StageA1保存的完整预测。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_kd_cross_initialization.run --stage evaluate --device cuda:0
```

不重新推理StageA1，不选择epoch，不TTA、不集成。若旧预测的SHA、ID、label、图片顺序或重算指标不匹配，则停止，不拼接数据。失败保留FAIL及FAIL_LOCK，不能删锁、修改RUN、放宽容差或重试寻求正结果。

## 结果与回传

主报告位于新run的`evaluation/`：

- `RESULTS.md`、`DECISION.json`、`EVALUATION_AUDIT.json`
- `VAL_metrics.csv`：StageA0 A/B及StageA1 A/B，全部含task和ClassLevel概念指标。
- `VAL_paired_B_minus_A.csv`、`VAL_paired_image_changes.csv`
- `CROSS_INITIALIZATION_GAIN_COMPARISON.csv`：1198/1197的两组B−A及其差值，不使用四舍五入后的81.72/81.80计算。
- `VAL1197_metrics.csv`、`VAL1197_paired_B_minus_A.csv`
- `VAL_200_class_metrics.csv`、`VAL_200_class_paired_deltas.csv`
- `VAL_112_ClassLevel_concept_metrics.csv`、`VAL_image_predictions.csv`、`VAL_predictions.npz`

回传上述报告/CSV及运行根目录的RUN、resolved_protocol、INPUT_CONTRACT、PREFLIGHT_PASS、TECHNICAL_PASS、TEACHER_TARGET_REFERENCE、ALL_TRAINING_COMPLETE、FINAL_VAL_COMPLETE；两臂的training_audit、initialization_and_scope、epoch_curves、loss_gradients_and_conflicts、TRAIN_200_class_coverage及batch_receipts。失败时同时回传访问审计和完整FAIL，不必上传模型/视觉特征等大文件。

## 预先冻结的解释口径

首要问题是**同一StageA0下B−A**，然后比较与已有StageA1的B−A之差；不沿用上一轮相对无KD Top-3提升1pp的目标。净收益为0或负时直接报告；不改KD或Top-K。

StageA1现有979/1198和980/1198只代表净多1张正确，并不代表只发生1次预测改变。两套初始化各只有一个FT0；即使两次正向也不自动证明稳定、显著或具有实际意义。切换StageA时同时切换了基础KL教师，跨初始化差异不能独立归因于学生初始化。

概念Accuracy/F1基于预处理class-level代理标签，不等于图片级忠实性；干预能力NOT AVAILABLE。主VAL保留已知TRAIN3340/VAL3310重复，固定1197敏感性剔除3310；本轮不读取TEST，也不能声称项目历史未访问过TEST。
