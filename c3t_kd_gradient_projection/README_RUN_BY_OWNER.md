# C3T-KD 联合梯度投影：仅由所有者执行

项目：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS`。

这是已批准的唯一非对称联合投影实现。没有新增模型参数、推理分支、损失或可搜索参数。所有新增文件位于 `c3t_kd_gradient_projection/`；原 B-KD/C3T-KD、StageA0/1、DINO、probe 和历史结果只读。

**交付时状态：仅人工静态审查；作者未执行任何程序。没有新数值 PASS 或性能结果。**

## 固定内容

- 初始化分别为认证 clean StageA0、独立 StageA1 epoch100；二者 FT seed 都是0。基础 KL 教师分别是自己的 StageA checkpoint，不能互换。
- 原 B 结构、F0基础损失、Top-3 C3T、KD 全部复用已有函数：KD T=2、T²、双实际视图平均、系数1；Top-3合法三元组均值、系数0.1。
- S=`core.concept_context_generators.*`、`adapter.1.*`、`adapter.0.*`，视为一个联合向量。当 `<g_KD,g_0.1C3T><0` 且 C3T 范数非零时，仅修改 KD 的冲突分量。head/probability参数的原总梯度不投影。
- 原 Adam、20epoch、75步/epoch、1500更新、TRAIN4796/L600、原两个视图/翻转特征/RNG、冻结骨干/FC/BN 不变。
- 没有训练/评价超参数命令行选项。不能改协议追求正结果，不能重训原对照。

## 依赖和输入

使用项目现有 `.venv`、PyTorch、Torchvision、NumPy、Pillow、已有 CEM/SSCBM 依赖。运行时严格比对历史 backend，不自动安装、下载、替换模型或切换CPU。

两套历史 KD run、其 source_snapshot/RUN、原 B/Top-3 输入认证、TRAIN 图像、L600名单/112维概念顺序、TRAIN双视图 DINO缓存、官方权重及 probe、已认证双视图教师 logits 都必须保留。不会复制或改写历史文件。缺失、哈希不一致、部分失败记录都导致停止，不能用缓存替代或伪造登记。

- StageA0：`clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`。
- StageA1：`c3t_stagea1/runs/stagea1_ft0/stagea/clean_sscbm_seed1_final_epoch100.pt`。
- 教师：`rced/runs/seed0/teacher/probe_epoch100.pt`，不重新训练。
- 教师目标：`c3t_strong_teacher_kd/runs/stagea1_ft0/TRAIN_TEACHER_logits_two_views.npz`，两初始化共用，按实际 flip 取缓存。
- 原冻结对照：`c3t_kd_cross_initialization/runs/stagea0_ft0/{A,B}/`；`c3t_strong_teacher_kd/runs/stagea1_ft0/{B_KD,C3T_KD}/`。

## 四阶段命令

每条命令必须在新的本机进程运行。不要在预加载 NumPy/Matplotlib 的 IDE console 或 notebook 中调用入口，不要由大模型执行。

### 1. 两初始化 preflight

只认证 TRAIN 身份、配置、哈希和已有教师缓存，不加载模型，不读取VAL/TEST。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_kd_gradient_projection.run --stage preflight --stagea-seed 0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_kd_gradient_projection.run --stage preflight --stagea-seed 1
```

### 2. 两初始化 technical check

包括：继承的Top-3/KD代数检查、联合投影解析/零/非负/极小非零/非有限案例、固定TRAIN首64张、分组真实VJP、历史初始损失/梯度范数/RNG重放、原生logits等价、教师翻转对应、U污染不变性及原U权限断言、真实FP32无冲突/零方向Adam等价、临时真实模型一步投影Adam与直接指定梯度对照、冻结和RNG审计。

技术副本会执行明确登记的临时Adam操作；正式训练更新数仍为0，副本不保存为训练checkpoint。通过后才写顶层 `TECHNICAL_PASS.json`。两个初始化都通过之前，任何正式训练入口都会停止。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_kd_gradient_projection.run --stage check --stagea-seed 0 --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_kd_gradient_projection.run --stage check --stagea-seed 1 --device cuda:0
```

看到两次真实 `JOINT_PROJECTION_TECHNICAL_PASS`，并核对两份 `TECHNICAL_PASS.json` 后才能运行下一阶段。历史KD的PASS和 `inherited_input_certification/` 内的输入认证都不是新投影的PASS。

### 3. 两个正式训练端点

每条命令只训练一个新模型，重新严格初始化，不继承技术副本、已训练KD端点或Adam状态。与各自历史C3T-KD的1500步样本/增强/特征/教师logits/RNG凭据逐步比对。没有中途VAL、最佳epoch、自动恢复或重试。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_kd_gradient_projection.run --stage train --stagea-seed 0 --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_kd_gradient_projection.run --stage train --stagea-seed 1 --device cuda:0
```

增加了参数VJP、投影、梯度和Adam位移诊断的计算与显存开销；不是同墙钟时间实验。原图像前向、教师目标、训练曝光和optimizer更新预算保持不变。新耗时/峰值显存须以本机记录为准，交付时没有实测值。

### 4. 固定末轮VAL评价

**两个新端点均已完成并认证后**才允许任何新VAL评价。不访问TEST。每条命令只推理本初始化的新模型，复用同初始化已经冻结的B-KD/C3T-KD预测；不再推理旧对照或选择成员。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_kd_gradient_projection.run --stage evaluate --stagea-seed 0 --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_kd_gradient_projection.run --stage evaluate --stagea-seed 1 --device cuda:0
```

没有TTA或集成。仍用CenterCrop299原确定性路径，经112×32原生embedding和c2y分类。VAL概念GT仅用于指标计算，不进入模型。StageA0历史评价未单独导出VAL_manifest，本实现使用其原先已经认证的StageA1 manifest桥接，检查原审计链接、全部ID/标签/顺序/图片哈希，禁止不一致拼接。

## 输出和需要回传的文件

两个输出目录：

```text
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_kd_gradient_projection/runs/stagea0_ft0/
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_kd_gradient_projection/runs/stagea1_ft0/
```

每个目录交回：

- `RUN.json`、`resolved_protocol.json`、`PREFLIGHT_PASS.json`、`TECHNICAL_PASS.json`。
- `projected/initialization_and_scope.json`、`training_audit.json`、`epoch_curves.csv`。
- `projected/batch_receipts.csv`、`gradient_projection_batches.csv`、`conflict_summary.json`、`loss_gradients_and_conflicts.json`、`TRAIN_exposures.npz`。
- `TRAINING_COMPLETE.json`、`FINAL_VAL_COMPLETE.json`。
- `evaluation/` 全部文件：`RESULTS.md`、`DECISION.json`、`EVALUATION_AUDIT.json`、`VAL_metrics.csv`、`VAL_paired_deltas.csv`、`VAL_paired_image_changes.csv`、`VAL_200_class_metrics.csv`、`VAL_200_class_paired_deltas.csv`、`VAL_112_ClassLevel_concept_metrics.csv`、`VAL1197_metrics.csv`、`VAL1197_paired_deltas.csv`、`VAL_manifest.csv`、`VAL_image_predictions.csv`、`VAL_predictions.npz`、`VAL_confusion_matrices.npz`、`TRAIN_conflict_summary.json`。
- 如失败：全部 `FAIL_*.json`、`FAIL_LOCK.json` 及 `access_audits/`，不要删除或改写。

无需回传大体积 `projected/model_epoch20.pt`、重复 `source_snapshot/`、`.cache/` 或 `inherited_input_certification/source_snapshot/`；这些必须在本机保留用于复核，不能因轻量回传而删除模型或证据。

## 读数与停止规则

`gradient_projection_batches.csv` 每批记录各组的真实KD/C3T内积/余弦/范数、基础梯度、投影前后KD范数和联合内积、计划修正和实际总梯度变化、实际Adam位移与加权C3T梯度的内积。`delta_theta_dot_C3T<0` 仅表示该步位移的一阶C3T下降方向；不能冒充VAL收益或Adam全程保证。

loss列仍是原标量目标，没有“投影后loss”。概念Macro-F1沿用原实现，为112个概念正类F1的均值，概率阈值0.5；与任务200类Macro-F1分别报告。

冲突比例同时给全部batch和两梯度都非零的可定义batch分母，零范数余弦记空值/null。Context/adapter组是诊断维度，**不分别触发投影**。

主要性能比较为新模型减原C3T-KD，同时报告新模型减原B-KD，两个初始化都完整报告；1198主结果和剔除已知重复VAL3310的1197敏感性并列。类级概念代理指标不等于图片级忠实性或干预能力。

任一技术/权限/身份检查失败即停止，保留失败锁和记录，不自动更换batch、epsilon、阈值、投影范围、容差、权重或方法。源码修改后旧RUN不再适用，不修改其登记哈希。技术通过不等于性能通过；性能失败或不稳定也不继续搜索变体。
