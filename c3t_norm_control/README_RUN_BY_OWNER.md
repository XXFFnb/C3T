# C3T固定范数2×2对照：由项目所有者运行

交付目录：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_norm_control/`

默认结果目录：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_norm_control/runs/stagea0_ft0123/`

助手只编写代码、阅读源码并人工静态核对；没有执行程序。**当前为静态有条件通过，数值检查尚未运行。先完成阶段1、2并确认技术PASS，再运行阶段3。** 不得把代码交付当成数值验证通过。

## 文件与固定设计

| 文件 | 用途 |
| --- | --- |
| `method.py` | 同视图冻结C0半径、实际Context投影、受控native前向、权限/来源/完成门槛 |
| `check.py` | 分阶段轻量解析及真实TRAIN数值检查，0更新 |
| `train.py` | B_fixed/D_fixed，微调Seed0–3配对，1500更新/臂 |
| `evaluate.py` | 全部8个新端点完成后，冻结TRAIN方向诊断及一次VAL收集 |
| `summarize.py` | 仅读已保存输出，汇总2×2逐种子差值、交互与配对指标 |
| `protocol.json` | 唯一固定配置、原来源/模型身份、预先登记的数值检查精度 |
| `STATIC_REVIEW.md` | 人工审查结论、源码依据、运行门槛和不可识别性限制 |

原B/D只读、不重训。新增B_fixed只使用原B损失；D_fixed增加原0.1 C3T。两者在全部两视图、全部TRAIN图像、全部112槽共同固定实际半差异范数到同视图冻结C0的R。受控Contexts重新生成p，所有训练损失和末轮推理均沿原生112×32→3584→200路径。

总计新增8个训练端点，20epoch×75steps=1500更新/端点。Seed0–3均从相同StageA0初始化，**不是四个独立StageA**。不使用TEST、不选择最佳epoch/seed、不修改损失/半径/学习率/预算。

## 运行前必须已有的依赖

沿用已经成功运行B/C3T的项目虚拟环境及全部原依赖，不新增包、不自动下载DINO：

- clean C0：`clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`。
- 已认证的原B TRAIN原始/水平翻转CLS缓存、TRAIN身份及合法600张L名单、112维概念顺序。
- 原B四个微调种子的schedule、逐批像素/视图/CLS/RNG收据及训练审计。
- 原B/D四种子的epoch20 checkpoint及原VAL预测；只在末轮收集阶段读取权重/VAL结果，不追加训练。
- 原代码及历史元数据保持不变。代码会对照protocol中既有认证记录核实来源SHA；本交付未自行运行重新哈希。
- 本机CUDA环境须与既有B/C3T收据一致。默认`cuda:0`；线程、TF32、cuDNN等沿用原设置，环境不一致会停止。

C0、原DINO缓存及原模型任何依赖缺失/哈希不符都停止，不回填随机权重、不复制模型改名、不自动重训旧组。TRAIN-U概念标签维持NaN，R不需要任何概念GT。

## 阶段1：CPU解析数值检查，0模型、0更新

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_norm_control.check --stage algebra
```

预期成功标识：`ALGEBRA_PASS`；输出`ALGEBRA_CHECK.json`。

检查解析Jacobian、固定中心差分、R=0两种情况、R>0且raw d=0必须拒绝、非零极小d的精确公式及有限VJP。只做小张量计算，但来源和源码核验仍有文件读取/哈希成本。

投影没有分母epsilon。有限差分步长1e−6仅用于检查；优化器原eps=1e−8不变，二者均不能用来替换投影的ρ。

## 阶段2：GPU原生接口检查，16图32视图、0更新

仅在阶段1成功后运行：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_norm_control.check --stage native --device cuda:0
```

固定取Seed0 epoch1已保存顺序中的首8张合法L与首8张U，并保留原顺序；不按类别、错误、margin或性能挑选。保留两视图和匹配CLS。该检查需要完整TRAIN元数据/缓存权限核对，并对同一32视图进行多次C0/原B/固定分支回放，**不是只做32次总图像forward**。

验证：

- 初始C0、原B零适配器、固定分支的p/Contexts/native embedding/logits一致性和相同top1。
- 所有112组概率生成器读取受控Contexts；原head直接回放一致。
- 实际FP32 Context半差异范数满足预先登记误差界，方向/m保留。
- 原C3T的最终Context导数与原始Context投影Jacobian、梯度有限性。
- TRAIN-L主视图BCE权限、U NaN、无次视图概念监督、BN/冻结参数不变。
- 不更新任何参数，不创建optimizer，不评价VAL/TEST或训练准确率。

预期成功标识：`TECHNICAL_CHECK_PASS optimizer_updates=0`。同时生成：

```text
NATIVE_CHECK.json
TECHNICAL_CHECK_COMPLETE.json
TRAIN_INPUTS.json
RUN.json
resolved_protocol.json
source_snapshot/
TRAIN_ONLY_PREFLIGHT.json
TRAIN_L_attributes.npz
TRAIN_L_attribute_members.csv
TRAIN_L_class_attributes.csv
TRAIN_only_class_pair_coverage.csv
TRAIN_only_class_coverage.csv
FROZEN_TRAIN_L_IDENTITY.json
```

**只有ALGEBRA_CHECK、NATIVE_CHECK及TECHNICAL_CHECK_COMPLETE均为PASS，且源码/配置/输入哈希仍匹配，才进入正式训练。** TRAIN小样本没有可用方向信号也会停止，不能换样本或加直通梯度来通过。

任一步失败：停止，保留`failure_check_*.json`及已生成检查文件，回传复核。不得添加epsilon、改变零值规则、容差、半径倍率、权重、学习率或训练轮数。成功技术门槛只说明接口与数值可用，不说明方法有效。

## 阶段3：四种子、两个新臂正式训练

只有阶段2技术PASS后，由你单独执行：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_norm_control.train --seed all --arm all --device cuda:0
```

依次训练Seed0、1、2、3的B_fixed与D_fixed。原B/D不重新训练。每臂重置对应微调seed、独立从C0初始化，并逐批对照该seed已有B的1500条输入/RNG收据。两组实际r及有效C3T槽位可随模型不同，保留原规则，不强制mask相同。

可分种子顺序运行，命令如下；仍须完成全部8个端点才开放VAL：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_norm_control.train --seed 0 --arm all --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_norm_control.train --seed 1 --arm all --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_norm_control.train --seed 2 --arm all --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_norm_control.train --seed 3 --arm all --device cuda:0
```

不应同时启动同一输出目录的多个写入进程。完成端点只读复用，不追加更新；部分端点保留且不自动续训/覆盖。无技术PASS凭证、关键源码改变或输入改变时，训练入口在runtime/CUDA模型加载之前拒绝启动。

每批检查实际投影和有限性；R=0严格d=0；R>0且raw d=0或数值超差立即停止，不跳过该图或挑选成功种子。每轮写入训练损失、覆盖、范数/梯度和冻结参数审计，无中间VAL。

全部成功后生成`ALL_TRAINING_COMPLETE.json`。Seed0可以先完成技术检查，但不能看其性能后修改规则；入口没有提前VAL模式。

## 阶段4：全部端点完成后的冻结TRAIN方向诊断

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_norm_control.evaluate --stage train --device cuda:0
```

这里`train`表示**读取TRAIN-L600做冻结前向诊断**，没有训练或optimizer。四组都用同一C0选定的竞争类/头差和同一合法属性mask，记录有符号方向余弦、零/缺失方向、raw/actual d范数、m、p及当前head差范数。不能将其作为未见样本泛化。

输出`train_diagnostic/`和`TRAIN_DIAGNOSTIC_COMPLETE.json`。

## 阶段5：固定末轮一次VAL收集

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_norm_control.evaluate --stage val --device cuda:0
```

只读取原VAL1198；无TEST。四组逐seed读取固定epoch20权重，原自由范数B/D必须重现历史保存的逐图VAL预测；不一致停止，不拼接、不覆盖。受控模型在VAL同样使用冻结C0同视图R，概率及分类头不使用任何GT输入。

类级VAL概念GT仅用于统一末轮报告，不能称为图片级忠实性。既有TRAIN/VAL重复内容在划分审计披露，本轮不改1198张主评价协议。

输出`evaluation/`和`VAL_COMPLETE.json`。已成功完整收集的阶段再次调用只核验产物后复用，不重复模型前向。

## 阶段6：只读结果汇总

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_norm_control.summarize
```

不加载模型，不读取原图/原始数据集。主报告：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_norm_control/runs/stagea0_ft0123/summary/SUMMARY.md`

汇总包含：

```text
VAL_metrics_all_four_groups.csv
VAL_all_200_class_metrics.csv
VAL_all_200_class_deltas.csv
VAL_class_level_concept_metrics.csv
VAL_paired_deltas.csv
VAL_paired_image_changes.csv
seedwise_factorial_effects.csv
group_mean_sample_std.csv
paired_effect_mean_sample_std.csv
VAL_radius_statistics.csv
TRAIN_L600_fixed_C0_coordinate_geometry.csv
fixed_controls_final_epoch_curves.csv
summary_audit.json
SUMMARY.md
```

指标以fraction列存储；差值列`*_pp`为百分点，均值表`mean_percent`为百分数，`sample_std_pp`使用样本标准差ddof=1。同时报告Delta_free、Delta_fixed、交互量及B约束效应，不能挑最好seed或换成独立StageA表述。

## 回传文件与保留项

请回传：

1. `summary/`全部文件，以及`SUMMARY_COMPLETE.json`。
2. 根目录`RUN.json`、`resolved_protocol.json`、`TRAIN_INPUTS.json`、三个技术检查JSON、`ALL_TRAINING_COMPLETE.json`、`TRAIN_DIAGNOSTIC_COMPLETE.json`、`VAL_COMPLETE.json`、`student_environment.json`。
3. `train_diagnostic/`、`evaluation/`全部导出（含预测/几何NPZ、manifest、checkpoint身份、权限及推理审计）。
4. 每个`finetune_seedN/B_fixed/`和`D_fixed/`中的`training_audit.json`、`initialization_and_scope.json`、`epoch_curves.csv`、`batch_receipts.csv`、`auxiliary_gradient_magnitudes.json`、`q_derivative_and_gradient_routes.json`、`gradient_and_freeze_audit.json`、`zero_adapter_C0_replay.json`、`TRAIN_actual_class_supervision.csv`及任何failure文件。其余合法监督计数/epoch收据请本地保留以备复核。
5. 本次8个源码/协议/说明文件及原批准报告。模型权重、DINO缓存、原图不必放入轻量回传包，但必须原样本地保留。

最终每图每槽R与raw/actualρ保存在预测/几何NPZ；可复算半径误差。训练收据逐批记录实际误差上界、raw/actual最小范数、R/ρ范围及零值数；异常会停止并报告批内视图/概念位置。Context完整正负差异范数=2×半差异范数，比较时不能混用口径。

## 失败、资源与解释边界

- `--run-tag NAME`仅切换本隔离目录中的输出位置，所有阶段须一致；不是新的种子或方法。只有经人工确认的纯实现/I/O修复才可新建技术检查目录，不能用于丢弃失败/不利性能运行。完整端点不自动覆盖，部分输出不自动删除。
- 已保存预测后的纯汇总导出失败可用`summarize --summary-tag summary_export_repair`写另一目录，不重新评价或训练；保留原失败记录。收集阶段部分失败不提供静默继续或换模型机制。
- 沿用既有冻结C0 Teacher前向取得训练R，无新DINO forward或新教师。每次原生检查有多次同视图回放；末轮TRAIN600和VAL1198各增加一次共享C0半径前向，并为16个固定端点执行冻结学生前向。具体秒数/显存由你的运行审计提供，本交付未测量。
- 固定范数减少径向自由度并改变Jacobian与训练难度；R/ρ、m/p/head可补偿。正向Delta_fixed只支持固定范数条件下仍有效，负向也不能单独证明原C3T主要靠范数。
- 禁止报告“方向贡献占比”或按结果修改半径、epsilon、损失、学习率、预算和算法。没有新TEST访问命令。
