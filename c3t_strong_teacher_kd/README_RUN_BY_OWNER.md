# 固定StageA1强教师KD：所有者执行说明

源码目录：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_strong_teacher_kd/`。

结果目录：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_strong_teacher_kd/runs/stagea1_ft0/`。

本目录代码由人工静态审查交付，尚未执行。唯一入口是`python -B -m c3t_strong_teacher_kd.run`。没有自动安装、下载、CPU降级、参数搜索、TEST入口、自动续训或输出目录切换选项。

## 固定内容

- 两个新端点：`B_KD`和`C3T_KD`。共同初始化为已完成的独立StageA1 epoch100，FT Seed0。原StageA1 B和Top-3 M保持只读，不重新训练。
- 基础KL教师为**冻结StageA1 epoch100**，与旧StageA1实验相同；不加载StageA0 C0作为基础教师。
- 新增KD为`4 * KL(softmax(t/2) || softmax(s/2))`，系数1.0；类别求和，两个实际视图共2n张取均值。保留原CE、0.05基础教师KL及0.1主视图L概念BCE。`C3T_KD`另加原始Top-3全批有效三元组均值损失，系数0.1。
- 使用现有官方DINO双视图CLS缓存和冻结epoch100线性probe。技术检查生成两套TRAIN logits；正式训练不构造外部probe，按实际flip_mask取目标。不会重算或选择教师VAL结果。
- 每臂20epoch×75updates=1500；Adam和原B全部学习率、参数范围、数据权限、BN策略、样本顺序及视图种子不变。学生没有新增参数或分类旁路。

## 本机依赖与必须保留的既有文件

使用项目现有`.venv`，与历史StageA1运行环境精确比较（包括CUDA设备、torch/torchvision/NumPy/Pillow及数值配置）。已存在依赖包括PyTorch、torchvision、NumPy、Pillow，以及原SSCBM/F0导入链中的Lightning、metrics等；本实现不代替所有者安装依赖。

必须保留以下原始目录与其中的源码快照/认证记录，不能只留下checkpoint：

- `c3t_stagea1/runs/stagea1_ft0/`：StageA1 epoch100、原B/M共同输入合同、原B完整训练记录和VAL预测。
- `c3t_stagea1_top3/runs/stagea1_ft0/`：原Top-3 M epoch20、1500批receipt、RUN/source_snapshot及VAL预测。
- `multi_competitor_c3t/runs/stagea0_ft0123/`：原Top-3目标与技术检查的注册源码快照；不会读取其VAL结果或训练模型。
- `rced/runs/seed0/teacher/`：官方assets、原始TRAIN特征/logits、`probe_epoch100.pt`、probe/feature审计；以及同运行根目录的TRAIN manifest、RUN/source_snapshot。
- `dino_sscbe/runs/seed0/`：`TRAIN_DINO_views.npz`、TRAIN schedule及审计；其`evaluation/VAL_DINO_features.npz`只在两个新端点完成后的评价阶段读取。
- 原TRAIN pickle、合法L600成员认证文件、112维概念映射及图片来源摘要。旧图片缓存/数据不能被新数据替换。
- `c3t_fixed_tta/import_boundary.py`仅提供标准库实现的可选SDK探测验证工具；不读取TTA运行目录、模型或结果。

StageA1初始化：`c3t_stagea1/runs/stagea1_ft0/stagea/clean_sscbm_seed1_final_epoch100.pt`。

外部教师probe：`rced/runs/seed0/teacher/probe_epoch100.pt`。官方视觉模型：同目录`assets/dinov2_vitb14_pretrain.pth`。训练复用认证CLS缓存，不重新下载或重新训练。

## 四阶段命令

以下均由所有者执行。每阶段成功后再进入下一阶段。

1. **Preflight：TRAIN数据、源码、权重文件摘要及教师来源认证；不构建模型。**

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_strong_teacher_kd.run --stage preflight
```

预期成功标记为`STRONG_KD_PREFLIGHT_PASS`。本阶段会读取合法TRAIN图片以核实原身份摘要，并核对既有TRAIN特征/顺序；不会读VAL数据或TEST，不等于数值技术检查已通过。

2. **Technical check：代数检查+真实TRAIN两臂初始路径/梯度检查，零optimizer更新。**

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_strong_teacher_kd.run --stage check --device cuda:0
```

本阶段严格加载固定probe，在现有4796张原图及真实翻转CLS上计算两套200类TRAIN logits，重放原始TRAIN logits，并记录教师构造前后RNG。还验证KD解析梯度、两视图归一化、detached教师、原生路径、历史首批B/M损失及梯度、Top-3/K1一致性、L/U权限和参数/BN不变。此处使用已认证的原FT首批，不改变正式DataLoader；如不满足检查条件则停止。

只有本阶段真实通过才生成`TECHNICAL_PASS.json`并打印`STRONG_KD_TECHNICAL_PASS`。**未通过时不要运行训练，不删除FAIL，不编辑RUN/TECHNICAL_PASS，不放宽容差。**

3. **Train：先B_KD后C3T_KD，两个端点各1500updates，不读VAL。**

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_strong_teacher_kd.run --stage train --arm all --device cuda:0
```

命令会重置为同一FT0随机流分别初始化两个学生。技术认证、源码、目标缓存或输入receipt任一不匹配即停止。每个epoch第一批记录分项VJP范数/冲突，其余每批记录总梯度、损失和Context诊断；不据其结果更改优化规则。

如需分两次执行相同的两个固定端点，可依次使用下列命令；它们与`--arm all`不构成不同实验，不要重复训练已完成端点：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_strong_teacher_kd.run --stage train --arm B_KD --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_strong_teacher_kd.run --stage train --arm C3T_KD --device cuda:0
```

成功端点各打印`STRONG_KD_FIXED_EPOCH20_COMPLETE`，两个完成后生成`ALL_TRAINING_COMPLETE.json`。没有中途VAL、best checkpoint或断点续训。

4. **Evaluate：两个端点均完成后，固定原视图一次性VAL评价。**

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_strong_teacher_kd.run --stage evaluate --device cuda:0
```

本阶段严格加载原StageA1 B、原Top-3 M及两组新权重；先按相同VAL1198原视图重放B/M保存的p、全部200类logits、argmax与指标，再整理新端点比较。任一原对照无法重放则停止，不拼接预测。四组都是单视图单模型；不是四模型联合预测。

## 输出与回传

主结果位于`c3t_strong_teacher_kd/runs/stagea1_ft0/evaluation/`：

- `RESULTS.md`、`DECISION.json`、`EVALUATION_AUDIT.json`
- `VAL_metrics.csv`、`VAL_paired_comparisons.csv`
- `VAL_image_predictions.csv`、`VAL_paired_image_changes.csv`、`VAL_predictions.npz`、`VAL_manifest.csv`
- `VAL_200_class_metrics.csv`、`VAL_200_class_deltas.csv`
- `VAL_112_ClassLevel_concept_metrics.csv`
- `VAL1197_duplicate_sensitivity.csv`、`VAL1197_paired_comparisons.csv`

同时回传运行根目录的`RUN.json`、`resolved_protocol.json`、`PREFLIGHT_PASS.json`、`TECHNICAL_PASS.json`、`TEACHER_TARGETS_AUDIT.json`、`ALL_TRAINING_COMPLETE.json`、`FINAL_VAL_COMPLETE.json`、`access_audits/`；以及两臂各自的`training_audit.json`、`initialization_and_scope.json`、`epoch_curves.csv`、`loss_gradients_and_conflicts.json`、`TRAIN_200_class_coverage.csv`、`batch_receipts.csv`。有错误时回传完整FAIL及访问记录，不删失败证据。

Checkpoint保存在两臂各自`model_epoch20.pt`；新TRAIN目标缓存为`TRAIN_TEACHER_logits_two_views.npz`。这些大文件保留本机，普通结果审阅无需上传官方权重、视觉特征、图片或模型。

## 解释限制

主要比较是`C3T_KD−M`，M为同StageA1 FT0 Top-3 Overall78.1302%的已冻结端点；不是StageA0均值或Top-1。目标固定为至少+1.0pp，1198图像至少净增加12张正确；同时完整报告Macro-F1和概念代价，目标未满足不搜索。

类级概念指标是代理标注一致性；本轮没有注册新的干预实验，干预能力明确为NOT AVAILABLE。TRAIN3340/VAL3310已知内容重复通过1197敏感性披露。项目历史TEST已访问，本轮禁止再次访问。当前只有一个StageA1 FT0配对，不等于多Seed结论，也不能把外部教师知识的收益全部归于C3T。
