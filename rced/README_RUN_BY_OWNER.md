# R-CED：由项目所有者执行的固定 Seed0 实验

代码目录：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/rced/`

默认输出目录：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/rced/runs/seed0/`

本次仅新增这七份文件。原模型、F0、历史结果与 checkpoint 均不改动。助手只做源码阅读、文件编辑和人工静态核对，**没有运行任何命令、下载、测试或模型**；运行可用性与实际数值需由下面的本机命令确认。目录采用 Python namespace package，以项目根目录为工作目录运行 `-m rced.xxx`。

## 依赖与官方教师身份

沿用项目已经能运行认证 F0 的 `.venv`、CUDA、PyTorch/torchvision、NumPy、Pillow、Lightning、scikit-learn、SciPy 等依赖；不自动安装包，不升级或降级现有环境。官方 backbone 的当前直接依赖已经从源码核对；如导入缺包，将报出原始异常并停止，不会换教师。

- 官方仓库：[facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)。
- 固定源码版本：[7764ea0f912e53c92e82eb78a2a1631e92725fc8](https://github.com/facebookresearch/dinov2/commit/7764ea0f912e53c92e82eb78a2a1631e92725fc8)。
- 官方预训练权重：[dinov2_vitb14_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth)。
- 使用 [官方 ViT-B/14 factory](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/hub/backbones.py)，LVD-142M 预训练、无 registers、无预训练分类头，提取 768 维 `x_norm_clstoken`。这是 CLS LayerNorm 输出，不额外做单位长度归一化。
- 直接导入官方 `dinov2.hub.backbones`，避免 hubconf 引入无关模型。设置 `XFORMERS_DISABLED=1`，采用[官方支持的 PyTorch attention 路径](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/layers/attention.py)，不要求安装 xformers。
- `pretrained=False` 仅用于构建官方架构，随后**必须**对下载的官方权重执行 `load_state_dict(..., strict=True)`，成功后才允许特征提取。缺失权重、额外/缺失参数、架构/维数不符均停止；不会输出随机初始化特征。
- 尚未核实独立公布的完整权重 SHA256，配置明确为 null。准备阶段从固定官方 HTTPS 地址下载，记录实际权重 SHA256、源码 archive SHA256 及逐文件 SHA256；后续全程绑定。这是来源与本地一致性认证，不冒充已有公布校验值。
- 唯一联网阶段是显式 `--prepare-official`。其他阶段有离线文件访问限制，禁止网络、历史文件写入、TEST，以及训练完成前的 VAL。联网失败需先解决官方资源可访问性，不能替换教师。

教师图像内容固定为：RGB → **复用 F0 的 CenterCrop299** → Resize((224,224), BICUBIC, antialias=True) → ToTensor → ImageNet mean/std。归一化依据[官方 transforms](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/data/transforms.py)；裁剪内容按本实验要求与学生主视图一致，没有改成官方通用评估的另一套裁剪范围。

## 固定配置与源码核对

`protocol.json` 保留认证 `concept_consistent_reweight/reference/F0_protocol.json` 的原 F0 键，并在启动时检查原依赖文件的历史 SHA256。没有调用 CW 的样本重加权或 CS-HVA 代码。

| 项目 | 本次固定实现 |
|---|---|
| 教师特征 | 冻结官方 DINOv2；只提取合法 TRAIN4796；batch64；float32 |
| 教师 probe | Linear(768,200)，AdamW lr=.001、wd=.0001、batch256、100epoch，seed0 |
| probe 预算 | 每轮19步，末批188张，共1900更新；无 scheduler、无 best 选择 |
| probe 输出 | 固定最后 epoch100；按 image_id/原 TRAIN 顺序缓存200维 logits |
| 学生初始化 | 每臂独立加载同一 clean StageA Seed0 epoch100，绝不从 F0 追加训练 |
| 学生预算 | Adam，native_lr=1e-5、head_lr=1e-4；20epoch×75步=1500；末批60张 |
| 原 F0 数据流 | 主视图 CenterCrop299；次视图只做水平翻转 p=.5；Normalize mean=.5、std=2 |
| 原 F0 CE | 主、次视图各自真实任务 CE 的均值；单位样本权重 |
| 原 F0 Teacher KL | 冻结 **C0 学生同架构教师**，同一主/次视图，T=1，权重 .05 |
| 原 F0 concept BCE | primary native p，对原合法600 TRAIN-L图像的112维标签直接做**无额外正负权重的 BCE 均值**，权重 .1 |
| 新普通 KD | 冻结 **外部 DINO+probe** logits；仅主视图，T=2，4×KL，权重 .2 |
| 新竞争证据损失 | 仅主视图、教师 top1=y 的样本、教师3个最高非y类；T=2，4×KL，权重 .1 |
| 冻结范围 | ResNet34 backbone、全部 BN buffers、无用 spatial 模块保持原位且冻结 |
| 可训练参数 | 原概念 context generators、native probability generator、原 c2y；与真实 F0 scope/count/hash 对照 |
| 评价 | 三臂全部固定 epoch20 完成后，统一原 VAL1198；无中途 VAL、TEST、最佳轮或调参 |

F0 摘要中的 **20epoch、每轮75步、总1500更新** 与实际 F0 一致；不是每轮1500步。原概念 BCE 不复用 StageA 加权 BCE，继续严格采用 F0 的无额外权重 BCE。学生主/次视图均完全复用 F0，没有启用 CS-HVA 的几何变化或辅助视图损失。新增 DINO 蒸馏固定为主视图，是为了与一次缓存的 CenterCrop299 教师内容对齐；原 F0 次视图 CE/KL 保留。

`method.native_outputs` 仅在冻结 backbone 上使用 no_grad；native p、positive/negative contexts、z 与 c2y 均保留梯度。继续调用原模型的 `compute_concept_embedding` 与 `predict_task_from_concept_embedding`，保持原浮点运算顺序。模型全程 eval，不启用训练时 GT intervention。第一批与原 `_forward` 核对原生 logits。

原生分类头经源码确认是单层 Linear(3584,200)，即 W[200,112,32]；bias 也参与 live 竞争 margin。证据分支会核对 a=1 时各概念贡献求和等于原 task logit 差。KD、竞争分支均用稳定的 log_softmax / log_target KL，方向为 KL(teacher||student)，教师值 detach，学生 z/W/bias 不 detach。

## TRAIN-L 权限与 B/C 公平性

600L 名单来自 C0 provenance 的 `L_membership` 并逐项核对原 permission reference，**不根据类别猜测合法名单**。每类3张只是认证后的支持数量检查。TRAIN pickle 会整体反序列化，但 U 的 attribute_label 从不抽取或传给模型；所有 U 概念目标保持 NaN。

原 TRAIN 文件、C0、概念映射源码均认证；112列保持原有顺序，无重新排序。导出 `concept_order.json`（native slot、原312维索引、名称、源码哈希），并将合法L正例计数与 C0 自带概念权重核对。pi 仅是600L原有预处理**类级属性标签**的逐类均值，没有读取原始图片级属性文件或 VAL/TEST 构造原型。

`student_plan.npz` 在任何学生更新前冻结，包含同一 teacher logits、可靠标记、3 rivals、pi、semantic/randomized 权重及20轮原 F0数据顺序。竞争类并列时按最低 class_id 排先，不根据 VAL 决定。

权重严格使用 abs(pi[y]-pi[r])、均值归一化、eps=1e-6、强度 .5、clip[.5,1.5]；差异全0的类对强制全1并单独记录。正负属性差异均保留，不挑正向 TopK。这些是类别属性差异，不能称为样本级因果贡献。

| arm | 固定总损失 |
|---|---|
| A / FULL_KD | F0 + .2 KD |
| B / RANDOM_EVIDENCE | F0 + .2 KD + .1 Random |
| C / SEMANTIC_RCED | F0 + .2 KD + .1 RCED |

Random 对每个(y,r)使用固定私有随机流置换112个权重；准确保留该类对权重多重集、数量、均值和尺度，不消耗训练全局随机流。B/C同一教师可靠样本与 rivals；教师错误样本仍完整参与 F0 和普通 KD。

三臂重置相同 seed0；逐批核对样本、两视图像素、增强种子、教师 logits、rivals、可靠mask、全局RNG前后哈希。每轮原 F0 样本/增强摘要与历史真实 F0 audit 一致。B/C须在A完成后运行，以A的逐批收据为共同对照；不存在只给C额外数据、步数或增强的分支。

梯度审计使用实际 loss 图上的只读 autograd.grad，先于 retain_grad/正式 backward；每批只有一次正式 backward 和一次 Adam 更新。记录 KD、RCED/Random 对 p、z、正负 contexts 与参数组的范数，以及带训练系数后的参数组范数。若某损失数值接近零，原样记录，不把梯度连接等同于有效贡献。另核对 concept BCE 的 U/次视图概率梯度为0、冻结参数无梯度、每轮冻结权重/BN buffers逐元素不变。

## 认证 checkpoint

C0（学生初始化与原 F0 的冻结 KL 教师）：

`clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`

SHA256：`84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`

真实普通 F0（仅最终评价加载，不用于继续训练）：

`concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt`

SHA256：`95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5`

历史 Overall=73.9566%、Macro-F1=72.9061% 仅作已存在参考；最终表格从认证权重统一推理生成，绝不填入预设结果或其他权重。C0 同时对原1198张预测进行数值重放核对。完整450 tensor、模型类型、head维数、epoch/step/初始化身份均严格检查；没有 strict=False。

## 本机单行命令：按顺序执行

以下命令**全部由你本人执行**。首条先核对 C0/F0 文件哈希，再下载官方固定源码和权重，不反序列化模型或读取 CUB。任何一步失败都不应继续后续步骤。

1. 官方教师资源准备：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m rced.extract_teacher_features --prepare-official
```

2. 冻结教师 TRAIN 特征提取：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m rced.extract_teacher_features --device cuda:0
```

3. 固定100epoch线性 probe 与 TRAIN logits 缓存：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m rced.train_teacher_probe --device cuda:0
```

4. 顺序训练 A、B、C，各自20epoch/1500更新，训练命令从不读取 VAL：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m rced.train --arm all --device cuda:0
```

也可分三个命令运行；必须先A，再B/C：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m rced.train --arm A --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m rced.train --arm B --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m rced.train --arm C --device cuda:0
```

5. 三臂完成后，统一 C0/F0/A/B/C、教师 VAL、配对结果和轻量回传包：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m rced.evaluate --run-dir rced/runs/seed0 --device cuda:0
```

上面第五条已经包含教师 VAL。若只需单独输出最终教师 VAL 审计，可以在三臂全部完成之后运行下列命令；也不会挑选教师或学生参数：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m rced.evaluate --run-dir rced/runs/seed0 --device cuda:0 --teacher-only
```

不允许通过命令行改变学习率、损失、epoch、温度或数据增强。完全完成的阶段重调用会验证身份并复用，增加更新为0。中断的 probe/学生臂不静默续训、不覆盖；保留失败记录，由你决定修复或以同配置新 `--run-tag` 从头执行完整流程。该标记仅改变输出目录，不改变seed或配置。不能将已完成阶段代码修订后混入同一训练；训练源码/配置已冻结。结果导出失败可仅修复 evaluate/README 并换 `--report-tag` 重建报告，不训练或搜索参数。

## 输出、回传与裁决

运行结束会明确打印 `RESULT_DIRECTORY` 和 `RETURN_FILE`，压缩包哈希和实际字节数记录在根目录 `RESULT_ARCHIVE.json`。

**需要回传的压缩包：**

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/rced/runs/seed0/RCED_SEED0_RESULTS_LITE.zip`

包由你执行第五条命令时生成；助手此次没有创建运行结果或压缩包。包内逐文件SHA256清单位于 `evaluation/bundle_input_sha256.json`。不包含官方大权重、特征缓存、学生 checkpoint、完整 student_plan 或宽矩阵 NPZ；这些完整复现材料保留在本地，不能删后声称完整可复现。

主要文件：

- 根目录：`RUN.json`、`resolved_protocol.json`、`source_snapshot/`、`TRAIN_manifest.csv`、`train_identity.json`、`concept_order.json`、`student_environment.json`、`student_plan_audit.json`、`prototype_L_members.csv`、`TRAIN_teacher_reliability.csv`、`semantic_pair_audit.csv`、`ALL_STUDENTS_COMPLETE.json`、`FINAL_EVALUATION_COMPLETE.json`。
- 教师：`teacher/assets/official_identity.json`、`train_features_audit.json`、`probe_audit.json`、`probe_epoch_curves.csv`、`final_VAL_audit.json`、`final_VAL_200_class_metrics.csv`。本地另保留 `TRAIN_features.npz`、`TRAIN_logits.npz`、`probe_epoch100.pt`、`final_VAL_logits.npz`、官方源码/权重。
- 每臂 A/B/C：`initialization_and_scope.json`、`training_audit.json`、`loss_gradient_audit.json`、`batch_receipts.csv`、`epoch_curves.csv`、`TRAIN_200_class_teacher_coverage.csv`。本地另保留固定 `model_epoch20.pt`、逐图曝光与逐轮收据。
- `evaluation/`：`RESULTS.md`、`metrics.csv`、`paired_deltas.csv`、`paired_image_changes.csv`、`VAL_image_predictions.csv`、`all_200_class_metrics.csv`、`all_200_class_deltas.csv`、`ClassLevel_all_112_native_concept_metrics.csv`、`VAL1197_duplicate_sensitivity.csv`、`teacher_summary.json`、`C0_strict_replay.json`、`split_access_and_inherited_overlap.json`、`evaluation_audit.json`、`decision.json`；完整 logits/p/confusion NPZ本地保留。

CSV 原始 Overall/Macro-F1/Balanced/Worst、概念准确率均为0–1，delta_pp为绝对百分点；RESULTS.md转换成百分比。类号0–199，概念槽0–111。Balanced为200类平均recall；Worst为最小类recall。主表保留原 VAL1198，并单列去除已知同内容 TRAIN3340/VAL3310 的1197敏感性，不能宣称数据内容完全独立。

概念指标只比较 native p 与原预处理类级属性，仅最终报告；不把它命名为图片级概念真值准确率，不进入 loss、原型或筛选。教师 VAL 也只用于最终分析。所有模型输入都只有图像，无概念GT干预。

裁决在看VAL前固定：C 的 Overall 和 Macro-F1 都高于 A/B，且 C-F0 Overall >=1pp、Macro-F1>0，才报告“固定单Seed存在继续独立Seed验证的信号”。这不是显著性检验或顶会论文结论，不自动启动新实验。不满足则停止，不做参数搜索。C仅超过F0但不超过A，不能归功于R-CED；C与B相同，不能宣称语义权重有独立收益。DINO外部预训练知识的效果不能冒充D-CGFS合成机制的效果。
