# DINO-SSCBE：固定 Seed0 特征增强基线

实现目录：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/dino_sscbe/`

默认结果目录：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/dino_sscbe/runs/seed0/`

本次新增 method.py、cache_features.py、train.py、evaluate.py、protocol.json 和本说明。只做文件阅读、编辑与人工静态核对；**助手未运行任何命令、下载、模型、测试或自动静态检查**。原 F0/R-CED/模型源码及历史权重、结果均不修改。

## 必须先说明的真实接口修正

当前认证 C0 的 `pre_concept_model(x)` **不是512维，而是1000维**：

- `concept_consistent_reweight/native.py:20–37` 用完整 torchvision ResNet34 恢复 C0，明确要求 fc.out_features=1000。
- `models/sscbm.py:73、89–94` 取骨干最后一层的 out_features，创建原112个 Linear(1000,64) context generators。
- `models/sscbm.py:253–267` 将完整 pre_concept_model 输出直接送入这些 generators。
- 本机 `.venv/lib/python3.11/site-packages/torchvision/models/resnet.py:266–282` 的 avgpool/flatten 是512维，随后原 fc(512,1000) 才产生原生1000维输入。

为同时保留 **768→512适配器** 和 **C0全部已有权重**，本实现固定在原 fc **之前**做512维融合，再通过原冻结 fc 进入原概念模块：

```text
图片 ──冻结ResNet34 trunk/avgpool── hR512 ──加adapter残差── fused512
                                                        │
                                     原冻结fc(512→1000)───┘
                                             │
                         原112个context generators(1000→64)
                                             │
                  p112、positive/negative contexts[112,32]
                                             │
                       原生z[112,32] → flatten3584 → 原c2y200
```

因此，公式中的 hR 指原 **fc前 pooled feature**，不能把它写成当前源码 `pre_concept_model(x)` 的输出。这是本次根据真实接口作的兼容修正；没有删除/重置原 fc，没有将1000→64概念层重建为512→64，也没有另加新的1000维适配器实验。

原 fc 参数保持冻结，但 **fc(fused512) 运算不放在 no_grad 中**，否则会切断适配器的输入梯度。no_grad 只包围冻结 ResNet trunk。启动后的首批真实 TRAIN 两视图会核对：适配器为零时，p、z、logits 和 top1 与原 C0 一致；这不是额外训练步骤或 VAL 评价。

## 两个固定训练臂

| 项目 | A：Self-Adapter | B：DINO-Adapter |
|---|---|---|
| 适配器输入 | 原hR512拼接256维常零 | 认证冻结DINO CLS768 |
| 适配器 | LayerNorm768 → Linear(768,512) | 完全相同 |
| 初始化 | LN weight=1、bias=0；Linear weight/bias全0 | 完全相同 |
| 新可训练参数数目 | 395264 | 395264 |
| 融合位置 | 原fc前512维残差 | 相同 |

LayerNorm采用默认 eps=1e-5 和可训练 affine 参数。创建适配器时保存/恢复 CPU RNG，避免被丢弃的 Linear 默认随机初始化改变原 F0 随机流。由于 Linear 初始为零，**LayerNorm的首步梯度为零属于预期**；不会据此误判断梯度。Linear、原生概念模块和分类头的真实梯度及冻结参数状态仍会记录。

训练完整复用原 F0 的 dataset、两视图生成、sampler、base_objective、C0恢复与冻结审计函数；没有调用 R-CED loss、普通 DINO KD 或 CW 权重计划。

- 每臂独立从 clean C0 epoch100 初始化；不接着历史 F0/R-CED 权重训练。
- 20epoch，每轮75步，总1500次 Adam 更新；TRAIN4796，每轮末批60，不丢样本。
- 原 context/probability 模块 lr=1e-5，原 head lr=1e-4；新增适配器（含LN）lr=1e-4。
- Adam betas=(.9,.999)、eps=1e-8、weight_decay=0；无 scheduler、AMP、梯度裁剪。
- 主视图完全沿用 CenterCrop299 / ToTensor / Normalize(mean=.5,std=2)。
- 次视图仅原F0的水平翻转 p=.5，没有新增几何或强增强。
- 原 F0 两视图真实 task CE 均值。
- 原 F0 冻结 **C0** 的同视图 Teacher KL，T=1、权重 .05。这不是外部 DINO KD。
- 原 F0 主视图600合法 TRAIN-L 的112维**无额外权重 BCE 均值**，权重 .1；U概念目标保持NaN。
- 原 ResNet（包含旧fc）、全部BN及闲置spatial模块冻结；模型保持eval，训练参数仍可求梯度，不启用随机GT intervention。
- 不添加特征匹配、对比、prototype、R-CED、KD、重加权或合成损失。

600L身份继续来自 C0 provenance 的明确名单并核对 permission reference；每类3张只是检查，不用于猜测名单。原112维顺序及概念列映射保持不变。逐轮原F0样本/增强摘要与真实历史F0 audit对照；B逐批核对A的样本、两视图像素、flip、缓存特征及RNG前后哈希。

## DINO权重和两视图缓存

只复用已完成 R-CED 的认证资源，不联网、不自动下载、不替换模型：

`rced/runs/seed0/teacher/assets/`

官方 DINOv2 ViT-B/14 来源和逐文件记录保留在既有 official_identity.json；直接调用原 `rced.method.load_encoder` 严格恢复官方无分类头 backbone。权重身份：

`0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`

原未翻转 TRAIN 缓存：

`rced/runs/seed0/teacher/TRAIN_features.npz`

SHA256：

`a8afeec23b0f795da7fec492db4df44ecf3e677a110f0b139331b3c2ed49e8c4`

图像内容保持：RGB → F0 CenterCrop299 →（对应视图的水平翻转）→ Resize224 BICUBIC → ToTensor → DINO ImageNet归一化。不是拿原图完整范围代替学生裁剪范围。

缓存命令复用原未翻转特征，核对4796个image_id、任务标签、原图SHA与原TRAIN manifest，先重放原首64张TRAIN特征，再新提取4796张翻转特征。编码器始终eval/no_grad，缓存前后检查完整权重状态不变。新缓存为 `TRAIN_DINO_views.npz`，每行绑定image_id、label、原图SHA，并分别保存primary/flipped两组768维向量。

每个epoch的实际翻转来自原 F0 的逐图增强种子；用私有 Torch generator 重现 RandomHorizontalFlip 的原始抽样，并逐像素核对实际 secondary。未翻转取primary缓存，已翻转取flipped缓存，**不会把未翻转向量冒充已翻转视图**。私有抽样不消耗训练全局RNG。

新增实际 DINO 图像前向预算为4796张flip＋64张TRAIN重放；最终统一评价再生成1198张原VAL主视图特征。未测量本实验耗时，不把历史运行秒数冒充新耗时。

权重、原缓存、合法数据或认证源码缺失/不匹配时停止；不静默修复数据或混用legacy。训练阶段不加载DINO probe或读取其VAL结果。

## 认证基线

初始化：

`clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`

SHA256：`84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`

仅最终评价的真实普通F0：

`concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt`

SHA256：`95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5`

C0/F0严格加载完整450 tensor；新checkpoint另存适配器4个tensor，二者分别strict加载。模型维数、初始身份、固定epoch20/step1500及缓存/源码绑定均检查，没有strict=False。

DINO线性probe的87.8965%只在最终表格作为 `HISTORICAL_DINO_PROBE_NON_CONCEPT_REFERENCE` 重放原有预测，不作为B的结果，不加载其分类头，也不融合其logits。

## 本机单行命令

全部由你本人执行；现有F0/R-CED可用的 `.venv`、CUDA与依赖保持不变。没有自动安装或升级。任何一步失败都先保留错误，不继续下步。

1. TRAIN原始/翻转 DINO缓存：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m dino_sscbe.cache_features --device cuda:0
```

2. A：Self-Adapter，固定20epoch：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m dino_sscbe.train --arm A --device cuda:0
```

3. B：DINO-Adapter，固定20epoch：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m dino_sscbe.train --arm B --device cuda:0
```

也可将第2、3步替换为 `--arm all` 一次顺序执行，A必须先于B以建立逐批对照。

4. A/B全部结束后，统一生成VAL特征、评价C0/F0/A/B并整理结果：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m dino_sscbe.evaluate --run-dir dino_sscbe/runs/seed0 --device cuda:0
```

完整单行串联：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m dino_sscbe.cache_features --device cuda:0 && .venv/bin/python -B -m dino_sscbe.train --arm all --device cuda:0 && .venv/bin/python -B -m dino_sscbe.evaluate --run-dir dino_sscbe/runs/seed0 --device cuda:0
```

没有学习率、epoch、loss、Temperature等搜索参数。完整完成阶段可验证身份后复用，增加更新为0；中断训练不覆盖、不静默续训。若确需同配置新开始，所有准备/训练命令统一添加新的 `--run-tag`，评价对应新目录；此标记不改变seed或实验配置。输出失败的纯导出修复可用新 `--report-tag`，不能改训练配置或补训再与F0比较。

## 输出与回传

运行成功后程序打印明确的 `RESULT_DIRECTORY`、`RETURN_FILE`。

结果目录：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/dino_sscbe/runs/seed0/evaluation/`

**需要回传的轻量包：**

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/dino_sscbe/runs/seed0/DINO_SSCBE_SEED0_RESULTS_LITE.zip`

包在你执行最终评价命令后生成；现在没有实验结果或该结果包。排除大权重、DINO缓存和宽矩阵NPZ；完整材料留在本地，压缩包SHA/大小记录在 `RESULT_ARCHIVE.json`。

包内关键文件包括：

- 固定 protocol、RUN源码哈希/source_snapshot、TRAIN身份与112维概念顺序、缓存身份审计、训练环境、采样计划审计、A/B完成标记。
- A/B各自的 initialization_and_scope.json、zero_adapter_C0_replay.json、training_audit.json、gradient_and_freeze_audit.json、epoch_curves.csv、batch_receipts.csv、TRAIN_200_class_exposures.csv。
- evaluation/RESULTS.md、metrics.csv、paired_deltas.csv、paired_image_changes.csv、VAL_image_predictions.csv。
- all_200_class_metrics.csv、all_200_class_deltas.csv、ClassLevel_all_112_native_concept_metrics.csv、ClassLevel_concept_paired_deltas.csv、ClassLevel_concept_image_changes.csv。
- VAL1197_duplicate_sensitivity.csv、VAL_DINO_cache_audit.json、C0_strict_replay.json、native_path_and_shortcut_audit.json、historical_visual_reference.json、split_access_and_inherited_overlap.json、evaluation_audit.json、decision.json、bundle_input_sha256.json。

原始CSV指标为0–1，delta_pp为绝对百分点；RESULTS.md显示百分比。Balanced是200类平均recall，Worst是最差类recall。主结果保留原VAL1198；已知同内容TRAIN3340/VAL3310另报1197敏感性，不宣称完全内容独立。TEST始终禁止访问。

## 如何解释本次结果

本次将“明显超过”预先固定为B-F0和B-A的Overall均至少+1pp、Macro-F1均增加，不在VAL之后修改规则。概念指标的任何观察下降单独标为tradeoff，不直接称统计显著；若下降，不能仅凭分类提高宣称兼顾解释性。

原生概念准确率使用原预处理**类级属性**，不是图片级Oracle准确率。输出概率阈值固定.5，并导出逐元素纠正/改错和112维概念指标。

每批任务logits都从原生z[112,32]经原c2y重新计算核对，因此可确认没有绕过3584维表示的**显式视觉分类捷径**。但SSCBM的正负contexts本来携带连续视觉信息；通过z并不等价于只通过112个语义概率。此实验不能排除contexts内部的隐式语义绕行，也不能用概念准确率不降直接证明因果忠实性。

有效时最多支持“该固定配置下直接引入DINO特征优于容量对照”的架构基线结论；单Seed、外部预训练特征和类级概念指标均不构成顶会创新证明。无效则停止，不回到KD/Temperature/Rival/语义权重搜索，也不重新组合训练特征；只能表述当前固定接口/概念模块对强视觉特征的利用可能受限，不能强行认定SSCBM天生无法利用DINO。
