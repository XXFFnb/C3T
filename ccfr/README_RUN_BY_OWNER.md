# CCFR：固定 Seed0 实验，由项目所有者运行

代码：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/ccfr/`

结果：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/ccfr/runs/seed0/`

本次仅新增 method.py、train.py、evaluate.py、protocol.json 和本说明。成功 B 的源码、权重、缓存与结果不修改。助手只阅读、编辑与人工静态核对，**未执行任何命令、模型加载、训练、推理、测试、自动检查或结果整理程序**。目前没有CCFR实测结果或结果压缩包。

## 保留成功B的结构

原B完整早期路径直接沿用：

```text
hR = frozen ResNet34 trunk / avgpool(x)             # 512
d = 原B LayerNorm768(hD)
early = 原B Linear(768,512)(d)
hB = 原冻结 ResNet fc(512,1000)(hR + early)          # 1000
delta = 新Q Linear(768,1000)(d)                     # 1000
```

Q与原早期分支**共享原B的LayerNorm768输出**，不再增加另一组LayerNorm参数。Q weight/bias全0；Q为直接1000×768矩阵，没有32/144维中间投影或低秩分解。其秩上界为768，初始秩为0；不把“无显式低秩约束”写成训练后实际满秩。

原fc权重冻结，但 `fc(hR+early)` 保留对early输入的梯度；不能把这个操作整体放在no_grad中。no_grad只用于冻结CNN trunk与读取基础pB的条件分支。

C / FULL_RANK_GLOBAL：

```text
h_k = hB + delta                                  # 所有112组相同
```

D / CCFR：

```text
pB_k = 由当前原生concept模块对hB计算的基础概率
u_k = detach(4*pB_k*(1-pB_k))
g_k = 1 + tanh(a_k + b_k*u_k)
h_k = hB + g_k*delta
```

a、b各112维可训练参数，全0初始化，所以初始g=1。基础pB计算没有GT输入、没有Q、没有最终融合上下文。C也执行同样的只读基础概念计算用于审计，**不把pB/u用于C的特征融合或loss**；使C/D的基础概念计算次数一致。

随后对每个k重新执行原generator(h_k)，重新生成最终probability以及positive/negative32维contexts：

```text
112个融合输入h_k
  → 各自原context generator(1000→64，保留原LeakyReLU)
  → 原probability generator + sigmoid → 最终p112
  → 原正负context组合函数 → z[112,32]
  → flatten3584 → 原c2y Linear(3584,200) → task logits
```

基础pB不能充当最终p。代码每次前向核对112组都已重算；最终评价逐批从z重新计算logits，检查不存在概念之后的视觉分类捷径。原生embedding32维保留，这是SSCBM原结构，**不是CR-FI的DINO→32压缩**。

## 固定参数、初始化与梯度审计

静态公式计数，运行时逐参数核对：

| 模型 | 原B早期适配器 | 新Q | 门控 | 新增模块合计 | 总可训练参数 |
|---|---:|---:|---:|---:|---:|
| 已有B | 395264 | 0 | 0 | 395264 | 8287497 |
| C | 395264 | 769000 | 0 | 1164264 | 9056497 |
| D | 395264 | 769000 | 224 | 1164488 | 9056721 |

原native可训练参数均为7892233。D比C只多224个门控参数。完整学生参数数目（包含冻结部分）运行时记录；共用缓存背后的冻结DINO编码器单独注明，不把它的参数量冒充为0。

两臂都从原C0独立初始化，原早期适配器也按B源码零初始化，**不加载B的20epoch权重继续训练**。首批TRAIN更新前，直接调用原B源码，在相同core/early权重下核对C/D的p、z、logits逐元素相等（atol=rtol=0）；同时核对Q输出全0、g全1，以及与C0的数值等价性。不满足就停止，不自动放宽容差。

记录内容包括：

- Q weight、bias各自梯度及首次非零梯度step；要求Q矩阵实际发生更新。
- 门控在Q=0时首步梯度为0，这是预期。记录Q更新后a/b的首次非零梯度step和有效梯度批次数；0梯度不会被算成有效贡献。
- 首批检查g对hB没有额外梯度路径，u/pB条件已detach。
- early、共享LN、Q、a/b、原contexts/probability/head的梯度。
- Q的形状、秩上界、最终权重/偏置范数与非零权重数量，不进行未要求的SVD或秩搜索。
- 冻结参数无梯度，逐轮原backbone、fc、BN buffers和闲置spatial状态不变。
- 每批112组融合后重新生成最终concepts/probabilities，task始终只使用原生z与c2y。

为判断门控是否真正非恒定，训练结束后对**固定最终权重**作一次TRAIN主视图只读前向（每臂4796张、0优化更新、0新增DINO前向）。分别导出：

- 每个概念的a、b、g均值/范围，以及固定模型跨图片的g标准差。
- 概念间恒定缩放差异与同概念跨样本变化的区别。
- 同一最终a/b在u=0和u=1时的函数响应。
- b梯度是否出现，以及观察到的非恒定响应是否超过预先固定的1e-6数值诊断容差。

在线batch门控变化不能代替固定模型的非恒定证据。只学到a的恒定缩放、b不起作用时，不能声称不确定性条件化已经有效。

## 训练协议完全继承B

- clean C0 Seed0 epoch100；每臂20epoch×75步=1500更新；TRAIN4796、末批60，不丢样本。
- Adam native_lr=1e-5、head_lr=1e-4；early/LN/Q/a/b统一adapter_lr=1e-4。
- betas=(.9,.999)、eps=1e-8、weight_decay=0；无scheduler、AMP、梯度裁剪。
- 原F0主视图CenterCrop299，Normalize mean=.5/std=2；次视图仅水平翻转p=.5。
- 原两视图task CE均值 + .1主视图合法600L concept BCE + .05同视图冻结C0 Teacher KL(T=1)。
- BCE沿用F0的无额外正负权重均值。600L来自原provenance与permission reference；U概念不抽取、目标保持NaN。
- 原ResNet34/FC及全部BN冻结，原context/probability/c2y与新模块可训练；模型保持eval以冻结BN，不启用随机GT intervention。
- 不增加外部KD、对比、重加权、特征合成或其他loss。

直接复用成功B的TRAIN双视图缓存、采样顺序及逐批收据；实际flip、输入像素、DINO特征、样本ID、增强seed和RNG状态全部对照。C/D分别核对B，不必依赖另一新臂已经完成。

新增模块初始化保存/恢复CPU RNG，不改变B的数据随机流。每批只一次正式backward和一次Adam更新；只读梯度审计在retain_grad前进行，不污染优化器梯度。

Q与门控增加了模块计算量，不能声称与B的FLOPs完全相同；TRAIN样本、视图和优化更新预算相同。C/D均有一次基础概念条件计算和一次最终概念计算；额外固定权重TRAIN门控诊断明确记为只读前向，不是额外训练。

## 认证权重与缓存

初始化：

`clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`

SHA：`84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`

已有成功B，仅最终评价加载：

`dino_sscbe/runs/seed0/B/model_epoch20.pt`

SHA：`39600ff064b927fce36dfdbac6cdbd7327794b8c584d8d31c50a072fa2062eb7`

普通F0，仅最终评价加载：

`concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt`

SHA：`95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5`

只读复用 `dino_sscbe/runs/seed0/TRAIN_DINO_views.npz`：

`93d55e1b53acfbd6c7396a2e18c80574eede90b152c5fd7a1ed38b242c110ecd`

原20轮顺序 `TRAIN_schedule.npz`：

`3f02120b16903cd29f1bcb53f78d6dcf294dab91500b787ef109cd06e8bb155f`

VAL缓存只在C/D全部epoch20后读取：

`dino_sscbe/runs/seed0/evaluation/VAL_DINO_features.npz`

SHA：`5880a7c9391277eca11c882b5d94191b7c4ed4a627223e220ac361670929cdc1`

均绑定同一官方DINOv2 ViT-B/14身份、逐图ID/原图SHA/768维顺序与视图方向；本次新增DINO提取前向为0，不重新下载或替换教师。缺失认证资源时停止。

新checkpoint分别strict保存/恢复原450个state tensor、原early适配器4个、Q的2个以及D门控2个（C门控为空），无strict=False。所有关键源码与输入身份记录在RUN和source_snapshot。

## 分开报告class-level与image-level概念指标

主 `metrics.csv` 只放正常native任务指标和**原预处理类级属性**概念指标。

`ImageLevel_concept_metrics.csv` 是独立离线诊断：复用已审查的112维映射、原始CUB图片标注，只有certainty3/4且高置信不冲突的维度参与；无效槽保持NaN/mask，不用类级属性补齐。F0/B/C/D及C0使用同一合法VAL mask和固定.5阈值。零有效槽图片只从概念分母排除，正常任务评价仍保留全部1198张。

标注解析只在全部训练后进行，不能进入loss、选择规则或配置。共享原始标注/索引文本需要扫描，但非VAL记录在解释属性值前跳过；不读取TEST split或TEST图片，不保留TEST属性值。记录所选VAL条目SHA、有效维度、正负分布、冲突/缺失情况及逐图覆盖。

若来源或映射无法认证，单独输出NOT_COMPUTED与原因，不拿类级标签冒充图片级真值，不伪造指标。标注描述原图，并未独立标注CenterCrop299中的可见性。此诊断不是完整112维Oracle上界。

不实施额外GT干预；正常任务性能与概念标注诊断分开。连续contexts仍可携带视觉信息，通过3584维embedding不等于已证明只通过112个语义概率或概念因果忠实性。

## 本机命令（全部由你本人执行）

沿用能运行成功B的.venv、CUDA和依赖，不自动安装升级。可先做TRAIN身份/缓存准备，不加载模型：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m ccfr.train --prepare-only
```

C训练：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m ccfr.train --arm C --device cuda:0
```

D训练：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m ccfr.train --arm D --device cuda:0
```

C/D结束后的统一评价与整理：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m ccfr.evaluate --run-dir ccfr/runs/seed0 --device cuda:0
```

也可以完整单行顺序执行：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m ccfr.train --arm all --device cuda:0 && .venv/bin/python -B -m ccfr.evaluate --run-dir ccfr/runs/seed0 --device cuda:0
```

没有学习率、维度、门控温度、loss、epoch搜索入口。完整臂可认证后复用，追加更新为0；中断臂不静默续训或覆盖。若经你决定同配置重新开始，统一使用新 `--run-tag`，评价相应新目录；此标记不改变seed。纯导出修复可用新 `--report-tag`，不能补训或挑选epoch。

## 输出与回传

默认结果目录：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/ccfr/runs/seed0/evaluation/`

运行成功后回传：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/ccfr/runs/seed0/CCFR_SEED0_RESULTS_LITE.zip`

该包在你执行评价命令后生成，当前尚未生成。它排除大权重、缓存及宽矩阵NPZ；这些完整复现材料保留本地。包SHA/大小见 `RESULT_ARCHIVE.json`。

主要交付结果：

- 固定协议、源码哈希/source_snapshot、TRAIN身份与112维顺序、复用缓存/顺序审计、训练环境与完成标记。
- 每臂：parameter_audit.json、initialization_and_scope.json、zero_adapter_C0_replay.json、gradient_and_freeze_audit.json、training_audit.json、epoch_curves.csv、batch_receipts.csv、固定model_epoch20.pt。
- 每臂fixed_TRAIN_gate_audit.json、final_TRAIN_gate_by_concept.csv，区分固定模型样本响应与在线漂移。
- evaluation/RESULTS.md、metrics.csv、paired_deltas.csv、paired_image_changes.csv、VAL_image_predictions.csv。
- all_200_class_metrics.csv、all_200_class_deltas.csv、ClassLevel_all_112_native_concept_metrics.csv、ClassLevel_concept_image_changes.csv。
- ImageLevel_concept_metrics.csv、ImageLevel_112_concept_metrics.csv、ImageLevel_image_concept_metrics.csv、ImageLevel_concept_audit.json、ImageLevel_concept_mapping.json（认证失败则只给诊断状态，不伪造这些指标）。
- VAL_gate_by_concept.csv、model_parameter_comparison.csv、unchanged_B_replay.json、C0_strict_replay.json、native_logits_path_audit.json、evaluation_audit.json、decision.json、VAL1197_duplicate_sensitivity.csv、bundle_input_sha256.json。

原始CSV为0–1，delta_pp为绝对百分点，Markdown转换百分比；Task Macro-F1与Concept Macro-F1分开命名。主结果保留原VAL1198及全部200类，已知TRAIN3340/VAL3310同字节重复另报1197敏感性；不声称内容完全独立。

只有D同时在Overall和任务Macro-F1上超过C与已有B，并有Q更新后门控梯度及固定模型非恒定不确定性响应，才报告概念条件化的单Seed正面信号。若C超过B而D不能超过C，按新增完整维度Late分支/容量解释证据，不能归给门控。只学到概念恒定缩放也不能冒充样本条件化。如果都不如B则停止，不搜索更多参数；任何正面结果都不是独立Seed、因果解释性或论文创新证明。
