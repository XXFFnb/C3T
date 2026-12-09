# CR-FI：固定 Seed0 C/D 实验，由项目所有者运行

代码：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/cr_fi/`

结果：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/cr_fi/runs/seed0/`

本次仅新增 method.py、train.py、evaluate.py、protocol.json 和本说明。成功 B 的源码、权重、缓存、原始报告不改动。助手只阅读/编辑文件并人工核对，**没有执行命令、模型加载、训练、推理、测试、自动静态检查或结果整理程序**，目前没有 C/D 实测结果。

## 固定结构和参数

认证 C0 的 `pre_concept_model` 保留原 ResNet34 fc(512,1000)，实际 h0 为1000维；原112个 context generators 接收1000维并输出64维。这次两个接口均与现有权重一致，无需改动旧层。

C：Global-Late Adapter：

```text
h0 = frozen_original_ResNet34_with_fc(x)                 # 1000
delta = Linear144_to1000(Linear768_to144(LayerNorm(hD)))
h_fused = h0 + delta
contexts[k] = original_context_generator[k](h_fused)
```

两个 Linear 中间不加激活。LayerNorm eps=1e-5、可训练affine；第一层保留固定seed0的PyTorch默认初始化，C/D新增Linear统一bias=False；最后一层weight全部0。

D：Concept-Routed Adapter：

```text
h0 = frozen_original_ResNet34_with_fc(x)                 # 1000
u = Linear768_to32(shared_LayerNorm(hD))
original_context[k] = original_context_generator[k](h0) # 64
context[k] = original_context[k] + V[k](u)              # 112个独立32→64层
```

全部 V[k] 的weight为0且不设bias。残差加在原完整 generator（Linear + 原LeakyReLU）**之后**，不再加第二次激活。后续概念概率从增强后的context重算，不保留未增强context产生的旧概率。

C/D共用原后续路径：

```text
context64 → 原共享probability_generator + sigmoid → p112
context64 → positive32 / negative32
z = 原compute_concept_embedding(positive, negative, p)   # 112×32
原predict_task_from_concept_embedding(z)
  → flatten3584 → 原c2y Linear(3584,200) → task logits
```

没有DINO类别logits输入、GT干预、概念之后的视觉分类捷径或额外loss。连续contexts本身仍携带视觉信息，不能据此声称模型只通过112个语义概率决策。

按源码公式计数（运行时再逐参数核对），C/D所有新Linear统一不带bias，LN含gamma/beta；原模型和成功B的bias不修改：

| 模型 | LN | 共享/首投影 | 末端投影/路由 | 适配器总参数 | 原native可训练参数 | 总可训练参数 |
|---|---:|---:|---:|---:|---:|---:|
| 已有B | 1536 | — | 393728 | 395264 | 7892233 | 8287497 |
| C | 1536 | 110592 | 144000 | 256128 | 7892233 | 8148361 |
| D | 1536 | 24576 | 229376 | 255488 | 7892233 | 8147721 |

D比C少640个适配器参数，约0.25%；二者均少于B。统一关闭新增Linear的bias，是在运行前为贴近等参目标作的固定选择，没有改变指定的144/32宽度或原B。**这不是完全相等的容量对照**，不得把D-C差异全部无条件归因于路由。保持你指定的144/32宽度，不为凑参数增加闲置参数或另开宽度搜索。

C/D适配器线性层的理论前向MAC分别254592/253952每图，不含LN、bias、原模型和反向，也不等于实测耗时。完整模型参数、冻结参数、梯度、峰值显存与实际耗时由运行结果记录；缓存使用的冻结DINO编码器作为共用外部资源单独注明，不冒充其参数为0。

## 严格继承成功B

- 每臂独立从认证 clean StageA Seed0 epoch100初始化；不从B或F0追加训练。
- 原F0 native模块可训练范围、Adam、20epoch×75步=1500更新完全保留。
- 原native context/probability lr=1e-5，head lr=1e-4，全部新适配器（含LN/共享投影/末端层）lr=1e-4。
- Adam betas=(.9,.999)、eps=1e-8、weight_decay=0；无AMP、梯度裁剪、scheduler。
- 主视图CenterCrop299，Normalize mean=.5/std=2；次视图仅原F0水平翻转p=.5。
- Loss只有原F0两视图task CE均值 + .1主视图合法L concept BCE + .05同视图冻结C0 Teacher KL(T=1)。
- concept BCE保持F0的无额外正负权重均值，仅对原600L名单、主视图使用；U概念不抽取并保持NaN。任务标签可用于全部4796张合法TRAIN。
- 原ResNet34（包括512→1000 FC）、全部BN buffers和闲置spatial模块保持冻结；模型eval、native模块和适配器仍可求梯度。
- 不引入外部DINO KD、R-CED、合成、对比、prototype、CW或概念重加权。

原600L权限、112维顺序、模型恢复及目标计算仍直接复用已认证F0辅助函数。C/D新循环以成功B源码为基础，只替换适配器工厂、参数审计和隔离输出，旧B文件未编辑。

## 复用缓存，不增加预训练资源或DINO前向

TRAIN直接只读复用：

`dino_sscbe/runs/seed0/TRAIN_DINO_views.npz`

SHA256：

`93d55e1b53acfbd6c7396a2e18c80574eede90b152c5fd7a1ed38b242c110ecd`

采样顺序直接复用：

`dino_sscbe/runs/seed0/TRAIN_schedule.npz`

SHA256：

`3f02120b16903cd29f1bcb53f78d6dcf294dab91500b787ef109cd06e8bb155f`

每个image_id、label、原图SHA、原始/flip特征仍逐项认证；实际flip由原F0逐图seed重现并逐像素核对。两臂逐批与**成功B的batch_receipts.csv**对照：样本、像素、seed、flip、实际两视图DINO向量及全局RNG前后哈希必须相同。适配器构建在CPU RNG保存/恢复区间内，不影响B的训练随机流。

VAL缓存仅在C/D均完成epoch20后只读打开：

`dino_sscbe/runs/seed0/evaluation/VAL_DINO_features.npz`

SHA256：

`5880a7c9391277eca11c882b5d94191b7c4ed4a627223e220ac361670929cdc1`

因此不重新下载、提取或训练DINO；新DINO前向数为0。缺少认证缓存/源码/权重时停止，不静默生成替代版本。已有DINO线性probe不参与C/D训练或预测。

当前源码依赖、配置和运行环境也与B认证记录绑定。新代码仅写入 `cr_fi/runs/`；训练期间文件访问限制阻止VAL/TEST及历史目录写入。

## 初始化与冻结审计

原模型450个state tensor严格恢复。适配器最后层全0时，先在首批真实TRAIN两视图上要求 p、z、logits 与冻结C0**逐元素相等（atol=rtol=0）**，且残差严格全0；不满足就停止，不自动放宽容差或先训练后检查。

零末层意味着LN与共享首投影的**首步梯度为0是预期**。审计记录实际范数，不把它误判为断图，也不把0梯度算成有效贡献。末层/路由及原context、probability、c2y的真实梯度、所有112个V[k]的梯度范数均记录；检查冻结参数无梯度、逐轮state/BN buffers不变。

每个batch仅一次正式backward和一次Adam更新。BCE权限的只读梯度检查先于retain_grad，不污染实际Adam梯度。

关键权重：

- C0：`clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`；SHA `84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`。
- 真实F0：`concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt`；SHA `95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5`。
- 成功B：`dino_sscbe/runs/seed0/B/model_epoch20.pt`；SHA `39600ff064b927fce36dfdbac6cdbd7327794b8c584d8d31c50a072fa2062eb7`。

新checkpoint分别保存原450个tensor及C的4个/D的115个adapter state tensor，均strict加载，无strict=False或权重冒充。B只在最终评价恢复，其新输出还会与既有B逐图预测作重放核对；不把75.5426%硬填进结果表。

## 本机命令：全部由你本人执行

可选的TRAIN身份/缓存准备（不加载模型，不做优化，也不读取VAL）：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m cr_fi.train --prepare-only
```

训练C：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m cr_fi.train --arm C --device cuda:0
```

训练D：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m cr_fi.train --arm D --device cuda:0
```

统一评价固定最后epoch20：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m cr_fi.evaluate --run-dir cr_fi/runs/seed0 --device cuda:0
```

也可用完整单行顺序执行C/D及统一评价：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m cr_fi.train --arm all --device cuda:0 && .venv/bin/python -B -m cr_fi.evaluate --run-dir cr_fi/runs/seed0 --device cuda:0
```

C/D都与已完成B的固定收据对照，因此可以分别运行；评价必须等二者完成。没有学习率、rank、Temperature、loss或epoch搜索参数。完整完成臂验证身份后可复用，新增更新为0；中断臂不静默恢复或覆盖。若确需同配置从头开始，可统一使用新 `--run-tag`，评价对应新目录；不会改变seed或配置。纯导出修复可用新 `--report-tag`，不能借此修改训练或挑选结果。

## 结果与回传

默认统一结果：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/cr_fi/runs/seed0/evaluation/`

运行成功后，回传：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/cr_fi/runs/seed0/CR_FI_SEED0_RESULTS_LITE.zip`

该包由你的评价命令生成，当前尚未生成。排除checkpoint、DINO缓存及宽矩阵NPZ；保留完整本地复现材料。包SHA和实际大小记录在 `RESULT_ARCHIVE.json`。

主要输出：

- 固定 protocol、源码哈希/source_snapshot、TRAIN身份/112维顺序、BORROWED_TRAIN_cache.json、BORROWED_TRAIN_schedule.json、环境与完成标记。
- C/D各自：initialization_and_scope.json、parameter_audit.json、zero_adapter_C0_replay.json、gradient_and_freeze_audit.json、training_audit.json、epoch_curves.csv、batch_receipts.csv、TRAIN_200_class_exposures.csv、固定model_epoch20.pt。
- evaluation：RESULTS.md、metrics.csv、paired_deltas.csv、paired_image_changes.csv、VAL_image_predictions.csv、all_200_class_metrics.csv、all_200_class_deltas.csv。
- ClassLevel_all_112_native_concept_metrics.csv、ClassLevel_concept_image_changes.csv、VAL1197_duplicate_sensitivity.csv、model_parameter_comparison.csv。
- unchanged_B_replay.json、borrowed_final_VAL_cache_audit.json、native_logits_path_audit.json、split_access_and_inherited_overlap.json、C0_strict_replay.json、evaluation_audit.json、decision.json、bundle_input_sha256.json。

指标：Overall、任务Macro-F1、Balanced、Worst、类级native概念准确率、概念Macro-F1。原始CSV为0–1，delta_pp为绝对百分点，Markdown显示百分比。概念指标基于原预处理**类级属性**，不是逐图片Oracle真值。原VAL1198为主结果，已知TRAIN3340/VAL3310同字节重复另报1197敏感性，TEST禁止访问。

主配对为D-C、D-B，另报D-F0、C-B、C-F0，均有逐图纠正/新增错误/净变化及全部200类变化。只有D同时提高对C和对B的Overall、任务Macro-F1，才标记“值得独立确认的单Seed信号”。没有此信号则停止，不搜索rank/宽度/损失/训练轮数。

即使结果正向，也必须同时保留约0.25%适配器参数差异、不同因子分解方式和单Seed限制；不能宣称纯路由因果收益、顶会创新或已证实概念解释性。概念指标下降单独报告为tradeoff，不用任务提升掩盖。

此前已交付的6个ZIP和1个校验文件已通过IDE删除；清单在 `cleanup/20261107_crfi_delivery_cleanup.json`。B与F0/C0的源码、权重、缓存、报告保留，因为本实验直接依赖它们。
