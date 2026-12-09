# PCE-SSCBM：固定Seed0，由项目所有者运行

代码目录：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/pce_sscbm/`

默认输出：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/pce_sscbm/runs/seed0/`

本次只新增本目录的六份文件：method.py、cache_features.py、train.py、evaluate.py、protocol.json、本说明。助手仅阅读、编辑与人工静态核对，未执行shell、Python、下载、模型加载、特征提取、训练、评价、测试或自动检查。目前没有PCE实测结果、Patch缓存或结果压缩包。原B/CCFR代码、权重、配置、报告均不修改；CCFR不再调参。

## 原生路径与两个固定臂

完整保留成功B的早期融合（不是加载训练完B继续微调）：

```text
hR512 = frozen ResNet34 trunk/avgpool(x)
early512 = 原B Linear768→512(原B LayerNorm768(hD_CLS))
base512 = hR512 + early512
```

从同一个官方冻结DINO的最后一层读取实际的`x_norm_patchtokens`。固定CenterCrop299的RGB内容，经当前视图水平翻转（如有）、Resize224 BICUBIC、ImageNet归一化，得到16×16=256个768维Token。不是复制CLS、随机Token，也不是把未翻转Token简单左右倒序。

P1 / PATCH_MEAN：

```text
v = mean(final_patch_tokens, patch_axis)             # 768
local512 = local_Linear768→512(v)                    # 所有概念共享
h_k1000 = 原冻结fc512→1000(base512 + 0.1*local512)
```

P2 / CONCEPT_QUERY：

```text
query[k] : trainable768 vector, k=0..111
attention[k] = softmax(query[k]·patch_token / sqrt(768))
v[k] = sum_patch(attention[k] * patch_token)          # 768
local512[k] = 同一个共享local_Linear768→512(v[k])
h_k1000 = 原冻结fc512→1000(base512 + 0.1*local512[k])
```

仅一个固定scaled-dot-product注意力头，不增加K/V投影、额外可训练归一化、温度、位置参数或额外loss。官方Token本身已通过官方最终LayerNorm。查询用私有CPU generator seed910039按Normal(0,.02)初始化，不改变B的数据随机流；P1没有查询参数。局部Linear的weight/bias全0，幅度固定0.1。

每个h_k送入对应原concept context generator，重新计算最终p、positive/negative32维contexts，再复用原函数：

```text
z[k] = p[k]*positive[k] + (1-p[k])*negative[k]
logits = 原c2y_model(flatten(z112×32))                # 3584→200
```

P2显式逐概念执行原冻结FC，输入batch形状与B相同。没有在1000维直接注入局部残差，也没有概念之后的视觉分类头。冻结FC参数不等于将FC操作放进no_grad；这里保留对512维融合输入的梯度。

首批TRAIN更新前，在相同原core及early适配器权重下直接调用原B实现，要求p/z/logits逐元素一致（atol=rtol=0）；同时检查局部残差恰为0并重放C0。失败停止，不静默放宽容差。

## 静态核实官方Patch接口

已阅读本地认证官方源码：

- `rced/runs/seed0/teacher/assets/repo/dinov2/models/vision_transformer.py`，`DinoVisionTransformer.forward_features`，第257–273行：完成全部blocks后执行self.norm，并分别返回第268行的`x_norm_clstoken`与第270行的`x_norm_patchtokens`。
- 同文件`prepare_tokens_with_masks`第216–235行：先真实patch embedding，再加CLS及位置编码；Patch不是由CLS复制。
- 同文件`vit_base`第380–393行：embed_dim768。
- 原B `dino_sscbe/method.py:244–288`，`make_student`：512池化融合必须在原fc512→1000之前，随后走原native概念模块。
- `dino_sscbe/method.py:234–241`，`frozen_resnet_pool`：复用其原骨干池化实现。
- 训练调用原`concept_consistent_reweight.native.base_objective`；数据调用原TrainViews/training_loader和原B的flip_mask，而非重新定义F0损失或增强。

这里只确认源码接口；实际加载、Token数值与梯度检查由你运行时完成。加载器复用原R-CED官方严格加载实现，核对全部官方源码/权重身份、ViT-B/14、无register、Identity head；缺资源就停止，不下载或替换模型。

## 固定B协议与权限

- 初始化clean StageA Seed0 epoch100，同一C0；P1/P2独立从零初始化残差开始，不使用B最终权重初始化。
- 每臂20epoch×75步=1500 optimizer updates；TRAIN4796张，batch64、末批60、不丢样本。
- Adam：native_lr=1e-5、head_lr=1e-4，原early及新增local/query模块均lr=1e-4；betas(.9,.999)、eps1e-8、weight_decay0。
- 主视图CenterCrop299、ToTensor、Normalize(mean=.5,std=2)；次视图仅同图水平翻转p=.5。无新增强增强。
- 完整原F0：双视图任务CE均值 + .1主视图合法TRAIN-L概念BCE + .05同视图冻结C0 Teacher KL(T=1)。无外部logits KD或其他额外loss。
- 600张L名单由原StageA provenance/permission reference认证；U概念不抽取，传入目标仍为NaN。没有VAL概念GT监督查询。
- 原ResNet34及FC参数、所有BN与闲置spatial参数冻结；context/probability/c2y和适配器可训练，模型维持eval关闭BN更新与随机training intervention。
- 固定复用成功B的20轮TRAIN采样顺序、实际flip、输入像素、view seeds、CLS缓存与逐批RNG收据。
- 另核对P1/P2每批实际Patch张量SHA，保证同样的真实图像/方向/Token；不能把未翻转缓存用于翻转次视图。
- guard阻止训练读取VAL数据/概念/指标及TEST，限制写入本次独立输出目录。两个固定末轮checkpoint全部完成后才允许统一VAL评价。

## 参数量与实际成本

静态结构计数，所有数量运行时再次记录：

| 模型 | 原native可训练 | 原B early/LN | 新local Linear | 新query | 总可训练 |
|---|---:|---:|---:|---:|---:|
| B | 7892233 | 395264 | 0 | 0 | 8287497 |
| P1 | 7892233 | 395264 | 393728 | 0 | 8681225 |
| P2 | 7892233 | 395264 | 393728 | 86016 | 8767241 |

完整学生参数数目包含冻结部分，运行时导出；共用冻结DINO编码器的外部预训练资源单独说明，不将它的参数量写成0。P2多86016个查询参数，容量混杂未被消除，不能把P2-P1全归因于概念语义。

新增缓存成本（两臂共用一次）：

- TRAIN原图4796 + 实际翻转4796 = 9592次DINO图像前向，batch64共150批；同次前向产生CLS用于逐图重放B缓存。
- 每张每视图256×768×4=786432 bytes；两份TRAIN float32 payload合计7543455744 bytes，约7.54GB（约7.03GiB），另加少量身份/审计文件。
- 两份独立.npy内存映射，按实际minibatch读取；不将整个Patch缓存搬到GPU。128视图的Token张量约96MiB，另有骨干/native/attention/优化器开销。
- 不持久化VAL Patch Tokens。两臂全部训练后，VAL1198张在末轮逐批共用同一个真实Token张量，只需1198次DINO前向（19批）；不访问TEST。
- 训练结束各做一次固定200张TRAIN主视图只读注意力审计（每类名单中第一张，选择不依赖预测或指标），0优化更新、0新DINO前向。两臂诊断预算相同。

P2比P1更贵：每视图768→512局部映射112组、512→1000 FC112组；P1各1组。P2另有query score/pool共2×112×256×768 MAC。parameter_audit.json记录这些结构运算计数（不是完整FLOPs），不声称P1/P2与B计算成本完全相同。运行时报告训练/缓存/末轮评价秒数、峰值显存；未运行，不能预报准确墙钟时间。建议为新缓存、两个最终权重与导出保留至少10GB空闲磁盘。

局部map首步应有梯度并更新；P2查询在local weight=0时首步梯度应恰为0，随后记录首次有效梯度step、有效批次数及状态是否改变。各模块梯度、冻结FC/骨干/BN、合法BCE权限与全部1500次Adam状态均审计。没有把0梯度记成有效贡献。

## 认证输入

C0：`clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`

SHA256：`84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`

原B（只末轮评价读取）：`dino_sscbe/runs/seed0/B/model_epoch20.pt`

SHA256：`39600ff064b927fce36dfdbac6cdbd7327794b8c584d8d31c50a072fa2062eb7`

原B TRAIN双视图CLS缓存：`dino_sscbe/runs/seed0/TRAIN_DINO_views.npz`

SHA256：`93d55e1b53acfbd6c7396a2e18c80574eede90b152c5fd7a1ed38b242c110ecd`

官方DINO资产：`rced/runs/seed0/teacher/assets/`。权重SHA256：

`0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`

官方commit：`7764ea0f912e53c92e82eb78a2a1631e92725fc8`，Identity文件与encoder state哈希完整继承B。本实验不下载、替换教师，也不训练新probe。

完整SOURCE快照、固定协议、TRAIN ID/原图SHA/概念顺序、模型初始/最终身份、缓存SHA及运行环境都在结果中。core450项、early4项、local2项、P2 query1项（P1为空）分别strict=True保存/恢复，无silent strict=False。

## 本机执行命令

沿用成功B的.venv/CUDA环境，不自动安装或升级依赖。

仅构造TRAIN真实Patch缓存：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m pce_sscbm.cache_features --device cuda:0
```

P1训练：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m pce_sscbm.train --arm P1 --device cuda:0
```

P2训练：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m pce_sscbm.train --arm P2 --device cuda:0
```

两臂结束后统一评价：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m pce_sscbm.evaluate --run-dir pce_sscbm/runs/seed0 --device cuda:0
```

从缓存到统一评价的完整单行命令：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m pce_sscbm.cache_features --device cuda:0 && .venv/bin/python -B -m pce_sscbm.train --arm all --device cuda:0 && .venv/bin/python -B -m pce_sscbm.evaluate --run-dir pce_sscbm/runs/seed0 --device cuda:0
```

不暴露LR、头数、残差系数、epoch搜索入口。完成阶段复用、额外更新为0；部分输出不静默覆盖或续训。经你决定同配置重启时，缓存/训练使用同一新`--run-tag`，评价对应目录；不会改变seed。纯导出修复可换`--report-tag`，不重新训练、不挑选epoch。

## 末轮结果与回传

主结果目录：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/pce_sscbm/runs/seed0/evaluation/`

评价成功后生成回传包（当前不存在）：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/pce_sscbm/runs/seed0/PCE_SSCBM_SEED0_RESULTS_LITE.zip`

包排除大权重、Patch缓存、宽矩阵NPZ，只带必要源码/配置、CSV与JSON；本地仍保留完整复现材料。

主要文件：

- patch_cache/cache_audit.json、patch_vs_CLS_by_image.csv：真实Token来源、裁剪/翻转重放CLS误差、Token空间方差、mean-patch与CLS距离/余弦。数值差异不等于已经证明新增独立判别信息。
- 每臂training_audit.json、parameter_audit.json、initialization_and_scope.json、zero_adapter_C0_replay.json、gradient_and_freeze_audit.json、epoch_curves.csv、batch_receipts.csv、TRAIN_200_class_exposures.csv、固定model_epoch20.pt。
- 每臂fixed_TRAIN_attention_audit.json、fixed_TRAIN_attention_images.csv、fixed_TRAIN_attention_concepts.csv：固定末轮、预定TRAIN子集的注意力数值审计。
- evaluation/RESULTS.md、metrics.csv：C0/F0/B/P1/P2的Overall、任务Macro-F1、Balanced、Worst、明确命名的class-level概念accuracy与concept Macro-F1。
- paired_deltas.csv、paired_image_changes.csv、VAL_image_predictions.csv、all_200_class_metrics.csv、all_200_class_deltas.csv、ClassLevel_all_112_native_concept_metrics.csv。
- VAL_attention_by_image.csv、VAL_attention_by_concept.csv、query_parameter_diagnostics.csv、attention_collapse_diagnostic.json：熵、最大patch质量、查询间注意力余弦/近一致比例、查询向量自身相似度摘要。
- VAL_patch_stream_audit.json、VAL_patch_vs_CLS_by_image.csv：VAL仅末轮流式提取、两个臂共享Token，不保存Token缓存。
- VAL1197_duplicate_sensitivity.csv、native_logits_path_audit.json、unchanged_B_replay.json、C0_strict_replay.json、model_parameter_comparison.csv、evaluation_audit.json、decision.json、bundle_input_sha256.json。
- VAL_predictions.npz（含attention系数，不含Patch Token）、VAL_confusion_matrices.npz、attention_query_cosines.npz保留本地，不进LITE包。

原CSV指标按0–1保存，delta_pp为绝对百分点，Markdown转百分比。概念标注是原预处理类级属性，本轮不读取原始VAL图片级概念GT，也不生成Oracle干预结果。

注意力塌缩数值阈值预先固定：余弦>.99统计近相同查询对，归一化熵>.99统计近均匀查询，仅用于诊断描述、不用于训练、选择、调参或宣称空间定位。空间上未验证的attention不能称为真实概念位置；原3584维连续contexts也不是已经证明的概率语义瓶颈。

主结果保留原VAL1198及全部200类；已知TRAIN3340/VAL3310同字节重复另报剔除VAL3310后的1197敏感性，不声称内容完全独立。

只有P2同时在Overall和任务Macro-F1超过P1及原B，才报告固定单Seed正向信号；查询额外容量与计算成本仍存在，不能宣称纯概念语义收益或顶会结论。若P2不能同时优于两者，停止，不搜索LR、头数、残差系数。训练GT权限、预算或原生路径审计失败则报告失败，不能拿未认证结果代替。
