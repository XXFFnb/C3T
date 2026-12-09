# B / P1固定配对复现：同一StageA Seed0，不同微调种子

代码：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/bp1_finetune_seeds/`

输出：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/bp1_finetune_seeds/runs/stagea0_ft123/`

本次只新增method.py、train.py、evaluate.py、summarize.py、protocol.json和本说明。助手只阅读源码/已有VAL记录、编写与人工静态核对；未执行shell、Python、训练、推理、验证、统计或自动检查。当前没有新增种子实测结果或结果压缩包。所有运行由项目所有者完成。

**全部是同一clean StageA Seed0下的微调重复，不是独立StageA Seed1/2/3。** 当前算法与既有TEST结果保持冻结；本目录程序不读取TEST数据，也禁止打开pce_sscbm_final_test目录中的结果。所有新评价只使用原VAL1198。

## 固定协议及复用范围

初始化只允许：

`clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`

SHA256：`84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`

原clean StageA seed0 epoch100、7400更新身份不变。每个B/P1均从该C0独立初始化，不从已训练的Seed0 B/P1权重继续训练。

模型直接调用原工厂，未重写架构：

- B：`dino_sscbe.method.make_student(original_B_config,source,"B",device)`。
- P1：`pce_sscbm.method.make_student(original_P1_config,source,"P1",device)`。
- 两个原配置分别调用原认证config()核对；所有依赖源码按原PCE运行记录SHA固定。TRAIN-L身份构造与restore_clean内部始终使用StageA seed0。
- B保留原CLS768→LayerNorm/Linear512早期残差→原冻结FC1000→native112组概念→3584维c2y。
- P1保留B全路径，并按原配置在FC前加0.1×原local_Linear768→512(mean(真实final Patch Tokens))；不增加查询、门控或其他模块。

| 项目 | B/P1共同固定值 |
|---|---|
| 类别 / native概念 / 每概念embedding | 200 / 112 / 32 |
| 优化预算 | 20epoch，每轮75步，每臂1500更新 |
| TRAIN / batch | 4796 / 64，末批60，不丢样本 |
| Adam | betas(.9,.999)、eps1e-8、weight_decay0 |
| LR | native1e-5、head1e-4、原适配器/局部映射1e-4 |
| 主视图 | 原CenterCrop299，ToTensor，Normalize(mean=.5,std=2) |
| 次视图 | 同一主裁剪内容，仅水平翻转p=.5 |
| 原F0任务监督 | 双视图真实Task CE均值 |
| 概念监督 | .1×原无额外重权BCE，仅600张原合法TRAIN-L的主视图 |
| 原Teacher KL | .05×同视图冻结C0 KL，T=1 |
| 冻结 | 原ResNet34/FC、BN及闲置spatial模块 |
| 可训练 | 原context/probability/c2y、B早期适配器；P1再包含原local映射 |
| 其他 | 原FP32；无AMP、scheduler、梯度裁剪或新增loss |

B可训练参数8287497；P1为8681225。新增重复的参数范围、原native学习率组和冻结状态都在运行时核对，不改变成功配置。

## 微调种子定义及配对

固定微调种子1、2、3，除随机数外不改变训练协议：

1. 全局RNG：每个arm开始均调用原`configure_numeric(finetune_seed)`，设置Python、NumPy、Torch CPU/CUDA种子；保留原backend标志。
2. 训练顺序：原采样算法与offset120031不变，将私有RandomState种子设为`120031+finetune_seed`。新种子有效值为120032、120033、120034；每轮完整无放回排列。同一微调种子下B/P1共用一份20轮schedule。
3. 增强：直接使用原`TrainViews(...,finetune_seed)`与原`view_seed`：
   `(240037 + finetune_seed*10000019 + (((epoch-1)*4796+index)*2+view)) % 2**32`。
4. DataLoader保留原`training_loader`及其840001+epoch私有generator；num_workers=0，实际视图随机性由上述stateless view_seed决定。
5. 原适配器和P1局部映射保持原零初始化；工厂的fork_rng不改变公共数据随机流。StageA权重始终是同一C0，合法600L名单不随微调种子变化。

同种子先B后P1。逐批核对图片索引、view seeds、主/次视图像素SHA、实际flip、CLS张量SHA、RNG前后状态；逐轮核对数据及概念监督预算。B没有Patch分支；P1按相同实际flip从同一官方缓存取得对应Patch，不为B增加不存在的局部信息。

每臂每轮4796物理图、9592视图、600张合法L主视图BCE；20轮95920物理图暴露、191840视图、12000次L暴露。每个参数Adam step1500。首批核对零适配器与C0一致，P1另核对同初始化状态下与原B架构完全一致；各模块梯度和冻结状态均记录。

## 特征缓存与末轮VAL

只读复用原缓存，不复制、不重新提取TRAIN DINO：

- B TRAIN双视图CLS：`dino_sscbe/runs/seed0/TRAIN_DINO_views.npz`，SHA为`93d55e1b53acfbd6c7396a2e18c80574eede90b152c5fd7a1ed38b242c110ecd`。
- P1真实Patch：`pce_sscbm/runs/seed0/patch_cache/{primary,flipped}.npy`；原cache_audit SHA为`dd301f4839856076a8bae1862624d10582547435ff397d091cb2658c7a3187d2`。
- Patch沿原PCE认证链检查官方权重、每图ID/原图SHA/顺序及两视图方向；不把未翻转Token错用于翻转视图。
- VAL的CLS复用原认证B缓存，只在六臂训练全部完成后读取。真实VAL Patch在末轮逐批从同一官方冻结DINO提取，3个P1共享同一Token张量，不持久化VAL Patch缓存。
- 原算法源码、缓存与原Seed0权重/结果禁止写入；缺失资源时报错，不静默替换。

新增共六次微调、合计9000 optimizer updates，不新增完整StageA训练。TRAIN新增DINO编码器前向为0；末轮统一VAL只需1198次DINO图像前向，六模型各评价1198张。使用现有缓存空间，另保存六个末轮权重与日志。实际秒数、显存由你运行时记录，助手未运行测量。

**六个新epoch20 checkpoint全部完成后才打开本轮VAL。** 没有逐轮VAL、best epoch或逐种子模型筛选。原TRAIN3340/VAL3310字节重复照原协议保留，另报排除VAL3310后的1197敏感性。class-level概念准确率与图片级Oracle不是同一指标，本轮只报告原类级属性指标。

## 本机命令

直接顺序完成三组配对训练：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m bp1_finetune_seeds.train --seed all --arm all --device cuda:0
```

也可分种子分别运行（每条均执行该种子的B和P1）：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m bp1_finetune_seeds.train --seed 1 --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m bp1_finetune_seeds.train --seed 2 --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m bp1_finetune_seeds.train --seed 3 --device cuda:0
```

统一末轮VAL：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m bp1_finetune_seeds.evaluate --device cuda:0
```

汇总新增1–3及历史0–3，同时生成轻量回传包：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m bp1_finetune_seeds.summarize
```

完整单行：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m bp1_finetune_seeds.train --seed all --arm all --device cuda:0 && .venv/bin/python -B -m bp1_finetune_seeds.evaluate --device cuda:0 && .venv/bin/python -B -m bp1_finetune_seeds.summarize
```

完成的训练臂只认证复用、追加更新0；部分训练臂不静默覆盖或续训。没有新seed、学习率、结构、损失或预算搜索参数。导出失败可使用新的`--report-tag`修复输出，不改变模型/种子/训练；已经成功完成的评价或汇总直接复用。

## 汇总口径

- 新增组：微调种子1、2、3，n=3。
- 含历史组：0、1、2、3，n=4；原0是方法开发用种子，不能把含0组冒充全部新复现。
- 两组分别对B、P1报告Overall、Macro-F1、Balanced、ClassLevel_native_concept_accuracy的均值和样本标准差，ddof=1。
- P1-B先在同一微调种子内配对求差，再对这些差值计算均值/样本标准差；不合并独立arm方差，不挑最优种子。
- 每种子逐图corrected、worsened、net由同图预测比较得到，验证net=corrected-worsened且与Overall差一致。
- 原Seed0只读取已认证`pce_sscbm/runs/seed0/evaluation/metrics.csv`和`paired_deltas.csv`，采用原未舍入VAL值，不重新跑Seed0、不引用已冻结TEST分数。
- 这些是同一StageA下的微调稳定性/优化随机性结果；不衡量独立StageA方差，也不是新的独立TEST证据。不新增方法或据此调参。

## 输出及回传

权重：`.../runs/stagea0_ft123/finetune_seed{1,2,3}/{B,P1}/model_epoch20.pt`。

每个臂保留初始化/scope、参数量、逐批视图/RNG收据、epoch曲线、梯度/冻结审计、曝光次数和训练回执；同时保存stagea_seed=0与finetune_seed的不同字段，禁止重命名成StageA seed1/2/3。

`evaluation/`：

- metrics.csv：新增六臂Overall、Macro-F1、Balanced、Worst、class-level概念accuracy/Macro-F1。
- paired_deltas.csv、paired_image_changes.csv：每微调种子的P1-B配对差及逐图corrected/added_errors/net。
- all_200_class_metrics.csv、all_112_class_level_concept_metrics.csv、VAL1197_duplicate_sensitivity.csv。
- checkpoint_identities.json、native_inference_audit.json、evaluation_audit.json、VAL_predictions.npz。
- 原数据重复及缓存身份审计。

`summary/`：

- SUMMARY.md。
- all_four_finetune_seed_metrics.csv。
- P1_minus_B_seedwise_deltas.csv。
- group_mean_sample_std.csv、paired_delta_mean_sample_std.csv。
- 原Seed0 VAL记录副本、summary_audit.json和输入SHA。

默认汇总目录：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/bp1_finetune_seeds/runs/stagea0_ft123/summary/`

所有者运行成功后回传（当前尚不存在）：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/bp1_finetune_seeds/runs/stagea0_ft123/BP1_STAGEA0_FINETUNE_SEEDS0123_RESULTS.zip`

回传包排除权重、原图、特征缓存及宽预测NPZ，保留必要源码/配置/CSV/JSON；完整权重和VAL预测留本地。CSV原指标为0–1，delta_pp为绝对百分点；均值表另有mean_percent与sample_std_pp。所有结果必须如实报告，不根据符号或最大值选择种子。
