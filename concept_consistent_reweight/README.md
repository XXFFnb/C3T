# Concept-Consistent Hard-Sample Reweighting：唯一固定实验

助手仅编写/编辑文件并进行人工静态审查，没有执行 shell、Python、训练、推理、分析、验证或自检程序。完整命令中的静态门禁、数据检查、机制统计和实验均由用户本人执行。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -u -m concept_consistent_reweight.run --seed 0
```

新源码全部在 `concept_consistent_reweight/`，新结果只写 `concept_consistent_reweight/runs/seed0/`，运行目录已存在则拒绝覆盖或自动续跑。不修改任何历史代码或结果。不读取历史训练好的 F0/FR/FN、旧掩码/原生 embedding 类原型或重加权结果；不需要旧 NACR 冻结计划。

### 已有 seed0 中断记录时：仅修复 float32 核对门禁

已报告的中断是 RW 第一轮60张尾批的 CPU/GPU float32 归一化核对：最大差异 `2.3841858e-7` 略超原绝对阈值 `2e-7`。这是数值审查容差过紧，不能据此判定重加权方法未获支持。原日志已显示 F0 完成20轮、权重计划选择916张；RW/CW最终效果尚未获得。

修复只改核对逻辑：原始权重仍精确核对；实际参与CE的GPU权重、`raw / raw.mean()`公式、q25、权重1/2、梯度、Adam及全部协议保持不变。CPU参考改为float64均值/除法，跨设备相对容差固定为 `4 * np.finfo(float32).eps`（约4.7684e-7），绝对容差0。权重恒正、范围[.5,2]，参考值不为0。每批记录实际绝对/相对/eps单位误差，每臂记录全程最大误差。检查移至Adam之前，防止审查失败后已执行却未记账的更新。标量日志使用detach().item()消除警告，返回的loss及native表示计算图不detach。

保留原 `runs/seed0/`（包括已完成的F0及失败ZIP），在新目录完整重跑同一固定实验：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -u -m concept_consistent_reweight.run --seed 0 --run-tag fp32_audit_repair
```

结果：`concept_consistent_reweight/runs/seed0_fp32_audit_repair/ConceptConsistent_Reweight_CUB_seed0_fixed_results.zip`。`--run-tag`仅选择不覆盖的输出目录，不修改实验参数。三臂重新独立从StageA初始化，不加载旧F0进行续训，也不续接缺少optimizer checkpoint的RW半轮。原失败记录保留为技术中断，不作为方法效果结论。

## 唯一变化：任务 CE 的固定逐图权重

Teacher 及 F0、RW、CW 分别从原 clean StageA epoch100 checkpoint 独立完整恢复，核对原 SHA256、450个完整 state tensors、seed/clean provenance，全部 `strict=True`。不用已训练的 Concept-Faithful F0 权重继续训练。

Teacher 用所有4796张真实 TRAIN 的 C0 主视图（CenterCrop299、ToTensor、Normalize mean=.5/std=2）产生原生 concept probability 和原生 task logits；不使用空间分支概率、GT干预、合成输入或学生中途预测。构建一次计划后冻结 Teacher、类原型、margin阈值、全部样本权重和20轮顺序。

对任意 TRAIN 样本 i：

1. `r_i = argmax_{r != y_i} TeacherLogit(i,r)`，并列取最小原始类ID；`margin_i = logit(i,y_i) - logit(i,r_i)`。
2. 每类112维概念原型只取该 seed 合法 TRAIN-L 成员的概念 GT 算术均值（当前每类3张，共600张）。TRAIN-U 的概念字段不提取，清洗后保留 NaN；所有 TRAIN 的 task 标签可用。
3. 距离为全部112维的均方欧氏距离：`d(p,mu)=mean_c((p_c-mu_c)^2)`，float64计算，不做L2归一化、mask或概念选择。其大小排序与普通欧氏距离一致。
4. 每个真实类别分别对该类全部 TRAIN margin 计算25%分位数，固定 NumPy `method='linear'`。`margin <= q25[y]` 且 `d_true < d_rival` 才令 CW 原始权重为2，否则为1。margin并列不强制裁成25%数量；概念距离相等不加权。比例和权重不按结果修改。
5. RW 在每类全部 TRAIN 图片中，按该类 CW 实际加权数量固定随机抽取同数样本，权重2；其余1。随机seed固定，不限制RW也必须困难/概念一致，不强制与CW不重叠，不重抽样追求更大差异。
6. F0 全部原始权重1。三臂每个 batch 内各自 `w_normalized = w_raw / mean_batch(w_raw)`，同一个逐图权重用于主、第二视图的 CE，两视图加权CE取均值。Teacher KL 和合法 L 主视图 Concept BCE 完全不加样本权重。

所有200类参与同一规则；可能某类合法条件命中为0，必须如实报告，不强制补充样本。不读取历史 VAL 错误图片、旧5个弱类ID或 target-base 列表。权重选择函数仅接收已清洗 TRAIN 数据/Teacher TRAIN 预测，不能自行读取外部文件。旧 VAL 统计不成为训练输入。

## 与 Concept-Faithful F0 相同的训练协议

- 主视图是原 C0 推理预处理；第二视图共享同一份 CenterCrop299 图像，只用 RandomHorizontalFlip(p=.5)，随后同样 ToTensor/Normalize。无随机缩放裁剪、颜色、灰度、模糊或其他新增强。
- 主/第二视图 CE 均覆盖全部200类；KL 与各自相同视图的冻结 Teacher 配对，temperature=1、按2B平均；concept BCE 只在未改变外观的主视图合法 TRAIN-L 上计算，无权重 BCE，空L批图连接零。
- 总损失 `weighted_two_view_CE + .05*TeacherKL + .1*primary_ConceptBCE_L`。没有任何对比项、额外正则或新网络/分支/adapter/生成器。
- 仅更新原 native concept context generators、probability generator、原 c2y head。ResNet34 参数、所有BN参数与buffers、未用空间分支fc、Teacher保持冻结，模型eval模式下所选native模块正常反传。
- 三臂相同初始完整参数、样本身份、全TRAIN顺序、每图增强随机流、可训练范围与学习率；差异只有任务 CE 样本权重。恢复同样的shuffle/augmentation种子规则；主视图不消费随机性。
- Adam：native lr=1e-5、head lr=1e-4、betas=(.9,.999)、eps=1e-8、weight_decay=0。无scheduler、AMP、gradient clipping或早停。
- 每臂20 epoch，每轮全部4796图片恰好一次、每图两个视图。batch64，尾批60保留，75更新/epoch、总1500更新，95920次物理图片曝光、191840次视图曝光、12000次合法主视图概念监督曝光。
- 每步记录native梯度、权重分布、损失和数值稳定；每轮逐tensor核对Teacher/backbone/BN/未用模块，核对曝光、真实每类加权数与相同增强输入；实际记录耗时和峰值显存。F0/RW/CW没有对比损失诊断或额外训练臂。

## 先核验机制，再优化

Teacher TRAIN 推理后立即写出：

- `TRAIN_image_weight_plan.csv`：每图Teacher预测、rival、margin、本类q25、两个概念距离、距离差、合法L标记、F0/RW/CW原始权重。
- `TRAIN_200_class_weight_plan.csv`：全部200类图片数量、L支持、困难/概念一致计数、CW/RW加权数量、覆盖率、选择重叠、margin/距离统计。
- `TRAIN_planned_batch_weight_distribution.csv`：全部20轮固定batch的原始/归一化权重分布。
- `weight_mechanism_checks.json`：全局权重1/2分布、每类CW/RW数量相等、选图差异、有效batch权重差异、数据权限和固定规则。
- `frozen_train_weights.npz`、`teacher_train_native.npz`：冻结输入与计划，SHA256在训练前封存并在每轮检查。

CW/RW必须各有非平凡的归一化权重，并且实际选图与有效归一化权重不同；否则保留完整统计，以 `METHOD_NOT_SUPPORTED_DEGENERATE_FIXED_PLAN` 停止，不能重抽RW或调整25%/权重2。此门禁只在TRAIN上执行。

每臂另写 `TRAIN_actual_200_class_weight_exposures.csv`：逐轮200类真实加权数量、覆盖率及实际batch归一化后的权重总和/均值；逐图20轮累积归一化曝光存于该臂 `image_exposure_counts.npz`。RW/CW每类原始权重2数量精确相等；归一化后每类权重和允许因同batch构成不同而不同，必须如实记录。

## 最终评价及停止

全部三个训练臂写出固定epoch20 checkpoint后才首次允许读取VAL数据/历史C0预测。完整1198张VAL是主报告：Overall、Macro-F1、Balanced、Worst、Concept Acc、200类表现、112概念表现、逐图纠错/新增错误，重点是同一VAL图像上 **CW-F0、CW-RW** 的配对差值与不一致预测计数。C0仅作背景参照，不替代同协议新F0基线。

保留此前固定的描述性1.0pp增益门槛：CW对F0和RW的Overall与Macro-F1均至少+1.0pp，才报告单seed正信号；否则直接报告 `METHOD_NOT_SUPPORTED_NO_CLEAR_ADVANTAGE_OVER_F0_AND_RW`，不进行新一轮调参、抽样、模块或损失设计。一个seed不构成统计显著性证据。方法未获支持仍正常保留全结果，而不是挑选VAL epoch或更换阈值。

C0使用原checkpoint与原native路径，完整VAL top1必须全部严格重放，浮点容差与原协议相同。仍保留原划分中已知的同类字节重复 TRAIN3340/VAL3310；完整1198张为主，另附排除VAL3310的1197张敏感性结果，不声称图像内容完全独立。这些重复身份只在最终划分审查/报告使用，不参与任何权重选择。

## 交付与后续seed

结果回传：

`concept_consistent_reweight/runs/seed0/ConceptConsistent_Reweight_CUB_seed0_fixed_results.zip`

优先读取 `results_summary.json`、`paired_deltas.csv`、`RESULTS.md`；运行异常看 `failure.json` 与 `execution.log`。归档包含源码与F0合同参考、配置、TRAIN机制证据、实际曝光审查、完整指标与预测；三个完整 `model_epoch20.pt` 留在独立目录不装ZIP，SHA256记录在 `artifact_sha256.json`。

命令包含由用户执行的静态门禁，无需另跑自检。可捕获异常也尝试归档；SIGKILL/断电无法保证最终ZIP，保留日志与最近epoch receipts，不自动续训。代码支持注册后续seed的独立clean checkpoint/provenance，不允许旧checkpoint或seed0换名冒充；当前只登记seed0，无自动seed sweep。
