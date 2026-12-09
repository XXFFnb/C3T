# C3T-KD 梯度冲突抑制：静态预审

审查日期：2026-11-14。项目根目录：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS`。

**结论：PASS_STATIC / CONDITIONAL_GO_TO_IMPLEMENTATION；当前不进入训练。**

已有真实 TRAIN 梯度记录支持“KD 与 C3T 在共同参数的联合空间中反复出现负内积”。这足以支持下文唯一、非对称投影方案的隔离实现，不足以证明冲突造成了 C3T 分类收益下降，也不保证投影会改善 VAL。Context 与 adapter 各自的内积/余弦尚未保存，必须在所有者执行的 TRAIN-only 技术检查中补齐。不得把此静态结论、历史 TECHNICAL_PASS 或历史性能直接当作新方案的技术通过记录。

本轮只新增本报告；没有编写干预训练程序，没有执行 shell、Python、模型加载、数值检查、推理或训练，没有读取 TEST。下列数值来自既有文本文件；冲突次数是对保存记录逐项人工核对的符号计数。SHA256 均为历史登记值，本轮未重新计算文件哈希。

## 1. 已有证据与证据门槛

### 1.1 冻结性能对照

| 初始化 / FT seed | 原 B-KD Overall | 原 Top-3 C3T-KD Overall | 正确张数 B-KD → C3T-KD | 净变化 |
|---|---:|---:|---:|---:|
| StageA0 / FT0 | 82.1369% | 82.2204% | 984 → 985 /1198 | +1，约 +0.0835pp |
| StageA1 / FT0 | 81.7195% | 81.8030% | 979 → 980 /1198 | +1，约 +0.0835pp |

来源：[StageA0 跨初始化汇总](c3t_kd_cross_initialization/runs/stagea0_ft0/evaluation/VAL_metrics.csv)，L1–5；[StageA1 原汇总](c3t_strong_teacher_kd/runs/stagea1_ft0/evaluation/VAL_metrics.csv)，L4–5。原始 CSV 使用 0–1 比例，上表转为百分比显示。StageA0 路径下 A=B-KD、B=C3T-KD，不能把其中 B 误认成无 KD 的 DINO-Adapter B。

“各净增加一张”不能证明 KD 干扰 C3T；它只说明需要区分的现象。以下方向证据独立来自已有 TRAIN 日志，不以 VAL 选批次或阈值。

### 1.2 实际 C3T-KD 轨迹上的方向证据

只使用实际加入 C3T 的两个端点：

- G0：[StageA0 的 B/loss_gradients_and_conflicts.json](c3t_kd_cross_initialization/runs/stagea0_ft0/B/loss_gradients_and_conflicts.json)。每个 probe 均记录 `C3T_potential_only_in_B_KD=false`。
- G1：[StageA1 的 C3T_KD/loss_gradients_and_conflicts.json](c3t_strong_teacher_kd/runs/stagea1_ft0/C3T_KD/loss_gradients_and_conflicts.json)。同样为实际 C3T 训练轨迹。

每轮首批、参数更新前进行一次只读 VJP，共 20 次/初始化。源码：[StageA0 train.py](c3t_kd_cross_initialization/train.py)::`execute`，L76–104，特别是 L89–90；[StageA1 train.py](c3t_strong_teacher_kd/train.py)::`execute`，L81–115，特别是 L95–96。不是固定同一批图片反复测量，而是既定训练顺序中每个 epoch 的第一批；批次和随机流没有依据 VAL 重新挑选。

| 已保存的抽样记录 | 负内积 | 正内积 | 零内积 | 抽样冲突比例 |
|---|---:|---:|---:|---:|
| StageA0，20 个 epoch 首批 | 18 | 2（epoch13、16） | 0 | 90% |
| StageA1，20 个 epoch 首批 | 17 | 3（epoch13、16、19） | 0 | 85% |
| 两组记录合计，仅作描述 | 35 | 5 | 0 | 87.5% |

下表抄录 `KD_weight1__C3T_weight0p1_potential`，为便于阅读保留约六位有效数字；完整精度保留在 G0/G1。括号为该次 `dot` 的原文件行号，下一行为 cosine。

| epoch | G0 dot（行） | G0 已登记 cosine | G1 dot（行） | G1 已登记 cosine |
|---:|---:|---:|---:|---:|
| 1 | -0.00936169709（L44） | -0.156301 | -0.0139388431（L44） | -0.180692 |
| 2 | -0.00331894244（L142） | -0.059973 | -0.00416406202（L139） | -0.060005 |
| 3 | -0.00129964316（L240） | -0.024336 | -0.00112071389（L234） | -0.017098 |
| 4 | -0.00336328896（L338） | -0.071678 | -0.00475967004（L329） | -0.082422 |
| 5 | -0.00126626952（L436） | -0.028159 | -0.00187834703（L424） | -0.051367 |
| 6 | -0.00135674225（L534） | -0.052526 | -0.00134559053（L519） | -0.046707 |
| 7 | -0.00225946308（L632） | -0.093401 | -0.00156545246（L614） | -0.057268 |
| 8 | -0.000325874932（L730） | -0.009575 | -0.000365306930（L709） | -0.009694 |
| 9 | -0.00147366831（L828） | -0.049910 | -0.00151360643（L804） | -0.046626 |
| 10 | -0.000531269383（L926） | -0.031436 | -0.000319541142（L899） | -0.017723 |
| 11 | -0.00130207832（L1024） | -0.069798 | -0.00173475342（L994） | -0.093928 |
| 12 | -0.000538597963（L1122） | -0.032012 | -0.000544579408（L1089） | -0.028889 |
| 13 | +0.00127577582（L1220） | +0.091409 | +0.000525901185（L1184） | +0.033317 |
| 14 | -0.000307738670（L1318） | -0.014808 | -0.000926205528（L1279） | -0.036530 |
| 15 | -0.000646312295（L1416） | -0.031521 | -0.000712368784（L1374） | -0.034111 |
| 16 | +0.000164946506（L1514） | +0.009832 | +0.000737638411（L1469） | +0.044135 |
| 17 | -0.0000742508627（L1612） | -0.005053 | -0.00103889847（L1564） | -0.069610 |
| 18 | -0.000644321358（L1710） | -0.048891 | -0.000264269995（L1659） | -0.015956 |
| 19 | -0.000284783783（L1808） | -0.015294 | +0.00110338600（L1754） | +0.057174 |
| 20 | -0.000177818138（L1906） | -0.010376 | -0.000116313384（L1849） | -0.004979 |

关键限制：

1. 这些是相关训练状态下的稀疏抽样，不是 1500 次更新的全程冲突率，不是独立同分布观测，也不是置信区间或显著性检验。历史技术检查中重复的首批不能再加入计数。
2. 当前 `cosine` 的分母使用全部可训练参数上的 KD 范数。它不是 Context-only、adapter-only 或共同参数限定的余弦。不能将上表数值改名为这些指标。
3. `dot` 有一个有效的特殊解释：C3T 对 head/probability 参数没有直接梯度，因此全可训练参数内积等于下文共同参数集合 S 上的内积。该结论有源码和已保存 route gate 支持，不是由模块名称猜测。
4. 两组多数负内积及前期可观察的负余弦支持实际方向冲突，依据不是 KD 范数较大。但较小的后期负内积也必须保留，不应凭主观阈值重新删选。
5. Context 单独与 adapter 单独的 dot、cosine、冲突率：**NOT AVAILABLE**。只能从联合负内积推出至少一部分共同参数贡献为负，不能推出两个模块各自均冲突。
6. 实际 Adam 更新方向的冲突、冲突对泛化下降的因果作用、投影后的收益：**NOT AVAILABLE / 尚未验证**。

### 1.3 范数与方向必须分开解释

两个 epoch1 probe 的已保存梯度范数如下。C3T 列已含 0.1 权重，KD 列已含 1.0 权重。

| 初始化 | 参数组 | KD 梯度范数 | 0.1 C3T 梯度范数 |
|---|---|---:|---:|
| StageA0 | Context generators | 1.244461094107917 | 0.01560606376854405 |
| StageA0 | adapter Linear | 2.522418312248787 | 0.009693078186514452 |
| StageA1 | Context generators | 1.3463096592086021 | 0.01674327649505023 |
| StageA1 | adapter Linear | 3.2410755720781586 | 0.010179348460730268 |

出处：G0/G1，L14–26。两个初始化 epoch1 的 adapter LayerNorm 梯度均为 0；零初始化 Linear 导致这一现象是可解释的，不能因此永久剔除 LayerNorm。G0 epoch2 L112–124、G1 epoch2 L109–121 已记录其非零梯度。

范数不等只支持尺度差异；负内积才支持欧氏梯度方向冲突。两种现象可同时存在，不能相互替代。

## 2. 实际损失和完整梯度路径

### 2.1 前向与冻结范围

同一真实 TRAIN 图像的主视图与实际次视图分别经过：

```text
冻结 ResNet34 -> avgpool hR[512]
实际对应视图的冻结 DINO CLS hD[768]
    -> trainable LayerNorm768 -> trainable zero-init Linear768->512
hR + adapter(hD)
    -> 冻结原 FC512->1000（保持对输入的 autograd）
    -> 112 个 trainable context generators，各输出64维
    -> 正/负 contexts e+/e-，各32维
    -> trainable 原生 probability generator -> p[112]
    -> z_k = e-_k + p_k(e+_k-e-_k)
    -> flatten[3584] -> trainable 原生 Linear3584->200
```

源码：[dino_sscbe/method.py](dino_sscbe/method.py)::`make_student`，L244–288；`assert_frozen`，L291–299。没有 spatial 替代路径、DINO-logit 分类旁路或新增推理模块。冻结 FC 的参数不更新，但 L267–268 明确保留适配器到 Context 的输入梯度。StageA1 使用同一 B factory，仅将严格加载重定向到真实 Seed1：[c3t_stagea1/common.py](c3t_stagea1/common.py)::`make_student1`，L344–353。

ResNet/FC、所有 BN、DINO 编码器、外部 probe、基础 KL 教师保持冻结。学生可训练参数历史记录为 8,287,497；不新增模型参数。

### 2.2 基础损失和两个不同教师

设物理批次大小 n，主/次视图 v∈{a,b}，学生 logits 为 s，原初始化冻结教师 logits 为 s0：

\[
L_0=\tfrac12(CE(s^a,y)+CE(s^b,y))
 +0.05 L_{\mathrm{KL,init},T=1}+0.1 BCE_{\mathrm{primary},L600}.
\]

任务 CE 覆盖两个视图；原教师 KL 对同视图 2n 个 logits 使用 batchmean；原概念 BCE 只在主视图合法 L 图片的 112 维上取均值，不给次视图或 U 新增概念 GT。空 L 批次使用连图零项。

源码：[concept_consistent_reweight/native.py](concept_consistent_reweight/native.py)::`base_objective`，L97–124；[c3t_stagea1/finetune.py](c3t_stagea1/finetune.py)::`forward_loss`，L59–87。该调用传入全 1 样本权重，未启用重加权。

基础 KL 教师必须随初始化匹配：StageA0 用冻结 StageA0 epoch100；StageA1 用冻结 StageA1 epoch100。它和外部 DINO-only 教师是不同对象，不能合并或互换。

### 2.3 外部 KD

\[
L_K=\frac{T^2}{2n}\sum_{i,v}
 KL\!\left(\operatorname{softmax}(t_i^v/T)
 \;\|\;\operatorname{softmax}(s_i^v/T)\right),\quad T=2.
\]

系数固定 1.0。主视图取原图教师缓存；次视图按实际 flip mask 取原图或翻转缓存，不是始终复用原图 logits。teacher logits detach，KL 使用稳定的 log_softmax/log_target 实现。

源码：[c3t_strong_teacher_kd/method.py](c3t_strong_teacher_kd/method.py)::`forward`，L6–21，核心：

```python
external = torch.cat((primary[indices], torch.where(flips[:, None], flipped[indices], primary[indices])), 0).detach()
kd = kd_loss(values["outputs"]["logits"], external, temperature=2)
```

[rced/method.py](rced/method.py)::`kd_loss`，L301–304：

```python
return temperature**2 * F.kl_div(F.log_softmax(student/temperature,dim=-1),
    F.log_softmax(teacher.detach()/temperature,dim=-1),reduction="batchmean",log_target=True)
```

其 logits 梯度为 `T/(2n) * (softmax(s/T)-softmax(t/T))`。梯度经过 head、z、p、正负 Context、Context generators、冻结 FC 的输入以及 adapter；教师和冻结骨干不更新。

### 2.4 原 Top-3 C3T

\[
R_i=\operatorname{Top3}_{r\ne y_i}\operatorname{stopgrad}(s_i^a[r]),
\quad q_{irk}=(\operatorname{sg}W_{y_i k}-\operatorname{sg}W_{rk})^\top(e^+_{ik}-e^-_{ik}).
\]

仅在主视图使用合法 L 图片、有效二值概念 GT、TRAIN-L 构建的两类可靠相反状态，以及样本标签与真实类属性一致的位置。记该合法三元组集合为 E，极性 t=state(y,k)-state(r,k)∈{+1,-1}：

\[
L_C=|E|^{-1}\sum_{(i,r,k)\in E}\operatorname{softplus}(-t_{irk}q_{irk}).
\]

E 为空时返回连图零，不填伪标签。仍是全批合法三元组均值，不改为每类/每图/每 rival 平均。Top-3 来自学生主视图，不是外部教师选 rival。

源码：[multi_competitor_c3t/objective.py](multi_competitor_c3t/objective.py)::`select_rivals`，L8–19；`reduce_terms`，L22–59；`evidence`，L62–83；`extra_loss`，L86–89。已明确 head detach（L72）、rival stop-gradient（L12–18）及 U 概念 NaN 断言（L67–68）。TRAIN-L 属性规则：[c3t/method.py](c3t/method.py)::`attributes`，L133–196，尤其 L143–149、L176–177。

在固定 contexts 时 q 是原生 y−r margin 对 p_k 的条件偏导数；不代表对图像的完整因果导数。对加权 C3T，

\[
\frac{\partial(0.1L_C)}{\partial e^+_{ik}}
=-\frac{0.1}{|E|}\sum_{r:(i,r,k)\in E}
t_{irk}\sigma(-t_{irk}q_{irk})(\operatorname{sg}W_{yk}-\operatorname{sg}W_{rk}),
\qquad \partial_{e^-}=-\partial_{e^+}.
\]

因此 C3T 直接更新正负 Context 及其 Context generators/adapter 上游；对 probability generator、head、p、z、logits 没有直接梯度。共享上游更新后 p 可以间接变化。对应已实现解析检查：[multi_competitor_c3t/objective.py](multi_competitor_c3t/objective.py)::`analytical_context_gradient`，L92–100；`route_gate`，L119–137。G0/G1 的 L72–94 保存了 PASS、合法 primary-only 及 head/probability 无直接梯度记录。

### 2.5 原优化图确实没有投影

\[
L_{\mathrm{old}}=L_0+1.0L_K+0.1L_C.
\]

[c3t_strong_teacher_kd/method.py](c3t_strong_teacher_kd/method.py)::`forward`，L18–19；[c3t_kd_cross_initialization/method.py](c3t_kd_cross_initialization/method.py)，L2–13，仅做相同实现的 A/B 命名映射。

原训练使用 `values["loss"].backward()` 后直接 `optimizer.step()`，并非已有隐含投影。既有 VJP 在每轮首批 retain_graph、allow_unused 下只读测量，断言没有污染 `.grad`：[c3t_strong_teacher_kd/method.py](c3t_strong_teacher_kd/method.py)::`gradient_audit`，L24–58；两套 train.py 的实际 backward/step 位置见第1.2节。

## 3. 唯一投影定义及数学审查

### 3.1 固定共同参数范围，使用一个联合空间

S 固定为：

- `core.concept_context_generators.*`；
- `adapter.1.*`（768→512 Linear）；
- `adapter.0.*`（LayerNorm）。

这些结构参数由 KD 与 C3T 共同依赖；当前 batch 某梯度为零不等于永久移出 S。排除 `core.c2y_model.*`、`core.concept_prob_generators.*`、骨干/FC/BN、未参与原生前向的模块和所有教师。组名依据：[c3t/method.py](c3t/method.py)::`gradient_group/grad_groups`，L277–296。

**将 S 中所有参数按固定登记顺序视为一个联合向量，执行一次投影；不逐层、逐张量或逐坐标分别投影。** 后几种选择会形成不同优化算法，本报告不授权追加比较或择优。单独 Context/adapter 的统计用于解释，不能自动改变投影范围。

令带真实损失系数的梯度为：

\[
g_0=\nabla L_0,\qquad k=\nabla(1.0L_K),\qquad c=\nabla(0.1L_C),
\quad d=\langle k_S,c_S\rangle,\quad N=\|c_S\|^2.
\]

因为 c 在 S 外没有直接分量，既有 `gradient_audit` 的全参数 dot 正是 d。但已保存 cosine 为 `d/(||k_all|| ||c_S||)`，不能直接用作 `cos_S=d/(||k_S|| ||c_S||)`。Context/adapter 分组范数不能反推出各组 dot。技术检查须补记共同空间和各组的真实 dot/cos/norm。

### 3.2 非对称、仅在负内积时修改 KD

\[
k'_S=\begin{cases}
k_S-\dfrac{d}{N}c_S,&N>0\ \text{且}\ d<0,\\
k_S,&N=0\ \text{或}\ d\ge0.
\end{cases}
\]

\[
g'_S=(g_0+k+c)_S+(k'_S-k_S),\qquad
g'_{\bar S}=(g_0+k+c)_{\bar S}.
\]

只改变 KD 的冲突分量，不投影基础 CE、原教师 KL、概念 BCE 或 C3T 本身；不对 head/probability 添加由 c 构造的新梯度。不做梯度裁剪、重标定、norm matching、额外系数或第二种投影。

N=0 必须精确分支跳过。不能用任意 epsilon 将算法改为软投影，也不能为“负内积不足”搜索阈值。标量累计按历史 dot 的 float64 精度；极小非零范数可使用等价单位方向 `u=c_S/||c_S||`、`k'=k-min(0,<k,u>)*u` 避免中间比例溢出。零范数仍须先分支，非有限值必须停止，不能自动修复。

当触发投影时：

\[
\langle k'_S,c_S\rangle=0,\quad
\|k'_S\|^2=\|k_S\|^2-d^2/N,\quad
\|k'_S-k_S\|=|d|/\|c_S\|.
\]

这是离原 KD 梯度最近、满足 `<k',c> >= 0` 的欧氏半空间投影。对原总梯度，`<g',c>=<g_old,c>-d`，只保证消除 **KD 对联合 C3T 方向的负分量**；基础损失仍可能与 c 冲突，总梯度也未必与 c 正对齐。联合投影不保证 Context、adapter 各自的新 dot 都非负。

### 3.3 不能把干预解释成纯方向控制

1. 投影降低 KD 梯度范数，因而同时改变其有效强度；它不是“保持范数只改方向”。需要记录修改量及其相对 KD 范数比例，但不据此调系数。
2. 对正数 β，投影到 βc 与 c 的正交半空间结果相同。因此固定 C3T 系数 0.1 不限制冲突时的投影优先级，也不意味着修改量只有原 C3T 梯度的 0.1 倍。不能隐瞒这个优化目标变化。
3. 只保护已平均后的 Top-3 C3T 参数梯度，不保证每个 rival、概念、类别或样本的梯度受益；不解决 C3T 内部的多 rival 抵消。
4. 参数欧氏内积与 Context 输出空间内积不同，不能用 Context 输出余弦代替待投影参数的真实 VJP。
5. 它是已有梯度投影思想的固定非对称应用，不应作为新的模型结构或独立理论创新宣称。

## 4. Adam、无冲突等价性与实现边界

原 Adam 配置必须保持：native lr=1e-5，head lr=1e-4，adapter lr=1e-4；betas=(0.9,0.999)，eps=1e-8，weight_decay=0，无 scheduler/AMP/梯度裁剪。依据：[dino_sscbe/protocol.json](dino_sscbe/protocol.json)，L20–40、L51–54、L85；[c3t_stagea1_top3/common.py](c3t_stagea1_top3/common.py)::`scope_and_optimizer`，L188–205。这里 Adam 原有 eps 与投影除数是不同问题，不能删除或擅改优化器 eps。

未来实现应保留一次原总损失 backward，在其 `.grad` 上仅对触发冲突的 S 施加增量；额外 VJP 不累积 `.grad`。无冲突或 c=0 分支直接保留原 `.grad`，不要重新将三项梯度相加，否则浮点求和顺序变化会破坏严格恢复要求。S 外同一参数状态、同一 forward 下梯度逐元素不变，None/零语义保持不变；不承诺这些参数后续训练轨迹仍与历史端点相同。

只向未改变的原 Adam 提交 g' 并正常 step；不在 Adam 后投影参数位移，不修改动量/二阶矩，不增加 optimizer.step 次数。无冲突等价检查须从相同参数和相同 optimizer state 比较梯度、Adam state 和一次更新结果。

**欧氏投影不能保证 Adam 的实际参数位移改善 C3T。** 即使没有历史动量，分组学习率和逐坐标预条件也使位移不再是联合欧氏梯度的单一正倍数；有动量时更不等价。共同空间投影的零内积保证只属于投影前后的原始参数梯度。技术检查/训练记录应另记 `c·Δθ`（或等价的 descent displacement 对齐量）及实际位移范数；它们是诊断，不用来新增优化变体。

## 5. 配对身份、权限及预算

### 5.1 两个初始化和教师的登记身份

| 对象 | 已有路径 | 已登记 SHA256 |
|---|---|---|
| StageA0 初始化 / 基础 KL 教师 | `clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt` | `84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c` |
| StageA1 初始化 / 基础 KL 教师 | `c3t_stagea1/runs/stagea1_ft0/stagea/clean_sscbm_seed1_final_epoch100.pt` | `c5328b6edef10b7dadfcdab0051dc0a6e03d70e8eab10b4a99e08ce072c3f626` |
| 冻结外部教师 epoch100 probe | `rced/runs/seed0/teacher/probe_epoch100.pt` | `728ab0caadaa62d953a9ed3bbb026f2b19fc3df64fd85a4a82dd212e5bf538d9` |
| 两初始化共用的 TRAIN 双视图教师 logits | `c3t_strong_teacher_kd/runs/stagea1_ft0/TRAIN_TEACHER_logits_two_views.npz` | `f8b8da6f610b99e78126096999d4f3488d03c855254aab0d09d902e6b32bf55f` |

来源：[StageA0 protocol](c3t_kd_cross_initialization/protocol.json)，L8–33；[StageA1 protocol](c3t_strong_teacher_kd/protocol.json)，L9–24；两个原 C3T-KD `training_audit.json` 的初始化、teacher_identity、targets 字段。沿用现有官方 DINO 和 probe 认证，不重新训练、选择或替换教师。原技术记录已登记教师构造 RNG 恢复；新隔离实现仍需证明额外 VJP/记录不改变输入随机流。

### 5.2 四个冻结对照

| 初始化 | 方法 | 既有 epoch20 checkpoint | 已登记 SHA256 |
|---|---|---|---|
| A0 | B-KD | `c3t_kd_cross_initialization/runs/stagea0_ft0/A/model_epoch20.pt` | `657d9dc9306e06b2182cef7abb948277c83b806fd2bbb595ce5a660b4a096b8f` |
| A0 | C3T-KD | `c3t_kd_cross_initialization/runs/stagea0_ft0/B/model_epoch20.pt` | `e50ff5be171cf7bc899eb064c94f83c2a5a9f3dc813f28e8e5d5ef3623008985` |
| A1 | B-KD | `c3t_strong_teacher_kd/runs/stagea1_ft0/B_KD/model_epoch20.pt` | `14f23fcf5b0a30a64fd1aba24bb4f9f5570f7719aae24e5eb875f50231a3c62d` |
| A1 | C3T-KD | `c3t_strong_teacher_kd/runs/stagea1_ft0/C3T_KD/model_epoch20.pt` | `b7ea77bef55115ba14a85250453f436a5e5e360fcab1d8804c49ee82d03943a3` |

来源：各端点 `training_audit.json` 的 `checkpoint_sha256`（A0 L392，A1 L404）。新方案如获批准，只各训练一个 A0/FT0、A1/FT0 端点；从对应 StageA epoch100 开始，不从这些 epoch20 对照继续训练，不重训冻结对照。

### 5.3 数据、输入及公平性

- CUB TRAIN4796，全部任务标签可用；概念 GT 只允许原认证 L600、每类3张、原112维顺序。U 的概念目标保留 NaN，不能从 pickle 中提取其概念标签构造监督或属性。
- 属性是预处理 class-level 标签。三张一致不是三次独立图片级证据；不要把这一监督称为图片级概念真值或真正的任务标签半监督。
- 原主视图 CenterCrop299；次视图同一裁剪、固定随机水平翻转。CLS、教师 logits 必须按该次实际 flip 对齐。沿用每步 sample/view/pixel/feature/teacher-logit/RNG receipts，逐项与同初始化历史 C3T-KD 对照匹配。
- 20 epoch、每轮75步、每步64物理图像，最后一批不 drop；1500 次 Adam 更新。每图每轮一次、双视图；L 概念 BCE 每轮600张且仅主视图。历史记录为95,920物理图像曝光、191,840视图、12,000次 L 概念曝光。
- 初始化、参数数目、前向、损失、冻结范围和训练曝光不变；额外 VJP 与投影增加反向计算和内存成本。不能声称计算量/墙钟时间完全相同，也不能为补偿额外计算减少更新或样本。新耗时/峰值显存尚无证据，不能按旧值直接承诺。
- 不用 VAL 决定投影范围、符号阈值、批次、系数、epoch 或是否保留某初始化。两个固定末轮端点都完成后再统一评价；不访问 TEST。

权限依据：[c3t_stagea1/common.py](c3t_stagea1/common.py)::`train_inputs`，L227–276；属性规则见第2.4节。曝光与权限的既有数值：A0 原 C3T-KD `training_audit.json` L382–397；A1 原 C3T-KD `training_audit.json` L389–409。原输入逐步匹配位置：A0 train.py L93–100；A1 train.py L99–111。

已知 TRAIN3340/VAL3310 内容重复，主口径保留1198张并固定剔除 VAL3310 报1197敏感性。不得声称历史数据绝对无重复/无泄漏；本方案只是不引入新的数据权限变化。既有处理：[c3t_kd_cross_initialization/evaluate.py](c3t_kd_cross_initialization/evaluate.py)，L118–129、L197。历史上 TEST 已访问，本轮不得再次访问，也不能称新盲测。

## 6. 编码获批后的强制技术检查合同

以下仅为应实现的验收要求，**不是已完成检查，也不提供不存在的运行入口**。所有数值检查均由所有者运行；任一失败停止，不放宽 Guard、容差、数据权限或算法以追求 PASS。

| 阶段 | 必须核对 | 通过标准 / 停止条件 |
|---|---|---|
| metadata preflight | 两初始化、对应原 KL 教师、外部 probe、双视图缓存、原 C3T-KD checkpoint/预测、源码快照、optimizer scope | 现场哈希与原登记相符；不能修改原 RUN/source pin；不打开 VAL/TEST 图片或指标用于技术门槛 |
| TRAIN-only replay | 原训练 schedule 中预先固定的 epoch1 第一批64张；两初始化均检查，不按损失/冲突筛批 | 原 forward、损失、rival/mask、有效三元组、原无投影梯度与既有实现重放一致；数值不同先定位，不能伪造等价 |
| 分组方向证据 | Context、adapter Linear、adapter LN、adapter 合计、联合 S 的 k/c dot、cos、norm；head/probability 的 C3T VJP | 各组 dot 相加等于联合 dot；零范数 cosine 记 null；非共享 C3T VJP 必须 None/按既有连图零语义审计；不能因单独一组不冲突临时改变 S |
| 解析/数值投影 | d<0、d>0、d=0、c=0、k=0、空合法集、非有限输入、小非零范数 | 负分支满足公式与联合正交；非负/零分支原梯度逐元素不变；NaN/Inf 停止；不自动添加 epsilon/阈值 |
| 梯度路径 | detached head/rival、C3T primary-L-only、KD 双视图、adapter/Context 的真实 VJP | 保持原 route gate；不制造对 head/probability 的 C3T 梯度；KD 不把教师接入反向 |
| Adam 等价/隔离 | 相同起点、相同 optimizer state、原分组 LR/eps；无冲突和零 c 比较；负分支只提交规定 g' | 无冲突梯度、state、一步更新严格一致；负分支与相同 Adam 对规定 g' 的直接更新一致；不将后处理位移冒充梯度投影 |
| 更新/冻结审计 | 仅在独立临时检查副本做必要的一步 Adam 检查，正式端点仍0步；BN、backbone/FC/教师 buffers/state；RNG | 不将技术检查权重/Adam state带入训练；冻结权重/BN buffers不变；正式学生重新严格初始化；技术记录真实反映检查副本的更新次数 |
| 权限与污染不变性 | U 概念字段 NaN/污染替换，L mask、112顺序、实际翻转缓存、禁止 TEST/VAL训练 | 原基础损失、C3T、投影标量及梯度均不依赖 U GT；没有非法文件访问；FAIL完整保留 |

新投影的浮点正交残差容差应在实现审计中按 dtype、向量范数及累计误差写死，并与解析例子校对；不得根据 VAL 或检查失败后的“好看数值”选择容差。浮点数值容差不参与 d<0 的训练分支定义。

已有历史 TECHNICAL_PASS 只覆盖旧求和优化和旧数据路径，不能继承为新投影的 PASS。共享参数分组 dot 缺失须补记；如果重放不能认证 joint-S 冲突或关键梯度路径，**NO-GO，禁止训练**。

## 7. 正式运行时应固定保存的证据与评价

若代码及所有者技术检查后获准正式训练，逐 batch 只读记录：n、L 数量、合法三元组、零 C3T 批次、S/Context/adapter 各组原 dot/cos/norm、联合投影触发、修正范数、KD 投影后范数及联合 dot、基础梯度关系、总梯度与 c 的内积、实际 Adam 位移对齐量、各模块梯度、Context 差异范数、全部输入 receipts、冻结/RNG审计。冲突频率分母要同时明确“全部 batch”及“k、c均非零的可定义 batch”；原始负号、零和 null 分开保存。

不保存庞大的逐样本参数梯度；不为诊断重跑不同随机 batch，不增加教师前向。性能验证前可用 TRAIN 技术副本核验公式，不能因为技术检查阶段的任务表现选择算法。

末轮 VAL 主报告为同初始化配对的：

1. 新端点减原 C3T-KD：主要比较；新端点减原 B-KD：同步比较。
2. Overall、Macro-F1、Balanced、class-level Concept Accuracy/Macro-F1；1198与固定1197两口径，200类、逐图 corrected/worsened/net。
3. 先对齐原预测的 image_id、类别顺序、图片字节身份及样本顺序。不能拼接不一致预测；必要时停止报告配对结果而不是静默按位置比较。
4. 明确两个独立 StageA 初始化各只有 FT0；不选优初始化，不把两个初始化当成大量独立运行。不做 TEST、TTA、集成或最佳 epoch 选择。

可能结果及允许结论：

| 观察 | 允许结论 |
|---|---|
| 投影代数与 TRAIN gate 通过，VAL不改善 | 已存在冲突，但该固定抑制没有验证出性能收益；停止，不搜索新系数/范围 |
| 只改善一个初始化，另一个失败 | 跨初始化不稳定；完整保留结果，不称稳定独立贡献 |
| 两初始化均超过原 C3T-KD且Macro-F1同步改善 | 支持这一固定优化干预的可重复正向信号；仍不能证明原边际收益小主要由冲突造成 |
| 投影使概念指标退化或性能与概念权衡 | 如实报告，不称概念忠实性提高 |
| Euclid joint dot改善但Adam实际位移未改善C3T对齐 | 是本方案的优化限制；不转为另一种Adam/分层投影追加试验 |

## 8. 最终预审裁决与交付边界

| 审查项 | 裁决 |
|---|---|
| 真实梯度方向冲突是否存在 | **有既有实验支持**：两个实际 C3T-KD 轨迹的抽样 joint-S 负内积分别18/20、17/20；不是仅凭范数 |
| Context和adapter各自是否冲突 | **证据不足**：分组 dot/cos 未保存；联合 dot 不能定位责任模块 |
| 唯一联合 S、非对称 KD 投影数学是否成立 | **PASS_STATIC**：负分量去除、零分支和 S 外隔离有明确解析定义 |
| 是否保证原C3T在Adam下得到改善 | **否**：欧氏梯度、分组LR/Adam位移、泛化收益必须分开 |
| 是否证明当前分类瓶颈由KD冲突造成 | **尚未证明**：这里只有局部一阶关联和冻结性能现象 |
| 是否进入隔离实现 | **有条件GO**：仅本文唯一方案；须经用户审核，不扩展算法 |
| 现在是否可正式训练 | **NO-GO_FOR_TRAINING_NOW**：本轮无新代码、无新数值检查、无新TECHNICAL_PASS |

先交付本报告供审核。审核允许后才能实现隔离入口及 preflight、technical check、train、evaluate 四阶段所有者命令；新技术检查全部真实通过后才具备正式训练条件。既有方法、源码、checkpoint、RUN、失败记录和结果均保持冻结。
