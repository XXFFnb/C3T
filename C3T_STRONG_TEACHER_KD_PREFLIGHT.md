# C3T 强教师知识蒸馏：源码级预审

项目：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS`。范围：认证现有教师、审查固定两臂设计；不实现训练、不执行程序、不读取TEST数据或预测文件。

## 1. 裁决与当前阻塞项

**教师来源：PASS_WITH_LIMITATIONS（源码及历史认证记录层面）。固定实验：HOLD，尚未批准编码或训练。**

已定位真实的DINO-only教师：官方冻结DINOv2 ViT-B/14 CLS + `Linear(768,200)`，固定TRAIN-only probe epoch100。历史记录将87.8965% VAL成绩、probe、官方权重和TRAIN特征绑定到同一条身份链，未发现该训练入口使用VAL选epoch、调probe参数或读取TEST的代码。当前权重字节、NPZ内容及数值梯度没有重新运行认证；本报告不出具新的运行时PASS。

**必须先解决的协议冲突：**本次要求“保留冻结C0教师KL”，但已有独立StageA1 B/Top-3实验实际使用**冻结StageA1 epoch100**作为基础KL教师。`c3t_stagea1/protocol.json:50–56`明确写出该教师；`c3t_stagea1/finetune.py::train_arm:177`加载Seed1教师，`forward_loss:74–79`计算其同视图KL。这里不是文件命名差异。

- 为保持与既有StageA1 Top-3的主比较只增加外部KD，本报告建议继续使用**同一个冻结StageA1教师**，在实现中命名为`initial_stagea_teacher`，待所有者审核确认。
- 如果“C0”明确要求StageA0权重，则该要求会同时改变基础KL目标；新两臂之间仍可配对，但与旧StageA1 Top-3的差值不能解释为单独增加KD的效果。不得静默替换教师或宣称原协议不变。

此外，本报告将**新增外部KD固定定义为两个实际视图的均值，包含T²缩放**，见第5节。旧R-CED实际为`primary_only`，不能直接复制其循环后声称已经实现这一口径。此定义随本报告一起接受审核，不设置第二套试验方案。

## 2. 87.8965%教师的实际来源与身份

### 2.1 文件和历史SHA256

以下均为现存记录中的原值，未由本次重新计算。官方来源/权重由`rced/runs/seed0/teacher/assets/official_identity.json:2–8,169–173`记录；其余由`train_features_audit.json`、`probe_audit.json`和`final_VAL_audit.json`相互绑定。

| 对象 | 项目内路径 | 历史SHA256 |
|---|---|---|
| 官方无分类头ViT-B/14 | `rced/runs/seed0/teacher/assets/dinov2_vitb14_pretrain.pth` | `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73` |
| 官方身份记录 | `rced/runs/seed0/teacher/assets/official_identity.json` | `da376d07a1cee6ec044457cefeacbecaf5b267140fade9cf493887a85cd4fb7f` |
| 冻结编码器state | 同上权重对应的已记录state摘要 | `c170efa1bc6b5c5bb270258fcf710c2a2c91f38d107afb87793d7c08bfe57561` |
| 原始TRAIN CLS | `rced/runs/seed0/teacher/TRAIN_features.npz` | `a8afeec23b0f795da7fec492db4df44ecf3e677a110f0b139331b3c2ed49e8c4` |
| 最终线性probe | `rced/runs/seed0/teacher/probe_epoch100.pt` | `728ab0caadaa62d953a9ed3bbb026f2b19fc3df64fd85a4a82dd212e5bf538d9` |
| 原始视图TRAIN logits | `rced/runs/seed0/teacher/TRAIN_logits.npz` | `43fb4d92c9887eb2e24ee8b5ec33709ea5b4a92b5b661386691dc74b6d0a7541` |
| 历史教师VAL logits | `rced/runs/seed0/teacher/final_VAL_logits.npz`，本次未打开数组 | `8c834a32366e850d6a349a62cbd258ec5ece0a516cd2ca1326e9b1ee14e47d99` |
| TRAIN manifest | `rced/runs/seed0/TRAIN_manifest.csv` | `aa54d65d439f709efdc719b591fbd2eec4ba0205e54596871156c5cc1f5e06bd` |

官方仓库为`https://github.com/facebookresearch/dinov2`，固定commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8`；权重来源为`https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth`。来源策略是官方HTTPS下载记录与本地SHA绑定，**没有已发布的独立官方SHA校验值**，不能将本地摘要描述为官方签名认证。

### 2.2 原始训练链，而非仅依据成绩文件

1. `rced/extract_teacher_features.py::extract:83–115`只加载TRAIN，提取`x_norm_clstoken`，记录冻结前后state不变及VAL/TEST未打开。`rced/method.py::load_encoder:351–379`核对官方来源/源码摘要，强制`strict=True`，要求768维、patch14、无register、Identity分类头，随后`eval().requires_grad_(False)`。
2. `rced/method.py::teacher_features:382–412`先取学生同内容RGB CenterCrop299，再Resize224×224 BICUBIC、ImageNet归一化。CLS不额外L2归一化，不能改成学生adapter的LayerNorm输出再送probe。
3. `rced/train_teacher_probe.py::execute:16–39`核对特征来源、4796个image_id及真实任务label逐行一致；虽然共用数据入口构造合法L概念目标，紧接着`del concepts`，probe训练目标仅为任务CE。
4. 同文件`:42–79`仅训练`Linear(768,200)`的153800个参数：AdamW，lr0.001、weight_decay0.0001、batch256、100epoch、1900updates，seed0，shuffle_seed830011；每张TRAIN每轮一次，无scheduler、无best-checkpoint选择。
5. 同文件`:81–100`固定保存epoch100权重和TRAIN logits，冻结probe。`probe_started.json:5–23`与`probe_audit.json:18–34`的配置一致。历史运行源码另存于`rced/runs/seed0/source_snapshot/rced/train_teacher_probe.py`，本次人工阅读了其完整124行；上述关键训练逻辑与当前文件一致。`rced/runs/seed0/RUN.json:19–24`保存训练、特征、方法和评价源码的历史摘要。
6. `rced/evaluate.py::gate_for_evaluation:14–19`要求旧R-CED三学生全部固定epoch20完成后才允许教师VAL；`teacher_final_val:91–109`再次验证probe结构、epoch100/1900、特征来源与严格加载；`:118–127`记录教师及编码器不变、VAL未用于调参、TEST未打开。

### 2.3 已有真实指标及认证边界

`rced/runs/seed0/teacher/final_VAL_audit.json:4–40`记录：

| 指标 | 原始数值/计数 |
|---|---|
| VAL1198 Overall | `0.8789649415692822`，1053/1198，即87.8965% |
| VAL1198 Macro-F1 | `0.8752316762185184` |
| VAL1198 Balanced | `0.8840353535353536` |
| VAL1197去重敏感性Overall | `0.8788638262322472`，1052/1197 |
| 原始TRAIN视图准确率 | `1.0`，4796/4796 |

这些是历史记录，不是本次重放结果。教师已经用全部TRAIN标签拟合，TRAIN准确率是样本内数值，不是out-of-fold教师质量。**翻转TRAIN视图准确率、T=2分布熵、最大概率与KL梯度尺度：NOT AVAILABLE，本次未计算。**不得根据这些尚未得到的统计预先加入过滤、权重或温度调整。

目前证据支持“合法TRAIN任务监督训练的固定教师”，不支持“数据在所有意义上完全无泄漏”：

- 原划分存在TRAIN image_id3340与VAL image_id3310的同内容重复，同属class57。`concept_consistent_reweight/data.py::load_val_for_evaluation:248–258`和既有StageA1 Top-3 `evaluation/EVALUATION_AUDIT.json:46–62`明确记载。保留原1198主口径并报告剔除3310后的1197结果，不改训练名单，不声称主VAL完全内容独立。
- 该教师训练/评价链未见TEST入口，历史审计亦记录`TEST_opened=false`；这不等于整个项目从未访问TEST，也不能排除日志以外的人为历史决策。新实验禁止读取TEST及其预测缓存。
- 官方外部预训练使用LVD142M；项目资料不足以认证该预训练语料与CUB逐图无重叠。
- 87.8965%已经被观察到，并成为本次固定教师的研究依据。本轮只能称为使用既有教师的预注册验证，不能称为教师选择完全未接触VAL信息；不能再比较多个probe后挑教师。

## 3. 与CBM-Suite及旧R-CED的关系

已核实真实论文 *Rethinking Concept Bottleneck Models: From Pitfalls to Solutions*（CVPR 2026，CBM-Suite）。[论文第4.3节](https://arxiv.org/html/2603.05629v1#S4.SS3)使用视觉embedding上的线性probe提供教师监督；其概念编码和训练阶段与本项目不同。该文支持开展独立验证，不证明SSCBM embedding或本次固定KD必然受益，也不提供本项目T=2、系数1.0或1pp收益保证。CVF正式页面可由[论文出处](https://openaccess.thecvf.com/content/CVPR2026/html/Tapli_Rethinking_Concept_Bottleneck_Models_From_Pitfalls_to_Solutions_CVPR_2026_paper.html)定位；本次CVF正文读取返回403，正文依据为作者arXiv v1，不声称逐式复现正式版本。

项目已有相同教师的普通KD：`rced/protocol.json:87–90`为主视图、T=2、系数0.2；`rced/method.py::kd_loss:301–304`已有稳定的T²KL实现。旧R-CED学生不含成功B的早期DINO视觉残差，初始化也不是独立StageA1，故其负面结果不是本次设置的等价试验；也不能忽略其结果并声称“第一次使用该强教师”。本轮只采用普通全类别KD，不继承R-CED的可靠样本过滤、rival蒸馏或语义权重。

## 4. 固定学生、原生路径和对照身份

### 4.1 初始化与已有主对照

| 对象 | 路径/来源 | 身份 |
|---|---|---|
| 共同StageA1 epoch100 | `c3t_stagea1/runs/stagea1_ft0/stagea/clean_sscbm_seed1_final_epoch100.pt` | SHA `c5328b6edef10b7dadfcdab0051dc0a6e03d70e8eab10b4a99e08ce072c3f626` |
| 冻结StageA1 Top-3（M） | `c3t_stagea1_top3/runs/stagea1_ft0/M/model_epoch20.pt` | SHA `fda90896a69c8052b7d0db8644aec2ec4e607fe94a1b9271004ea72d0e3714d1` |
| 冻结StageA1 B | `c3t_stagea1/runs/stagea1_ft0/B/model_epoch20.pt` | 既有epoch20/1500端点，后续技术认证须绑定其原审计及预测 |

StageA1初始化和M摘要来源：`c3t_stagea1_top3/runs/stagea1_ft0/evaluation/EVALUATION_AUDIT.json:6–14`。严格restore要求epoch100、7400updates、Seed1协议、完整450项state和200×3584线性head，见`concept_consistent_reweight/native.py::restore_clean:9–39`。`c3t_stagea1/common.py::make_student1:344–353`复用B工厂，仅定向切换Seed1严格restore。

真正的主对照是StageA1 M，**不是**StageA0四种子均值，也不是StageA1 Top-1 D。现存`c3t_stagea1_top3/runs/stagea1_ft0/evaluation/VAL_metrics.csv:3`给出M：Overall `0.7813021702838063`（936/1198，78.1302%）、Macro-F1 `0.771593549097961`、Balanced `0.7914164862914863`、ClassLevel ConceptAcc `0.9289738850465061`、ConceptMacroF1 `0.7832287912333129`。其1197结果为`0.7811194653299917`，见同目录`VAL1197_duplicate_sensitivity.csv:3`。

原StageA1 B的Overall `0.7579298831385642`、Macro-F1 `0.7501836146814105`、Balanced `0.7724612193362194`，来源`c3t_stagea1/runs/stagea1_ft0/evaluation/VAL_metrics.csv:3`。这些端点只用于固定比较，不从其已微调权重继续训练。

### 4.2 完整学生计算图

`dino_sscbe/method.py::frozen_resnet_pool:235–241; make_student:244–288`：

```text
实际视图x → 冻结ResNet34(avgpool) → hR[512]
同一RGB裁剪/翻转 → 冻结DINOv2 → hD[768]
hR + Linear768→512(LayerNorm(hD)) → 冻结原FC512→1000
→ 112个原concept_context_generators → 各64维context
→ 原共享probability generator + sigmoid → p[112]
→ context切分e+[112,32]、e−[112,32]
→ z=e−+p·(e+−e−) → flatten[3584] → 原c2y Linear3584→200 → s
```

外部probe logits只进入训练目标。推理不运行probe、不平均教师预测、不增加TTA或集成成员；学生仍需原B的ResNet和DINO各自视觉路径。无概念后的视觉分类旁路。初始adapter Linear为零；两个新学生初始native输出应重放StageA1。冻结FC权重时必须保留其对adapter输入的反向传播，不能将FC包在`no_grad()`内。

## 5. 待审核的唯一损失定义

令批次有n张图，每张两个实际视图v∈{a,b}；学生logits为s_iv，冻结DINO-probe同视图logits为t_iv，基础冻结初始化教师logits为s⁰_iv。外部教师概率在T=2计算：

\[
q^T_{iv}=\operatorname{softmax}(\operatorname{sg}(t_{iv})/2),\qquad
q^S_{iv}=\operatorname{softmax}(s_{iv}/2),\qquad
L_{KD}=\frac{4}{2n}\sum_{i,v}\sum_{c=1}^{200}q^T_{ivc}(\log q^T_{ivc}-\log q^S_{ivc}).
\]

**外部KD系数1.0乘上面的整个T²KL；不再额外乘4。**类别维求和，2n个视图取均值；不能用`reduction='mean'`再除200，不能把两视图loss直接相加，不能把T=1概率当logits再次softmax。数值实现沿用`rced/method.py::kd_loss`的`log_softmax`与`kl_div(..., log_target=True, reduction='batchmean')`，但输入为两视图配对logits。这里没有teacher-top1正确过滤，全部合法TRAIN任务样本参与KD。

基础损失严格保留`concept_consistent_reweight/native.py::base_objective:97–124`：

\[
L_{base}=\tfrac12(CE_a+CE_b)+0.05L_{initKL,T=1}+0.1L_{conceptBCE,primary,L}.
\]

CE每视图按样本均值；基础KL按2n视图`batchmean`；概念BCE仅主视图原合法L图片上的全部112维元素均值，不加权、不改成空间概率或图片级Oracle标签。基础教师身份须按第1节解决。

Top-3部分复用`multi_competitor_c3t/objective.py::select_rivals:8–19; evidence:62–83; reduce_terms:22–59`，不调用Top-1辅助项累加：

\[
R_i=\operatorname{Top3}_{r\ne y_i}\operatorname{sg}(s_{ia,r}),\quad
w_{irk}=\operatorname{sg}(W_{y_i,k}-W_{r,k}),\quad
q_{irk}=w_{irk}^{\top}(e^+_{ia,k}-e^-_{ia,k}).
\]

设合法TRAIN-L构造的类别状态为π_yk、可靠掩码为ρ_yk，图片合法概念标签为c_ik，L_i为原权限。仅在

\[
\mu_{irk}=L_i\land\mathrm{valid}(c_{ik})\land\rho_{y_i k}\land\rho_{rk}
\land(\pi_{y_i k}\ne\pi_{rk})\land(c_{ik}=\pi_{y_i k})
\]

时监督，t_irk=π_yik−π_rk∈{−1,+1}；合法三元组集合E={(i,r,k):μ_irk}：

\[
L_3=|E|^{-1}\sum_{(i,r,k)\in E}\operatorname{softplus}(-t_{irk}q_{irk});\qquad
L_{B-KD}=L_{base}+1.0L_{KD},\quad
L_{C3T-KD}=L_{base}+1.0L_{KD}+0.1L_3.
\]

E为空则使用原实现的连接context的安全零loss，不填标签、不补竞争类。分母是全批有效三元组总数，不改为逐样本或逐竞争类别均值。竞争类来自**当前学生主视图**，不改为DINO教师竞争类；其轨迹会随KD改变，这是原算法行为，须记录覆盖变化，不能强制复用旧M的rival。

`c3t/method.py::attributes:133–177`严格从原600名L成员、每类3名的有效一致标签构造π/ρ。它们是预处理class-level代理属性，三份一致不等于三次独立图片证据。不将TRAIN-U、VAL或TEST概念GT加入原型。

## 6. 梯度审查

对一个视图，外部KD在上述2n平均下满足

\[
\frac{\partial L_{KD}}{\partial s_{iv}}=\frac{2}{2n}(q^S_{iv}-q^T_{iv}).
\]

方向为KL(教师||学生)，最小化时拉近学生到冻结教师。类别权重W和bias在KD分支保持可训练；教师logits、官方视觉特征和probe参数均停止梯度。设g=∂L/∂z，则native公式的局部偏导为

\[
\partial L/\partial p_k=g_k^\top(e^+_k-e^-_k),\quad
\partial L/\partial e^+_k|_p=p_k g_k,\quad
\partial L/\partial e^-_k|_p=(1-p_k)g_k.
\]

这些是把p及contexts当作图中独立节点时的偏导；实际context还影响p，共享上游总梯度必须包含该链式项。KD经head→z→p/正负contexts→context generators→冻结FC输入→adapter回传；不能detach学生z/p、context或head。概率饱和、e+≈e−或教师/学生预测接近均可能造成有效梯度很小，不能以“图连接存在”保证收益。

C3T单个有效三元组对e+的直接梯度为`−t·sigmoid(−tq)·w/|E|`，对e−相反；乘固定0.1后加入总梯度。rival和W停止梯度，因此该辅助项**不直接更新head、probability generator或p/z/logits节点**，经contexts更新上游adapter；CE、基础KL和新KD负责直接训练head/probability generator。现有`multi_competitor_c3t/objective.py::route_gate:103–137`已按此区分路径，不能要求C3T单项对head产生非零梯度来“验证成功”。

KD与C3T、CE及基础KL可能冲突。必须分别记录未加权/加权模块梯度范数、相对base比例及梯度内积/余弦，不调整系数以追求平衡。adapter Linear零初始化时，其前置LayerNorm的初始梯度可以为零，不能据此误判断图；KD单张图片或某些参数的梯度为零也不能被伪造为全部模块均有效。

## 7. 两视图、数据权限及预算公平性

- TRAIN4796张、200类全部任务标签；只有600张原合法L有112维class-level概念监督。`concept_consistent_reweight/data.py::load_train:87–118`依据认证成员名单提取L，U目标保持NaN；不能只凭类别号新选三张或读取U属性后遮盖loss。112顺序固定为已认证`SELECTED_CONCEPTS`/`concept_order.json`。
- 两臂与历史StageA1 Top-3使用同一FT0顺序和无状态view_seed：`c3t_stagea1/finetune.py::inputs:22–56`、`concept_consistent_reweight/data.py::TrainViews:160–179`。主视图CenterCrop299；次视图相同crop后p=0.5水平翻转；学生归一化mean0.5/std2。无需新增强。
- 已有合法缓存`dino_sscbe/runs/seed0/TRAIN_DINO_views.npz`同时保存原图/翻转CLS；SHA `93d55e1b53acfbd6c7396a2e18c80574eede90b152c5fd7a1ed38b242c110ecd`。`dino_sscbe/cache_features.py::execute:30–62`核对原图ID/标签，重放原图first64后生成真实翻转特征并记录冻结不变。原图first64最大误差的历史记录为0.0，不代表本次已重放。
- `c3t_stagea1/finetune.py::forward_loss:64–77`使用实际flip_mask选择次视图的primary或flipped特征。**外部教师也必须使用完全相同的选择**：主视图probe(primary)，次视图probe(where(flip,flipped,primary))。probe在原始官方CLS上运算，不通过学生adapter。旧`TRAIN_logits.npz`只有主视图，不能复制成翻转目标；需要的第二组logits可由现有翻转CLS与同一冻结probe得到，不训练probe、不新增DINO特征来源。
- 保留20epoch、每轮75批、batch64/drop_last=false、共1500updates；Adam，native_lr1e-5、head_lr1e-4、adapter_lr1e-4、betas(0.9,0.999)、eps1e-8、weight_decay0；无scheduler/AMP/gradient clipping。依据`c3t_stagea1/protocol.json:33–58`及`finetune.py:193–200`，不得继承probe的AdamW设置。
- 原ResNet34含FC、BN及未参与native的空间模块冻结；adapter、native context/probability generators和head可训练。与历史B相同8287497个可训练学生参数，adapter395264个。教师probe153800个冻结参数不计为学生容量；新KD不新增学生参数或推理分支。冻结范围依据`dino_sscbe/method.py::assert_frozen:291–299`、`c3t_stagea1_top3/common.py::scope_and_optimizer:188–205`。
- 两臂每个step的indices、view_seeds、主次像素、flip_mask、实际DINO特征摘要逐一匹配，沿用`c3t_stagea1_top3/common.py::MATCH_FIELDS:16–18`。教师加载/缓存应隔离或恢复RNG，不得因构造随机初始化Linear再加载权重而改变学生初始化或数据流。
- 原B/M/StageA1 checkpoint、源码、RUN.json及失败记录只读。后续新实现、新认证、新TRAIN目标缓存与结果写入新的独立目录；本阶段尚未建立或注册该目录。

## 8. 评价、结果解释和停止边界

只在两个新端点均完成后，以固定epoch20一次统一评估VAL1198；不取best epoch，不TTA、不集成、不重新评价教师来挑选配置。预先固定：

| 比较 | 能回答的问题 |
|---|---|
| C3T-KD − 原StageA1 M | 主要终点：保持原Top-3协议后新增固定KD的收益；成立前提是基础KL教师也保持相同 |
| B-KD − 原StageA1 B | 同架构下KD在没有C3T时的收益 |
| C3T-KD − B-KD | 相同KD条件下Top-3 C3T的附加收益 |
| `(C3T-KD−B-KD)−(M−B)` | 单个配对设置的描述性性能交互；不能直接作为已验证机制或统计显著性 |

主要目标为C3T-KD相对原M的Overall至少+1.0pp。它是预先登记的成功阈值，不是允许继续搜索的理由。Macro-F1、Balanced、Worst同步报告；1198口径达到1pp至少需要净增加12张正确图片，不以四舍五入后是否跨线裁决。四组的逐图预测必须按image_id/label/类别顺序严格对齐，记录corrected/worsened/net、逐类200类指标及1197敏感性。

概念报告固定使用`ClassLevel_concept_accuracy`及`ClassLevel_concept_macro_F1`，含112个概念逐项结果，与原B/M相同阈值和指标实现；不能更换阈值使新模型占优。class-level代理指标不等于图片级忠实性。

本轮尚无四端点统一的干预能力数值。已有Oracle实验不能代替StageA1 B/M及新KD模型的同协议比较：**干预能力目前标为NOT AVAILABLE**。如后续沿用已认证的部分图片级Oracle，应在运行前固定同一有效标签掩码、保持每张图contexts及head不变，并仅作离线诊断；不能用class-level替换p后称为真实图片Oracle。未完成该项时不得写“干预能力未下降”或“概念忠实性提高”。不因此增加训练臂或调整算法。

如果C3T-KD仅提高任务指标却损害概念指标，应分别量化；不能宣称分类和解释性兼得。若只有B-KD提高，收益应归于普通KD；若C3T-KD不超过B-KD，则无本设置下C3T附加收益证据。无论成败均按固定结果报告，不搜索系数、T、教师、epoch或数据子集。

## 9. 审核通过后才需要实现的技术认证清单

本节不是已执行的检查，也不提供本轮运行命令。

1. **教师身份闭环**：用户运行时核对当前probe/官方权重/源码快照/manifest/特征摘要与第2节记录；严格加载probe只允许weight(200,768)、bias(200)，固定epoch100/1900。任一身份或权限不符则停止，无随机初始化、替代权重或自动重训。
2. **TRAIN-only重放**：原图probe输出重放历史TRAIN logits；两视图logits按image_id、图像SHA及flip_mask配对；检查finite、T=2概率归一、翻转目标来自真实翻转CLS。原图100%不能冒充翻转覆盖率。不给技术检查读取VAL/TEST的权限。
3. **初始化及冻结**：两个学生严格相同StageA1 state和零adapter；原生logits重放；完整参数scope、BN buffers、teacher/probe state前后不变。允许训练的adapter不能被FC的no_grad意外切断。
4. **数学与梯度**：KL零差异、方向、类别求和/视图平均、T²缩放及解析logit梯度；KD可达head、p、contexts与adapter；Top-3合法掩码、empty set、detached W/rival、正负context相反梯度及K=1原损失一致性。分项探针不累积`.grad`，不产生optimizer更新、不重置正式模型状态。
5. **权限不变性**：TRAIN-U概念GT保持NaN；对U污染的loss/梯度不变性沿用既有检查；三名L构造属性与旧M逐项一致。只允许新教师输出任务概率/原始logits，不增加概念目标。
6. **训练前冻结登记**：记录本报告最终批准的基础KL教师、两视图KD归一化、T2/系数1.0/Top-3系数0.1、源码摘要、学生/教师摘要、旧B/M预测身份及1500步receipt合同。技术检查失败保留FAIL记录并停止；不得生成虚假的TECHNICAL_PASS或绕过Guard。

## 10. 最终预审结论

- **源码及历史记录支持**：存在真实、固定最后一轮、合法TRAIN任务标签训练的87.8965% DINO-only教师；其来源足以进入下一步用户侧身份及数值认证，附重复图片与预训练来源限制。
- **数学上可实现**：固定T²KL可通过原生112组context/3584维表示传递，Top-3梯度逻辑可保持不变；增加教师监督不增加学生推理成员数量。
- **尚未解决**：本次“冻结C0教师KL”与历史StageA1教师身份矛盾。若不明确锁定，就无法声称主终点只衡量新增KD。
- **当前状态HOLD**：等待审核确认上述身份口径及第5节唯一KD定义后，才准备隔离实现与用户命令。本次仅新增本Markdown；未写训练代码、未运行任何检查/推理/训练，未访问TEST，未修改旧模型或结果。
