# C3T-KD 非对称联合梯度投影：实现审计

日期：2026-11-14。目录：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_kd_gradient_projection/`。

**裁决：PASS_STATIC_WITH_OWNER_NUMERICAL_GATES_PENDING。代码和四阶段入口已准备；尚无本方案的数值 PASS、训练或性能结果。正式训练必须等待两个初始化的技术检查均真实通过。**

本实现只对应已批准的 [C3T_KD_GRADIENT_CONFLICT_PREFLIGHT.md](C3T_KD_GRADIENT_CONFLICT_PREFLIGHT.md) 第3节联合投影及第6节验收合同。不新增损失、模型参数、推理分支或备选优化方案。没有修改原 B/C3T、KD、StageA、DINO、历史配置、RUN、checkpoint 或结果。

本轮只进行了源码/已有文本记录阅读、编写新文件和人工静态核对；没有执行 shell、Python、下载、数据统计、检查脚本、模型加载、训练、推理或评价。本文 PASS 只表示静态实现对照通过，不是运行通过。

## 1. 新增交付及复用边界

| 新文件 | 责任 |
|---|---|
| [protocol.json](c3t_kd_gradient_projection/protocol.json) | 唯一固定协议、两个初始化/原对照SHA、固定数值检查容差 |
| [common.py](c3t_kd_gradient_projection/common.py) | 新目录登记、历史源文件/快照验证、原输入认证复用、固定数据/教师/对照身份及运行门槛 |
| [method.py](c3t_kd_gradient_projection/method.py) | 只读VJP、固定S、唯一投影、梯度修正、分组统计及实际Adam位移 |
| [check.py](c3t_kd_gradient_projection/check.py) | 完整代数、原生TRAIN、权限、无冲突严格等价和Adam临时副本检查 |
| [train.py](c3t_kd_gradient_projection/train.py) | 每初始化一个新端点，1500次原Adam更新，逐batch历史输入配对和投影审计 |
| [evaluate.py](c3t_kd_gradient_projection/evaluate.py) | 两初始化都完成后固定末轮VAL；复用冻结KD对照预测，1198/1197及逐图/逐类指标 |
| [run.py](c3t_kd_gradient_projection/run.py) | `preflight/check/train/evaluate`，仅StageA seed0/1，FT0，无可搜索超参数 |
| [README_RUN_BY_OWNER.md](c3t_kd_gradient_projection/README_RUN_BY_OWNER.md) | 全部本机单行命令、依赖、输出和回传文件清单 |

学生没有重新实现。StageA0 使用 `c3t_kd_cross_initialization.common.make_student`；StageA1 使用 `c3t_stagea1.common.make_student1`。两者最终复用 `dino_sscbe.method.make_student` 的成功B架构。前向/基础损失/KD/Top-3使用同一个 `c3t_strong_teacher_kd.method.forward("C3T_KD", ...)`；原Adam直接由 `c3t_stagea1_top3.common.scope_and_optimizer` 创建。

原输入认证函数在**新目录**的 `inherited_input_certification/` 下重新生成/核对TRAIN身份材料；不是初始化、覆盖或重跑历史run。其内部旧协议名只表明输入认证来源。新方案有独立的顶层RUN、PREFLIGHT和TECHNICAL_PASS；旧PASS不能替代新PASS。

## 2. 原损失和计算图：静态PASS

原前向保持：冻结ResNet34 pool512 + trainable LN768/Linear768→512的DINO CLS残差 → 冻结原FC512→1000 → 112个64维contexts → 原生p、正负32维contexts → native z[112,32] → flatten3584 → 原c2y200类。冻结FC对输入的反向连接保留。

源码依据：`dino_sscbe/method.py::make_student` L244–288、`assert_frozen` L291–299；新 `common.py::make_student` 仅选用已有严格加载factory。技术检查和最终推理都重建并核对 `c2y(z.flatten(1)) == logits`。没有DINO-logit分类旁路、spatial预测替代或随机training intervention。

原总损失不变：

\[
L=L_0+L_K+0.1L_C,
\quad L_0=\tfrac12(CE_a+CE_b)+0.05KL_{\text{init},T=1}+0.1BCE_{\text{primary},L600}.
\]

外部KD：T=2，T²缩放，两个实际视图的全200类KL均值，系数1.0。原Top-3 C3T：学生主视图Top-3非真类、detached rival/head、原合法三元组mask及全批均值，系数0.1。没有把Top-1潜在诊断项重复加入损失。

来源：`c3t_strong_teacher_kd/method.py::forward` L6–21；`rced/method.py::kd_loss` L301–304；`c3t_stagea1_top3/common.py::forward` L208–215；`multi_competitor_c3t/objective.py::evidence/reduce_terms` L22–89；`concept_consistent_reweight/native.py::base_objective` L97–124。

新 `method.py::capture` 分别计算 `∇base`、`∇KD`、`∇(0.1*C3T)` 的只读VJP。训练仍执行一次原 `values["loss"].backward()`；没有通过逐项重求和重构原总梯度。

## 3. S、投影公式及精度：静态PASS

S固定为：`core.concept_context_generators.*`、`adapter.1.*`、`adapter.0.*`。保留三个结构参数组，包括初始化时梯度为零的adapter LayerNorm。顺序沿用原trainable named参数登记，不按观察到的梯度符号增删参数。

令 `k=∇KD`、`c=∇(0.1*C3T)`，d=`<k_S,c_S>`。仅在d<0且`||c_S||>0`时：

\[
\Delta=-\frac{d}{\|c_S\|^2}c_S,\qquad k'_S=k_S+\Delta,
\quad g'_S=g_{\mathrm{ordinary},S}+\Delta.
\]

S外 `g'=g_ordinary`。代码使用等价的单位方向计算 `(-d/||c||)*(c/||c||)`，标量和乘积float64累计，修正转换回原梯度dtype再加到原`.grad`。**不是逐模块、逐层、逐坐标投影**。

实现依据：`method.py::SHARED_PREFIXES/groups/projection/apply_projection/assert_applied`。

- d≥0或c=0：返回全None修正，直接不执行任何`.grad`写操作；保留原梯度对象、浮点求和顺序及None语义。
- c=0精确分支，无分母epsilon、激活阈值、梯度裁剪或自适应缩放。极小非零c采用等价稳定计算，不直接构造很大的`1/||c||²`。
- head/probability的C3T VJP必须None；S内结构参数的KD/C3T依赖必须存在。不能将无梯度模块计为贡献。
- 每步检查联合投影正交残差、KD范数不增、Pythagorean范数恒等式和S外梯度不变。`assert_group_additivity`检查Context+Linear+LN的真实内积等于联合内积，分组只是记录维度。

固定数值合同：float64代数比较atol/rtol=1e-12；原生重放使用既有1e-6/1e-5（p/logits等价沿用原协议自身容差）；投影残差界为 `64*eps(dtype)*max(||k||,||k'||)*||c||`，范数恒等式使用对应 `64*eps(dtype)*||k||²` 界。两个float32向量运算后以float64累计的保守舍入检查，与d<0分支严格分离，不依据VAL或失败后观察调整。

这些是代码内固定的验收界，**尚未运行验证**。不通过必须保留FAIL并停止，不自动添加epsilon、放宽容差或更换batch。

## 4. Adam与梯度路径：静态PASS，数值待检

原Adam组直接复用，native lr=1e-5、head lr=1e-4、adapter lr=1e-4；betas=(0.9,0.999)、eps=1e-8、weight_decay=0；无scheduler/AMP/clipping。依据 `c3t_stagea1_top3/common.py::scope_and_optimizer` L188–205、`dino_sscbe/protocol.json` L20–40、L51–54、L85。

日志中的loss仍是原标量目标，不存在另一个“投影后loss”。该非对称梯度更新一般不必是某个新标量损失的梯度，不能用一个虚构的标量值替代真实更新诊断。

`train.py::execute` 的唯一更新差异为：只读分损失VJP → 原总损失backward → 仅S施加Δ → 原Adam.step。没有对Adam后的位移投影，没有更改moment/state、学习率或step计数。每个trainable参数的Adam step最终都必须是1500；同时检查梯度、参数和Adam state有限。

解析上 `<k',c>=0`，KD梯度范数减少；不会保证基础损失与C3T一致，也不会保证分模块各自正交。投影沿c的正比例缩放不变，因此0.1系数不限制冲突时的保护优先级。它改变有效KD强度，不能只称方向变化。

Adam有历史动量、不同组学习率和逐坐标预条件；欧氏正交不保证实际更新改善C3T，更不保证VAL提高。代码逐batch保存真实 `Δθ·c`、其负值和方向余弦，符号含义写入README；没有把它们作为改变优化器的反馈规则。

## 5. 初始化、教师、随机流和数据：静态PASS

| 项目 | 实现约束/依据 |
|---|---|
| StageA0初始化及基础KL教师 | 同一认证StageA0 epoch100，SHA `84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c` |
| StageA1初始化及基础KL教师 | 同一独立StageA1 epoch100，SHA `c5328b6edef10b7dadfcdab0051dc0a6e03d70e8eab10b4a99e08ce072c3f626` |
| 外部probe | 原DINOv2 ViT-B/14+Linear768→200，epoch100，SHA `728ab0caadaa62d953a9ed3bbb026f2b19fc3df64fd85a4a82dd212e5bf538d9` |
| 原/翻转教师目标 | 复用已认证TRAIN双视图缓存，SHA `f8b8da6f610b99e78126096999d4f3488d03c855254aab0d09d902e6b32bf55f`；不重新生成/选择 |
| 原任务/概念权限 | TRAIN4796全部任务标签；只有原认证L600、每类3张、原112概念顺序；U目标为NaN；原class-level代理属性 |
| 图像与特征 | 原CenterCrop299主视图、原同裁剪随机水平翻转次视图；DINO CLS与教师logits均按实际flip匹配 |
| 随机流 | 两初始化各FT0；每步对照各自历史C3T-KD的样本、view seed、像素、flip、DINO features、teacher logits和前后RNG哈希 |
| 参数和预算 | 8,287,497个可训练参数；新增0；每模型20epoch/75步/1500更新；不重训历史对照 |

核对位置：新 `common.py::prepare/register/match_batch/make_student`、`train.py::execute`；原 `c3t_stagea1/common.py::train_inputs/make_student1`，`c3t_strong_teacher_kd/teacher.py::metadata/load_targets/frozen_probe`。

每个新端点开始时，严格比对历史初始core/adapter完整state哈希、parameter scope及空Adam状态；临时检查模型不保存、不续训。外部probe仅技术检查时构造，原函数用CPU/CUDA fork及Python/NumPy恢复隔离RNG；正式训练只读已认证logits，不构造教师probe/编码器。

新 `common.py::register` 现场校验两历史RUN、当前源码和历史快照一致；独立保存新源码快照和配置。历史RUN/源码哈希不被重写。原StageA1 training_audit未直接包含基础KL教师SHA，本实现显式读取其已有 `initialization_and_scope.json` 中的实际字段，不假设不存在的字段，也不伪造身份。

## 6. 第6节技术检查合同覆盖

以下全部为**已编写、待所有者执行**，不是已得到PASS。

| 必要检查 | 实现位置 | 实际验收内容 |
|---|---|---|
| 历史公式和资源 | `common.py::prepare/register`；`check.py::execute` | 历史source/snapshot、模型和教师/双视图/权限身份链；第一批原损失和原梯度范数重放 |
| Top-3与KD原代数 | `check.py::algebra` | 复用旧KD/Top-3解析、K1等价、mask、重复不变性、空集和稳定性检查，不复制旧PASS |
| 投影代数 | `check.py::algebra`；`method.py::assert_projection` | 负/正/正交/零C3T/零KD/极小非零C3T/NaN；联合解析修正、范数和正交关系 |
| S外不变/严格no-op | `method.py::assert_applied`；`check.py::native_noop_adam` | 无冲突/零方向时原FP32梯度对象不替换、值严格相等；非空moment下相同Adam state和更新 |
| 实际参数组内积 | `check.py::execute`；`method.py::statistics/assert_group_additivity` | Context、Linear、LN、adapter合计、S、head、probability、全参数真实dot/cos/norm；分组和联合相加一致 |
| 真实模型Adam一步 | `check.py::shadow_optimizer/execute` | 临时真实模型的原backward+Δ，与相同Adam对直接指定梯度的副本逐参数、逐state严格比较 |
| 初始化等价和原生路径 | `check.py::execute` | C0同视图p/z/logits、完整初态、native c2y重建及旧forward一致 |
| KD梯度与视图 | `check.py::execute` | T² KL解析logit梯度、双视图均值、原图/flip缓存及真实冻结probe输出对应 |
| C3T梯度路径 | 原 `gradient_audit/route_gate` + 新 `capture` | detached head/rival、Context解析梯度、primary-L-only；head/probability/p/z/logits无直接辅助梯度 |
| U污染/空集 | `check.py::check_permissions` | 原BCE对0/1/NaN U占位不变；原C3T继续拒绝未清洗U；检查副本按L权限清洗后全损失/VJP/投影不变；空L精确跳过 |
| 冻结与有限性 | `check.py::execute`；`assert_adam_finite` | 临时Adam后骨干/FC/BN/教师不变；原生梯度、参数/Adam state有限；最终VJP无.grad污染 |
| RNG隔离 | 原 `frozen_probe`；新check/train | 教师构造隔离；额外VJP、投影、记录和Adam不消耗原输入RNG；逐步receipt匹配 |
| 禁VAL/TEST | `common.py::guarded_entry`；四阶段门槛 | 复用原严格Guard/import boundary，未放开Popen或网络；未来VAL输出在TRAIN阶段同样不可读 |

真实原生检查固定使用原FT0 schedule的epoch1首64张，断言L/U同时存在；不依据冲突、损失、VAL或期望收益更换样本。真实C3T-KD轨迹已有18/20、17/20抽样负内积是先前证据；本检查须重放该首批联合冲突。各模块单独不必都负，不能据此改成分模块投影。

临时Adam操作如实分开登记：代数fixture、真实FP32 no-op副本、真实投影副本及其shadow均计数；`formal_optimizer_updates=0`只指正式端点尚未训练。所有副本不保存checkpoint，正式阶段重新从StageA开始。没有通过时不会生成顶层TECHNICAL_PASS；FAIL/锁及访问记录保留，禁止自动修复/重试。

## 7. 记录、评价与性能裁决

逐batch两个文件分工：

- `projected/batch_receipts.csv`：原样本/视图/像素/特征/教师/RNG配对、原损失、实际总梯度组范数和原Context/q/覆盖诊断。
- `projected/gradient_projection_batches.csv`：各组真实dot/cos/norm；原基础梯度；KD投影后量；联合投影触发、计划修正和实际总梯度变化；真实Adam位移、当步及累计冲突计数。正、负、零、不可定义分别保留。

`conflict_summary.json` 分母同时报告全部batch和两梯度均非零batch；初始化LN零梯度不记作有效冲突。这里全程统计是**新投影训练轨迹**，不是把原20个probe扩充为原训练全程统计。

`train.py::completed` 严格认证1500步末轮checkpoint和输入日志；拒绝部分训练自动恢复。两个技术检查都真实通过，才允许任一正式训练；两个正式端点都完成，才允许任一新VAL评价。这样不因先看到一个初始化的VAL而改变另一个训练。

评价只推理新模型，原B-KD/C3T-KD复用保存的native p/logits。先校验原评价完成记录、预测哈希、checkpoint、全部ID/标签/顺序/图片字节、200类顺序，重新从原数组精确复算原指标。StageA0历史没有自己的VAL_manifest副本，严格沿用其原来认证的StageA1 manifest桥接并核对审计链接，不创建假历史文件。

末轮输出Overall、Macro-F1、Balanced、Worst、class-level概念Accuracy/Macro-F1；新模型减原C3T-KD为主要比较，减原B-KD同步报告；逐图corrected/worsened/net、200类和112概念、1198主结果与1197重复敏感性完整保留。不读TEST，不用VAL选超参/epoch/初始化。

指标直接复用 `concept_consistent_reweight.evaluation::task_metrics/concept_metrics`：Balanced为200类召回均值、Worst为最小类别召回；概念Accuracy对全部有效112维类级代理标签统计，概念Macro-F1为112个概念各自正类F1的均值，阈值固定0.5。不能将其改称逐图概念忠实性或其他口径的二分类Macro-F1。

已知限制保留：TRAIN3340/VAL3310同内容；类级概念GT是代理；原项目历史访问过TEST；两个独立StageA各只有FT0，不能当成四FT seed或大规模统计复现。欧氏冲突变化、实际Adam位移、概念代理指标和VAL收益分别解释。

新增VJP、修正和位移快照增加训练计算与显存。没有增加图像曝光、optimizer更新、预训练资源或推理参数，但不能称墙钟时间完全相同。新成本和性能均尚未测量。技术PASS不等于性能PASS；失败/不稳定不得继续搜索权重、Top-K、投影范围或优化器。

## 8. 运行顺序和交付状态

完整可复制命令在 [README_RUN_BY_OWNER.md](c3t_kd_gradient_projection/README_RUN_BY_OWNER.md)：两次preflight → 两次check → 确认两个真实新PASS → 两次train → 两次固定VAL evaluate。

结果仅写入：

```text
c3t_kd_gradient_projection/runs/stagea0_ft0/
c3t_kd_gradient_projection/runs/stagea1_ft0/
```

**当前已完成：隔离实现、公式/梯度/权限/协议人工静态审查、本机命令和结果导出。当前未完成且未声称完成：任何程序执行、数值技术验证、正式训练、VAL评价或性能提升。**
