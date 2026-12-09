# C3T × DINOv2：冻结端点交互审计

审计日期：2026-11-14。范围：共同 StageA0、FT Seed0、固定 epoch20、原 VAL1198。只读取源码、运行时源码快照和已保存的 TRAIN/VAL 记录；没有执行程序、重新加载模型、访问 TEST 或修改既有实验。本文是技术审计材料，不是论文正文。

## 1. 裁决

**已有结果支持“DINO-Adapter 配置与 C3T 存在正向的描述性性能交互”；尚不能确定该交互由哪一条机制造成。**

- 【既有实验支持】无 DINO 时 C3T 为 −1 张净正确；有 DINO 时为 +28 张。Overall 增益之差为 **+2.4207pp**。Macro-F1 增益之差为 **+2.2912pp**。
- 【源码及记录确认】两边使用同一原始 Top-1 helper、合法 L600 属性、0.1 系数及共同 F0 基础目标。无 DINO 分支确实收到 Context 辅助梯度，不能把无收益解释为该分支没有梯度。
- 【源码及记录确认】DINO 设置多出可训练的 395,264 参数适配器；C3T 的梯度可以更新它。无 DINO 时这条路径不存在。因此因子应称为 **DINO-Adapter 配置**，不能将交互解释为在完全同容量、同可训练路径下“纯 DINO 信息”的独立因果效应。
- 【NOT IDENTIFIABLE】外部特征质量、额外可训练路径、动态 rival/mask、梯度尺度、Context 范数/方向各自贡献多少，四个最终端点和已有标量日志不能分离。

静态协议审查结论：**支持配置层面的 2×2 对比；逐批跨四端点、逐图全量连接仍需由用户运行附带的保存文件分析脚本确认。** 不将未运行的核对写成 PASS。不追加训练或方案搜索。

## 2. 四个端点的身份

以下 SHA256 均抄自现有认证/评价记录；本助手没有重新读取或计算 checkpoint 字节哈希。

| 本文代号 | 实际 epoch20 checkpoint | 记录中的 SHA256 |
|---|---|---|
| F0 / ND_A | `c3t_no_dino/runs/stagea0_ft0/A/model_epoch20.pt` | `f0e19203c4a1a5b12b0e0fd153a8a7a39689b8777b731dda03ce6617b4d4fbe3` |
| ND_C | `c3t_no_dino/runs/stagea0_ft0/C/model_epoch20.pt` | `6b335b7264c68f46477312440206139f7c19cfa1fb454d81d0bc07ade7c8b2f0` |
| DI_B | `dino_sscbe/runs/seed0/B/model_epoch20.pt` | `39600ff064b927fce36dfdbac6cdbd7327794b8c584d8d31c50a072fa2062eb7` |
| DI_D | `c3t/runs/seed0/D/model_epoch20.pt` | `c5bb2f07f7671db8d0e3be875a19f7ff9b2efa05b6ff22b4cec52ad335e535b7` |

F0 历史文件是 `concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt`，SHA 为 `95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5`。本轮采用重新配对训练的 ND_A；`A/HISTORICAL_F0_REPLAY.json:2–11` 记录 **PASS_EXACT_STATE_REPLAY**：全部450个状态张量一致、状态 SHA 同为 `211472ff9df872e840dec181daff81a1bbf32a255f1ce4ee65cb907be1e79a8d`。文件 SHA 不同来自实验元数据，不是用历史 F0 继续训练。

共同初始化为 `clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`，SHA：

`84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`

共同原生初始状态 SHA 为 `219612b598b33f877279b1b53a646250fbe47403498b37b2ede42f293ead2556`。证据：ND_A/C 的 `NO_DINO_COMPLETE.json:5–17`，ND_C 的 `initialization_and_scope.json:2–6`，DI_B/DI_D 的 `training_audit.json:3–22`，以及 `c3t/runs/seed0/evaluation/audit.json:4–25`。DI_B/DI_D 的零适配器初始重放均记录原生 logit 最大误差0、128个 TRAIN 视图 top1 一致（各自 `zero_adapter_C0_replay.json:2–7`）。

这四组都是 **同一 StageA0、同一 FT0**；不是四个独立初始化，也不足以估计交互的跨训练种子方差。

## 3. 实际协议核对

| 项目 | 核对结果与源码/运行记录 |
|---|---|
| TRAIN 与任务标签 | 三个运行目录的 TRAIN manifest 记录 SHA 均为 `aa54d65d439f709efdc719b591fbd2eec4ba0205e54596871156c5cc1f5e06bd`；4796张、200类，任务标签全量可用。见各 `TRAIN_identity.json` / `train_identity.json:2–9`。 |
| L600 权限 | 相同原始授权名单，每类3张，U4196的概念 targets 为 NaN。`concept_consistent_reweight/data.py::load_train:87–125`、`provenance_membership:46–64`；DI_D `train.py:147–148`。只从 L 提取概念值。 |
| 112维语义与属性 | ND_C 与 DI_D 的 `TRAIN_ONLY_PREFLIGHT.json` 记录 legal-L targets SHA 同为 `4416d7d546993c4fd5d7d16c206aa81b7d0ad110b3094ee50eb682b68e24802d`，属性 NPZ SHA 同为 `f4cc0eed2b8c8380f7fdc5a843a19b5762c56f0fa49a39f9b243d5d9ff542d82`。 |
| 概念顺序文件差异 | ND 的 `concept_order.json` SHA 为 `faf20a43…`，DINO 为 `cc958839…`。ND省略部分来源字段及 redundant zero-based index，不能按整个JSON字节认定顺序冲突或认定相同。两者声明同一 `SELECTED_CONCEPTS`、不重排；附带脚本按全部112个 `(native_slot, raw_attribute_id_one_based, name)` 核对。属性值与共同 helper 的记录相同提供进一步支持。 |
| 视图 | 主视图 CenterCrop299；次视图同一裁剪、p=0.5水平翻转；Normalize mean=.5/std=2。`data.py::make_views:134–142`、`TrainViews:169–179`。没有新颜色/随机裁剪增强。 |
| 随机流 | 全部 FT0；相同 view_seed 公式与历史 F0 schedule。ND 的 `method.py::CheckedLoader:59–75` 检查历史样本/视图 seed 并保存两视图像素 SHA；`run.py:177–182` 要求 A/C 的1500行完全相同。DI_D `train.py:99–103,123–144` 及后续 matched_fields 比较，逐批绑定已有 B 的像素、特征、seed/RNG。跨配置全1500行连接交给离线脚本，不能只用首批推定全程。 |
| Optimizer | 同一 native/head Adam，lr=1e-5/1e-4，betas=(.9,.999)，eps=1e-8，wd=0，无scheduler/AMP/clipping；DINO适配器另外 lr=1e-4。ND历史 runner `run.py::train_arm:83–97`；`dino_sscbe/train.py:69–87`；两份 resolved protocol。 |
| 预算 | 每组20轮、75步/轮、1500更新；batch64、末批60、drop_last=False；95,920次物理图片曝光、191,840视图、12,000次主视图合法 L BCE曝光。ND_C `training_audit.json:4–11,219–228`；DI_B/DI_D `training_audit.json:5–18`。C3T不增加优化步。 |
| 基础损失 | 四组调用 `concept_consistent_reweight/native.py::base_objective:97–124`；CE为两个视图均值，KL为同视图冻结C0教师、T=1、权重.05；概念BCE只在主视图L、权重.1、无额外pos/sample weighting。所有 raw CE weights=1。ND `method.py:104–135` 仅添加 `.1*extra`；DI_D `train.py:169–191` 同样添加。 |
| 冻结范围 | 原ResNet34及其FC、BN、unused spatial模块冻结并eval。ND trainable=7,892,233；DI_B/DI_D=8,287,497，差395,264为适配器。native scope SHA相同 `874ae0ca…`；DINO全scope同 `57daf8c0…`。见四组初始化/训练审计及 `native.py::configure_student:42–59`、`dino_sscbe/method.py::assert_frozen:291–299`。 |
| 末轮评价 | ND `evaluate.py:29–50` 严格核对 epoch20/1500/初始身份，strict加载，冻结推理，19批原生路径重放误差0。DI_D评价审计记录strict、相同3584分类路径、GT不进入推理；`unchanged_B_replay.json` 记录B未重训且top1全部一致。 |

历史 helper 的运行时 SHA 在两份 RUN 中均为 `dc2196159e2432f9445b0496e297f1ffe0c16debe5deaebcbccb5c79cf932d4a`。本次还阅读了三处运行时快照的关键段：

- `c3t_no_dino/runs/stagea0_ft0/source_snapshot/c3t_no_dino/method.py:104–135`；
- `c3t/runs/seed0/source_snapshot/c3t/method.py:199–236`；
- `dino_sscbe/runs/seed0/source_snapshot/dino_sscbe/method.py:244–282`。

附带脚本核对这些关键快照与其 RUN 中的历史哈希；不导入这些代码。当前磁盘 checkpoint 字节身份是 **NOT REHASHED IN THIS AUDIT**；现有评价记录的严格加载/哈希认证与本次重算必须区分。

## 4. 性能交互：能算什么，不能推断什么

所有指标为百分数；Concept 指标仅为原 **class-level proxy** 一致率。

| 配置 | 正确张数/1198 | Overall | Macro-F1 | Balanced | ClassLevel Concept Acc |
|---|---:|---:|---:|---:|---:|
| F0 / ND_A | 886 | 73.9566 | 72.9061 | 74.8496 | 92.4398 |
| ND_C | 885 | 73.8731 | 72.6768 | 74.5962 | 92.1432 |
| DI_B | 905 | 75.5426 | 74.6472 | 76.4413 | 92.8482 |
| DI_D | 933 | 77.8798 | 76.7091 | 78.3655 | 92.8467 |

数值直接来自 `c3t_no_dino/runs/stagea0_ft0/evaluation/VAL_metrics.csv:2–4` 和 `c3t/runs/seed0/evaluation/metrics.csv:2–4`；不是新推理。四组 Worst 均为0。

令 Y(d,c) 表示该固定运行的 VAL 指标，d表示DINO-Adapter配置，c表示是否C3T。

\[
\Delta_0=Y(0,1)-Y(0,0),\quad
\Delta_1=Y(1,1)-Y(1,0),\quad I=\Delta_1-\Delta_0.
\]

| 指标 | 无DINO的C3T差值 Δ0 | 有DINO的C3T差值 Δ1 | 差值之差 I |
|---|---:|---:|---:|
| Overall，pp | −0.08347245 | +2.33722871 | **+2.42070117** |
| Macro-F1，pp | −0.22931388 | +2.06191767 | **+2.29123156** |
| Balanced，pp | −0.25337302 | +1.92422439 | **+2.17759740** |

Overall 的精确计数表达为 `100*((933−905)−(885−886))/1198 = 100*29/1198`。这不是在四舍五入的73.9566等数值上直接相减。对于每张图，可定义 `h_i=(correct_DI_D−correct_DI_B)−(correct_ND_C−correct_ND_A)`，均值对应上述Overall交互；Macro-F1不能解释成逐图独立贡献的均值。

【限制】这是一个FT种子的指标尺度相关描述；不报告跨种子交互显著性或独立StageA交互。两种基线的正确/错误集合不同，不能把“多纠正45张”直接当作同一机会集合上的修复概率差异。离线脚本会按四组基础正确性分层输出转换表，但不据此筛选或调整方法。

## 5. 配对分类错误：已有事实

| C3T比较 | 纠错 | 新增错误 | 净变化 | 均正确 | 均错误 |
|---|---:|---:|---:|---:|---:|
| ND_C − ND_A | 5 | 6 | −1 | 880 | 307 |
| DI_D − DI_B | 50 | 22 | +28 | 883 | 243 |

来源：ND `evaluation/VAL_paired_deltas.csv:2`；DI `evaluation/paired_deltas.csv:2`。

已人工核读 ND全部11个正确性改变对应行，并在DI保存的配对表查同一ID：

| image_id | 真实class_id（0-based） | 无DINO：旧预测→C3T | 有DINO：旧预测→C3T |
|---|---:|---|---|
| 8957 | 152 | 154→152，纠错 | 154→152，纠错 |
| 1595 | 28 | 8→28，纠错 | 8→28，纠错 |
| 7567 | 129 | 118→129，纠错 | 129→129，均正确 |
| 9937 | 168 | 156→168，纠错 | 168→168，均正确 |
| 6649 | 113 | 137→113，纠错 | 165→113，纠错 |
| 3794 | 65 | 65→58，新错 | 58→58，均错误 |
| 9857 | 167 | 167→166，新错 | 167→167，均正确 |
| 666 | 12 | 12→11，新错 | 11→11，均错误 |
| 3306 | 56 | 56→20，新错 | 56→20，新错 |
| 4541 | 77 | 77→30，新错 | 30→77，纠错 |
| 5172 | 88 | 88→49，新错 | 88→88，均正确 |

原行位于两份配对文件的87、159、423、492、572、580、646、993、1067、1112、1176行。共同纠错有8957/1595/6649；共同新增错误有3306；4541的改变方向相反。这说明作用并非在同一批错误上统一放大。

类别层面可核读的例子：class152无DINO净+1，而DINO既纠正8957又改错8955，净0；class77无DINO净−1，而DINO纠正4541及4550，净+2。不能据这两个例子声称所有类别一致。完整200类的正/负/零差值交叉表、每类F1与所有1198图的交互分布尚未在本次静态审查中批量计算，标记 **NOT AVAILABLE UNTIL OWNER OFFLINE RUN**。

原始完整逐图材料均已保存：ND `VAL_image_predictions.csv` / `VAL_paired_image_changes.csv`；DI `VAL_image_predictions.csv` / `paired_image_changes.csv`。脚本以image_id连接，并核对真实class、物理路径、预测与正确性；不以行号盲配。

## 6. 同一C3T公式与不同可训练路径

设 `Δe=e_positive−e_negative`，`w=stopgrad(W_y−W_r)`，r是主视图native logits中最高非真实类的detached argmax。

\[
q_{ik}=w_{ik}^{\mathsf T}\Delta e_{ik},\quad
\mathcal E_{ik}=L_i\land\operatorname{valid}(c_{ik})\land
\operatorname{reliable}(\pi_{yk},\pi_{rk})\land(\pi_{yk}\ne\pi_{rk})\land(c_{ik}=\pi_{yk}),
\]
\[
t_{ik}=\pi_{yk}-\pi_{rk}\in\{-1,+1\},\qquad
L_{C3T}=|\mathcal E|^{-1}\sum_{\mathcal E}\operatorname{softplus}(-tq).
\]

只在每批合法有效槽上取全局均值；空集返回连接Contexts的零损失。同一 `.1` 系数不代表两条训练轨迹的有效槽分母或辅助梯度始终相同。源码：`c3t/method.py::attributes:133–196`、`direction:199–217`、`extra_loss:220–236`；ND `method.py::original_extra:47–49`直接调用该helper。

固定Contexts及r时，native margin对独立概率坐标的偏导为q。令 `a=−t*sigmoid(−tq)/|E|`，则在有效位置：

\[
\partial L/\partial e^+=aw,\quad \partial L/\partial e^-=-aw.
\]

因此辅助损失直接监督正负差异；没有直接到p、概率生成器或分类头参数的路径。它仍可经Contexts生成器改变后续p；分类头和概率生成器照常由基础损失训练。不能把“辅助p梯度为0”解释为整个训练没有更新概率。

\[
q=\|\Delta e\|\,\|w\|\cos\theta.
\]

q增长既可能来自差异范数，也可能来自方向、头参数在基础损失下的变化及动态rival；它本身不验证概念忠实性。m=(e⁺+e⁻)/2的直接输出梯度相消，也不保证共享上游参数更新后m不变。

原生路径分别为：

- ND：冻结ResNet34（含FC）→1000→112×64 Contexts→p及正负32维Contexts→112×32 z→3584→200类。
- DI：冻结ResNet池化512 + 可训练 `Linear(LayerNorm(DINO_CLS768))` →冻结FC1000→同一原生链。FC权重冻结，但其运算保留对融合输入的梯度。

源码：`concept_consistent_reweight/native.py::native_forward:62–83`；`dino_sscbe/method.py::make_student:244–288`。没有spatial替代路径、DINO类别logit融合或概念后捷径。

【既有实验支持】ND `TECHNICAL_PASS.json:35–63`、首个active route和20个梯度探针均表明Context辅助梯度有效。DI同样记录Context和适配器梯度。**“无DINO失败源于C3T断梯度”与现有记录相反。**

## 7. 监督、q、范数和梯度：可比的已记录数值

为避免将DINO全轮均值与ND稀疏探针混比，下表只取 **同一epoch第一批、跨配置相同图片/视图** 的已保存值。Ep20的rival与mask由各自模型决定，不要求相同。Ep1与Ep20本身是不同图片批次；纵向数值不能当成固定同一批图、固定mask的逐样本变化。

| 测量 | Ep1，两边 | Ep20，ND_C | Ep20，DI_D |
|---|---:|---:|---:|
| 合法L图片 | 13 | 7 | 7 |
| 有效槽数 | 204 | 97 | 90 |
| t=+1 / t=−1 | 99 / 105 | 53 / 44 | 48 / 42 |
| q均值 | −0.003983 | −0.005273 | −0.018327 |
| mean abs(q) | 0.239867 | 0.544296 | 0.699659 |
| mean(tq) | 0.189751 | 0.522854 | 0.678504 |
| tq>0比例 | 0.794118 | 0.948454 | 0.966667 |
| mean signed cosine | 0.177575 | 0.343709 | 0.349033 |
| 全概念mean ||e⁺−e⁻|| | 7.649468 | 8.767363 | 11.097688 |
| 有效槽mean ||e⁺−e⁻|| | 7.700826 | 9.774377 | 13.048043 |
| Context基础梯度范数 | 0.186484 | 0.010068 | 0.034500 |
| .1×Context辅助梯度范数 | 0.023139 | 0.031889 | 0.038866 |
| 上两者比值 | 0.124078 | 3.167285 | 1.126541 |

来源：ND `C/AUXILIARY_GRADIENT_AUDIT.json:9–75,1390–1456`；DI `D/auxiliary_gradient_magnitudes.json:9–35,959–985` 与 `D/batch_receipts.csv:2,1427`。差异范数为 `||e⁺−e⁻||`，不是半差异 `||d||`；后者恰为一半。

DI首批适配器Linear辅助梯度（已乘.1）为0.012840；Ep20首批为0.019218，辅助/基础比0.373488，LayerNorm对应0.000407849和0.540282。ND文件中的adapter零值只是helper占位，实际没有此模块，不能当作“同模块梯度被抑制”的对照。

【可得结论】两边后期首批记录的tq/对齐比例都高于初始首批；ND全轮记录的辅助损失也下降（`C/epoch_curves.csv:2,21`，图片加权均值0.599177→0.475770）。这说明无DINO时并非完全不能优化目标；但动态样本/rival/mask下的均值下降不能证明固定槽位全部改善。Ep20跨设置匹配首批中，DI的tq和差异范数较大，而方向余弦差异相对较小。这与尺度/可训练融合路径参与变化相容，**不能定量归因**。Ep20 ND的辅助/基础Context梯度比反而更高，不能说“无DINO完全没有足够辅助信号”。比值也不是损失冲突角度、Adam真实更新贡献或累计训练影响。

另有DI的固定末轮VAL范数记录：`evaluation/VAL_context_direction_norm_summary.csv:3,7` 在固定B rival口径下，B/D的mean差异范数为7.609720/10.652395，mean signed cosine为0.190545/0.284123；这只是已保存的评价后诊断。ND_A没有对应完整Contexts/q日志，故不能构造“C3T引起的范数变化”的完整2×2差值之差，也不能用ND_C与DI_D的末期差代替它。该跨配置范数机制交互为 **NOT AVAILABLE / NOT IDENTIFIABLE**。

完整监督属性计划两边均记录22,400个可靠class-concept、39,800对类别都有相反槽、600合法贡献图片；三张一致来自类级代理属性，不是三个独立图片级证据。DI_D全程记录195,351次有效槽曝光、1500个active批。ND保存了1500批槽数与正负方向，但没有同粒度的逐图×概念/rival曝光矩阵。ND全程总量与两边20个探针的统一汇总等待离线脚本，不能用epoch_curves中的图片加权平均槽数冒充总槽数。

DI另有 `TRAIN_actual_class_supervision.csv`、`TRAIN_actual_concept_supervision.csv`、`TRAIN_actual_pair_supervision.csv`；ND没有对应完整动态明细。因此**两边每类/每概念/每竞争对的训练覆盖差异为 NOT AVAILABLE**，无法从最终VAL预测反推。ND的q与Context诊断只在每轮首批保存；不能和DI的1500批分布比较后宣称全TRAIN方向差异。两边均未保存逐样本梯度向量，实际梯度余弦/冲突及其对VAL纠错的中介作用为 **NOT IDENTIFIABLE**。

## 8. 解释分层与未识别的问题

| 主张 | 审计结论 |
|---|---|
| 这四个FT0端点呈现正交互 | 【既有实验支持】在本指标尺度、原VAL上成立；完整离线ID/收据复核待用户执行。 |
| 无DINO分支没有合法监督/梯度 | 【与证据相反】同属性计划，首批204槽、Context辅助梯度非零，末期tq也增加。 |
| C3T可联合调整对DINO特征的融合及Contexts | 【源码及梯度记录确认】辅助梯度确实进入适配器与Context生成器；这只是存在的优化路径。 |
| 强外部特征使该方向监督更容易转化为泛化 | 【合理解释】DI_B基线较强、DI_D纠错更多且存在可训练融合路径；目前不能把这条叙述升级为已验证的中介机制。 |
| 主要是方向改善 / 主要是范数扩大 | 【NOT IDENTIFIABLE】本2×2中两者及模型轨迹共同变化；已有单设置范数审计不能代替跨DINO的因子隔离。 |
| 只是多了参数，或只是DINO新视觉信息 | 【NOT IDENTIFIABLE】本四组没有将资源、容量与辅助可达模块拆开。 |
| C3T依赖DINO、无DINO普遍无效 | 【证据不足】仅一个无DINO FT0；不能将−1张推广为所有种子/模型的必要条件定理。 |
| 原生概念准确率说明图片级概念忠实性 | 【不支持】全是class-level proxy；DI_D任务收益并未伴随相对DI_B概念准确率增加。 |

固有限制：训练/验证ID不重复，但已知 TRAIN3340 / VAL3310 字节内容重复，class57。两边保存的1197敏感性结果分别仍是负/正方向（见各 `VAL1197_duplicate_sensitivity.csv`）。原1198继续作为预定主口径，不据此换样本或选择模型。VAL已被多轮研发观察，不应称为独立盲测。本次没有读取任何TEST数据、预测或结果文件。

## 9. 唯一必要的离线整理入口（由用户执行）

新增 `c3t_dino_interaction/analyze_saved.py`，仅使用Python标准库，读取明确列出的既有CSV/JSON和关键源码快照字节；不导入项目训练模块、torch或numpy，不读图片、原始划分/概念GT、特征缓存、模型权重及TEST。不产生新推理或梯度。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B c3t_dino_interaction/analyze_saved.py
```

默认新结果目录：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_dino_interaction/results/seed0_saved_only/`。已有目录则停止，不覆盖。需要重做文件整理时使用同一命令附加 `--output c3t_dino_interaction/results/seed0_saved_only_repeat1`，不改变分析规则。

输出：`OFFLINE_SUMMARY.md`、`identity_and_protocol.json`、`input_sha256.json`、`endpoint_metrics.csv`、`paired_effects.csv`、`interaction_metrics.csv`、`image_interactions.csv`、`changed_images.csv`、`class_interactions.csv`、`class_sign_consistency.csv`、`transition_cross_counts.csv`、`train_coverage_by_epoch.csv`、`matched_train_probes.csv`、`auxiliary_gradient_groups.csv`、`availability.json`。

脚本检查四组ID/真实类别/保存的物理路径、两组原配对表及指标、跨配置1500批图像/增强收据、L名单/语义顺序/属性表及关键源码快照。出现不一致即停止，不自行配平。JSON中会明确：checkpoint哈希来自既有记录而非本次重新hash、概念指标只抄已算值、ND缺失动态细分覆盖、未保存梯度角度不能恢复。

**交付状态：静态报告及离线程序已编写，程序未执行、未做自动自检；当前报告中的数据只来自上述已存在记录和人工算术。** 运行生成的全量整理结果用于核实这次冻结比较，不用于选择超参数、样本或新方法。
