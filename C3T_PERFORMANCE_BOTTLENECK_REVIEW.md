# C3T性能瓶颈审查

日期：2026-11-13。阶段：冻结源码与既有TRAIN记录审查；没有训练、推理、模型加载、脚本执行、自动检查或TEST访问。

原项目根目录为/home/ubuntu/PycharmProjects/SSCBM-D-CGFS。证据运行前缀R为multi_competitor_c3t/runs/stagea0_ft0123/；下文summary/均展开为R/summary/，M/示例展开为R/finetune_seed0/M/；其他seed/轨迹按表中标记展开。数值来自已存CSV/JSON，首末轮表仅人工转录；没有执行新的统计程序。

**当前裁决：NO-GO——现有证据不足以预注册新的性能增强方法或正式训练。**
**本轮候选数：0。** 不提出“梯度冲突修复”损失，不搜索Top-K、系数、温度、类别或概念。原Top-1 C3T、M、S、B及全部结果保持冻结。

现有记录足以指出：Top-3改变了覆盖与原Top-1证据权重；“抵消率约0.29”不能证明严重反向梯度冲突。尚缺按统一口径整理的全TRAIN日志/样本覆盖与同状态归一化质量分布，因此仅新增一个**仅读已有TRAIN记录**的诊断脚本，供所有者执行后复核；它不加载模型，也不自动触发训练。

## 1. 已有结果只作背景，不用于选择诊断规则

| 冻结方法 | 四FT seed VAL Overall % | Macro-F1 % | 与原D的含义 |
| --- | --- | --- | --- |
| D：原Top-1 | 77.4207±0.7293 | 76.2276±0.9041 | 固定主方法 |
| M：Top-3 | 77.9633±0.6134 | 76.2687±0.7240 | Overall提高，Macro增益很小 |
| S：匹配单证据 | 77.5876±0.6115 | 76.1525±0.4234 | 覆盖/系数质量控制 |

原记录M−D：Overall+0.542571pp，Macro+0.041134pp；Macro仅2/4种子正向。M−S：+0.375626pp/+0.116157pp，均3/4正向，seed2反转。没有新统计检验。
来源：multi_competitor_c3t/runs/stagea0_ft0123/summary/SUMMARY.md:24–73，group_mean_sample_std.csv、paired_mean_sample_std.csv。

四种子全部共享StageA0，Seed0参加过开发；不是独立StageA。这里仅引用冻结汇总描述现象，不读取VAL逐图结果，不依据VAL选样本/阈值/类别/超参数；未读取任何TEST资料。

## 2. 源码实际定义与梯度

主要依据：
- c3t/method.py，attributes:133–196，direction:199–217，extra_loss:220–237。
- multi_competitor_c3t/objective.py，select_rivals:8–19，reduce_terms:22–59，evidence:62–83，analytical_context_gradient:92–100。
- 原native路径：dino_sscbe/method.py，make_student；models/sscbm.py，compute_concept_embedding、predict_task_from_concept_embedding。
- 原训练：multi_competitor_c3t/train.py，train_arm:139–235；只有一次原Adam更新。

主视图Top-3非真实类r_ij由detach的native logits选出；W在辅助分支detach：
\[
v_{ijk}=\mathrm{sg}(W_{y_i,k}-W_{r_{ij},k}),\quad
\Delta_{ik}=e^+_{ik}-e^-_{ik},\quad q_{ijk}=v_{ijk}^{\top}\Delta_{ik}.
\]
合法mask仅来自认证TRAIN-L600主视图、有效二值标注、三张L一致可靠类状态、真实类与竞争类状态相反、该图标注等于真实类状态。U概念GT不使用，未知位置跳过。
\[
t_{ijk}=a_{y_i k}-a_{r_{ij}k},\quad
\ell_{ijk}=\mathrm{softplus}(-t_{ijk}q_{ijk}),\quad
N_3=\sum_{ijk}M_{ijk}.
\]
\[
L_M=N_3^{-1}\sum M_{ijk}\ell_{ijk}.
\]
设h_ik=Σ_j M_ijk，j*=首条合法竞争证据：
\[
L_S=N_3^{-1}\sum_{h_{ik}>0}h_{ik}\ell_{ij^*k}.
\]
空集为相连零。两者都只给原B基础loss加0.1倍，不另外保留一份原Top-1损失，不改变结构、数据、冻结、学习率或1500更新预算。

对单个合法三元组，定义β_ijk=σ(−tq)/N3>0：
\[
\nabla_{e^+_{ik}}\ell_{ijk}/N_3=-t_{ijk}\beta_{ijk}v_{ijk},\qquad
\nabla_{e^-_{ik}}\ell_{ijk}/N_3=+t_{ijk}\beta_{ijk}v_{ijk}.
\]
M对同一槽把各合法rank梯度相加。S把相同原始系数质量h放在j*，但β的softplus斜率随证据改变，**不是梯度范数匹配**。

令J^±_ik为两个Context对参数θ的Jacobian：
\[
G_j=\sum_{ik:M_{ijk}=1}(J^+_{ik}-J^-_{ik})^{\top}
[-t_{ijk}\beta_{ijk}v_{ijk}],\qquad
\nabla_\theta L_M=G_1+G_2+G_3.
\]
梯度进入Context生成器与DINO残差适配器；p、概率生成器和head没有直接辅助梯度，基础CE/BCE/KL仍更新原native模块/head。冻结FC的输入Jacobian保留，backbone/BN不更新。不把无辅助梯度模块记为有效辅助贡献。

上述为Euclidean raw梯度。实际Adam包含动量与逐坐标预条件，不能把G_j的夹角或范数缺口直接当作真实参数更新的冲突比例。

## 3. “竞争方向冲突”的三个层次

### 3.1 同一图片、同一概念的Context梯度方向

同一真实类/概念只可能有一个相反二值状态，因此所有合法竞争证据的t相同：
\[
a_r\ne a_y,\ a_r,a_y\in\{0,1\}\Longrightarrow t=2a_y-1.
\]
不同r不会在同一(i,k)产生相互矛盾的正/负GT极性。冲突若出现，来自有向head差t v的夹角，而不是标签符号互相反转。

因为β>0，同槽正Context的两个rank梯度余弦恰为
\[
\cos(g_{ijk}^{+},g_{i\ell k}^{+})
=\cos(t_{ijk}v_{ijk},t_{i\ell k}v_{i\ell k})
\]
（非零向量情况下）。这是objective.diagnostics:216–231记录的local_orientation；它未按梯度幅度加权。不同位置的负余弦比例，不等于其对总梯度的影响比例。

原M实际训练epoch计数（预先固定首轮/末轮展示，未按表现挑选）：

| FT seed | epoch | 定义的同槽rank对数 | 负余弦对数 | 近反向对数 |
| --- | --- | --- | --- | --- |
| 0 | 1 | 13352 | 61 | 0 |
| 0 | 20 | 13537 | 71 | 0 |
| 1 | 1 | 13386 | 71 | 0 |
| 1 | 20 | 13482 | 75 | 0 |
| 2 | 1 | 13441 | 78 | 0 |
| 2 | 20 | 13479 | 86 | 0 |
| 3 | 1 | 13325 | 69 | 0 |
| 3 | 20 | 13652 | 72 | 0 |

来源：summary/M_S_training_curves.csv，对应seed/M/epoch行；本表直接转录计数，不新算百分比。“近反向”沿旧诊断容差cos≤−1+1e−6，不是本轮筛选阈值。
Seed0首批原batch_receipts.csv另记录local_orientation_cosine_mean=0.5123141028747723；274个定义对，仅1个负对、0近反向。

【既有事实】存在少量负余弦，但所列完整epoch汇总中它们较少。【证据不足】不能据此断言这些少数位置无关紧要；缺少其幅度加权贡献、与基础目标及实际Adam更新的关系。也没有证据把它们升级为Macro-F1瓶颈的首要原因。

### 3.2 实际参数空间的名次梯度

objective.gradient_probe:140–173对同一状态求基础/M/S/Top-1及三个rank的VJP，三个rank均除以同一个N3。保存人口固定为每epoch首批，8条M/S轨迹各20次，共160探针；不是1500步的逐步VJP。

已读探针的三组rank间参数余弦均为正。下列原记录展示各轨迹末轮首批：

| seed | 轨迹 | cos(G1,G2) | cos(G1,G3) | cos(G2,G3) | 原parameter_cancellation |
| --- | --- | --- | --- | --- | --- |
| 0 | M | 0.248626 | 0.296713 | 0.230996 | 0.288591 |
| 0 | S | 0.317171 | 0.225824 | 0.321862 | 0.274888 |
| 1 | M | 0.377116 | 0.265997 | 0.292839 | 0.264725 |
| 1 | S | 0.346975 | 0.327533 | 0.305510 | 0.257558 |
| 2 | M | 0.371215 | 0.290515 | 0.354482 | 0.250576 |
| 2 | S | 0.317282 | 0.328600 | 0.300529 | 0.262129 |
| 3 | M | 0.227999 | 0.267206 | 0.256035 | 0.290970 |
| 3 | S | 0.213222 | 0.267492 | 0.257899 | 0.293802 |

来源：runs/stagea0_ft0123/finetune_seed{0,1,2,3}/{M,S}/auxiliary_gradient_magnitudes.json，probes[epoch=20,step=1]。所有行的三个rank梯度都是M的rank_M分量；S行表示在S模型状态上假想M，不表示S训练loss本身使用了三个独立竞争方向。每行比较在该行同一状态进行，不能把不同模型的参数梯度直接当作同状态比较。

【已有证据】rank方向并非共线，但这些探针没有呈现rank总梯度的负余弦。【证据不足】不能推及没记录VJP的训练步或所有参数子群；正的总内积也能掩盖个别模块/位置的负内积。

### 3.3 原“抵消率”不能解释成有害冲突率

源码实际记录：
\[
C_\triangle=1-\frac{\|G_1+G_2+G_3\|}{\|G_1\|+\|G_2\|+\|G_3\|}.
\]
这是三角不等式缺口；非共线、非负夹角也会得到正值。比如三个等范数梯度两两cos=1/4时，C_triangle=1−1/√2，约0.293，三对内积仍全部为正。

因此日志约0.29不等于“29%正确监督被冲突浪费”，更不自动支持冲突投影、梯度放大或重标定。该数值是已记录几何量；上例是解析反例，不是新实验。

## 4. 覆盖、重复证据与系数分布

### 4.1 Top-3没有增加新图片或新概念GT

M/S都复用相同4796 TRAIN、600合法L、3L/类、相同DINO、两视图/顺序、20epoch/1500更新。新增的是当前同图/同概念的竞争约束及原Top-1未覆盖的位置，不是新的独立属性标注。三份一致类级属性也不是逐图可见性证据。

### 4.2 Top-1监督被重新分配，系数0.1并不保留原Top-1强度

在同一模型/同一batch，设N1=Σ_ik M_i1k。原Top-1：
\[
L_1=N_1^{-1}\sum_{ik:M_{i1k}=1}\ell_{i1k}.
\]
Top-3的rank1分量严格满足：
\[
L_{M,1}=(N_1/N_3)L_1,\qquad
G_{M,1}=(N_1/N_3)G_1^{\rm original}.
\]
N1>0时成立；空集仍按原相连零处理。这里不涉及VAL选择。

Seed0 epoch1首批：N1=204、N3=646、unique(i,k)=428；原Top-1 Context梯度范数0.23138588738245763，M中rank1仅0.07306922270146946。原记录M总Context梯度0.15606063242099416、S为0.1786152945020796。乘0.1前后必须分开。
来源：M/batch_receipts.csv第1批；M/auxiliary_gradient_magnitudes.json的epoch1/step1。

【源码及记录确认】Top-3并非“原Top-1不变，再多加两个有用方向”。它将相同总系数分配给更多三元组，同时引入新支持与重复权重。
【尚未证明】原Top-1稀释是Macro-F1停滞的原因；恢复原系数是否泛化更好，现有数据没有公平训练证据。本轮不据此直接定义新loss。

### 4.3 更多槽不等于每槽等权

\[
\omega^M_{ik}=0.1h_{ik}/N_3,\quad h_{ik}\in\{0,1,2,3\}.
\]
S在相同状态也有这一每(i,k)总系数，只将其给首条合法竞争证据。三个竞争类都相反的槽，其原始系数是只有一个合法竞争类槽的三倍；softplus斜率和Jacobian还会再改变真正梯度。

M Seed0 epoch1：
- 三元组31569，唯一图—概念20747，Top-1槽9829，新增唯一槽10918。
- h=0/1/2/3的合法L槽数：46453/12455/5762/2530。
- epoch20：三元组32077，唯一槽21127，Top-1槽9863，新增11264。

来源：summary/M_S_training_curves.csv。分母是每轮600×112合法图—概念槽；三元组、唯一槽、系数单位、不同证据四种计数不能混用。S的distinct_evidence为唯一支持量，但chosen_auxiliary_slots仍计h的系数单位。

### 4.4 类别与概念曝光确实不均，尚不能等同归一化训练权重

原M Seed0 epoch1，同为3个合法L且都有效的类别：
class106有21个三元组单位，class33有299；class22为34、class27为280。
20epoch概念计数：concept81为966；concept76为13883；concept50为1429，concept83为12186。
来源：M/TRAIN_actual_class_supervision.csv（epoch1对应class行）；M/TRAIN_actual_concept_supervision.csv（对应concept_index行）。

这些类别/概念只是原计数反例，**不成为下一轮选择的目标类、阈值或筛选规则**。
【已有事实】同样的L图片数不带来相同三元组数；概念曝光有显著差异。
【未识别】这是否伤害了真实类别的Macro-F1，不能由计数或Overall/Macro差距推定。

实际每batch的类系数：
\[
\omega_c^{(b)}=0.1N_{3,c}^{(b)}/N_3^{(b)}.
\]
但训练表chosen_auxiliary_mass实际只是整数Σh，见train.py:294–304；没有包含1/N3，也没有softplus斜率。不能把它叫成已测得的真实梯度质量。

历史每图—概念只保存20epoch累计Σh，未保存逐步h。因此，仅凭类/概念/样本累计计数和batch N3，不能恢复各单位的Σ_b 0.1h_b/N3_b，更不能恢复梯度范数。该缺口必须保留为NOT AVAILABLE，不能自动补近似再当事实。

### 4.5 最终TRAIN诊断不是原D的历史Top-3训练覆盖

summary/TRAIN_L600_class_coverage.csv的scope明确为
FINAL_POSTHOC_SAME_STATE_NOT_HISTORICAL_TRAINING_EXPOSURES。
其D行是原D末轮的Top-3反事实诊断，不代表D曾用Top-3训练。M/S独立轨迹的r/mask可不同，不能说两臂全程监督完全一样。

## 5. 方向质量与“独立机制收益”的已有证据

在共同冻结C0头/竞争类/合法mask（9794个定义槽）下，最终TRAIN-L600的原signed cosine：

| FT seed | D | M | S |
| --- | --- | --- | --- |
| 0 | 0.3656900222 | 0.3394236604 | 0.3482708559 |
| 1 | 0.3580338446 | 0.3448988157 | 0.3486783812 |
| 2 | 0.3627426821 | 0.3408838227 | 0.3499440958 |
| 3 | 0.3675367556 | 0.3384475554 | 0.3484270306 |

来源：summary/TRAIN_L600_fixed_coordinate_geometry.csv，fixed_C0_signed_cosine_mean。
【事实】在这个共同坐标中M没有比D更好的方向对齐，且四seed都低于D。【限制】固定C0坐标可能偏好原Top-1关系；它是TRAIN内参考，不是泛化评分，也不证明M本身没有其他有用表示。

原同状态M/S参数梯度通常接近，例如Seed0初始M_S_cosine=0.8971963531；权重总质量控制后新增方向的差别仍需独立证明。M−S最终优势不稳定，与“更多不同方向已得到稳定独立收益”的结论不一致。

原探针还显示新增项与基础项的尺度可随训练改变：Seed0 M epoch5首批，0.1×M Context范数/基础Context范数=1.6064893679964034，adapter-linear比率0.5826549034508599。
来源：同M/auxiliary_gradient_magnitudes.json，probes[epoch=5,step=1].scaled_to_base。这不证明辅助方向错误，也不支持单纯放大或缩小权重；只有norm而没有基础—辅助内积，不能判断二者冲突。

## 6. 瓶颈判断：按证据强弱排序

| 判断 | 等级 | 能/不能得出的结论 |
| --- | --- | --- |
| 原Top-1项的相对强度、合法支持、重复槽权重同时改变 | 源码确认+实际计数/VJP | M−D不是只改变竞争方向数量的隔离实验 |
| 存在覆盖/曝光不均，原mass列没有真实分母 | 源码确认+真实CSV | 需要纠正解释；尚不能把类平衡损失当作已支持修复 |
| rank总参数梯度在已保存探针中为正余弦，局部负对较少 | 既有TRAIN支持 | “严重反向冲突主导”缺少支持；不能排除少量高幅度冲突 |
| Top-3没有带来更好的共同C0方向对齐或稳定的M−S机制收益 | 既有TRAIN+冻结结果背景 | 暂无稳定独立方向收益证据 |
| Top-1稀释、曝光集中或辅助压过基础导致Macro瓶颈 | 合理假设 | 仍未因果识别，不据此定义候选 |
| 冲突消除/重标定/类别均衡能提高VAL | NOT AVAILABLE | 不能预告收益或启动训练 |

**最重要的审计纠正：当前没有一个被直接证实、并且已能与覆盖和归一化因素分离的“有害梯度冲突”瓶颈。** 现有证据较明确地指向实验解释的混杂，未充分指向唯一可修复的泛化机制。

## 7. 唯一必要的补充：只读TRAIN记录诊断

新增文件：
[analysis/c3t_train_bottleneck_records.py](analysis/c3t_train_bottleneck_records.py)

必要性：原逐步/逐类/逐概念记录虽已存在，但未按统一口径导出全部种子的rank归一化质量、合法样本曝光和同状态单位质量分布；累计计数还被“mass”名称混淆。直接复用旧summarize会读取VAL结果，本脚本独立白名单避免这一问题。

固定范围：
- 4个微调seed全部纳入；实际训练日志仅M/S，最终保存mask包括D/M/S。
- 仅读TRAIN manifest、认证L600名单、已有TRAIN日志/曝光NPZ、已完成TRAIN-L600诊断的mask/rival/h和旧审计。
- 不加载checkpoint、Torch、图片、DINO特征，不前向/反向，不建优化器，不读concept_truth/p/logits数组，不提取U概念GT。
- 不读VAL/TEST文件，不给样本、类别、概念排序用于训练；没有筛选或阈值参数。
- 原数组/日志只读；新输出目录已存在则停止，不能覆盖或自动续跑。
- 检查原TRAIN manifest和已完成TRAIN诊断的历史SHA；仅所有者运行时才会真正计算这些hash。

输出区分三个范围：
1. ACTUAL_SAVED_TRAIN_BATCH：旧实际batch的N1/N3、反事实M各rank总系数及原local orientation计数；S实际按rank的归一化质量未保存，明确不冒充已恢复。
2. COUNTS_NOT_SUM_OF_0p1_OVER_BATCH_N3：类/概念/图累计曝光，明确不是精确历史归一化质量。
3. FROZEN_TRAIN_L600_ONE_GLOBAL_POOL：各冻结端点在全600张单个全局池中的反事实M/S/Top-1系数分布；不是当年mixed TRAIN batch，也不计算新模型性能。

无法恢复的量仍标NOT AVAILABLE：精确历史每单位归一化质量、基础—辅助梯度内积、Adam预条件冲突、非首批VJP及每位置幅度加权抵消。脚本不会假造这些量，也不据输出自动给新方法GO。

人工静态核对：I/O白名单与独立输出、原L成员/顺序、原冻结checkpoint身份元数据及完成记录SHA、N3与rank和、S逐位置质量、U曝光为0、mask与h/first一致性均已在代码中表达。身份来自旧记录，不重读权重或宣称新权重认证。**没有执行语法/数值/数据检查；运行正确性仍待所有者验证。**

所有者本机单行命令（CPU记录整理，不是训练）：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B analysis/c3t_train_bottleneck_records.py
~~~

默认输出：
analysis_results/c3t_train_bottleneck_records/

回传：
- AUDIT.json
- README_RESULTS.md
- TRAIN_RANK_BATCH_WEIGHTS.csv
- TRAIN_GRADIENT_PROBES.csv
- TRAIN_HISTORICAL_CLASS_EXPOSURES.csv
- TRAIN_HISTORICAL_CONCEPT_EXPOSURES.csv
- TRAIN_HISTORICAL_IMAGE_EXPOSURES.csv
- TRAIN_FINAL_SAME_STATE_MASS.csv
- TRAIN_FINAL_RANK_MASS.csv
- TRAIN_FINAL_LOCAL_ORIENTATIONS.csv
- TRAIN_EXISTING_COMMON_C0_GEOMETRY.csv

依赖：原项目已有Python标准库和NumPy；无GPU、Torch或DINO下载依赖。不提供正式训练命令。

## 8. 唯一候选、必要对照和风险

**候选：无。** 不能因为某列名叫cancellation，或Overall/Macro不同，就把梯度投影、权重放大或类平衡重新命名为最后一个方法。Top-1稀释是已确认的目标变化，但其损害泛化尚未验证，不足以直接预注册修复loss。

本轮必要对照是已有固定D/M/S与同状态代数比较，保持原StageA0、数据权限、原生路径、参数、基础loss及预算。补充脚本只描述这些既有对象，不建立新训练臂、不重训D、不追加B。

未来是否可提出一个候选，至少要先排除“只是支持/质量/基础梯度尺度改变”的解释，并指出TRAIN证据对应的具体作用路径；当前资料尚未达到这一条件。本报告不提前设计候选、系数或额外对照组，也不允许使用VAL/TEST补选。

主要风险：
- TRAIN基本拟合后辅助几何改善不等于未见图泛化；
- 原类级代理一致性不等于图片语义，新增竞争关系没有新独立GT；
- 第一批VJP不能代表全训练，更不能代表Adam真实更新；
- 计数、系数质量、损失斜率、梯度范数和参数更新是不同量；
- 同状态S匹配不等于独立训练轨迹逐步匹配；
- 共享StageA四微调seed与有限冻结VAL效应，不支持强因果或稳健收益预告。

## 9. 最终建议

**NO-GO：当前不进入新的正式性能实验，不设计新损失，不修改冻结方法。**
仅可由所有者运行上述唯一TRAIN记录补全脚本，回传后再次审核。该诊断不构成继续训练的自动许可；若仍无独立机制证据，保持停止，不再进行Top-K、权重或温度搜索。

本轮新增仅本报告和该诊断脚本；原C3T/B/M/S代码、配置、checkpoint和历史结果未修改。未执行任何shell/Python/CPU-GPU程序、模型、实验或自动检查；未访问TEST。
