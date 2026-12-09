# Multi-Competitor C3T：实现静态审查

状态：**PASS_STATIC_WITH_OWNER_NUMERICAL_GATES_PENDING**。

本审查依据项目根目录已获用户批准的[MULTI_COMPETITOR_C3T_PREFLIGHT.md](../MULTI_COMPETITOR_C3T_PREFLIGHT.md)。助手仅通过IDE读取和编辑文件、人工核对数学及源码；未运行shell、Python、自动检查、模型加载、训练、推理、统计或打包命令，未访问TEST。静态通过不能冒充数值通过。

全部新增位于 `multi_competitor_c3t/`。没有修改原B、C3T、范数实验、checkpoint、缓存、历史结果或批准报告。原D只读、不重训；本次仅M/S各四个微调seed，共8个新端点。

## 1. 设计—实现对应

| 批准要求 | 本次实现与源码依据 | 静态结论 |
| --- | --- | --- |
| 主视图Top-3非真实竞争类、停止梯度、确定性并列 | [objective.py](objective.py)，select_rivals，第8行起；detach/no_grad、排除y、stable降序排序，类别ID顺序破同分 | PASS |
| 原合法概念mask | 同文件evidence，第62行起；只用原L身份、有效二值、两类可靠相反属性、目标等于真实类状态 | PASS |
| M全批有效三元组均值 | 同文件reduce_terms，第22行起，第41行；softplus仅在mask位置取mean | PASS |
| S匹配控制 | 同函数第29–43行；h=sum_j mask，first=首个合法rank，权重h仅放在first，分母与M相同 | PASS |
| 同支持与边际质量 | reduce_terms第35–37行逐批断言；空h只产生零权重，不给无监督位置填关系 | PASS |
| 原B结构完全复用 | [method.py](method.py)导入原make_student；[train.py](train.py)train_arm第32行直接调用原B工厂，无新网络 | PASS |
| 原基础loss、Adam与1500更新 | train_arm，第49–54、139–158、184–185、332–334行；原base_objective不改，只加0.1×M或S | PASS |
| 原D冻结固定对照 | [evaluate.py](evaluate.py)load_model，原old_load严格加载并核对原路径、checkpoint/训练审计SHA | PASS |
| K=1、重复不变性、mask/空集/稳定性/冲突检查 | [check.py](check.py)original_equivalence、algebra、native | 实现已准备；未运行 |
| 原GT权限、随机流、冻结范围 | method.data_bundle/Guard；train_arm逐批收据及每轮verify_state | 实现已准备；实际匹配待运行 |
| 四seed配对、末轮VAL | method.finish_all；evaluate.ready/execute，8个端点全完成后才开放最终收集 | PASS |
| 结果停止规则 | [summarize.py](summarize.py)execute，四seed平均M-D及M-S的Overall/Macro-F1四项必须均>0 | PASS |

以上行号对应本次交付；函数名为稳定定位依据。参数量与身份最终仍由用户入口核验，不能预先报告真实运行PASS。

## 2. 数学与梯度人工核对

原逻辑依据：

- [c3t/method.py](../c3t/method.py)，direction，第199–217行：当前主视图r、W.detach、完整Context差异q。
- 同文件extra_loss，第220–240行：原合法mask与全批有效槽位均值。
- 同文件attributes，第133–156行：原600张L、每类3张一致属性。
- [concept_consistent_reweight/native.py](../concept_consistent_reweight/native.py)，base_objective，第97–124行。
- [models/sscbm.py](../models/sscbm.py)，compute_concept_embedding，第184–204行，predict_task_from_concept_embedding，第206行起。

本次q=(stopgrad(W_y−W_r))·(e+−e−)。M对正Context的梯度为所有合法名次的−t·sigmoid(−tq)·v之和除以全局N3；负Context梯度相反。S使用相同分母，以h把该位置总系数给首个合法竞争关系。直接m梯度为0、半差异d梯度为正Context梯度的2倍。

新增项直接到Contexts及上游Context generators/适配器，不直接到p、z、logits、概率生成器或分类头；基础CE/BCE/KL仍按原方式训练概率模块与head。W.detach不等于head全程冻结。route_gate分别检查条件p偏导、M/S解析Context梯度及直接参数权限。

M/S在同一输出上共享支持、每(i,k)总系数及分母，**不保证两条独立训练轨迹的实际mask始终相同**。源码未锁定外部选择器，未强制跨臂r/mask相同，也未更改原D。

原B实际路径仍为：

```text
frozen ResNet pool512 + original LN768→Linear768,512 CLS residual
→ original frozen FC512,1000
→ 112 original 64-D Context generators
→ original probability generator
→ p*positive + (1-p)*negative, 112×32
→ flatten3584 → original200-class linear head
```

本次没有固定范数投影、Context归一化、梯度重标定、温度、额外Top-1项或第二份普通概念BCE。

## 3. 技术门槛：与性能验证分开

CPU algebra阶段只使用人工小张量和一个微型线性head，**不加载真实SSCBM/backbone/checkpoint模型**；配置核验仍会读取/哈希原来源文件，不能称其完全无文件I/O。检查覆盖：

- 不同名次合法数量、部分缺失概念、不可靠属性、无相反状态、TRAIN-U NaN、无L、全空；
- 稳定并列排序及排除真实类；
- M/S逐位置总质量和首个合法位置；
- 小张量K=1及三份复制的loss/梯度不变性；
- softplus正负大输入有限性；
- 相同t但相反head方向的预期抵消，以及三方向合计抵消。不会为了“非零梯度”而修复正确的数学抵消。

native阶段仅用固定Seed0 epoch1 schedule中的首8L+首8U，保留原顺序，共16张图/32实际视图。与原C0/原B初始化回放；调用真正原Top-1源码比较K=1的r、mask、t、W、q与M loss，执行原条件偏导检查，比较参数梯度及复制不变性、M/S解析VJP、合法BCE权限和总梯度有限性。无optimizer、0更新、不计算准确率，不读VAL/TEST。

精度在protocol.json预先登记：

- K=1的r/mask/t/W/q/M loss要求atol=rtol=0；
- FP64解析小张量atol/rtol=1e−10；
- FP32参数梯度比较atol=1e−6、rtol=1e−5，复制loss atol=1e−7、rtol=1e−6；
- 条件p偏导沿用原C3T的1e−5容差；C0回放沿用原B的已认证容差。

这些是浮点检查容差，不是损失超参数，不随VAL调整。S加权sum/N与M mean的数学一致性用登记容差检查，不能谎称所有浮点累加逐位相同。失败则记录并停止，不自动放宽容差或修改方法。

只有全部通过才生成TECHNICAL_CHECK_COMPLETE.json。正式train.execute首先核验凭证、关键源码/配置、检查产物和TRAIN身份，**在runtime/CUDA模型加载前阻止缺失/失败/失效凭证**；没有force/skip入口。模型加载前验证依赖与收据不等于已运行模型。

任何技术检查异常还写入failure_TECHNICAL_LOCK.json；即使留有旧PASS文件，同目录也禁止再次检查或正式训练，先停下交由用户复核。没有自动清锁或忽略失败的入口。

## 4. 训练公平性和数据权限

- StageA始终同一个clean Seed0 epoch100，微调Seed0–3不是独立StageA。每个M/S从C0重新开始，原适配器零初始化，不从已训练D追加训练。
- 原native 7,892,233、适配器395,264，共8,287,497个可训练参数，新增0。参数名/形状、scope SHA、原生组与适配器初始状态与对应原B核对。
- 20epoch×75步，1500 Adam updates；4796图/epoch，600张主视图L BCE/epoch；bs64末批60。原两视图平均CE、KL权重0.05/温度1、概念BCE权重0.1不变。
- native lr=1e−5；head/adapter lr=1e−4；betas=(0.9,0.999)、eps=1e−8、weight_decay=0，无新调度器/AMP/裁剪。
- 原CenterCrop299主视图、同裁剪水平翻转次视图及已认证CLS缓存不变；不加载DINO probe，不提取新特征。
- 每seed借用旧B保存的schedule，逐批核对14项顺序/视图seed/像素/翻转/CLS/RNG收据，及20个epoch收据。不仅凭seed相同宣称公平。
- 每轮及末轮检查原骨干/FC/BN/unused模块和C0 Teacher逐位未变。Context/概率/head及适配器总梯度均须有限。
- 原L成员、映射和类状态构造直接复用并与原属性数组逐项相等；U目标NaN，概念BCE只有L主视图，极性只有L主视图。三份一致class-level属性不是三份独立图片级因果证据。
- 原Guard保留image_reference/knn_sources.json合法权限；训练不开放VAL文件/旧VAL结果，明确拒绝TEST数据及历史TEST输出目录。
- 旧B1–3的CLS身份位于cache_audit.CLS_sha256，B0位于cache_sha256，仅做读取元数据归一化，不改历史文件。

初始StageA、原代码、旧模型等SHA来自既有RUN/审计记录；助手没有运行重新哈希。用户运行时核实实际文件，不兼容就停止，不假装缓存可用。

## 5. 梯度、覆盖与冲突审计范围

每批记录三名次有效单位/图片数、h的0/1/2/3分布、唯一图片—概念数、Top-2/3新增槽、三元组与实际不同证据数量、M/S/Top-1同状态潜在loss、Context/head差范数、p饱和及native margin。

S日志的chosen_auxiliary_slots为**系数质量单位**，不是不同证据数；distinct_chosen_evidence另列。实际S选中关系在pair监督表的used_coefficient_units单独记录，不能把重复次数当新标签。

每轮首批对同一输出执行基础/M/S/原Top-1及三名次M分量的参数VJP；名次分量均除以共同N3，不先各自求均值。记录0.1加权组范数、相对基础梯度比例、名次间参数余弦、合并抵消率、Top-1与M的内积。VJP不污染.grad，不增加优化更新；但增加计算/驻留成本，不能声称墙钟完全相同。

同时记录局部有向head差夹角、负夹角数及近反向数。近反向仅为诊断（1e−6余弦容差），不是实际严格不可行证明或训练筛选阈值。没有实现对全部真实样本的严格正锥可行性求解器；人工反例检查和实际梯度抵消记录不应冒充它。

空/零方向作为未定义或零梯度单列，不填epsilon、不制造监督；偶发负余弦不会触发改算法。技术probe无多证据覆盖/新增名次有效梯度会停止并要求复核，不更换probe样本。

## 6. 最终评价、汇总和打包

所有8个新端点完成后，evaluate --stage train执行**冻结TRAIN-L600诊断**，没有训练。对D/M/S全部12个端点，用共同C0头/r与同一合法mask记录方向，并在每个模型同一输出上同时诊断M/S；这不是泛化验证，也不改原D训练。

随后evaluate --stage val只读取原VAL1198。各自原B确定性native推理，不把VAL GT传入模型；原D必须重现已有逐图ID、logits、概率和任务/概念决策。GT仅用于最终指标。保留原数据同字节重复审计，不声称内容完全独立。

summarize仅读保存导出，报告12个端点、200类、112概念、逐图及M-D/M-S/S-D配对差值、四seed均值和样本SD(ddof=1)。最低正向条件严格按批准报告：四seed平均M-D与M-S的Overall/Macro-F1四项均>0。否则输出NO-GO/STOP，不搜索K、权重或温度。正向也不自动证明统计显著、实际效应大小或纯方向因果贡献。

VAL1197重复剔除敏感性从同一预测数组导出，始终为次要表，不重新推理、不据其选择模型。

summarize --bundle仅由用户执行，白名单打包新代码/批准报告、冻结源码快照、结果数组、收据与审计，不包含checkpoint、图片、CLS缓存或教师权重。ZIP、清单和SHA均在用户运行后产生；本轮没有创建虚假结果包。

## 交付判定

**人工静态：有条件PASS。真实数值/权限/输入流匹配/性能：全部待用户执行核验。**

首要下一步仅为用户执行CPU解析与TRAIN-only native技术检查。技术FAIL时不得进入正式训练，保留失败文件；不能擅自改归一化、损失权重、K、梯度路径、容差、预算或种子集合。没有新增其他算法分支或TEST命令。
