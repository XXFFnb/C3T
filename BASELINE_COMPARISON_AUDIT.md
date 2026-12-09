# 强基线公平比较审计

日期：2026-11-13。范围：当前项目已有源码、固定配置、历史文本/CSV结果；没有运行程序、加载权重、重新计算指标或访问TEST。当前Top-1 C3T及所有历史实验保持冻结。本文件不设计新损失，不重启Top-3。

## 1. 审计结论

1. **最强的直接公平证据是同DINO资源、同StageA0、同微调预算的B / 额外BCE C / 原Top-1 C3T D四种子配对。** 它支持C3T对本地B配方的增量价值，不等于已经战胜独立第三方强CBM方法。
2. F0、clean SSCBM C0是必要资源分层参照；其视觉资源或训练阶段与D不同，不能把D−F0全部归因于C3T。DINO线性probe为非概念视觉参照，不能放进“相同概念瓶颈、相同监督/训练预算”的主比较组。
3. 项目包含CBM/CEM/IntCEM类源码及若干legacy训练痕迹，**当前未找到可认证的同协议CUB clean CBM/CEM最终成绩**。配置/joblib文件或其他数据集checkpoint不等于当前公平复现已完成。对应成绩为 **NOT AVAILABLE**。
4. 新增独立StageA1→B/D方案能补初始化敏感性；它不能补出缺失的第三方竞争基线，也不能把旧四个微调seed改称四个独立StageA。
5. 截止前可用材料应分成“直接配对主表”“资源/架构参照”“缺失项”。不能声称已验证SOTA。没有补做原TEST的建议或入口。

项目根目录记为ROOT=/home/ubuntu/PycharmProjects/SSCBM-D-CGFS。表中路径均相对ROOT。±来自原CSV样本SD(ddof=1)，本轮只转录；没有新算显著性。

## 2. 判定标准

| 类别 | 适用条件 | 写作权限 |
| --- | --- | --- |
| ① 直接公平比较 | 同划分、L成员及概念顺序、视觉预训练资源、StageA身份、训练预算/冻结/评估协议；目标变化明确 | 报本协议内的配对差值；仍受单数据集和开发VAL限制 |
| ② 只能作为限定参照 | 已有真实成绩，但资源/容量/信息形式/训练阶段/监督语义或认证不同 | 单列具体差异；不将差值归为C3T独立贡献，不用于公平SOTA排名 |
| ③ 当前没有可用结果 | 只有代码/配置、其他数据集遗留权重，或缺少足够身份/权限/结果证据 | 写NOT AVAILABLE；不引用公开跨协议分数补空 |

①是方法比较证据强度，不表示两个辅助损失梯度幅度或有效槽位数量相同。C额外BCE覆盖全部合法L×112，D只覆盖可靠相反Top-1槽；这个差异应披露。

## 3. 可直接使用的主结果

来源：
- c3t_finetune_seeds/runs/stagea0_ft123/summary/group_mean_sample_std.csv，development0_plus_finetune123，n=4。
- 同目录all_four_finetune_seed_metrics.csv、D_B_D_C_and_C_B_seedwise_deltas.csv、B_C_D_actual_training_pairing.csv。
- 实现：dino_sscbe/method.py:244–288 make_student；concept_consistent_reweight/native.py:97–124 base_objective；c3t/method.py:133–236 attributes/direction/extra_loss。

| 方法 | 分类 | VAL Overall % | Task Macro-F1 % | Balanced % | ClassLevel Concept Acc % |
| --- | --- | ---: | ---: | ---: | ---: |
| B：DINO-Adapter | ① | 75.7095 ± 0.2640 | 74.8079 ± 0.2561 | 76.7257 ± 0.3275 | 92.8186 ± 0.0828 |
| C：B+0.1额外普通概念BCE | ① | 75.7513 ± 0.3885 | 74.9217 ± 0.3903 | 76.7784 ± 0.4459 | 92.9496 ± 0.0370 |
| D：原Top-1 C3T | ① | 77.4207 ± 0.7293 | 76.2276 ± 0.9041 | 78.0471 ± 0.8167 | 92.9689 ± 0.1200 |

共享条件：
- CUB TRAIN4796 / VAL1198，200类、112个类级概念代理，L600原身份、每类first3，U4196概念GT不用于监督。
- 同一clean StageA0 epoch100；只有1个StageA，微调seed0–3；Seed0参与开发。
- ImageNet ResNet34学生 + 冻结官方DINOv2 ViT-B/14 CLS；同认证双视图缓存，不能声称没有外部预训练信息。
- 共同20epoch×75updates=1500；batch64/末批60；CenterCrop299主视图、次视图只p=.5翻转；Adam(native1e-5/head1e-4/adapter1e-4)。
- 可训练Context generators、probability generator、原生c2y及768→512零初始残差adapter；共8,287,497可训练参数，D不新增参数；ResNet/FC/BN冻结。
- 基础loss=两视图任务CE均值 + .05×冻结同StageA Teacher KL(T=1) + .1×主视图合法L BCE；C额外.1×BCE；D额外.1×原Top-1合法槽softplus。
- 固定末轮完整VAL；任务Overall/Macro-F1/Balanced/Worst与native类级概念Acc/F1。GT只用于训练许可项与离线指标，不进入普通VAL forward。

这组对照已经控制“只是使用DINO”“只是多加普通BCE”“只是增加模型参数/训练更新数”等解释。它尚未控制所有其他可能的概念极性方法，也不证明概念因果忠实性。

## 4. 已有模型及成绩：只能限定使用的参照

以下均为已有VAL1198结果；不读取或复核历史TEST。本表不构成同资源同预算主比较排名。

| 模型/实验 | 原始资源/协议差异 | 已有真实成绩（%） | 结果来源 |
| --- | --- | --- | --- |
| clean SSCBM C0 | ResNet34；无DINO；100epoch7400步全参数SGD，BN训练；L BCE1+U KNN空间pseudo .1；L-only intervention .25 | Seed0 Overall72.3706，Macro71.1962，Balanced73.4323，类概念92.1342 | dino_sscbe/runs/seed0/evaluation/metrics.csv:2；原StageA报告/epoch_100.json |
| Concept-Faithful F0 | C0后额外20epoch1500步；无DINO、无新adapter；7,892,233可训练参数；与B同基础loss/两视图 | Seed0 73.9566 / 72.9061 / 74.8496；类概念92.4398 | 同metrics.csv:3；concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/training_audit.json |
| Self-Adapter A | F0+B同大小adapter，输入为ResNet512补256零；无外部DINO信息 | Seed0 Overall73.5392，Macro72.5127 | 同metrics.csv:4；是B容量参照，不能单独当外部强CBM |
| 冻结DINOv2 CLS+200类线性probe | 没有概念瓶颈/概念监督；全TRAIN任务标签；AdamW lr.001 wd.0001 batch256固定100epoch；不是SSCBM | Overall87.8965，Macro87.5232，Balanced88.4035 | 同metrics.csv:6；rced/protocol.json.teacher.probe |
| R-CED Full-KD / Random / Semantic | ResNet34学生；额外DINO probe教师训练及logit蒸馏，未直接传DINO视觉特征；同1500学生updates但总资源不同 | Seed0 Overall72.8715 / 73.0384 / 72.6210 | rced/runs/seed0/evaluation/metrics.csv:4–6 |
| CR-FI Global-Late / Concept-Routed | 同DINO，改变融合位置/低秩瓶颈、容量；不能隔离C3T损失 | Seed0 Overall74.1235 / 74.0401 | cr_fi/runs/seed0/evaluation/metrics.csv:5–6；protocol.json |
| CCFR Global / gated | 在B之上新增768→1000残差；20epoch1500步；容量增大，D额外224门控参数 | Seed0 Overall75.1252 / 74.7913 | ccfr/runs/seed0/evaluation/metrics.csv:5–6；protocol.json |
| PCE P1 / P2 | 同DINO但额外真实Patch信息、新映射/查询参数；不能视为只改变C3T损失 | Seed0 Overall均76.2104，Macro75.1257 / 75.2675 | pce_sscbm/runs/seed0/evaluation/metrics.csv:5–6 |
| PCE P1四FT seeds | StageA0共享；Patch-Mean参数8,681,225，较B更多；非C3T，报告全部种子 | Overall75.5843±0.6866，Macro74.5056±0.6572 | bp1_finetune_seeds/runs/stagea0_ft123/summary/group_mean_sample_std.csv:14–17 |
| NACR faithful FR/FN、RW/CW | 与F0同clean源但有各自额外对比/样本加权目标；没有DINO资源 | FR/FN各74.0401；RW/CW各73.9566（Overall，Seed0） | nacr_concept_faithful/runs/seed0/final_metrics.csv；concept_consistent_reweight/.../final_metrics.csv |
| CS-HVA A/B/C | 无DINO，改变次视图及辅助视图CE；预算1500但输入/目标不同；该次概念指标未计算 | Overall73.2053 / 73.2888 / 73.3723 | cs_hva/runs/seed0/evaluation/metrics.csv；protocol.json |
| FM/FI | 同clean C0/F0框架，但监督mask及标签语义改变；FI引入图片级高置信L标签，不能当同类级监督基线 | Overall73.9566 / 73.3723；类级概念92.4234 / 85.0584 | image_specific_concept_pilot/runs/seed0_retry1/evaluation/metrics.csv |
| 原legacy SSCBM、Phase1/2/3、D-CGFS、feature mixup/oversampling/reweight | 旧checkpoint、权限/KNN/BN、可能VAL派生pair/D、调参/预算问题；部分旧汇总split尚未独立认证 | 有旧数值记录，但不纳入当前CUB clean公平成绩表 | paper_tables/cub_broad_baseline_seed_summary.csv；FINAL_SUBMISSION_DECISION.md:58–77 |

同一字母跨目录不是同一个方法，例如R-CED B、CS-HVA B与DINO-Adapter B不同。必须同时写目录/方法全名。

预算与权限索引（仍以各原protocol.json及实际training_audit为准）：

| 组别 | 划分/概念预算 | 视觉骨干及额外资源 | 训练预算/冻结 | 已有评价口径 |
| --- | --- | --- | --- | --- |
| C0 | TRAIN4796/VAL1198；L600，U仅合法L的KNN pseudo | ImageNet ResNet34；KNN使用固定ImageNet ResNet50 | 100epoch/7400，全部训练/BN更新 | native任务四指标、native/spatial概念分开 |
| F0、faithful NACR、RW/CW | 同原划分与L600；无U GT监督；类级112 | 同C0，无DINO | C0后20epoch/1500；骨干/BN冻结，native可训练；额外项依各方案 | VAL任务四指标、native类级概念Acc/F1 |
| CS-HVA | 同原划分/L600 | 同C0，无DINO；次视图及辅助分支不同 | C0后20epoch/1500；原native冻结策略 | 该次VAL任务指标；概念指标明确未计算 |
| R-CED | 同划分/L600；probe只用TRAIN任务标签 | ResNet34学生+官方冻结DINOv2 ViT-B/14教师 | 教师probe另100epoch；学生20epoch/1500；学生骨干/BN冻结 | 任务四指标、类级概念Acc/F1、教师VAL参照 |
| DINO-Adapter、CR-FI、CCFR、PCE | 同划分/L600；不扩大U GT权限 | ResNet34+同官方DINOv2；PCE另外用Patch，Self-Adapter不取DINO输入 | 各从C0固定20epoch/1500；骨干/FC/BN冻结；adapter容量及融合位置不同 | VAL任务四指标、类级native概念Acc/F1；P1另有四FT种子 |
| FM/FI | 同TRAIN-L600；有效维度mask一致，FI改为合法L图片级高置信标签 | ResNet34，无DINO | C0后各20epoch/1500；原F0冻结规范 | 任务四指标，ClassLevel与ImageHighConfidence概念指标分开 |
| legacy CBM/CEM等 | 当前同协议认证字段NOT AVAILABLE | 不能从构造器默认ResNet50或目录名推断实际训练骨干 | 不能从现有joblib文件名推断完成预算或冻结状态 | 同CUB clean可用结果NOT AVAILABLE |

以上不是把所有实验都当作同一监督定义；例如FI标签来源、R-CED教师训练资源、PCE额外Patch信息必须保留在表中。普通“20epoch相同”不足以证明训练总资源或模型信息相同。

C3T固定范数、Top-3 M、Single-Evidence S及其对照是当前方法的消融材料，不新增为第三方竞争方法；结果与限制保持原报告，不因本审计重新选择模型。

## 5. 已实现但当前缺少公平成绩的模型族

| 模型族 | 源码/遗留痕迹 | 当前认证状态与缺口 |
| --- | --- | --- |
| Concept Bottleneck | models/cbm.py，CBM_SSL；models/construction.py:57–71；cem/cem/models/cbm.py | ③ 当前CUB同划分/L600/clean权限/固定终点完整成绩NOT AVAILABLE。checkpoints/CUB-200-2011_22-56只有CBM配置/joblib与legacy日志/结果痕迹，未找到其当前可认证clean最终checkpoint。不能把“有实现”写成“已公平复现” |
| Concept Embedding | models/cem.py，CEM_SSL继承CBM_SSL；construction:41–54；cem/cem/models/cem.py | ③ 当前CUB同协议完整成绩NOT AVAILABLE。glob ConceptEmbeddingModel.pt只找到AwA2遗留权重，不能移作CUB结果；CUB目录有配置痕迹，不能推断没有历史运行，也不能认证其成绩 |
| IntCBM / IntCEM | models/intcbm.py，IntAwareConceptBottleneckModel / IntAwareConceptEmbeddingModel | ③ 有类实现；本轮未识别当前CUB合法预算、严格身份及最终VAL端点；NOT AVAILABLE，不当作已复现 |
| 第三方Foundation增强CBM | 项目可确认的是自建B、CR-FI、CCFR、PCE和R-CED | ③ 没有已认证的外部方法同资源成绩。不能将这些自建失败/消融分支改名充作文献强基线 |
| 其它数据集legacy CBM/CEM/SSCBM | checkpoints/AwA2_16-15存在三类权重；还有7pt/PBC等SSCBM遗留 | ② 其它任务的遗留材料，不是当前CUB公平比较。数据/监督/预算/模型身份需另审，本轮不加载其权重或打开不明split的results.txt |

额外源码风险：
- models/cbm.py:386–389的pseudo加权和后仍额外除K；不能直接认为它已经应用clean SSCBM的修复。
- models/cem.py:14继承CBM_SSL的训练逻辑；SSCBM clean overlay只限定SSCBM类型（clean_baseline/construction.py:8–16），没有自动修复所有CBM/CEM。
- 原通用main.py:53–62构造含test_dl的数据返回，并在:80–98传入训练入口；**不能直接用旧main命令完成本轮“只VAL、不TEST”的复现**。
- 旧CUB/其他数据集的joblib/NPY配置没有在本轮反序列化，不猜其实际backbone、L预算或epoch；未知字段均NOT AVAILABLE。

## 6. 最小补充计划与优先级

### 本轮已经准备的唯一正式复现路径

一个真正独立StageA1，100epoch/7400SGD更新；其后同FT0输入、同20epoch/1500Adam更新的B与原Top-1 D。先技术检查、后用户决定正式执行；最后统一VAL。代码/协议/命令：

c3t_stagea1/README_RUN_BY_OWNER.md
c3t_stagea1/STATIC_REVIEW.md
c3t_stagea1/protocol.json

这不是StageA0的第5个FT seed，不重训旧B/D，不追加训练，不读取TEST。

### 仍缺少的最小“外部竞争力”证据（本轮只列缺口，不擅自开新训练任务）

1. 至少一组来自现有CBM/CEM模型族、经权限/KNN/推理边界审查的同CUB划分、同L600预算、固定终点结果。先把原始公开方法配置与本地实现差异写清；不要直接运行带TEST的legacy入口。
2. 资源分层必须预先声明：ResNet34/ImageNet组与ResNet34+DINO组分开。若没有同DINO条件下的第三方概念方法，则直接披露该缺口；不得把不带DINO的较弱结果解释成C3T损失胜过该方法。
3. 每项需要原模型身份、合法L/U权限、训练曝光、冻结范围、实际梯度、末轮VAL预测与逐图/逐类配对、类级概念Acc/F1；没有结果前写NOT AVAILABLE。
4. 现阶段无法给上述额外模型完整训练的可信GPU小时估计：没有该合法实现的实测回执，不能套用冻结微调的18分钟当作从头CBM/CEM成本。本轮不提供未经审查的此类GPU命令或新增模型代码。

截止前若只能完成一组新训练，独立StageA1→B/D是已经具备实现依据的最小项；但论文必须仍承认第三方强基线不足。它是证据补强，不是保证投稿竞争力或创新成立。

## 7. 必须随表披露的限制

- 所有当前四seed主结果共享StageA0、固定划分、相同L集合与外部预训练。独立StageA1成功后也仍非独立数据划分或独立L抽样，且只有两份StageA初始化。
- TRAIN任务标签完整；“半监督”仅指概念标注稀缺。CUB类数16–29张TRAIN/类，没有本轮严格长尾重采样，目录class_attr_data_10不是imbalance ratio=10。
- 类级概念代理一致率不能称图片级忠实性；连续Contexts可携带视觉信息，“native3584路径”不等于只由112个概率决定分类。
- 原VAL1198长期用于开发，且TRAIN3340/VAL3310(class57)同字节；主协议保留并另报1197敏感性。新初始化不消除这些限制。
- TEST历史已用且已冻结；本轮没有打开TEST数据集、样本、标签或缓存，未重新计算/复核TEST成绩，也不提供再次TEST命令。未认证split的legacy汇总不进入本轮定量结论。
- 此审计只核对本地实现和已有记录，没有新执行字节哈希或穷尽外部文献。公开论文不同划分、骨干、概念GT预算的准确率不进入直接公平表。

**交付状态：审计与必要代码已准备，运行正确性和新StageA1结果均待所有者执行；不存在新的性能数值。**
