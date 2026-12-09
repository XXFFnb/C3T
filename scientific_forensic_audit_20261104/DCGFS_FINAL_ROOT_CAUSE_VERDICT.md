# D-CGFS 最终根因裁决

2026-11-04。当前项目的静态科研取证结论。只读取源码与既有结果、编写Markdown；未执行shell/Python/模型/推理/训练/验证/自动检查。原论文DOCX与SSCBM PDF未能经IDE读取，论文六项原始主张仍有明确证据缺口。

**对当前 D-CGFS 合成路线维持 NO-GO。最可能的首要根因是：把“类级判别概念与空间响应的混合”当作“与Target硬标签一致、能改进真实native分类边界的训练证据”，但这座桥没有成立。** 原始路径存在确定的表示/参数依赖错位；修复后的实验与clean局部分析仍未支持全类别稳定净收益。【源码确认】【既有实验支持】

这不是“选错ResNet34”或“CUB一定不适合”的判决，也不是仅根据最终准确率给理论判死刑。语义冲突是目前最有依据的机制解释之一，尚未被逐候选语义GT或独立因果干预完全识别。【合理推测】【证据不足】

## 1. 按证据强度排序的根因

| 优先级 | 判断 | 为什么可以这样说 | 尚不能这样说 |
| --- | --- | --- | --- |
| 1 | **实际被合成的空间表示不是默认native分类头直接使用的表示；原合成监督作用范围与叙述不符。**【源码确认】【既有实验支持】 | `models/sscbm.py:predict_from_features:L472–486` 将F用于q，但默认task_embedding由contexts/p构造；`step3_balance_training.py:predict_synthetic_with_task_concepts:L692–724` 用全部Base p；`gradient_scope.csv:L2–6` 实测只有head2tensor连通，空间不变。 | 不能说mixed contexts完全没改变native z；不能说整个Stage3只有head更新；不能说SSCBM空间分支训练时完全独立。 |
| 2 | **接通梯度、改善合成/训练概念拟合，没有稳定变成真实全类别收益。**【既有实验支持】 | Phase3A V3有实际fc/context/prob/head梯度，但 `go_no_go_paired_effects.csv:L2–8` Overall与Target不稳定；RC21 TRAIN D recall上升但VAL image/pair口径反降；RC3 TRAIN Target100%同时VAL仅4–5/21。 | 不足以证明任何概念监督都不泛化，或把所有失败归为同一个过拟合原因。 |
| 3 | **Target方向与Base/其他类保护冲突，是观察到的主要损害模式。**【既有实验支持】 | clean最终 `crossfit_comparison.csv:L2–3` 非Target平均负；`class_effects.csv:L44,86,103,128,156`及交换面板对应行五Base均负；RC3与7pt也显示类别间取舍。 | 一阶margin不是实际accuracy；不能断言完整训练后必然同样损害，更不能量化所有历史损失由合成语义冲突造成的百分比。 |
| 4 | **D与Base选择的代理指标未证明能修复当前真实错误。**【源码确认】【既有实验支持】 | VAL低acc、联合相似度、正GT gap没有要求逐图D错误/可见性/true-best rival；随机控制无稳定更差；clean C0报告组T→B=0。 | 不能说D完全无用：RC1与Phase2的固定图像GT干预确有较强敏感性。 |
| 5 | **权限与比较协议掩盖了原创新贡献，任务问题定义也比真实设定更宽。**【源码确认】【既有实验支持】 | legacy U GT干预/KNN/额外除K；VAL派生pair/D/proto；旧TEST与新VAL；CUB任务标签完整、自然TRAIN每类16–29。 | 这些缺陷不能单独解释所有clean失败，也不能把clean基线修复的收益记给D-CGFS。 |
| 6 | **Base样contexts/p配Target标签导致语义冲突，是首要机制推测。**【合理推测】 | 保留全部Base p与非D上下文是确定事实；head梯度的条件性代数与Target正向/Base负向相符。 | 没有逐候选oracle证明全部synthetic labels错误，也无现成native流形距离量化，不能宣称已经完整证伪H4。 |

前述相对路径中的gradient/crossfit/class_effects均位于 `synthesis_gradient_final/runs/seed0_cuda_init_repair/analysis/`；RC21数据位于 `diagnostic_results/rc21_cub_seed0/image_pair_aggregate.csv:L338,350,458,470`；RC3位于 `diagnostic_results/rc3_cub_seed0/aggregate_contrasts.csv:L4–7,L125–140`。详细源码与关键代码片段见另外三份报告。

## 2. 如果只能指出一个最早失效的假设

**选择 H4 的实现前提：“搬运了D空间证据，就向原生分类器提供了具有Target一致语义的判别表示”。**【源码确认】【合理推测】

其中“空间融合直接成为native决策证据”已被依赖图和空间CE不变性明确否定；后半句“跨图mixed native z可安全贴Target硬标签”没有获得充分支持。默认native z实际为：

`z_s = flatten[p_base·e_mixed_positive + (1-p_base)·e_mixed_negative]`，

`e_mixed = D·e_target + (1-D)·e_base`。

这不是“没有合成任何native变化”，而是**变化的内容、标签含义与预期修复方向没有建立一致性**。D contexts来自Target，概率和非D contexts仍来自Base；改变空间F不能替它们完成语义保证。

应同时保留另一句：**H1是逻辑顺序上最早没有被充分识别的前提，而不是已确认错误的前提。** 低VAL准确率只定义弱类，不证明缺概念是主要原因；但GT oracle救图说明概念错误可能重要。不能为了给一个首因而把“缺证”写成“证伪”。【既有实验支持】【证据不足】

## 3. SSCBM是否选错

**没有证据证明模型家族选错；有直接证据证明当前合成机制与它的内部表示结构不适配。**【源码确认】【证据不足】

SSCBM不是只用可解释p作分类：高维contexts同样承载全图判别信息；空间q是辅助监督，不是默认native logits。普通CNN末端向量合成与当前空间分支合成不是等价操作。来源：`models/sscbm.py:SSCBM._forward:L259–315`；官方源码副本 `clean_baseline/reference/official/models/sscbm.py:_forward:L242–262`。

组合判断为 **B+C（均限定当前实现）**：结构造成当前方案的关键障碍，历史实现/协议也确有问题；Phase3A已说明这些问题修复并不自动带来收益。对于“换CNN/另一backbone会不会更好”，答案仍是D，不能预报提升。

## 4. CUB是否选错

**CUB没有被证明选错；“用该主设定证明严格长尾或任务标签半监督”选错了证据对象。**【源码确认】【既有实验支持】

4796张TRAIN任务标签完整，600张合法概念L、每类first3；自然每类16–29。用class_attr_data_10目录名宣称类别IR10不成立。数据来源：`clean_baseline/evidence/input_provenance.json:L29198–29211`；监督路径：`clean_baseline/sscbm.py:CleanSSCBM._run_step:L88–105`；quota：`data/cub_loader.py:CUBDataset.__init__:L812–822`。

这个设定适合研究概念稀缺细粒度分类；它不证明“弱类就是尾类”，也不提供每张图的概念可见性真值。AwA2/PBC/7pt还存在各自不同的属性定义、split/loader风险，不能用“换数据集”一笔带过。精确缺口已列在模型与数据报告。

## 5. 能否排除“模型选对、方法设计错”或相反情况

- **“模型可以工作而当前设计不合适”有较强支持。** 合法同C0初始化下F0改善，而附加合成/选择机制未获匹配独立收益；结构错位有源码证据。【源码确认】【既有实验支持】
- **不能证明方法设计是唯一原因。** 没有同条件跨架构比较、逐候选语义GT、真实长尾干预或合法clean独立StageA多seed；模型归纳偏置、数据限制、优化方案之间的交互仍未分离。【证据不足】
- **“主要因为基础模型选错，换一个就成功”没有支持。** 当前失败并不能识别另一个模型的反事实性能。【证据不足】

## 6. 已经可以解决的争议

| 争议 | 裁决与证据标签 |
| --- | --- |
| native head究竟吃什么 | contexts/p形成的3584维z；不是空间F或q。源码 `predict_task_from_concept_embedding:L213–214`。【源码确认】 |
| cached概念BCE/proto是否有用梯度 | 原路径没有；在线修复后有。Phase2 gradient CSV:L4–5与Phase3A V3 CSV:L4–5分别支持，不能混同。【源码确认】【既有实验支持】 |
| “只修梯度就应成功” | 已有匹配修复不支持该充分条件；无需再重复同一路径。【既有实验支持】 |
| selected D是否比random有任何信息 | 固定GT干预敏感性有；实际训练独立优势无稳定支持，两个层次不可替换。【既有实验支持】 |
| 最终筛选是否完全随机 | 有小幅相对随机排序信号，但未过净收益/类别覆盖/保护门槛，NO-GO合理。crossfit CSV:L2–3。【既有实验支持】 |
| F0提升属于NACR/D-CGFS吗 | 不属于。F0源码无合成/选择/对比项；只能归于额外固定训练配方。【源码确认】【既有实验支持】 |
| 旧69与新74能相减吗 | 不能；旧Step4 TEST，新clean VAL，还叠加其他协议变化。【源码确认】 |
| 是否已有独立clean多seed | 仅有可认证StageA seed0；同父checkpoint的StageB或fine-tuning重跑不算独立StageA seed。【既有实验支持】【证据不足】 |
| U概念GT、KNN、BN问题是否只是报告猜测 | 均能定位到原源码；clean有对应修复，但原权重历史行为不能由后续修复抹去。【源码确认】 |

## 7. 仍需未来独立证据才能判断的缺口

以下是**结论缺口清单，不是新实验设计、超参计划或继续路线建议**：

1. 原论文准确的Problem/Motivation/Assumptions/Contributions/最终指标：当前DOCX未读出，不能由初稿材料替代。【证据不足】
2. 跨模型的因果归因：没有公平的同条件架构比较，无法判断SSCBM是否是“更难合成但可用”还是实际选型劣势。【证据不足】
3. hybrid是否有真实Target语义、哪些槽导致Base伤害：目前有结构与梯度方向证据，无逐样本语义GT与已隔离贡献份额。【合理推测】【证据不足】
4. TRAIN一阶影响是否对应实际更新以及未见图泛化：当前分析optimizer steps=0，anchors已见；不能外推。【既有实验支持】【证据不足】
5. F0在独立StageA seeds上的重复性，以及各训练协议成分的独立贡献：现有seed0两阶段结果不能回答。【证据不足】
6. 真正类别长尾、类别标签缺失设定中的机制收益：当前主CUB没有覆盖；其他数据集的精确频数/权限认证也不完整。【证据不足】
7. 全项目TEST方法开发历史：已确认旧Step4和Phase2机制诊断使用TEST；是否每一次最终配置决策受TEST影响缺少完整日志，不能凭空宣称完全无使用或全部结果泄漏。【源码确认】【证据不足】

这些缺口并不构成继续D-CGFS的GO理由。现有证据已经足以停止当前路线；未知项只限制理论归因的强度。

## 8. 应保留、推翻和重定义的假设

| 处理 | 具体命题 | 证据强度 |
| --- | --- | --- |
| 保留 | 概念错误可能影响部分真实错误图的分类，固定图像的概念干预具有诊断价值。 | RC1/Phase2支持，限定旧模型与选中图。【既有实验支持】 |
| 保留 | 合法来源、native路径一致、冻结状态和匹配控制是解释训练结果的必要条件。 | 实际权限/路径/预算差异均可追溯。【源码确认】 |
| 推翻当前实现主张 | 空间融合发生就代表native分类特征被有效搬运；名义loss有数值就意味着它在训练概念模块。 | 依赖链与梯度直接否定。【源码确认】【既有实验支持】 |
| 撤回当前收益主张 | 正gap D、所选Base与合成监督已经被证明产生稳定独立全类收益、且不损害Base。 | 匹配控制与最终clean方向不支持。【既有实验支持】 |
| 重定义任务 | weak=模型表现差；tail=频数少，两者分开。当前semi-supervision指概念标注稀缺，而非任务标签缺失。 | selector与loader确认。【源码确认】 |
| 重定义证据层 | oracle敏感性、可学习的边界改善、未见图泛化分别报告；局部一阶预测不记作accuracy。 | 现有实验控制范围不同。【既有实验支持】 |

## 9. 最值得保留的实际成果

**Concept-Faithful F0作为训练基线保留。** 同clean C0、同1198张VAL，C0 Overall72.3706%、Macro71.1962%，F0额外20轮后73.9566%、72.9061%。来源 `concept_consistent_reweight/runs/seed0_fp32_audit_repair/results_summary.json:L4–25`。在1197重复内容敏感性子集，描述性改善仍在，见 `VAL1197_duplicate_sensitivity.csv:L2–3`。【既有实验支持】

它不是预算匹配的新算法机制证据，不是独立多StageA seed结果，也没有证明足以形成独立论文的新颖性。FN虽然记录887/1198、F0为886/1198，但FN不优于其关键FR控制，不应改写成新的成功路线。【源码确认】【既有实验支持】【证据不足】

交给下一位研究者的核心判断是：**当前最该否定的是“该合成设计已经把可解释概念转化成了有效真实判别监督”这一主张；最不该武断否定的是“概念可能有用”“SSCBM或CUB本身可用”。** 前者有实现与匹配负证据，后两者没有被公平反事实排除。
