# D-CGFS 最终合成梯度可行性报告

报告时间：`待用户运行后填写`。

**当前交付状态：代码已编写，运行未验证，没有新的梯度结果；当前训练决策 NO-GO。**

以下数值全部待用户运行填写，不能将模板当作实验完成回执。运行失败填 STOPPED 和具体原因；不要填0冒充测量结果。

## 1. 合法性及成本

| 字段 | 结果/证据 |
| --- | --- |
| 用户执行命令、解释器、设备、依赖 | 待填 |
| C0 checkpoint SHA / epoch100 / 7400 steps / strict450 tensors | 待填 |
| TRAIN 原始 SHA / 概念L600成员及 first3/class 一致 | 待填 |
| 五对与 StageA pretraining TRAIN-only 记录一致 | 待填 |
| D 仅 TRAIN-L positive gap Top10，无 U/VAL/TEST GT | 待填 |
| clean缓存缺失后的实际重建内容 | 待填；仅默认 CE 输入，未生成空间质量过滤缓存 |
| legacy features / masks / pairs / ranks 加载数 | 待填；要求全部0 |
| A/B各800张、200类每类4张，原型贡献图隔离 | 待填 |
| 合成源 vs A/B：ID/path/inode/SHA256重叠 | 待填；要求0 |
| 实际不同源图、总 forward 图数、每对唯一候选 | 待填 |
| 实际时间、CUDA peak、磁盘缓存大小 | 待填；不可用历史推理时间替代 |
| 模型和BN逐tensor与C0一致 / optimizer steps | 待填；要求一致 / 0 |
| VAL/TEST实际打开、访问违规 | 待填；要求全部0 |

主要来源：`plan/manifest.json`、`plan/cost.json`、`analysis/summary.json`，失败则 `failure_*.json`。

## 2. 真实梯度范围

| 模块 | 是否可训练 | 收到合成CE梯度 | 范数 | 是否计入贡献 |
| --- | --- | --- | --- | --- |
| pre_concept_model | 冻结 | 待填 | 待填 | 否 |
| concept_context_generators | 原Step3允许 | 待填 | 待填 | 未连接则否 |
| concept_prob_generators | 原Step3允许 | 待填 | 待填 | 未连接则否 |
| spatial fc/其他模块 | 原Step3允许 | 待填 | 待填 | 未连接则否 |
| c2y weight+bias | 是 | 待填 | 待填 | 只在实际连接时计入 |

填写5个 pair 的 `gradient_scope.csv` probe，附解析内积与实际 autograd 的最大误差。所有候选的 head 梯度范数分布来自通过该审计的解析式。若任一 upstream unexpectedly connected，停止，不沿用 head-only 估计。

## 3. 梯度内积分布与类别覆盖

符号：`dot=∇CE_s·∇margin_a`；dot负=改善方向，dot正=损害方向；`Δm_pred=-1e-4×.5×dot`。

| 范围 | dot负比例 | dot正比例 | 近零比例 | dot均值/中位数/分位数 | 预测Δmargin均值 |
| --- | --- | --- | --- | --- | --- |
| 全部候选×全部TRAIN anchors | 待填 | 待填 | 待填 | 待填 | 待填 |
| 合成目标同类 anchors | 待填 | 待填 | 待填 | 待填 | 待填 |
| 其余类 anchors | 待填 | 待填 | 待填 | 待填 | 待填 |
| 五对各自 | 附表 | 附表 | 附表 | 附表 | 附表 |

合成目标覆盖 `待填/200`（预定5类），真实锚点覆盖 `待填/200`（要求200类）。逐真实类别的候选标签支持、正负dot比例、所选与随机 Δmargin、正负影响类数附 `class_effects.csv`。不能将“对200类算了影响”称为“有200类合成支持”。

CE 梯度范数 min/q01/q25/median/q75/q99/max：`待填`；`>1e-8`候选比例：`待填`。

真实 margin 梯度范数分布：`待填`；本分析不以饱和 TRAIN CE 梯度作为样本价值。

## 4. 匹配随机对照和跨TRAIN面板稳定性

| 选择→评估 | 各target/各pair所选数 | 全候选预测Δ | 所选预测Δ | 匹配随机均值/q01/q99 | 所选−随机均值 | 描述性class bootstrap95% | random exceedance | 正向目标类 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A→B | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填/5 |
| B→A | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填/5 |

附五对 A/B Spearman、Top25%交集、fp32/fp64符号/排名一致率、最强竞争类近并列数。随机子集与选择子集必须逐pair、逐标签、总数完全匹配，记录 `matched_subset_indices.npz`。A/A 排序后均值较高是选择过程的自然结果，不能代替 A→B/B→A。

## 5. 最终一次决策

列出 `summary.json.gates` 全部键和 true/false，不省略失败项。固定规则详见 README 与 protocol.json，不能观察结果后改 threshold、换pair/anchor、加seed或按VAL挑规则。

- 未运行或来源/数值审计失败：**NO-GO 当前训练**；注明没有有效梯度结论。
- 完成分析但任一门槛失败：**NO-GO，关闭合成梯度改进路线**；不发起新训练方法。
- 全门槛通过：只允许写“存在值得一次固定 seed0 对比检验的训练内局部选择信号”；此时才准备原Concept-Faithful F0、F0+所选、F0+同类同数随机三臂的一轮对比。不得声称将显著提高性能或已经证明VAL有效。

实际决策：`待填`。

关键失败证据或可准备一次对比的证据：`待填`。

**必须保留的限制：** 梯度贡献是 C0 处的局部一阶估计，没有实际参数更新，不保证真实训练改善；锚点已被 StageA 训练过，跨TRAIN面板不代表VAL泛化；共享源图/固定head下的 random draws 和 class bootstrap 不是独立模型实验。本轮没有读取VAL/TEST标签，不能给出新的VAL性能结论。
