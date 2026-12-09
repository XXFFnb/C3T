# AwA2 C3T Mechanism Diagnosis

范围：已完成的 AwA2 closed-set v2 四种子固定 epoch-20 结果。使用现有 checkpoint、训练日志、固定 VAL 已缓存特征及类别标签；CPU 前向重放的每个 seed、每个方法全部五项指标均与原评估一致（误差 <1e-8 个百分点），但未保存原始 GPU logits，不能证明其逐元素完全一致。本次不读取原图、不训练、不调用 CUDA、不打开 TEST、不选择 checkpoint、不修改原结果。FT0 为开发种子；FT1–FT3 为方法冻结后的种子验证，四个 seed 共享同一 VAL3700，不能当作14,800个独立图像。

方法映射：B 为 DINO-Adapter；C 为 B + extra BCE；M 为原始 Top-3 C3T；E3 为 extra BCE + 低权重 Top-3 C3T。E3 与 C 的差值是在相同额外 BCE 权重下增加 C3T 的配对增量。

评价口径：只使用固定 VAL3700 和 epoch-20 final checkpoint；任务 Overall Accuracy 为 argmax 分类正确率，margin 为真实类 logit 减最高非真实类 logit；Concept Accuracy 为 85 个 TRAIN-L 类级代理标签上、概念概率阈值 0.5 的逐元素正确率，Concept Macro-F1 使用同一二元预测矩阵。没有按 VAL 选择 checkpoint、阈值或模型，也没有打开 TEST。

## 主要结果与对照归因

| 方法 | Task Accuracy 均值 ± 样本 SD (%) | 对 B 配对差 (pp) | 对 C 配对差 (pp) |
|---|---:|---:|---:|
| B | 93.7500 ± 0.1331 | — | — |
| C | 93.7838 ± 0.1480 | +0.0338 | — |
| Original Top-3 | 93.7770 ± 0.1929 | +0.0270 | -0.0068 |
| E3 | 93.8446 ± 0.1044 | +0.0946 | +0.0608 |

C3T 的低权重增量效应必须看 E3−C：四种子均值为正但只有 +0.0608 pp，FT1–FT3 均值仅 +0.0180 pp；原始 Top-3 M−C 为 −0.0068 pp。E3−B 的 +0.0946 pp 同时包含 extra BCE 和 C3T，不能全部归给 C3T。E3 相对 C 的 Concept Accuracy 四种子差为 −0.1032 pp；低权重 C3T 的任务小幅正向变化伴随概念准确率轻微下降。四 seed 属描述性证据，不宣称统计显著。

### 固定 VAL 的五项均值 ± 样本 SD

| 方法 | Overall Accuracy | Task Macro-F1 | Balanced Accuracy | Concept Accuracy | Concept Macro-F1 |
|---|---:|---:|---:|---:|---:|
| B | 93.7500 ± 0.1331 | 91.1419 ± 0.2496 | 90.5231 ± 0.2224 | 88.3017 ± 0.0562 | 78.2628 ± 0.0640 |
| C | 93.7838 ± 0.1480 | 91.0980 ± 0.2402 | 90.3276 ± 0.1959 | 89.1413 ± 0.0420 | 79.7178 ± 0.1507 |
| Original Top-3 | 93.7770 ± 0.1929 | 90.8912 ± 0.3207 | 90.2157 ± 0.3172 | 87.7803 ± 0.0796 | 76.8682 ± 0.1636 |
| E3 | 93.8446 ± 0.1044 | 91.2079 ± 0.1265 | 90.4857 ± 0.0878 | 89.0382 ± 0.0799 | 79.3798 ± 0.1879 |

## 错误样本交集与增量贡献

统计单位为同一 FT seed × 同一固定 VAL 图像；各 seed 的 VAL 图像相同。E3-C 表示增加低权重 C3T 的配对任务差。

| 配对方法（左→右） | 两者都错 | 左错→右对 | 左对→右错 | 错误集 Jaccard | 净正确数变化 |
|---|---:|---:|---:|---:|---:|
| B → C | 821 | 104 | 99 | 0.8018 | +5 |
| B → M | 808 | 117 | 113 | 0.7784 | +4 |
| B → E3 | 824 | 101 | 87 | 0.8142 | +14 |
| C → M | 812 | 108 | 109 | 0.7891 | -1 |
| C → E3 | 841 | 79 | 70 | 0.8495 | +9 |
| M → E3 | 815 | 106 | 96 | 0.8014 | +10 |

四种方法同一 seed 上共同错分：**740 / 14,800** seed-图像观察。

E3 相比 C 修正79个、引入70个错误，抵消后仅净增9个正确的 seed-图像观察。原始Top-3的匹配对照是 M−B（只增加0.10 C3T），低权重 E3 的匹配对照是 E3−C（只增加0.025 C3T）。M−C同时改变了BCE与C3T，不能单独估计C3T效应。

| FT seed | 角色 | C错→E3对 | C对→E3错 | E3−C净正确数 | E3−C Task差(pp) |
|---:|---|---:|---:|---:|---:|
| 0 | 开发 | 24 | 17 | +7 | +0.1892 |
| 1 | 独立种子验证 | 14 | 14 | +0 | +0.0000 |
| 2 | 独立种子验证 | 14 | 11 | +3 | +0.0811 |
| 3 | 独立种子验证 | 27 | 28 | -1 | -0.0270 |

FT1–FT3合计只净增2个正确的 seed-图像观察（分母11,100，+0.0180 pp）；开发种子FT0净增7个。

## E3 修正样本的 margin

margin 定义为真实类别 logit 减去最高非真实类别 logit；负值表示该样本被错分。表中对照 margin 只在该对照模型的错例中比较 E3 修正与持续错分。近边界组是每个 seed 内错例 margin 最高的四分位（最接近 0）；深层错误是其余四分之三。

| 对照 | 子集 | N | 对照 margin 中位数 | 对照 margin Q1–Q3 | 近边界错例修正率 | 深层错例修正率 |
|---|---|---:|---:|---:|---:|---:|
| B | 错→对 | 101 | -0.2584 | -0.5637–-0.1224 | 83/232 (35.78%) | 18/693 (2.60%) |
| B | 仍错 | 824 | -1.8581 | -3.3720–-0.9076 | — | — |
| C | 错→对 | 79 | -0.1820 | -0.3809–-0.0846 | 68/231 (29.44%) | 11/689 (1.60%) |
| C | 仍错 | 841 | -1.8539 | -3.3865–-0.9529 | — | — |
| M | 错→对 | 106 | -0.3495 | -0.5156–-0.1638 | 86/232 (37.07%) | 20/689 (2.90%) |
| M | 仍错 | 815 | -1.9899 | -3.3011–-0.9553 | — | — |

C的79个被修正错例中，68个（86.1%）位于错误集最靠近边界的四分位；该组修正率29.44%，其余较大负margin错误的修正率1.60%。因此当前改善集中在边界附近，严重错误仍持续存在。这里的“低margin困难样本”指离正确决策边界近的样本（负margin绝对值小），不能与带符号margin最小、最严重错分混淆。此VAL分层只作事后解释，不用于训练门控或阈值选择。

## 类别混淆

下表汇总四个 seed 的方向性混淆计数（仅非对角线）。E3 相对 C 的净类别正确数变化另外列出。

| 方法 | 最常见的真实类→预测类混淆 | 计数 | 代理属性Hamming距离/85 |
|---|---|---:|---:|
| B | cow → ox | 39 | 9 |
| B | blue+whale → humpback+whale | 32 | 4 |
| B | ox → cow | 30 | 9 |
| C (+ extra BCE) | cow → ox | 37 | 9 |
| C (+ extra BCE) | blue+whale → humpback+whale | 35 | 4 |
| C (+ extra BCE) | ox → cow | 33 | 9 |
| Original Top-3 | cow → ox | 36 | 9 |
| Original Top-3 | blue+whale → humpback+whale | 34 | 4 |
| Original Top-3 | ox → cow | 26 | 9 |
| E3 (Top-3 + extra BCE) | cow → ox | 35 | 9 |
| E3 (Top-3 + extra BCE) | blue+whale → humpback+whale | 31 | 4 |
| E3 (Top-3 + extra BCE) | ox → cow | 30 | 9 |

| 方法 | 所有错例对应属性距离中位数 | 错例属性距离≤10 | 错例属性距离≤15 |
|---|---:|---:|---:|
| B | 18.0 | 177/925 (19.1%) | 419/925 (45.3%) |
| C | 18.0 | 175/920 (19.0%) | 422/920 (45.9%) |
| M | 18.0 | 170/921 (18.5%) | 402/921 (43.6%) |
| E3 | 18.0 | 169/911 (18.6%) | 406/911 (44.6%) |

| E3−C 类别正确样本净变化 Top 5 | 类别 |
|---:|---|
| +4 | blue+whale |
| +4 | moose |
| +4 | ox |
| +3 | beaver |
| +3 | chimpanzee |
| -4 | humpback+whale |
| -3 | killer+whale |
| -3 | fox |
| -3 | rhinoceros |
| -2 | grizzly+bear |


## 按训练阶段的 C3T 监督与梯度

阶段为 epoch 1–5、6–10、11–15、16–20。训练日志每 100 updates 记录一次，表中的损失/梯度均为这些稀疏诊断点的均值；覆盖率的总体累计值来自每个完成回执。M 的日志没有保存逐阶段 triple mask/coverage 或 component 梯度分量，因此 M 的阶段行只报告有非零 C3T 项的诊断点、极性损失和引擎记录的辅助梯度范数，不能把 E3 的覆盖率列移用于 M。E3 的分项梯度与 cosine 来自显式 component-gradient 审计；各阶段的审计点数另行报告。

| 方法 | 阶段 | 有效诊断点比例 | valid triple fraction（E3） | any-rival slot fraction（E3） | raw polarity loss（活跃点） | CE 梯度范数（E3） | weighted KL 梯度范数（E3） | 合并 weighted BCE 梯度范数（E3） | weighted C3T 梯度范数 | BCE–C3T cosine（E3） | E3 component audits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original Top-3 | 1–5 | 23.2% (26/112) | n/a | n/a | 0.6849 | n/a | n/a | n/a | 0.11743 | n/a | 0 |
| Original Top-3 | 6–10 | 24.1% (27/112) | n/a | n/a | 0.7051 | n/a | n/a | n/a | 0.12823 | n/a | 0 |
| Original Top-3 | 11–15 | 26.8% (30/112) | n/a | n/a | 0.6808 | n/a | n/a | n/a | 0.11958 | n/a | 0 |
| Original Top-3 | 16–20 | 25.0% (29/116) | n/a | n/a | 0.6513 | n/a | n/a | n/a | 0.10599 | n/a | 0 |
| E3 | 1–5 | 23.2% (26/112) | 27.0% | 50.2% | 0.6925 | 1.64541 | 0.36232 | 0.48183 | 0.02981 | -0.0051 | 26 |
| E3 | 6–10 | 24.1% (27/112) | 24.1% | 45.9% | 0.7334 | 0.77012 | 0.36132 | 0.27639 | 0.03315 | -0.0472 | 25 |
| E3 | 11–15 | 26.8% (30/112) | 24.5% | 47.4% | 0.7407 | 0.56589 | 0.37217 | 0.17334 | 0.03357 | -0.0659 | 28 |
| E3 | 16–20 | 25.0% (29/116) | 26.3% | 51.3% | 0.7249 | 0.55818 | 0.37112 | 0.09524 | 0.02985 | -0.0668 | 28 |

E3 BCE–C3T cosine 的显式审计分布（n=107）：均值 -0.0470，中位数 -0.0385，Q10–Q90 -0.1725–0.0732；负值 74/107 (69.2%)，|cos|<0.10 为 65/107 (60.7%)。该分布仍只覆盖稀疏审计点，不能排除局部、参数块级冲突。

| 方法 | 4 seeds 累计有效 triples | 累计 any-rival image-concept observations | legal L slots | triples / 全部 3-rival slots | any-rival observations / legal slots |
|---|---:|---:|---:|---:|---:|
| Original Top-3 | 751,625 | 481,184 | 1,020,000 | 24.56% | 47.17% |
| E3 | 751,586 | 481,125 | 1,020,000 | 24.56% | 47.17% |

E3 component-gradient audit 的四种子活跃更新均值约为：CE 0.874、weighted KL 0.367、合并 weighted BCE 0.252、weighted C3T 0.0316；C3T/CE norm 比约 3.6%。这只是参数梯度范数的描述性比例，不能直接推出 Adam 实际步长或因果限制。cosine 的均值接近 0 时，不能排除局部或参数块级冲突。

训练收据显示，M 与 E3 的累计有效 triples 几乎相同；E3 的 weighted C3T 梯度较小主要反映权重从 0.10 降至 0.025。`unique_supervised_slots` 是按每次 presentation/epoch 累计的 any-rival image-concept observations，不是跨 20 个 epoch 去重后的图像或概念数量。


## C3T 监督是否落在简单样本上

训练日志没有保存训练时逐样本正确性、置信度或 margin，因此无法精确重建每次历史更新的易/难样本归属。下面只在最终 epoch-20 checkpoint 上，用同一 TRAIN-L150 样本、同一 Top-3 rival 与同一极性 mask 做无梯度 CPU 审计；它是终点状态诊断，不代表全程动态。 “高置信”在此描述性统计中预先定义为任务 softmax 的 p(max class) ≥ 0.90。`C3T loss mass` 是掩码内 softplus(-tq) 的总量占比，`coefficient mass` 是其 sigmoid(-tq) 导数系数的总量占比。

| 方法 | FT seed | 有活跃极性监督的 L 图像 | 活跃图像中任务正确 | 活跃图像中正确且 pmax≥0.90 | triples 来自正确样本 | triples 来自正确且高置信 | C3T loss mass 来自高置信 | coefficient mass 来自高置信 | raw polarity loss | 正极性比例 | 活跃 margin 中位数 | rival Hamming 中位数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original Top-3 | 0 | 150/150 (100.0%) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.6245 | 66.6% | 7.8829 | 19.7 |
| Original Top-3 | 1 | 150/150 (100.0%) | 100.0% | 99.3% | 100.0% | 99.1% | 99.2% | 99.2% | 0.6212 | 67.3% | 7.9318 | 20.0 |
| Original Top-3 | 2 | 150/150 (100.0%) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.6257 | 66.7% | 7.7521 | 20.0 |
| Original Top-3 | 3 | 150/150 (100.0%) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.6221 | 67.3% | 8.1022 | 20.3 |
| E3 | 0 | 150/150 (100.0%) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.7066 | 54.1% | 6.8622 | 20.2 |
| E3 | 1 | 150/150 (100.0%) | 100.0% | 99.3% | 100.0% | 99.2% | 99.3% | 99.3% | 0.7064 | 53.8% | 7.0421 | 20.3 |
| E3 | 2 | 150/150 (100.0%) | 100.0% | 99.3% | 100.0% | 99.0% | 99.0% | 99.0% | 0.7101 | 53.1% | 7.3337 | 20.3 |
| E3 | 3 | 150/150 (100.0%) | 100.0% | 99.3% | 100.0% | 99.2% | 99.3% | 99.3% | 0.7084 | 53.2% | 7.3229 | 20.2 |

## 属性代理区分性

类级代理只用 TRAIN-L150（每类 3 个 L 样本的共同 85 维二元标签）构造；距离为 85 维属性 Hamming 距离。

| 统计 | 结果 |
|---|---:|
| 唯一类级属性代理数 / 类数 | 50 / 50 |
| 1225 个类别对中属性完全相同 | 0 |
| 类别对 Hamming 距离均值 / 中位数 | 29.98 / 30.0 |
| 类别对 Hamming 距离最小 / 第10百分位 | 4 / 19.0 |
| 距离 ≤10 / ≤15 的类别对 | 9 / 61 |
| 每类最近竞争类距离均值 / 中位数 | 12.62 / 12.0 |
| 最近竞争类距离 ≤10 / ≤15 的类别数 | 15 / 40 |

50 类代理向量两两均不完全相同，因此“类别代理完全重复”被排除；但最近邻距离中位数为 12/85，存在属性相近类别。最终模型动态选出的 Top-3 竞争类属性差异由上一节活跃样本 rival Hamming 距离呈现。此处支持“部分竞争对在属性上较近”，不能单凭全类别距离分布判定其造成任务收益受限。

## 梯度路径与监督权限审查

实现中的 Top-3 C3T 对每个合法 TRAIN-L 概念槽计算 `q_k=(W_y-W_r)_k·(e_k^+−e_k^−)`，并以 `softplus(-t_k q_k)`（`t_k=s_{y,k}−s_{r,k}`）在有效极性 mask 上取均值。竞争类选择使用 detached logits，head 权重 `W` 也 detached；因此 C3T 没有直接的 classifier-head 梯度，也不直接更新概率生成器。梯度通过上下文生成器到输入特征，再经冻结 FC 的输入 Jacobian 传到 adapter；冻结视觉参数、教师 logits、TRAIN-L 属性状态和标签均不接收梯度。BCE 仍通过概率生成器、上下文和 adapter 回传，CE/KL 还通过任务 head 回传。
AwA2 的概念 embedding 实际为 `z=p·e^+ +(1−p)·e^−`。所以 C3T 约束的是“改变概念概率对类别对 margin 的导数方向”，不是直接把当前分类 margin 推大；高任务置信度与残留极性损失可以同时出现。这是机制特性，不是由当前审计发现的实现错误。TRAIN-L 概念代理、rival 选择和 mask 均来自已验证的训练权限；没有使用 VAL/TEST 标签构造监督。

## 有数据支持的问题与假设判断

- **C3T 的额外分类收益很小且不稳定。** 原始 Top-3 M−B（只增加 0.10 C3T）为 +0.0270 pp；匹配 extra BCE 后的 E3−C（只增加 0.025 C3T）为 +0.0608 pp，但 FT1–FT3 独立种子均值只有 +0.0180 pp。M−C 同时改变 BCE 与 C3T，不能作为 C3T 的因果对照；E3−B 也包含 BCE 的贡献。
- **E3 的 C3T 更新项相对任务主损失较小。** 有效 audit 的平均 weighted C3T 梯度范数约 0.0316，对比 CE 0.874、weighted KL 0.367、合并 BCE 0.252；C3T/CE 约 3.6%。这与 C3T 对任务性能只能产生小增量一致，但梯度范数本身不能证明因果。
- **极性监督不是每个 L×concept×rival 组合都有效。** 完成回执记录 M 与 E3 的有效 triples 各约 75.2 万/四 seed，约占所有可能的 3-rival slots 的 24.6%；以 `any-rival` 合并后的累计 presentation slots 约覆盖 47.2% 的 legal slots。这里的分母跨 20 个 epoch 累计，不能解释成 150 个 L 图像中有 47.2% 永久被覆盖。终点审计显示活跃监督几乎全部落在任务正确且高置信样本上，但不能外推到训练历史。
- **BCE-C3T 的平均方向冲突不是主要证据。** cosine 分布均值接近 0，负值比例和分位数见阶段表后的审计摘要；只能说没有持久、全局很强的反向证据，不能排除局部或参数块级冲突。
- **属性代理存在近邻相似但无重复。** 50 个类代理向量全部唯一，1225 类别对中 61 对 Hamming 距离≤15，类最近邻中位距离12/85。可支持代理的区分度有限于一部分竞争对，但未证明 Top-3 错分选择恰好集中于这些竞争对；上一节的选择性 rival 距离更相关。
- **训练预算和初始化不等的解释不成立。** 已有收据显示所有方法均为同一个 StageA、20 epochs、9,320 updates、595,460 exposures；因此配置预算差异不能解释 M 相对 B/C 的小任务差。

## 被当前证据排除或基本排除的假设

- 类级属性代理完全重复导致监督无法区分类别：50 个代理向量均唯一，1225 个类别对中没有距离为 0 的一对；“完全重复”机制被排除，但近邻竞争仍存在。
- C3T 项没有进入训练或监督权限越界：训练回执中存在非零有效 triples，原生 route 审查验证了 mask、detached rival/head 和 adapter 输入梯度；这不等于证明该项足以改善任务性能。
- 方法间训练预算、StageA 初始化或数据缓存不一致：sealed identity、schedule、StageA SHA、20 epochs、9,320 updates 和 595,460 exposures 均一致。
- 训练阶段使用 VAL/TEST 标签构造概念监督或按验证结果挑 checkpoint：训练收据标记 `VALIDATION_opened=false`、`TEST_opened=false`，概念代理仅来自 TRAIN-L150，评估固定 epoch-20。

## 尚不能确定的机制

- 若原有评估没有保存预测，则本脚本用固定 VAL 特征和 sealed epoch-20 checkpoint 做 CPU 前向重放；报告记录了重放后逐 seed accuracy 与原固定评估吻合，确保与既有评估协议同一预测路径。
- 终点 TRAIN-L mask 不能替代训练全程的每步状态；现有 diagnostics 不含逐样本 train-time logits、margin、confidence 或 `mask`-到-image 映射。因此无法证明训练过程中 C3T 的大部分质量究竟来自简单样本还是困难样本，也无法从日志回溯阶段内的错例交集。
- E3 与 C 的分类差异非常小，只有三个独立 seed 的描述性配对；目前不确定 +0.0180 pp 独立均值是否超出 seed/VAL sampling 波动。
- 当前 cosine、梯度范数和终点 easy-sample 比例都不能单独证明“监督分配”是唯一瓶颈；训练历史没有逐样本 C3T mask、margin 和梯度记录。
- 本诊断没有 TEST 证据，结论只适用于当前 fixed VAL 与当前 StageA0/FT 配置。

## 最多一个后续方向（暂不实现）

**候选：按任务 margin 做预先固定的困难样本门控 C3T。** 机制依据是匹配 BCE 后 E3 的 C3T 增量很小，而 epoch-20 TRAIN-L 审计显示 C3T loss/导数系数质量主要来自任务正确且高置信样本；这支持把“监督是否集中于已解决样本”作为待检验机制，不是提升承诺。必要对照应至少包含：现有 C（无 C3T）作为 BCE 基线、现有 E3（未门控）作为结构对照，以及一个暴露数/权重匹配的随机门控对照，用来区分“把 C3T 重新分配给困难样本”与“仅仅减少 C3T 监督量”。所有组固定 StageA、FT seeds、20 epochs、9,320 updates、BCE/CE/KL、Top-3 rival 定义和归一化；在施加门控前固定完整 valid-triple 分母，或预先声明归一化规则。门限只能依据训练 batch 的当前 margin 和预先声明的 TRAIN 规则确定，不能查看 VAL/TEST。
- 梯度路径审查：门控必须 detached，不允许梯度通过阈值、rival 选择或属性标签；C3T 梯度仍只能经 context generators 和 frozen FC 的输入 Jacobian 到 adapter，不能直接进入 classifier head 或 probability generator。每次更新同时记录 gated/ungated C3T 梯度范数、CE/BCE-C3T cosine、触发率、valid triples 和 any-rival slots，并检查随机门控与困难门控的暴露量匹配。该方向暂不实现。

## 数据源与复现范围

- B/C/原始 Top-3 checkpoint 与固定评估：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/awa2_c3t_fast/runs/full_experiment_v14/evaluation` 及 `finetune_seed{0..3}/{B,C,M}/`。
- E3 FT0 checkpoint/日志/固定评估：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/awa2_c3t_fast/runs/awa2_c3t_e3_ft0/finetune_seed0/E3` 与 `/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/awa2_c3t_fast/runs/awa2_c3t_e3_ft0/evaluation`。
- E3 FT1–FT3 checkpoint/日志/固定评估：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/awa2_c3t_fast/runs/awa2_c3t_e3_ft1_ft3/finetune_seed{1..3}/E3` 与 `/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/awa2_c3t_fast/runs/awa2_c3t_e3_ft1_ft3/evaluation`。
- 固定 VAL 缓存：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/awa2_c3t_fast/runs/full_experiment_v14/evaluation/VAL_cache`（与 E3 评估缓存 SHA 一致）。
- TRAIN-L 类属性代理与训练缓存：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/awa2_c3t_generalization/prepared/closedset_v2/TRAIN_L_concepts.csv`、`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/awa2_c3t_fast/runs/full_experiment_v14/cache`。
- 完整报告由 CPU-only 脚本生成：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/awa2_c3t_fast/diagnostics/mechanism_diagnosis.py`；派生预测与 TRAIN-L 终点统计保存在 `/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/awa2_c3t_fast/runs/awa2_c3t_mechanism_diagnosis`。

如需在本机重跑同一份只读诊断：

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -B -m awa2_c3t_fast.diagnostics.mechanism_diagnosis
```
