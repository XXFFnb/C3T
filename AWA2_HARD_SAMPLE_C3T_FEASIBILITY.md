# AwA2 Hard-Sample C3T Feasibility

## Scope

本次只做 sealed StageA100 初始化与 E3 FT0 epoch-20 checkpoint 的 CPU 只读推理，使用 TRAIN-L150 标签及已封存的两视图特征缓存。重放 FT0 已验证的 20×29,773 无放回 schedule、batch size 64、drop_last=false，按实际物理 batch 聚合每张 TRAIN-L 图像的 C3T valid-triple 数。没有读取 VAL/TEST、没有运行 GPU、没有训练或修改 checkpoint。StageA0 与 epoch-20 是两个端点快照；不能代表中间训练期间 logits、margin、Top-3 rival 或有效 triples 的变化。

Margin 定义为真实类 logit 减去最高非真实类 logit。置信度为 50 类 softmax 最大概率。C3T triples 使用 Top-3 rival 和 TRAIN-L 类级代理极性 mask；分类/属性监督均不从验证或测试集构造。

## TRAIN-L 分布

| 固定 checkpoint | L 任务正确率 | 正确且 pmax≥0.90 | margin Q0/Q10/Q25/Q50/Q75/Q90/Q100 | confidence Q10/Q50/Q90/Q100 | C3T 活跃 L 图像 | 非正 margin | 活跃样本 margin 最低四分位 | 有效 triples / 单遍概念-rival 槽 | 活跃样本中 pmax≥0.90 |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| StageA0 | 72.7% (109/150) | 50.7% (76/150) | -5.946/-1.942/-0.363/2.937/6.916/10.035/20.613 | 0.2613/0.9100/0.9999/1.0000 | 150/150 | 41/150 | 38/150 | 9,937/(150×85×3) | 52.0% |
| E3_epoch20 | 100.0% (150/150) | 100.0% (150/150) | 2.503/3.949/4.861/6.862/10.343/12.843/23.183 | 0.9673/0.9980/1.0000/1.0000 | 150/150 | 0/150 | 38/150 | 9,451/(150×85×3) | 100.0% |

“有效 triples / (150×85×3)”给出该端点一次 150-L 全量静态前向中的槽位覆盖；真实训练 schedule 每个 epoch 都会再次呈现这些图像，但 logits、rival 与 mask 会随参数更新而变化。起点/终点差异不能解释为训练期间逐步变化。

## 物理 Batch 覆盖

| 固定 checkpoint | 物理 updates | 含 L updates | 含 C3T updates | 仅1个有监督 L | 至少2个有监督 L | 每 batch L 数分布 | 活跃 batch triples Q0/Q25/Q50/Q75/Q90/Q100 |
|---|---:|---:|---:|---:|---:|---|---|
| StageA0 | 9320 | 2569 | 2569 | 2186 | 383 | 0:6751, 1:2186, 2:338, 3:42, 4:3 | 30/54/68/90/122/306 |
| E3_epoch20 | 9320 | 2569 | 2569 | 2186 | 383 | 0:6751, 1:2186, 2:338, 3:42, 4:3 | 30/53/65/86/118/296 |

上述 batch triple 统计把端点模型的 per-image rival/mask 固定后投影到真实 FT0 schedule；它可衡量监督稀疏度和门控风险，不能当作训练期间实际记录的 triple 数。完整 9,320 行 batch 明细在 `awa2_c3t_fast/runs/awa2_c3t_hard_sample_ft0/feasibility/FT0_batch_supervision.csv`。

## 硬阈值压力测试

下表只用各端点 TRAIN-L 且存在有效 C3T triples 的样本分位数构造压力测试，不从中挑选最终门限。q25/q50/q75 表示仅保留 margin 最低（或 confidence 最低）的相应分位数。

| 固定 checkpoint | 规则 | TRAIN 有效 triples 保留 | 原本活跃的 batch 中被门控清空 | 门控后活跃 updates / 9,320 |
|---|---|---:|---:|---:|
| StageA0 | margin_q25 | 54,160 (27.3%) | 1836 (71.5%) | 733 |
| StageA0 | margin_q50 | 104,480 (52.6%) | 1178 (45.9%) | 1391 |
| StageA0 | margin_q75 | 150,100 (75.5%) | 583 (22.7%) | 1986 |
| StageA0 | confidence_q25 | 57,940 (29.2%) | 1836 (71.5%) | 733 |
| StageA0 | confidence_q50 | 106,500 (53.6%) | 1174 (45.7%) | 1395 |
| StageA0 | confidence_q75 | 149,960 (75.5%) | 588 (22.9%) | 1981 |
| E3_epoch20 | margin_q25 | 46,060 (24.4%) | 1835 (71.4%) | 734 |
| E3_epoch20 | margin_q50 | 93,100 (49.3%) | 1168 (45.5%) | 1401 |
| E3_epoch20 | margin_q75 | 139,900 (74.0%) | 575 (22.4%) | 1994 |
| E3_epoch20 | confidence_q25 | 47,540 (25.2%) | 1840 (71.6%) | 729 |
| E3_epoch20 | confidence_q50 | 93,100 (49.3%) | 1168 (45.5%) | 1401 |
| E3_epoch20 | confidence_q75 | 140,340 (74.2%) | 575 (22.4%) | 1994 |

硬阈值行是 stress test，不是方案建议。尤其要区分“自然没有 L/有效 triple 的 update”和“门控额外清空的 update”；额外清空率以后者为分母。

## 可行性判定

**停止，不进入加权实验实现。** 两端点均有 150/150 个 TRAIN-L 样本承载有效 C3T，困难样本数量本身并非瓶颈；但只保留 margin 最低四分位的硬门控会额外清空 71.5% 的原本活跃 batch（约 1,836/2,569 updates），中位数门控也会清空约45.5%。这触发“门控大量失效”停止条件。

另一个对照风险是 batch 粒度：2,569 个原始 C3T-active updates 中，2,186 个（85.1%）只有一个有效监督 L 样本，只有383个包含至少两个。若要求随机权重在每个 update 与困难权重精确匹配总权重，单样本 update 上的权重只能相同，无法形成“按困难度分配”与“随机分配”的有效对照；若放宽到跨 update 匹配，又需用训练动态验证总量匹配规则。现有证据不足以证明严格有效的随机对照可在当前 batch/label 稀疏度下识别机制。
因此本次按要求停止在可行性阶段：不实现新训练方法、不提供 GPU 训练命令。静态端点不能补出训练历史 margin/triple 轨迹；已有观察只说明起点 TRAIN-L 比 epoch-20 更难，不证明 C3T 训练期间的监督分配导致最终任务增益有限。

## 输入身份与复现

- StageA100 SHA256：`287cca67f8b554c4c58ad06a964fbad0523b4eb665ac67bd32172a77acd76a90`。
- E3 FT0 epoch-20 SHA256：`2c773e5b8cb99eb48d005b845eea817be32ee07be22e6f297590a345d1864dee`。
- TRAIN.csv SHA256：`8eb4e468df735cb55a0ffd66a2f40d2e128064b97b69d902a1c808d82af7bccd`；TRAIN_L_concepts.csv SHA256：`824d1b3eae37a51dc7384e8c00c30b004d8883b5fa873ab56ffe78f2c035f860`。
- 固定 FT0 schedule：`verified FT0 seed0 20x randperm(29773), batch_size=64, drop_last=False`；9320 physical updates。
- 可行性决定：`STOP_INFEASIBLE_HARD_GATE_RISK`。
- 派生统计：`awa2_c3t_fast/runs/awa2_c3t_hard_sample_ft0/feasibility/FEASIBILITY_COMPLETE.json` 与 `FT0_batch_supervision.csv`。

本诊断从已存在的 FT view cache 开始，不读取原始图像；如需复现，只运行 CPU 命令：

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.diagnostics.hard_sample_feasibility
```

