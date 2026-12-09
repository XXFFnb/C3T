# AwA2 正文数值差异专项代码审计与复现

审计日期：2026-11-24。范围为仓库 AwA2 结果、训练与评价实现、checkpoint、缓存和可见 Git 记录。未访问 TEST，未运行正式训练，也未修改任何历史结果。

## 结论

五轮 FT0 和完整二十轮四种子结果有可追溯的独立结果文件，二者训练预算不同，不能互相替代。正文所列十二个数值没有在仓库权威 AwA2 CSV/JSON 中找到来源，因此正文出处尚未闭环。

当前可审计实现中没有发现能够独立验证、足以解释正文差异的评价或 C3T 错误。未修改代码。主要已确认差异是结果协议与训练预算不同。仅凭正文与存档结果不符，不构成修复或重训依据。

## 1. 正文数值来源追溯

表中顺序为 Task Accuracy / Macro-F1 / Concept Accuracy，单位百分比。

| 方法 | 正文 | FT0 五轮 | 四种子二十轮 Mean | 正文来源 |
|---|---:|---:|---:|---|
| B | 94.03 / 91.80 / 87.30 | 94.0270 / 91.8002 / 87.2951 | 93.7500 / 91.1419 / 88.3017 | 未匹配 |
| C | 94.08 / 91.86 / 88.17 | 94.0811 / 91.8593 / 88.1679 | 93.7838 / 91.0980 / 89.1413 | 未匹配 |
| Top-1 | 94.21 / 92.03 / 88.32 | 94.1081 / 91.9323 / 87.2207 | 93.8716 / 91.0550 / 87.9941 | 未匹配 |
| Top-3 | 94.37 / 92.11 / 88.46 | 94.0270 / 91.8135 / 87.1568 | 93.7770 / 90.8912 / 87.7803 | 未匹配 |

五轮 B/C 的显示值与正文按两位小数相符，但这不能证明 Top-1/Top-3 正文数值来自五轮。20 轮值按两位小数对应 B 93.75/91.14/88.30，C 93.78/91.10/89.14，Top-1 93.87/91.06/87.99，Top-3 93.78/90.89/87.78。

权威来源为 `awa2_c3t_fast/runs/deadline_ft0_e5_v15/evaluation/PROVISIONAL_RESULTS.json` 和 `PROVISIONAL_metrics_per_method.csv`，以及 `awa2_c3t_fast/runs/full_experiment_v14/evaluation/RESULTS.json`、`metrics_per_seed.csv`、`metrics_mean_sample_std.csv`。叙述汇总在 `AWA2_CROSS_DATASET_INTERIM_RESULTS.md` 和 `AWA2_CROSS_DATASET_FULL_RESULTS.md`。当前仓库没有确认到已提交论文 AwA2 表格的生成脚本或主源码，`AWA2_SUPPLEMENT_CONSISTENCY_RISKS.md` 也记录了未取得提交版主源码这一限制。

3700 张图像下，单模型任务准确率的计数步长为 100/3700 个百分点，约 0.02703。因此正文 Top-1 94.21 和 Top-3 94.37 不可能是该固定单模型口径的两位小数结果。多 checkpoint 集成等其它聚合理论上不同，但现存结果无此记录。概念准确率使用 3700×85=314500 个二元项，简单四舍五入或截断不能解释整组差异。

## 2. 历史协议与版本

| 项目 | 五轮 | 完整二十轮 |
|---|---|---|
| 目录 | `deadline_ft0_e5_v15` | `full_experiment_v14` |
| StageA100 | SHA256 `287cca67…acd76a90` | 相同 |
| 种子 | FT0，n=1 | FT0–FT3，n=4 |
| 每模型更新 | 2,330 | 9,320 |
| 端点 | final_epoch5 | final_epoch20 |
| 汇总 | 单值，不定义 SD | Mean 与 ddof=1 sample SD |

四个方法的五轮 schedule 均与二十轮 FT0 schedule 前五轮逐元素相同，形状 `(5,29773)`。两目录下 VAL `pool.npy`、`dino.npy`、`RAW_VAL_HASHES.json` SHA256 分别完全相同，为 `870bc460…a80a9fc`、`2dcc58e…1ed89658`、`3189dc4…91ac891`。五轮四个和二十轮十六个终点均通过训练完成回执中的 checkpoint SHA 校验。

二十轮身份记录执行扩展 `awa2_ft_original_arithmetic_parallel_v2`，FP32、无 AMP/TF32、保留原上下文 forward、优化器与损失，并行四种子。五轮是独立截止期限运行身份。可核实的核心协议差异是预算和种子数。源码身份通过运行身份哈希记录，但不等同于完整 Git commit 快照。本工作区 AwA2 专用路径的 Git 历史有限，未找到能产生正文数值的提交。

## 3. 评价代码审计

检查 `awa2_c3t_fast/metrics.py`、`evaluate.py`、`deadline/run.py`、`cache.py`、`checkpoint.py` 及两个 run 的 receipts。

| 项目 | 审计结果 |
|---|---|
| Task Accuracy | 对整组 3700 个预测调用 `accuracy_score`，不对 batch 准确率作简单平均。 |
| Macro-F1 | 类集合固定为 0–49，`zero_division=0`；VAL 入口要求 50 类齐全。 |
| Concept Accuracy | `p >= .5`，对全部图像×85属性二元项求均值，分母 314500。 |
| 类/属性索引 | 标签范围、85 属性宽度、模型维度均有断言；TRAIN-L150 每类三条授权标注且类内一致。 |
| 属性权限 | 类级概念代理由 TRAIN-L150 生成。文档明确其非逐图像概念真值/忠实性。 |
| VAL 数量与顺序 | manifest 固定 3700 张唯一 VAL 图像，身份绑定 manifest 与原始图像 hash。两 run 的特征缓存逐字节相同。 |
| 导出和聚合 | JSON/CSV 逐 `(seed, arm)` 比对通过；四种子 Mean 与 sample SD 从逐种子行复算通过。 |
| eval/增强/cache/checkpoint | 评价调用 `eval()`，使用封存特征缓存，FP32；记录 CenterCrop299 主图和 DINO Resize224 BICUBIC。 checkpoint SHA 回执验证并 `strict=True` 加载。 |

CPU 合成输入验证了整体准确率、固定类集合 Macro-F1 和概念二元准确率。未进行完整 GPU checkpoint 重新推理。

## 4. C3T 对照

对照 `awa2_c3t_generalization/objective.py`、`multi_competitor_c3t/objective.py` 和 AwA2 `models.py`、`engine.py`、`data.py`。

| 项目 | 结果 |
|---|---|
| Top-1/Top-3 rivals | 都排除真类 logit 后稳定降序排序，Top-1 与 argmax 一致。 |
| 极性 | 两端均为 `t=s_y-s_r`、`q=(W_y-W_r)·(e⁺-e⁻)`，优化 `softplus(-tq)`。 |
| 监督 mask | 都要求授权样本、有限二值目标、可靠且相反的类属性、目标与真类属性一致；AwA2 U targets 保留 NaN。 |
| 分类头切片 | 权重 reshape 为 `[class, concept, embedding]` 后选真类与 rival，AwA2 强制对应维度。 |
| 分母 | AwA2 Top-1/Top-3 对有效 triple 的损失整体 mean；对应 CUB multi-evidence 归约。 |
| detach/梯度 | rival 选择 no-grad，head 权重 detach，符号与 mask 不参与梯度；梯度回到正负概念上下文。 |
| 损失权重 | AwA2 base 为 `CE + 0.05 KL + 0.1 BCE`，C3T 臂再加 `0.1 × C3T`。 |
| 初始化与冻结 | 共享封存 StageA100，冻结 backbone，微调概念生成器、分类头及 adapter。 |
| 数据/更新 | 29,773 TRAIN，batch 64，不丢尾批，每 epoch 466 updates；五轮 2330，二十轮 9320。 |

CPU 合成对照中，AwA2/CUB Top-1 和 Top-3 的 rival indices、sign、mask、q、loss 完全相同。自动微分验证上下文梯度符号相反，detach 的 head 与 logits 路径无梯度。未发现 AwA2 特有偏差。

## 5. 原因判定

已确认五轮与二十轮训练预算、种子数不同。已排查但未发现 batch 平均错误、CSV 指标错列、聚合错误、cache 污染、端点/arm/checkpoint 错误、标签索引错位、Concept F1 混用、舍入解释或 AwA2/CUB C3T 公式不一致。

仍未知正文数值所用原始 run、是否用了多 checkpoint 集成或其它种子聚合、提交前是否人工转录，以及仓库之外历史实验源码。故不能断言正文数字具体由何种错误产生。

## 6. 修复与重训判断

没有发现经独立验证的代码错误，不修改生产代码，也不修改历史实验记录。当前不需要重训。若正文声称引用现存五轮或二十轮结果，应先从提交版表格/源数据重建链路，再按对应协议更正正文和实验描述。若另找到 checkpoint，应先核对 run identity、seed、epoch、SHA、VAL manifest、脚本版本及聚合规则。只有证实训练目标实现错误，才按统一协议对 B/C/Top-1/Top-3 一并重训。

本次没有代码修复，因此不存在修复前后生产单元测试。已执行 CPU 合成指标测试、JSON/CSV及聚合复算、CUB/AwA2 公式与梯度测试，全部通过。

## 7. 复现命令

以下固定评价命令仅评估 full experiment 中已封存的 16 个 epoch20 模型，不训练、不访问 TEST。它读取 VAL 并写 evaluation 结果，运行前由实验所有者确认目标目录状态。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS
CUDA_VISIBLE_DEVICES=0 /home/ubuntu/PycharmProjects/SSCBM-D-CGFS/.venv/bin/python -B -m awa2_c3t_fast.ft_accel.evaluate \\
  --run-dir awa2_c3t_fast/runs/full_experiment_v14 \\
  --stagea-run awa2_c3t_fast/runs/stagea_crop_first_v10
```

五轮原 runner 的 `evaluate` stage 位于也支持训练的综合入口中，故不将它作为纯 evaluation-only 命令。五轮复算须先确认 stage gate，避免误启动训练。审计自身只运行了临时 CPU 合成/复算脚本，未写入结果文件。

## 主要代码位置

- 指标：`awa2_c3t_fast/metrics.py`
- VAL 输入与缓存：`awa2_c3t_fast/evaluate.py`
- 五轮评价入口：`awa2_c3t_fast/deadline/run.py`
- 模型/损失/数据：`awa2_c3t_fast/models.py`、`engine.py`、`data.py`
- AwA2 C3T：`awa2_c3t_generalization/objective.py`
- CUB 对照：`multi_competitor_c3t/objective.py`
