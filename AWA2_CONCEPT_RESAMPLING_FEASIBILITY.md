# AwA2 Concept Resampling Feasibility

## 审查决定

**PASS：可以准备 FT0 的 S-C / S-E3 配对探索实验。** 这只证明数据权限、采样预算和对照可实现，不证明重采样会改善分类或概念预测。未训练、未推理、未启动 GPU；本次只读 TRAIN 元数据、既有训练收据和端点诊断。

## 冻结采样协议

协议：`TRAIN_L_EMPTY_BATCH_CLASS_MATCHED_REPLACEMENT_V1`。从每个 FT seed 原有的 20 个无放回 TRAIN permutation 开始。已含 TRAIN-L 的 batch 完整保留；不含 TRAIN-L 的 batch 使用独立固定 RNG 均匀选一个位置，以同类别的既有 TRAIN-L150 图像替换该位置的 TRAIN-U 图像。每类 3 个 L donor 按确定性随机排列循环使用，类内新增曝光差不超过 1。不存在同一 batch 内的重复图像。采样只依赖 TRAIN 的图像身份、类别和原 L 权限，不依赖 margin、VAL、TEST 或模型输出。

采样 RNG 固定为 `RandomState(730031+seed)`（位置）、`RandomState(830031+seed)`（donor）；原 schedule 仍为 `RandomState(120031+seed)`。FT0–FT3 均可重建；当前训练入口只开放 FT0。

**预算冲突的处理：** 29,773 不能被 64 整除。原协议每 epoch 是 465 个 64 张 batch 加 1 个 13 张尾批，共 466 updates。全部 9,320 个 batch 都补到 64 会变为 596,480 次曝光，比原预算增加 1,020。因此保留原 13 张尾批；标准 batch 为 64，所有物理 batch（包括尾批）至少 1 个 L。20 epochs 指固定预算轮次，不再意味着每张图每轮无放回出现一次。总曝光仍为 595,460（两视图前向仍为其两倍）。

## CPU 精确采样统计

| seed | 新增 L / 减少 U 曝光 | L 总曝光（原 3,000） | 每张 L min / mean / max（原均20） | 每张 U min / mean / max（原均20） | L 更新覆盖（原→新） | L 曝光倍数 |
|---|---:|---:|---|---|---|---:|
| FT0 | 6751 | 9751 | 25 / 65.0067 / 120 | 15 / 19.7721 / 20 | 2569/9320 (27.564%) → 9320/9320 | 3.2503× |
| FT1 | 6755 | 9755 | 24 / 65.0333 / 120 | 16 / 19.7720 / 20 | 2565/9320 (27.521%) → 9320/9320 | 3.2517× |
| FT2 | 6742 | 9742 | 26 / 64.9467 / 127 | 16 / 19.7724 / 20 | 2578/9320 (27.661%) → 9320/9320 | 3.2473× |
| FT3 | 6745 | 9745 | 25 / 64.9667 / 129 | 16 / 19.7723 / 20 | 2575/9320 (27.629%) → 9320/9320 | 3.2483× |

FT0：每张 L 平均新增 45.0067 次曝光；普通 TRAIN-U 总曝光由 592,460 减少至 585,709（减少 1.1395%）。每张图的精确曝光保存在各 seed 的 `image_exposures.csv`，不是以均值代替个体记录。

**区分总任务分布与概念监督分布：** 原L曝光为每类60次（均匀2%）；新增L donor随被替换的TRAIN位置类别分配，因此L监督类别分布会变化。逐类精确值在`class_exposures.csv`，如下表。总任务分布无偏移，不能被表述为所有损失的类别组成均未改变。

| seed | 新L每类曝光 min / max | 新L类别占比 min / max | L类别分布对原均匀分布总变差距离 |
|---|---:|---:|---:|
| FT0 | 76 / 358 | 0.7794% / 3.6714% | 0.134907 |
| FT1 | 73 / 360 | 0.7483% / 3.6904% | 0.132793 |
| FT2 | 80 / 379 | 0.8212% / 3.8904% | 0.134950 |
| FT3 | 77 / 387 | 0.7901% / 3.9713% | 0.132324 |

L监督类别组成的变化同样影响S-C与S-E3，因此二者仍可做配对比较；新旧协议比较同时混合了频率、累计监督量、L类分布与实例曝光变化。不能将交互结果解释为单独识别了频率的因果效应。未根据VAL调整donor比例。

## 类别偏移与有效 C3T 覆盖

每个被替换的位置严格保持 class_id 相等，因而逐 batch、逐 epoch 及全训练的 50 类曝光直方图都完全不变；总变差距离为 0、最大类别比例差为 0 pp。L 三图/类的身份权重会上升，但不会把总任务类别分布推向均匀分布。每类 L donor 的新增曝光差≤1，所有原 L 曝光均被保留，且所有普通 U 图像仍至少曝光一次。

TRAIN-L 标签验证：每类恰有 3 个授权样本，85 维标签在类内一致，类参考完全由 L150 生成，U 的概念 targets 仍为 NaN。50 类不同类对的属性 Hamming 距离 min/max = 4/51。

在标签可靠且合法 L target 等于本类 reference 的已检查条件下，任意非真实 Top-3 rival 的相反属性数均≥4，所以每个 L 至少贡献 12 个有效 triples；不需要用终点 logits 预测整个训练轨迹。新 schedule 每批有 L，因此按原 mask 定义可保证每批 C3T 项非空（不保证梯度范数严格大于0或训练收益）。原 FT0 2,569/9,320 与既有静态诊断相符；新协议为 9,320/9,320，活跃更新数约为原来的 3.6279 倍。

既有 StageA0 / E3 epoch-20 诊断中均有 150/150 个 L 承载有效 triples。起点 L 任务正确率72.7%，终点100%；这些是两个固定端点，不能当作训练过程分布。此次覆盖判断来自静态标签 mask 的结构下界，未把端点 margin 外推为训练历史。

## 重复曝光与过拟合风险

重复采样没有增加标注图像或标注位。它把同一 150 张图及其类级代理标签反复提供给 CE、KL、BCE 和 C3T，存在记忆图像、降低普通 U 覆盖、增加训练监督剂量的风险。现有 L 终点已100%分类正确，此事实提示应记录 L/U 分组训练损失，不能证明新协议一定过拟合或不过拟合。

沿用既有两视图 TRAIN 特征缓存和 `flip_for(seed, epoch, image_index)`。同一图在同一 epoch 内的重复曝光使用同一组原始视图；不会伪装成新增强样本，也不为新组单独增加增强。S-C 与 S-E3 对每个位置使用完全相同的图像及视图。

## 有效对照与可解释范围

- S-C：`CE + 0.05 KL + 0.10 BCE_L + 0.10 BCE_L`。
- S-E3：相同项加 `0.025 C3T_Top3`。
- 主要比较为同种子 `S-E3 − S-C`；同时完整报告五项指标的 `S-C − 旧C`、`S-E3 − 旧E3` 以及描述性交互 `(S-E3−S-C)−(旧E3−旧C)`。
- 新旧协议改变了实例曝光及辅助监督出现次数，即使每步损失和分母不变，累计概念监督剂量也会增加。不能将 `S-E3−旧C` 解释为 C3T 的贡献，不能凭此区分“频率”与“累计剂量”的独立因果作用。
- StageA0、seed0初始化、原 Adam 分组及学习率、冻结参数、两视图规则、FP32、20 epochs/9,320 updates/595,460曝光、Top-3选择和有效 triples 均值归一化全部保留。BCE仍以当前合法 L×85 槽取均值；不按64或L总量额外缩放。
- C3T rival、head权重与极性均 detached；仅经上下文差及共享上游传递梯度。重采样是固定索引操作，未增加可学习门控或额外梯度路径。
- 两组使用同一 schedule 文件与哈希、相同初始模型哈希，固定 epoch20 后统一评价，禁止最佳epoch筛选。FT0仅作开发探索；FT1–FT3仅生成CPU采样审查，不开放正式训练。

## 训练记录与执行边界

新增成本为两个 FT0 全预算训练：合计18,640 updates、40个预算epoch、1,190,920次图像曝光；复用已有StageA及两视图特征，不重训旧C/E3。CPU审查未估计GPU实测耗时；更密集的辅助监督与梯度审计可能增加每步时间。

通过审查后实现的入口应逐更新记录 TRAIN-L 实际曝光、有效 triples / unique slots、C3T实际启用比例，以及 L/U 的两视图 CE/KL 与 L BCE、C3T；每100更新及每个epoch末记录真实权重下 CE/BCE/KL/C3T 梯度范数、BCE–C3T余弦和分组梯度路径。S-C的 C3T applied norm应为0，其可构造的 potential triples 不能记作施加了 C3T。

评价沿用固定 VAL3700、概念阈值0.5、TRAIN-L类级属性代理和原五项指标：Overall Accuracy、Task Macro-F1、Balanced Accuracy、Concept Accuracy、Concept Macro-F1。不读取 TEST，不用 VAL 构造监督/采样比例，不改既有结果或论文。训练正式执行仅由用户在本机GPU完成。

## 证据文件与复现

- TRAIN.csv SHA256：`8eb4e468df735cb55a0ffd66a2f40d2e128064b97b69d902a1c808d82af7bccd`。
- TRAIN_L_concepts.csv SHA256：`824d1b3eae37a51dc7384e8c00c30b004d8883b5fa873ab56ffe78f2c035f860`。
- StageA100（StageA0初始化）SHA256：`287cca67f8b554c4c58ad06a964fbad0523b4eb665ac67bd32172a77acd76a90`。
- 原始训练收据及各 seed C 采样序列：`awa2_c3t_fast/runs/full_experiment_v14/finetune_seed*/C/`。
- E3 FT0固定终点：`awa2_c3t_fast/runs/awa2_c3t_e3_ft0/finetune_seed0/E3/TRAINING_COMPLETE.json`。
- 原困难样本端点报告：`AWA2_HARD_SAMPLE_C3T_FEASIBILITY.md`（未改动）。
- 本审查：`awa2_c3t_fast/runs/awa2_concept_resampling_feasibility/FEASIBILITY_COMPLETE.json`；各 `FT*/schedule.npy`、`replacements.csv`、`image_exposures.csv`、`class_exposures.csv`。

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.resampling.feasibility
```

该命令只生成/验证确定性CPU统计，不运行模型或优化器。当前审查并未产生新的实验指标。
