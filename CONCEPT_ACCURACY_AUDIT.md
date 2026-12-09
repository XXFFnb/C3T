# CUB C3T Concept Accuracy 现有结果审查

审查日期：2026-11-17（Asia/Shanghai）。项目根目录：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS`。以下来源路径均相对于该目录。

**结论：所需 B、C、C3T Top-1、C3T Top-3 的 FT0–FT3 Concept Accuracy 和 Overall Accuracy 均已保存，可直接提取。无需重新训练、重新推理或从预测概率补算。独立 CEM 复现也已保存 Seed0 Concept Accuracy。**

本次仅阅读已有代码、协议、CSV/JSON 记录，并用 Python 标准库核对保存的统计计数、均值和样本标准差；未导入模型/实验模块，未运行训练、模型推理或 GPU/CPU 实验，未加载 checkpoint 或 NPZ 预测数组，未读取原始图像或 VAL/TEST pickle。仅新增本报告，未修改训练代码、已有结果或论文文件。

## 1. 范围与方法对应

主表固定为 **CUB-200-2011、原始 VAL1198、StageA0 初始化、FT0–FT3、最终 epoch20 / 1500 次 optimizer updates**。

| 本报告方法 | 记录中的 arm | 对应含义 |
|---|---|---|
| B：DINO-Adapter | B | 原始 DINO-Adapter 基线 |
| C：B + extra BCE | C | B 目标 + 0.1 × primary TRAIN-L 上的额外未加权 BCE |
| C3T Top-1 | D | 原始 C3T，使用一个非真类竞争类 |
| C3T Top-3 | M | 多竞争类 C3T，`top_k=3`，对有效三元组统一求均值 |

Top-1/Top-3 指训练中的竞争类数量；本报告所有 Overall Accuracy 均为 200 类任务的 **Top-1 分类正确率**。`multi_competitor_c3t` 中的 S 是另一控制方法，未作为 Top-3 使用。

16 个终点的既有 `training_audit.json` 均记录相同初始化 SHA256：

```text
clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt
84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c
```

既有 checkpoint 身份记录均为 StageA seed0、对应 FT seed、epoch20、1500 updates、`strict_loaded=true`；其 checkpoint SHA 与各训练完成审计一致。本次核对的是这些已保存的身份/训练审计记录，未重新加载或散列大型 checkpoint。

**这四个种子是同一 StageA0 上的四个微调种子，不是四个独立 StageA 初始化。** FT0 在既有汇总中标为 development seed；四种子统计保留 FT0–FT3 全部结果，不选择最佳种子。未混入 StageA1、VAL1197 敏感性结果、TEST 或其他方法配置。

## 2. Concept Accuracy：FT0–FT3 与四种子统计

表内种子值和均值单位为 %，SD 单位为百分点（pp）；SD 为 **样本标准差，ddof=1，n=4**。保留四位小数以便核对；所有统计均从 CSV 中未四舍五入的原始比例计算。

| 方法 | FT0 (%) | FT1 (%) | FT2 (%) | FT3 (%) | Mean (%) ± sample SD (pp) |
|---|---:|---:|---:|---:|---:|
| B：DINO-Adapter | 92.8482 | 92.6962 | 92.8512 | 92.8788 | **92.8186 ± 0.0828** |
| C：B + extra BCE | 92.9227 | 93.0040 | 92.9406 | 92.9309 | **92.9496 ± 0.0370** |
| C3T Top-1（D） | 92.8467 | 93.0226 | 92.8959 | 93.1105 | **92.9689 ± 0.1200** |
| C3T Top-3（M） | 92.9443 | 93.0204 | 92.9883 | 92.9779 | **92.9827 ± 0.0313** |

来源：B/C/D 使用 [S1] 的 `ClassLevel_concept_accuracy`；M 使用 [S2] 的同名字段。D 的四条记录在 [S1] 与 [S2] 中逐条相同。

供常规两位小数表格使用：B **92.82 ± 0.08**，C **92.95 ± 0.04**，Top-1 **92.97 ± 0.12**，Top-3 **92.98 ± 0.03**。论文表头应说明这是 **Class-level Concept Accuracy**。

## 3. Overall Accuracy 交叉核对

| 方法 | FT0 (%) | FT1 (%) | FT2 (%) | FT3 (%) | Mean (%) ± sample SD (pp) |
|---|---:|---:|---:|---:|---:|
| B：DINO-Adapter | 75.5426 | 75.7930 | 75.4591 | 76.0434 | **75.7095 ± 0.2640** |
| C：B + extra BCE | 75.7095 | 75.6260 | 76.2938 | 75.3756 | **75.7513 ± 0.3885** |
| C3T Top-1（D） | 77.8798 | 77.9633 | 76.3773 | 77.4624 | **77.4207 ± 0.7293** |
| C3T Top-3（M） | 78.2972 | 78.2137 | 77.0451 | 78.2972 | **77.9633 ± 0.6134** |

所有 16 条记录均满足 `images=1198`、`Overall=correct/1198`。保存的正确图像数如下：

| 方法 | FT0 | FT1 | FT2 | FT3 |
|---|---:|---:|---:|---:|
| B | 905 | 908 | 904 | 911 |
| C | 907 | 906 | 914 | 903 |
| D | 933 | 934 | 915 | 928 |
| M | 938 | 937 | 923 | 938 |

B/C/D 的重新统计结果与 [S5] 中 **`group=development0_plus_finetune123, n=4`** 的记录一致；没有使用同一文件内 `new_finetune_seeds123, n=3` 的行。D/M 与 [S6] 中 `n=4, std_ddof=1` 的记录一致。上述八组均值/SD 的数值差均小于 `1e-12`（百分数单位，浮点运算误差）。

### 3.1 指定的 C0 Seed0 / B Seed0 核对

| 模型 | 用户已有 Concept Accuracy | 原始保存比例 | 提取值 (%) | 保留两位小数 | Overall (%) | 结论 |
|---|---:|---:|---:|---:|---:|---|
| C0 Seed0 | 92.13% | 0.9213421178154066 | 92.1342117815 | 92.13% | 72.3706176962（867/1198） | 一致 |
| B Seed0 / FT0 | 92.85% | 0.9284819937991892 | 92.8481993799 | 92.85% | 75.5425709516（905/1198） | 一致 |

直接来源：[S3] 的 C0、B 行，字段为 `ClassLevel_native_concept_accuracy`。B FT0 与 [S1]、[S4] 保存的 B 结果一致。C0 是 StageA0 的 clean SSCBM，**不等于 C（B + extra BCE）**；C FT0 的 92.9227% 不应拿来核对 C0 的 92.13%。未对任何结果作修正或强行对齐。

## 4. 概念准确率的定义与统一评估协议

令 `p_ik` 是图像 i、第 k 个概念的原生概念预测概率，`c_ik ∈ {0,1}` 是保存的概念标签。统一阈值为 **`p_ik >= 0.5` 判为 1**（恰好等于 0.5 也判正）。

```text
ĉ_ik = 1[p_ik >= 0.5]
Concept Accuracy = Σ_i Σ_k 1[ĉ_ik = c_ik] / (N × K)
                 = Σ_k (TP_k + TN_k) / Σ_k (TP_k + TN_k + FP_k + FN_k)
N = 1198，K = 112，分母 = 134176 个图像—概念二元判断
Overall Accuracy = Σ_i 1[argmax_y logits_iy = y_i] / 1198
```

具体实现为 [E1] `concept_metrics`：`positive = probabilities >= .5`、`actual = truth.astype(bool)`、`accuracy = correct.mean()`。GT 加载器 [E2] 在调用前要求 `(1198,112)` 且所有标签均为 0/1。

- 这是所有图像、所有 112 个概念二元判断的等权正确率，包含 TP 与 TN。任务分类错误的图像也计入；没有只选正确分类图像、正标签或训练时的 reliable/opposite 概念槽。
- 不按概念正负样本重新平衡，不使用 BCE 类权重，不作 visibility/certainty 过滤，不用类别宏平均代替总体图像平均，也不是“112 个概念全部正确才算图像正确”。各概念均有 1198 个标签，因此逐概念 accuracy 的等权平均与上述整体平均相同。
- Concept macro-F1 是另一个独立字段：`ClassLevel_concept_macro_F1` / `ClassLevel_native_concept_macro_F1`。本报告未将其作为 Concept Accuracy；二者不能互换。

### 4.1 概念标签来源与顺序

所有模型都通过同一 [E2] `load_val_for_evaluation` 读取：

```text
data/CUB_200_2011/class_attr_data_10/val.pkl
字段：每条记录的 attribute_label
协议固定的该文件 SHA256：af8974727cdf58bf94182a7d8e0edb78128fbde360071529461329ea4674800a
概念顺序：data/cub_loader.py:SELECTED_CONCEPTS，112 槽
```

以上 SHA 来自冻结协议 [P0]；本次未打开该 pickle。概念 GT 是已有预处理的 **class-level attributes / class-level proxy**，不是逐图像独立标注的可见性或概念事实。`annotation_scope`、`GT_scope` 和既有评估审计均明确这一点。因此，约 93% 应解释为“类级概念标签的一致率”，不能改称 image-level Concept Accuracy 或据此声称图像级概念忠实度。

已核对各 run 的 `concept_order.json`。DINO/B、C3T、FT 扩展、Top-3 的该文件字节 SHA 相同：`cc958839cf3e9c74d83a0995f755786b59dd1499beb05aab0eadb1ee1fd4dd82`。CEM 文件省略了部分来源元数据及零基 attribute 索引字段，故整文件 SHA 不同；已逐槽确认其全部 112 个 `(native_slot, raw_attribute_id_one_based, name)` 与 C3T 完全一致，且双方均记录 `runtime_column_reordering=false`。这是元数据格式差异，概念含义与顺序一致。

保存的逐图像记录还确认：B/C/D 的 12 组和 M 的 4 组，均与 Top-3/CEM 保存的 VAL manifest 使用相同的 1198 个 `(image_id,class_id)` 和顺序；Top-3 与 CEM 的 `physical_key`、保存的图像 SHA 也逐条相同。此核对只读取 CSV，未访问图像。

### 4.2 预测、模型终点和阈值

B/C/D/M 评估均使用学生模型输出的原生 `p`，并以原生 `logits` 算任务指标，调用同一 `concept_metrics(p, truth)`。Top-3 的保存结果由 [E6] 对其既有预测执行相同函数生成。CEM 由 [E7]、[E8] 使用 `model.eval()`、`train=False` 的原生概念概率，无 GT 输入、无推理干预，再调用相同统计函数。

不仅检查了当前代码，还核对了五个历史 `source_snapshot`（DINO、C3T、FT 扩展、Top-3、CEM）：

| 历史公共文件 | 当前文件及五份历史快照的相同 SHA256 |
|---|---|
| `concept_consistent_reweight/evaluation.py` | `b5ab8bb934a562b7903588856d54f9ed443c179bc798efbf01ec6935208be1fb` |
| `concept_consistent_reweight/data.py` | `36827b68790d51623c84965d36fa045bd49e98a791f94f22dc1d95328774ce10` |

另已确认 [E3]–[E7] 的各模型评估/汇总代码、[E8] 的 CEM 原生概率实现，均与对应 run 的历史快照逐字节相同。

已有协议规定主方法固定 epoch20、CEM 固定 epoch100，不根据 VAL 挑选最佳 epoch/seed。概念阈值固定为 0.5；本次未搜索或调整阈值，未进行模型选择，未访问 TEST。FT0 是已有开发种子的事实仍需保留，不能把这四种子改写成完全独立的确认实验。

### 4.3 原始划分的已知限制

既有划分审计 [A3] 记录：TRAIN/VAL 的图像身份不重叠，但存在一对相同字节的同类图像，TRAIN ID `3340` 与 VAL ID `3310`，class_id=57。因此不能声称 TRAIN/VAL 在图像内容上完全独立。本报告严格保留要求的 **VAL1198**；已保存的排除 `3310` 后 VAL1197 结果只是敏感性分析，未混入主表或用于调整实验。

## 5. 保存的逐概念计数独立核对

从 [C1]、[C2] 的既有 TP/TN/FP/FN 求和核对，无需读取预测概率。每个方法/种子恰有 112 个不同的 `concept_index`，每个概念的四格计数合计 1198，总分母均为 134176；下表保存的正确判断数除以 134176，与主表原始 `ClassLevel_concept_accuracy` 的差小于 `1e-15`。

| 方法 | FT0：Σ(TP+TN) | FT1 | FT2 | FT3 |
|---|---:|---:|---:|---:|
| B | 124580 | 124376 | 124584 | 124621 |
| C | 124680 | 124789 | 124704 | 124691 |
| D | 124578 | 124814 | 124644 | 124932 |
| M | 124709 | 124811 | 124768 | 124754 |

[C3] 保存的 C0 计数为 `123622/134176`，B FT0 为 `124580/134176`，与指定核对值一致。CEM [C4] 保存计数为 `123496/134176`，与其汇总一致。

## 6. 独立 CEM 复现

**已保存 Concept Accuracy。** 在 `c3t_external_cem/runs` 的现有复现目录中只找到 Seed0，协议也固定为单个 Seed0。

| 复现模型 | Seed | 固定终点 | Overall Accuracy | Concept Accuracy | 四种子 Mean ± SD |
|---|---:|---|---:|---:|---|
| CEM_RandInt_L600_R34_E32_ImageNet_only | 0 | epoch100 / 7400 updates | **73.6227%**（882/1198） | **92.0403%**（123496/134176） | 缺失：仅有一个种子 |

原始 Concept Accuracy 为 `0.9204030527068925`。同一 CSV 的 Concept macro-F1 为 `0.7692378520800308`（76.9238%），未与 Accuracy 混用。

该复现使用同一 VAL1198、112 个类级 GT、0.5 阈值和统计分母；其训练方案为 ImageNet ResNet34 初始化、L600、RandInt CEM，未从 StageA0/C0 权重初始化，无 DINO。**评估口径相同，但初始化、资源和训练预算不等于主方法**，应标注为独立 ImageNet-only CEM 参考，不能写成 StageA0 配对的 FT0–FT3，也不能宣称精确复现原论文的 benchmark。

直接来源：[S7]、[C4]、[A4]、[P3]；[A4] 记录无推理干预、GT 未进入模型、参数/BN 未改变、未挑选最佳 epoch。其保存的 checkpoint 路径为 `c3t_external_cem/runs/seed0/training/cem_seed0_final_epoch100.pt`，审计记录 SHA256 为 `774c034e39b1ee63dc9c6b00a0d7ff3104734f42c779a558db28e075db4d1472`。

只有一个样本时，四种子均值/样本 SD 不可得；样本 SD 不能记为 0。未从其他实验或配置替代缺失种子。

## 7. 来源文件索引

### 7.1 直接数值与保存的计数

| ID | 来源路径 | 使用内容 |
|---|---|---|
| S1 | `c3t_finetune_seeds/runs/stagea0_ft123/summary/all_four_finetune_seed_metrics.csv` | B/C/D，StageA0，FT0–FT3，Overall、Concept Accuracy、终点 checkpoint SHA |
| S2 | `multi_competitor_c3t/runs/stagea0_ft0123/summary/VAL_metrics.csv` | M/Top-3 四种子；D 四种子交叉核对 |
| S3 | `dino_sscbe/runs/seed0/evaluation/metrics.csv` | C0 92.13%、B FT0 92.85% 的原始记录 |
| S4 | `c3t/runs/seed0/evaluation/metrics.csv` | B/C/D FT0 原始评估 |
| S5 | `c3t_finetune_seeds/runs/stagea0_ft123/summary/group_mean_sample_std.csv` | `development0_plus_finetune123` 的 n=4、ddof=1 汇总 |
| S6 | `multi_competitor_c3t/runs/stagea0_ft0123/summary/group_mean_sample_std.csv` | D/M 的 n=4、ddof=1 汇总 |
| S7 | `c3t_external_cem/runs/seed0/evaluation/VAL_metrics.csv` | CEM 单种子任务/概念准确率 |
| C1 | `c3t_finetune_seeds/runs/stagea0_ft123/evaluation/ClassLevel_all_112_concept_metrics.csv` | B/C/D 所有种子的逐概念四格计数 |
| C2 | `multi_competitor_c3t/runs/stagea0_ft0123/summary/VAL_class_level_112_concept_metrics.csv` | M 的逐概念四格计数 |
| C3 | `dino_sscbe/runs/seed0/evaluation/ClassLevel_all_112_native_concept_metrics.csv` | C0、B FT0 的逐概念四格计数 |
| C4 | `c3t_external_cem/runs/seed0/evaluation/VAL_112_ClassLevel_concept_metrics.csv` | CEM 的逐概念四格计数 |

本次读取的四份主要数值 CSV 的 SHA256：

```text
S1 343783a95c9eacb45ca7898395e0d4392db0f98221dfd5034e3d960a7cad0c0d
S2 9722fa6985795b41ea84f50bf53e633c87bc67a6f511ca1a6d558fa9fda401b5
S3 139fcbed058b90e7f68be75755a2deaf62094762e19793b43d2b5763959820e3
S7 a7c3f58d73e7f0c6b37010cde32b84967a89512ada562dfd74d974198e9a9ad6
```

### 7.2 计算定义、协议和审计

| ID | 来源路径 | 核对事项 |
|---|---|---|
| E1 | `concept_consistent_reweight/evaluation.py`，`concept_metrics` / `task_metrics` | 阈值、准确率、F1、分母及任务 argmax |
| E2 | `concept_consistent_reweight/data.py`，`load_val_for_evaluation` | VAL pickle 来源、二元 GT、顺序、划分限制 |
| E3 | `dino_sscbe/evaluate.py` | C0/B 原生 p → 公共概念指标 |
| E4 | `c3t/evaluate.py` | B/C/D FT0 的相同指标调用 |
| E5 | `c3t_finetune_seeds/evaluate.py` | 全部 B/C/D 固定终点与初始化检查、相同指标调用 |
| E6 | `multi_competitor_c3t/summarize.py`、`multi_competitor_c3t/evaluate.py` | Top-3 方法身份、保存预测的相同指标调用 |
| E7 | `c3t_external_cem/evaluate.py` | CEM 同一 GT、同一指标函数 |
| E8 | `c3t_external_cem/method.py`，`native` | 原生概念概率、无推理 GT/干预 |
| P0 | `concept_consistent_reweight/reference/F0_protocol.json` | 原始 VAL 文件及冻结哈希 |
| P1 | `c3t_finetune_seeds/protocol.json` | StageA0、FT1–3 与历史 FT0、B/C/D 对应关系 |
| P2 | `multi_competitor_c3t/protocol.json` | M=Top-3、StageA0、FT0–FT3、固定终点 |
| P3 | `c3t_external_cem/protocol.json` | 独立 CEM 初始化、单种子、100 epoch 预算 |
| A1 | `c3t_finetune_seeds/runs/stagea0_ft123/evaluation/checkpoint_identities.json` | B/C/D 的终点路径、种子和 checkpoint SHA |
| A2 | `multi_competitor_c3t/runs/stagea0_ft0123/evaluation/checkpoint_identities.json` | M 及重复 D 的终点路径、种子和 checkpoint SHA |
| A3 | `c3t_finetune_seeds/runs/stagea0_ft123/evaluation/split_access_and_duplicate_sensitivity_audit.json` | VAL1198 与原始内容重复限制 |
| A4 | `c3t_external_cem/runs/seed0/evaluation/EVALUATION_AUDIT.json` | CEM 评估完成、概念范围、无干预和 checkpoint 身份 |

历史实现快照位于以下五个 run 的 `source_snapshot/`：`dino_sscbe/runs/seed0`、`c3t/runs/seed0`、`c3t_finetune_seeds/runs/stagea0_ft123`、`multi_competitor_c3t/runs/stagea0_ft0123`、`c3t_external_cem/runs/seed0`。对应 run 根目录的 `concept_order.json` 保存 112 槽映射。

checkpoint 路径对应如下；各 checkpoint 同目录的 `training_audit.json` 已阅读核对，具体 SHA 见 [A1]/[A2]：

| 方法/种子 | checkpoint 路径（N 为表中 FT seed） |
|---|---|
| B FT0 | `dino_sscbe/runs/seed0/B/model_epoch20.pt` |
| B FT1–FT3 | `bp1_finetune_seeds/runs/stagea0_ft123/finetune_seedN/B/model_epoch20.pt` |
| C/D FT0 | `c3t/runs/seed0/{C,D}/model_epoch20.pt` |
| C/D FT1–FT3 | `c3t_finetune_seeds/runs/stagea0_ft123/finetune_seedN/{C,D}/model_epoch20.pt` |
| M FT0–FT3 | `multi_competitor_c3t/runs/stagea0_ft0123/finetune_seedN/M/model_epoch20.pt` |

B FT1–FT3 虽保存在 `bp1_finetune_seeds` 目录，读取的是已核对身份的 **B arm**；未使用该目录的 P1 方法结果。

用于核对图像顺序的既有 CSV：

- `c3t_finetune_seeds/runs/stagea0_ft123/evaluation/VAL_image_predictions.csv`
- `multi_competitor_c3t/runs/stagea0_ft0123/summary/VAL_image_predictions.csv`
- `multi_competitor_c3t/runs/stagea0_ft0123/evaluation/image_manifest.csv`
- `c3t_external_cem/runs/seed0/evaluation/VAL_manifest.csv`

以下预测文件也存在，仅确认存在，未加载；本次已有统计足够，不需从它们重新计算：

- `c3t_finetune_seeds/runs/stagea0_ft123/evaluation/VAL_predictions.npz`
- `multi_competitor_c3t/runs/stagea0_ft0123/evaluation/predictions_and_geometry.npz`
- `c3t_external_cem/runs/seed0/evaluation/VAL_predictions.npz`

## 8. 缺失项与最终回答

| 项目 | 状态/原因 |
|---|---|
| B/C/Top-1/Top-3 的 FT0–FT3 类级 Concept Accuracy | **无缺失**，16 条现有记录及保存的混淆计数完整 |
| 上述四方法的 Overall 与四种子 Mean ± sample SD | **无缺失**，与已有 n=4 汇总一致 |
| CEM Seed0 Concept Accuracy | **已保存**：92.0403% |
| CEM 四种子 Mean ± sample SD | **缺失**：只发现固定 Seed0 复现，没有 Seed1–3 同协议记录；单种子无法补出样本 SD |
| 逐图像独立概念标注下的 Concept Accuracy | 当前记录的 GT 是类级 proxy，不能从这些结果宣称已有图像级指标；不属于本次类级指标补齐结果 |

**当前能否不重新训练，直接获得 C3T Top-1、Top-3 的四种子 Concept Accuracy？能，而且无需重新进行推理或补跑实验。** 直接采用第 2 节现有记录即可。没有缺少主方法指标，因此本次无需新增离线补算脚本或 GPU 推理脚本，也不需要用户执行实验命令。
