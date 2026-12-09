# C3T 跨数据集初步实验结果（用户15分钟交付）

生成时间：2026-11-17T19:46:33+08:00。

**AwA2 主表为真实完成并评估的 FT0、固定 epoch5 单种子结果；四个方法均训练2,330次更新。** 原计划为20轮×4种子，本表不是原计划完成结果，也不提供四种子标准差。

## AwA2：相同预算的四方法初步比较

数据：AwA2 closed-set v2，50类、85概念、TRAIN29773、TRAIN-L150、VAL3700；共享已完成StageA0初始化，batch64、FP32、原Adam与原损失，FT0，各5轮。所有指标单位为%。

| 方法 | Overall Accuracy | Task Macro-F1 | Balanced Accuracy | Concept Accuracy | Concept Macro-F1 |
|---|---:|---:|---:|---:|---:|
| B：DINO-Adapter | 94.0270 | 91.8002 | 91.9904 | 87.2951 | 77.0127 |
| C：B + extra BCE | 94.0811 | 91.8593 | 92.0597 | 88.1679 | 78.2370 |
| C3T Top-1 | 94.1081 | 91.9323 | 92.1351 | 87.2207 | 76.7530 |
| C3T Top-3 | 94.0270 | 91.8135 | 91.9607 | 87.1568 | 76.7001 |

各方法n=1；Mean就是该单种子值，样本SD不可定义，不能写为0或包装成四种子均值±SD。

| 相对B的差值（百分点） | Overall | Task Macro-F1 | Concept Accuracy |
|---|---:|---:|---:|
| C：B + extra BCE − B | +0.0541 | +0.0591 | +0.8728 |
| C3T Top-1 − B | +0.0811 | +0.1320 | -0.0744 |
| C3T Top-3 − B | +0.0000 | +0.0133 | -0.1383 |

## CUB：已有完整四微调种子结果，作为原数据集参考

CUB-200-2011、VAL1198、112概念、StageA0、FT0–FT3、固定epoch20。下表为四微调种子Mean ± 样本SD（ddof=1），单位为%/百分点。其训练预算和种子数与上方AwA2初步结果不同，不能把两表合并声称相同完整实验协议。

| 方法 | Overall Accuracy | Task Macro-F1 | Balanced Accuracy | Concept Accuracy | Concept Macro-F1 |
|---|---:|---:|---:|---:|---:|
| B：DINO-Adapter | 75.7095 ± 0.2640 | 74.8079 ± 0.2561 | 76.7257 ± 0.3275 | 92.8186 ± 0.0828 | 78.4424 ± 0.1962 |
| C：B + extra BCE | 75.7513 ± 0.3885 | 74.9217 ± 0.3903 | 76.7784 ± 0.4459 | 92.9496 ± 0.0370 | 78.7187 ± 0.1207 |
| C3T Top-1 | 77.4207 ± 0.7293 | 76.2276 ± 0.9041 | 78.0471 ± 0.8167 | 92.9689 ± 0.1200 | 78.8205 ± 0.3943 |
| C3T Top-3 | 77.9633 ± 0.6134 | 76.2687 ± 0.7240 | 78.3676 ± 0.6762 | 92.9827 ± 0.0313 | 78.7578 ± 0.0196 |

## 评估口径与限制

- AwA2使用同一VAL3700，全部四个epoch5终点封存后才读取VAL。没有按验证成绩选择轮次、种子、模型或阈值，TEST未打开。
- 概念阈值固定为p≥0.5。Concept Accuracy=全部图像—概念二元判断中的正确数/(3700×85)，分母314500；包含正负标签，未用Concept F1替代。
- AwA2概念GT来自原合法TRAIN-L150得到的类级属性代理；CUB概念GT也是原预处理类级属性。它们不是逐图像概念忠实性指标。
- 此次缩短训练预算的唯一原因是用户明确提出15分钟期限，预算在任何VAL评估之前固定；未依据结果决定训练5轮。
- 原长实验已经停止，B的四个epoch20模型和C的四个约2000-update checkpoint保留；没有将其不同预算结果混入本次配对主表。

## 文件与来源

- AwA2协议：`awa2_c3t_fast/runs/deadline_ft0_e5_v15/PROVISIONAL_PROTOCOL.json`
- AwA2原始指标：`awa2_c3t_fast/runs/deadline_ft0_e5_v15/evaluation/PROVISIONAL_RESULTS.json`
- AwA2 CSV：`awa2_c3t_fast/runs/deadline_ft0_e5_v15/evaluation/PROVISIONAL_metrics_per_method.csv`
- 四方法终点封存：`awa2_c3t_fast/runs/deadline_ft0_e5_v15/PROVISIONAL_ALL_FOUR_SEALED.json`
- 初始化：`awa2_c3t_fast/runs/stagea_crop_first_v10/stagea/final_epoch100.pt`，SHA256 `287cca67f8b554c4c58ad06a964fbad0523b4eb665ac67bd32172a77acd76a90`。
- CUB B/C/Top-1：`c3t_finetune_seeds/runs/stagea0_ft123/summary/all_four_finetune_seed_metrics.csv`
- CUB Top-3：`multi_competitor_c3t/runs/stagea0_ft0123/summary/VAL_metrics.csv`
- 原长实验停止记录：`awa2_c3t_fast/runs/full_experiment_v14/STOPPED_BY_OWNER_DEADLINE.json`

| AwA2方法 | checkpoint SHA256 |
|---|---|
| B：DINO-Adapter | `9e5e0cf647f8713e79baaba0c34e94c7bea6b23f0b98615dab44ed2a0f8db874` |
| C：B + extra BCE | `20aa15061ecd0280b95d906b67fc5a787f28018e2e56b2d723a20e940c98b8cf` |
| C3T Top-1 | `47b85e018d5ced4cc142280b93e79513baa88a7cb587f538d28d4da8d968bc52` |
| C3T Top-3 | `69391de0f99c08edd3140dba9c425dab9f67714bb5fb21a17e45c84379f33a48` |

**结论范围：本次交付的是AwA2四方法、相同5轮预算的真实初步结果，以及已有CUB完整结果。能否支持最终跨数据集优势，需根据上方真实数值及其单种子/短程限制判断，不能当作四种子20轮最终结论。**
