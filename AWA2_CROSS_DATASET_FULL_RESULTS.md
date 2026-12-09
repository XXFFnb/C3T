# C3T 完整跨数据集实验结果

生成时间：2026-11-17T21:12:49+08:00。

AwA2 closed-set v2：StageA0、FT0–FT3、B/C/Top-1/Top-3各20轮、每模型9,320次更新；VAL3700，50类，85概念。所有16个固定终点完成后统一评估。单位为%，SD为样本标准差（ddof=1）。

| 方法 | Overall Accuracy | Task Macro-F1 | Balanced Accuracy | Concept Accuracy | Concept Macro-F1 |
|---|---:|---:|---:|---:|---:|
| B：DINO-Adapter | 93.7500 ± 0.1331 | 91.1419 ± 0.2496 | 90.5231 ± 0.2224 | 88.3017 ± 0.0562 | 78.2628 ± 0.0640 |
| C：B + extra BCE | 93.7838 ± 0.1480 | 91.0980 ± 0.2402 | 90.3276 ± 0.1959 | 89.1413 ± 0.0420 | 79.7178 ± 0.1507 |
| C3T Top-1 | 93.8716 ± 0.1672 | 91.0550 ± 0.1679 | 90.3479 ± 0.2895 | 87.9941 ± 0.0922 | 77.4703 ± 0.1064 |
| C3T Top-3 | 93.7770 ± 0.1929 | 90.8912 ± 0.3207 | 90.2157 ± 0.3172 | 87.7803 ± 0.0796 | 76.8682 ± 0.1636 |

## AwA2 各微调种子

| 方法 | FT种子 | Overall Accuracy | Task Macro-F1 | Balanced Accuracy | Concept Accuracy | Concept Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| B：DINO-Adapter | 0 | 93.6486 | 90.9714 | 90.4709 | 88.3517 | 78.2648 |
| B：DINO-Adapter | 1 | 93.8649 | 91.3080 | 90.7343 | 88.3176 | 78.2768 |
| B：DINO-Adapter | 2 | 93.8649 | 91.3993 | 90.6537 | 88.2210 | 78.1775 |
| B：DINO-Adapter | 3 | 93.6216 | 90.8889 | 90.2333 | 88.3167 | 78.3320 |
| C：B + extra BCE | 0 | 93.5946 | 90.7649 | 90.1586 | 89.1990 | 79.5278 |
| C：B + extra BCE | 1 | 93.9459 | 91.1362 | 90.6012 | 89.1310 | 79.6680 |
| C：B + extra BCE | 2 | 93.8378 | 91.3383 | 90.3311 | 89.1367 | 79.8169 |
| C：B + extra BCE | 3 | 93.7568 | 91.1524 | 90.2195 | 89.0986 | 79.8584 |
| C3T Top-1 | 0 | 93.7838 | 90.8661 | 90.0439 | 88.0690 | 77.5376 |
| C3T Top-1 | 1 | 94.1081 | 91.1415 | 90.6462 | 88.0779 | 77.5798 |
| C3T Top-1 | 2 | 93.8649 | 91.2406 | 90.5380 | 87.9030 | 77.3516 |
| C3T Top-1 | 3 | 93.7297 | 90.9717 | 90.1636 | 87.9266 | 77.4123 |
| C3T Top-3 | 0 | 93.5676 | 90.5541 | 89.7862 | 87.8391 | 76.8662 |
| C3T Top-3 | 1 | 93.8649 | 90.8616 | 90.2290 | 87.7488 | 76.7407 |
| C3T Top-3 | 2 | 94.0000 | 91.3264 | 90.5475 | 87.6824 | 76.7662 |
| C3T Top-3 | 3 | 93.6757 | 90.8225 | 90.2999 | 87.8509 | 77.0999 |

## CUB 已有四种子结果

CUB-200-2011、StageA0、FT0–FT3、20轮、VAL1198、112概念；直接汇总已有结果。

| 方法 | Overall Accuracy | Task Macro-F1 | Balanced Accuracy | Concept Accuracy | Concept Macro-F1 |
|---|---:|---:|---:|---:|---:|
| B：DINO-Adapter | 75.7095 ± 0.2640 | 74.8079 ± 0.2561 | 76.7257 ± 0.3275 | 92.8186 ± 0.0828 | 78.4424 ± 0.1962 |
| C：B + extra BCE | 75.7513 ± 0.3885 | 74.9217 ± 0.3903 | 76.7784 ± 0.4459 | 92.9496 ± 0.0370 | 78.7187 ± 0.1207 |
| C3T Top-1 | 77.4207 ± 0.7293 | 76.2276 ± 0.9041 | 78.0471 ± 0.8167 | 92.9689 ± 0.1200 | 78.8205 ± 0.3943 |
| C3T Top-3 | 77.9633 ± 0.6134 | 76.2687 ± 0.7240 | 78.3676 ± 0.6762 | 92.9827 ± 0.0313 | 78.7578 ± 0.0196 |

## 评估协议及来源

- 原先的5轮单种子结果保留为初步结果，本报告仅汇总固定20轮全部四种子的结果。
- 训练方案、损失、优化器、样本顺序、FP32精度及终点均沿用中断前的完整实验；未依据初步VAL成绩调整训练。
- Concept Accuracy为所有图像与概念二元判断的正确率，阈值p≥0.5；AwA2分母3700×85=314500。概念标签为TRAIN-L150推导的类级属性代理。
- Concept Accuracy与Concept Macro-F1分别报告。TEST未打开。
- AwA2原始指标：`awa2_c3t_fast/runs/full_experiment_v14/evaluation/RESULTS.json`。
- AwA2各种子CSV：`awa2_c3t_fast/runs/full_experiment_v14/evaluation/metrics_per_seed.csv`。
- AwA2均值与样本SD：`awa2_c3t_fast/runs/full_experiment_v14/evaluation/metrics_mean_sample_std.csv`。
- AwA2配对差值统计：`awa2_c3t_fast/runs/full_experiment_v14/evaluation/paired_mean_sample_std.csv`。
- AwA2评估完成及哈希：`awa2_c3t_fast/runs/full_experiment_v14/evaluation/COMPLETE.json`。
- CUB来源：`c3t_finetune_seeds/runs/stagea0_ft123/summary/all_four_finetune_seed_metrics.csv`。
- CUB来源：`multi_competitor_c3t/runs/stagea0_ft0123/summary/VAL_metrics.csv`。
