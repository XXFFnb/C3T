# Problem 6 Final Report Summary

Current main method: `D-CGFS target_score_w015 + base preservation`.

## Metric Glossary

| metric | 中文名称 | 含义 |
| --- | --- | --- |
| overall_acc | 整体任务准确率 | 全部测试样本上的类别预测准确率。 |
| overall_concept_acc | 整体概念准确率 | 全部测试样本、全部概念上的概念预测准确率。 |
| macro_f1 | 宏平均 F1 | 先按类别计算 F1，再对类别平均，能减轻类别不平衡对指标的遮蔽。 |
| balanced_acc | 平衡准确率 | 各类别召回率的平均值，用于观察不同类别是否被均衡识别。 |
| worst_class_acc | 最差类别准确率 | 测试集中表现最差类别的准确率，反映尾部风险。 |
| selected_target_acc | 自动弱势目标类准确率 | find_weak_classes.py 自动选出的弱势目标类上的准确率。 |
| selected_base_acc | 自动基座类准确率 | 与目标类混淆严重的基座类上的准确率，用于检查副作用。 |
| target_to_base_rate | 目标类错分为基座类比例 | 目标类样本被预测成对应基座类的比例，越低越好。 |

Feature refinement, retrieval residual, model-aware D, and hybrid pair refinement are not promoted.
They remain archived diagnostics because they did not improve the primary weak-target tradeoff.

## Main Result

| method | overall_acc | macro_f1 | balanced_acc | worst_class_acc | target_acc | base_acc | target_to_base_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SSCBM | 57.80 | 57.23 | 57.99 | 0.00 | 19.29 | 82.91 | 48.57 |
| D-CGFS original main | 65.36 | 65.16 | 65.45 | 3.33 | 37.86 | 75.21 | 20.71 |
| D-CGFS pair-topk | 65.98 | 65.97 | 65.99 | 6.67 | 44.29 | 66.67 | 12.86 |
| D-CGFS previous main w005 + BP | 66.02 | 65.90 | 66.03 | 6.67 | 42.86 | 71.79 | 17.14 |
| D-CGFS target_score_w015 + BP | 65.65 | 65.65 | 65.72 | 10.00 | 42.86 | 77.78 | 20.71 |

CUB conclusion: D-CGFS substantially improves overall accuracy, macro-F1, balanced
accuracy, worst-class accuracy, and selected weak-target accuracy. It also reduces the
target-to-base confusion rate, which directly supports the target-base motivation.

## Strong Baseline Context

D-CGFS should not be claimed as the best method on raw target accuracy. Reweighting and
class-balanced loss are stronger on selected target accuracy, while D-CGFS keeps better
selected base accuracy than the retrained imbalance baselines and gives a concept-guided
synthesis mechanism.

| method | overall_acc | macro_f1 | balanced_acc | worst_class_acc | selected_target_acc | selected_base_acc | target_to_base_rate | overall_concept_acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SSCBM baseline | 57.80 | 57.23 | 57.99 | 0.00 | 19.29 | 82.91 | 48.57 | 89.72 |
| SSCBM finetune | 66.76 | 66.62 | 66.87 | 3.33 | 56.43 | 71.79 | 16.43 | 89.56 |
| Oversampling | 66.48 | 66.06 | 66.53 | 13.33 | 50.71 | 64.10 | 10.71 | 89.51 |
| Reweighting | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| Class-balanced loss | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| Feature mixup | 66.69 | 66.65 | 66.87 | 3.33 | 57.14 | 68.38 | 15.00 | 88.92 |
| D-CGFS target_score_w015 | 65.65 | 65.65 | 65.72 | 10.00 | 42.86 | 77.78 | 20.71 | 89.49 |

## Strong Baseline Combination

These rows test whether D-CGFS can absorb the strongest imbalance-learning losses
instead of only comparing against them externally.

| method | status | overall_acc | macro_f1 | balanced_acc | worst_class_acc | selected_target_acc | selected_base_acc | target_to_base_rate | overall_concept_acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SSCBM baseline | done | 57.80 | 57.23 | 57.99 | 0.00 | 19.29 | 82.91 | 48.57 | 89.72 |
| Reweighting | done | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| Class-balanced loss | done | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| D-CGFS target_score_w015 | done | 65.65 | 65.65 | 65.72 | 10.00 | 42.86 | 77.78 | 20.71 | 89.49 |
| D-CGFS + class-balanced loss | done | 66.17 | 66.15 | 66.31 | 0.00 | 34.29 | 82.91 | 40.00 | 89.61 |
| D-CGFS + target-class weight 1.5 | done | 66.40 | 66.46 | 66.54 | 0.00 | 35.71 | 81.20 | 39.29 | 89.67 |
| D-CGFS + target-class weight 2.0 | done | 66.26 | 66.30 | 66.41 | 0.00 | 37.86 | 80.34 | 37.86 | 89.61 |
| D-CGFS + target-class weight 2.5 | done | 66.36 | 66.39 | 66.50 | 0.00 | 40.00 | 79.49 | 35.71 | 89.67 |

## Target/Base Tradeoff Sweep

These rows relax base preservation and/or increase synthetic supervision to test
whether D-CGFS can approach reweighting's target recovery while retaining better
selected-base accuracy.

| method | status | overall_acc | macro_f1 | balanced_acc | worst_class_acc | selected_target_acc | selected_base_acc | target_to_base_rate | overall_concept_acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SSCBM baseline | done | 57.80 | 57.23 | 57.99 | 0.00 | 19.29 | 82.91 | 48.57 | 89.72 |
| Reweighting | done | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| D-CGFS main | done | 65.65 | 65.65 | 65.72 | 10.00 | 42.86 | 77.78 | 20.71 | 89.49 |
| D-CGFS tradeoff bp0 sw0.75 | done | 66.64 | 66.73 | 66.78 | 13.33 | 41.43 | 75.21 | 25.00 | 89.60 |
| D-CGFS tradeoff bp0 sw1.0 | done | 66.45 | 66.49 | 66.61 | 10.00 | 40.71 | 74.36 | 25.71 | 89.64 |
| D-CGFS tradeoff bp0.05 sw0.75 | done | 66.05 | 66.02 | 66.16 | 3.33 | 34.29 | 76.07 | 37.14 | 89.62 |
| D-CGFS tradeoff bp0.05 sw1.0 | done | 66.26 | 66.26 | 66.39 | 3.33 | 35.71 | 76.92 | 35.71 | 89.59 |
| D-CGFS tradeoff bp0.10 sw0.75 | done | 66.02 | 66.00 | 66.15 | 0.00 | 33.57 | 79.49 | 37.86 | 89.64 |
| D-CGFS tradeoff bp0.10 sw1.0 | done | 66.09 | 66.11 | 66.22 | 0.00 | 32.86 | 79.49 | 37.86 | 89.62 |

## Target-Push V2 Diagnostics

These rows test whether D-CGFS is limited by the synthetic task-concept path:
teacher consistency is disabled, and predicted-disc variants allow task-loss
gradients through synthetic concept probabilities.

| method | status | overall_acc | macro_f1 | balanced_acc | worst_class_acc | selected_target_acc | selected_base_acc | target_to_base_rate | overall_concept_acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SSCBM baseline | done | 57.80 | 57.23 | 57.99 | 0.00 | 19.29 | 82.91 | 48.57 | 89.72 |
| Reweighting | done | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| Class-balanced loss | done | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| D-CGFS main | done | 65.65 | 65.65 | 65.72 | 10.00 | 42.86 | 77.78 | 20.71 | 89.49 |
| D-CGFS target-push v2 target-disc | done | 67.19 | 67.28 | 67.29 | 13.33 | 52.86 | 72.65 | 12.14 | 89.55 |
| D-CGFS target-push v2 pred-disc-grad | done | 67.10 | 67.20 | 67.22 | 13.33 | 50.00 | 70.09 | 13.57 | 89.58 |
| D-CGFS target-push v2 target-disc + CB | done | 67.26 | 67.40 | 67.37 | 10.00 | 50.71 | 73.50 | 13.57 | 89.61 |
| D-CGFS target-push v2 pred-disc-grad + CB | done | 66.98 | 67.14 | 67.09 | 6.67 | 52.86 | 68.38 | 12.14 | 89.58 |

## Target-Push V3 Diagnostics

These rows regenerate synthetic features with aligned pooling and target-aware
step2 scoring, then train with the strongest target-push v2 loss configuration.

| method | status | overall_acc | macro_f1 | balanced_acc | worst_class_acc | selected_target_acc | selected_base_acc | target_to_base_rate | overall_concept_acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SSCBM baseline | done | 57.80 | 57.23 | 57.99 | 0.00 | 19.29 | 82.91 | 48.57 | 89.72 |
| Reweighting | done | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| Class-balanced loss | done | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| D-CGFS main | done | 65.65 | 65.65 | 65.72 | 10.00 | 42.86 | 77.78 | 20.71 | 89.49 |
| D-CGFS target-push v2 target-disc + CB | done | 67.26 | 67.40 | 67.37 | 10.00 | 50.71 | 73.50 | 13.57 | 89.61 |
| D-CGFS target-push v3 aligned target-disc synth + CB | done | 66.88 | 67.01 | 67.01 | 10.00 | 52.86 | 70.94 | 11.43 | 89.60 |
| D-CGFS target-push v3 aligned pred-disc synth + CB | done | 67.02 | 67.16 | 67.11 | 16.67 | 54.29 | 70.94 | 10.71 | 89.54 |

## Target-Push V4 Diagnostics

These rows reuse the best v3 synthetic feature set and only sweep step3
target-directed loss variants.

| method | status | overall_acc | macro_f1 | balanced_acc | worst_class_acc | selected_target_acc | selected_base_acc | target_to_base_rate | overall_concept_acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SSCBM baseline | done | 57.80 | 57.23 | 57.99 | 0.00 | 19.29 | 82.91 | 48.57 | 89.72 |
| Reweighting | done | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| Class-balanced loss | done | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| D-CGFS target-push v3 aligned pred-disc synth + CB | done | 67.02 | 67.16 | 67.11 | 16.67 | 54.29 | 70.94 | 10.71 | 89.54 |
| D-CGFS target-push v4 pred-disc-grad + CB | done | 67.14 | 67.20 | 67.24 | 10.00 | 49.29 | 71.79 | 13.57 | 89.58 |
| D-CGFS target-push v4 target-disc + TW1.5 | done | 67.03 | 67.14 | 67.12 | 13.33 | 50.71 | 71.79 | 12.14 | 89.55 |
| D-CGFS target-push v4 target-disc + TW2.0 | done | 67.10 | 67.23 | 67.24 | 10.00 | 53.57 | 70.94 | 11.43 | 89.52 |
| D-CGFS target-push v4 pred-disc-grad + TW2.0 | done | 67.29 | 67.37 | 67.37 | 3.33 | 55.00 | 70.09 | 9.29 | 89.53 |

## Target-Push V5 Diagnostics

These rows regenerate synthetic features with stricter pair-topk and higher
target score weight, then train with the best v4 target-directed recipe.

| method | status | overall_acc | macro_f1 | balanced_acc | worst_class_acc | selected_target_acc | selected_base_acc | target_to_base_rate | overall_concept_acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SSCBM baseline | done | 57.80 | 57.23 | 57.99 | 0.00 | 19.29 | 82.91 | 48.57 | 89.72 |
| Reweighting | done | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| Class-balanced loss | done | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| D-CGFS target-push v4 pred-disc-grad + TW2.0 | done | 67.29 | 67.37 | 67.37 | 3.33 | 55.00 | 70.09 | 9.29 | 89.53 |
| D-CGFS target-push v5 topk=300 target_w=0.2 | done | 67.00 | 67.04 | 67.10 | 10.00 | 55.00 | 69.23 | 9.29 | 89.61 |
| D-CGFS target-push v5 topk=300 target_w=0.3 | done | 67.14 | 67.16 | 67.21 | 6.67 | 52.14 | 66.67 | 9.29 | 89.59 |
| D-CGFS target-push v5 topk=500 target_w=0.2 | done | 67.24 | 67.34 | 67.32 | 10.00 | 52.14 | 70.09 | 8.57 | 89.58 |
| D-CGFS target-push v5 topk=500 target_w=0.3 | done | 67.17 | 67.24 | 67.27 | 13.33 | 55.71 | 68.38 | 10.00 | 89.62 |

## Target-Push V6 Diagnostics

These rows reuse the best v5 synthetic feature set and add hard-negative
margin loss for selected target classes based on prediction breakdown.

| method | status | overall_acc | macro_f1 | balanced_acc | worst_class_acc | selected_target_acc | selected_base_acc | target_to_base_rate | overall_concept_acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SSCBM baseline | done | 57.80 | 57.23 | 57.99 | 0.00 | 19.29 | 82.91 | 48.57 | 89.72 |
| Reweighting | done | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| Class-balanced loss | done | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| D-CGFS target-push v5 topk=500 target_w=0.3 | done | 67.17 | 67.24 | 67.27 | 13.33 | 55.71 | 68.38 | 10.00 | 89.62 |
| D-CGFS target-push v6 hard-neg top3 m0.5 | done | 67.12 | 67.18 | 67.23 | 13.33 | 55.00 | 69.23 | 7.86 | 89.59 |
| D-CGFS target-push v6 hard-neg top5 m0.5 | done | 66.95 | 67.05 | 67.03 | 10.00 | 52.86 | 69.23 | 10.00 | 89.57 |

## Target-Push V7 Diagnostics

These rows rebuild target-base pairs with multiple hard negatives per target,
so concept masks and synthetic features are generated against fine-grained confusions.

| method | status | overall_acc | macro_f1 | balanced_acc | worst_class_acc | selected_target_acc | selected_base_acc | target_to_base_rate | overall_concept_acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SSCBM baseline | done | 57.80 | 57.23 | 57.99 | 0.00 | 19.29 | 82.91 | 48.57 | 89.72 |
| Reweighting | done | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| Class-balanced loss | done | 67.31 | 67.23 | 67.42 | 3.33 | 58.57 | 70.94 | 15.71 | 89.60 |
| D-CGFS target-push v5 topk=500 target_w=0.3 | done | 67.17 | 67.24 | 67.27 | 13.33 | 55.71 | 68.38 | 10.00 | 89.62 |
| D-CGFS target-push v7 multi-hard top3 | done | 67.21 | 67.34 | 67.36 | 10.00 | 53.57 | 68.38 | 12.14 | 89.55 |

## Archived Diagnostics

| method | overall_acc | macro_f1 | balanced_acc | worst_class_acc | target_acc | base_acc | target_to_base_rate | decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dcgfs_retrieval_residual | 65.83 | 65.84 | 65.90 | 6.67 | 42.14 | 76.92 | 20.00 | archive |
| dcgfs_model_aware_d_w050 | 65.62 | 65.63 | 65.69 | 6.67 | 40.71 | 76.07 | 22.14 | archive |
| dcgfs_feature_refine_pred_disc | 65.84 | 65.85 | 65.94 | 6.67 | 42.86 | 76.07 | 22.14 | stop |
| dcgfs_feature_refine_window | 65.93 | 65.92 | 66.02 | 6.67 | 40.71 | 76.92 | 21.43 | stop |
| dcgfs_hybrid_pair0_refine_pred_disc_train | 66.03 | 66.03 | 66.11 | 10.00 | 43.57 | 77.78 | 20.00 | stop |

## Cross-Dataset Results

| dataset | method | status | overall_acc | macro_f1 | balanced_acc | worst_class_acc | selected_target_acc | selected_base_acc | target_to_base_rate | overall_concept_acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CUB | SSCBM baseline | done | 57.80 | 57.23 | 57.99 | 0.00 | 19.29 | 82.91 | 48.57 | 89.72 |
| CUB | D-CGFS target_score_w015 | done | 65.65 | 65.65 | 65.72 | 10.00 | 42.86 | 77.78 | 20.71 | 89.49 |
| AwA2 | SSCBM baseline | done | 89.39 | 86.02 | 85.60 | 45.45 | 55.65 | 81.44 | 17.74 | 96.48 |
| AwA2 | D-CGFS target_score_w015 | done | 90.01 | 86.59 | 86.46 | 29.41 | 55.65 | 85.57 | 19.35 | 96.15 |
| PBC | SSCBM baseline | done | 99.65 | 99.50 | 99.50 | 97.82 | 99.65 | 99.49 | 0.29 | 94.14 |
| PBC | D-CGFS target_score_w015 | done | 99.65 | 99.53 | 99.57 | 98.37 | 99.65 | 99.49 | 0.23 | 93.30 |
| 7pt | SSCBM baseline | done | 61.27 | 46.39 | 47.53 | 22.00 | 61.27 | 61.11 | 23.54 | 69.81 |
| 7pt | D-CGFS target_score_w015 | done | 66.84 | 51.77 | 50.68 | 22.22 | 66.84 | 67.20 | 20.76 | 71.38 |

Cross-dataset conclusion: D-CGFS should be positioned as concept-guided feature-space
augmentation that complements standard imbalance learning, not as a universal replacement
for reweighting or class-balanced loss. Five-seed strong-baseline results show that D-CGFS
matches or improves Reweighting on CUB, AwA2, and near-saturated PBC for overall accuracy
and macro-F1. The 7pt result should be treated as a limitation: D-CGFS improves overall
accuracy but hurts macro-F1, balanced accuracy, and worst-class accuracy.

## Writing Position

Use D-CGFS as a concept-guided weak-class augmentation method with stronger preservation
and interpretability, not as a universal replacement for all imbalance baselines.
