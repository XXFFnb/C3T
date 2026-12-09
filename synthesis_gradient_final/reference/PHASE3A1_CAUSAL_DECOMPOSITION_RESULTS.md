# Phase 3A.1 Causal Decomposition Results: CUB

## Scope and comparison contract

Diagnosis and repaired-path controls only. No Phase 3B, new selector, margin loss, adaptive gate, quality score, or imbalance strategy.
All controls use aligned_pool + on_the_fly, identical ordered physical source rows, labels, per-pair synthetic counts, training budget, base preservation, evaluation pairs and splits. Historical retained quality scores are provenance only, never re-used for selection.
Random Concept changes D and recomputes localization with the existing baseline heatmaps. Random Pair randomizes the guidance base class/prototype and re-applies the existing GT-gap selector on fixed physical sources; it is NOT a physical source-pair randomization. This definition preserves the exact-source-row requirement.
Generic Mix removes concept guidance: empty D, constant existing gate, random same-active-area masks, unchanged base contexts, and disabled synthetic concept/prototype supervision. Task/distribution/original/base-preservation losses and all budgets remain fixed. This contrast measures the guidance bundle, not selector alone. Other controls retain the same GT prototype loss; Random Concept therefore remains partially class-prototype guided.
No Localization changes only the spatial masks to ones; D, gates, transported contexts and losses stay unchanged.

| seed | control | synthetic_count | pairs | epochs | optimizer_steps | original_seen | synthetic_seen |
|---|---|---|---|---|---|---|---|
| 0 | selected_concept | 2007 | 5 | 20 | 1480 | 94720 | 23680 |
| 0 | random_concept | 2007 | 5 | 20 | 1480 | 94720 | 23680 |
| 0 | random_pair | 2007 | 5 | 20 | 1480 | 94720 | 23680 |
| 0 | generic_mix | 2007 | 5 | 20 | 1480 | 94720 | 23680 |
| 0 | no_localization | 2007 | 5 | 20 | 1480 | 94720 | 23680 |
| 1 | selected_concept | 2500 | 5 | 20 | 1480 | 94720 | 23680 |
| 1 | random_concept | 2500 | 5 | 20 | 1480 | 94720 | 23680 |
| 1 | random_pair | 2500 | 5 | 20 | 1480 | 94720 | 23680 |
| 1 | generic_mix | 2500 | 5 | 20 | 1480 | 94720 | 23680 |
| 1 | no_localization | 2500 | 5 | 20 | 1480 | 94720 | 23680 |
| 2 | selected_concept | 2185 | 5 | 20 | 1480 | 94720 | 23680 |
| 2 | random_concept | 2185 | 5 | 20 | 1480 | 94720 | 23680 |
| 2 | random_pair | 2185 | 5 | 20 | 1480 | 94720 | 23680 |
| 2 | generic_mix | 2185 | 5 | 20 | 1480 | 94720 | 23680 |
| 2 | no_localization | 2185 | 5 | 20 | 1480 | 94720 | 23680 |
| 3 | selected_concept | 2500 | 5 | 20 | 1480 | 94720 | 23680 |
| 3 | random_concept | 2500 | 5 | 20 | 1480 | 94720 | 23680 |
| 3 | random_pair | 2500 | 5 | 20 | 1480 | 94720 | 23680 |
| 3 | generic_mix | 2500 | 5 | 20 | 1480 | 94720 | 23680 |
| 3 | no_localization | 2500 | 5 | 20 | 1480 | 94720 | 23680 |
| 4 | selected_concept | 2490 | 5 | 20 | 1480 | 94720 | 23680 |
| 4 | random_concept | 2490 | 5 | 20 | 1480 | 94720 | 23680 |
| 4 | random_pair | 2490 | 5 | 20 | 1480 | 94720 | 23680 |
| 4 | generic_mix | 2490 | 5 | 20 | 1480 | 94720 | 23680 |
| 4 | no_localization | 2490 | 5 | 20 | 1480 | 94720 | 23680 |

## ΔM reconciliation

| seed | synthetic_rows | full_route_delta_mean | full_route_delta_sum |
|---|---|---|---|
| 0 | 2007 | 24.595005 | 49362.175063 |
| 1 | 2500 | 22.650048 | 56625.121192 |
| 2 | 2185 | 20.426472 | 44631.841004 |
| 3 | 2500 | 18.475268 | 46188.170675 |
| 4 | 2490 | 26.533234 | 66067.753527 |

Seed-equal mean = **22.536006**; synthetic-row-weighted mean = **22.502573**. Unequal counts caused 22.536006 versus 22.502573; neither checkpoint nor margin definition differs. All cross-seed mechanism summaries below use within-seed row means followed by equal weighting of five seeds. Standard deviation is ddof=1.

## Within-checkpoint margin decomposition

Let R = real-base native margin, C = base feature + mixed context + fixed base probabilities, P = base feature + mixed context + spatially predicted probabilities, F = fused feature + mixed context + spatially predicted probabilities. Exact telescoping: F−R = (C−R) + (P−C) + (F−P). These are context transport, concept-route switch, and fusion-only effects respectively. Context and prediction effects depend on the shared current c2y head; the factorial audit below separates learned module changes and their interactions.
The fixed-base route fixes both base contexts and native base probabilities. The synthetic/current route uses mixed contexts and predicted probabilities. Feeding the base feature the probabilities predicted from the fused feature is additionally measured to distinguish the direct feature edge from the feature→probability edge. Each audit numerically checks canonical-forward equality, fixed-route invariance and telescoping closure.

| run | epoch | real_base_margin | base_mixed_fixed_margin | base_mixed_predicted_margin | base_with_fused_probabilities_margin | fused_fixed_base_route_margin | fused_mixed_fixed_margin | fused_mixed_predicted_margin | real_target_margin | context_only_delta | prediction_route_delta | fusion_only_delta | full_route_delta | feature_context_interaction | fixed_route_feature_delta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| historical_v2 | 0 | -9.235412 | -9.223129 | -6.220766 | -6.342041 | -9.235412 | -9.223129 | -6.342041 | 10.655740 | 0.012283 | 3.002363 | -0.121274 | 2.893371 | -0.008193 | 0.000000 |
| historical_v2 | 20 | -9.032751 | -8.134854 | 13.784233 | 13.338153 | -9.032751 | -8.134854 | 13.338153 | 10.474509 | 0.897897 | 21.919088 | -0.446080 | 22.370904 | 0.680615 | 0.000000 |
| historical_v3 | 0 | -9.235412 | -9.223129 | -6.220766 | -6.404616 | -9.235412 | -9.223129 | -6.404616 | 10.655740 | 0.012283 | 3.002363 | -0.183850 | 2.830795 | -0.028987 | 0.000000 |
| historical_v3 | 20 | -9.037788 | -8.132386 | 13.920356 | 13.498218 | -9.037788 | -8.132386 | 13.498218 | 10.664205 | 0.905401 | 22.052742 | -0.422138 | 22.536006 | 0.663987 | 0.000000 |

## Module-swap attribution

32 initial/final state coalitions swap backbone (including BN buffers), spatial FC, context generators, probability generators, and c2y. Exact Shapley values allocate interaction effects and reconstruct the change from baseline to final; they do not uniquely explain the absolute final margin. This bounded audit uses the first retained source row per pair per seed and is not the all-sample mean. Only inactive training-criterion buffers loss_concept_labeled.weight and loss_concept_unlabeled.weight may be excluded from checkpoint schema matching; all forward keys, shapes and dtypes remain strictly checked. Pre-fix route audits are reused only for the explicitly recognized code hash with unchanged measurement functions and matching result/checkpoint/metadata/model/fusion hashes.

| metric | module | shapley_change |
|---|---|---|
| base_spatial_feature_norm | c2y_model | 0.000000 |
| base_spatial_feature_norm | concept_context_generators | 0.000000 |
| base_spatial_feature_norm | concept_prob_generators | 0.000000 |
| base_spatial_feature_norm | fc | 32.967457 |
| base_spatial_feature_norm | pre_concept_model | -0.059561 |
| full_route_delta | c2y_model | 1.091537 |
| full_route_delta | concept_context_generators | 10.003503 |
| full_route_delta | concept_prob_generators | 0.007759 |
| full_route_delta | fc | 8.658133 |
| full_route_delta | pre_concept_model | -0.046483 |
| fusion_only_delta | c2y_model | -0.089021 |
| fusion_only_delta | concept_context_generators | 0.022325 |
| fusion_only_delta | concept_prob_generators | 0.000073 |
| fusion_only_delta | fc | -0.256841 |
| fusion_only_delta | pre_concept_model | 0.013872 |
| synthetic_feature_norm | c2y_model | 0.000000 |
| synthetic_feature_norm | concept_context_generators | 0.000000 |
| synthetic_feature_norm | concept_prob_generators | 0.000000 |
| synthetic_feature_norm | fc | 22.893790 |
| synthetic_feature_norm | pre_concept_model | -0.025111 |

## Feature norm tracing

Norms are per-sample flattened L2 (not per-channel or batch norms). Concept-prototype distances are in probability space; spatial distances are explicitly prefixed spatial_. They must not be conflated.
The saved training trajectories are new unchanged-budget reruns, not recovered historical snapshots. Final state fidelity is checked tensor-by-tensor; differing reruns cannot establish the exact historical trajectory. Historical endpoint decomposition is separately measured on the original checkpoints.

| seed | run | identical_final_state | changed_tensors | max_absolute_tensor_change |
|---|---|---|---|---|
| 0 | trace_v2 | True | 0 | 0.000000 |
| 0 | selected_concept | True | 0 | 0.000000 |
| 1 | trace_v2 | True | 0 | 0.000000 |
| 1 | selected_concept | True | 0 | 0.000000 |
| 2 | trace_v2 | True | 0 | 0.000000 |
| 2 | selected_concept | True | 0 | 0.000000 |
| 3 | trace_v2 | True | 0 | 0.000000 |
| 3 | selected_concept | True | 0 | 0.000000 |
| 4 | trace_v2 | True | 0 | 0.000000 |
| 4 | selected_concept | True | 0 | 0.000000 |

| run | epoch | base_pre_projection_norm | base_spatial_feature_norm | target_localized_feature_norm | target_pooled_feature_norm | synthetic_feature_norm | spatial_fc_output_norm | fc_weight_norm | fc_bias_norm | fc_linear_component_norm | fc_bias_component_norm | unmodified_outside_norm | normalized_fusion_region_norm | fusion_cross_term | prediction_context_embedding_norm | synthetic_task_embedding_norm | synthetic_concept_probability_mean | synthetic_concept_probability_std | synthetic_concept_probability_fraction_below_005 | synthetic_concept_probability_fraction_above_095 | synthetic_task_logit_norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| selected_concept | 0 | 411.842637 | 27.709584 | 11.372929 | 1.781471 | 24.736516 | 27.709584 | 2.493290 | 0.196562 | 27.071563 | 1.965620 | 23.058861 | 6.335997 | 40.517431 | 58.094746 | 66.691336 | 0.066460 | 0.082497 | 0.611297 | 0.000000 | 63.569138 |
| selected_concept | 1 | 409.546211 | 39.584895 | 18.177015 | 3.699819 | 32.401758 | 39.584895 | 2.496382 | 0.195065 | 39.388262 | 1.950654 | 29.939205 | 6.335997 | 114.611735 | 61.811774 | 73.978361 | 0.350628 | 0.337650 | 0.286907 | 0.075231 | 67.319220 |
| selected_concept | 5 | 409.492748 | 45.263068 | 20.838960 | 4.456758 | 36.677844 | 45.263068 | 2.498491 | 0.195376 | 44.998891 | 1.953763 | 34.071067 | 6.335997 | 145.908081 | 61.449606 | 72.792399 | 0.325586 | 0.358640 | 0.364259 | 0.108633 | 73.039427 |
| selected_concept | 10 | 412.443433 | 51.487481 | 23.672823 | 5.234943 | 41.466999 | 51.487481 | 2.501301 | 0.196109 | 51.120146 | 1.961085 | 38.778858 | 6.335997 | 177.547372 | 61.676938 | 70.314742 | 0.277171 | 0.362907 | 0.482464 | 0.110750 | 75.055788 |
| selected_concept | 20 | 411.324829 | 62.005409 | 28.630725 | 6.487744 | 49.014949 | 62.005409 | 2.506834 | 0.197137 | 61.540616 | 1.971372 | 46.254091 | 6.335997 | 225.396177 | 61.188075 | 68.652959 | 0.249673 | 0.368665 | 0.565212 | 0.120892 | 77.750148 |
| trace_v2 | 0 | 411.842637 | 27.709584 | 11.372929 | 1.781471 | 25.505921 | 27.709584 | 2.493290 | 0.196562 | 27.071563 | 1.965620 | 23.058861 | 6.335997 | 79.211439 | 58.094746 | 66.395150 | 0.072636 | 0.085765 | 0.575283 | 0.000000 | 63.158804 |
| trace_v2 | 1 | 409.546211 | 39.881007 | 18.363340 | 3.744903 | 32.927831 | 39.881007 | 2.496455 | 0.195010 | 39.689328 | 1.950099 | 30.099632 | 6.335997 | 139.241854 | 61.915896 | 74.236674 | 0.355006 | 0.337606 | 0.279068 | 0.077372 | 67.620644 |
| trace_v2 | 5 | 409.492748 | 46.318100 | 21.416690 | 4.610061 | 37.667347 | 46.318100 | 2.498769 | 0.195410 | 46.035936 | 1.954098 | 34.803684 | 6.335997 | 169.012918 | 61.564970 | 72.703266 | 0.322823 | 0.359902 | 0.374436 | 0.109026 | 73.093858 |
| trace_v2 | 10 | 412.443433 | 52.860849 | 24.467918 | 5.433122 | 42.569571 | 52.860849 | 2.501652 | 0.196134 | 52.472176 | 1.961340 | 39.697272 | 6.335997 | 198.165883 | 61.858889 | 70.431608 | 0.275745 | 0.364226 | 0.487270 | 0.112680 | 75.184424 |
| trace_v2 | 20 | 411.324829 | 63.880002 | 29.780462 | 6.757799 | 50.350378 | 63.880002 | 2.507580 | 0.197149 | 63.394838 | 1.971490 | 47.466416 | 6.335997 | 244.505063 | 61.270066 | 68.751531 | 0.249632 | 0.370173 | 0.568704 | 0.122180 | 77.786160 |

Full context norms, probability vectors/quantiles/saturation, base/target logit norms and FC cross terms are retained in routes_norms_*.csv. The audit checks ||fused||² = ||outside||² + ||normalized region||² + 2⟨outside,region⟩; masks may be soft. Module swaps quantify FC versus backbone/BN contributions to the norm change rather than assuming norm growth is generated by the normalized injected region.

Parameter and BN-buffer state trace (five-seed means):

| run | epoch | module | parameter_l2 | parameter_change_l2 | buffer_change_l2 | bn_running_mean_l2 | bn_running_var_l2 |
|---|---|---|---|---|---|---|---|
| selected_concept | 0 | c2y_model | 18.126620 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 0 | concept_context_generators | 51.726861 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 0 | concept_prob_generators | 2.483834 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 0 | fc | 2.501295 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 0 | pre_concept_model | 105.551236 | 0.000000 | 0.000000 | 86.314976 | 108.839737 |
| selected_concept | 1 | c2y_model | 18.213365 | 1.003401 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 1 | concept_context_generators | 51.767929 | 2.524620 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 1 | concept_prob_generators | 2.480728 | 0.008878 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 1 | fc | 2.504261 | 0.141468 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 1 | pre_concept_model | 105.551236 | 0.000000 | 888.005521 | 86.379444 | 109.407326 |
| selected_concept | 5 | c2y_model | 18.401990 | 1.899528 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 5 | concept_context_generators | 51.885599 | 4.164000 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 5 | concept_prob_generators | 2.468777 | 0.022260 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 5 | fc | 2.506389 | 0.170356 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 5 | pre_concept_model | 105.551236 | 0.000000 | 4440.001122 | 86.292418 | 108.656286 |
| selected_concept | 10 | c2y_model | 18.575889 | 2.575836 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 10 | concept_context_generators | 52.051221 | 5.537416 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 10 | concept_prob_generators | 2.457208 | 0.035028 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 10 | fc | 2.509249 | 0.197078 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 10 | pre_concept_model | 105.551236 | 0.000000 | 8880.000552 | 86.308518 | 108.882793 |
| selected_concept | 20 | c2y_model | 18.857882 | 3.532802 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 20 | concept_context_generators | 52.392263 | 7.565508 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 20 | concept_prob_generators | 2.440041 | 0.055211 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 20 | fc | 2.514848 | 0.244970 | 0.000000 | 0.000000 | 0.000000 |
| selected_concept | 20 | pre_concept_model | 105.551236 | 0.000000 | 17760.000294 | 86.346581 | 109.146784 |
| trace_v2 | 0 | c2y_model | 18.126620 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 0 | concept_context_generators | 51.726861 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 0 | concept_prob_generators | 2.483834 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 0 | fc | 2.501295 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 0 | pre_concept_model | 105.551236 | 0.000000 | 0.000000 | 86.314976 | 108.839737 |
| trace_v2 | 1 | c2y_model | 18.213459 | 1.005698 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 1 | concept_context_generators | 51.768590 | 2.537984 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 1 | concept_prob_generators | 2.480870 | 0.008936 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 1 | fc | 2.504329 | 0.144971 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 1 | pre_concept_model | 105.551236 | 0.000000 | 888.005521 | 86.379444 | 109.407326 |
| trace_v2 | 5 | c2y_model | 18.401455 | 1.899584 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 5 | concept_context_generators | 51.886184 | 4.170855 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 5 | concept_prob_generators | 2.468904 | 0.022204 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 5 | fc | 2.506669 | 0.177127 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 5 | pre_concept_model | 105.551236 | 0.000000 | 4440.001122 | 86.292418 | 108.656286 |
| trace_v2 | 10 | c2y_model | 18.575172 | 2.575465 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 10 | concept_context_generators | 52.052823 | 5.550909 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 10 | concept_prob_generators | 2.457215 | 0.035129 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 10 | fc | 2.509602 | 0.205381 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 10 | pre_concept_model | 105.551236 | 0.000000 | 8880.000552 | 86.308518 | 108.882793 |
| trace_v2 | 20 | c2y_model | 18.857271 | 3.531282 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 20 | concept_context_generators | 52.394520 | 7.574634 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 20 | concept_prob_generators | 2.439925 | 0.055350 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 20 | fc | 2.515593 | 0.256138 | 0.000000 | 0.000000 | 0.000000 |
| trace_v2 | 20 | pre_concept_model | 105.551236 | 0.000000 | 17760.000294 | 86.346581 | 109.146784 |

## Repaired-path controls: per seed

| seed | control | overall_a_acc | macro_f1 | balanced_accuracy | worst_class_acc | selected_target_acc | selected_base_acc | target_micro_target_to_base_rate | conditional_target_to_base_rate | target_macro_target_to_base_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | selected_concept | 69.66% | 69.52% | 69.72% | 3.33% | 56.52% | 64.67% | 9.42% | 21.67% | 9.43% |
| 0 | random_concept | 69.71% | 69.54% | 69.73% | 6.67% | 54.35% | 64.00% | 10.14% | 22.22% | 10.11% |
| 0 | random_pair | 69.55% | 69.40% | 69.59% | 3.33% | 54.35% | 66.00% | 11.59% | 25.40% | 12.11% |
| 0 | generic_mix | 69.42% | 69.18% | 69.43% | 3.33% | 56.52% | 61.33% | 7.97% | 18.33% | 8.09% |
| 0 | no_localization | 69.74% | 69.63% | 69.83% | 3.33% | 57.25% | 64.00% | 7.97% | 18.64% | 8.40% |
| 1 | selected_concept | 70.18% | 69.95% | 70.21% | 3.33% | 45.26% | 48.91% | 10.22% | 18.67% | 10.27% |
| 1 | random_concept | 70.16% | 69.95% | 70.19% | 3.33% | 48.18% | 46.72% | 8.76% | 16.90% | 9.25% |
| 1 | random_pair | 70.19% | 69.96% | 70.23% | 0.00% | 44.53% | 51.09% | 8.76% | 15.79% | 8.89% |
| 1 | generic_mix | 70.25% | 70.06% | 70.28% | 3.33% | 45.99% | 50.36% | 10.22% | 18.92% | 10.63% |
| 1 | no_localization | 70.23% | 70.05% | 70.27% | 0.00% | 44.53% | 49.64% | 8.76% | 15.79% | 9.25% |
| 2 | selected_concept | 70.38% | 70.23% | 70.57% | 10.00% | 40.27% | 62.41% | 14.77% | 24.72% | 14.74% |
| 2 | random_concept | 70.35% | 70.21% | 70.51% | 6.90% | 42.95% | 60.99% | 14.09% | 24.71% | 14.07% |
| 2 | random_pair | 70.23% | 70.10% | 70.40% | 10.00% | 43.62% | 63.12% | 12.08% | 21.43% | 12.05% |
| 2 | generic_mix | 70.31% | 70.25% | 70.52% | 13.33% | 45.64% | 61.70% | 12.75% | 23.46% | 12.74% |
| 2 | no_localization | 70.37% | 70.22% | 70.52% | 10.00% | 44.30% | 65.25% | 14.77% | 26.51% | 14.71% |
| 3 | selected_concept | 69.50% | 69.56% | 69.70% | 16.67% | 35.33% | 42.00% | 8.00% | 12.37% | 8.00% |
| 3 | random_concept | 70.02% | 70.14% | 70.23% | 16.67% | 36.67% | 44.67% | 10.67% | 16.84% | 10.67% |
| 3 | random_pair | 69.62% | 69.61% | 69.80% | 13.33% | 35.33% | 43.33% | 8.67% | 13.40% | 8.67% |
| 3 | generic_mix | 70.06% | 69.99% | 70.26% | 16.67% | 36.67% | 43.33% | 8.67% | 13.68% | 8.67% |
| 3 | no_localization | 69.61% | 69.70% | 69.85% | 16.67% | 34.00% | 44.00% | 10.67% | 16.16% | 10.67% |
| 4 | selected_concept | 69.07% | 68.89% | 69.24% | 16.67% | 37.96% | 50.00% | 13.87% | 22.35% | 13.16% |
| 4 | random_concept | 68.67% | 68.47% | 68.85% | 20.00% | 38.69% | 51.35% | 14.60% | 23.81% | 13.36% |
| 4 | random_pair | 68.62% | 68.42% | 68.79% | 20.00% | 39.42% | 51.35% | 14.60% | 24.10% | 13.87% |
| 4 | generic_mix | 68.67% | 68.42% | 68.82% | 20.00% | 39.42% | 50.00% | 14.60% | 24.10% | 13.38% |
| 4 | no_localization | 68.78% | 68.60% | 68.89% | 16.67% | 34.31% | 52.03% | 17.52% | 26.67% | 16.51% |

## Mean ± std across seeds (%)

| control | Overall Accuracy | Macro-F1 | Balanced Accuracy | Worst-Class Accuracy | Selected Target Accuracy | Selected Base Accuracy | target-micro T→B | conditional T→B | target-macro T→B |
|---|---|---|---|---|---|---|---|---|---|
| selected_concept | 69.76 ± 0.53 | 69.63 ± 0.51 | 69.89 ± 0.51 | 10.00 ± 6.67 | 43.07 ± 8.36 | 53.60 ± 9.61 | 11.25 ± 2.92 | 19.96 ± 4.76 | 11.12 ± 2.76 |
| random_concept | 69.78 ± 0.66 | 69.66 ± 0.72 | 69.90 ± 0.65 | 10.71 ± 7.20 | 44.17 ± 7.20 | 53.55 ± 8.59 | 11.65 ± 2.56 | 20.90 ± 3.78 | 11.49 ± 2.10 |
| random_pair | 69.64 ± 0.65 | 69.50 ± 0.66 | 69.76 ± 0.63 | 9.33 ± 7.96 | 43.45 ± 7.11 | 54.98 ± 9.38 | 11.14 ± 2.49 | 20.02 ± 5.23 | 11.12 ± 2.26 |
| generic_mix | 69.74 ± 0.69 | 69.58 ± 0.77 | 69.86 ± 0.71 | 11.33 ± 7.67 | 44.85 ± 7.66 | 53.35 ± 7.97 | 10.84 ± 2.79 | 19.70 ± 4.25 | 10.70 ± 2.36 |
| no_localization | 69.74 ± 0.63 | 69.64 ± 0.63 | 69.87 ± 0.62 | 9.33 ± 7.60 | 42.87 ± 9.53 | 54.98 ± 9.28 | 11.94 ± 4.08 | 20.75 ± 5.44 | 11.91 ± 3.53 |

## Selected guidance versus controls (paired percentage points)

| contrast | metric | mean | std | ci_low | ci_high |
|---|---|---|---|---|---|
| Selected − random_concept | Overall Accuracy | -0.024163 | 0.326697 | -0.429811 | 0.381485 |
| Selected − random_concept | Macro-F1 | -0.035817 | 0.356483 | -0.478448 | 0.406815 |
| Selected − random_concept | Balanced Accuracy | -0.015992 | 0.329857 | -0.425563 | 0.393579 |
| Selected − random_concept | Worst-Class Accuracy | -0.712644 | 2.707134 | -4.073995 | 2.648708 |
| Selected − random_concept | Selected Target Accuracy | -1.098724 | 2.045243 | -3.638228 | 1.440781 |
| Selected − random_concept | Selected Base Accuracy | 0.051374 | 2.010946 | -2.445546 | 2.548294 |
| Selected − random_concept | target-micro T→B | -0.398047 | 1.577847 | -2.357203 | 1.561108 |
| Selected − random_concept | conditional T→B | -0.940926 | 2.297251 | -3.793341 | 1.911488 |
| Selected − random_concept | target-macro T→B | -0.374511 | 1.449355 | -2.174123 | 1.425101 |
| Selected − random_pair | Overall Accuracy | 0.113911 | 0.215775 | -0.154009 | 0.381831 |
| Selected − random_pair | Macro-F1 | 0.132314 | 0.203925 | -0.120892 | 0.385519 |
| Selected − random_pair | Balanced Accuracy | 0.123995 | 0.210877 | -0.137843 | 0.385833 |
| Selected − random_pair | Worst-Class Accuracy | 0.666667 | 2.788867 | -2.796169 | 4.129502 |
| Selected − random_pair | Selected Target Accuracy | -0.382344 | 2.116582 | -3.010428 | 2.245741 |
| Selected − random_pair | Selected Base Accuracy | -1.383404 | 0.526975 | -2.037729 | -0.729078 |
| Selected − random_pair | target-micro T→B | 0.114782 | 1.934898 | -2.287711 | 2.517275 |
| Selected − random_pair | conditional T→B | -0.067362 | 3.045473 | -3.848816 | 3.714093 |
| Selected − random_pair | target-macro T→B | 0.000000 | 2.081063 | -2.583981 | 2.583981 |
| Selected − generic_mix | Overall Accuracy | 0.017259 | 0.363675 | -0.434302 | 0.468821 |
| Selected − generic_mix | Macro-F1 | 0.047460 | 0.358640 | -0.397850 | 0.492771 |
| Selected − generic_mix | Balanced Accuracy | 0.024431 | 0.381563 | -0.449342 | 0.498204 |
| Selected − generic_mix | Worst-Class Accuracy | -1.333333 | 1.825742 | -3.600291 | 0.933625 |
| Selected − generic_mix | Selected Target Accuracy | -1.778448 | 2.088952 | -4.372225 | 0.815328 |
| Selected − generic_mix | Selected Base Accuracy | 0.249873 | 1.950056 | -2.171441 | 2.671187 |
| Selected − generic_mix | target-micro T→B | 0.413221 | 1.252772 | -1.142301 | 1.968743 |
| Selected − generic_mix | conditional T→B | 0.257374 | 2.073688 | -2.317450 | 2.832198 |
| Selected − generic_mix | target-macro T→B | 0.416294 | 1.176526 | -1.044557 | 1.877144 |
| Selected − no_localization | Overall Accuracy | 0.013807 | 0.163006 | -0.188591 | 0.216206 |
| Selected − no_localization | Macro-F1 | -0.013385 | 0.175490 | -0.231284 | 0.204514 |
| Selected − no_localization | Balanced Accuracy | 0.014105 | 0.200787 | -0.235205 | 0.263415 |
| Selected − no_localization | Worst-Class Accuracy | 0.666667 | 1.490712 | -1.184297 | 2.517630 |
| Selected − no_localization | Selected Target Accuracy | 0.192282 | 2.836641 | -3.329873 | 3.714437 |
| Selected − no_localization | Selected Base Accuracy | -1.385433 | 1.372665 | -3.089822 | 0.318955 |
| Selected − no_localization | target-micro T→B | -0.681434 | 2.363300 | -3.615859 | 2.252991 |
| Selected − no_localization | conditional T→B | -0.798268 | 3.549551 | -5.205618 | 3.609083 |
| Selected − no_localization | target-macro T→B | -0.792136 | 2.080780 | -3.375765 | 1.791494 |

Positive Selected − control improves accuracy/F1 but worsens T→B. Confidence intervals are paired t intervals over five seeds, not over synthetic rows. Multiple control/metric contrasts are exploratory and unadjusted. Uncertain intervals do not establish equivalence.

## Pair-level geometry/classification association

Each observation is a target-base pair, not a synthetic row. Distance/norm change is final minus initial; negative target-distance change is closer to the GT target prototype. Unsuffixed accuracy/T→B change is candidate minus original SSCBM baseline; _vs_v0 compares to protocol_fixed legacy D-CGFS. Negative T→B change is better. Correlations are exploratory with only five seed clusters; pooled-pair and within-seed-centered results are reported separately. They do not establish that geometry causes improvement.

| run | scope | predictor | outcome | pairs | pearson | spearman | status |
|---|---|---|---|---|---|---|---|
| generic_mix | within_seed_centered | synthetic_to_target_distance_change | target_accuracy_change | 25 | 0.086232 | 0.145084 | exploratory_pair_unit_not_independent_seeds |
| generic_mix | within_seed_centered | synthetic_to_target_distance_change | target_to_base_change | 25 | -0.075322 | -0.088530 | exploratory_pair_unit_not_independent_seeds |
| generic_mix | within_seed_centered | synthetic_to_target_distance_change | target_accuracy_change_vs_v0 | 25 | 0.118936 | 0.204042 | exploratory_pair_unit_not_independent_seeds |
| generic_mix | within_seed_centered | synthetic_to_target_distance_change | target_to_base_change_vs_v0 | 25 | -0.218561 | -0.151772 | exploratory_pair_unit_not_independent_seeds |
| generic_mix | within_seed_centered | fusion_only_delta | target_accuracy_change | 25 | 0.176321 | 0.132769 | exploratory_pair_unit_not_independent_seeds |
| generic_mix | within_seed_centered | fusion_only_delta | target_to_base_change | 25 | -0.161419 | -0.143957 | exploratory_pair_unit_not_independent_seeds |
| generic_mix | within_seed_centered | fusion_only_delta | target_accuracy_change_vs_v0 | 25 | 0.304957 | 0.312993 | exploratory_pair_unit_not_independent_seeds |
| generic_mix | within_seed_centered | fusion_only_delta | target_to_base_change_vs_v0 | 25 | -0.272845 | -0.430278 | exploratory_pair_unit_not_independent_seeds |
| generic_mix | within_seed_centered | full_route_delta | target_accuracy_change | 25 | 0.243245 | 0.194343 | exploratory_pair_unit_not_independent_seeds |
| generic_mix | within_seed_centered | full_route_delta | target_to_base_change | 25 | -0.261335 | -0.242494 | exploratory_pair_unit_not_independent_seeds |
| generic_mix | within_seed_centered | full_route_delta | target_accuracy_change_vs_v0 | 25 | 0.008379 | -0.003465 | exploratory_pair_unit_not_independent_seeds |
| generic_mix | within_seed_centered | full_route_delta | target_to_base_change_vs_v0 | 25 | -0.197089 | -0.106318 | exploratory_pair_unit_not_independent_seeds |
| generic_mix | within_seed_centered | feature_norm_change | target_accuracy_change | 25 | 0.566768 | 0.344045 | exploratory_pair_unit_not_independent_seeds |
| generic_mix | within_seed_centered | feature_norm_change | target_to_base_change | 25 | -0.345829 | -0.193226 | exploratory_pair_unit_not_independent_seeds |
| generic_mix | within_seed_centered | feature_norm_change | target_accuracy_change_vs_v0 | 25 | 0.187070 | 0.147450 | exploratory_pair_unit_not_independent_seeds |
| generic_mix | within_seed_centered | feature_norm_change | target_to_base_change_vs_v0 | 25 | -0.269284 | -0.036210 | exploratory_pair_unit_not_independent_seeds |
| historical_v2 | within_seed_centered | synthetic_to_target_distance_change | target_accuracy_change | 25 | 0.266209 | 0.263128 | exploratory_pair_unit_not_independent_seeds |
| historical_v2 | within_seed_centered | synthetic_to_target_distance_change | target_to_base_change | 25 | -0.111134 | -0.151299 | exploratory_pair_unit_not_independent_seeds |
| historical_v2 | within_seed_centered | synthetic_to_target_distance_change | target_accuracy_change_vs_v0 | 25 | 0.000002 | 0.118507 | exploratory_pair_unit_not_independent_seeds |
| historical_v2 | within_seed_centered | synthetic_to_target_distance_change | target_to_base_change_vs_v0 | 25 | 0.071631 | 0.036231 | exploratory_pair_unit_not_independent_seeds |
| historical_v2 | within_seed_centered | fusion_only_delta | target_accuracy_change | 25 | 0.044149 | -0.017696 | exploratory_pair_unit_not_independent_seeds |
| historical_v2 | within_seed_centered | fusion_only_delta | target_to_base_change | 25 | -0.381760 | -0.420789 | exploratory_pair_unit_not_independent_seeds |
| historical_v2 | within_seed_centered | fusion_only_delta | target_accuracy_change_vs_v0 | 25 | -0.277482 | -0.119277 | exploratory_pair_unit_not_independent_seeds |
| historical_v2 | within_seed_centered | fusion_only_delta | target_to_base_change_vs_v0 | 25 | -0.078865 | -0.086722 | exploratory_pair_unit_not_independent_seeds |
| historical_v2 | within_seed_centered | full_route_delta | target_accuracy_change | 25 | 0.460889 | 0.513176 | exploratory_pair_unit_not_independent_seeds |
| historical_v2 | within_seed_centered | full_route_delta | target_to_base_change | 25 | -0.356664 | -0.295284 | exploratory_pair_unit_not_independent_seeds |
| historical_v2 | within_seed_centered | full_route_delta | target_accuracy_change_vs_v0 | 25 | -0.181920 | -0.028088 | exploratory_pair_unit_not_independent_seeds |
| historical_v2 | within_seed_centered | full_route_delta | target_to_base_change_vs_v0 | 25 | 0.365426 | 0.243978 | exploratory_pair_unit_not_independent_seeds |
| historical_v2 | within_seed_centered | feature_norm_change | target_accuracy_change | 25 | 0.235965 | 0.106944 | exploratory_pair_unit_not_independent_seeds |
| historical_v2 | within_seed_centered | feature_norm_change | target_to_base_change | 25 | -0.336091 | -0.176708 | exploratory_pair_unit_not_independent_seeds |
| historical_v2 | within_seed_centered | feature_norm_change | target_accuracy_change_vs_v0 | 25 | -0.279739 | -0.244710 | exploratory_pair_unit_not_independent_seeds |
| historical_v2 | within_seed_centered | feature_norm_change | target_to_base_change_vs_v0 | 25 | 0.173490 | 0.218540 | exploratory_pair_unit_not_independent_seeds |
| historical_v3 | within_seed_centered | synthetic_to_target_distance_change | target_accuracy_change | 25 | 0.402286 | 0.387767 | exploratory_pair_unit_not_independent_seeds |
| historical_v3 | within_seed_centered | synthetic_to_target_distance_change | target_to_base_change | 25 | -0.301163 | -0.408164 | exploratory_pair_unit_not_independent_seeds |
| historical_v3 | within_seed_centered | synthetic_to_target_distance_change | target_accuracy_change_vs_v0 | 25 | 0.144945 | 0.191723 | exploratory_pair_unit_not_independent_seeds |
| historical_v3 | within_seed_centered | synthetic_to_target_distance_change | target_to_base_change_vs_v0 | 25 | -0.337673 | -0.384958 | exploratory_pair_unit_not_independent_seeds |
| historical_v3 | within_seed_centered | fusion_only_delta | target_accuracy_change | 25 | -0.140635 | -0.296596 | exploratory_pair_unit_not_independent_seeds |
| historical_v3 | within_seed_centered | fusion_only_delta | target_to_base_change | 25 | -0.173635 | -0.129380 | exploratory_pair_unit_not_independent_seeds |
| historical_v3 | within_seed_centered | fusion_only_delta | target_accuracy_change_vs_v0 | 25 | -0.394521 | -0.274110 | exploratory_pair_unit_not_independent_seeds |
| historical_v3 | within_seed_centered | fusion_only_delta | target_to_base_change_vs_v0 | 25 | 0.164276 | 0.120348 | exploratory_pair_unit_not_independent_seeds |
| historical_v3 | within_seed_centered | full_route_delta | target_accuracy_change | 25 | 0.663173 | 0.532795 | exploratory_pair_unit_not_independent_seeds |
| historical_v3 | within_seed_centered | full_route_delta | target_to_base_change | 25 | -0.502603 | -0.248364 | exploratory_pair_unit_not_independent_seeds |
| historical_v3 | within_seed_centered | full_route_delta | target_accuracy_change_vs_v0 | 25 | 0.123418 | 0.028104 | exploratory_pair_unit_not_independent_seeds |
| historical_v3 | within_seed_centered | full_route_delta | target_to_base_change_vs_v0 | 25 | -0.054463 | 0.088332 | exploratory_pair_unit_not_independent_seeds |
| historical_v3 | within_seed_centered | feature_norm_change | target_accuracy_change | 25 | 0.502549 | 0.111175 | exploratory_pair_unit_not_independent_seeds |
| historical_v3 | within_seed_centered | feature_norm_change | target_to_base_change | 25 | -0.414942 | -0.182518 | exploratory_pair_unit_not_independent_seeds |
| historical_v3 | within_seed_centered | feature_norm_change | target_accuracy_change_vs_v0 | 25 | 0.110243 | 0.035034 | exploratory_pair_unit_not_independent_seeds |
| historical_v3 | within_seed_centered | feature_norm_change | target_to_base_change_vs_v0 | 25 | -0.155219 | -0.042430 | exploratory_pair_unit_not_independent_seeds |
| no_localization | within_seed_centered | synthetic_to_target_distance_change | target_accuracy_change | 25 | 0.351878 | 0.482493 | exploratory_pair_unit_not_independent_seeds |
| no_localization | within_seed_centered | synthetic_to_target_distance_change | target_to_base_change | 25 | -0.170076 | -0.196652 | exploratory_pair_unit_not_independent_seeds |
| no_localization | within_seed_centered | synthetic_to_target_distance_change | target_accuracy_change_vs_v0 | 25 | 0.274419 | 0.243987 | exploratory_pair_unit_not_independent_seeds |
| no_localization | within_seed_centered | synthetic_to_target_distance_change | target_to_base_change_vs_v0 | 25 | -0.010987 | -0.015435 | exploratory_pair_unit_not_independent_seeds |
| no_localization | within_seed_centered | fusion_only_delta | target_accuracy_change | 25 | -0.698090 | -0.580608 | exploratory_pair_unit_not_independent_seeds |
| no_localization | within_seed_centered | fusion_only_delta | target_to_base_change | 25 | 0.673613 | 0.517606 | exploratory_pair_unit_not_independent_seeds |
| no_localization | within_seed_centered | fusion_only_delta | target_accuracy_change_vs_v0 | 25 | -0.055429 | -0.126612 | exploratory_pair_unit_not_independent_seeds |
| no_localization | within_seed_centered | fusion_only_delta | target_to_base_change_vs_v0 | 25 | 0.045059 | 0.074089 | exploratory_pair_unit_not_independent_seeds |
| no_localization | within_seed_centered | full_route_delta | target_accuracy_change | 25 | 0.454621 | 0.445941 | exploratory_pair_unit_not_independent_seeds |
| no_localization | within_seed_centered | full_route_delta | target_to_base_change | 25 | -0.357274 | -0.305176 | exploratory_pair_unit_not_independent_seeds |
| no_localization | within_seed_centered | full_route_delta | target_accuracy_change_vs_v0 | 25 | 0.087510 | 0.213970 | exploratory_pair_unit_not_independent_seeds |
| no_localization | within_seed_centered | full_route_delta | target_to_base_change_vs_v0 | 25 | 0.126105 | 0.053637 | exploratory_pair_unit_not_independent_seeds |
| no_localization | within_seed_centered | feature_norm_change | target_accuracy_change | 25 | 0.346053 | 0.185281 | exploratory_pair_unit_not_independent_seeds |
| no_localization | within_seed_centered | feature_norm_change | target_to_base_change | 25 | -0.438906 | -0.394396 | exploratory_pair_unit_not_independent_seeds |
| no_localization | within_seed_centered | feature_norm_change | target_accuracy_change_vs_v0 | 25 | 0.372096 | 0.199295 | exploratory_pair_unit_not_independent_seeds |
| no_localization | within_seed_centered | feature_norm_change | target_to_base_change_vs_v0 | 25 | 0.016007 | 0.078692 | exploratory_pair_unit_not_independent_seeds |
| random_concept | within_seed_centered | synthetic_to_target_distance_change | target_accuracy_change | 25 | 0.235025 | 0.253272 | exploratory_pair_unit_not_independent_seeds |
| random_concept | within_seed_centered | synthetic_to_target_distance_change | target_to_base_change | 25 | -0.214245 | -0.189304 | exploratory_pair_unit_not_independent_seeds |
| random_concept | within_seed_centered | synthetic_to_target_distance_change | target_accuracy_change_vs_v0 | 25 | 0.108786 | 0.237151 | exploratory_pair_unit_not_independent_seeds |
| random_concept | within_seed_centered | synthetic_to_target_distance_change | target_to_base_change_vs_v0 | 25 | -0.107878 | -0.147008 | exploratory_pair_unit_not_independent_seeds |
| random_concept | within_seed_centered | fusion_only_delta | target_accuracy_change | 25 | -0.195555 | -0.196305 | exploratory_pair_unit_not_independent_seeds |
| random_concept | within_seed_centered | fusion_only_delta | target_to_base_change | 25 | 0.372889 | 0.257407 | exploratory_pair_unit_not_independent_seeds |
| random_concept | within_seed_centered | fusion_only_delta | target_accuracy_change_vs_v0 | 25 | -0.378505 | -0.122040 | exploratory_pair_unit_not_independent_seeds |
| random_concept | within_seed_centered | fusion_only_delta | target_to_base_change_vs_v0 | 25 | 0.458899 | 0.265923 | exploratory_pair_unit_not_independent_seeds |
| random_concept | within_seed_centered | full_route_delta | target_accuracy_change | 25 | 0.337310 | 0.307159 | exploratory_pair_unit_not_independent_seeds |
| random_concept | within_seed_centered | full_route_delta | target_to_base_change | 25 | -0.373906 | -0.378222 | exploratory_pair_unit_not_independent_seeds |
| random_concept | within_seed_centered | full_route_delta | target_accuracy_change_vs_v0 | 25 | 0.095203 | 0.127045 | exploratory_pair_unit_not_independent_seeds |
| random_concept | within_seed_centered | full_route_delta | target_to_base_change_vs_v0 | 25 | -0.312258 | -0.190110 | exploratory_pair_unit_not_independent_seeds |
| random_concept | within_seed_centered | feature_norm_change | target_accuracy_change | 25 | 0.529741 | 0.408776 | exploratory_pair_unit_not_independent_seeds |
| random_concept | within_seed_centered | feature_norm_change | target_to_base_change | 25 | -0.369330 | -0.115044 | exploratory_pair_unit_not_independent_seeds |
| random_concept | within_seed_centered | feature_norm_change | target_accuracy_change_vs_v0 | 25 | 0.107701 | 0.047738 | exploratory_pair_unit_not_independent_seeds |
| random_concept | within_seed_centered | feature_norm_change | target_to_base_change_vs_v0 | 25 | -0.201611 | -0.013084 | exploratory_pair_unit_not_independent_seeds |
| random_pair | within_seed_centered | synthetic_to_target_distance_change | target_accuracy_change | 25 | 0.353934 | 0.376923 | exploratory_pair_unit_not_independent_seeds |
| random_pair | within_seed_centered | synthetic_to_target_distance_change | target_to_base_change | 25 | -0.098288 | -0.357721 | exploratory_pair_unit_not_independent_seeds |
| random_pair | within_seed_centered | synthetic_to_target_distance_change | target_accuracy_change_vs_v0 | 25 | 0.111171 | 0.203233 | exploratory_pair_unit_not_independent_seeds |
| random_pair | within_seed_centered | synthetic_to_target_distance_change | target_to_base_change_vs_v0 | 25 | 0.013666 | -0.035108 | exploratory_pair_unit_not_independent_seeds |
| random_pair | within_seed_centered | fusion_only_delta | target_accuracy_change | 25 | 0.086734 | -0.107692 | exploratory_pair_unit_not_independent_seeds |
| random_pair | within_seed_centered | fusion_only_delta | target_to_base_change | 25 | -0.513867 | -0.398922 | exploratory_pair_unit_not_independent_seeds |
| random_pair | within_seed_centered | fusion_only_delta | target_accuracy_change_vs_v0 | 25 | -0.145672 | -0.249423 | exploratory_pair_unit_not_independent_seeds |
| random_pair | within_seed_centered | fusion_only_delta | target_to_base_change_vs_v0 | 25 | -0.010623 | 0.246529 | exploratory_pair_unit_not_independent_seeds |
| random_pair | within_seed_centered | full_route_delta | target_accuracy_change | 25 | 0.349467 | 0.260000 | exploratory_pair_unit_not_independent_seeds |
| random_pair | within_seed_centered | full_route_delta | target_to_base_change | 25 | -0.369580 | -0.236427 | exploratory_pair_unit_not_independent_seeds |
| random_pair | within_seed_centered | full_route_delta | target_accuracy_change_vs_v0 | 25 | -0.070091 | 0.074673 | exploratory_pair_unit_not_independent_seeds |
| random_pair | within_seed_centered | full_route_delta | target_to_base_change_vs_v0 | 25 | 0.302668 | 0.331020 | exploratory_pair_unit_not_independent_seeds |
| random_pair | within_seed_centered | feature_norm_change | target_accuracy_change | 25 | 0.313895 | 0.040000 | exploratory_pair_unit_not_independent_seeds |
| random_pair | within_seed_centered | feature_norm_change | target_to_base_change | 25 | -0.434410 | -0.149018 | exploratory_pair_unit_not_independent_seeds |
| random_pair | within_seed_centered | feature_norm_change | target_accuracy_change_vs_v0 | 25 | -0.040811 | -0.156274 | exploratory_pair_unit_not_independent_seeds |
| random_pair | within_seed_centered | feature_norm_change | target_to_base_change_vs_v0 | 25 | 0.016367 | 0.200618 | exploratory_pair_unit_not_independent_seeds |
| selected_concept | within_seed_centered | synthetic_to_target_distance_change | target_accuracy_change | 25 | 0.402286 | 0.387767 | exploratory_pair_unit_not_independent_seeds |
| selected_concept | within_seed_centered | synthetic_to_target_distance_change | target_to_base_change | 25 | -0.301163 | -0.408164 | exploratory_pair_unit_not_independent_seeds |
| selected_concept | within_seed_centered | synthetic_to_target_distance_change | target_accuracy_change_vs_v0 | 25 | 0.144945 | 0.191723 | exploratory_pair_unit_not_independent_seeds |
| selected_concept | within_seed_centered | synthetic_to_target_distance_change | target_to_base_change_vs_v0 | 25 | -0.337673 | -0.384958 | exploratory_pair_unit_not_independent_seeds |
| selected_concept | within_seed_centered | fusion_only_delta | target_accuracy_change | 25 | -0.140635 | -0.296596 | exploratory_pair_unit_not_independent_seeds |
| selected_concept | within_seed_centered | fusion_only_delta | target_to_base_change | 25 | -0.173635 | -0.129380 | exploratory_pair_unit_not_independent_seeds |
| selected_concept | within_seed_centered | fusion_only_delta | target_accuracy_change_vs_v0 | 25 | -0.394521 | -0.274110 | exploratory_pair_unit_not_independent_seeds |
| selected_concept | within_seed_centered | fusion_only_delta | target_to_base_change_vs_v0 | 25 | 0.164276 | 0.120348 | exploratory_pair_unit_not_independent_seeds |
| selected_concept | within_seed_centered | full_route_delta | target_accuracy_change | 25 | 0.663173 | 0.532795 | exploratory_pair_unit_not_independent_seeds |
| selected_concept | within_seed_centered | full_route_delta | target_to_base_change | 25 | -0.502603 | -0.248364 | exploratory_pair_unit_not_independent_seeds |
| selected_concept | within_seed_centered | full_route_delta | target_accuracy_change_vs_v0 | 25 | 0.123418 | 0.028104 | exploratory_pair_unit_not_independent_seeds |
| selected_concept | within_seed_centered | full_route_delta | target_to_base_change_vs_v0 | 25 | -0.054463 | 0.088332 | exploratory_pair_unit_not_independent_seeds |
| selected_concept | within_seed_centered | feature_norm_change | target_accuracy_change | 25 | 0.502549 | 0.111175 | exploratory_pair_unit_not_independent_seeds |
| selected_concept | within_seed_centered | feature_norm_change | target_to_base_change | 25 | -0.414942 | -0.182518 | exploratory_pair_unit_not_independent_seeds |
| selected_concept | within_seed_centered | feature_norm_change | target_accuracy_change_vs_v0 | 25 | 0.110243 | 0.035034 | exploratory_pair_unit_not_independent_seeds |
| selected_concept | within_seed_centered | feature_norm_change | target_to_base_change_vs_v0 | 25 | -0.155219 | -0.042430 | exploratory_pair_unit_not_independent_seeds |

Every pair and all within-seed/pooled Pearson/Spearman results are in pair_level_evidence.csv and pair_correlations.csv. Constant outcomes are marked undefined, never converted to zero.

## Evidence-based diagnosis

- historical_v2: full ΔM 22.370904 = context 0.897897 + concept-route 21.919088 + fusion -0.446080. Fixed-base feature effect 0.000000. A positive full-route ΔM alone does not demonstrate beneficial feature fusion.
- historical_v3: full ΔM 22.536006 = context 0.905401 + concept-route 22.052742 + fusion -0.422138. Fixed-base feature effect 0.000000. A positive full-route ΔM alone does not demonstrate beneficial feature fusion.
- trace_v2 trace: fused norm 25.505921 → 50.350378; base spatial 27.709584 → 63.880002; outside-mask component 23.058861 → 47.466416. See norm identity and state swaps for the measured source of growth.
- selected_concept trace: fused norm 24.736516 → 49.014949; base spatial 27.709584 → 62.005409; outside-mask component 23.058861 → 46.254091. See norm identity and state swaps for the measured source of growth.
- Selected versus random_concept: target accuracy -1.099 pp (95% CI -3.638, +1.441); target-micro T→B -0.398 pp (95% CI -2.357, +1.561).
- Selected versus random_pair: target accuracy -0.382 pp (95% CI -3.010, +2.246); target-micro T→B +0.115 pp (95% CI -2.288, +2.517).
- Selected versus generic_mix: target accuracy -1.778 pp (95% CI -4.372, +0.815); target-micro T→B +0.413 pp (95% CI -1.142, +1.969).
- Selected versus no_localization: target accuracy +0.192 pp (95% CI -3.330, +3.714); target-micro T→B -0.681 pp (95% CI -3.616, +2.253).
- Historical V3 pair geometry versus target_accuracy_change_vs_v0: within-seed-centered Pearson 0.144945, Spearman 0.191723. Closer geometry corresponds to negative distance change; accuracy benefit to positive accuracy change, and T→B benefit to negative confusion change. These pair associations are not independent causal evidence.
- Historical V3 pair geometry versus target_to_base_change_vs_v0: within-seed-centered Pearson -0.337673, Spearman -0.384958. Closer geometry corresponds to negative distance change; accuracy benefit to positive accuracy change, and T→B benefit to negative confusion change. These pair associations are not independent causal evidence.

Phase 3A.1 ends here. No algorithm revision or Phase 3B is proposed or executed.
