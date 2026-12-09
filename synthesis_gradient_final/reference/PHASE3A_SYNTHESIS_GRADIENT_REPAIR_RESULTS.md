# Phase 3A Synthesis and Gradient Repair Results: CUB

## Scope

- V0: protocol_fixed legacy D-CGFS.
- V1: aligned_pool only.
- V2: on_the_fly differentiable synthetic path only.
- V3: aligned_pool + on_the_fly differentiable synthetic path.
- Target/base diagnosis, GT-gap selector, protocol, optimization budget, base-preservation setting, and evaluation metrics are held fixed.
- Boundary-aware selector, pair-margin loss, adaptive gate, new quality score, and new imbalance strategy are not included.
- V1–V3 replay V0 source rows in identical order; V0 alone retains the legacy quality-filtered sample selection. Scores are still recorded, but sample identities are fixed across versions to isolate the two repairs.
- Extra on-the-fly source forwards use eval mode for the frozen backbone and restore its original mode afterward, preserving the legacy running-statistic updates from original training batches.

## Pre-comparison validation

This report is generated only after V1-V3 match V0 synthetic counts per pair, training budgets, source split metadata, and evaluation hashes within every seed.

| Seed | Version | Synthetic rows | Pairs | Epochs | Steps/epoch | Total steps | Original/epoch | Synthetic/epoch | Synthetic batch | Base preservation |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | v0 | 2007 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 0 | v1 | 2007 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 0 | v2 | 2007 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 0 | v3 | 2007 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 1 | v0 | 2500 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 1 | v1 | 2500 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 1 | v2 | 2500 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 1 | v3 | 2500 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 2 | v0 | 2185 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 2 | v1 | 2185 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 2 | v2 | 2185 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 2 | v3 | 2185 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 3 | v0 | 2500 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 3 | v1 | 2500 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 3 | v2 | 2500 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 3 | v3 | 2500 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 4 | v0 | 2490 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 4 | v1 | 2490 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 4 | v2 | 2490 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |
| 4 | v3 | 2490 | 5 | 20 | 74 | 1480 | 4736 | 1184 | 16 | enabled, weight 0.15 |

## Classification results: per seed

| Seed | Version | Overall Accuracy | Macro-F1 | Balanced Accuracy | Worst-Class Accuracy | Selected Target Accuracy | Selected Base Accuracy | target-micro T→B | conditional T→B |
|---|---|---|---|---|---|---|---|---|---|
| 0 | V0 legacy | 69.74% | 69.56% | 69.76% | 3.33% | 55.07% | 60.00% | 8.70% | 19.35% |
| 0 | V1 aligned_pool only | 69.74% | 69.56% | 69.76% | 3.33% | 55.07% | 60.00% | 8.70% | 19.35% |
| 0 | V2 on_the_fly only | 69.21% | 69.05% | 69.20% | 3.33% | 52.17% | 64.00% | 13.04% | 27.27% |
| 0 | V3 aligned_pool + on_the_fly | 69.66% | 69.52% | 69.72% | 3.33% | 56.52% | 64.67% | 9.42% | 21.67% |
| 1 | V0 legacy | 70.23% | 69.99% | 70.25% | 6.67% | 48.18% | 52.55% | 8.03% | 15.49% |
| 1 | V1 aligned_pool only | 70.16% | 69.96% | 70.17% | 6.67% | 48.18% | 49.64% | 8.03% | 15.49% |
| 1 | V2 on_the_fly only | 70.18% | 69.98% | 70.19% | 0.00% | 47.45% | 54.01% | 10.95% | 20.83% |
| 1 | V3 aligned_pool + on_the_fly | 70.18% | 69.95% | 70.21% | 3.33% | 45.26% | 48.91% | 10.22% | 18.67% |
| 2 | V0 legacy | 70.52% | 70.36% | 70.70% | 10.00% | 42.28% | 65.25% | 14.09% | 24.42% |
| 2 | V1 aligned_pool only | 70.56% | 70.44% | 70.72% | 10.00% | 43.62% | 65.25% | 13.42% | 23.81% |
| 2 | V2 on_the_fly only | 70.64% | 70.50% | 70.84% | 13.33% | 41.61% | 64.54% | 14.77% | 25.29% |
| 2 | V3 aligned_pool + on_the_fly | 70.38% | 70.23% | 70.57% | 10.00% | 40.27% | 62.41% | 14.77% | 24.72% |
| 3 | V0 legacy | 69.59% | 69.62% | 69.83% | 10.00% | 34.67% | 44.67% | 9.33% | 14.29% |
| 3 | V1 aligned_pool only | 69.50% | 69.47% | 69.71% | 13.33% | 35.33% | 44.67% | 8.67% | 13.40% |
| 3 | V2 on_the_fly only | 69.74% | 69.78% | 69.95% | 13.33% | 36.67% | 45.33% | 10.67% | 16.84% |
| 3 | V3 aligned_pool + on_the_fly | 69.50% | 69.56% | 69.70% | 16.67% | 35.33% | 42.00% | 8.00% | 12.37% |
| 4 | V0 legacy | 68.64% | 68.40% | 68.78% | 13.33% | 38.69% | 50.68% | 16.79% | 27.38% |
| 4 | V1 aligned_pool only | 68.62% | 68.42% | 68.76% | 16.67% | 37.96% | 51.35% | 16.06% | 25.88% |
| 4 | V2 on_the_fly only | 68.80% | 68.50% | 68.94% | 13.33% | 37.23% | 47.97% | 14.60% | 23.26% |
| 4 | V3 aligned_pool + on_the_fly | 69.07% | 68.89% | 69.24% | 16.67% | 37.96% | 50.00% | 13.87% | 22.35% |

## Paired module attribution

| Paired contrast | Overall Accuracy | Macro-F1 | Balanced Accuracy | Worst-Class Accuracy | Selected Target Accuracy | Selected Base Accuracy | target-micro T→B | conditional T→B |
|---|---|---|---|---|---|---|---|---|
| V1 − V0 | -0.03 ± 0.05 pp | -0.02 ± 0.09 pp | -0.04 ± 0.06 pp | +1.33 ± 1.83 pp | +0.26 ± 0.78 pp | -0.45 ± 1.41 pp | -0.41 ± 0.38 pp | -0.60 ± 0.63 pp |
| V2 − V0 | -0.03 ± 0.29 pp | -0.03 ± 0.28 pp | -0.04 ± 0.31 pp | +0.00 ± 4.08 pp | -0.75 ± 1.78 pp | +0.54 ± 2.50 pp | +1.42 ± 2.47 pp | +2.51 ± 4.58 pp |
| V3 − V0 | +0.01 ± 0.24 pp | +0.04 ± 0.25 pp | +0.02 ± 0.25 pp | +1.33 ± 3.80 pp | -0.71 ± 1.81 pp | -1.03 ± 3.37 pp | -0.13 ± 2.00 pp | -0.23 ± 3.32 pp |
| V3 − V1 | +0.04 ± 0.24 pp | +0.06 ± 0.25 pp | +0.07 ± 0.24 pp | +0.00 ± 2.36 pp | -0.97 ± 2.08 pp | -0.58 ± 3.07 pp | +0.28 ± 1.73 pp | +0.37 ± 2.70 pp |
| V3 − V2 | +0.04 ± 0.31 pp | +0.07 ± 0.34 pp | +0.06 ± 0.35 pp | +1.33 ± 2.98 pp | +0.04 ± 2.64 pp | -1.58 ± 2.91 pp | -1.55 ± 1.52 pp | -2.74 ± 2.22 pp |

## Classification results: mean ± std

| Version | Overall Accuracy | Macro-F1 | Balanced Accuracy | Worst-Class Accuracy | Selected Target Accuracy | Selected Base Accuracy | target-micro T→B | conditional T→B |
|---|---|---|---|---|---|---|---|---|
| V0 legacy | 69.74% ± 0.72% | 69.59% ± 0.74% | 69.86% ± 0.71% | 8.67% ± 3.80% | 43.78% ± 8.03% | 54.63% ± 8.07% | 11.39% ± 3.85% | 20.19% ± 5.64% |
| V1 aligned_pool only | 69.72% ± 0.73% | 69.57% ± 0.75% | 69.82% ± 0.72% | 10.00% ± 5.27% | 44.03% ± 7.93% | 54.18% ± 8.30% | 10.97% ± 3.57% | 19.59% ± 5.30% |
| V2 on_the_fly only | 69.71% ± 0.74% | 69.56% ± 0.79% | 69.82% ± 0.77% | 8.67% ± 6.50% | 43.02% ± 6.70% | 55.17% ± 8.88% | 12.80% ± 1.95% | 22.70% ± 4.05% |
| V3 aligned_pool + on_the_fly | 69.76% ± 0.53% | 69.63% ± 0.51% | 69.89% ± 0.51% | 10.00% ± 6.67% | 43.07% ± 8.36% | 53.60% ± 9.61% | 11.25% ± 2.92% | 19.96% ± 4.76% |

## Phase 2 matched-control reference

| Reference | Overall Accuracy | Macro-F1 | Balanced Accuracy | Worst-Class Accuracy | Selected Target Accuracy | Selected Base Accuracy | target-micro T→B | conditional T→B |
|---|---|---|---|---|---|---|---|---|
| Phase 2 Full legacy D-CGFS | 69.74% ± 0.72% | 69.59% ± 0.74% | 69.86% ± 0.71% | 8.67% ± 3.80% | 43.78% ± 8.03% | 54.63% ± 8.07% | 11.39% ± 3.85% | 20.19% ± 5.64% |
| Phase 2 Random Concept | 69.75% ± 0.68% | 69.64% ± 0.68% | 69.87% ± 0.66% | 11.33% ± 5.06% | 44.59% ± 7.48% | 53.25% ± 7.77% | 11.23% ± 2.74% | 20.31% ± 4.26% |
| Phase 2 Random Pair | 69.91% ± 0.81% | 69.77% ± 0.81% | 70.02% ± 0.80% | 8.00% ± 6.06% | 44.54% ± 7.09% | 54.22% ± 7.46% | 11.26% ± 3.49% | 20.07% ± 4.53% |
| Phase 2 Generic Mix | 69.82% ± 0.54% | 69.71% ± 0.58% | 69.94% ± 0.55% | 10.00% ± 5.27% | 45.10% ± 5.72% | 53.75% ± 8.29% | 11.28% ± 4.13% | 20.58% ± 6.94% |
| Phase 2 No Localization | 69.70% ± 0.71% | 69.55% ± 0.69% | 69.79% ± 0.70% | 10.67% ± 5.48% | 43.45% ± 6.54% | 54.57% ± 7.18% | 11.73% ± 3.92% | 20.96% ± 6.84% |

V3 minus each available Phase 2 control (percentage points):
| Reference | Overall Accuracy | Macro-F1 | Balanced Accuracy | Worst-Class Accuracy | Selected Target Accuracy | Selected Base Accuracy | target-micro T→B | conditional T→B |
|---|---|---|---|---|---|---|---|---|
| Phase 2 Full legacy D-CGFS | +0.01 pp | +0.04 pp | +0.02 pp | +1.33 pp | -0.71 pp | -1.03 pp | -0.13 pp | -0.23 pp |
| Phase 2 Random Concept | +0.01 pp | -0.01 pp | +0.02 pp | -1.33 pp | -1.52 pp | +0.35 pp | +0.03 pp | -0.35 pp |
| Phase 2 Random Pair | -0.16 pp | -0.14 pp | -0.13 pp | +2.00 pp | -1.47 pp | -0.63 pp | -0.00 pp | -0.11 pp |
| Phase 2 Generic Mix | -0.06 pp | -0.08 pp | -0.06 pp | +0.00 pp | -2.03 pp | -0.15 pp | -0.02 pp | -0.62 pp |
| Phase 2 No Localization | +0.06 pp | +0.08 pp | +0.10 pp | -0.67 pp | -0.38 pp | -0.97 pp | -0.47 pp | -1.00 pp |

## Mechanism geometry: initial and final

Distances and projections use concept-probability vectors and the unchanged GT concept prototypes. Synthetic feature norm uses the full fused spatial feature tensor; these are different spaces.
ΔM compares the synthetic output with the current model's real base-image task output. Fusion-only ΔM holds the mixed concept contexts and task-concept route fixed and substitutes the unfused base feature, separating fusion from context/head-route changes.
Each cell reports mean ± sample std over five per-seed means, rather than treating synthetic samples as independent seeds.

| Version | Checkpoint | real base → target distance | synthetic → target distance | synthetic → base distance | base→target projection | target-base margin delta | fusion-only margin delta | synthetic feature norm |
|---|---|---|---|---|---|---|---|---|
| V0 legacy | initial | 2.6281 ± 0.2361 | 4.2418 ± 0.1182 | 4.2250 ± 0.1677 | 0.0915 ± 0.0858 | 0.0121 ± 0.1791 | 0.0000 ± 0.0000 | 25.5059 ± 1.5717 |
| V1 aligned_pool only | initial | 2.6281 ± 0.2361 | 4.2839 ± 0.1189 | 4.2647 ± 0.1718 | 0.0899 ± 0.0871 | 0.0121 ± 0.1791 | 0.0000 ± 0.0000 | 24.7365 ± 1.5670 |
| V2 on_the_fly only | initial | 2.6281 ± 0.2361 | 4.2418 ± 0.1182 | 4.2250 ± 0.1677 | 0.0915 ± 0.0858 | 2.8934 ± 1.4493 | -0.1213 ± 0.0394 | 25.5059 ± 1.5717 |
| V3 aligned_pool + on_the_fly | initial | 2.6281 ± 0.2361 | 4.2839 ± 0.1189 | 4.2647 ± 0.1718 | 0.0899 ± 0.0871 | 2.8308 ± 1.4856 | -0.1839 ± 0.0494 | 24.7365 ± 1.5670 |
| V0 legacy | final | 2.9223 ± 0.2496 | 4.2418 ± 0.1182 | 4.2250 ± 0.1677 | 0.1655 ± 0.0732 | 17.2700 ± 2.4002 | 0.0000 ± 0.0000 | 25.5059 ± 1.5717 |
| V1 aligned_pool only | final | 2.9197 ± 0.2522 | 4.2839 ± 0.1189 | 4.2647 ± 0.1718 | 0.1609 ± 0.0772 | 17.2204 ± 2.4473 | 0.0000 ± 0.0000 | 24.7365 ± 1.5670 |
| V2 on_the_fly only | final | 2.9040 ± 0.2181 | 1.9353 ± 0.3112 | 3.4986 ± 0.4126 | 0.5754 ± 0.0900 | 22.3709 ± 3.1686 | -0.4461 ± 0.2351 | 50.3504 ± 4.6377 |
| V3 aligned_pool + on_the_fly | final | 2.9032 ± 0.2007 | 1.9503 ± 0.3423 | 3.5096 ± 0.4021 | 0.5779 ± 0.1036 | 22.5360 ± 3.2082 | -0.4221 ± 0.2087 | 49.0149 ± 4.8084 |

## Gradient path audit: separate backwards

The audit uses one matched source sample per pair, before and after training. Each loss is backwarded separately with gradients cleared between losses. Student train mode, frozen pre_concept_model, and the legacy base-preservation temperature match Step 3. Backbone gradients are therefore expected to be zero; the trainable spatial projection fc is reported separately.

| Version | Checkpoint | Loss | backbone pre concept model | spatial projection fc | concept context generators | concept prob generators | c2y model | Connected seeds |
|---|---|---|---|---|---|---|---|---|
| V0 legacy | initial | original_task_loss | 0.000000e+00 | 0.000000e+00 | 2.087626e+01 | 1.389669e+01 | 2.930296e+01 | 25/25 |
| V0 legacy | initial | synthetic_task_loss | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 5.469413e+01 | 25/25 |
| V0 legacy | initial | synthetic_concept_loss | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0/25 |
| V0 legacy | initial | prototype_loss | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0/25 |
| V0 legacy | initial | base_preservation_loss | 0.000000e+00 | 0.000000e+00 | 2.934929e+01 | 1.950385e+01 | 3.835451e+01 | 25/25 |
| V1 aligned_pool only | initial | original_task_loss | 0.000000e+00 | 0.000000e+00 | 2.087626e+01 | 1.389669e+01 | 2.930296e+01 | 25/25 |
| V1 aligned_pool only | initial | synthetic_task_loss | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 5.469413e+01 | 25/25 |
| V1 aligned_pool only | initial | synthetic_concept_loss | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0/25 |
| V1 aligned_pool only | initial | prototype_loss | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0/25 |
| V1 aligned_pool only | initial | base_preservation_loss | 0.000000e+00 | 0.000000e+00 | 2.934929e+01 | 1.950385e+01 | 3.835451e+01 | 25/25 |
| V2 on_the_fly only | initial | original_task_loss | 0.000000e+00 | 0.000000e+00 | 2.087626e+01 | 1.389669e+01 | 2.930296e+01 | 25/25 |
| V2 on_the_fly only | initial | synthetic_task_loss | 0.000000e+00 | 1.347009e+02 | 7.692508e+01 | 7.833411e+00 | 7.378415e+01 | 25/25 |
| V2 on_the_fly only | initial | synthetic_concept_loss | 0.000000e+00 | 7.656963e+01 | 2.535962e+01 | 2.655634e+00 | 0.000000e+00 | 25/25 |
| V2 on_the_fly only | initial | prototype_loss | 0.000000e+00 | 1.289019e+00 | 3.606423e-01 | 3.939845e-02 | 0.000000e+00 | 25/25 |
| V2 on_the_fly only | initial | base_preservation_loss | 0.000000e+00 | 0.000000e+00 | 2.934929e+01 | 1.950385e+01 | 3.835451e+01 | 25/25 |
| V3 aligned_pool + on_the_fly | initial | original_task_loss | 0.000000e+00 | 0.000000e+00 | 2.087626e+01 | 1.389669e+01 | 2.930296e+01 | 25/25 |
| V3 aligned_pool + on_the_fly | initial | synthetic_task_loss | 0.000000e+00 | 1.428481e+02 | 7.655456e+01 | 7.834828e+00 | 7.364597e+01 | 25/25 |
| V3 aligned_pool + on_the_fly | initial | synthetic_concept_loss | 0.000000e+00 | 8.452637e+01 | 2.591118e+01 | 2.785611e+00 | 0.000000e+00 | 25/25 |
| V3 aligned_pool + on_the_fly | initial | prototype_loss | 0.000000e+00 | 1.323595e+00 | 3.570705e-01 | 3.868117e-02 | 0.000000e+00 | 25/25 |
| V3 aligned_pool + on_the_fly | initial | base_preservation_loss | 0.000000e+00 | 0.000000e+00 | 2.934929e+01 | 1.950385e+01 | 3.835451e+01 | 25/25 |
| V0 legacy | final | original_task_loss | 0.000000e+00 | 0.000000e+00 | 1.658431e+01 | 1.026651e+01 | 2.122165e+01 | 25/25 |
| V0 legacy | final | synthetic_task_loss | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 4.793722e-02 | 25/25 |
| V0 legacy | final | synthetic_concept_loss | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0/25 |
| V0 legacy | final | prototype_loss | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0/25 |
| V0 legacy | final | base_preservation_loss | 0.000000e+00 | 0.000000e+00 | 2.340006e+01 | 1.371567e+01 | 2.783647e+01 | 25/25 |
| V1 aligned_pool only | final | original_task_loss | 0.000000e+00 | 0.000000e+00 | 1.657711e+01 | 1.032653e+01 | 2.119386e+01 | 25/25 |
| V1 aligned_pool only | final | synthetic_task_loss | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 4.667349e-02 | 25/25 |
| V1 aligned_pool only | final | synthetic_concept_loss | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0/25 |
| V1 aligned_pool only | final | prototype_loss | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0/25 |
| V1 aligned_pool only | final | base_preservation_loss | 0.000000e+00 | 0.000000e+00 | 2.337561e+01 | 1.379844e+01 | 2.779346e+01 | 25/25 |
| V2 on_the_fly only | final | original_task_loss | 0.000000e+00 | 0.000000e+00 | 1.683295e+01 | 1.009548e+01 | 2.150242e+01 | 25/25 |
| V2 on_the_fly only | final | synthetic_task_loss | 0.000000e+00 | 2.278731e-01 | 2.235295e-01 | 7.653197e-03 | 1.259271e-01 | 25/25 |
| V2 on_the_fly only | final | synthetic_concept_loss | 0.000000e+00 | 1.549620e+00 | 1.262267e+00 | 3.152778e-02 | 0.000000e+00 | 25/25 |
| V2 on_the_fly only | final | prototype_loss | 0.000000e+00 | 1.022516e+00 | 9.058522e-01 | 3.473584e-02 | 0.000000e+00 | 25/25 |
| V2 on_the_fly only | final | base_preservation_loss | 0.000000e+00 | 0.000000e+00 | 2.370331e+01 | 1.375076e+01 | 2.820151e+01 | 25/25 |
| V3 aligned_pool + on_the_fly | final | original_task_loss | 0.000000e+00 | 0.000000e+00 | 1.687846e+01 | 1.022470e+01 | 2.160356e+01 | 25/25 |
| V3 aligned_pool + on_the_fly | final | synthetic_task_loss | 0.000000e+00 | 2.624205e-01 | 2.451480e-01 | 1.014883e-02 | 1.444867e-01 | 25/25 |
| V3 aligned_pool + on_the_fly | final | synthetic_concept_loss | 0.000000e+00 | 1.460701e+00 | 1.235612e+00 | 4.907764e-02 | 0.000000e+00 | 25/25 |
| V3 aligned_pool + on_the_fly | final | prototype_loss | 0.000000e+00 | 1.031835e+00 | 9.073745e-01 | 4.185425e-02 | 0.000000e+00 | 25/25 |
| V3 aligned_pool + on_the_fly | final | base_preservation_loss | 0.000000e+00 | 0.000000e+00 | 2.375086e+01 | 1.388691e+01 | 2.830789e+01 | 25/25 |

## Margin delta check

| Version | Checkpoint | Mean ΔM | Median ΔM | Positive seed means |
|---|---|---|---|---|
| V0 legacy | initial | 0.012096 | 0.086655 | 2/5 |
| V1 aligned_pool only | initial | 0.012097 | 0.086655 | 2/5 |
| V2 on_the_fly only | initial | 2.893371 | 2.722021 | 5/5 |
| V3 aligned_pool + on_the_fly | initial | 2.830795 | 2.624808 | 5/5 |
| V0 legacy | final | 17.269987 | 16.009785 | 5/5 |
| V1 aligned_pool only | final | 17.220437 | 16.031425 | 5/5 |
| V2 on_the_fly only | final | 22.370904 | 21.052481 | 5/5 |
| V3 aligned_pool + on_the_fly | final | 22.536006 | 21.428766 | 5/5 |

## Go / No-Go

Conservative diagnostic decision rule: require positive real-base and fusion-only ΔM lower 95% t-interval bounds across seeds, positive final real-base seed means in at least 4/5 seeds, and improved target accuracy plus reduced micro/conditional T→B with paired intervals excluding zero against V0, Phase 2 Random Concept, and Phase 2 Generic Mix. This operationalizes 'clearly improved'; five-seed t intervals are descriptive and depend on the usual distribution assumptions. Phase 2 controls are historical references, not new repaired-path controls, so passing does not establish concept-guidance superiority under V3.

- V3 mean target-base margin delta (seed-equal): `22.536006`; positive seed means: `5/5`.
- Aggregation correction: the previous `22.502573` pooled all synthetic samples; `22.536006` averages the five seed means equally, consistently with the mechanism table and confidence interval. The NO-GO decision is unchanged.
- V3 Selected Target Accuracy minus V0: `-0.71 pp`.
- V3 target-micro T→B minus V0: `-0.13 pp`.
- V3 conditional T→B minus V0: `-0.23 pp`.
- Real-base ΔM 95% interval: `[18.552506, 26.519505]`; fusion-only ΔM 95% interval: `[-0.681276, -0.162999]`.
- Repaired-path gradient checks: `PASS` (0 failures).
- Decision under the stated Phase 3A gate: **NO-GO**.
- This report stops at Phase 3A and does not implement or enter Phase 3B.

## Artifacts

- Per-version gradient CSVs, geometry CSVs, and validation outputs: `diagnostic_results/phase3a_cub/`.
- Command manifest: `diagnostic_results/phase3a_cub/phase3a_commands.sh`.
