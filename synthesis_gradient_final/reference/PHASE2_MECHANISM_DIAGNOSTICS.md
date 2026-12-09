# Phase 2 Mechanism Diagnostics: CUB

## Scope and protocol

- Dataset: CUB-200-2011 only.
- Seeds: 0, 1, 2, 3, 4.
- Frozen method: `protocol_fixed` D-CGFS with `old_spatial`, the existing GT-concept selector, the existing quality score, and the existing fusion gate.
- No boundary-aware selector, `aligned_pool`, on-the-fly synthesis, pair-margin loss, or other v2 method was implemented.
- The primary artifacts are in `diagnostic_results/phase2_cub/`.
- Matched-control trainings were completed for all five seeds. Results and pre-comparison validation are in `PHASE2_MATCHED_CONTROLS_RESULTS.md`; the reproducible command manifest is `diagnostic_results/phase2_cub/matched_control_commands.sh`.

The Phase 1 reference is `PHASE1_CUB_5SEED_RESULTS.md`. Its five-seed D-CGFS minus Fine-tuning differences are: Overall Accuracy `-0.04 pp`, Balanced Accuracy `-0.01 pp`, Selected Target Accuracy `-3.38 pp`, Selected Base Accuracy `+4.88 pp`, target-micro T->B `+2.87 pp`, and conditional T->B `+3.85 pp`.

## 1. Gradient Path Audit

Each loss was independently backpropagated through a loaded Phase 1 D-CGFS checkpoint. The table reports the mean L2 norm over five seeds; `nonzero` is the number of seeds with a nonzero norm.

| Loss | Backbone | Concept context generators | Concept probability generators | c2y model | Graph connected |
|---|---:|---:|---:|---:|---:|
| Original task | 44.275 (5/5) | 22.495 (5/5) | 6.961 (5/5) | 26.191 (5/5) | 5/5 |
| Synthetic task | 0.000 (0/5) | 0.000 (0/5) | 0.000 (0/5) | 0.027 (5/5) | 5/5 |
| Synthetic concept | 0.000 (0/5) | 0.000 (0/5) | 0.000 (0/5) | 0.000 (0/5) | 0/5 |
| Prototype | 0.000 (0/5) | 0.000 (0/5) | 0.000 (0/5) | 0.000 (0/5) | 0/5 |
| Base preservation | 48.971 (5/5) | 21.441 (5/5) | 5.266 (5/5) | 20.344 (5/5) | 5/5 |

Evidence: `gradient_path_audit_seed0.csv` through `gradient_path_audit_seed4.csv`.

**Diagnostic conclusion.** The recorded synthetic feature, synthetic concept embedding, and base concept probabilities are detached payloads. Therefore the synthetic task loss reaches only `c2y_model`; the synthetic concept and prototype losses are numerically present but disconnected from all four requested modules. Original task and base-preservation losses do update the complete model. This is the direct autograd explanation for why the nominal synthetic concept/prototype objectives cannot shape the backbone or concept generators in the frozen legacy path.

## 2. Synthetic Feature Geometry

All saved synthetic samples were measured against the target and base concept prototypes. Across 11,682 samples and five seeds:

| Quantity | Mean | Median | Std |
|---|---:|---:|---:|
| Real base -> target prototype distance | 2.626 | 2.510 | 0.798 |
| Synthetic -> target prototype distance | 4.240 | 4.300 | 0.379 |
| Synthetic -> base prototype distance | 4.212 | 4.223 | 0.398 |
| Base -> target direction projection | 0.469 | 0.456 | 0.183 |
| Target-vs-base margin before | -9.140 | -8.270 | 5.477 |
| Target-vs-base margin after | -9.140 | -8.270 | 5.477 |
| Margin delta | 0.000 | 0.000 | 0.000 |
| Synthetic feature norm | 25.590 | 25.586 | 2.068 |

Per-seed geometry files are `synthetic_feature_geometry_seed0.csv` through `synthetic_feature_geometry_seed4.csv`.

**Diagnostic conclusion.** The direction projection is positive, so the old spatial fusion has a component in the target direction. However, synthetic points are farther from the target prototype than the real base concept probabilities and are, on average, essentially equidistant from target and base prototypes. This is an abnormal/intermediate region rather than a clean target relocation. The unchanged before/after task margin is expected from the legacy call: task logits are evaluated with the detached base concept probabilities (`cbase`), so the saved synthetic feature cannot change this margin in that diagnostic path. This geometry therefore does not support a claim that legacy synthesis directly moves the classifier margin toward target.

## 3. Concept Selection Validity

For each of 25 selected target-base pairs (five seeds), held-out test images from the target class were evaluated. The selected intervention replaces the selected concepts with the target prototype; the random intervention replaces an equal number of randomly chosen concepts with the same target-prototype values. Random indices are fixed by `(seed, pair_id)`.

| Held-out intervention | Mean signed margin change | Mean absolute margin change |
|---|---:|---:|
| Selected concepts | 11.873 | 11.873 |
| Equal-size random concepts | 1.110 | 1.148 |

Selected concepts produced a larger absolute target-vs-base margin change in `25/25` pairs. The complete rows are in `selector_intervention_seed0.csv` through `selector_intervention_seed4.csv`; each file now contains five pair-level held-out rows plus five pair-level reference rows.

**Diagnostic conclusion.** The selector is not validated by reusing a training-time GT gap alone: on held-out target images, selected concepts have materially greater classifier-margin sensitivity than equal-size random concepts. This supports selector validity as a causal intervention result. It does not establish that the legacy feature synthesis uses that signal effectively, because the gradient and geometry audits show separate downstream disconnections.

## 4. Matched Mechanism Controls

The control matrix is implemented in `step2_synthesize_data.py` and emitted in `matched_control_commands.sh`:

1. Full legacy D-CGFS (`pair_topk_filter`)
2. Random Concept (`random_concept`)
3. Random Pair (`pair_topk_filter --pair-randomize`)
4. Generic feature augmentation / unguided mixing (`generic_mix --fixed-alpha 0.5`)
5. No localization (`no_localization`)

GPU execution command:

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS
bash diagnostic_results/phase2_cub/matched_control_commands.sh
```

The full legacy run is generated first. Each other control then receives
`--matched-counts-csv` pointing to the full-legacy metadata and samples exactly
the same number of synthetic rows per `pair_id` (with a fixed seed). All five
methods use the same train-source auxiliary directory, Step 3 `epochs=20`,
`max-train-batches=0`, batch size, base-preservation setting, and checkpoint/pair
file for that seed. The command file now also runs Step 4 with the same
baseline, pair file, split, and evaluation seed for every produced checkpoint.

The commands were executed on GPU. The resulting metadata and training budgets
were checked before comparison: every control matches the Full legacy count for
each `pair_id`, and the five methods have identical optimizer budgets within
each seed. The complete per-seed and mean +/- standard deviation metrics are in
`PHASE2_MATCHED_CONTROLS_RESULTS.md`.

## 5. Target/Base Failure Analysis

`target_base_failure_analysis.csv` contains 25 rows (5 seeds x 5 selected pairs), with baseline and D-CGFS target accuracy, T->B, conditional T->B, base accuracy change, synthetic count, selected concepts, quality score, and fusion gate statistics.

| Pair-level statistic | Mean |
|---|---:|
| Baseline target accuracy | 41.71% |
| D-CGFS target accuracy | 43.80% |
| Baseline T->B | 10.43% |
| D-CGFS T->B | 11.72% |
| Baseline conditional T->B | 17.30% |
| D-CGFS conditional T->B | 21.92% |
| Baseline base accuracy | 53.20% |
| D-CGFS base accuracy | 55.38% |
| Base accuracy change | +2.18 pp |
| Synthetic sample count | 467.3 (median 500; range 7-500) |
| Quality-score mean | -1.393 |
| Fusion-gate mean | 0.947 |

At pair level, base accuracy increased in `14/25` pairs, target accuracy decreased in `8/25`, and T->B increased in `11/25`. The aggregate target accuracy against the SSCBM baseline is slightly higher, but the Phase 1 target deficit is against Fine-tuning (`-3.38 pp`). Thus the evidence supports a target/base tradeoff rather than a universal target collapse.

**Diagnostic conclusion.** The base-preservation term has a full-model gradient and the fusion gate is nearly constant and high (`0.947`), while synthetic task supervision reaches only the classifier head. The resulting update pressure can preserve or strengthen base decision regions without learning a target feature/concept path. When target samples remain on the wrong side of the target-base boundary, this manifests as higher base accuracy together with unchanged or worse target-to-base confusion. Negative quality means are also common, and several pairs retain fewer than 500 samples after filtering; these are recorded facts, not additional algorithmic claims.

## Final evidence-based interpretation

The Phase 2 evidence is consistent with four simultaneous properties of the legacy protocol:

1. Ordinary task and base-preservation paths train the full model.
2. Synthetic task supervision is classifier-head-only, and synthetic concept/prototype losses are disconnected.
3. Old spatial fusion produces intermediate/abnormal concept geometry rather than a reliable target prototype move.
4. The GT-derived selector identifies concepts that are genuinely margin-sensitive on held-out target images, but that valid signal is not transmitted through the detached synthetic concept/prototype path.

Together these explain why overall and balanced accuracy can remain close to Fine-tuning while selected-target performance and T->B do not improve, and why base accuracy can rise. This report stops at mechanism diagnosis; it does not implement or recommend D-CGFS v2.
