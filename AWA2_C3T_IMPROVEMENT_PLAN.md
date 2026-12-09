# AwA2 C3T Improvement Plan

## Scope and status

This plan uses the existing AwA2 closed-set v2 data split and selected StageA100 checkpoint. The reference run is `awa2_c3t_fast/runs/full_experiment_v14`; its selected StageA checkpoint is `awa2_c3t_fast/runs/stagea_crop_first_v10/stagea/final_epoch100.pt`, SHA-256 `287cca67f8b554c4c58ad06a964fbad0523b4eb665ac67bd32172a77acd76a90`. The run records 29,773 TRAIN images, 150 TRAIN-L images, 3,700 VAL images, and 3,765 TEST images. TRAIN feature extraction is already complete and is reusable after hash verification.

No existing model, result, or checkpoint is changed by this work. No GPU experiment is run here. New runs are isolated under `awa2_c3t_fast/runs/awa2_c3t_improvements_ft0` and use FT0 only. Their results are exploratory and cannot establish independent generalization.

## What the existing implementation does

For both actual FT views, the unchanged base objective is

`L_B = CE + 0.05 * KL + 0.10 * BCE_L`.

`CE` averages the two views, `KL` distills from the frozen same-view StageA teacher, and `BCE_L` applies only to the 150 authorized TRAIN-L rows. TRAIN-U concept targets are NaN and are rejected if they reach the labeled BCE path. The normal Top-3 arm adds `0.10 * L_C3T`.

The C3T implementation selects the three highest-logit rival classes after excluding the true class. It detaches the rival selection and class-head weights, then forms polarity margins from the positive and negative context vectors. A slot is eligible only for a TRAIN-L row, a finite binary TRAIN-L concept target, reliable class attributes for both classes, opposite source/rival attribute states, and a target matching the source class state. Class attribute states and reliability are built from TRAIN-L, not VAL or TEST. The loss is the mean softplus over valid row/concept/rival triples. Its gradient reaches the context path; it has no direct gradient through the detached rival ranking or detached classifier weights.

The AwA2 dimensions are compatible with this implementation: 50 classes, 85 concepts, 32-dimensional positive/negative contexts, and a class head shaped for 50 x 85 x 32. The supervised concept targets are still class-level attribute proxies inferred from only three labeled TRAIN examples per class. They are not image-level concept ground truth, so proxy mismatch is a plausible source of noisy supervision, not a demonstrated implementation defect.

## Existing evidence and likely mechanisms

The fixed v14 receipts confirm equal original FT budgets: every seed/arm has 20 epochs, 9,320 optimizer updates, and 595,460 TRAIN image exposures. StageA and feature-cache identities match across the original B/C/D arms. Thus the reported Top-3 result is not explained by a shorter budget or a different StageA checkpoint.

The accumulated C3T supervision differs between Top-1 and Top-3:

| Arm | Valid triples across FT0-FT3 | Unique supervised slots | Legal TRAIN-L slots | Mean triples per unique slot |
|---|---:|---:|---:|---:|
| Top-1 | 58,014-58,499 | same as valid triples | 255,000 | 1.00 |
| Top-3 | 187,840-188,007 | 120,069-120,483 | 255,000 | about 1.56 |

These are totals over all 20 epochs. Top-3 yields about 47% unique-slot coverage, compared with about 23% for Top-1, while repeatedly supervising some slots through multiple rivals. Since the loss is averaged over valid triples rather than unique slots, repeated rival supervision changes the effective contribution pattern. This is a concrete mechanism to test, but the counts alone do not prove that repetition caused the metric decline.

For Top-3 FT0, epoch-20 mean raw losses in `epoch_curves.json` are approximately CE 0.01719, KL 0.92485, labeled BCE 0.00967, and C3T 0.16430. After the objective weights, the corresponding contributions are CE 0.01719, KL 0.04624, BCE 0.00097, and C3T 0.01643. The C3T scalar contribution is therefore about 17 times the original BCE scalar contribution at this epoch, while remaining below the weighted KL contribution. This is evidence of relative loss scale, not gradient scale.

The existing engine logs total/grouped trainable gradient norms and the weighted C3T gradient norm at sparse updates. It does not log separate CE, KL, BCE, and C3T gradient vectors or their cosine similarities. Therefore the existing AwA2 logs cannot establish whether C3T conflicts with BCE, nor whether its gradient norm is too large relative to the BCE gradient. Existing CUB gradient diagnostics are not AwA2 evidence and cannot resolve that question across datasets.

The normalization is per valid C3T triple. Because AwA2 and CUB differ in class/concept counts, attribute reliability patterns, and the number of valid polarity pairs, a fixed `lambda_C3T=0.10` does not guarantee equal effective gradient strength across datasets. Current logs establish different supervision coverage and relative scalar losses on AwA2, but they do not isolate normalization as the cause.

## Minimal interventions

The existing B, C, and Top-3 arms plus E1 form the intended 2 x 2 intervention at FT0: extra BCE absent/present crossed with Top-3 C3T absent/present. Since only FT0 is run initially, this is an exploratory within-seed contrast, not a four-seed factorial result.

| Candidate | Objective | What it tests | Added full-budget cost |
|---|---|---|---:|
| E1 | `L_B + 0.10 * BCE_L + 0.10 * L_C3T` | Whether one additional TRAIN-L BCE term offsets the concept-metric drop while holding Top-3 C3T fixed | 9,320 updates |
| E2-0.05 | `L_B + 0.05 * L_C3T` | Whether halving the C3T contribution improves the tradeoff | 9,320 updates |
| E2-0.025 | `L_B + 0.025 * L_C3T` | Whether quartering the C3T contribution improves the tradeoff | 9,320 updates |

E1's extra BCE is exactly the same TRAIN-L-only BCE definition as the base term, with the same 0.10 weight; it is an intentional second copy, matching the existing B/C factor definition. E2 keeps Top-3 selection, masking, valid-triple mean normalization, all other objective terms, and optimizer unchanged; only the coefficient multiplying C3T changes.

The three candidates add 27,960 updates total. The existing Top-3 FT0 receipt took about 908 seconds for 9,320 updates, so a serial estimate is about 45.4 minutes of GPU training, plus fixed-final evaluation. The already-computed TRAIN feature cache avoids repeating image decoding and both frozen-backbone feature extraction passes. This estimate is based on the prior run and is not a runtime guarantee.

## Fairness and data permissions

- All candidates load the exact v14 StageA100 checkpoint and verified two-view TRAIN feature cache; cache preparation copies only TRAIN assets and does not touch the old run's results.
- Each candidate resets Python, NumPy, and Torch RNGs to FT0 seed 0, uses the same 20-epoch no-replacement FT0 schedule, batch size 64, 9,320 updates, 595,460 exposures, FP32/no AMP/no TF32, and the existing Adam parameter groups and learning rates.
- Each candidate starts from a fresh copy of the same StageA state and the same zero-initialized adapter. No candidate resumes another candidate's weights.
- Training uses the existing TRAIN-only guard. The new loss path uses only TRAIN task labels, TRAIN-L concept labels, and TRAIN-L-derived class attributes; no VAL/TEST concept labels are used for supervision, threshold selection, model selection, or checkpoint selection.
- Evaluation is permitted only after all three predeclared candidate checkpoints are complete and hash-sealed. It evaluates each fixed epoch-20 checkpoint once on the fixed VAL split, uses the existing 0.5 concept threshold, and never selects an epoch or candidate. TEST remains closed.
- The summary includes the existing FT0 B/C/Top-3 numbers as context but does not overwrite them. FT0 comparisons are exploratory; no claim of improvement or generalization is made. FT1-FT3 are left for the owner to authorize after reviewing these results.

## Outputs and decision rule

The scripts create per-candidate immutable identities, checkpoints, loss/gradient diagnostics, fixed-VAL metrics, and `AWA2_C3T_IMPROVEMENT_RESULTS.md`. The report contains Overall Accuracy, Task Macro-F1, Balanced Accuracy, Concept Accuracy, and Concept Macro-F1 for original FT0 B/C/Top-3 and the three new candidates. It labels all new results as FT0 exploratory and does not calculate a multi-seed mean or standard deviation from one seed.

The candidate diagnostics record raw and weighted loss values, valid triple/unique-slot coverage, component gradient norms, and the cosine between the actual weighted C3T gradient and the labeled BCE gradient. These measurements can test scale and conflict on the new runs; they cannot retroactively recover the missing BCE gradient from old runs. Any lack of metric improvement will be reported as observed.
