# CVPR 2027 Final Supplement Experiments

## Delivery status

This delivery contains isolated P0, P1 and P2 run entry points, fail-closed input and checkpoint checks, epoch-boundary recovery, validation evaluators, and a common results exporter. It does not start model training or evaluation. No new model results, conclusion, or result table can exist until the owner runs the commands in `RUN_COMMANDS.md` on the local GPU. The prior audit and history artifacts remain read-only.

Each group writes under its own `strict_cub_supplement/P0`, `P1`, or `P2` root. Every run requires an ASCII run tag. A registered run resumes only when source and protocol hashes match. An unregistered partial directory is preserved and rejected. Training uses the fixed epoch-20/update-1500 endpoint. VAL evaluation is gated on the complete endpoint matrix and cannot select checkpoints, seeds, hyperparameters, thresholds, mappings, or splits. TEST is not opened. [RUN_COMMANDS.md](RUN_COMMANDS.md)

FT0–FT3 are paired fine-tuning seeds sharing one StageA initialization within each group. They are not four independent pretraining replications. Keep every seed, arm, failed attempt, and unfavorable result in the record.

## P0: strict raw-label protocol

Compare B (DINO-Adapter), C (B plus extra concept BCE), D (B plus C3T Top-1), and M (B plus C3T Top-3). All 16 endpoints share a newly trained StageA. StageA starts from the pinned generic ImageNet ResNet-34 weights and uses the fixed 100-epoch, 7,400-update budget. It does not load historical StageA checkpoints, `class_attr_data_10`, legacy pseudo-labels, or class-level target caches.

Keep the audited TRAIN4796 order, authorized TRAIN-L600 membership, and frozen VAL1196 subset. Raw CUB image-level labels are valid only when certainty is exactly 4 and `is_present` is binary. Missing or invalid cells remain masked NaN. Each class/concept reference H uses exactly its three authorized members. H is reliable only when all three labels are valid and identical. Otherwise the stored state is zero and the reliability bit is false. Sample weights, BCE masks, interventions, pseudo-labels, and C3T support are checked against these raw targets. Fresh U pseudo-labels, if used by StageA, are derived only from certainty-4 L targets through the pinned generic ImageNet KNN procedure.

The 112-slot order comes from `data/cub_loader.py::SELECTED_CONCEPTS` and its accompanying `CONCEPT_SEMANTICS`, frozen in the audited `concept_order.json`. Index/name correspondence is verified. The original data scope used to select 112 of 312 attributes is unresolved. Disclose that inherited vocabulary choice and do not claim the vocabulary was selected using TRAIN-only information.

Before StageA, the frozen audit reports 3,345 reliable class-attribute slots, 7,290 ordered class pairs with at least one reliable opposing attribute, and 8,148 potentially eligible C3T L image-attribute slots out of 37,682 valid raw L slots. These are upper-bound coverage figures. Each model's actual Top-1/Top-3 support is separately logged. Zero reliable opposing supervision is a hard STOP. Certainty and unanimity rules are not relaxed after seeing coverage or VAL.

Report Overall accuracy, 200-class Macro-F1, balanced accuracy, worst-class recall, raw image-level certainty-4 concept accuracy/F1, polarity accuracy/macro-F1/alignment, valid support counts, and all paired seed deltas. The strict raw-label protocol changes the supervision source and coverage. Do not compare its absolute accuracy to historical class-proxy protocols as a fair comparison. It does not resolve or erase historical TEST access.

## P1: ordinary margin controls

Compare B, C, C3T Top-3, Margin-Native and Margin-Detached using the historical CUB protocol, StageA0, TRAIN-L600, matched FT0–FT3, and 1,500 updates. Reuse B/C/C3T endpoints only after exact initialization, source, trainable scope, DINO cache, schedule, all batch receipts, optimizer budget, checkpoint, and fixed evaluation record checks pass. The coefficient is preregistered as 0.1. Do not tune it on VAL.

For legal image i, true class y, competitor r among detached-logit Top-3, and concept k, define `m_ir = logits_iy - logits_ir`, `v_irk = stopgrad(W_yk-W_rk)`, `q_irk = v_irk · (e+_ik-e-_ik)`, and `t_irk = H_yk-H_rk`. The mask M contains only authorized valid concept labels with reliable, opposite class references and agreement between the image label and H_yk. C3T minimizes `mean_M softplus(-t_irk q_irk)`.

Margin-Native minimizes `mean_M softplus(-m_ir)`. It repeats each image/rival margin once per valid concept triple and uses the same denominator and support as C3T. Its gradient follows the ordinary classifier, probability, and all context paths active in the class margin. It does not use the polarity sign t or conditional sensitivity q.

Margin-Detached uses `z_ik = stopgrad(p_ik)e+_ik + (1-stopgrad(p_ik))e-_ik` and `m^k_ir = stopgrad(m_ir) + stopgrad(W_yk-W_rk) · (z_ik-stopgrad(z_ik))`, then minimizes `mean_M softplus(-m^k_ir)`. The forward scalar equals the native margin loss. The auxiliary gradient reaches the selected concept's positive/negative Context and its upstream adapter path. It does not directly update the classifier head or probability generator, and it does not include non-target concept Contexts. Its context derivatives are weighted by p and 1-p, unlike C3T's equal-and-opposite signed derivatives. Coefficient equality is not gradient-scale matching.

At fixed first batches, record raw and 0.1-scaled gradient norms by parameter group, nonzero tensors/elements, support counts, and cosine to same-state C3T and base-task gradients. Checkpoint reuse failure is logged and fails closed. Every margin result is reported, including a margin result that exceeds C3T.

## P2: native SSCBM factorial

Compare F0 (native SSCBM), F0+C3T, B (SSCBM+DINO-Adapter), and M (B+C3T Top-3). The new native arms share StageA0, TRAIN-L600, FT0–FT3, and the fixed training schedule, optimizer, views, 20 epochs, and 1,500 updates. C3T uses coefficient 0.1. The intended factors are DINO adaptation and C3T supervision.

Historical B and M endpoints are reused only after their source, initialization, trainable scope, cache, schedule, receipts, update budget, checkpoint, and fixed evaluation records match. Report the no-DINO gain `(F0+C3T)-F0`, DINO gain `M-B`, and interaction `(M-B)-((F0+C3T)-F0)` per seed, with mean and sample SD. Also report classification and class-level concept-proxy metrics, total/trainable parameter counts, SSCBM/adapter MACs, DINO encoder MACs, and combined per-image MACs. MAC counts include convolution/linear products and DINO attention matrix products. Elementwise normalization work is excluded and named in the cost audit.

## Prespecified interpretation

Overall accuracy is the primary classification metric. Macro-F1, balanced accuracy, worst-class recall, concept metrics, and polarity metrics are reported as secondary outcomes. All seed-paired differences, sample SDs, and exact two-sided sign-test values are descriptive. Four fine-tuning seeds do not justify an independent-pretraining or confirmatory significance claim.

- P0 supports strict-protocol effectiveness only if M−B and M−C have positive mean paired Overall deltas and at least three of four paired deltas are positive for each contrast.
- P1 distinguishes C3T from ordinary margins only if C3T Top-3 beats both margin controls on mean paired Overall delta and at least three of four paired seeds for each contrast.
- P2 reports no-DINO and DINO C3T effects separately. An effect is operationally positive when its mean paired Overall delta is positive and at least three of four seed deltas are positive. The interaction is reported with its direction and uncertainty, without a causal or independent-pretraining claim.

These are fixed descriptive decision rules, not checkpoint-selection or tuning rules. If a C3T support gate fails, record STOP and do not alter the label rule, mask, coefficient, or training budget.

## Expected generated results

After the owner's runs complete, the common exporter creates a full per-seed CSV, mean/sample-SD CSV, all ordered paired differences, a conclusion report, a LaTeX table, and a plot for each group. P2 additionally exports per-seed and mean/sample-SD factorial interaction tables. P1 gradient audits and P2 compute-cost measurements remain alongside the standardized result tables. No outcome data are fabricated in this code delivery.
