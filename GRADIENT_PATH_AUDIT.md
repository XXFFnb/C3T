# Gradient Path Audit

## Notation and C3T support

For image i, true class y, detached Top-3 rival r, and concept k, let `m_irk = logits_iy - logits_ir`, `v_irk = stopgrad(W_yk-W_rk)`, `delta_ik = e+_ik-e-_ik`, and `q_irk = v_irk · delta_ik`. Let `t_irk = H_yk-H_rk`. The Boolean mask M admits a triple only for an authorized L image, a valid binary target, reliable opposite class references, and agreement between the raw target and H_yk. Every objective below pools over the same valid triples unless stated otherwise.

The native embedding satisfies `z_ik = p_ik e+_ik + (1-p_ik)e-_ik`, so the conditional derivative of the class margin with respect to p is q. Top-3 rivals are selected from detached logits. Classifier weights used in q are detached.

## C3T Top-3

`L_C3T = (1/N) sum_M softplus(-t_irk q_irk)`, where N is the number of valid image-rival-concept triples. Its direct selected-Context derivatives are `dL/de+_ik = -(1/N) sum_r t_irk sigmoid(-t_irk q_irk) v_irk` and `dL/de-_ik = -dL/de+_ik`, with sums restricted to valid triples.

The auxiliary branch has no direct derivative to p, z, task logits, or the classifier head. It updates the selected concept Context generators. In DINO arms, the gradient can flow through the adapter that supplies those Context generators. Runtime route checks compare autograd to the analytical derivatives and require zero unsupported and secondary-view Context gradients.

## Margin-Native

`L_MN = (1/N) sum_M softplus(-m_irk)`. Each image/rival margin is repeated once per supported concept, preserving the C3T mask and denominator. For one triple, `d softplus(-m)/dm = -sigmoid(-m)`. The derivative then follows the full ordinary margin graph through the classification head and all concept probabilities and Contexts that contribute to the margin. If an image/rival has multiple supported concepts, its ordinary margin gradient is repeated with that multiplicity.

This control optimizes current class separation on C3T's authorized support. It has no explicit polarity sign t or conditional sensitivity q.

## Margin-Detached

Define `z^k_ik = stopgrad(p_ik)e+_ik + (1-stopgrad(p_ik))e-_ik` and `m^k_irk = stopgrad(m_irk) + v_irk · (z^k_ik-stopgrad(z^k_ik))`. Then `L_MD = (1/N) sum_M softplus(-m^k_irk)`. Its forward value equals the native margin loss for every selected triple.

Its derivative with respect to the selected concept embedding is `-sigmoid(-m_irk) v_irk/N`. The positive Context receives this derivative times `stopgrad(p_ik)`, and the negative Context receives it times `1-stopgrad(p_ik)`. The classifier head, margin, and p are detached, so no direct auxiliary gradient reaches the head or probability generator. Unselected concept Contexts are absent from the auxiliary graph. Context gradients can continue upstream through the DINO adapter.

Margin-Detached tests whether a classification margin alone can use a C3T-like direct Context route. It still lacks C3T's polarity target t and conditional sensitivity q. Its positive and negative Context gradients are p-weighted rather than equal and opposite. Both margin controls and C3T use the preregistered 0.1 loss coefficient. The common coefficient is not gradient-scale matching.

## Runtime measurements and checks

P1 records raw and coefficient-scaled total/group gradient norms, active parameter tensors, nonzero gradient elements, valid triples, unique image-concept slots, and cosine to same-state C3T and base-task gradients. Per-update receipts record support at each Top-3 rank. The zero-update check verifies equal Native/Detached forward loss, that Native reaches ordinary classifier/probability paths, and that Detached has no direct classifier/probability-generator gradients while reaching supported Context parameters. `autograd.grad` is used for diagnostics so probes do not accumulate `.grad` or update parameters. [P1 objective and runner](strict_cub_supplement/p1_margin/objectives.py)

P0's explicit StageA intervention mask is limited to L rows and valid certainty-4 cells. The clean SSCBM wrapper rejects caller-supplied intervention policies, so P0 calls the parent SSCBM forward only after sanitizing invalid target values and asserting the exact authorization mask. This makes the bypass local to the audited P0 caller. P0 BCE and C3T masks are independently checked before use.

## P2 factorial estimands

For each FT seed and metric, let `Y00=F0`, `Y01=F0+C3T`, `Y10=B`, and `Y11=M`. The no-DINO C3T effect is `Y01-Y00`. The DINO C3T effect is `Y11-Y10`. The interaction is `(Y11-Y10)-(Y01-Y00)`. Compute these within each paired seed, then report mean and sample SD. Shared StageA does not create independent pretraining replicates.

P2's compute audit reports the native SSCBM/adapter path and certified DINOv2 ViT-B/14 encoder separately and together. It counts Conv2d/Linear and attention matrix multiply-accumulates for the fixed input shape. Elementwise normalization and activation work are excluded and labeled in the saved cost definition.
