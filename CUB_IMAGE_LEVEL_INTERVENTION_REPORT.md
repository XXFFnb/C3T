# Image-level concept intervention with original CUB annotations

The evaluation protocol and the owner-run entry point are ready. The official accuracy changes, paired seed differences, and figures will be available in the [generated English results report](cub_image_level_intervention/runs/val1196_cert4/CUB_IMAGE_LEVEL_INTERVENTION_REPORT.md) after the 16-checkpoint evaluation completes.

## Owner command

Run from the project root with the project interpreter. The archived unified CUB evaluation uses FP32 CPU inference, batch size 16 and four intra-op threads.

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -B -m cub_image_level_intervention.evaluate
```

The command writes to a fresh `cub_image_level_intervention/runs/val1196_cert4/` directory. Its final `COMPLETE` line gives the absolute path. The [submission bundle](cub_image_level_intervention/runs/val1196_cert4/CUB_IMAGE_LEVEL_INTERVENTION.zip) contains all of the following.

| File | Contents |
| --- | --- |
| CUB_IMAGE_LEVEL_INTERVENTION_REPORT.md | English protocol, coverage, replay, task and concept results, diagnostics and limitations |
| metrics_per_seed.csv | FT0–FT3 for every method, budget and diagnostic |
| metrics_summary.csv | Four-seed means and sample SD for every reported measure |
| paired_comparisons.csv | Matched differences, mean and sample SD for all six method pairs |
| image_level_intervention.tex | English supplement text and standalone LaTeX table fragments for the CVPR template |
| intervention_curve.pdf | Vector plot of accuracy gain across the three budgets, with sample SD |
| concept_support.csv | Ordered native slot, original attribute ID/name, valid positives, negatives and coverage |
| selected_concepts.csv | Ordered zero-based selections and number of eligible slots per image and seed |
| audit.json | Input identities, VAL-only annotation and selection provenance, baseline checks and output digests |

## Source and coordinate audit

The CUB release identifies the raw file as image-level MTurk responses with image ID, attribute ID, binary presence, certainty ID and response time. The released codebook assigns 1 to *not visible*, 2 to *guessing*, 3 to *probably* and 4 to *definitely*. The program checks the release documentation, definitions, historical annotation source receipt and individual authorized raw-data blocks before using their contents. [Release README](data/CUB_200_2011/README) · [Certainty definitions](data/CUB_200_2011/attributes/certainties.txt)

The training loader's complete 312-name vocabulary matches the official one-based attribute definitions. Every one of the 112 selected zero-based indices, ordered names and native model columns matches the checkpoint-era order. For example, slot 0 maps to raw ID 2, `has_bill_shape::dagger`, and slot 111 maps to raw ID 312, `has_wing_pattern::multi-colored`. The order receipt is `cc958839cf3e9c74d83a0995f755786b59dd1499beb05aab0eadb1ee1fd4dd82`. [Release vocabulary](data/CUB_200_2011/attributes.txt) · [Sealed native order](c3t/runs/seed0/concept_order.json)

The fixed mask removes image IDs 3310 and 10474 from the historical 1,198 validation images. All 1,196 retained IDs match release paths and belong to the official training partition. The production reader uses an immutable list of byte intervals and validates an individual digest before parsing each image. Its reads from the mixed attribute file are restricted to those intervals. The index records offsets, lengths and checksums. Its SHA-256 is `47b68eb15135891b2ecced5f8aaca51fd267fea0ac8418e164389bab8680e145`. [Validation exclusions](cub_val1196/runs/sensitivity_v1/VAL1196_mask.csv) · [Authorized byte intervals](cub_image_level_intervention/val1196_annotation_ranges.csv)

## Experimental design

We evaluate the 16 archived StageA0 endpoints at epoch 20 and update 1,500, spanning B, C, C3T Top-1 and C3T Top-3 at FT0–FT3. The archived intervention outputs contain probabilities and pre-intervention logits. We reconstruct positive and negative contexts from the sealed feature caches and original frozen checkpoint using the native CPU forward. For every retained image, both logits and probabilities must reproduce the prior unified forward within its frozen tolerances, with identical task predictions and thresholded concept decisions. Class prediction uses the native FP32 head before and after intervention. [Archived evaluation receipt](cub_concept_intervention/runs/stagea0_ft0123/EVALUATION_COMPLETE.json)

An image-slot is eligible when it has at least one legal binary certainty-4 response and the qualifying responses agree. Missing, conflicting and lower-certainty responses stay masked. Within each image and seed we sort eligible slots by increasing absolute distance of B's probability from 0.5 and then by ascending native concept index. All four methods receive the same ordered prefix for each budget of 1, 3 and 5. Every selected probability is replaced with its image-level response while both context vectors and the task head remain fixed. If the budget exceeds availability we use all eligible slots. Every image remains in the task denominator, including images receiving zero interventions.

We use task labels for task scoring and the retrospective diagnostic. Only after freezing each budget's selection do we compare its responses with the corresponding species' inherited TRAIN-L600 proxy. We separately intervene on just the agreeing and just the disagreeing selected slots, starting each time from the same untouched model output. Each diagnostic reports selected slot count, images touched, corrected and newly introduced errors, and accuracy change across all 1,196 images. The CSV files also include change per touched image when this denominator is positive. The two diagnostic gains can interact through the classifier decision.

## Metric definitions and interpretation

- Concept accuracy pools correct decisions at probability at least 0.5 across valid image-slot pairs. Positive-state concept F1 is macro-averaged over slots with any valid response, taking zero for a zero F1 denominator. Concept balanced accuracy averages half the sum of positive and negative recall over slots supported in both states. Coverage is the fraction of all 133,952 image-slot pairs with a valid response.
- Each task measure uses all 1,196 images. Macro-F1 averages over the fixed 200 species with zero for an undefined F1 denominator. Balanced accuracy averages per-species recall over supported species. Gain in percentage points equals 100 times (corrected errors minus newly introduced errors) divided by 1,196.
- Each method receives equal weight for each of its four seeds. Sample SD uses divisor 3. A paired contrast subtracts two methods at identical seed, budget and diagnostic before calculating its mean and sample SD. Per-seed values and all signs are retained.
- The responses describe original images. The frozen model sees center crops. Inherited class proxies and manual image responses may share upstream annotation sources. The seeds share a split and StageA0. The experiment measures behavior under the specified intervention. Historical data leakage and causal interpretability remain unresolved.

To repeat the bounded CPU check, run `.venv/bin/python -B -m cub_image_level_intervention.smoke --real-batch`. It exercises synthetic edge cases and exactly one original 16-lane batch for FT0/B, including an excluded lane. It writes temporary test artifacts only. [Evaluation entry point](cub_image_level_intervention/evaluate.py) · [Bounded CPU checks](cub_image_level_intervention/smoke.py)
