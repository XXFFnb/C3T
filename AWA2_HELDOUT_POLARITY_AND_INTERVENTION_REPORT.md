# AwA2 Held-out Concept Polarity and Intervention Analysis

## Delivery status

The first owner GPU run finished ten checkpoints and stopped during the forward comparison for seed 2, C3T Top-1. The failed directory contains no saved endpoint results. The next owner run evaluates all 16 checkpoints and writes the measured report, CSV tables, figures and LaTeX to a new directory.

The analysis reuses `awa2_c3t_fast/runs/independent_replay_20261124/raw_features/` and the 16 epoch-20 B/C/D/M checkpoints in `awa2_c3t_fast/runs/full_experiment_v14/`. It validates the fixed VAL manifest and reconstructs the 50×85 proxy only from the sealed `TRAIN.csv` permission set and `TRAIN_L_concepts.csv`. It also verifies each same-seed B/C/Top-1/Top-3 replay prediction archive against the stored hash and VAL order.

## Frozen analysis rules

- Four seeds, four methods, all 16 existing epoch-20 checkpoints, fixed VAL3700, 50 classes, and 85 concepts.
- Polarity rivals come from the same-seed B logits with the true class excluded. The Top-1 and Top-3 non-true rivals use stable descending order, with the lower class index breaking exact ties.
- Valid polarity slots use the reliable opposite class-proxy states. The proxy is formed from three unanimous TRAIN-L150 rows per class.
- For `t = a_y - a_r`, `v = W_y - W_r`, `Δ = e⁺ - e⁻`, and `q = v·Δ`, Sign Agreement is the strict fraction of `tq > 0`. Normalized Directional Alignment is `tq/(||v||₂ ||Δ||₂)`. Zero-norm valid slots remain in the denominator and contribute alignment 0. Context Difference Norm is `||Δ||₂`.
- Intervention candidates follow fixed same-seed B Top-1 rivals and are ranked by descending `|B signed-q|`, with lower concept index breaking ties. The three fixed budgets are 1, 3, and 5. Only selected probabilities are replaced by the true-class TRAIN-L150 proxy. The contexts, remaining probabilities, and task head stay fixed. Empty candidate sets are no-ops, and all available candidates are used when fewer than the requested budget exist.
- Four-seed summaries use an unweighted mean and sample SD (`ddof=1`). Paired contrasts are C3T Top-1 − B, C3T Top-3 − B, C3T Top-1 − C, and C3T Top-3 − C. All contrasts and negative outcomes are retained.

Intervention results are class-proxy oracle behavior. The AwA2 attributes are class-level rather than image-specific.

## Owner GPU command

The independent replay command used 32 images per forward pass, including a final batch of 20. The older replay manifest omits the batch size. The analysis uses this recorded launch setting for the model and the intervention head and uses the same deterministic FP32 CUDA setup as the independent replay. `--batch-size` controls the CPU geometry block size. The elementwise limits are `atol=3e-6`, `rtol=3e-5`. Every task prediction and every concept decision at 0.5 must also agree. If the comparison fails, `FORWARD_MISMATCH.json` records the checkpoint, the failing tensor, element counts, first affected image and class or concept, and the compared values.

The sealed independent replay recorded zero raw-versus-cache differences for both logits and probabilities across all 16 epoch-20 checkpoints. The failed run used 128-image forwards and did not record the failing element. Its traceback alone cannot distinguish a batch-shape rounding difference from another numerical cause.

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS
CUDA_VISIBLE_DEVICES=0 /home/ubuntu/PycharmProjects/SSCBM-D-CGFS/.venv/bin/python -B -m awa2_c3t_fast.checks.heldout_polarity_intervention \
  --replay-dir awa2_c3t_fast/runs/independent_replay_20261124 \
  --full-run-dir awa2_c3t_fast/runs/full_experiment_v14 \
  --output-dir awa2_c3t_fast/runs/heldout_polarity_intervention_20261124_replay32 \
  --device cuda:0 \
  --batch-size 128
```

The script stops if the output path already exists. Use a new output directory for a later run.

## Generated artifacts

The run directory contains the completed `AWA2_HELDOUT_POLARITY_AND_INTERVENTION_REPORT.md`, per-seed and four-seed summary CSVs, paired-difference CSVs, fixed B concept selections, per-image intervention transitions and margins, forward/input audit JSON, PNG/PDF/SVG figures, and `results_tables.tex`.

## Local checks

The synthetic CPU smoke test exercised paired aggregation and exported the CSV, Markdown, LaTeX and all nine figure files in a temporary directory. Separate injected failures confirmed that the comparator stops on an out-of-tolerance logit even when predictions agree, and on a changed decision even when values are within tolerance.

For seed 2, C3T Top-1, a read-only CPU check used the first 32 VAL IDs in manifest order. Against their archived GPU outputs the maximum absolute differences were `9.536743e-6` for logits and `1.221895e-6` for concept probabilities. Both tensors had zero out-of-tolerance elements, zero changed task predictions and zero changed concept decisions. For the same 32 images on CPU, processing them within a batch of 128 instead of 32 changed logits by up to `3.814697e-6`. The full GPU result is pending.
