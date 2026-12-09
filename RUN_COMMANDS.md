# Owner Run Commands

Run these commands from the repository root using the project's configured `.venv` interpreter. The commands below are for the owner's GPU workstation. They are provided for execution by the owner. This delivery has not started model training or VAL evaluation and has not accessed TEST.

Each experiment group has its own run root and run tag. Choose a fresh tag for a new registered run. Reuse that same tag across its stages so epoch-boundary recovery can validate the run identity. A changed source/protocol hash requires a new tag. Do not delete partial runs. Preflight and zero-update checks do not select models or inspect VAL.

## P0: strict raw labels

The reviewed raw-label coverage artifact is already saved at `strict_cub_supplement/P0/runs/raw_supervision_v6`. The runner verifies its raw annotation, TRAIN, membership, concept-order, and target hashes. Avoid rerunning `raw_supervision.py` with its default output because output creation is exclusive.

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS
.venv/bin/python -B -m strict_cub_supplement.p0_strict.runner --stage preflight --run-tag strict_raw_ft_v6
.venv/bin/python -B -m strict_cub_supplement.p0_strict.runner --stage ft --run-tag strict_raw_ft_v6 --device cuda:0 --seed all --arm all
.venv/bin/python -B -m strict_cub_supplement.p0_strict.runner --stage evaluate --run-tag strict_raw_eval_v7 --device cuda:0
```

The preflight must report reliable H slots, opposing ordered class pairs, and potential C3T slots before StageA. A STOP is final for this fixed label protocol. StageA trains one fresh generic-weight initialization. FT binds B/C/D/M and FT0–FT3 to its hash. VAL1196 is opened only by the final evaluator after all 16 endpoints are complete. Results appear under `strict_cub_supplement/P0/runs/strict_raw_ft_v6/`, including `per_seed_metrics.csv` and `FINAL_VAL_COMPLETE.json`.

The current tag contains the completed StageA endpoint from strict_raw_sign_audit_v5. Only its auxiliary class-weight metadata was converted to a tensor. The completion receipt records the original and converted checkpoint hashes and the verified final model-state hash. Continue at FT.

For a resumable partial FT call, retain the same tag and specify a registered subset such as `--seed 0 --arm B`. Run the full `--seed all --arm all` command after any partial calls so the endpoint matrix gate can complete.

## P1: margin controls

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS
.venv/bin/python -B -m strict_cub_supplement.p1_margin.runner --stage preflight --run-tag margin_eval_v12
.venv/bin/python -B -m strict_cub_supplement.p1_margin.runner --stage check --run-tag margin_eval_v12 --device cuda:0
.venv/bin/python -B -m strict_cub_supplement.p1_margin.runner --stage train --run-tag margin_eval_v12 --device cuda:0 --seed all --arm all
.venv/bin/python -B -m strict_cub_supplement.p1_margin.runner --stage evaluate --run-tag margin_eval_v12 --device cuda:0
```

Preflight checks all reused B/C/C3T Top-3 history endpoints and receipts. The zero-update check verifies the Top-3 support and Native/Detached gradient routes before any optimizer step. Train the two new margin arms for all four FT seeds. Final evaluation uses epoch-20 endpoints and writes all 20 arm/seed records to `per_seed_metrics.csv`, with historical VAL use identified per row. Gradient norms, directions, support counts, and optimizer receipts remain under the same P1 run directory.

Earlier P1 preflight attempts stopped on audit-guard registration, history-field normalization, and a gate variable error. Their failure records remain under their run tags. `margin_eval_v12` passes the exact history gate for B/C/C3T-Top3 across all four seeds. Use the new tag above because the assertion/audit source changed. Historical P1/P2 evaluation uses the original VAL1198 protocol. P0 alone uses the frozen VAL1196 subset.

If history reuse checks fail, preserve the failure record. The run must not be reported as a complete five-arm comparison unless the missing matched control is independently rerun under a registered P1 protocol.

## P2: native SSCBM factorial

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS
.venv/bin/python -B -m strict_cub_supplement.p2_native.runner --stage preflight --run-tag native_factorial_owner_run_v5
.venv/bin/python -B -m strict_cub_supplement.p2_native.runner --stage check --run-tag native_factorial_owner_run_v5 --device cuda:0
.venv/bin/python -B -m strict_cub_supplement.p2_native.runner --stage train --run-tag native_factorial_owner_run_v5 --device cuda:0 --seed all --arm all
.venv/bin/python -B -m strict_cub_supplement.p2_native.runner --stage evaluate --run-tag native_factorial_owner_run_v5 --device cuda:0
```

Preflight verifies historical B/M reuse. The zero-update native check must pass before optimization. Train F0 and F0+C3T for FT0–FT3. Final evaluation checks all 16 factorial cells and produces `per_seed_metrics.csv`, `interaction_per_seed.csv`, and `compute_costs.csv`. The MAC audit counts the SSCBM/adapter forward path plus the certified DINOv2 ViT-B/14 encoder for DINO arms.

If any reused historical B/M endpoint fails its exact-match gate, preserve the failure record. Do not report a complete factorial until the mismatched cell has been rerun under a registered P2 protocol.

## Unified result exporter

Only run these after the corresponding `FINAL_VAL_COMPLETE.json`, `FINAL_P1_COMPLETE.json`, or `FINAL_P2_COMPLETE.json` exists. Use a new, empty summary output directory for each export.

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS
.venv/bin/python -B -m strict_cub_supplement.summarize --group P0 --input strict_cub_supplement/P0/runs/strict_raw_eval_v7/per_seed_metrics.csv --output strict_cub_supplement/P0/runs/strict_raw_eval_v7/summary
.venv/bin/python -B -m strict_cub_supplement.summarize --group P1 --input strict_cub_supplement/P1/runs/margin_eval_v12/per_seed_metrics.csv --output strict_cub_supplement/P1/runs/margin_eval_v12/summary
.venv/bin/python -B -m strict_cub_supplement.summarize --group P2 --input strict_cub_supplement/P2/runs/native_factorial_owner_run_v5/per_seed_metrics.csv --output strict_cub_supplement/P2/runs/native_factorial_owner_run_v5/summary
```

Each summary includes the full ordered per-seed CSV, mean/sample-SD CSV, paired differences and exact two-sided sign-test values, a generated conclusion, a LaTeX table, and an Overall plot. P2 also includes per-seed and mean/sample-SD interaction CSVs and a factorial-interaction LaTeX table. The P2 run directory retains the parameter/MAC file. For four-seed completeness, the exporter rejects missing arms, duplicate endpoints, or non-epoch-20/non-1,500-update values. It treats paired tests and thresholds as descriptive only.

No result tables or conclusions are generated until these owner-run evaluations finish. The exporter consumes saved result CSVs only and never loads a model or opens TEST.

### P2 v5 已完成训练后的评价恢复

在项目根目录运行。认证环境的 PyTorch CPU 线程数为 4。先比对设备和后端，再用同一环境启动评价。

```bash
(
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
tag=native_factorial_owner_run_v5
out="strict_cub_supplement/P2/runs/$tag"
.venv/bin/python -B - <<'PY'
import torch
from dino_sscbe.method import ROOT, environment, read_json
from multi_competitor_c3t.method import config

c, *_ = config()
expected = read_json(ROOT / c["dino"]["origin_run"] / "teacher/train_features_audit.json")["environment"]
actual = environment(torch.device("cuda:0"))
diff = {k: (actual.get(k), expected.get(k)) for k in actual.keys() | expected.keys()
        if actual.get(k) != expected.get(k)}
if diff:
    raise SystemExit(f"DINO environment mismatch (actual, expected): {diff}")
print("P2_DINO_ENV_MATCH")
PY
.venv/bin/python -B -m strict_cub_supplement.p2_native.runner --stage evaluate --run-tag "$tag" --device cuda:0
.venv/bin/python -B -m strict_cub_supplement.summarize --group P2 --input "$out/per_seed_metrics.csv" --output "$out/summary"
)
```

### P2 最终评价恢复（native_factorial_eval_v6）

已校验并链接 v5 八个最终权重。于项目根目录运行：

```bash
(
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
tag=native_factorial_eval_v6
out="strict_cub_supplement/P2/runs/$tag"
.venv/bin/python -B -m strict_cub_supplement.p2_native.runner --stage evaluate --run-tag "$tag" --device cuda:0
.venv/bin/python -B -m strict_cub_supplement.summarize --group P2 --input "$out/per_seed_metrics.csv" --output "$out/summary"
)
```

### P1 VAL 评价恢复（margin_eval_v12）

v7 的 8 个 Margin 最终 checkpoint 已按训练审计哈希验证并链接至 v8。于项目根目录仅运行评价和汇总：

```bash
(
set -e
tag=margin_eval_v12
out="strict_cub_supplement/P1/runs/$tag"
.venv/bin/python -B -m strict_cub_supplement.p1_margin.runner --stage evaluate --run-tag "$tag" --device cuda:0
.venv/bin/python -B -m strict_cub_supplement.summarize --group P1 --input "$out/per_seed_metrics.csv" --output "$out/summary"
)
```
