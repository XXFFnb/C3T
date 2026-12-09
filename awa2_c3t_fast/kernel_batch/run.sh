#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
task_python=/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/.venv/bin/python
task_run=awa2_c3t_fast/runs/stagea_batched_v9
mkdir -p "$task_run"
exec > >(tee -a "$task_run/console.log") 2>&1
"$task_python" -B -m awa2_c3t_fast.kernel_batch.run --stage native --device cuda:0 --run-dir "$task_run"
exec "$task_python" -B -m awa2_c3t_fast.kernel_batch.run --stage train --device cuda:0 --run-dir "$task_run"
