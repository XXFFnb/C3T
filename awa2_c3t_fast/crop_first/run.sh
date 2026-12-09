#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
task_python=/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/.venv/bin/python
task_run=awa2_c3t_fast/runs/stagea_crop_first_v10
mkdir -p "$task_run"
exec > >(tee -a "$task_run/console.log") 2>&1
"$task_python" -B - <<'PY'
import json,time
from pathlib import Path
source=Path('awa2_c3t_fast/runs/stagea_batched_v9')
pid=json.loads((source/'runtime/IPC_PATH.json').read_text())['owner_pid']
for second in range(180):
    if not (Path('/proc')/str(pid)).exists():
        break
    if second%15==0:
        print('WAIT_FOR_INTERRUPTED_SOURCE_WORKER_CLEANUP',pid,flush=True)
    time.sleep(1)
else:
    raise RuntimeError('Source has not exited; leave both checkpoints untouched')
PY
"$task_python" -B -m awa2_c3t_fast.crop_first.run --stage native --device cuda:0 --run-dir "$task_run"
exec "$task_python" -B -m awa2_c3t_fast.crop_first.run --stage train --device cuda:0 --run-dir "$task_run"
