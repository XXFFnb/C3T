#!/usr/bin/env bash
# Invoke with bash so the caller keeps its own shell options.
set +e
set -u
set -o pipefail

case "${1-}" in
    '') mode=run ;;
    --check-only) mode=check ;;
    *) printf '用法: bash %s [--check-only]\n' "${BASH_SOURCE[0]}" >&2; exit 2 ;;
esac
if (( $# > 1 )); then exit 2; fi

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P) || exit 1
cd -- "$project_dir" || exit 1
runs="$project_dir/polarity_intervention/runs"
out="$runs/stagea0_ft0123"
mkdir -p -- "$runs/logs" || exit 1
log=$(mktemp --suffix=.log "$runs/logs/$mode-$(date +%Y%m%d-%H%M%S)-XXXXXX") || exit 1
printf '本次日志 %s\n' "$log"

run_module() {
    printf '\n执行 %s\n' "$*"
    "$project_dir/.venv/bin/python" -u -B -m "$@"
}

workflow() {
    export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4
    if [[ "$mode" == run ]]; then
        exec 9>"$runs/owner.lock" || return 1
        flock -n 9 || { printf '另一个正式运行持有运行锁。\n' >&2; return 1; }
    fi
    run_module polarity_intervention.checks || return
    run_module polarity_intervention.predict --check-inputs || return
    if [[ "$mode" == check ]]; then return 0; fi

    if [[ ! -f "$out/PREDICTIONS_COMPLETE.json" ]]; then
        if [[ -f "$out/STOP.json" ]]; then
            local backup
            backup=$(mktemp -d "$runs/stopped-XXXXXXXX") || return
            mv -T -- "$out" "$backup/stagea0_ft0123" || return
            printf '上次停止的预测及其回执已保存在 %s/stagea0_ft0123\n' "$backup"
        fi
        run_module polarity_intervention.predict || return
    fi
    if [[ ! -f "$out/EVALUATION_COMPLETE.json" ]]; then
        run_module polarity_intervention.score || return
    fi
    run_module polarity_intervention.summarize
}

workflow 2>&1 | tee "$log"
status=$?
printf '\n退出码 %s，日志 %s\n' "$status" "$log" | tee -a "$log"
exit "$status"
