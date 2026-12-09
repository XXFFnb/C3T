#!/usr/bin/env bash
set -euo pipefail

# Phase 1 only: protocol validation for the original D-CGFS configuration.
# This runner does not enable any Phase 2 algorithm change.

PYTHON="${PYTHON:-.venv/bin/python}"
SEEDS="${SEEDS:-0 1 2 3 4}"
GPU_DEVICE="${CUDA_VISIBLE_DEVICES:-0}"
LOG_ROOT="${LOG_ROOT:-run_logs/phase1_cub_protocol_fixed_gpu}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-dcgfs-phase1-gpu}"

export CUDA_VISIBLE_DEVICES="${GPU_DEVICE}"
export MPLCONFIGDIR
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"

mkdir -p "${LOG_ROOT}" "${MPLCONFIGDIR}" \
  checkpoints/phase1_protocol_fixed \
  final_evaluation_results

if [[ ! -x "${PYTHON}" ]]; then
  echo "Python executable not found: ${PYTHON}" >&2
  exit 1
fi

"${PYTHON}" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit(
        "CUDA is not available in this Python environment. "
        "Check nvidia-smi, the CUDA-enabled PyTorch install, and CUDA_VISIBLE_DEVICES."
    )

print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
print(f"CUDA version reported by PyTorch: {torch.version.cuda}")
PY

run_logged() {
  local label="$1"
  local marker="$2"
  shift 2

  if [[ -f "${marker}" ]]; then
    echo "[SKIP] ${label}: ${marker} already exists"
    return
  fi

  local log_file="${LOG_ROOT}/${label}.log"
  echo
  echo "========== ${label} =========="
  echo "Log: ${log_file}"
  printf 'command:' > "${log_file}"
  printf ' %q' "$@" >> "${log_file}"
  printf '\n' >> "${log_file}"
  "$@" 2>&1 | tee -a "${log_file}"
}

ensure_pair_file() {
  local seed="$1"
  local aux_dir="data/D-CGFS_Auxiliary_phase1_protocol_fixed_seed${seed}"
  local pair_file="${aux_dir}/target_base_pairs.csv"
  local legacy_pair_file="data/D-CGFS_Auxiliary_seed${seed}/target_base_pairs.csv"

  mkdir -p "${aux_dir}"
  if [[ ! -f "${pair_file}" ]]; then
    cp "${legacy_pair_file}" "${pair_file}"
  fi
  echo "${pair_file}"
}

for seed in ${SEEDS}; do
  base_checkpoint="checkpoints/CUB-200-2011_seed${seed}/SemiSupervisedConceptEmbeddingModel.pt"
  aux_dir="data/D-CGFS_Auxiliary_phase1_protocol_fixed_seed${seed}"
  pair_file="$(ensure_pair_file "${seed}")"
  gen_dir="generated_data/phase1_cub_protocol_fixed_seed${seed}_dcgfs"

  if [[ ! -f "${base_checkpoint}" ]]; then
    echo "Missing original SSCBM checkpoint: ${base_checkpoint}" >&2
    exit 1
  fi

  run_logged \
    "seed${seed}_step1_mapping" \
    "${aux_dir}/split_leakage_report.json" \
    "${PYTHON}" -u step1_generate_mapping.py \
      --protocol-mode protocol_fixed \
      --dataset CUB-200-2011 \
      --checkpoint "${base_checkpoint}" \
      --save-dir "${aux_dir}" \
      --pair-csv "${pair_file}" \
      --source-split train \
      --class-attr-data-dir class_attr_data_10 \
      --seed "${seed}"

  run_logged \
    "seed${seed}_step2_synthesis" \
    "${gen_dir}/synthesized_metadata.csv" \
    "${PYTHON}" -u step2_synthesize_data.py \
      --protocol-mode protocol_fixed \
      --dataset CUB-200-2011 \
      --checkpoint "${base_checkpoint}" \
      --aux-dir "${aux_dir}" \
      --seed "${seed}" \
      --ablation-mode pair_topk_filter \
      --output-dir "${gen_dir}" \
      --pair-topk 500 \
      --pair-score-target-weight 0.15 \
      --pair-score-base-weight 0.05 \
      --no-enable-quality-fallback

  declare -a methods=(
    "sscbm_finetune"
    "inverse_freq_reweighting"
    "class_balanced_effective_num"
    "dcgfs"
  )

  for method in "${methods[@]}"; do
    checkpoint="checkpoints/phase1_protocol_fixed/cub_seed${seed}_${method}.pt"
    budget_file="${checkpoint}.training_budget.csv"
    eval_dir="final_evaluation_results/phase1_cub_protocol_fixed_seed${seed}_${method}"

    if [[ ! -f "${checkpoint}" || ! -f "${budget_file}" ]]; then
      train_args=(
        "${PYTHON}" -u step3_balance_training.py
        --protocol-mode protocol_fixed
        --dataset CUB-200-2011
        --checkpoint "${base_checkpoint}"
        --pair-csv "${pair_file}"
        --seed "${seed}"
        --method "${method}"
        --output-checkpoint "${checkpoint}"
        --class-attr-data-dir class_attr_data_10
        --epochs 20
        --max-train-batches 0
      )

      if [[ "${method}" == "dcgfs" ]]; then
        train_args+=(
          --gen-data-dir "${gen_dir}"
          --enable-base-preservation
          --base-preservation-weight 0.15
        )
      elif [[ "${method}" == "class_balanced_effective_num" ]]; then
        train_args+=(--class-balanced-beta 0.9999)
      fi

      run_logged \
        "seed${seed}_step3_${method}" \
        "${budget_file}" \
        "${train_args[@]}"
    else
      echo "[SKIP] seed${seed} step3 ${method}: checkpoint and budget already exist"
    fi

    run_logged \
      "seed${seed}_step4_${method}" \
      "${eval_dir}/model_summary.csv" \
      "${PYTHON}" -u step4_final_evaluation.py \
        --protocol-mode protocol_fixed \
        --dataset CUB-200-2011 \
        --baseline-checkpoint "${base_checkpoint}" \
        --candidate-checkpoint "${checkpoint}" \
        --candidate-name "${method} CUB seed${seed}" \
        --save-dir "${eval_dir}" \
        --pair-csv "${pair_file}" \
        --class-attr-data-dir class_attr_data_10 \
        --seed "${seed}"
  done
done

"${PYTHON}" analysis/aggregate_phase1_cub_results.py \
  --output PHASE1_CUB_5SEED_RESULTS.md

echo
echo "Phase 1 CUB 5-seed protocol validation complete."
echo "Report: PHASE1_CUB_5SEED_RESULTS.md"
