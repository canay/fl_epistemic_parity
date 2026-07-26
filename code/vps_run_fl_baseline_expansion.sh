#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${FH3_RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="${ROOT_DIR}/results/fl_baseline_expansion_${RUN_ID}"
LOG_DIR="${ROOT_DIR}/logs/fl_baseline_expansion_${RUN_ID}"
mkdir -p "${RUN_DIR}" "${LOG_DIR}"

export FH3_RUN_ID="${RUN_ID}"
export FH3_SEEDS="${FH3_SEEDS:-5}"
export FH3_ROUNDS="${FH3_ROUNDS:-40}"
export FH3_LOCAL_EPOCHS="${FH3_LOCAL_EPOCHS:-5}"
export FH3_IG_STEPS="${FH3_IG_STEPS:-32}"
export FH3_N_EVAL="${FH3_N_EVAL:-200}"
export FH3_FEDPROX_MU="${FH3_FEDPROX_MU:-0.01}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-2}"

notify() {
  if command -v mesaj >/dev/null 2>&1; then
    mesaj "$1" || true
  fi
}

on_error() {
  notify "fh3 FL baseline expansion ERROR run_id=${RUN_ID}; log=${LOG_DIR}/run.log"
}
trap on_error ERR

notify "fh3 FL baseline expansion START run_id=${RUN_ID}; policy=taskset0-1 nice ionice threads=2"

taskset -c 0-1 nice -n 10 ionice -c2 -n7 \
  python3 "${ROOT_DIR}/code/run_fl_baseline_expansion.py" \
    --data-dir "${ROOT_DIR}/data" \
    --run-id "${RUN_ID}" \
  2>&1 | tee "${LOG_DIR}/run.log"

taskset -c 0-1 nice -n 10 ionice -c2 -n7 \
  python3 "${ROOT_DIR}/code/plot_fl_baseline_expansion.py" \
    --run-dir "${RUN_DIR}" \
  2>&1 | tee "${LOG_DIR}/plot.log"

notify "fh3 FL baseline expansion DONE run_id=${RUN_ID}; results=${RUN_DIR}"
