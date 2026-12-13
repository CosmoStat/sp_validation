#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CPUS="${SLURM_CPUS_PER_TASK:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-unions-${USER:-user}}"

if command -v srun >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" && -z "${UNIONS_FORECAST_NO_SRUN:-}" ]]; then
  exec srun --ntasks=1 --cpus-per-task="${CPUS}" "${PYTHON_BIN}" src/main.py "$@"
fi

exec "${PYTHON_BIN}" src/main.py "$@"
