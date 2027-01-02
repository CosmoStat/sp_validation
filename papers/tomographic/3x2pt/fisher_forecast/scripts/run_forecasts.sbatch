#!/usr/bin/env bash
#SBATCH --job-name=unions-3x2pt
#SBATCH --output=logs/unions-3x2pt-%j.out
#SBATCH --error=logs/unions-3x2pt-%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#
# Config-driven 3x2pt forecasts. Runs one config (UNIONS_FORECAST_CONFIG) or,
# by default, every configs/*.yaml, writing results/baseline/<config-name>/.
#
#   sbatch scripts/run_forecasts.sbatch                          # all configs
#   UNIONS_FORECAST_CONFIG=configs/fiducial.yaml sbatch scripts/run_forecasts.sbatch
#
# PYTHON_BIN must point at an interpreter with numpy/scipy/pyccl. On this
# cluster the base intelpython conda env has them; override as needed.
set -euo pipefail

mkdir -p logs results/baseline
PYTHON_BIN="${PYTHON_BIN:-/softs/intelpython/intelpython3-2025.0.0_71/bin/python}"
export PYTHONPATH="src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib-unions-${SLURM_JOB_ID:-job}"

run_one () {
  local cfg="$1"
  local name
  name="$("${PYTHON_BIN}" -c "import yaml,sys;print(yaml.safe_load(open(sys.argv[1])).get('name','forecast'))" "${cfg}")"
  echo "=== ${cfg} -> results/baseline/${name} ==="
  srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-1}" \
    "${PYTHON_BIN}" src/main.py --config "${cfg}" --out "results/baseline/${name}"
}

if [[ -n "${UNIONS_FORECAST_CONFIG:-}" ]]; then
  run_one "${UNIONS_FORECAST_CONFIG}"
else
  for cfg in configs/*.yaml; do
    [[ "$(basename "${cfg}")" == "smoke.yaml" ]] && continue
    run_one "${cfg}"
  done
fi
echo "done."
