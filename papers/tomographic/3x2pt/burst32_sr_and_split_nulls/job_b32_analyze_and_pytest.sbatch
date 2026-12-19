#!/bin/bash
#SBATCH --job-name=b32-analyze-test
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/logs/%x-%j.out
set -eo pipefail

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/sp_validation-b32/papers/tomographic/3x2pt/burst32_sr_and_split_nulls:${PYTHONPATH:-}"

MOD_DIR=/project/6001537/cmurray/holiday_watershed/sp_validation-b32/papers/tomographic/3x2pt/burst32_sr_and_split_nulls
PY=/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python
PYTEST=/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/pytest

echo "=== Burst 32 Analysis ==="
"${PY}" "${MOD_DIR}/run_burst32_sr_and_split_forensics.py"

echo "=== Burst 32 Figures ==="
"${PY}" "${MOD_DIR}/make_burst32_figures.py"

echo "=== Burst 32 Slurm Pytest ==="
"${PYTEST}" -o addopts="" -v "${MOD_DIR}/tests/test_burst32_sr_and_split_nulls.py"
