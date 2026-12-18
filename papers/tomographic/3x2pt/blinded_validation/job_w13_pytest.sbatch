#!/bin/bash
#SBATCH --job-name=r4w13-pytest
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

BV_DIR=/project/6001537/cmurray/holiday_watershed/sp_validation-r4w13/papers/tomographic/3x2pt/blinded_validation
NARC_SRC=/project/6001537/cmurray/holiday_watershed/narcissus-r1w14/src
export PYTHONPATH="${BV_DIR}:${NARC_SRC}:${PYTHONPATH:-}"

/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/pytest -o addopts="" -v \
  "${BV_DIR}/tests/test_wave13_xlens_forensics.py" \
  "${BV_DIR}/tests/test_wave12_cs_vs_2x2pt_tension_forensics.py"
