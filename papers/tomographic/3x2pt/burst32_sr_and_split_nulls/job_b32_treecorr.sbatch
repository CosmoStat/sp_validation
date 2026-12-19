#!/bin/bash
#SBATCH --job-name=b32-tc-nulls
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/logs/%x-%j.out
set -eo pipefail

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-r1w14/src:${PYTHONPATH:-}"

MOD_DIR=/project/6001537/cmurray/holiday_watershed/sp_validation-b32/papers/tomographic/3x2pt/burst32_sr_and_split_nulls

echo "=== Burst 32 Phase 1: Extract SP maps & frostz rows into SLURM_TMPDIR ==="
(
  module load python/3.11 scipy-stack arrow
  python3 "${MOD_DIR}/prep_burst32_inputs.py"
)

echo "=== Burst 32 Phase 2: TreeCorr 20-pair gx JK, blinded SR JK, & nexp/ebv splits ==="
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python \
  "${MOD_DIR}/measure_burst32_treecorr_nulls.py"
