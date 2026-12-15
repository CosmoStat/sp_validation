#!/bin/bash
#SBATCH --job-name=r2w4-l5wz
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export OPENBLAS_NUM_THREADS=1

BV_DIR=/project/6001537/cmurray/holiday_watershed/sp_validation-r2w4/papers/tomographic/3x2pt/blinded_validation
PY=/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python

${PY} -u ${BV_DIR}/wave11_l5_unwise_desi_wz.py --npatch 24
