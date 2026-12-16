#!/bin/bash
#SBATCH --job-name=r2w6-bmode
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

BV_DIR=/project/6001537/cmurray/holiday_watershed/sp_validation-r2w6/papers/tomographic/3x2pt/blinded_validation
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python \
  ${BV_DIR}/wave13_l5_bright_bmode_forensics.py
