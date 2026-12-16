#!/bin/bash
#SBATCH --job-name=r2w6-stress
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

BV_DIR=/project/6001537/cmurray/holiday_watershed/sp_validation-r2w6/papers/tomographic/3x2pt/blinded_validation
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python \
  ${BV_DIR}/wave13_l5_bright_stress_and_hybrid_closure.py
