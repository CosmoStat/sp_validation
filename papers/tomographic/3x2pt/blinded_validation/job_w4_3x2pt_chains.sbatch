#!/bin/bash
#SBATCH --job-name=r4w4-3x2pt
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"

/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python \
  /project/6001537/cmurray/holiday_watershed/river4/wave4_3x2pt_alpha_and_joint.py --part "${PART:-all}"
