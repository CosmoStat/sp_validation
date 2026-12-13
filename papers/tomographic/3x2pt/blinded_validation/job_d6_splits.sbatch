#!/bin/bash
#SBATCH --job-name=r4-d6-splits
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python /project/6001537/cmurray/holiday_watershed/river4/measure_d6_splits.py
