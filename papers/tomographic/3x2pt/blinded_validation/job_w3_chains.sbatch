#!/bin/bash
#SBATCH --job-name=r4w3-chains
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:15:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-4}"
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python /project/6001537/cmurray/holiday_watershed/river4/wave3_verify_cov_and_chains.py
