#!/bin/bash
#SBATCH --job-name=r2-eft-val
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river2/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-1}"
# Ensure pandas + pyarrow + matplotlib + jax are all available via narcissus venv + arrow module if needed
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python /project/6001537/cmurray/holiday_watershed/river2/eft_mock_validation.py
