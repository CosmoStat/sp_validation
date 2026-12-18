#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:30:00
#SBATCH --job-name=dense_worth
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/sp_validation-dense-lens/papers/tomographic/3x2pt/joint_forecast/logs/%x-%j.out
# What the dense UNIONS lens bins add (dense_lens_worth.py).  usage: sbatch dense_lens_worth.sbatch [TAG]
set -eo pipefail
WORKDIR=/project/6001537/cmurray/holiday_watershed/sp_validation-dense-lens
JFDIR=${WORKDIR}/papers/tomographic/3x2pt/joint_forecast
module load StdEnv/2023 python/3.12
source ~/venvs/cloejax/bin/activate
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-4}"
export PYTHONPATH="${WORKDIR}/src:${JFDIR}"
python -P "${JFDIR}/dense_lens_worth.py" "$@"
