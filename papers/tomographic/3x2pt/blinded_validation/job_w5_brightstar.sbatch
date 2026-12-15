#!/bin/bash
#SBATCH --job-name=r4w5-bstar
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"

if [ ! -f /scratch/cmurray/river4_w5_tmp/frostz_w5_rows.npz ]; then
  module load python/3.11 scipy-stack arrow
  python /project/6001537/cmurray/holiday_watershed/river4/wave5_prep_deepopt_lenses.py
  module purge
fi
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python \
  /project/6001537/cmurray/holiday_watershed/river4/wave5_brightstar_and_deepopt.py
