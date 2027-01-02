#!/bin/bash
#SBATCH --job-name=r4-meas-3x2pt
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

if [ ! -f /scratch/cmurray/river4_tmp/lsx_lenses.npz ]; then
  echo "=== Step 2a: Preparing unblinded lens positions + randoms + blind masks ==="
  module load python/3.11 scipy-stack arrow
  python3 /project/6001537/cmurray/holiday_watershed/river4/prep_catalogs.py
  module purge
else
  echo "=== Step 2a: Reusing cached lens/mask NPZs from /scratch/cmurray/river4_tmp ==="
fi

echo "=== Step 2b: Measuring strictly blinded 3x2pt data vectors + D6 splits ==="
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python /project/6001537/cmurray/holiday_watershed/river4/measure_blinded_3x2pt.py
