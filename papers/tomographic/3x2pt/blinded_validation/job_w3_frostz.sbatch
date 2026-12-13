#!/bin/bash
#SBATCH --job-name=r4w3-frostz-ugriz
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

echo "=== Wave 3 Frostz Step A: Extract frostz shards ==="
module load python/3.11 scipy-stack arrow
python3 /project/6001537/cmurray/holiday_watershed/river4/wave3_prep_frostz_ugriz.py
module purge

echo "=== Wave 3 Frostz Step B: Build clean phot_full mask + measure blinded 3x2pt ==="
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python /project/6001537/cmurray/holiday_watershed/river4/wave3_measure_frostz_ugriz.py
