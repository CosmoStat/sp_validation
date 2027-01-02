#!/bin/bash
#SBATCH --job-name=r4w3-d6-audit
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

echo "=== Wave 3 D6 Step A: Extract NSIDE=1024 split masks ==="
module load python/3.11 scipy-stack arrow
python3 /project/6001537/cmurray/holiday_watershed/river4/wave3_prep_d6_masks.py
module purge

echo "=== Wave 3 D6 Step B: Per-half n(z) + random rotations + 80 patchy SV mocks ==="
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python /project/6001537/cmurray/holiday_watershed/river4/wave3_d6_splits_audit.py
