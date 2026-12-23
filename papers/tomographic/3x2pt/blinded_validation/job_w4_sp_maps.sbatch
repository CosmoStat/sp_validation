#!/bin/bash
#SBATCH --job-name=r4w4-sp-maps
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

echo "=== Step 0: Run narcissus.wsys unit tests ==="
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
PYTHONPATH=/project/6001537/cmurray/holiday_watershed/narcissus-river4/src \
  /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python -m pytest \
  /project/6001537/cmurray/holiday_watershed/narcissus-river4/tests/test_wsys.py -v

echo "=== Step 1a: Extract frostz shards + r-band SP maps ==="
module load python/3.11 scipy-stack arrow
python3 /project/6001537/cmurray/holiday_watershed/river4/wave4_prep_sp_extract.py
module purge

echo "=== Step 1b: Build NSIDE=1024 multi-band u/g/r/i/z/z2 SP maps + diagnose drivers ==="
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python \
  /project/6001537/cmurray/holiday_watershed/river4/wave4_build_multiband_sp.py
