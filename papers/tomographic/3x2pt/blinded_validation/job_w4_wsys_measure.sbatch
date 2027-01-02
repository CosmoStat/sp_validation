#!/bin/bash
#SBATCH --job-name=r4w4-wsys-meas
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:15:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"

echo "=== Step 2a: Fit w_sys weights (clean_3b + clean_5b) ==="
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python \
  /project/6001537/cmurray/holiday_watershed/river4/wave4_fit_wsys_only.py

echo "=== Step 2b: Measure strictly blinded 3x2pt on TreeCorr (fresh process) ==="
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python \
  /project/6001537/cmurray/holiday_watershed/river4/wave4_measure_treecorr.py
