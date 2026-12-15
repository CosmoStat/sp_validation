#!/bin/bash
#SBATCH --job-name=r2w2-realfr
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"

BV_DIR=/project/6001537/cmurray/holiday_watershed/sp_validation-r2w2/papers/tomographic/3x2pt/blinded_validation

# Phase 1: Extract frostz rows into $SLURM_TMPDIR & calibrate spec-z n(z)
module load python/3.11 scipy-stack arrow
python ${BV_DIR}/wave8_prep_and_calibrate_nz.py
module purge

# Phase 2: Measure blinded 3x2pt + EFT 8/6 cosmology fits + LOO
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python \
  ${BV_DIR}/wave8_measure_depth_invariant_frostz.py
