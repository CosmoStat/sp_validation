#!/bin/bash
#SBATCH --job-name=r4w13-catfor
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export JAX_COMPILATION_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/jax_cache"

BV_DIR=/project/6001537/cmurray/holiday_watershed/sp_validation-r4w13/papers/tomographic/3x2pt/blinded_validation

# Phase 1: Extract frostz rows into $SLURM_TMPDIR
module load python/3.11 scipy-stack arrow
python "${BV_DIR}/wave13_prep_frostz_rows.py"
module purge

# Phase 2: w_sys, footprint splits, DESI DR1 spec-z/w_z width, and Euclid DR1 north_h225 purity
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python \
  -u "${BV_DIR}/wave13_catalogue_forensics.py"
