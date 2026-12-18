#!/bin/bash
#SBATCH --job-name=r4w14-photzp
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:35:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export JAX_COMPILATION_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/jax_cache"

BV_DIR=/project/6001537/cmurray/holiday_watershed/sp_validation-r4w14/papers/tomographic/3x2pt/blinded_validation

# Phase 1: Extract frostz rows + build stellar-locus & Legacy phot-ZP maps into $SLURM_TMPDIR
module load python/3.11 scipy-stack arrow
python "${BV_DIR}/wave13_prep_frostz_rows.py"
python "${BV_DIR}/wave14_prep_locus_maps.py"
module purge

# Phase 2: Phot-ZP / footprint-boundary / DESI N-S n(z) forensics + spatial-CV w_sys + mock null
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python \
  -u "${BV_DIR}/wave14_photzp_forensics_and_wsys.py"
