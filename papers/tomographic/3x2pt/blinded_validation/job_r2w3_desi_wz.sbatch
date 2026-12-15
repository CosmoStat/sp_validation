#!/bin/bash
#SBATCH --job-name=r2w3-desiwz
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export OPENBLAS_NUM_THREADS=1

BV_DIR=/project/6001537/cmurray/holiday_watershed/sp_validation-r2w3/papers/tomographic/3x2pt/blinded_validation
PY=/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python

module load python/3.11 scipy-stack arrow
python -u ${BV_DIR}/frostz_som_nz_and_alpha.py --mode prep-parquet --tmp-dir "${SLURM_TMPDIR}"
module purge

${PY} -u ${BV_DIR}/wave10_clustering_z_desi.py --tmp-dir "${SLURM_TMPDIR}" --npatch 24
