#!/bin/bash
#SBATCH --job-name=r2w4-l5cal
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export OPENBLAS_NUM_THREADS=1

BV_DIR=/project/6001537/cmurray/holiday_watershed/sp_validation-r2w4/papers/tomographic/3x2pt/blinded_validation
PY=/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python

module load python/3.11 scipy-stack arrow
python -u ${BV_DIR}/wave11_l5_unwise_som_nz_and_alpha.py --mode prep-spec --tmp-dir "${SLURM_TMPDIR}"
module purge

${PY} -u ${BV_DIR}/wave11_l5_unwise_som_nz_and_alpha.py --mode som-nz --tmp-dir "${SLURM_TMPDIR}" --n-alpha 80000

source /project/6001537/cmurray/zsed_unions/wt/env.sh >/dev/null
pip install --quiet --no-index --no-deps --target "${SLURM_TMPDIR}/pt" torch filelock networkx mpmath sympy fsspec
export PYTHONPATH="/project/6001537/cmurray/highz_frostz_unwise/code:${SLURM_TMPDIR}/pt:${PYTHONPATH:-}"
python -u ${BV_DIR}/wave11_l5_unwise_som_nz_and_alpha.py --mode alpha-mag --tmp-dir "${SLURM_TMPDIR}" --batch-size 1024
