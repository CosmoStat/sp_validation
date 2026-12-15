#!/bin/bash
#SBATCH --job-name=r2w3-amag
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export OPENBLAS_NUM_THREADS=1

BV_DIR=/project/6001537/cmurray/holiday_watershed/sp_validation-r2w3/papers/tomographic/3x2pt/blinded_validation
PY=/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python

# Phase 1: Draw 140k real clean_5b+tier2_recommended galaxies with exact (depth, seeing)
${PY} -u ${BV_DIR}/frostz_som_nz_and_alpha.py --mode prep-alpha-sample --tmp-dir "${SLURM_TMPDIR}" --n-sample 140000

# Phase 2: Exact p3_deep_akl frostz flux-perturbation runs in PyTorch ($SLURM_TMPDIR/pt)
source /project/6001537/cmurray/zsed_unions/wt/env.sh >/dev/null
pip install --quiet --no-index --no-deps --target "${SLURM_TMPDIR}/pt" torch filelock networkx mpmath sympy fsspec
export PYTHONPATH="/project/6001537/cmurray/zsed_unions/wt/src:${SLURM_TMPDIR}/pt:${PYTHONPATH:-}"
python -u ${BV_DIR}/frostz_som_nz_and_alpha.py --mode alpha-mag --tmp-dir "${SLURM_TMPDIR}" --batch-size 1024
