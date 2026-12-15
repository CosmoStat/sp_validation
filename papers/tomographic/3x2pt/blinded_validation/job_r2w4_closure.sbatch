#!/bin/bash
#SBATCH --job-name=r2w4-close
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"

BV_DIR=/project/6001537/cmurray/holiday_watershed/sp_validation-r2w4/papers/tomographic/3x2pt/blinded_validation
PY=/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python

${PY} -u ${BV_DIR}/wave11_4bin_plus_l5_closure.py
${PY} -m pytest -o addopts="" -v ${BV_DIR}/tests/
