#!/bin/bash
#SBATCH --job-name=r4w9-l5-joint
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-16}"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export JAX_COMPILATION_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/jax_cache"

BV_DIR=/project/6001537/cmurray/holiday_watershed/sp_validation-r4w9/papers/tomographic/3x2pt/blinded_validation
NARC_SRC=/project/6001537/cmurray/holiday_watershed/narcissus-river3-w5/src
export PYTHONPATH="${BV_DIR}:${NARC_SRC}:${PYTHONPATH:-}"

MODE="${1:-l5_bright}"
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python \
  -u "${BV_DIR}/wave9_l5_bright_joint_and_kmax.py" --mode "${MODE}"
