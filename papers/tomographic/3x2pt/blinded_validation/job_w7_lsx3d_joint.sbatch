#!/bin/bash
#SBATCH --job-name=r4w7-lsx3d-joint
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export JAX_COMPILATION_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/jax_cache"

BV_DIR=/project/6001537/cmurray/holiday_watershed/sp_validation-r4w7/papers/tomographic/3x2pt/blinded_validation
NARC_SRC=/project/6001537/cmurray/holiday_watershed/narcissus-river3-w5/src
export PYTHONPATH="${BV_DIR}:${NARC_SRC}:${PYTHONPATH:-}"

MODE="${1:-all}"
/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python \
  -u "${BV_DIR}/wave7_lsx3d_joint_validation.py" --mode "${MODE}"
