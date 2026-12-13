#!/bin/bash
#SBATCH --job-name=r2-eft-bench
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river2/logs/%x-%j.out
set -eo pipefail

echo "=== Step 1: Extract FAST-PT 1-loop nonlinear bias tables + CPU benchmark ==="
(
  source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
  source /project/6001537/cmurray/des_y6_redo/likelihood/env/modules.sh
  source "$VENV/bin/activate"
  export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
  python -P /project/6001537/cmurray/holiday_watershed/river2/extract_fastpt_nlbias.py
)

echo "=== Step 2: Run pure-JAX 1-loop bias verification, speed & physics benchmark ==="
(
  module purge
  module load python/3.12
  source /home/cmurray/venvs/cloejax/bin/activate
  export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
  export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-1}"
  python -P /project/6001537/cmurray/holiday_watershed/river2/benchmark_eft.py
)
echo "=== DONE ==="
