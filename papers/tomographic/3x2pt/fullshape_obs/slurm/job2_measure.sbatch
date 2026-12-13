#!/bin/bash
#SBATCH --job-name=lsx3d-meas
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --array=0-2
#SBATCH --output=/project/6001537/cmurray/lsx_3d_fullshape/logs/meas_%A_%a.out

set -euo pipefail
SLICES=(z0_lowz z1_mid z2_high)
SLICE="${SLICES[$SLURM_ARRAY_TASK_ID]}"

REPO="/project/6001537/cmurray/lsx_3d_fullshape/unions_3x2pt"
OUT="/project/6001537/cmurray/lsx_3d_fullshape/products"
mkdir -p "$OUT/meas"

module load python/3.12.4 gsl/2.7 mpi4py 2>/dev/null || true
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
export PYTHONPATH="$REPO:/scratch/cmurray/narcissus_fullshape/bench_pkgs:/scratch/cmurray/narcissus_fullshape/estimators/src:/scratch/cmurray/narcissus_fullshape/window/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$SLURM_CPUS_PER_TASK"

echo "=== Measuring 3D data vectors & window for $SLICE ==="
python -m fullshape_obs.measure \
    --prep-dir "$OUT/prep" \
    --sys-dir "$OUT/sys" \
    --out-dir "$OUT/meas" \
    --slice "$SLICE" \
    --threads "$SLURM_CPUS_PER_TASK"

chmod -R g+rX "$OUT/meas"
echo "=== Done $SLICE ==="
