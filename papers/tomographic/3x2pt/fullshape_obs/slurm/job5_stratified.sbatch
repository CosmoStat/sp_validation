#!/bin/bash
#SBATCH --job-name=lsx3d-strat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --array=0-9
#SBATCH --output=/project/6001537/cmurray/lsx_3d_fullshape/logs/strat_%A_%a.out

set -euo pipefail

SLICES=(z1_mid z1_mid z1_mid z1_mid z1_mid z2_high z2_high z2_high z2_high z2_high)
TIERS=(spx_t0 spx_t1 spx_t2 opt_shallow opt_deep spx_t0 spx_t1 spx_t2 opt_shallow opt_deep)

SLICE="${SLICES[$SLURM_ARRAY_TASK_ID]}"
TIER="${TIERS[$SLURM_ARRAY_TASK_ID]}"

SP_VAL="/project/6001537/cmurray/lsx_3d_fullshape/sp_validation/papers/tomographic/3x2pt"
NARC="/project/6001537/cmurray/narcissus/src"
OUT="/project/6001537/cmurray/lsx_3d_fullshape/products"
mkdir -p "$OUT/stratified"

module load python/3.12.4 gsl/2.7 mpi4py 2>/dev/null || true
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
export PYTHONPATH="$SP_VAL:$NARC:/scratch/cmurray/narcissus_fullshape/bench_pkgs:${PYTHONPATH:-}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$SLURM_CPUS_PER_TASK"

echo "=== Depth-stratified 3D measurement: $SLICE / $TIER ==="
python -m fullshape_obs.stratified \
    --prep-dir "$OUT/prep" \
    --sys-dir "$OUT/sys" \
    --out-dir "$OUT/stratified" \
    --slice "$SLICE" \
    --tier "$TIER" \
    --threads "$SLURM_CPUS_PER_TASK"

chmod -R g+rX "$OUT/stratified"
echo "=== Done $SLICE / $TIER ==="
