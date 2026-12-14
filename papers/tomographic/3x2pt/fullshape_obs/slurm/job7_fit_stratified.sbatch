#!/bin/bash
#SBATCH --job-name=lsx3d-fit-strat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/project/6001537/cmurray/lsx_3d_fullshape/logs/fit_strat_%j.out

set -euo pipefail

SP_VAL="/project/6001537/cmurray/lsx_3d_fullshape/sp_validation/papers/tomographic/3x2pt"
NARC="/project/6001537/cmurray/narcissus/src"
OUT="/project/6001537/cmurray/lsx_3d_fullshape/products"
mkdir -p "$OUT/stratified_fits"

module load python/3.12.4 2>/dev/null || true
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
export PYTHONPATH="$SP_VAL:$NARC:${PYTHONPATH:-}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$SLURM_CPUS_PER_TASK"

echo "=== Running blinded narcissus.fullshape depth-stratified EFT fits ==="
python -u -m fullshape_obs.fit_stratified \
    --strat-dir "$OUT/stratified" \
    --out-dir "$OUT/stratified_fits"

chmod -R g+rX "$OUT/stratified_fits"
echo "=== Done fit_stratified ==="
