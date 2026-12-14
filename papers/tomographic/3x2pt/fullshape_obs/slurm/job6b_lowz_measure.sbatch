#!/bin/bash
#SBATCH --job-name=lsx3d-lowz-meas
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --array=0-2
#SBATCH --output=/project/6001537/cmurray/lsx_3d_fullshape/logs/lowz_meas_%A_%a.out

set -euo pipefail

VARIANTS=(flat geom010 geom012)
VARIANT="${VARIANTS[$SLURM_ARRAY_TASK_ID]}"

SP_VAL="/project/6001537/cmurray/lsx_3d_fullshape/sp_validation/papers/tomographic/3x2pt"
NARC="/project/6001537/cmurray/narcissus/src"
OUT="/project/6001537/cmurray/lsx_3d_fullshape/products"

module load python/3.12.4 gsl/2.7 mpi4py 2>/dev/null || true
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
export PYTHONPATH="$SP_VAL:$NARC:/scratch/cmurray/narcissus_fullshape/bench_pkgs:${PYTHONPATH:-}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "=== Stage B ($VARIANT): Fresh CV weights & North vs South P_l(k) + xi_l(s) null test ==="
python -u -m fullshape_obs.lowz_geom_prior \
    --stage measure \
    --prep-dir "$OUT/prep" \
    --out-dir "$OUT/lowz_prior" \
    --variant "$VARIANT" \
    --threads "$SLURM_CPUS_PER_TASK"

chmod -R g+rX "$OUT/lowz_prior"
echo "=== Done lowz_geom_prior Stage B ($VARIANT) ==="
