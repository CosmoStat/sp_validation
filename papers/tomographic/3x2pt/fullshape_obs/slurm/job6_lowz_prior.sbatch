#!/bin/bash
#SBATCH --job-name=lsx3d-lowz-prior
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=/project/6001537/cmurray/lsx_3d_fullshape/logs/lowz_prior_%j.out

set -euo pipefail

SP_VAL="/project/6001537/cmurray/lsx_3d_fullshape/sp_validation/papers/tomographic/3x2pt"
NARC="/project/6001537/cmurray/narcissus/src"
OUT="/project/6001537/cmurray/lsx_3d_fullshape/products"
mkdir -p "$OUT/lowz_prior"

echo "=== Stage A: Apply pure geometric volume prior to full-sky L11 P(z) ==="
source /home/cmurray/spherex-allsky/env.sh
export PYTHONPATH="$SP_VAL:${PYTHONPATH:-}"
/home/cmurray/spherex-allsky/venv/bin/python -u -m fullshape_obs.lowz_geom_prior \
    --stage prep \
    --prep-dir "$OUT/prep" \
    --out-dir "$OUT/lowz_prior" \
    --threads 16

echo "=== Stage B: Fresh CV weights & North vs South P_l(k) + xi_l(s) null test ==="
module purge 2>/dev/null || true
module load python/3.12.4 gsl/2.7 mpi4py 2>/dev/null || true
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
export PYTHONPATH="$SP_VAL:$NARC:/scratch/cmurray/narcissus_fullshape/bench_pkgs:${PYTHONPATH:-}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python -u -m fullshape_obs.lowz_geom_prior \
    --stage measure \
    --prep-dir "$OUT/prep" \
    --out-dir "$OUT/lowz_prior" \
    --threads "$SLURM_CPUS_PER_TASK"

chmod -R g+rX "$OUT/lowz_prior"
echo "=== Done lowz_geom_prior ==="
