#!/bin/bash
#SBATCH --job-name=lsx3d-smear-fig
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/project/6001537/cmurray/lsx_3d_fullshape/logs/smear_fig_%j.out

set -euo pipefail
REPO="/project/6001537/cmurray/lsx_3d_fullshape/unions_3x2pt"
OUT="/project/6001537/cmurray/lsx_3d_fullshape/products"
mkdir -p "$OUT/smear" "$OUT/figures"

module load python/3.12.4 gsl/2.7 mpi4py 2>/dev/null || true
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
export PYTHONPATH="$REPO:/scratch/cmurray/narcissus_fullshape/bench_pkgs:${PYTHONPATH:-}"

echo "=== Stage 4a: radial_smearing.py ==="
python -m fullshape_obs.radial_smearing \
    --prep-dir "$OUT/prep" \
    --meas-dir "$OUT/meas" \
    --out-dir "$OUT/smear"

echo "=== Stage 4b: figures.py ==="
python -m fullshape_obs.figures \
    --sys-dir "$OUT/sys" \
    --meas-dir "$OUT/meas" \
    --null-dir "$OUT/null" \
    --smear-dir "$OUT/smear" \
    --fig-dir "$OUT/figures"

chmod -R g+rX "$OUT"
echo "=== Stage 4 complete ==="
