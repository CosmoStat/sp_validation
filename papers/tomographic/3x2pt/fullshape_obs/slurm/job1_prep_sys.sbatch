#!/bin/bash
#SBATCH --job-name=lsx3d-prep-sys
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/project/6001537/cmurray/lsx_3d_fullshape/logs/prep_sys_%j.out

set -euo pipefail
REPO="/project/6001537/cmurray/lsx_3d_fullshape/unions_3x2pt"
OUT="/project/6001537/cmurray/lsx_3d_fullshape/products"
mkdir -p /project/6001537/cmurray/lsx_3d_fullshape/logs "$OUT/prep" "$OUT/sys"

echo "=== Stage 1a: prep.py (LSx v0.92 + truth_matched.npz) ==="
source /home/cmurray/spherex-allsky/env.sh
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
/home/cmurray/spherex-allsky/venv/bin/python -m fullshape_obs.prep \
    --mode lsx \
    --out-dir "$OUT/prep"

echo "=== Stage 1b: systematics.py (template trends + 5-fold spatial CV weights) ==="
module purge 2>/dev/null || true
module load python/3.12.4 2>/dev/null || true
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
export PYTHONPATH="$REPO:/scratch/cmurray/narcissus_fullshape/bench_pkgs:${PYTHONPATH:-}"
python -m fullshape_obs.systematics \
    --prep-dir "$OUT/prep" \
    --out-dir "$OUT/sys"

chmod -R g+rX "$OUT/prep" "$OUT/sys"
echo "=== Stage 1 complete ==="
