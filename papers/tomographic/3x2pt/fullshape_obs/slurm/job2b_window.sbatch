#!/bin/bash
#SBATCH --job-name=lsx3d-win
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --array=0-2
#SBATCH --output=/project/6001537/cmurray/lsx_3d_fullshape/logs/win_%A_%a.out

set -euo pipefail
SLICES=(z0_lowz z1_mid z2_high)
SLICE="${SLICES[$SLURM_ARRAY_TASK_ID]}"

REPO="/project/6001537/cmurray/lsx_3d_fullshape/unions_3x2pt"
OUT="/project/6001537/cmurray/lsx_3d_fullshape/products"
mkdir -p "$OUT/meas"

module load python/3.12.4 gsl/2.7 mpi4py 2>/dev/null || true
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
export PYTHONPATH="$REPO:/scratch/cmurray/narcissus_fullshape/bench_pkgs:${PYTHONPATH:-}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python - <<PY
from pathlib import Path
import numpy as np
from fullshape_obs import DEFAULT_SLICES, FIDUCIAL_COSMO
from fullshape_obs.measure import prepare_weighted_slice, measure_window_multipoles, measure_xi_and_wp_pycorr
from fullshape_obs.systematics import DEFAULT_MAPS_FITS
from fullshape_obs.utils import FlatLCDMBackground, compute_region_areas_sr

sname = "${SLICE}"
z_lo, z_hi = DEFAULT_SLICES[sname]
prep_dir = Path("$OUT/prep")
meas_dir = Path("$OUT/meas")
bg = FlatLCDMBackground(FIDUCIAL_COSMO["Omega_m"])
gal = dict(np.load(prep_dir / f"gal_{sname}.npz"))
ran = dict(np.load(prep_dir / "ran.npz"))
area_sr = compute_region_areas_sr(ran["region"], ran["pix256"], DEFAULT_MAPS_FITS)
cat_r2 = prepare_weighted_slice(gal, ran, z_lo, z_hi, area_sr, bg, weight_key="w", seed=2026)

win_path = meas_dir / f"window_{sname}.npz"
if not win_path.exists():
    # Use 1M small / 300k large randoms for fast, exact Q_l(s) + narcissus WindowMatrix
    n_sm = 600_000 if sname == "z0_lowz" else 1_200_000
    n_lg = 250_000 if sname == "z0_lowz" else 350_000
    win = measure_window_multipoles(cat_r2, nthreads=32, n_ran_small=n_sm, n_ran_large=n_lg)
    np.savez(win_path, **win)
    print(f"[win] {sname} saved: stitch_ratio={win['stitch_ratio']:.4f}, overlap_max_rel={win['overlap_max_rel']:.4f}", flush=True)
else:
    print(f"[win] {sname} already exists.", flush=True)

xi_path = meas_dir / f"xi_{sname}_r2.npz"
if sname == "z0_lowz" and not xi_path.exists():
    xi = measure_xi_and_wp_pycorr(cat_r2, nthreads=32, n_jk=30, max_gal_pair=800_000, max_ran_pair=2_400_000)
    np.savez(xi_path, **xi)
    print(f"[win] {sname} xi_r2 saved.", flush=True)
PY
chmod -R g+rX "$OUT/meas"
