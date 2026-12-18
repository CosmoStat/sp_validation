#!/usr/bin/env python3
"""River 4 Wave 14 (Stage 1a): Extract Bright Stellar-Locus & Legacy-Survey Photometric
Zero-Point Residuals from UNIONS lens candidates into $SLURM_TMPDIR.

Runs under `module load python/3.11 scipy-stack arrow` (zero healpy dependency).
HARD BLINDING WALL: Strictly shear-free (reads ONLY RA, Dec, magnitudes, star_score,
and Legacy Survey r/z photometry).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

BV_DIR = Path(__file__).resolve().parent
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from wave14_photzp_model import fit_stellar_locus_residual  # noqa: E402

CAND_PARQUET = Path("/project/6001537/cmurray/zsed_unions/catalogue/lens_sample/unions_lens_candidates.parquet")
TMP_DIR = Path(os.environ.get("SLURM_TMPDIR", "/tmp/r4w14_tmp"))
TMP_DIR.mkdir(parents=True, exist_ok=True)


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def main() -> None:
    t0 = time.time()
    cols = [
        "ra", "dec", "m_u", "m_g", "m_r", "m_i", "m_z", "m_z2",
        "ls_r", "ls_z", "ls_has", "star_score", "in_foot",
    ]
    log(f"Reading stars (star_score > 0.9, in_foot) from {CAND_PARQUET}...", t0)
    tbl = pq.read_table(
        CAND_PARQUET,
        columns=cols,
        filters=[("star_score", ">", 0.9), ("in_foot", "==", True)],
    )
    ra = tbl["ra"].to_numpy(zero_copy_only=False).astype(np.float64)
    dec = tbl["dec"].to_numpy(zero_copy_only=False).astype(np.float64)
    mu = tbl["m_u"].to_numpy(zero_copy_only=False).astype(np.float64)
    mg = tbl["m_g"].to_numpy(zero_copy_only=False).astype(np.float64)
    mr = tbl["m_r"].to_numpy(zero_copy_only=False).astype(np.float64)
    mi = tbl["m_i"].to_numpy(zero_copy_only=False).astype(np.float64)
    mz = tbl["m_z"].to_numpy(zero_copy_only=False).astype(np.float64)
    mz2 = tbl["m_z2"].to_numpy(zero_copy_only=False).astype(np.float64)
    ls_r = tbl["ls_r"].to_numpy(zero_copy_only=False).astype(np.float64)
    ls_z = tbl["ls_z"].to_numpy(zero_copy_only=False).astype(np.float64)
    ls_has = tbl["ls_has"].to_numpy(zero_copy_only=False).astype(bool)
    del tbl

    gr = mg - mr
    bright = (mr > 18.0) & (mr < 21.0) & (gr > 0.3) & (gr < 1.2)
    ra, dec = ra[bright], dec[bright]
    mu, mg, mr, mi, mz, mz2 = mu[bright], mg[bright], mr[bright], mi[bright], mz[bright], mz2[bright]
    ls_r, ls_z, ls_has = ls_r[bright], ls_z[bright], ls_has[bright]
    gr = mg - mr
    ri = mr - mi
    log(f"Selected {len(ra):,} bright stellar-locus stars (18 < r < 21, 0.3 < g-r < 1.2).", t0)

    out: dict[str, np.ndarray] = {
        "ra": ra.astype(np.float32),
        "dec": dec.astype(np.float32),
    }

    specs = [
        ("star_gr", ri, gr),        # g-r residual at fixed r-i (isolates g-band ZP!)
        ("star_ri", gr, ri),        # r-i residual at fixed g-r (isolates r-i ZP!)
        ("star_iz", gr, mi - mz),   # i-z residual at fixed g-r (isolates HSC z ZP!)
        ("star_rz2", gr, mr - mz2), # r-z2 residual at fixed g-r (isolates PS1 z2 ZP!)
        ("star_ug", gr, mu - mg),   # u-g residual at fixed g-r (isolates CFIS u ZP!)
        ("star_zz2", gr, mz - mz2), # direct HSC z - PS1 z2 residual!
    ]
    for name, x_col, y_col in specs:
        res, ok, _ = fit_stellar_locus_residual(x_col, y_col, deg=3, n_iter=3, sigma_clip=3.0)
        out[name] = np.where(ok, res, np.nan).astype(np.float32)
        log(f"  {name:10s}: {int(ok.sum()):,} inlier stars, MAD={1.4826*np.nanmedian(np.abs(res[ok]))*1000:.1f} mmag", t0)

    ls_specs = [
        ("star_ls_dr", mr - ls_r),
        ("star_ls_dz", mz - ls_z),
        ("star_ls_dz2", mz2 - ls_z),
    ]
    for name, diff in ls_specs:
        med = float(np.nanmedian(diff[ls_has])) if np.any(ls_has & np.isfinite(diff)) else 0.0
        ok = ls_has & np.isfinite(diff) & (np.abs(diff - med) < 0.5)
        out[name] = np.where(ok, diff - med, np.nan).astype(np.float32)
        log(f"  {name:10s}: {int(ok.sum()):,} LS-matched stars, MAD={1.4826*np.nanmedian(np.abs(diff[ok]-med))*1000:.1f} mmag", t0)

    out_p = TMP_DIR / "wave14_star_locus_residuals.npz"
    np.savez(out_p, **out)
    log(f"Saved {out_p} in {time.time() - t0:.1f}s", t0)


if __name__ == "__main__":
    main()
