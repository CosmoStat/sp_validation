#!/usr/bin/env python3
"""River 2 Wave 5 (Part 2C): Independent DESI DR1 LRG + ELG_LOPnotqso Clustering-Redshift
(`w_ur`) Calibration for the winning bright-cut `L5_unwise_bright` lens bin (z in [0.80, 1.05]).

Measures physical-scale integrated angular cross-correlations W_ur(z_s) over
R_p in [1.0, 5.0] Mpc/h (primary) and [0.5, 3.0] Mpc/h (scale-stability check) across
z_s in [0.50, 1.34] (dz = 0.03, 28 slices) against DESI DR1 LRG + ELG_LOPnotqso + official
randoms on the exact `L5_unwise_bright` footprint, with reference-bias correction
sqrt(W_rr(z_s)) and 24-patch spatial jackknife.

Strictly for 3x2pt lens science (zero shear columns touched).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import treecorr

BV_DIR = Path(__file__).resolve().parent
R4_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4/data")

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from bright_star_mask import (  # noqa: E402
    BIT_TIER2_RECOMMENDED,
    apply_burst5b_healpix_mask,
    load_burst5b_healpix_bitmask,
)
from wave4_wsys_and_measure import make_uniform_randoms  # noqa: E402
from wave10_clustering_z_desi import (  # noqa: E402
    _load_desi_tracer,
    comoving_distance_hmpc,
    fit_clustering_z_template,
    integrate_w_theta,
)


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npatch", type=int, default=24)
    ap.add_argument("--out", type=Path, default=R4_DATA_DIR / "wave12_l5_bright_desi_wz.json")
    args = ap.parse_args()

    t0 = time.time()
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))

    # 1. Load clean L5_unwise_bright lens catalogue (with expanded neural w_sys & exact footprint)
    nside_b5, b5_pix, b5_bits = load_burst5b_healpix_bitmask()
    l5 = np.load(R4_DATA_DIR / "l5_unwise_bright_clean_lens_cat.npz")
    winner_name = str(l5["winner_name"])
    pix_5b = l5["pix_5b_wise"].astype(np.int64)
    ra_u = l5["ra"].astype(np.float64)
    dec_u = l5["dec"].astype(np.float64)
    w_u = l5["w_sys"].astype(np.float64)
    log(f"Loaded {len(ra_u):,} '{winner_name}' lenses ({len(pix_5b):,} NSIDE=1024 pixels).", t0)

    # 2. Build uniform UNIONS randoms & patch centers
    ran_ra, ran_dec = make_uniform_randoms(pix_5b, 2_500_000, seed=20261283)
    krec = apply_burst5b_healpix_mask(ran_ra, ran_dec, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    ran_ra, ran_dec = ran_ra[krec], ran_dec[krec]
    rc_base = treecorr.Catalog(ra=ran_ra, dec=ran_dec, ra_units="deg", dec_units="deg", npatch=args.npatch)
    patch_centers = rc_base.patch_centers
    cat_u = treecorr.Catalog(ra=ra_u, dec=dec_u, w=w_u, ra_units="deg", dec_units="deg", patch_centers=patch_centers)

    # 3. Load DESI DR1 LRG + ELG_LOPnotqso overlapping exact L5_unwise_bright footprint
    log("Loading DESI DR1 LRG + ELG_LOPnotqso spectra & randoms...", t0)
    lrg_d, lrg_r = _load_desi_tracer("LRG", 0.50, 1.07, pix_5b, nside_b5, b5_pix, b5_bits, max_ran_factor=8.0, seed=20261284)
    elg_d, elg_r = _load_desi_tracer("ELG_LOPnotqso", 0.80, 1.34, pix_5b, nside_b5, b5_pix, b5_bits, max_ran_factor=8.0, seed=20261285)
    log(
        f"Loaded DESI overlap: LRG={len(lrg_d['ra']):,} (ran={len(lrg_r['ra']):,}), "
        f"ELG={len(elg_d['ra']):,} (ran={len(elg_r['ra']):,})",
        t0,
    )

    z_edges = np.round(np.arange(0.50, 1.341, 0.03), 4)
    z_mids = 0.5 * (z_edges[:-1] + z_edges[1:])
    n_sl = len(z_mids)

    tc_kw = dict(min_sep=0.5, max_sep=60.0, nbins=18, sep_units="arcmin", bin_slop=0.15, var_method="jackknife", num_threads=threads)
    y_15 = np.full(n_sl, np.nan)
    e_15 = np.full(n_sl, np.nan)
    y_05 = np.full(n_sl, np.nan)
    e_05 = np.full(n_sl, np.nan)
    slice_meta = []

    for i in range(n_sl):
        z_lo, z_hi, zm = float(z_edges[i]), float(z_edges[i + 1]), float(z_mids[i])
        use_elg = zm >= 0.98
        tr_name = "ELG_LOPnotqso" if use_elg else "LRG"
        d_tr, r_tr = (elg_d, elg_r) if use_elg else (lrg_d, lrg_r)

        md = (d_tr["z"] >= z_lo) & (d_tr["z"] < z_hi)
        mr = (r_tr["z"] >= z_lo) & (r_tr["z"] < z_hi)
        n_d, n_r = int(md.sum()), int(mr.sum())
        if n_d < 400 or n_r < 2000:
            slice_meta.append({"z_mid": round(zm, 4), "tracer": tr_name, "n_spec": n_d, "skipped": True})
            continue

        chi = float(comoving_distance_hmpc(zm)[0])
        th_1_5 = (float(np.degrees(1.0 / chi) * 60.0), float(np.degrees(5.0 / chi) * 60.0))
        th_05_3 = (float(np.degrees(0.5 / chi) * 60.0), float(np.degrees(3.0 / chi) * 60.0))

        cat_r = treecorr.Catalog(ra=d_tr["ra"][md], dec=d_tr["dec"][md], w=d_tr["w"][md], ra_units="deg", dec_units="deg", patch_centers=patch_centers)
        cat_rr = treecorr.Catalog(ra=r_tr["ra"][mr], dec=r_tr["dec"][mr], w=r_tr["w"][mr], ra_units="deg", dec_units="deg", patch_centers=patch_centers)

        # Auto W_rr for reference bias b_r(z) ~ sqrt(W_rr)
        dd_rr = treecorr.NNCorrelation(**tc_kw); dd_rr.process(cat_r)
        dr_rr = treecorr.NNCorrelation(**tc_kw); dr_rr.process(cat_r, cat_rr)
        rr_rr = treecorr.NNCorrelation(**tc_kw); rr_rr.process(cat_rr)
        w_rr, _ = dd_rr.calculateXi(rr=rr_rr, dr=dr_rr)
        cov_rr = dd_rr.cov
        th_arr = np.asarray(dd_rr.meanr, dtype=np.float64)

        # Cross W_ur
        dd_ur = treecorr.NNCorrelation(**tc_kw); dd_ur.process(cat_u, cat_r)
        dr_ur = treecorr.NNCorrelation(**tc_kw); dr_ur.process(cat_u, cat_rr)
        rd_ur = treecorr.NNCorrelation(**tc_kw); rd_ur.process(rc_base, cat_r)
        rr_ur = treecorr.NNCorrelation(**tc_kw); rr_ur.process(rc_base, cat_rr)
        w_ur, _ = dd_ur.calculateXi(rr=rr_ur, dr=dr_ur, rd=rd_ur)
        cov_ur = dd_ur.cov

        for (th_lo, th_hi, y_arr, e_arr) in [
            (th_1_5[0], th_1_5[1], y_15, e_15),
            (th_05_3[0], th_05_3[1], y_05, e_05),
        ]:
            W_rr_val, W_rr_err = integrate_w_theta(th_arr, w_rr, cov_rr, th_lo, th_hi)
            W_ur_val, W_ur_err = integrate_w_theta(th_arr, w_ur, cov_ur, th_lo, th_hi)
            if W_rr_val > 1e-6:
                b_r = float(np.sqrt(W_rr_val))
                y_arr[i] = W_ur_val / b_r
                e_arr[i] = float(np.hypot(W_ur_err / b_r, 0.5 * abs(W_ur_val) * W_rr_err / (b_r ** 3)))

        slice_meta.append({
            "z_mid": round(zm, 4),
            "tracer": tr_name,
            "n_spec": n_d,
            "theta_1_5_arcmin": [round(th_1_5[0], 2), round(th_1_5[1], 2)],
            "y_1_5": None if not np.isfinite(y_15[i]) else round(float(y_15[i]), 6),
            "e_1_5": None if not np.isfinite(e_15[i]) else round(float(e_15[i]), 6),
            "y_0p5_3": None if not np.isfinite(y_05[i]) else round(float(y_05[i]), 6),
            "e_0p5_3": None if not np.isfinite(e_05[i]) else round(float(e_05[i]), 6),
        })
        if (i % 4 == 0) or (i == n_sl - 1):
            log(f"  slice {i+1:2d}/{n_sl} z={zm:.3f} ({tr_name[:3]}): y_1_5={y_15[i]:+.5f}+/-{e_15[i]:.5f}", t0)
        del cat_r, cat_rr, dd_rr, dr_rr, rr_rr, dd_ur, dr_ur, rd_ur, rr_ur
        gc.collect()

    out = {
        "winner_name": winner_name,
        "n_l5_lenses": int(len(ra_u)),
        "npatch": int(args.npatch),
        "z_edges": z_edges.tolist(),
        "z_mids": [round(float(x), 4) for x in z_mids],
        "y_wz_1_5": [None if not np.isfinite(x) else round(float(x), 6) for x in y_15],
        "y_err_1_5": [None if not np.isfinite(x) else round(float(x), 6) for x in e_15],
        "y_wz_0p5_3": [None if not np.isfinite(x) else round(float(x), 6) for x in y_05],
        "y_err_0p5_3": [None if not np.isfinite(x) else round(float(x), 6) for x in e_05],
        "slices": slice_meta,
        "wall_time_s": round(time.time() - t0, 1),
    }
    args.out.write_text(json.dumps(out, indent=2))
    log(f"Saved {args.out}", t0)


if __name__ == "__main__":
    main()
