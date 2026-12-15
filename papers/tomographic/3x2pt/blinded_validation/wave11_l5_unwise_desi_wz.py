#!/usr/bin/env python3
"""River 2 Wave 4 (Part 2C): Independent DESI DR1 LRG + ELG_LOPnotqso Clustering-Redshift
(`w_ur`) Calibration for High-z `L5_unwise` (z in [0.80, 1.05]).

Measures physical-scale integrated angular cross-correlations W_ur(z_s) over
R_p in [1.0, 5.0] Mpc/h (primary) and [0.5, 3.0] Mpc/h (scale-stability check) across
z_s in [0.50, 1.35] (dz = 0.03) against DESI DR1 LRG + ELG_LOPnotqso + official randoms,
with reference-bias correction sqrt(W_rr(z_s)) and 24-patch spatial jackknife.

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

import h5py
import healpy as hp
import numpy as np
import treecorr

BV_DIR = Path(__file__).resolve().parent
R4_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")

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
    ap.add_argument("--out", type=Path, default=R4_DATA_DIR / "wave11_l5_unwise_desi_wz.json")
    args = ap.parse_args()

    t0 = time.time()
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))

    # 1. Load clean L5_unwise lens catalogue (with neural opt+W1 w_sys & exact pix_5b_wise footprint!)
    nside_b5, b5_pix, b5_bits = load_burst5b_healpix_bitmask()
    l5 = np.load(R4_DATA_DIR / "l5_unwise_clean_lens_cat.npz")
    pix_5b = l5["pix_5b_wise"].astype(np.int64)
    ra_u = l5["ra"].astype(np.float64)
    dec_u = l5["dec"].astype(np.float64)
    w_u = l5["w_sys"].astype(np.float64)
    log(f"Loaded {len(ra_u):,} L5_unwise lenses with optical+W1 w_sys ({len(pix_5b):,} NSIDE=1024 pixels).", t0)

    # 3. Build uniform UNIONS randoms & patch centers
    ran_ra, ran_dec = make_uniform_randoms(pix_5b, 2_500_000, seed=20261253)
    krec = apply_burst5b_healpix_mask(ran_ra, ran_dec, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    ran_ra, ran_dec = ran_ra[krec], ran_dec[krec]
    rc_base = treecorr.Catalog(ra=ran_ra, dec=ran_dec, ra_units="deg", dec_units="deg", npatch=args.npatch)
    patch_centers = rc_base.patch_centers
    cat_u = treecorr.Catalog(ra=ra_u, dec=dec_u, w=w_u, ra_units="deg", dec_units="deg", patch_centers=patch_centers)

    # 4. Load DESI DR1 LRG (0.50-1.05) + ELG_LOPnotqso (0.80-1.35) overlapping UNIONS
    # Use LRG for z in [0.50, 0.98) and ELG_LOPnotqso for z in [0.98, 1.35) (and combined in [0.80, 1.04))
    log("Loading DESI DR1 LRG + ELG_LOPnotqso spectra & randoms in UNIONS footprint...", t0)
    lrg_d, lrg_r = _load_desi_tracer("LRG", 0.50, 1.07, pix_5b, nside_b5, b5_pix, b5_bits, max_ran_factor=8.0, seed=20261254)
    elg_d, elg_r = _load_desi_tracer("ELG_LOPnotqso", 0.80, 1.34, pix_5b, nside_b5, b5_pix, b5_bits, max_ran_factor=8.0, seed=20261255)
    log(
        f"Loaded DESI overlap: LRG={len(lrg_d['ra']):,} (ran={len(lrg_r['ra']):,}), "
        f"ELG={len(elg_d['ra']):,} (ran={len(elg_r['ra']):,})",
        t0,
    )

    # Slices: z in [0.50, 1.34], dz = 0.03 (28 slices)
    # LRG for z_mid < 0.98, ELG_LOPnotqso for z_mid >= 0.98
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
        })
        if (i + 1) % 7 == 0 or i == n_sl - 1:
            log(f"  Slice {i+1:2d}/{n_sl} z={zm:.3f} ({tr_name:13s}, N={n_d:6,d}): y_1_5={y_15[i]:+.5f}+/-{e_15[i]:.5f}", t0)
        gc.collect()

    # Optional fit against SOM n(z) if wave11_l5_unwise_som_nz_and_alpha.json already exists
    som_path = R4_DATA_DIR / "wave11_l5_unwise_som_nz_and_alpha.json"
    tpl_fits = {}
    if som_path.exists():
        som = json.loads(som_path.read_text())["som_nz"]
        zg = np.asarray(som["nz_curves"]["z"], dtype=np.float64)
        for key in ("nz_som_deep", "nz_som_all", "nz_raw_deep"):
            nz_t = np.asarray(som["nz_curves"][key], dtype=np.float64)
            tpl_fits[key] = {
                "1_5": fit_clustering_z_template(z_mids, y_15, e_15, zg, nz_t, z_window=(0.65, 1.25)),
                "0p5_3": fit_clustering_z_template(z_mids, y_05, e_05, zg, nz_t, z_window=(0.65, 1.25)),
            }

    # Direct positive-peak moments in [0.65, 1.25]
    m_win = np.isfinite(y_15) & np.isfinite(e_15) & (z_mids >= 0.65) & (z_mids <= 1.25)
    yp = np.clip(y_15[m_win], 0.0, None)
    zm_dir = float(np.sum(z_mids[m_win] * yp) / max(np.sum(yp), 1e-12))
    zs_dir = float(np.sqrt(max(float(np.sum(((z_mids[m_win] - zm_dir) ** 2) * yp) / max(np.sum(yp), 1e-12)), 0.0)))
    dz_dy = (z_mids[m_win] - zm_dir) / max(np.sum(yp), 1e-12)
    zm_dir_err = float(np.sqrt(np.sum((dz_dy * e_15[m_win]) ** 2)))
    log(f"L5_unwise DESI DR1 w_ur direct peak: z_mean={zm_dir:.4f}+/-{zm_dir_err:.4f}, z_std={zs_dir:.4f}", t0)

    out = {
        "z_edges": z_edges.tolist(),
        "z_mids": z_mids.round(4).tolist(),
        "npatch": args.npatch,
        "n_l5_unwise": int(len(ra_u)),
        "y_wz_1_5": [None if not np.isfinite(x) else round(float(x), 6) for x in y_15],
        "y_err_1_5": [None if not np.isfinite(x) else round(float(x), 6) for x in e_15],
        "y_wz_0p5_3": [None if not np.isfinite(x) else round(float(x), 6) for x in y_05],
        "y_err_0p5_3": [None if not np.isfinite(x) else round(float(x), 6) for x in e_05],
        "direct_moments_1_5": {
            "z_mean_wz_direct": round(zm_dir, 5),
            "z_mean_wz_direct_err": round(zm_dir_err, 5),
            "z_std_wz_direct": round(zs_dir, 5),
        },
        "template_fits": tpl_fits,
        "slices": slice_meta,
        "wall_time_s": round(time.time() - t0, 1),
    }
    args.out.write_text(json.dumps(out, indent=2))
    log(f"Saved {args.out}", t0)


if __name__ == "__main__":
    main()
