#!/usr/bin/env python3
"""Fast exact baseline shot-noise & TreeCorr multi-correlator Jackknife covariance
for L5_unwise_bright gamma_x(theta), updating wave13_l5_bright_bmode_forensics.json.

Fixes the two baseline-only variance issues from the first forensics run:
1. Separates exact TreeCorr shot-noise variance (`var_method='shot'`, reproducing Wave 12's
   rchi2 = 1.56 at theta >= 7') from spatial Jackknife covariance.
2. Uses TreeCorr's exact `estimate_multi_cov([dg, rg], 'jackknife', func=...)` so the
   cross-covariance between data-shear (dg) and random-shear (rg) in each patch is handled
   exactly without inflating variance by double-counting unsubtracted patch variance.

HARD BLINDING WALL: Strictly B-mode (xi_im) only — NEVER accesses dg.xi or rg.xi!
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import treecorr
from astropy.io import fits

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
SHAPE_FITS = Path(
    "/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits"
)

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from theory_3x2pt import build_theta_grid, load_analysis_config  # noqa: E402
from wave4_wsys_and_measure import make_uniform_randoms  # noqa: E402
from wave13_l5_bright_bmode_forensics import evaluate_gx_null  # noqa: E402


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def main() -> None:
    t0 = time.time()
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))
    cfg = load_analysis_config()
    tb = cfg["survey"]["theta_binning"]
    nb = int(tb["nbins"])
    _, theta_meas = build_theta_grid(cfg)

    cat_l5 = np.load(DATA_DIR / "l5_unwise_bright_clean_lens_cat.npz")
    ra_l = np.asarray(cat_l5["ra"], dtype=np.float64)
    dec_l = np.asarray(cat_l5["dec"], dtype=np.float64)
    w_sys_l = np.asarray(cat_l5["w_sys"], dtype=np.float64)
    pix_5b_wise = np.asarray(cat_l5["pix_5b_wise"], dtype=np.int64)

    r_ra, r_dec = make_uniform_randoms(pix_5b_wise, 2_000_000, 20261301)

    n_patches = 32
    lens_cat = treecorr.Catalog(
        ra=ra_l, dec=dec_l, w=w_sys_l, ra_units="deg", dec_units="deg", npatch=n_patches
    )
    patch_centers = lens_cat.patch_centers
    rand_cat = treecorr.Catalog(
        ra=r_ra, dec=r_dec, ra_units="deg", dec_units="deg", patch_centers=patch_centers
    )
    log(f"Prepared L5_unwise_bright (N={len(ra_l):,}) and 2M randoms with {n_patches} patches", t0)

    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        sd = hdul[1].data
        s_ra = np.asarray(sd["RA"], dtype=np.float32)
        s_dec = np.asarray(sd["Dec"], dtype=np.float32)
        s_e1 = np.asarray(sd["e1"], dtype=np.float32)
        s_e2 = np.asarray(sd["e2"], dtype=np.float32)
        s_w = np.asarray(sd["w_des"], dtype=np.float32)
        s_bin = np.asarray(sd["TOM_BIN_ID"], dtype=np.int8)
    log(f"Loaded {len(s_ra):,} sources", t0)

    tc_shot = dict(
        min_sep=tb["min_arcmin"],
        max_sep=tb["max_arcmin"],
        nbins=nb,
        sep_units="arcmin",
        bin_slop=0.1,
        num_threads=threads,
        var_method="shot",
    )
    tc_jk = dict(
        min_sep=tb["min_arcmin"],
        max_sep=tb["max_arcmin"],
        nbins=nb,
        sep_units="arcmin",
        bin_slop=0.1,
        num_threads=threads,
        var_method="jackknife",
        cross_patch_weight="simple",
    )

    gx_base = np.zeros((4, nb), dtype=np.float64)
    gx_err_shot = np.zeros((4, nb), dtype=np.float64)
    gx_dg_only = np.zeros((4, nb), dtype=np.float64)
    gx_rg_only = np.zeros((4, nb), dtype=np.float64)
    jk_cov_blocks = np.zeros((4 * nb, 4 * nb), dtype=np.float64)
    dg_list = []
    rg_list = []

    for j in range(4):
        mj = s_bin == (j + 1)
        sc_j = treecorr.Catalog(
            ra=s_ra[mj],
            dec=s_dec[mj],
            g1=s_e1[mj],
            g2=s_e2[mj],
            w=s_w[mj],
            ra_units="deg",
            dec_units="deg",
            patch_centers=patch_centers,
        )
        # 1) Exact shot-noise variance (matching Wave 12!)
        dg_s = treecorr.NGCorrelation(**tc_shot)
        rg_s = treecorr.NGCorrelation(**tc_shot)
        dg_s.process(lens_cat, sc_j)
        rg_s.process(rand_cat, sc_j)
        gx_dg_only[j] = dg_s.xi_im
        gx_rg_only[j] = rg_s.xi_im
        gx_base[j] = dg_s.xi_im - rg_s.xi_im
        gx_err_shot[j] = np.sqrt(np.maximum(dg_s.varxi + rg_s.varxi, 1e-18))

        # 2) Exact JK multi-correlator covariance for (dg.xi_im - rg.xi_im)
        # Note: dg_s and rg_s ALREADY have patch results populated because sc_j/lens_cat have patches!
        cov_j = treecorr.estimate_multi_cov(
            [dg_s, rg_s], "jackknife", func=lambda corrs: corrs[0].xi_im - corrs[1].xi_im
        )
        jk_cov_blocks[j * nb : (j + 1) * nb, j * nb : (j + 1) * nb] = cov_j
        dg_list.append(dg_s)
        rg_list.append(rg_s)
        del sc_j
        gc.collect()
        log(f"  Completed S{j + 1} exact shot + JK covariance", t0)

    # Full 4-bin joint JK covariance (80 x 80) via estimate_multi_cov across all 8 correlators!
    jk_cov_joint = treecorr.estimate_multi_cov(
        dg_list + rg_list,
        "jackknife",
        func=lambda corrs: np.concatenate([corrs[j].xi_im - corrs[4 + j].xi_im for j in range(4)]),
    )
    log(f"Computed exact joint 80x80 32-patch JK covariance", t0)

    scale_cuts = [
        ("theta_ge_7_full", 7.0, 250.0),
        ("theta_7_100", 7.0, 100.0),
        ("theta_9p6_100_eft6", 9.6, 100.0),
        ("theta_10_100", 10.0, 100.0),
        ("theta_15_100", 15.0, 100.0),
        ("theta_20_100", 20.0, 100.0),
        ("theta_gt_100_large", 100.0, 250.0),
    ]
    scale_scan = {}
    for label, th_lo, th_hi in scale_cuts:
        res = evaluate_gx_null(
            gx_base, gx_err_shot, theta_meas, th_lo, th_hi, jk_cov=jk_cov_joint, n_patches=n_patches
        )
        scale_scan[label] = res
        log(
            f"  [Scale {label:20s}] shot rchi2={res['rchi2_diag']:.3f} (pte={res['pte_diag']:.4f}) | "
            f"JK-diag rchi2={res['rchi2_jk_diag']:.3f} (pte={res['pte_jk_diag']:.4f}, var_ratio={res['jk_to_shape_var_ratio_med']:.2f}x)",
            t0,
        )

    dg_rg_decomp = {
        "theta_ge_7_full": {
            "dg_only": evaluate_gx_null(gx_dg_only, gx_err_shot, theta_meas, 7.0, 250.0),
            "rg_only": evaluate_gx_null(gx_rg_only, gx_err_shot, theta_meas, 7.0, 250.0),
        },
        "theta_10_100": {
            "dg_only": evaluate_gx_null(gx_dg_only, gx_err_shot, theta_meas, 10.0, 100.0),
            "rg_only": evaluate_gx_null(gx_rg_only, gx_err_shot, theta_meas, 10.0, 100.0),
        },
    }

    # Merge into existing wave13_l5_bright_bmode_forensics.json (preserving PSF, edge, splits!)
    out_path = DATA_DIR / "wave13_l5_bright_bmode_forensics.json"
    data = json.loads(out_path.read_text())
    data["n_patches_jk"] = int(n_patches)
    data["gx_base"] = gx_base.round(8).tolist()
    data["gx_err_diag"] = gx_err_shot.round(8).tolist()
    data["gx_err_jk_diag"] = (
        np.sqrt(np.maximum(np.diag(jk_cov_joint), 1e-18)).reshape(4, nb).round(8).tolist()
    )
    data["scale_cut_scan"] = scale_scan
    data["dg_vs_rg_decomp"] = dg_rg_decomp
    out_path.write_text(json.dumps(data, indent=2))
    log(f"Updated {out_path} with exact shot + 32-patch JK covariance", t0)


if __name__ == "__main__":
    main()
