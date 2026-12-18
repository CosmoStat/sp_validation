#!/usr/bin/env python3
"""River 4 Wave 3 Step 2b: Construct true multi-band ugriz/phot_full NSIDE=1024 mask & randoms,
re-fit ridge w_sys strictly on the multi-band mask, and re-measure strictly blinded frostz 3x2pt.

HARD BLINDING WALL:
- Applies the exact same sealed Muir-style 3x2pt blind (unions-r4-3x2pt-v1) atomically in memory
  to gamma_t; reuses the already-blinded cosmic shear xi_p, xi_m from unions_3x2pt_lsx_blinded.npz.
- Never prints, logs, or saves unblinded gamma_t or cosmic shear.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import healpy as hp
import numpy as np
import treecorr
from astropy.io import fits

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
TMP_DIR = Path("/scratch/cmurray/river4_w3_tmp")
SHAPE_FITS = Path(
    "/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits"
)
PHOT_FULL_DIR = Path("/project/6001537/cmurray/zsed_unions/data/phot_full")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blinding import apply_blind_atomic, require_blind_stamp  # noqa: E402
from theory_3x2pt import (  # noqa: E402
    ThreeByTwoEngine,
    build_scale_cut_mask,
    load_analysis_config,
)

THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    tb = cfg["survey"]["theta_binning"]

    # Verify & load already-blinded cosmic shear (identical sources, same sealed blind!)
    lsx_stamp = json.loads(
        (DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text()
    )
    require_blind_stamp(lsx_stamp)
    lsx_d = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    blinded_xip = np.asarray(lsx_d["xi_p"], dtype=np.float64)
    blinded_xim = np.asarray(lsx_d["xi_m"], dtype=np.float64)
    theta_meas = np.asarray(lsx_d["theta_arcmin"], dtype=np.float64)

    # Compute exact sealed blind shift for frostz gamma_t (and verify shift_w == 0)
    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    masks_fr = build_scale_cut_mask(
        eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, "eft_1loop"
    )
    zero_dv = {
        "xi_p": np.zeros((10, tb["nbins"]), dtype=np.float64),
        "xi_m": np.zeros((10, tb["nbins"]), dtype=np.float64),
        "gt": np.zeros((5, 4, tb["nbins"]), dtype=np.float64),
        "w": np.zeros((5, tb["nbins"]), dtype=np.float64),
    }
    shift_dv, stamp = apply_blind_atomic(zero_dv, eng_fr, masks_fr)
    assert float(np.max(np.abs(shift_dv["w"]))) == 0.0, (
        "Blinding wall violation: w(theta) must not shift!"
    )
    shift_gt = shift_dv["gt"]
    del shift_dv, zero_dv
    log(
        f"Loaded sealed frostz blind shift (stamp={stamp['BLIND_ID']}:{stamp['BLIND_SHA256']}).",
        t0,
    )

    # Load frostz extracted rows & survey-property footprint
    fr_in = np.load(TMP_DIR / "frostz_rows_bins.npz")
    fr_rows = fr_in["rows"]
    fr_bin = fr_in["bin"]
    fr_in["nband"]
    fp_pix = fr_in["fp_pix"]
    sp_mat = fr_in["sp_mat"].astype(np.float64)
    n_fp = len(fp_pix)

    # Load RA/Dec for all 191M rows + phot_full found/ok to map exact multi-band ugriz coverage!
    log(f"Loading RA/Dec from {SHAPE_FITS} and phot_full coverage...", t0)
    found = np.load(PHOT_FULL_DIR / "found.npy", mmap_mode="r")
    ok = np.load(PHOT_FULL_DIR / "ok.npy", mmap_mode="r")
    # Compute n_bands per galaxy in chunks to stay memory-light
    n_tot = len(found)
    has_3band = np.zeros(n_tot, dtype=bool)
    has_5band = np.zeros(n_tot, dtype=bool)
    chunk = 10_000_000
    for start in range(0, n_tot, chunk):
        end = min(start + chunk, n_tot)
        nb_c = ok[start:end].sum(axis=1)
        f_c = found[start:end]
        has_3band[start:end] = f_c & (nb_c >= 3)
        has_5band[start:end] = f_c & (nb_c >= 5)
    log(
        f"phot_full coverage: 3+ bands={int(has_3band.sum()):,} ({100 * has_3band.mean():.1f}%), 5+ bands={int(has_5band.sum()):,} ({100 * has_5band.mean():.1f}%)",
        t0,
    )

    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        ra_full = np.asarray(d["RA"], dtype=np.float32)
        dec_full = np.asarray(d["Dec"], dtype=np.float32)

        # Map ALL 191M objects to NSIDE=1024 to measure exact per-pixel multi-band completeness!
        n_all_fp = np.zeros(n_fp, dtype=np.int64)
        n_3b_fp = np.zeros(n_fp, dtype=np.int64)
        n_5b_fp = np.zeros(n_fp, dtype=np.int64)
        for start in range(0, n_tot, chunk):
            end = min(start + chunk, n_tot)
            pix_c = hp.ang2pix(
                1024,
                ra_full[start:end].astype(np.float64),
                dec_full[start:end].astype(np.float64),
                lonlat=True,
            )
            idx_c = np.searchsorted(fp_pix, pix_c)
            in_c = (idx_c < n_fp) & (fp_pix[np.minimum(idx_c, n_fp - 1)] == pix_c)
            idx_in = idx_c[in_c]
            n_all_fp += np.bincount(idx_in, minlength=n_fp)
            n_3b_fp += np.bincount(idx_in[has_3band[start:end][in_c]], minlength=n_fp)
            n_5b_fp += np.bincount(idx_in[has_5band[start:end][in_c]], minlength=n_fp)

        del has_3band, has_5band
        gc.collect()

        pix_area_deg2 = hp.nside2pixarea(1024, degrees=True)
        f_3b = n_3b_fp / np.maximum(n_all_fp, 1)
        f_5b = n_5b_fp / np.maximum(n_all_fp, 1)

        # Clean multi-band phot_full mask: pixels with n_all >= 10 AND f_3band >= 0.90
        clean_3b = (n_all_fp >= 10) & (f_3b >= 0.90)
        clean_5b = (n_all_fp >= 10) & (f_5b >= 0.80)
        area_r_deg2 = float(n_fp * pix_area_deg2)
        area_3b_deg2 = float(clean_3b.sum() * pix_area_deg2)
        area_5b_deg2 = float(clean_5b.sum() * pix_area_deg2)
        log(
            f"Footprint areas: r-band={area_r_deg2:.1f} deg2 ({n_fp:,} pix), "
            f"phot_full 3+band (f>=0.90)={area_3b_deg2:.1f} deg2 ({int(clean_3b.sum()):,} pix, ratio={area_3b_deg2 / area_r_deg2:.4f}), "
            f"5+band (f>=0.80)={area_5b_deg2:.1f} deg2 ({int(clean_5b.sum()):,} pix)",
            t0,
        )

        # Extract frostz lens RA/Dec and restrict strictly to clean_3b mask!
        fr_ra = ra_full[fr_rows]
        fr_dec = dec_full[fr_rows]
        fr_pix = hp.ang2pix(
            1024, fr_ra.astype(np.float64), fr_dec.astype(np.float64), lonlat=True
        )
        mask_pix = fp_pix[clean_3b]
        sp_mat_m = sp_mat[clean_3b]
        n_m = len(mask_pix)

        idx_fr = np.searchsorted(mask_pix, fr_pix)
        in_m = (idx_fr < n_m) & (mask_pix[np.minimum(idx_fr, n_m - 1)] == fr_pix)
        fr_ra = fr_ra[in_m]
        fr_dec = fr_dec[in_m]
        fr_bin = fr_bin[in_m]
        idx_fr = idx_fr[in_m]
        fr_counts = [int((fr_bin == k).sum()) for k in range(5)]
        n_bar_arcmin2 = [float(c / (area_3b_deg2 * 3600.0)) for c in fr_counts]
        log(
            f"Retained {len(fr_ra):,} frostz lenses on clean phot_full mask ({100 * in_m.mean():.1f}% of raw), "
            f"per-bin={fr_counts}, n_bar={[round(x, 4) for x in n_bar_arcmin2]} arcmin^-2",
            t0,
        )

        # Also check source overlap with clean_3b mask
        tbin = np.asarray(d["TOM_BIN_ID"], dtype=np.int8)
        sel_s = tbin >= 1
        ra_s = ra_full[sel_s]
        dec_s = dec_full[sel_s]
        del ra_full, dec_full
        e1_s = np.asarray(d["e1"][sel_s], dtype=np.float32)
        e2_s = np.asarray(d["e2"][sel_s], dtype=np.float32)
        w_s = np.asarray(d["w_des"][sel_s], dtype=np.float32)
        tbin = tbin[sel_s]
    gc.collect()
    log(f"Loaded {len(ra_s):,} tomographic sources.", t0)

    # Fit ridge imaging-systematics weights STRICTLY on mask_pix (plus include f_3b as a feature? No, f_3b>=0.90 is uniform,
    # include survey properties + log(f_3b) for exact completeness correction!)
    f_3b_m = f_3b[clean_3b]
    sp_ext = np.column_stack([sp_mat_m, f_3b_m])
    valid_sp = np.all(np.isfinite(sp_ext), axis=1)
    mu_sp = np.nanmean(sp_ext[valid_sp], axis=0)
    sd_sp = np.nanstd(sp_ext[valid_sp], axis=0)
    sd_sp = np.where(sd_sp > 1e-12, sd_sp, 1.0)
    X_sp = np.where(np.isfinite(sp_ext), (sp_ext - mu_sp) / sd_sp, 0.0)
    XtX_inv = np.linalg.inv(X_sp.T @ X_sp + 25.0 * np.eye(X_sp.shape[1]))

    fr_w = np.ones(len(fr_ra), dtype=np.float32)
    wsys_stats = {}
    for k in range(5):
        mk = fr_bin == k
        cnt = np.bincount(idx_fr[mk], minlength=n_m).astype(np.float64)
        # Also weight by 1/f_3b_m before ridge regression
        cnt_corr = cnt / np.maximum(f_3b_m, 0.5)
        delta = cnt_corr / max(float(cnt_corr.mean()), 1e-6) - 1.0
        beta = XtX_inv @ (X_sp.T @ delta)
        w_pix = (1.0 / np.clip(1.0 + X_sp @ beta, 0.5, 2.0)) / np.maximum(f_3b_m, 0.5)
        w_pix /= float(np.mean(w_pix))
        fr_w[mk] = w_pix[idx_fr[mk]].astype(np.float32)
        wsys_stats[f"bin{k + 1}"] = {
            "w_min": round(float(w_pix.min()), 3),
            "w_max": round(float(w_pix.max()), 3),
            "w_std": round(float(w_pix.std()), 3),
        }
    log(f"Fit ridge w_sys strictly on clean phot_full mask: {wsys_stats}", t0)

    # Draw 4M exact uniform randoms inside mask_pix (uniform on the sphere inside each HEALPix pixel via rejection / sub-pixel NSIDE=16384!)
    # Using exact nested sub-pixel sampling (each NSIDE=1024 pixel = 256 NSIDE=16384 sub-pixels, ~13" spacing, exact spherical geometry!)
    rng = np.random.default_rng(20261213)
    n_ran = 4_000_000
    mask_nest = hp.ring2nest(1024, mask_pix)
    r_parent = mask_nest[rng.integers(0, n_m, size=n_ran)]
    r_sub = rng.integers(
        0, 256, size=n_ran
    )  # 16384 / 1024 = 16 -> 16^2 = 256 exact subpixels
    r_pix_hi = r_parent * 256 + r_sub
    ran_ra, ran_dec = hp.pix2ang(16384, r_pix_hi, nest=True, lonlat=True)
    ran_ra = ran_ra.astype(np.float32)
    ran_dec = ran_dec.astype(np.float32)
    del mask_nest, r_parent, r_sub, r_pix_hi
    log(
        f"Generated {n_ran:,} exact spherical uniform randoms on clean phot_full mask (NSIDE=16384 subpixels).",
        t0,
    )

    # Build 4 source TreeCorr catalogs (with per-bin c_k subtracted, matching Wave 2)
    src_cats = []
    for k in range(1, 5):
        mk = tbin == k
        wk = w_s[mk].astype(np.float64)
        wsum = float(wk.sum())
        c1 = float(np.sum(wk * e1_s[mk], dtype=np.float64) / wsum)
        c2 = float(np.sum(wk * e2_s[mk], dtype=np.float64) / wsum)
        src_cats.append(
            treecorr.Catalog(
                ra=ra_s[mk],
                dec=dec_s[mk],
                g1=(e1_s[mk] - c1).astype(np.float64),
                g2=(e2_s[mk] - c2).astype(np.float64),
                w=wk,
                ra_units="deg",
                dec_units="deg",
            )
        )
    del ra_s, dec_s, e1_s, e2_s, w_s, tbin
    gc.collect()

    tc_ng = dict(
        min_sep=tb["min_arcmin"],
        max_sep=tb["max_arcmin"],
        nbins=tb["nbins"],
        sep_units="arcmin",
        bin_slop=0.25,
        num_threads=THREADS,
    )
    tc_nn = dict(
        min_sep=tb["min_arcmin"],
        max_sep=tb["max_arcmin"],
        nbins=tb["nbins"],
        sep_units="arcmin",
        bin_slop=0.15,
        num_threads=THREADS,
    )

    rcat = treecorr.Catalog(ra=ran_ra, dec=ran_dec, ra_units="deg", dec_units="deg")
    W_r = float(len(ran_ra))
    log(f"Computing RR on {len(ran_ra):,} clean phot_full randoms...", t0)
    rr = treecorr.NNCorrelation(**tc_nn)
    rr.process(rcat)

    log("Computing RG (random x source) for 4 source bins...", t0)
    rg_list = []
    for j in range(4):
        rg = treecorr.NGCorrelation(**tc_ng)
        rg.process(rcat, src_cats[j])
        rg_list.append(rg)

    nb = tb["nbins"]
    w_arr = np.zeros((5, nb), dtype=np.float64)
    w_unw_arr = np.zeros((5, nb), dtype=np.float64)
    gt_raw = np.zeros((5, 4, nb), dtype=np.float64)
    gx_arr = np.zeros((5, 4, nb), dtype=np.float64)
    boost_arr = np.ones((5, 4, nb), dtype=np.float64)

    for k in range(5):
        mk = fr_bin == k
        lcat = treecorr.Catalog(
            ra=fr_ra[mk], dec=fr_dec[mk], w=fr_w[mk], ra_units="deg", dec_units="deg"
        )
        W_l = float(np.sum(fr_w[mk], dtype=np.float64))

        dd = treecorr.NNCorrelation(**tc_nn)
        dr = treecorr.NNCorrelation(**tc_nn)
        dd.process(lcat)
        dr.process(lcat, rcat)
        w_arr[k], _ = dd.calculateXi(rr=rr, dr=dr)

        # Also measure unweighted w(theta) as diagnostic to quantify w_sys impact
        lcat_u = treecorr.Catalog(
            ra=fr_ra[mk], dec=fr_dec[mk], ra_units="deg", dec_units="deg"
        )
        dd_u = treecorr.NNCorrelation(**tc_nn)
        dr_u = treecorr.NNCorrelation(**tc_nn)
        dd_u.process(lcat_u)
        dr_u.process(lcat_u, rcat)
        w_unw_arr[k], _ = dd_u.calculateXi(rr=rr, dr=dr_u)

        for j in range(4):
            ng = treecorr.NGCorrelation(**tc_ng)
            ng.process(lcat, src_cats[j])
            gt_raw[k, j] = ng.xi - rg_list[j].xi
            gx_arr[k, j] = ng.xi_im - rg_list[j].xi_im
            num = ng.weight / max(W_l, 1e-12)
            den = np.maximum(rg_list[j].weight / max(W_r, 1e-12), 1e-30)
            boost_arr[k, j] = num / den
        log(
            f"Finished frostz bin {k + 1}/5 (N={int(mk.sum()):,}, w(100')={w_arr[k, -3]:.5f}, w_unw(100')={w_unw_arr[k, -3]:.5f})",
            t0,
        )

    # Atomic blinding of gamma_t (raw gt NEVER printed or written!)
    gt_blinded = gt_raw + shift_gt
    del gt_raw, shift_gt

    np.savez_compressed(
        DATA_DIR / "unions_3x2pt_frostz_w3_blinded.npz",
        xi_p=blinded_xip,
        xi_m=blinded_xim,
        gt=gt_blinded,
        w=w_arr,
        w_unweighted=w_unw_arr,
        gx=gx_arr,
        boost=boost_arr,
        theta_arcmin=theta_meas,
        blind_id=stamp["BLIND_ID"],
    )
    (DATA_DIR / "unions_3x2pt_frostz_w3_blinded.stamp.json").write_text(
        json.dumps(stamp, indent=2)
    )

    mask_meta = {
        "area_r_band_deg2": round(area_r_deg2, 2),
        "area_phot_full_3band_deg2": round(area_3b_deg2, 2),
        "area_phot_full_5band_deg2": round(area_5b_deg2, 2),
        "area_ratio_3b_over_r": round(area_3b_deg2 / area_r_deg2, 4),
        "n_pix_clean_3b": int(n_m),
        "frostz_counts_clean": fr_counts,
        "frostz_total_clean": int(sum(fr_counts)),
        "n_bar_arcmin2_clean": [round(x, 5) for x in n_bar_arcmin2],
        "wsys_stats": wsys_stats,
        "w_theta_large_scale_100arcmin_weighted": [
            round(float(w_arr[k, -3]), 5) for k in range(5)
        ],
        "w_theta_large_scale_100arcmin_unweighted": [
            round(float(w_unw_arr[k, -3]), 5) for k in range(5)
        ],
        "wall_time_s": round(time.time() - t0, 2),
    }
    (DATA_DIR / "frostz_ugriz_mask_meta.json").write_text(
        json.dumps(mask_meta, indent=2)
    )
    log("Saved unions_3x2pt_frostz_w3_blinded.npz and frostz_ugriz_mask_meta.json!", t0)


if __name__ == "__main__":
    main()
