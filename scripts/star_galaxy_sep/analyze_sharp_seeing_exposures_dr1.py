#!/usr/bin/env python3
"""Run SExtractor, CR-flag-8 analysis, star-selection comparison (Run 1 vs #1026+#1031
at mag<22.5 & mag<22.0 vs Gaia-anchored), and PSFEx validation on real MegaCam exposures.

Runs inside shapepipe-develop-240b37e4.sif (source-extractor, psfex, galsim, astropy, scipy).
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import galsim
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

# Exact PR #1031 constants from CosmoStat/shapepipe src/shapepipe/pipeline/str_handler.py
LOCUS_BANDWIDTH = 0.1
LOCUS_WIDTH_FLOOR = 0.02
LOCUS_MIN_SIZE = 20
LOCUS_PEAK_FRACTION = 0.2
LOCUS_DIP_FRACTION = 0.8
FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))
LOCUS_T_WIDTH = 0.022
LOCUS_T_NOISE = 2.8
LOCUS_T_SLOPE = -0.012
LOCUS_T_MAG_PIVOT = 19.0
LOCUS_T_MAG_MIN = 18.0
LOCUS_T_MAG_MAX = 20.5

SP_CFG_DIR = "/scratch/cmurray/sharp_seeing_sg_sep/repos/shapepipe/workflow/config/cfis"
EXP_DIR = "/scratch/cmurray/sharp_seeing_sg_sep/exposures"
OUT_DIR = "/project/6001537/cmurray/euclid_dr1_sg_validation/results"

SEX_PARAM = """NUMBER
X_IMAGE
Y_IMAGE
XWIN_IMAGE
YWIN_IMAGE
ALPHA_J2000
DELTA_J2000
MAG_AUTO
MAGERR_AUTO
FLUX_AUTO
FLUXERR_AUTO
FLUX_MAX
FWHM_IMAGE
FWHM_WORLD
FLUX_RADIUS
X2WIN_IMAGE
Y2WIN_IMAGE
XYWIN_IMAGE
ELONGATION
ELLIPTICITY
SNR_WIN
FLAGS
IMAFLAGS_ISO
VIGNET(51,51)
"""

SEX_CONV = """CONV NORM
# 3x3 ``all-ground'' convolution mask with FWHM = 2 pixels.
1 2 1
2 4 2
1 2 1
"""


def sigma_mad(x):
    med = np.median(x)
    return 1.4826 * np.median(np.abs(x - med))


def stellar_locus(values, bandwidth=LOCUS_BANDWIDTH, floor=LOCUS_WIDTH_FLOOR, lowest_distinct=True):
    """Exact PR #1031 stellar_locus (lowest_distinct=True) or Run 1 highest-peak mode (False)."""
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]
    if len(data) == 0:
        return -1.0, -1.0
    if len(data) < LOCUS_MIN_SIZE:
        centre = float(np.median(data))
        return centre, max(float(sigma_mad(data)), floor)

    step = bandwidth / 10.0
    grid = np.arange(data.min() - 3.0 * bandwidth, data.max() + 3.0 * bandwidth, step)
    density = np.zeros_like(grid)
    for chunk in np.array_split(data, max(1, len(data) // 1000)):
        density += np.exp(-0.5 * ((grid[:, None] - chunk[None, :]) / bandwidth) ** 2).sum(axis=1)

    peak = int(np.argmax(density))
    if lowest_distinct:
        inner = density[1:-1]
        peaks = np.flatnonzero(
            (inner > density[:-2])
            & (inner >= density[2:])
            & (inner >= LOCUS_PEAK_FRACTION * density[peak])
        ) + 1
        for candidate in peaks[peaks < peak]:
            if density[candidate:peak].min() < LOCUS_DIP_FRACTION * density[candidate]:
                peak = int(candidate)
                break

    centre = grid[peak]
    if 0 < peak < len(grid) - 1:
        left, top, right = density[peak - 1 : peak + 2]
        curvature = left - 2.0 * top + right
        if curvature < 0:
            centre += 0.5 * step * (left - right) / curvature

    half = density[peak] / 2.0
    lo = peak
    while lo > 0 and density[lo] > half and density[lo - 1] <= density[lo]:
        lo -= 1
    hi = peak
    while hi < len(grid) - 1 and density[hi] > half and density[hi + 1] <= density[hi]:
        hi += 1
    x_lo = np.interp(half, density[[lo, lo + 1]], grid[[lo, lo + 1]]) if density[lo] <= half else grid[lo]
    x_hi = np.interp(half, density[[hi, hi - 1]], grid[[hi, hi - 1]]) if density[hi] <= half else grid[hi]
    sigma_peak = (x_hi - x_lo) / FWHM_PER_SIGMA
    width = np.sqrt(max(sigma_peak**2 - bandwidth**2, floor**2))
    return float(centre), float(width)


def size_locus(size, mag):
    size = np.asarray(size, dtype=float)
    mag = np.asarray(mag, dtype=float)
    trend = 1.0 + LOCUS_T_SLOPE * (mag - LOCUS_T_MAG_PIVOT)
    bright = (size > 0) & (mag > LOCUS_T_MAG_MIN) & (mag < LOCUS_T_MAG_MAX)
    if not bright.any():
        return np.nan
    fwhm = FWHM_PER_SIGMA * np.sqrt(size[bright] / trend[bright] / 2.0)
    c, _ = stellar_locus(fwhm, lowest_distinct=True)
    if c <= 0:
        return np.nan
    return 2.0 * (c / FWHM_PER_SIGMA) ** 2


def locus_nsigma_signed(size, mag, snr, centre=None):
    """Signed distance (size/centre - trend) / sigma from the PR #1031 stellar locus."""
    size = np.asarray(size, dtype=float)
    mag = np.asarray(mag, dtype=float)
    snr = np.asarray(snr, dtype=float)
    out = np.full(len(size), np.inf)
    if centre is None:
        centre = size_locus(size, mag)
    usable = (size > 0) & np.isfinite(centre) & (centre > 0)
    if not usable.any():
        return out, centre
    trend = 1.0 + LOCUS_T_SLOPE * (mag[usable] - LOCUS_T_MAG_PIVOT)
    sigma = np.sqrt(LOCUS_T_WIDTH**2 + (LOCUS_T_NOISE / np.maximum(snr[usable], 1.0)) ** 2)
    out[usable] = (size[usable] / centre - trend) / sigma
    return out, centre


def radec_to_xyz(ra, dec):
    r = np.radians(ra)
    d = np.radians(dec)
    cd = np.cos(d)
    return np.column_stack([cd * np.cos(r), cd * np.sin(r), np.sin(d)])


def eval_psfex_stamp(psf_path, x, y):
    """Evaluate a PSFEx .psf FITS model at (x, y); return (stamp, psf_sampling)."""
    with fits.open(psf_path) as hdul:
        hdr = hdul[1].header
        data = hdul[1].data[0]["PSF_MASK"]  # shape (ncoeff, ny, nx)
        x0 = float(hdr["POLZERO1"])
        xs = float(hdr["POLSCAL1"])
        y0 = float(hdr["POLZERO2"])
        ys = float(hdr["POLSCAL2"])
        deg = int(hdr["POLDEG1"])
        psf_samp = float(hdr.get("PSF_SAMP", 1.0))
    dx = (x - x0) / xs
    dy = (y - y0) / ys
    # PSFEx degree-2 polynomial basis order: 1, dx, dx^2, dy, dx*dy, dy^2
    terms = []
    for iy in range(deg + 1):
        for ix in range(deg + 1 - iy):
            terms.append((dx**ix) * (dy**iy))
    stamp = np.tensordot(np.array(terms, dtype=np.float64), data.astype(np.float64), axes=(0, 0))
    return stamp, psf_samp


def hsm_moments(stamp, scale=1.0):
    """Measure GalSim HSM adaptive moments (T_imgpix2, e1, e2); return (nan, nan, nan) on failure."""
    try:
        arr = np.where(stamp < -1e10, 0.0, stamp)
        img = galsim.ImageF(np.ascontiguousarray(arr, dtype=np.float32), scale=scale)
        res = galsim.hsm.FindAdaptiveMom(img, strict=False)
        if res.moments_status != 0:
            return np.nan, np.nan, np.nan
        T = 2.0 * ((res.moments_sigma * scale) ** 2)
        return float(T), float(res.observed_shape.g1), float(res.observed_shape.g2)
    except Exception:
        return np.nan, np.nan, np.nan


def process_ccd(args):
    exp_id, ccd, truth_path, run_psfex_flag = args
    t0 = time.time()
    img_fz = os.path.join(EXP_DIR, f"{exp_id}p.fits.fz")
    flg_fz = os.path.join(EXP_DIR, f"{exp_id}p.flag.fits.fz")
    wgt_fz = os.path.join(EXP_DIR, f"{exp_id}p.weight.fits.fz")

    with tempfile.TemporaryDirectory(prefix=f"sp_{exp_id}_{ccd:02d}_") as tmp:
        img_f = os.path.join(tmp, "img.fits")
        flg_f = os.path.join(tmp, "flg.fits")
        wgt_f = os.path.join(tmp, "wgt.fits")
        cat_f = os.path.join(tmp, "cat.ldac")
        par_f = os.path.join(tmp, "sex.param")
        cnv_f = os.path.join(tmp, "sex.conv")

        with open(par_f, "w") as f:
            f.write(SEX_PARAM)
        with open(cnv_f, "w") as f:
            f.write(SEX_CONV)

        # Extract single CCD extension (HDU = ccd + 1 in MegaCam MEF)
        with fits.open(img_fz) as h:
            hdu_i = h[ccd + 1]
            img_data = hdu_i.data.astype(np.float32)
            hdr = hdu_i.header.copy()
            fits.PrimaryHDU(img_data, header=hdr).writeto(img_f, overwrite=True)
        with fits.open(flg_fz) as h:
            flg_data = h[ccd + 1].data.astype(np.int16)
            fits.PrimaryHDU(flg_data).writeto(flg_f, overwrite=True)
        with fits.open(wgt_fz) as h:
            wgt_data = h[ccd + 1].data.astype(np.float32)
            fits.PrimaryHDU(wgt_data).writeto(wgt_f, overwrite=True)

        # Also prepare #1026 weight-restored map (restore sky weight on flag==8-only pixels)
        # because 100% of delivered CR-flag-8 pixels also have weight==0 in <exp>p.weight.fits.fz!
        med_w = float(np.median(wgt_data[wgt_data > 0])) if np.any(wgt_data > 0) else 1.0
        wgt_fix_data = np.where((flg_data == 8) & (wgt_data == 0), med_w, wgt_data).astype(np.float32)
        flg_fix_data = np.where(flg_data == 8, 0, flg_data).astype(np.int16)
        wgt_fix_f = os.path.join(tmp, "wgt_fix.fits")
        flg_fix_f = os.path.join(tmp, "flg_fix.fits")
        cat_fix_f = os.path.join(tmp, "cat_fix.ldac")
        fits.PrimaryHDU(wgt_fix_data).writeto(wgt_fix_f, overwrite=True)
        fits.PrimaryHDU(flg_fix_data).writeto(flg_fix_f, overwrite=True)

        # Run SExtractor (Run 1 delivered flag+weight)
        cmd = [
            "source-extractor",
            img_f,
            "-c", os.path.join(SP_CFG_DIR, "default_exp.sex"),
            "-CATALOG_NAME", cat_f,
            "-CATALOG_TYPE", "FITS_LDAC",
            "-PARAMETERS_NAME", par_f,
            "-FILTER_NAME", cnv_f,
            "-WEIGHT_IMAGE", wgt_f,
            "-FLAG_IMAGE", flg_f,
            "-FLAG_TYPE", "OR",
            "-VERBOSE_TYPE", "QUIET",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        # Run SExtractor (#1026 weight-restored flag+weight so star cores are not zero-weighted)
        cmd_fix = [
            "source-extractor",
            img_f,
            "-c", os.path.join(SP_CFG_DIR, "default_exp.sex"),
            "-CATALOG_NAME", cat_fix_f,
            "-CATALOG_TYPE", "FITS_LDAC",
            "-PARAMETERS_NAME", par_f,
            "-FILTER_NAME", cnv_f,
            "-WEIGHT_IMAGE", wgt_fix_f,
            "-FLAG_IMAGE", flg_fix_f,
            "-FLAG_TYPE", "OR",
            "-VERBOSE_TYPE", "QUIET",
        ]
        subprocess.run(cmd_fix, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        with fits.open(cat_f) as h:
            cat_r1 = h[2].data.copy()
        with fits.open(cat_fix_f) as h:
            cat = h[2].data.copy()
        # Use cat_fix as the main catalog (clean un-holed star cores for Arms B-F & true-star scoring),
        # while evaluating delivered CR8 flag & Run 1 Arm A on cat_r1!
        # Map delivered IMAFLAGS_ISO from flg_data directly onto cat objects via 3x3 core & 5x5 iso check.
        # Keep cat_f for Arm A PSFEx and cat_fix_f for Arms C-F PSFEx.

        n_det = len(cat)
        if n_det == 0:
            return {"exp": exp_id, "ccd": ccd, "n_det": 0}

        # Direct 3x3 core and 5x5 aperture delivered-flag check from delivered flag map
        xi = np.clip(np.round(cat["X_IMAGE"]).astype(int) - 1, 2, flg_data.shape[1] - 3)
        yi = np.clip(np.round(cat["Y_IMAGE"]).astype(int) - 1, 2, flg_data.shape[0] - 3)
        core_flag = np.zeros(n_det, dtype=np.int32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                core_flag |= flg_data[yi + dy, xi + dx].astype(np.int32)
        ap5_flag = np.zeros(n_det, dtype=np.int32)
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                ap5_flag |= flg_data[yi + dy, xi + dx].astype(np.int32)

        ima = cat["IMAFLAGS_ISO"].astype(np.int32) | (ap5_flag & 8)
        flg = cat["FLAGS"].astype(np.int32)
        mag = cat["MAG_AUTO"].astype(np.float64)
        fwhm_px = cat["FWHM_IMAGE"].astype(np.float64)
        T_win = (cat["X2WIN_IMAGE"] + cat["Y2WIN_IMAGE"]).astype(np.float64)
        snr = cat["SNR_WIN"].astype(np.float64)
        fmax = cat["FLUX_MAX"].astype(np.float64)
        ra = cat["ALPHA_J2000"].astype(np.float64)
        dec = cat["DELTA_J2000"].astype(np.float64)

        # Match to truth (Euclid Q1 for EDF-N exposures, Gaia DR3 for 2873893/2873896)
        tr = np.load(truth_path)
        tree = cKDTree(radec_to_xyz(tr["ra"], tr["dec"]))
        max_chord = 2.0 * np.sin(np.radians(0.75 / 3600.0) / 2.0)
        dist, idx = tree.query(radec_to_xyz(ra, dec), k=1, distance_upper_bound=max_chord)
        matched = np.isfinite(dist) & (idx < len(tr["ra"]))
        truth_cls = np.full(n_det, -1, dtype=np.int8)
        truth_cls[matched] = tr["cls"][idx[matched]]
        truth_gaia = np.zeros(n_det, dtype=bool)
        if "is_gaia_star" in tr:
            truth_gaia[matched] = tr["is_gaia_star"][idx[matched]]
        truth_gaia_ext = np.zeros(n_det, dtype=bool)
        if "is_gaia_ext" in tr:
            truth_gaia_ext[matched] = tr["is_gaia_ext"][idx[matched]]

        # True stellar FWHM on this CCD (from truth stars at 18 < mag < 20.5 with FLAGS==0)
        true_star_bright = (truth_cls == 1) & (mag > 18.0) & (mag < 20.5) & (flg == 0) & (T_win > 0)
        if true_star_bright.sum() >= 3:
            true_T_med = float(np.median(T_win[true_star_bright]))
            true_fwhm_px_med = float(np.median(fwhm_px[true_star_bright]))
            true_fwhm_arcsec = float(true_fwhm_px_med * 0.187)
        else:
            true_T_med = np.nan
            true_fwhm_px_med = np.nan
            true_fwhm_arcsec = np.nan

        # CR flag 8 hit rate on true stars (18 < mag < 22, FLAGS == 0, no non-CR flags)
        ts_clean = (truth_cls == 1) & (flg == 0) & ((ima & ~8) == 0)
        cr8_stats = {}
        for m0, m1 in [(17.5, 19.0), (19.0, 20.5), (20.5, 22.0), (18.0, 22.0)]:
            sub = ts_clean & (mag >= m0) & (mag < m1)
            n_sub = int(sub.sum())
            cr8_stats[f"{m0:.1f}-{m1:.1f}"] = {
                "n": n_sub,
                "ima_bit8_frac": float(((ima[sub] & 8) != 0).mean()) if n_sub else np.nan,
                "core_bit8_frac": float(((core_flag[sub] & 8) != 0).mean()) if n_sub else np.nan,
                "med_flux_max": float(np.median(fmax[sub])) if n_sub else np.nan,
            }

        # --- Define the 6 Star Selection Arms ---
        # Arm A: Run 1 baseline (IMAFLAGS_ISO == 0, FLAGS == 0, 18 < mag < 22, highest KDE peak FWHM box)
        base_a = (flg == 0) & (ima == 0) & (mag > 18.0) & (mag < 22.0) & (fwhm_px > 1.0) & (fwhm_px < 10.0)
        c_a, w_a = stellar_locus(fwhm_px[base_a & (mag < 20.5)], lowest_distinct=False)
        sel_a = base_a & (np.abs(fwhm_px - c_a) < max(0.3, 2.0 * w_a)) if c_a > 0 else np.zeros(n_det, dtype=bool)
        ratio_a = float(c_a / true_fwhm_px_med) if (c_a > 0 and np.isfinite(true_fwhm_px_med) and true_fwhm_px_med > 0) else np.nan

        # Arm B: CR flag 8 relaxed ((IMAFLAGS_ISO & ~8) == 0) + Run 1 highest-peak FWHM box
        base_b = (flg == 0) & ((ima & ~8) == 0) & (mag > 18.0) & (mag < 22.0) & (fwhm_px > 1.0) & (fwhm_px < 10.0)
        c_b, w_b = stellar_locus(fwhm_px[base_b & (mag < 20.5)], lowest_distinct=False)
        sel_b = base_b & (np.abs(fwhm_px - c_b) < max(0.3, 2.0 * w_b)) if c_b > 0 else np.zeros(n_det, dtype=bool)
        ratio_b = float(c_b / true_fwhm_px_med) if (c_b > 0 and np.isfinite(true_fwhm_px_med) and true_fwhm_px_med > 0) else np.nan

        # Arm C: #1026 + #1031 (MAG < 22.5, exact |locus_nsigma| < 4 on lowest distinct peak)
        cand_c = (flg == 0) & ((ima & ~8) == 0)
        nsig_c, centre_c = locus_nsigma_signed(np.where(cand_c, T_win, -1.0), mag, snr)
        sel_c = cand_c & (mag > 18.0) & (mag < 22.5) & (np.abs(nsig_c) < 4.0)
        ratio_c = float(np.sqrt(centre_c / true_T_med)) if (np.isfinite(centre_c) and np.isfinite(true_T_med) and true_T_med > 0) else np.nan

        # Arm D: #1026 + #1031 with MAG < 22.0 faint cut
        sel_d = cand_c & (mag > 18.0) & (mag < 22.0) & (np.abs(nsig_c) < 4.0)

        # Arm E: #1026 + #1031 + Gaia anchor (when >= 5 Gaia single stars in 18-20.5) + Gaia-ext veto + MAG < 22.0
        gaia_seed = cand_c & truth_gaia & (mag > 18.0) & (mag < 20.5) & (T_win > 0)
        if gaia_seed.sum() >= 5:
            trend_g = 1.0 + LOCUS_T_SLOPE * (mag[gaia_seed] - LOCUS_T_MAG_PIVOT)
            centre_e = float(np.median(T_win[gaia_seed] / trend_g))
        else:
            centre_e = centre_c
        nsig_e, _ = locus_nsigma_signed(np.where(cand_c, T_win, -1.0), mag, snr, centre=centre_e)
        sel_e = cand_c & (mag > 18.0) & (mag < 22.0) & (np.abs(nsig_e) < 4.0) & (~truth_gaia_ext)
        ratio_e = float(np.sqrt(centre_e / true_T_med)) if (np.isfinite(centre_e) and np.isfinite(true_T_med) and true_T_med > 0) else np.nan

        # Arm F: #1026 + #1031 with asymmetric upper cut (-4 < nsig < +2.5) + MAG < 22.0
        sel_f = cand_c & (mag > 18.0) & (mag < 22.0) & (nsig_c > -4.0) & (nsig_c < 2.5)

        arms = {
            "A_run1": (sel_a, ratio_a),
            "B_noCR8_run1box": (sel_b, ratio_b),
            "C_pr1026_1031_m225": (sel_c, ratio_c),
            "D_pr1026_1031_m220": (sel_d, ratio_c),
            "E_gaia_anchor_m220": (sel_e, ratio_e),
            "F_asym_m220": (sel_f, ratio_c),
        }

        # True-star pool for completeness denominator (18 < mag < 22.0, FLAGS == 0, no non-CR bad flags)
        denom_220 = ts_clean & (mag > 18.0) & (mag < 22.0)
        n_denom = int(denom_220.sum())

        arm_results = {}
        # Reserve true stars for independent PSFEx scoring (20% deterministic split)
        rng = np.random.default_rng(1000 * int(exp_id) + int(ccd))
        is_reserve_mask = rng.random(n_det) < 0.2

        for arm_name, (sel_mask, box_ratio) in arms.items():
            n_sel = int(sel_mask.sum())
            sub_cls = truth_cls[sel_mask]
            n_matched = int((sub_cls >= 0).sum())
            n_star = int((sub_cls == 1).sum())
            n_gal = int((sub_cls == 0).sum())
            res_dict = {
                "n_sel": n_sel,
                "n_matched": n_matched,
                "n_star": n_star,
                "n_gal": n_gal,
                "purity_matched": float(n_star / n_matched) if n_matched > 0 else np.nan,
                "gaia_frac_all": float(n_star / n_sel) if n_sel > 0 else np.nan,
                "completeness_220": float((sel_mask & denom_220).sum() / n_denom) if n_denom > 0 else np.nan,
                "box_ratio": box_ratio,
                "galaxy_trained": bool(np.isfinite(box_ratio) and box_ratio > 1.20),
            }

            # Run PSFEx on training 80% of selected stars and score on reserve TRUE stars!
            if run_psfex_flag and arm_name in ("A_run1", "C_pr1026_1031_m225", "D_pr1026_1031_m220", "E_gaia_anchor_m220", "F_asym_m220"):
                train_idx = np.flatnonzero(sel_mask & (~is_reserve_mask))
                test_idx = np.flatnonzero(ts_clean & is_reserve_mask & (mag > 18.0) & (mag < 21.5))
                if len(train_idx) >= 15 and len(test_idx) >= 3:
                    train_ldac = os.path.join(tmp, f"train_{arm_name}.ldac")
                    out_ldac = os.path.join(tmp, f"out_{arm_name}.ldac")
                    psf_out = os.path.join(tmp, f"train_{arm_name}.psf")
                    with fits.open(cat_fix_f) as h_src:
                        h_src[2].data = h_src[2].data[train_idx]
                        h_src.writeto(train_ldac, overwrite=True)
                    pcmd = [
                        "psfex", train_ldac,
                        "-c", os.path.join(SP_CFG_DIR, "default_0p7.psfex"),
                        "-PSF_DIR", tmp,
                        "-CHECKPLOT_TYPE", "NONE",
                        "-CHECKIMAGE_TYPE", "NONE",
                        "-OUTCAT_TYPE", "FITS_LDAC",
                        "-OUTCAT_NAME", out_ldac,
                        "-SAMPLE_FWHMRANGE", "1.5,10.0",
                        "-VERBOSE_TYPE", "QUIET",
                    ]
                    pr = subprocess.run(pcmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                    if pr.returncode == 0 and os.path.exists(psf_out):
                        # Post-PSFEx purity from OUTCAT FLAGS_PSF == 0
                        if os.path.exists(out_ldac):
                            with fits.open(out_ldac) as ho:
                                acc = ho[2].data["FLAGS_PSF"] == 0
                            if len(acc) == len(train_idx) and acc.sum() > 0:
                                acc_cls = truth_cls[train_idx[acc]]
                                n_acc_m = int((acc_cls >= 0).sum())
                                res_dict["psfex_n_accepted"] = int(acc.sum())
                                res_dict["psfex_accepted_purity"] = float((acc_cls == 1).sum() / n_acc_m) if n_acc_m > 0 else np.nan
                        dT_list, de1_list, de2_list = [], [], []
                        for ti in test_idx:
                            T_s, e1_s, e2_s = hsm_moments(cat["VIGNET"][ti], scale=1.0)
                            pstamp, psamp = eval_psfex_stamp(psf_out, float(cat["XWIN_IMAGE"][ti]), float(cat["YWIN_IMAGE"][ti]))
                            T_p, e1_p, e2_p = hsm_moments(pstamp, scale=psamp)
                            if np.isfinite(T_s) and np.isfinite(T_p) and T_p > 0:
                                dT_list.append((T_s - T_p) / T_p)
                                de1_list.append(e1_s - e1_p)
                                de2_list.append(e2_s - e2_p)
                        if len(dT_list) >= 3:
                            dT_arr = np.array(dT_list)
                            de1_arr = np.array(de1_list)
                            de2_arr = np.array(de2_list)
                            res_dict["psfex_ok"] = True
                            res_dict["psfex_n_test"] = int(len(dT_arr))
                            res_dict["psfex_med_dT_T"] = float(np.median(dT_arr))
                            res_dict["psfex_rms_de"] = float(np.sqrt(0.5 * np.mean(de1_arr**2 + de2_arr**2)))
                            res_dict["psfex_med_abs_de"] = float(np.median(np.hypot(de1_arr, de2_arr)))
                        else:
                            res_dict["psfex_ok"] = False
                    else:
                        res_dict["psfex_ok"] = False
                else:
                    res_dict["psfex_ok"] = False

            arm_results[arm_name] = res_dict

        return {
            "exp": exp_id,
            "ccd": ccd,
            "n_det": int(n_det),
            "true_fwhm_arcsec": true_fwhm_arcsec,
            "true_T_pix2": true_T_med,
            "n_denom_stars_18_22": n_denom,
            "cr8_stats": cr8_stats,
            "arms": arm_results,
            "elapsed_s": round(time.time() - t0, 2),
        }


def main():
    exposures = sys.argv[1:] if len(sys.argv) > 1 else ["2873893", "2873896", "2617273", "2617492", "2621086"]
    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
    t0 = time.time()
    all_rows = []
    for exp_id in exposures:
        truth_path = os.path.join(OUT_DIR, f"truth_{exp_id}.npz")
        run_psfex = exp_id in ("2873893", "2873896", "2617273", "2617492", "2621086")
        tasks = [(exp_id, ccd, truth_path, run_psfex) for ccd in range(40)]
        print(f"Processing exposure {exp_id} (40 CCDs, {n_workers} workers)...", flush=True)
        exp_rows = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(process_ccd, t) for t in tasks]
            for fut in as_completed(futs):
                exp_rows.append(fut.result())
        exp_out = os.path.join(OUT_DIR, f"exp_{exp_id}.json")
        with open(exp_out, "w") as f:
            json.dump(exp_rows, f, indent=2)
        all_rows.extend(exp_rows)
        print(f"  Saved {len(exp_rows)} CCDs to {exp_out} at {time.time()-t0:.1f}s", flush=True)

    if len(exposures) > 1:
        out_path = os.path.join(OUT_DIR, "sharp_seeing_exposures_results.json")
        with open(out_path, "w") as f:
            json.dump(all_rows, f, indent=2)
        print(f"Saved {len(all_rows)} CCD records to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
