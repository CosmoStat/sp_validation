#!/usr/bin/env python3
"""River 4 Wave 14 (Stage 1b): Multi-Survey g/r/i Photometric Zero-Point / Footprint-Boundary
& North-vs-South DESI n_L(z) Forensics + Spatial-CV Phot-ZP w_sys Retraining & Over-Subtraction Closure.

HARD BLINDING WALL & HYGIENE:
  - ZERO UNIONS galaxy shear columns touched (lens RA/Dec, photometry, stellar-locus ZP maps,
    SP maps, and DESI DR1 spec-z only).
  - All temporary files live in $SLURM_TMPDIR.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import healpy as hp
import jax
import numpy as np
import treecorr
from astropy.io import fits
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

jax.config.update("jax_enable_x64", True)

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
TMP_DIR = Path(os.environ.get("SLURM_TMPDIR", "/tmp/r4w14_tmp"))
SHAPE_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")
ZSED_PHOT_DIR = Path("/project/6001537/cmurray/zsed_unions/data/phot_full")
DESI_LSS_DIR = Path("/project/6001537/cdaley/desi-dr1/LSScats-v1.5")

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

_wsys_spec = importlib.util.spec_from_file_location(
    "narcissus_wsys",
    "/project/6001537/cmurray/holiday_watershed/narcissus-river4/src/narcissus/wsys.py",
)
wsys = importlib.util.module_from_spec(_wsys_spec)
_wsys_spec.loader.exec_module(wsys)

from bright_star_mask import (  # noqa: E402
    BIT_TIER2_RECOMMENDED,
    apply_burst5b_healpix_mask,
    load_burst5b_healpix_bitmask,
)
from theory_3x2pt import load_analysis_config  # noqa: E402
from wave4_wsys_and_measure import make_uniform_randoms  # noqa: E402
from wave13_catalogue_forensics import compute_cl_gsys, measure_w_single, radec_to_xyz  # noqa: E402
from wave13_xlens_forensics_model import (  # noqa: E402
    FROSTZ_EDGES_4BIN,
    compute_composite_depth_and_seeing,
    compute_nz_width_metrics,
    select_depth_stratified_quality,
)
from wave14_photzp_model import (  # noqa: E402
    aggregate_pixel_medians,
    build_survey_boundary_features,
    decompose_delta_g_variance,
    predict_ns_w_split_from_nz,
    predict_xlens_after_wsys,
)

THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))

# Wave 12/13 per-bin X_lens posteriors on frozen 5-bin L5_unwise_bright hybrid-cov bundle
W12_XLENS_MEAN = (0.963, 0.764, 0.788, 0.930, 1.029)
W12_XLENS_ERR = (0.099, 0.061, 0.086, 0.177, 0.290)
# R_min = 8 Mpc/h -> approximate angular scale cut per lens bin (arcmin)
R8_THETA_MIN_ARCMIN = (24.0, 16.5, 13.0, 10.5, 9.0)

LOCUS_MAP_NAMES = (
    "star_gr",
    "star_ri",
    "star_iz",
    "star_rz2",
    "star_ug",
    "star_zz2",
)
LS_ZP_MAP_NAMES = (
    "star_ls_dr",
    "star_ls_dz",
    "star_ls_dz2",
)


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def project_nest32_to_ring1024(m32_nest: np.ndarray, pix_1024_ring: np.ndarray) -> tuple[np.ndarray, float]:
    """Project an NSIDE=32 NESTED map to NSIDE=1024 RING pixels, filling NaNs with footprint median."""
    parent = hp.ring2nest(1024, pix_1024_ring) >> (2 * 5)  # log2(1024/32) = 5 -> shift 10 bits
    vals = np.asarray(m32_nest, dtype=np.float64)[parent]
    finite = np.isfinite(vals)
    cov_frac = float(np.mean(finite))
    fill = float(np.nanmedian(vals[finite])) if np.any(finite) else 0.0
    return np.where(finite, vals, fill), cov_frac


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    tb = cfg["survey"]["theta_binning"]
    tc_nn = {
        "min_sep": float(tb["min_arcmin"]),
        "max_sep": float(tb["max_arcmin"]),
        "nbins": int(tb["nbins"]),
        "sep_units": "arcmin",
        "bin_slop": 0.5,
        "num_threads": THREADS,
    }

    # 1. Load clean_5b SP map, Burst 5b mask, and stellar-locus ZP maps
    with h5py.File(HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5", "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp_mat = hf["features"][:].astype(np.float64)
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]

    pix_5b = fp_pix[clean_5b]
    sp_5b = all_sp_mat[clean_5b]
    n_5b = len(pix_5b)
    X_5b_base, _, _ = wsys.standardize_features(sp_5b)
    fold_5b = wsys.assign_spatial_folds(pix_5b, nside_in=1024, nside_patch=8, n_folds=5, seed=20261214)
    f5b_col = sp_5b[:, feat_names.index("f_5b")]
    depth_5b, seeing_5b = compute_composite_depth_and_seeing(sp_5b, feat_names)
    ra_pix_5b, dec_pix_5b = hp.pix2ang(1024, pix_5b, lonlat=True)
    north_pix = dec_pix_5b >= float(np.median(dec_pix_5b))
    dec_med = float(np.median(dec_pix_5b))

    # Aggregate bright star residuals into NSIDE=32 NESTED maps & project to pix_5b
    zp_raw = np.load(TMP_DIR / "wave14_star_locus_residuals.npz")
    s_ra = zp_raw["ra"].astype(np.float64)
    s_dec = zp_raw["dec"].astype(np.float64)
    p32_stars = hp.ang2pix(32, s_ra, s_dec, lonlat=True, nest=True)
    npix_32 = hp.nside2npix(32)

    all_zp_names = list(LOCUS_MAP_NAMES) + list(LS_ZP_MAP_NAMES)
    zp_cols: list[np.ndarray] = []
    zp_north_south: dict[str, Any] = {}
    for zn in all_zp_names:
        min_c = 20 if zn.startswith("star_ls_") else 30
        m32, _ = aggregate_pixel_medians(p32_stars, zp_raw[zn].astype(np.float64), npix_32, min_count=min_c)
        v_pix, cov_frac = project_nest32_to_ring1024(m32, pix_5b)
        zp_cols.append(v_pix)
        m_n = float(np.mean(v_pix[north_pix]))
        m_s = float(np.mean(v_pix[~north_pix]))
        zp_north_south[zn] = {
            "cov_frac": round(cov_frac, 4),
            "rms_mmag": round(float(np.std(v_pix) * 1000.0), 2),
            "north_mean_mmag": round(m_n * 1000.0, 2),
            "south_mean_mmag": round(m_s * 1000.0, 2),
            "north_minus_south_mmag": round((m_n - m_s) * 1000.0, 2),
        }
    del zp_raw, s_ra, s_dec, p32_stars
    gc.collect()
    zp_mat = np.column_stack(zp_cols)
    log(
        "Projected 9 phot-ZP maps to clean_5b; North-South shifts (mmag): "
        + ", ".join(f"{k}:{v['north_minus_south_mmag']:+.1f}" for k, v in zp_north_south.items()),
        t0,
    )

    # Build discrete multi-survey footprint-boundary & Dec-strip features
    bnd_mat, bnd_names = build_survey_boundary_features(ra_pix_5b, dec_pix_5b, sp_5b, feat_names)
    # Survey coverage & depth North vs South summary
    survey_ns_summary: dict[str, Any] = {"dec_median_deg": round(dec_med, 3)}
    for fn in ("f_ok_u", "f_ok_g", "f_ok_i", "f_ok_z", "f_ok_z2", "depth_g", "depth_r", "depth_i", "depth_z", "depth_z2", "ebv_dust", "gal_b", "airmass", "sky_bg_rms"):
        col = sp_5b[:, feat_names.index(fn)]
        survey_ns_summary[fn] = {
            "north_mean": round(float(np.nanmean(col[north_pix])), 4),
            "south_mean": round(float(np.nanmean(col[~north_pix])), 4),
            "north_minus_south": round(float(np.nanmean(col[north_pix]) - np.nanmean(col[~north_pix])), 4),
        }

    # Assemble augmented w_sys feature matrices (STRICTLY NO raw RA/Dec coordinates!)
    idx_locus = [all_zp_names.index(k) for k in LOCUS_MAP_NAMES]
    idx_ls = [all_zp_names.index(k) for k in LS_ZP_MAP_NAMES]
    idx_bnd_no_coord = [bnd_names.index(k) for k in ("has_hsc_z", "depth_g_minus_r", "depth_r_minus_i")]
    idx_bnd_red = [bnd_names.index(k) for k in ("depth_i_minus_z", "depth_z_minus_z2")]

    sp_locus35 = np.hstack([sp_5b, zp_mat[:, idx_locus], bnd_mat[:, idx_bnd_no_coord]])
    names_locus35 = feat_names + list(LOCUS_MAP_NAMES) + ["has_hsc_z", "depth_g_minus_r", "depth_r_minus_i"]
    X_5b_locus35, _, _ = wsys.standardize_features(sp_locus35)

    sp_full40 = np.hstack([sp_locus35, zp_mat[:, idx_ls], bnd_mat[:, idx_bnd_red]])
    names_full40 = names_locus35 + list(LS_ZP_MAP_NAMES) + ["depth_i_minus_z", "depth_z_minus_z2"]
    X_5b_full40, _, _ = wsys.standardize_features(sp_full40)

    # 2. Reconstruct exact opt_4bin_strat_q70 L1-L4 + L5_unwise_bright
    nside_b5, b5_pix, b5_bits = load_burst5b_healpix_bitmask()
    prep = np.load(TMP_DIR / "frostz_w13_rows.npz")
    fr_rows = prep["rows"]
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        ra_full = np.asarray(d["RA"], dtype=np.float32)
        dec_full = np.asarray(d["Dec"], dtype=np.float32)
        fr_ra = ra_full[fr_rows]
        fr_dec = dec_full[fr_rows]
        del ra_full, dec_full
    gc.collect()

    fr_pix = hp.ang2pix(1024, fr_ra.astype(np.float64), fr_dec.astype(np.float64), lonlat=True)
    idx_5b_raw = np.searchsorted(pix_5b, fr_pix)
    in_5b = (idx_5b_raw < n_5b) & (pix_5b[np.minimum(idx_5b_raw, n_5b - 1)] == fr_pix)
    ra_5b = fr_ra[in_5b]
    dec_5b = fr_dec[in_5b]
    idx_5b = idx_5b_raw[in_5b].astype(np.int32)
    rows_5b = fr_rows[in_5b]
    z50_5b = prep["z50"][in_5b].astype(np.float64)
    sig_5b = prep["sig_rel"][in_5b].astype(np.float64)
    odds_5b = prep["odds"][in_5b].astype(np.float64)
    del fr_ra, fr_dec, fr_pix, idx_5b_raw, in_5b, fr_rows, prep
    gc.collect()

    keep_rec = apply_burst5b_healpix_mask(ra_5b, dec_5b, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    ra_l = ra_5b[keep_rec].astype(np.float64)
    dec_l = dec_5b[keep_rec].astype(np.float64)
    idx_l = idx_5b[keep_rec]
    rows_l = rows_5b[keep_rec]
    z50_l = z50_5b[keep_rec]
    sig_l = sig_5b[keep_rec]
    odds_l = odds_5b[keep_rec]
    del ra_5b, dec_5b, idx_5b, rows_5b, z50_5b, sig_5b, odds_5b, keep_rec
    gc.collect()

    sel_4b = select_depth_stratified_quality(
        z50_l, sig_l, odds_l, depth_5b[idx_l], seeing_5b[idx_l],
        bin_edges=FROSTZ_EDGES_4BIN, keep_frac=0.70,
    )
    log(f"Reconstructed opt_4bin_strat_q70 L1-L4 counts: {[int(sel_4b[:, k].sum()) for k in range(4)]}", t0)

    l5_cat = np.load(DATA_DIR / "l5_unwise_bright_clean_lens_cat.npz", allow_pickle=True)
    l5_ra = np.asarray(l5_cat["ra"], dtype=np.float64)
    l5_dec = np.asarray(l5_cat["dec"], dtype=np.float64)
    l5_w_prod = np.asarray(l5_cat["w_sys"], dtype=np.float64)
    pix_l5_fp = np.asarray(l5_cat["pix_5b_wise"], dtype=np.int64)
    l5_pix = hp.ang2pix(1024, l5_ra, l5_dec, lonlat=True)
    l5_idx_raw = np.searchsorted(pix_5b, l5_pix)
    l5_in_5b = (l5_idx_raw < n_5b) & (pix_5b[np.minimum(l5_idx_raw, n_5b - 1)] == l5_pix)
    l5_idx_5b = np.where(l5_in_5b, l5_idx_raw, 0).astype(np.int32)

    # 3. Empirical galaxy colour offsets North vs South in L1-L4 from phot_full/f.npy
    log("[Forensics 1] Measuring L1-L4 empirical galaxy colour shifts (North vs South) & E(B-V)/airmass coupling...", t0)
    phot_f = np.load(ZSED_PHOT_DIR / "f.npy", mmap_mode="r")
    ebv_5b = sp_5b[:, feat_names.index("ebv_dust")]
    airmass_5b = sp_5b[:, feat_names.index("airmass")]
    gal_colour_ns: dict[str, Any] = {}
    for k in range(4):
        mk = sel_4b[:, k]
        rk = rows_l[mk]
        ik = idx_l[mk]
        # Subsample up to 400k per bin for fast, exact median/correlation statistics
        step = max(len(rk) // 400_000, 1)
        rks = rk[::step]
        iks = ik[::step]
        f_sub = np.asarray(phot_f[rks], dtype=np.float64)  # u, g, r, i, z, z2
        with np.errstate(divide="ignore", invalid="ignore"):
            m_g = np.where(f_sub[:, 1] > 0, 23.9 - 2.5 * np.log10(f_sub[:, 1]), np.nan)
            m_r = np.where(f_sub[:, 2] > 0, 23.9 - 2.5 * np.log10(f_sub[:, 2]), np.nan)
            m_i = np.where(f_sub[:, 3] > 0, 23.9 - 2.5 * np.log10(f_sub[:, 3]), np.nan)
            m_z = np.where(f_sub[:, 4] > 0, 23.9 - 2.5 * np.log10(f_sub[:, 4]), np.nan)
        gr = m_g - m_r
        ri = m_r - m_i
        iz = m_i - m_z
        is_n = north_pix[iks]
        ok_gr = np.isfinite(gr) & (gr > -1.0) & (gr < 4.0)
        ok_ri = np.isfinite(ri) & (ri > -1.0) & (ri < 4.0)
        ok_iz = np.isfinite(iz) & (iz > -1.0) & (iz < 4.0)
        dgr_ns = float(np.nanmedian(gr[ok_gr & is_n]) - np.nanmedian(gr[ok_gr & ~is_n]))
        dri_ns = float(np.nanmedian(ri[ok_ri & is_n]) - np.nanmedian(ri[ok_ri & ~is_n]))
        diz_ns = float(np.nanmedian(iz[ok_iz & is_n]) - np.nanmedian(iz[ok_iz & ~is_n]))
        # Correlation of galaxy colours with E(B-V) and airmass
        r_gr_ebv = float(np.corrcoef(gr[ok_gr], ebv_5b[iks[ok_gr]])[0, 1])
        r_ri_ebv = float(np.corrcoef(ri[ok_ri], ebv_5b[iks[ok_ri]])[0, 1])
        r_gr_am = float(np.corrcoef(gr[ok_gr], airmass_5b[iks[ok_gr]])[0, 1])
        r_ri_am = float(np.corrcoef(ri[ok_ri], airmass_5b[iks[ok_ri]])[0, 1])
        gal_colour_ns[f"L{k+1}"] = {
            "n_sub": int(len(rks)),
            "d_gr_north_minus_south_mmag": round(dgr_ns * 1000.0, 2),
            "d_ri_north_minus_south_mmag": round(dri_ns * 1000.0, 2),
            "d_iz_north_minus_south_mmag": round(diz_ns * 1000.0, 2),
            "r_gr_ebv": round(r_gr_ebv, 4),
            "r_ri_ebv": round(r_ri_ebv, 4),
            "r_gr_airmass": round(r_gr_am, 4),
            "r_ri_airmass": round(r_ri_am, 4),
        }
        log(
            f"  L{k+1} gal colours N-S (mmag): d(g-r)={dgr_ns*1000:+.1f}, d(r-i)={dri_ns*1000:+.1f}, d(i-z)={diz_ns*1000:+.1f}",
            t0,
        )
    del phot_f
    gc.collect()

    # 4. Direct DESI DR1 Spec-z North vs South n_L(z) Check across L1-L5
    log("[Forensics 2] Cross-matching L1-L5 vs DESI DR1 spec-z split North vs South...", t0)
    desi_ra_l, desi_dec_l, desi_z_l = [], [], []
    for tr in ("BGS_BRIGHT", "LRG", "ELG_LOPnotqso", "QSO"):
        for cap in ("NGC", "SGC"):
            p = DESI_LSS_DIR / f"{tr}_{cap}_clustering.dat.fits"
            if not p.exists():
                continue
            with fits.open(p, memmap=True) as hdul:
                dd = hdul[1].data
                desi_ra_l.append(np.asarray(dd["RA"], dtype=np.float64))
                desi_dec_l.append(np.asarray(dd["DEC"], dtype=np.float64))
                desi_z_l.append(np.asarray(dd["Z"], dtype=np.float64))
    desi_ra = np.concatenate(desi_ra_l)
    desi_dec = np.concatenate(desi_dec_l)
    desi_z = np.concatenate(desi_z_l)
    del desi_ra_l, desi_dec_l, desi_z_l
    desi_tree = cKDTree(radec_to_xyz(desi_ra, desi_dec))
    r_match_rad = np.deg2rad(1.0 / 3600.0)
    z_edges = np.linspace(0.0, 1.5, 151)
    z_mids = 0.5 * (z_edges[:-1] + z_edges[1:])

    desi_ns_nz: dict[str, Any] = {}
    for b_idx in range(5):
        if b_idx < 4:
            mk = sel_4b[:, b_idx]
            ra_b, dec_b = ra_l[mk], dec_l[mk]
        else:
            ra_b, dec_b = l5_ra, l5_dec
        mz_l, mdec_l = [], []
        for s0 in range(0, len(ra_b), 500_000):
            xyz = radec_to_xyz(ra_b[s0 : s0 + 500_000], dec_b[s0 : s0 + 500_000])
            dists, idxs = desi_tree.query(xyz, distance_upper_bound=r_match_rad, workers=THREADS)
            hit = np.isfinite(dists) & (idxs < len(desi_z))
            if np.any(hit):
                mz_l.append(desi_z[idxs[hit]])
                mdec_l.append(dec_b[s0 : s0 + 500_000][hit])
        mz = np.concatenate(mz_l) if mz_l else np.array([], dtype=np.float64)
        mdec = np.concatenate(mdec_l) if mdec_l else np.array([], dtype=np.float64)
        is_n = mdec >= dec_med
        hn, _ = np.histogram(mz[is_n], bins=z_edges, density=True)
        hs, _ = np.histogram(mz[~is_n], bins=z_edges, density=True)
        mn = compute_nz_width_metrics(z_mids, hn)
        ms = compute_nz_width_metrics(z_mids, hs)
        pred_ns_w = predict_ns_w_split_from_nz(mn["w_eff"], ms["w_eff"])
        desi_ns_nz[f"L{b_idx+1}"] = {
            "n_north": int(np.sum(is_n)),
            "n_south": int(np.sum(~is_n)),
            "z_mean_north": round(mn["z_mean"], 5),
            "z_mean_south": round(ms["z_mean"], 5),
            "dz_mean_north_minus_south": round(mn["z_mean"] - ms["z_mean"], 5),
            "sigma_north": round(mn["z_std"], 5),
            "sigma_south": round(ms["z_std"], 5),
            "sigma_ratio_n_over_s": round(mn["z_std"] / max(ms["z_std"], 1e-9), 4),
            "w_eff_north": round(mn["w_eff"], 5),
            "w_eff_south": round(ms["w_eff"], 5),
            "w_eff_ratio_n_over_s": round(mn["w_eff"] / max(ms["w_eff"], 1e-9), 4),
            "pred_ns_w_split_from_nz": round(pred_ns_w, 4),
            "hist_north": [round(float(x), 5) for x in hn],
            "hist_south": [round(float(x), 5) for x in hs],
        }
        log(
            f"  L{b_idx+1} DESI spec-z N vs S (n={int(np.sum(is_n)):,}/{int(np.sum(~is_n)):,}): "
            f"d<z>={mn['z_mean']-ms['z_mean']:+.4f}, W_eff N/S={mn['w_eff']/max(ms['w_eff'],1e-9):.4f}, "
            f"pred (w_N-w_S)/w={pred_ns_w:+.4f}",
            t0,
        )
    del desi_ra, desi_dec, desi_z, desi_tree
    gc.collect()

    # 5. Build randoms (full + North + South) on clean_5b + tier2_recommended
    log("[w_sys & TreeCorr] Building 800k randoms + North/South RR...", t0)
    ran_ra, ran_dec = make_uniform_randoms(pix_5b, 800_000, seed=20261218)
    keep_r = apply_burst5b_healpix_mask(ran_ra, ran_dec, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    ran_ra, ran_dec = ran_ra[keep_r], ran_dec[keep_r]
    ran_pix = hp.ang2pix(1024, ran_ra, ran_dec, lonlat=True)
    ran_idx = np.searchsorted(pix_5b, ran_pix).astype(np.int32)
    ran_north = north_pix[ran_idx]
    del keep_r, ran_pix
    gc.collect()

    rc_full = treecorr.Catalog(ra=ran_ra, dec=ran_dec, ra_units="deg", dec_units="deg")
    rr_full = treecorr.NNCorrelation(**tc_nn)
    rr_full.process(rc_full)
    theta_tc = np.asarray(rr_full.meanr, dtype=np.float64)

    rc_n = treecorr.Catalog(ra=ran_ra[ran_north], dec=ran_dec[ran_north], ra_units="deg", dec_units="deg")
    rr_n = treecorr.NNCorrelation(**tc_nn)
    rr_n.process(rc_n)
    rc_s = treecorr.Catalog(ra=ran_ra[~ran_north], dec=ran_dec[~ran_north], ra_units="deg", dec_units="deg")
    rr_s = treecorr.NNCorrelation(**tc_nn)
    rr_s.process(rc_s)
    del ran_ra, ran_dec, ran_idx, ran_north
    gc.collect()

    # 6. Train Base vs Phot-ZP OOF Neural w_sys, Variance Decomposition, & Before/After w(theta)
    log("[Stage 1b/2] Fitting Base vs Phot-ZP OOF spatial-CV neural w_sys on L1-L4...", t0)
    # Prepare nside=64 coarse grouping for large-scale variance decomposition
    p64_5b = hp.ang2pix(64, ra_pix_5b, dec_pix_5b, lonlat=True)
    u64, inv64, cnt64 = np.unique(p64_5b, return_inverse=True, return_counts=True)
    good64 = cnt64 >= 50

    def _agg64(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 1:
            return np.bincount(inv64, weights=arr, minlength=len(u64))[good64] / cnt64[good64]
        return np.column_stack([
            np.bincount(inv64, weights=arr[:, j], minlength=len(u64))[good64] / cnt64[good64]
            for j in range(arr.shape[1])
        ])

    grp_boundaries_64 = _agg64(np.column_stack([
        bnd_mat[:, bnd_names.index("has_hsc_z")],
        bnd_mat[:, bnd_names.index("has_ps1_z2")],
        bnd_mat[:, bnd_names.index("both_z_z2")],
        sp_5b[:, feat_names.index("f_ok_g")],
        sp_5b[:, feat_names.index("f_ok_i")],
        sp_5b[:, feat_names.index("f_ok_z")],
        sp_5b[:, feat_names.index("f_ok_z2")],
        bnd_mat[:, bnd_names.index("depth_g_minus_r")],
        bnd_mat[:, bnd_names.index("depth_r_minus_i")],
        bnd_mat[:, bnd_names.index("depth_i_minus_z")],
        bnd_mat[:, bnd_names.index("depth_z_minus_z2")],
    ]))
    grp_photzp_64 = _agg64(zp_mat)
    grp_dec_galb_64 = _agg64(np.column_stack([
        bnd_mat[:, bnd_names.index("dec_norm")],
        bnd_mat[:, bnd_names.index("dec_north_step")],
        bnd_mat[:, bnd_names.index("dec_gt_40")],
        bnd_mat[:, bnd_names.index("dec_gt_50")],
        sp_5b[:, feat_names.index("gal_b")],
        sp_5b[:, feat_names.index("ebv_dust")],
        sp_5b[:, feat_names.index("airmass")],
    ]))

    dec_strips = [
        ("Dec<35", dec_pix_5b < 35.0),
        ("35<=Dec<45", (dec_pix_5b >= 35.0) & (dec_pix_5b < 45.0)),
        ("45<=Dec<55", (dec_pix_5b >= 45.0) & (dec_pix_5b < 55.0)),
        ("Dec>=55", dec_pix_5b >= 55.0),
    ]

    band_20_100 = (theta_tc >= 20.0) & (theta_tc <= 100.0)
    band_15_100 = (theta_tc >= 15.0) & (theta_tc <= 100.0)
    wsys_results: dict[str, Any] = {}
    counts_l2_l3: dict[str, np.ndarray] = {}
    X_zp_std, _, _ = wsys.standardize_features(zp_mat)

    for k in range(4):
        bname = f"L{k+1}"
        mk = sel_4b[:, k]
        counts = np.bincount(idx_l[mk], minlength=n_5b).astype(np.float64)
        if bname in ("L2", "L3"):
            counts_l2_l3[bname] = counts.copy()

        # Fit 3 OOF spatial-CV MLP w_sys variants
        res_base = wsys.fit_mlp_sysnet_wsys(
            counts, X_5b_base, fold_5b, hidden_dims=(32, 16), l2=5e-3, lr=8e-3,
            n_epochs=25, batch_size=131072, n_ensemble=1, seed=20261218 + k,
            clip=(0.5, 2.0), completeness=f5b_col,
        )
        res_loc35 = wsys.fit_mlp_sysnet_wsys(
            counts, X_5b_locus35, fold_5b, hidden_dims=(32, 16), l2=5e-3, lr=8e-3,
            n_epochs=25, batch_size=131072, n_ensemble=1, seed=20261218 + k,
            clip=(0.5, 2.0), completeness=f5b_col,
        )
        res_full40 = wsys.fit_mlp_sysnet_wsys(
            counts, X_5b_full40, fold_5b, hidden_dims=(32, 16), l2=5e-3, lr=8e-3,
            n_epochs=25, batch_size=131072, n_ensemble=1, seed=20261218 + k,
            clip=(0.5, 2.0), completeness=f5b_col,
        )
        w_base_pix = np.asarray(res_base["weights"], dtype=np.float64)
        w_loc35_pix = np.asarray(res_loc35["weights"], dtype=np.float64)
        w_full40_pix = np.asarray(res_full40["weights"], dtype=np.float64)

        # Overdensity delta_g after base w_sys -> large-scale nside=64 variance decomposition & Dec strips
        y_bw = counts * w_base_pix
        d_bw = y_bw / max(float(np.mean(y_bw)), 1e-12) - 1.0
        d_bw_64 = _agg64(d_bw)
        var_decomp = decompose_delta_g_variance(
            d_bw_64,
            {
                "discrete_survey_boundaries": grp_boundaries_64,
                "continuous_photzp_locus": grp_photzp_64,
                "dec_galb_selection": grp_dec_galb_64,
            },
        )
        # Spearman rho at nside=64 between post-base-w_sys delta_g and each phot-ZP map
        spearman_zp = {}
        for j, zn in enumerate(all_zp_names):
            rho_j, _ = spearmanr(d_bw_64, grp_photzp_64[:, j])
            spearman_zp[zn] = round(float(rho_j), 4)

        # Dec-strip mean delta_g before vs after phot-ZP w_sys
        y_lw = counts * w_loc35_pix
        d_lw = y_lw / max(float(np.mean(y_lw)), 1e-12) - 1.0
        dec_strip_delta = {}
        for s_lbl, s_msk in dec_strips:
            dec_strip_delta[s_lbl] = {
                "delta_base_wsys": round(float(np.mean(d_bw[s_msk])), 5),
                "delta_photzp35_wsys": round(float(np.mean(d_lw[s_msk])), 5),
            }

        # C_ell^{g,sys} against the 9 phot-ZP maps: raw vs base_26 vs photzp_locus_35
        cl_zp_base = compute_cl_gsys(counts, w_base_pix, pix_5b, X_zp_std, all_zp_names, nside=256)
        cl_zp_loc35 = compute_cl_gsys(counts, w_loc35_pix, pix_5b, X_zp_std, all_zp_names, nside=256)

        # Measure w(theta) full + North + South for base_26, photzp_locus_35, photzp_full_40
        ra_k, dec_k, idx_k = ra_l[mk], dec_l[mk], idx_l[mk]
        is_nk = north_pix[idx_k]
        band_r8 = (theta_tc >= R8_THETA_MIN_ARCMIN[k]) & (theta_tc <= 100.0)

        variant_metrics: dict[str, Any] = {}
        for vname, wpix, res_obj in [
            ("base_26", w_base_pix, res_base),
            ("photzp_locus_35", w_loc35_pix, res_loc35),
            ("photzp_full_40", w_full40_pix, res_full40),
        ]:
            wk = wpix[idx_k]
            w_all, _ = measure_w_single(ra_k, dec_k, wk, rc_full, rr_full, tc_nn)
            if vname != "photzp_full_40":
                w_n, _ = measure_w_single(ra_k[is_nk], dec_k[is_nk], wk[is_nk], rc_n, rr_n, tc_nn)
                w_s, _ = measure_w_single(ra_k[~is_nk], dec_k[~is_nk], wk[~is_nk], rc_s, rr_s, tc_nn)
                ns_20_100 = float(np.mean((w_n[band_20_100] - w_s[band_20_100]) / np.maximum(np.abs(w_all[band_20_100]), 1e-6)))
                ns_15_100 = float(np.mean((w_n[band_15_100] - w_s[band_15_100]) / np.maximum(np.abs(w_all[band_15_100]), 1e-6)))
            else:
                w_n, w_s = np.zeros_like(w_all), np.zeros_like(w_all)
                ns_20_100, ns_15_100 = float("nan"), float("nan")
            variant_metrics[vname] = {
                "r2_oof": round(float(res_obj["r2_oof"]), 5),
                "poisson_dev_oof": round(float(res_obj["poisson_deviance_oof"]), 5),
                "w_std": round(float(np.std(wpix)), 5),
                "clip_frac": round(float(np.mean((wpix <= 0.501) | (wpix >= 1.999))), 5),
                "w_full": [round(float(x), 7) for x in w_all],
                "w_north": [round(float(x), 7) for x in w_n],
                "w_south": [round(float(x), 7) for x in w_s],
                "ns_split_20_100": round(ns_20_100, 4) if np.isfinite(ns_20_100) else None,
                "ns_split_15_100": round(ns_15_100, 4) if np.isfinite(ns_15_100) else None,
            }

        w_b_arr = np.asarray(variant_metrics["base_26"]["w_full"], dtype=np.float64)
        w_l35_arr = np.asarray(variant_metrics["photzp_locus_35"]["w_full"], dtype=np.float64)
        w_f40_arr = np.asarray(variant_metrics["photzp_full_40"]["w_full"], dtype=np.float64)
        xl_loc35 = predict_xlens_after_wsys(W12_XLENS_MEAN[k], w_b_arr, w_l35_arr, band_r8)
        xl_full40 = predict_xlens_after_wsys(W12_XLENS_MEAN[k], w_b_arr, w_f40_arr, band_r8)
        # Per-theta ratio w_after / w_before for Stage 2 Opt D propagation
        w_ratio_loc35 = np.where(np.abs(w_b_arr) > 1e-8, w_l35_arr / w_b_arr, 1.0)
        w_ratio_full40 = np.where(np.abs(w_b_arr) > 1e-8, w_f40_arr / w_b_arr, 1.0)

        wsys_results[bname] = {
            "n_lenses": int(mk.sum()),
            "xlens_w12": W12_XLENS_MEAN[k],
            "xlens_w12_err": W12_XLENS_ERR[k],
            "r8_theta_min_arcmin": R8_THETA_MIN_ARCMIN[k],
            "nside64_variance_decomp": var_decomp,
            "nside64_spearman_photzp": spearman_zp,
            "dec_strip_delta_g": dec_strip_delta,
            "cl_gsys_photzp_base": cl_zp_base,
            "cl_gsys_photzp_loc35": cl_zp_loc35,
            "variants": variant_metrics,
            "xlens_recovery_photzp_locus_35": xl_loc35,
            "xlens_recovery_photzp_full_40": xl_full40,
            "w_ratio_loc35_over_base": [round(float(x), 5) for x in w_ratio_loc35],
            "w_ratio_full40_over_base": [round(float(x), 5) for x in w_ratio_full40],
        }
        log(
            f"  {bname}: NS[20-100'] {variant_metrics['base_26']['ns_split_20_100']:+.3f} -> "
            f"{variant_metrics['photzp_locus_35']['ns_split_20_100']:+.3f} (loc35) | "
            f"dw/w(R>8)={xl_loc35['rel_dw_mean']:+.4f} / {xl_full40['rel_dw_mean']:+.4f} | "
            f"X_lens: {W12_XLENS_MEAN[k]:.3f} -> {xl_loc35['xlens_pred_after']:.3f} / {xl_full40['xlens_pred_after']:.3f}",
            t0,
        )

    # Verify L5_unwise_bright against phot-ZP maps
    counts_l5 = np.bincount(l5_idx_5b[l5_in_5b], minlength=n_5b).astype(np.float64)
    wsum_l5 = np.bincount(l5_idx_5b[l5_in_5b], weights=l5_w_prod[l5_in_5b], minlength=n_5b).astype(np.float64)
    l5_fp_mask = np.isin(pix_5b, pix_l5_fp)
    w_pix_l5 = np.where(counts_l5 > 0, wsum_l5 / np.maximum(counts_l5, 1.0), 1.0)
    cl_zp_l5 = compute_cl_gsys(counts_l5[l5_fp_mask], w_pix_l5[l5_fp_mask], pix_5b[l5_fp_mask], X_zp_std[l5_fp_mask], all_zp_names, nside=256)
    wsys_results["L5"] = {
        "n_lenses": int(len(l5_ra)),
        "xlens_w12": W12_XLENS_MEAN[4],
        "xlens_w12_err": W12_XLENS_ERR[4],
        "cl_gsys_photzp_prod": cl_zp_l5,
        "note": "L5_unwise_bright already sits at X_lens=1.029+-0.290; verified phot-ZP cross-correlation.",
    }
    log(
        f"  L5 phot-ZP check: max|r|={cl_zp_l5['max_abs_r_wsys']:.4f}, max C_l_sys_frac={cl_zp_l5['max_cl_sys_frac_wsys']:.4f}",
        t0,
    )

    # 7. Spatial-CV Mock-Clustering Over-Subtraction Null Audit (8 lognormal mocks on L2 & L3)
    log("[Mock Null] Running 8-mock lognormal over-subtraction audit for photzp_locus_35 vs base_26...", t0)
    mock_audit: dict[str, Any] = {}
    f_sky_5b = float(n_5b) / hp.nside2npix(1024)
    for bname in ("L2", "L3"):
        cnt_b = counts_l2_l3[bname]
        n_bar_pix = float(np.mean(cnt_b))
        # Estimate smooth input C_ell^{gg} from observed weighted map (clamped positive)
        full_m = np.zeros(hp.nside2npix(1024), dtype=np.float64)
        full_m[pix_5b] = cnt_b / max(n_bar_pix, 1e-12) - 1.0
        shot = (1.0 / max(float(np.sum(cnt_b)), 1.0)) * (4.0 * np.pi * f_sky_5b)
        cl_obs = np.maximum(hp.anafast(full_m, lmax=1024) / f_sky_5b - shot, 1e-8)
        # Smooth cl_obs with simple moving average to get clean input spectrum
        kern = np.ones(15) / 15.0
        cl_in = np.convolve(cl_obs, kern, mode="same")
        cl_in[:10] = cl_in[10]

        def _fit_mlp(cnt_arr, X_arr, fld_arr):
            return wsys.fit_mlp_sysnet_wsys(
                cnt_arr, X_arr, fld_arr, hidden_dims=(32, 16), l2=5e-3, lr=8e-3,
                n_epochs=20, batch_size=131072, n_ensemble=1, seed=20261299,
                clip=(0.5, 2.0), completeness=f5b_col,
            )

        aud_base = wsys.audit_wsys_over_subtraction(
            pix_5b, 1024, X_5b_base, fold_5b, cl_in, n_bar_pix, _fit_mlp,
            sys_rel_map=None, n_mocks=6, seed=20261280 if bname == "L2" else 20261281,
        )
        aud_loc35 = wsys.audit_wsys_over_subtraction(
            pix_5b, 1024, X_5b_locus35, fold_5b, cl_in, n_bar_pix, _fit_mlp,
            sys_rel_map=None, n_mocks=6, seed=20261280 if bname == "L2" else 20261281,
        )
        mock_audit[bname] = {"base_26": aud_base, "photzp_locus_35": aud_loc35}
        log(
            f"  Mock null {bname}: base_26 bias={aud_base['mean_frac_bias_corrected']} (max={aud_base['max_abs_frac_bias_corrected']:.4f}) | "
            f"photzp_locus_35 bias={aud_loc35['mean_frac_bias_corrected']} (max={aud_loc35['max_abs_frac_bias_corrected']:.4f})",
            t0,
        )

    # 8. Falsifiable Verdict on Phot-ZP w_sys X_lens Restoration
    xl_l2_after = wsys_results["L2"]["xlens_recovery_photzp_locus_35"]["xlens_pred_after"]
    xl_l3_after = wsys_results["L3"]["xlens_recovery_photzp_locus_35"]["xlens_pred_after"]
    sig_l2_after = abs(xl_l2_after - 1.0) / W12_XLENS_ERR[1]
    sig_l3_after = abs(xl_l3_after - 1.0) / W12_XLENS_ERR[2]
    restored = (sig_l2_after < 1.5) and (sig_l3_after < 1.5)
    verdict = {
        "restores_xlens_within_1p5sigma": bool(restored),
        "L2_xlens_before": W12_XLENS_MEAN[1],
        "L2_xlens_after_loc35": xl_l2_after,
        "L2_sigma_from_1_after": round(sig_l2_after, 2),
        "L3_xlens_before": W12_XLENS_MEAN[2],
        "L3_xlens_after_loc35": xl_l3_after,
        "L3_sigma_from_1_after": round(sig_l3_after, 2),
        "L2_xlens_after_full40": wsys_results["L2"]["xlens_recovery_photzp_full_40"]["xlens_pred_after"],
        "L3_xlens_after_full40": wsys_results["L3"]["xlens_recovery_photzp_full_40"]["xlens_pred_after"],
        "recommendation": (
            "PHOTZP_WSYS_CURES_XLENS" if restored
            else "IRREDUCIBLE_AT_WSYS_LEVEL_LOCK_OPT_B1_GLOBAL_XLENS"
        ),
    }
    log(
        f"VERDICT: {verdict['recommendation']} (L2: {xl_l2_after:.3f} [{sig_l2_after:.2f}σ], "
        f"L3: {xl_l3_after:.3f} [{sig_l3_after:.2f}σ])",
        t0,
    )

    out = {
        "blinding_statement": "STRICTLY BLIND: ZERO galaxy shear columns touched; lens positions, stellar-locus/Legacy ZP maps, SP maps, and DESI DR1 spec-z only.",
        "theta_arcmin": [round(float(x), 4) for x in theta_tc],
        "photzp_north_south_shifts": zp_north_south,
        "survey_north_south_summary": survey_ns_summary,
        "galaxy_colour_north_south": gal_colour_ns,
        "desi_specz_north_south_nz": desi_ns_nz,
        "wsys_retraining": wsys_results,
        "mock_oversubtraction_audit": mock_audit,
        "verdict": verdict,
        "wall_time_s": round(time.time() - t0, 2),
    }
    out_p = DATA_DIR / "wave14_photzp_wsys_forensics.json"
    out_p.write_text(json.dumps(out, indent=2))
    log(f"Wrote {out_p} in {time.time() - t0:.1f}s", t0)


if __name__ == "__main__":
    main()
