#!/usr/bin/env python3
"""Cross-match UNIONS v2.0.0 (stars, calibrated, comprehensive) against Euclid DR1
0.16" VIS truth across BOTH:
  - DR1 EDF-N Deep (catalogue.mer_catalogue_deep_survey, DR1_R1, ~20 deg2, |b| ~ 30 deg)
  - DR1 Wide North (catalogue.mer_catalogue_wide_survey, DR1_R2, 4 patches spanning |b| = 26-60 deg)

Computes:
  1. Euclid DR1 truth sanity (Gaia match fraction, VIS FWHM, pure VIS concentration c_vis).
  2. UNIONS v2.0.0 PSF star purity, galaxy leakage, completeness, PSF residuals (dT/T, rms de),
     and close-pair/binary contamination vs seeing, magnitude, and Galactic latitude |b|.
  3. UNIONS v2.0.0 calibrated WL galaxy faint-star contamination (unweighted, w_des-weighted,
     strict plp>=0.95, and pure VIS concentration c_vis>0.95) and implied shear dilution dm=-f_star
     by tomographic bin (1-4, 0), Galactic latitude |b|, seeing, MAG_AUTO, SIZE_RATIO, and SNR.
  4. Sub-arcsecond blending & close-pair rates (2nd DR1 VIS<25 source within 1.0"/1.5", gal+gal
     vs gal+star, DR1 blended_prob & deblended_flag) in calibrated WL galaxies and PSF stars.
  5. Direct paired object-by-object Q1 vs DR1 confusion matrix & delta metrics in EDF-N.
  6. UNIONS comprehensive (18-23 mag) true star/galaxy mix across magnitude and |b|.
"""
import glob
import json
import os
import time
from pathlib import Path

import healpy as hp
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.coordinates import SkyCoord
from scipy.spatial import cKDTree

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
BASE_DIR = Path("/project/6001537/cmurray/euclid_dr1_sg_validation")
CHUNK_DIR = BASE_DIR / "data" / "chunks"
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "results"
Q1_RESULTS_DIR = Path("/project/6001537/cmurray/sharp_seeing_sg_sep/results")

MATCH_ARCSEC = 0.5

FIELDS = [
    ("dr1_edfn_deep", ["dr1_edfn_deep_0", "dr1_edfn_deep_1", "dr1_edfn_deep_2", "dr1_edfn_deep_3"]),
    ("dr1_wide_b28", ["dr1_wide_b28_0"]),
    ("dr1_wide_b41", ["dr1_wide_b41_0", "dr1_wide_b41_1"]),
    ("dr1_wide_b47", ["dr1_wide_b47_0", "dr1_wide_b47_1"]),
    ("dr1_wide_b57", ["dr1_wide_b57_0", "dr1_wide_b57_1"]),
]


def radec_to_xyz(ra_deg, dec_deg):
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


def classify_euclid(df):
    """Return integer truth class for Euclid DR1 VIS detections:
      1 = true point source (star)
      0 = true extended source (galaxy)
      2 = ambiguous / flagged
    Identical definition to Q1 validation for 1-to-1 comparability.
    """
    plp = pd.to_numeric(df["point_like_prob"], errors="coerce").to_numpy(dtype=np.float32)
    extp = pd.to_numeric(df["extended_prob"], errors="coerce").to_numpy(dtype=np.float32)
    plf = pd.to_numeric(df["point_like_flag"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    extf = pd.to_numeric(df["extended_flag"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    spur = pd.to_numeric(df["spurious_flag"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)

    cls = np.full(len(df), 2, dtype=np.int8)
    is_star = (spur == 0) & ((plf == 1) | (plp >= 0.8))
    is_gal = (spur == 0) & (~is_star) & ((extf == 1) | (plp <= 0.2) | (extp >= 0.8))
    cls[is_gal] = 0
    cls[is_star] = 1
    return cls


def load_or_merge_field(field_name, chunk_names):
    out_path = DATA_DIR / f"{field_name}.parquet"
    if out_path.exists() and out_path.stat().st_size > 10000:
        return pd.read_parquet(out_path)
    dfs = []
    for cn in chunk_names:
        p = CHUNK_DIR / f"{cn}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"Missing chunk {p}")
        dfs.append(pd.read_parquet(p))
    df = pd.concat(dfs, ignore_index=True)
    if df["object_id"].nunique() != len(df):
        df = df.drop_duplicates(subset=["object_id"]).reset_index(drop=True)
    df.to_parquet(out_path, index=False)
    print(f"[{field_name}] merged {len(df):,} unique DR1 rows -> {out_path}", flush=True)
    return df


def load_unions_for_pixels(cat_name, columns, euc_pix5, ra_bounds, dec_bounds):
    dfs = []
    for p in euc_pix5:
        f = f"{V2_BASE}/{cat_name}/dataset/Norder=5/Dir={(p // 10000) * 10000}/Npix={p}.parquet"
        if not os.path.exists(f):
            continue
        df = pq.read_table(f, columns=columns).to_pandas()
        ra_col = "RA" if "RA" in df.columns else "XWIN_WORLD"
        dec_col = "DEC" if "DEC" in df.columns else ("Dec" if "Dec" in df.columns else "YWIN_WORLD")
        m = (
            (df[ra_col] >= ra_bounds[0])
            & (df[ra_col] <= ra_bounds[1])
            & (df[dec_col] >= dec_bounds[0])
            & (df[dec_col] <= dec_bounds[1])
        )
        if m.any():
            dfs.append(df.loc[m])
    if not dfs:
        return pd.DataFrame(columns=columns)
    return pd.concat(dfs, ignore_index=True)


def match_k2(tree, ra_deg, dec_deg, max_arcsec=MATCH_ARCSEC):
    """Query k=2 nearest DR1 sources to get both primary match (<0.5") and 2nd-neighbor distance."""
    xyz = radec_to_xyz(ra_deg, dec_deg)
    max_chord_2 = 2.0 * np.sin(np.radians(2.0 / 3600.0) / 2.0)
    dist, idx = tree.query(xyz, k=2, distance_upper_bound=max_chord_2, workers=-1)
    d1 = dist[:, 0]
    i1 = idx[:, 0]
    d2 = dist[:, 1]
    i2 = idx[:, 1]
    sep1 = np.where(np.isfinite(d1) & (i1 < tree.n), 2.0 * np.degrees(np.arcsin(np.clip(d1 / 2.0, 0, 1))) * 3600.0, np.nan)
    sep2 = np.where(np.isfinite(d2) & (i2 < tree.n), 2.0 * np.degrees(np.arcsin(np.clip(d2 / 2.0, 0, 1))) * 3600.0, np.nan)
    matched = np.isfinite(sep1) & (sep1 <= max_arcsec)
    return matched, i1, sep1, i2, sep2


def summarize_stars(df_sub):
    n = len(df_sub)
    if n == 0:
        return {"n": 0}
    is_s = df_sub["euc_cls"] == 1
    is_g = df_sub["euc_cls"] == 0
    is_a = df_sub["euc_cls"] == 2
    is_cvis_s = np.isfinite(df_sub["euc_cvis"]) & (df_sub["euc_cvis"] > 0.95)
    is_blend = (df_sub["euc_sep2"] < 1.5) | (df_sub["euc_binary"] == 1) | (df_sub["euc_blended_prob"] >= 0.5)
    clean_res = df_sub[(df_sub["dT_T"].abs() < 0.3) & (df_sub["de_abs"] < 0.08)]
    s_res = clean_res[clean_res["euc_cls"] == 1]
    g_res = clean_res[clean_res["euc_cls"] == 0]
    b_res = clean_res[(clean_res["euc_cls"] == 1) & ((clean_res["euc_sep2"] < 1.5) | (clean_res["euc_binary"] == 1))]
    iso_res = clean_res[(clean_res["euc_cls"] == 1) & (~((clean_res["euc_sep2"] < 1.5) | (clean_res["euc_binary"] == 1)))]
    return {
        "n": int(n),
        "n_star": int(is_s.sum()),
        "n_gal": int(is_g.sum()),
        "n_ambig": int(is_a.sum()),
        "purity": float(is_s.mean()),
        "purity_cvis95": float(is_cvis_s.mean()),
        "gal_leakage": float(is_g.mean()),
        "ambig_frac": float(is_a.mean()),
        "blend_or_closepair_1p5_frac": float(is_blend.mean()),
        "closepair_1p0_frac": float((df_sub["euc_sep2"] < 1.0).mean()),
        "closepair_1p5_frac": float((df_sub["euc_sep2"] < 1.5).mean()),
        "med_dT_T_all": float(clean_res["dT_T"].median()) if len(clean_res) else np.nan,
        "med_dT_T_star": float(s_res["dT_T"].median()) if len(s_res) else np.nan,
        "med_dT_T_star_iso": float(iso_res["dT_T"].median()) if len(iso_res) else np.nan,
        "med_dT_T_star_blend": float(b_res["dT_T"].median()) if len(b_res) else np.nan,
        "med_dT_T_gal": float(g_res["dT_T"].median()) if len(g_res) else np.nan,
        "rms_de_star": float(np.sqrt(0.5 * (s_res["de1"] ** 2 + s_res["de2"] ** 2).mean())) if len(s_res) else np.nan,
        "rms_de_star_iso": float(np.sqrt(0.5 * (iso_res["de1"] ** 2 + iso_res["de2"] ** 2).mean())) if len(iso_res) else np.nan,
        "rms_de_star_blend": float(np.sqrt(0.5 * (b_res["de1"] ** 2 + b_res["de2"] ** 2).mean())) if len(b_res) else np.nan,
        "rms_de_gal": float(np.sqrt(0.5 * (g_res["de1"] ** 2 + g_res["de2"] ** 2).mean())) if len(g_res) else np.nan,
    }


def summarize_gal(df_sub):
    n = len(df_sub)
    if n == 0:
        return {"n": 0}
    w = df_sub["w_des"].to_numpy(dtype=np.float64)
    wsum = float(w.sum())
    is_s = (df_sub["euc_cls"] == 1).to_numpy()
    is_g = (df_sub["euc_cls"] == 0).to_numpy()
    is_a = (df_sub["euc_cls"] == 2).to_numpy()
    is_s95 = is_s & (df_sub["euc_plp"].to_numpy() >= 0.95)
    cvis = df_sub["euc_cvis"].to_numpy()
    is_cvis_s = np.isfinite(cvis) & (cvis > 0.95)

    sep2 = df_sub["euc_sep2"].to_numpy()
    cls2 = df_sub["euc_cls2"].to_numpy()
    has_nb_1p0 = np.isfinite(sep2) & (sep2 < 1.0)
    has_nb_1p5 = np.isfinite(sep2) & (sep2 < 1.5)
    gg_1p5 = is_g & has_nb_1p5 & (cls2 == 0)
    gs_1p5 = (is_g & has_nb_1p5 & (cls2 == 1)) | (is_s & has_nb_1p5 & (cls2 == 0))
    mer_blend = (df_sub["euc_blended_prob"].to_numpy() >= 0.5)
    mer_debl = (df_sub["euc_deblended"].to_numpy() == 1)

    return {
        "n": int(n),
        "w_sum": wsum,
        "n_star": int(is_s.sum()),
        "f_star_unw": float(is_s.mean()),
        "f_star_w": float(w[is_s].sum() / wsum) if wsum > 0 else np.nan,
        "f_star95_w": float(w[is_s95].sum() / wsum) if wsum > 0 else np.nan,
        "f_star_cvis95_w": float(w[is_cvis_s].sum() / wsum) if wsum > 0 else np.nan,
        "f_gal_w": float(w[is_g].sum() / wsum) if wsum > 0 else np.nan,
        "f_ambig_w": float(w[is_a].sum() / wsum) if wsum > 0 else np.nan,
        "dm_dilution": float(-w[is_s].sum() / wsum) if wsum > 0 else np.nan,
        "f_multi_1p0_w": float(w[has_nb_1p0].sum() / wsum) if wsum > 0 else np.nan,
        "f_multi_1p5_w": float(w[has_nb_1p5].sum() / wsum) if wsum > 0 else np.nan,
        "f_gg_blend_1p5_w": float(w[gg_1p5].sum() / wsum) if wsum > 0 else np.nan,
        "f_gs_blend_1p5_w": float(w[gs_1p5].sum() / wsum) if wsum > 0 else np.nan,
        "f_mer_blended_prob50_w": float(w[mer_blend].sum() / wsum) if wsum > 0 else np.nan,
        "f_mer_deblended_w": float(w[mer_debl].sum() / wsum) if wsum > 0 else np.nan,
    }


def analyze_field(field_name, chunk_names):
    t0 = time.time()
    euc = load_or_merge_field(field_name, chunk_names)
    flux_tot = pd.to_numeric(euc["flux_detection_total"], errors="coerce").to_numpy(dtype=np.float64)
    euc["vis_mag"] = (23.9 - 2.5 * np.log10(np.clip(np.where(np.isfinite(flux_tot), flux_tot, 1e-6), 1e-6, None))).astype(np.float32)
    f_psf = pd.to_numeric(euc["flux_vis_psf"], errors="coerce").to_numpy(dtype=np.float64)
    f_2f = pd.to_numeric(euc["flux_vis_2fwhm_aper"], errors="coerce").to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        c_vis = np.where((f_psf > 0) & (f_2f > 0), f_psf / f_2f, np.nan).astype(np.float32)
    euc["c_vis"] = c_vis
    euc["gaia_id"] = pd.to_numeric(euc["gaia_id"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
    euc["truth_cls"] = classify_euclid(euc)
    euc["blended_prob"] = pd.to_numeric(euc["blended_prob"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    euc["deblended_flag"] = pd.to_numeric(euc["deblended_flag"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
    euc["binary_flag"] = pd.to_numeric(euc["binary_flag"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)

    ra_e = euc["right_ascension"].to_numpy(dtype=np.float64)
    dec_e = euc["declination"].to_numpy(dtype=np.float64)
    ra_bounds = (float(ra_e.min()), float(ra_e.max()))
    dec_bounds = (float(dec_e.min()), float(dec_e.max()))

    # Interior HEALPix coverage mask (nside=256)
    nside_cov = 256
    euc_hpix = hp.ang2pix(nside_cov, ra_e, dec_e, lonlat=True)
    pix_counts = np.bincount(euc_hpix, minlength=hp.nside2npix(nside_cov))
    euc_cov_mask = pix_counts >= 50
    area_deg2 = float(euc_cov_mask.sum() * hp.nside2pixarea(nside_cov, degrees=True))

    # Exact Norder=5 UNIONS pixels overlapping this field
    euc_pix5 = np.unique(hp.ang2pix(32, ra_e, dec_e, nest=True, lonlat=True))
    # Median Galactic |b| of Euclid interior footprint
    cov_pix = np.flatnonzero(euc_cov_mask)
    c_ra, c_dec = hp.pix2ang(nside_cov, cov_pix, lonlat=True)
    c_b = np.abs(SkyCoord(c_ra, c_dec, unit="deg").galactic.b.deg)
    abs_b_med = float(np.median(c_b))
    abs_b_range = [float(c_b.min()), float(c_b.max())]

    # Euclid DR1 truth sanity
    has_gaia = euc["gaia_id"] > 0
    is_s_euc = euc["truth_cls"] == 1
    is_g_euc = euc["truth_cls"] == 0
    sanity = {
        "n_total": int(len(euc)),
        "n_star": int(is_s_euc.sum()),
        "n_gal": int(is_g_euc.sum()),
        "n_ambig": int((euc["truth_cls"] == 2).sum()),
        "releases": sorted(euc["data_set_release"].dropna().unique().tolist()),
        "footprint_deg2": area_deg2,
        "abs_b_med_deg": abs_b_med,
        "abs_b_range_deg": abs_b_range,
        "gaia_matched_star_frac": float((euc.loc[has_gaia, "truth_cls"] == 1).mean()) if has_gaia.any() else np.nan,
        "median_fwhm_star_arcsec": float(euc.loc[is_s_euc, "fwhm"].median()),
        "median_fwhm_gal_arcsec": float(euc.loc[is_g_euc, "fwhm"].median()),
        "median_cvis_star": float(np.nanmedian(euc.loc[is_s_euc, "c_vis"])),
        "median_cvis_gal": float(np.nanmedian(euc.loc[is_g_euc, "c_vis"])),
    }
    print(
        f"[{field_name}] {len(euc):,} DR1 objects ({area_deg2:.1f} deg2, |b|={abs_b_med:.1f} deg), "
        f"Gaia star={sanity['gaia_matched_star_frac']:.4f}, c_vis star={sanity['median_cvis_star']:.3f} vs gal={sanity['median_cvis_gal']:.3f}",
        flush=True,
    )

    euc_tree = cKDTree(radec_to_xyz(ra_e, dec_e))
    euc_cls_arr = euc["truth_cls"].to_numpy()
    euc_plp_arr = euc["point_like_prob"].to_numpy()
    euc_fwhm_arr = euc["fwhm"].to_numpy()
    euc_vis_arr = euc["vis_mag"].to_numpy()
    euc_cvis_arr = euc["c_vis"].to_numpy()
    euc_gaia_arr = (euc["gaia_id"].to_numpy() > 0)
    euc_blp_arr = euc["blended_prob"].to_numpy()
    euc_debl_arr = euc["deblended_flag"].to_numpy()
    euc_bin_arr = euc["binary_flag"].to_numpy()

    def attach_euc(df, ra_col, dec_col):
        matched, i1, sep1, i2, sep2 = match_k2(euc_tree, df[ra_col].to_numpy(), df[dec_col].to_numpy())
        n_e = len(euc)
        i1s = np.minimum(i1, n_e - 1)
        i2s = np.minimum(i2, n_e - 1)
        df["euc_matched"] = matched
        df["euc_sep"] = sep1.astype(np.float32)
        df["euc_sep2"] = np.where(matched, sep2, np.nan).astype(np.float32)
        df["euc_cls"] = np.where(matched, euc_cls_arr[i1s], -1).astype(np.int8)
        df["euc_cls2"] = np.where(matched & np.isfinite(sep2), euc_cls_arr[i2s], -1).astype(np.int8)
        df["euc_plp"] = np.where(matched, euc_plp_arr[i1s], np.nan).astype(np.float32)
        df["euc_fwhm"] = np.where(matched, euc_fwhm_arr[i1s], np.nan).astype(np.float32)
        df["euc_vis_mag"] = np.where(matched, euc_vis_arr[i1s], np.nan).astype(np.float32)
        df["euc_cvis"] = np.where(matched, euc_cvis_arr[i1s], np.nan).astype(np.float32)
        df["euc_gaia"] = np.where(matched, euc_gaia_arr[i1s], False)
        df["euc_blended_prob"] = np.where(matched, euc_blp_arr[i1s], np.nan).astype(np.float32)
        df["euc_deblended"] = np.where(matched, euc_debl_arr[i1s], 0).astype(np.int8)
        df["euc_binary"] = np.where(matched, euc_bin_arr[i1s], 0).astype(np.int8)
        df["abs_b"] = np.abs(SkyCoord(df[ra_col].to_numpy(), df[dec_col].to_numpy(), unit="deg").galactic.b.deg).astype(np.float32)
        df["field"] = field_name
        return df

    # --- PART 1: UNIONS v2.0.0 STARS ---
    star_cols = [
        "RA", "DEC", "EXPOSURE", "CCD_NB", "MAG", "SNR",
        "HSM_T_PSF", "HSM_T_STAR", "HSM_G1_PSF", "HSM_G2_PSF",
        "HSM_G1_STAR", "HSM_G2_STAR", "HSM_FLAG_PSF", "HSM_FLAG_STAR",
    ]
    stars = load_unions_for_pixels("stars", star_cols, euc_pix5, ra_bounds, dec_bounds)
    s_hpix = hp.ang2pix(nside_cov, stars["RA"].to_numpy(), stars["DEC"].to_numpy(), lonlat=True)
    stars = stars.loc[euc_cov_mask[s_hpix]].reset_index(drop=True)
    stars = attach_euc(stars, "RA", "DEC")
    stars["seeing"] = (2.355 * np.sqrt(np.clip(stars["HSM_T_PSF"], 0, None) / 2.0)).astype(np.float32)
    stars["dT_T"] = ((stars["HSM_T_STAR"] - stars["HSM_T_PSF"]) / stars["HSM_T_PSF"]).astype(np.float32)
    stars["de1"] = (stars["HSM_G1_STAR"] - stars["HSM_G1_PSF"]).astype(np.float32)
    stars["de2"] = (stars["HSM_G2_STAR"] - stars["HSM_G2_PSF"]).astype(np.float32)
    stars["de_abs"] = np.hypot(stars["de1"], stars["de2"]).astype(np.float32)

    ms = stars[stars["euc_matched"] & (stars["HSM_FLAG_PSF"] == 0) & (stars["HSM_FLAG_STAR"] == 0)].copy()

    # Completeness of UNIONS PSF stars vs DR1 true stars
    euc_s_bright = euc[euc_cov_mask[euc_hpix] & (euc["truth_cls"] == 1) & (euc["vis_mag"] >= 18.0) & (euc["vis_mag"] < 22.5)]
    if len(stars) > 0 and len(euc_s_bright) > 0:
        u_star_tree = cKDTree(radec_to_xyz(stars["RA"].to_numpy(), stars["DEC"].to_numpy()))
        max_chord = 2.0 * np.sin(np.radians(MATCH_ARCSEC / 3600.0) / 2.0)
        d_u, i_u = u_star_tree.query(
            radec_to_xyz(euc_s_bright["right_ascension"].to_numpy(), euc_s_bright["declination"].to_numpy()),
            k=1, distance_upper_bound=max_chord, workers=-1,
        )
        in_u = np.isfinite(d_u) & (i_u < u_star_tree.n)
        comp_vis = {}
        vm = euc_s_bright["vis_mag"].to_numpy()
        for a, b in [(18.0, 19.5), (19.5, 20.5), (20.5, 21.25), (21.25, 22.0), (22.0, 22.5)]:
            m = (vm >= a) & (vm < b)
            comp_vis[f"{a:.2f}-{b:.2f}"] = {
                "n_euclid_stars": int(m.sum()),
                "in_unions_star_cat_frac": float(in_u[m].mean()) if m.any() else np.nan,
            }
    else:
        comp_vis = {}

    # --- PART 2: UNIONS v2.0.0 CALIBRATED GALAXIES ---
    cal_cols = ["RA", "Dec", "w_des", "SIZE_RATIO", "SNR", "N_EPOCH", "TOM_BIN_ID", "TILE_ID", "NUMBER"]
    cal = load_unions_for_pixels("calibrated", cal_cols, euc_pix5, ra_bounds, dec_bounds)
    c_hpix = hp.ang2pix(nside_cov, cal["RA"].to_numpy(), cal["Dec"].to_numpy(), lonlat=True)
    cal = cal.loc[euc_cov_mask[c_hpix]].reset_index(drop=True)

    comp_cols = ["XWIN_WORLD", "YWIN_WORLD", "TILE_ID", "NUMBER", "MAG_AUTO", "NGMIX_T_PSF_RECONV_NOSHEAR", "FLAGS"]
    comp = load_unions_for_pixels("comprehensive", comp_cols, euc_pix5, ra_bounds, dec_bounds)
    comp_join = comp[["TILE_ID", "NUMBER", "MAG_AUTO", "NGMIX_T_PSF_RECONV_NOSHEAR"]].drop_duplicates(
        subset=["TILE_ID", "NUMBER"]
    )
    cal = cal.merge(comp_join, on=["TILE_ID", "NUMBER"], how="left")
    cal["seeing"] = (2.355 * np.sqrt(np.clip(cal["NGMIX_T_PSF_RECONV_NOSHEAR"], 0, None) / 2.0)).astype(np.float32)
    cal = attach_euc(cal, "RA", "Dec")
    mc = cal[cal["euc_matched"]].copy()

    # --- PART 3: COMPREHENSIVE 18-23 MAG MIX ---
    comp_hpix = hp.ang2pix(nside_cov, comp["XWIN_WORLD"].to_numpy(), comp["YWIN_WORLD"].to_numpy(), lonlat=True)
    comp_in = comp.loc[
        euc_cov_mask[comp_hpix] & (comp["MAG_AUTO"] >= 18.0) & (comp["MAG_AUTO"] < 23.0) & (comp["FLAGS"] <= 2)
    ].reset_index(drop=True)
    cm, cidx, _, _, _ = match_k2(euc_tree, comp_in["XWIN_WORLD"].to_numpy(), comp_in["YWIN_WORLD"].to_numpy())
    comp_in["euc_matched"] = cm
    comp_in["euc_cls"] = np.where(cm, euc_cls_arr[np.minimum(cidx, len(euc) - 1)], -1)
    comp_mix = {}
    for a, b in [(18.0, 19.5), (19.5, 20.5), (20.5, 21.25), (21.25, 22.0), (22.0, 22.5), (22.5, 23.0)]:
        sub = comp_in[comp_in["euc_matched"] & (comp_in["MAG_AUTO"] >= a) & (comp_in["MAG_AUTO"] < b)]
        comp_mix[f"{a:.2f}-{b:.2f}"] = {
            "n": int(len(sub)),
            "true_star_frac": float((sub["euc_cls"] == 1).mean()) if len(sub) else np.nan,
            "true_gal_frac": float((sub["euc_cls"] == 0).mean()) if len(sub) else np.nan,
        }

    # Save EDF-N matched parquets for Q1-vs-DR1 paired diff & plotting
    if field_name == "dr1_edfn_deep":
        stars.to_parquet(OUT_DIR / "dr1_edfn_stars_x_euclid.parquet", index=False)
        cal.to_parquet(OUT_DIR / "dr1_edfn_calibrated_x_euclid.parquet", index=False)

    field_summary = {
        "euclid_sanity": sanity,
        "stars_match_rate": float(stars["euc_matched"].mean()) if len(stars) else np.nan,
        "cal_match_rate": float(cal["euc_matched"].mean()) if len(cal) else np.nan,
        "psf_stars": {
            "overall": summarize_stars(ms),
            "by_mag": {
                f"{a:.2f}-{b:.2f}": summarize_stars(ms[(ms["MAG"] >= a) & (ms["MAG"] < b)])
                for a, b in [(18.0, 19.5), (19.5, 20.5), (20.5, 21.25), (21.25, 22.0)]
            },
            "by_seeing": {
                f"{a:.2f}-{b:.2f}": summarize_stars(ms[(ms["seeing"] >= a) & (ms["seeing"] < b)])
                for a, b in [(0.0, 0.55), (0.55, 0.70), (0.70, 0.85), (0.85, 2.0)]
            },
            "completeness_by_vis_mag": comp_vis,
        },
        "calibrated_galaxies": {
            "overall": summarize_gal(mc),
            "tomo_1_4": summarize_gal(mc[mc["TOM_BIN_ID"] > 0]),
            "by_tomo_bin": {str(b): summarize_gal(mc[mc["TOM_BIN_ID"] == b]) for b in [0, 1, 2, 3, 4]},
            "by_mag": {
                f"{a}-{b}": summarize_gal(mc[(mc["MAG_AUTO"] >= a) & (mc["MAG_AUTO"] < b)])
                for a, b in [(18, 20), (20, 21), (21, 22), (22, 23), (23, 24), (24, 25)]
            },
            "by_size_ratio": {
                f"{a:.2f}-{b:.2f}": summarize_gal(mc[(mc["SIZE_RATIO"] >= a) & (mc["SIZE_RATIO"] < b)])
                for a, b in [(0.707, 0.9), (0.9, 1.2), (1.2, 1.8), (1.8, 3.0), (3.0, 9.0)]
            },
            "by_snr": {
                f"{a}-{b}": summarize_gal(mc[(mc["SNR"] >= a) & (mc["SNR"] < b)])
                for a, b in [(10, 15), (15, 25), (25, 50), (50, 100), (100, 500)]
            },
            "by_seeing": {
                f"{a:.2f}-{b:.2f}": summarize_gal(mc[(mc["seeing"] >= a) & (mc["seeing"] < b)])
                for a, b in [(0.0, 0.55), (0.55, 0.70), (0.70, 0.85), (0.85, 2.0)]
            },
        },
        "comprehensive_mix": comp_mix,
    }
    p_s = field_summary['psf_stars']['overall'].get('purity', np.nan)
    f_all = field_summary['calibrated_galaxies']['overall'].get('f_star_w', np.nan)
    f_t14 = field_summary['calibrated_galaxies']['tomo_1_4'].get('f_star_w', np.nan)
    f_b4 = field_summary['calibrated_galaxies']['by_tomo_bin']['4'].get('f_star_w', np.nan)
    f_m15 = field_summary['calibrated_galaxies']['overall'].get('f_multi_1p5_w', np.nan)
    print(
        f"[{field_name}] done in {time.time()-t0:.1f}s | stars n={len(ms):,} purity={100*p_s:.2f}% | "
        f"cal n={len(mc):,} (tomo={int((mc['TOM_BIN_ID']>0).sum()):,}) all f_star(w)={100*f_all:.3f}% "
        f"tomo1-4={100*f_t14:.3f}% Bin4={100*f_b4:.3f}% multi<1.5\"={100*f_m15:.2f}%",
        flush=True,
    )
    return field_summary, ms, mc


def paired_q1_vs_dr1_edfn(dr1_stars_ms, dr1_cal_mc):
    """Exact object-by-object paired comparison of Euclid Q1 vs Euclid DR1 on EDF-N."""
    q1_stars = pd.read_parquet(Q1_RESULTS_DIR / "edfn_stars_x_euclid.parquet")
    q1_cal = pd.read_parquet(Q1_RESULTS_DIR / "edfn_calibrated_x_euclid.parquet")

    # 1. Stars paired on (EXPOSURE, CCD_NB, rounded RA/DEC)
    q1_s = q1_stars[q1_stars["euc_matched"] & (q1_stars["HSM_FLAG_PSF"] == 0) & (q1_stars["HSM_FLAG_STAR"] == 0)].copy()
    q1_s["ra_k"] = np.round(q1_s["RA"].to_numpy() * 1e5).astype(np.int64)
    q1_s["dec_k"] = np.round(q1_s["DEC"].to_numpy() * 1e5).astype(np.int64)
    d1_s = dr1_stars_ms.copy()
    d1_s["ra_k"] = np.round(d1_s["RA"].to_numpy() * 1e5).astype(np.int64)
    d1_s["dec_k"] = np.round(d1_s["DEC"].to_numpy() * 1e5).astype(np.int64)
    ps = q1_s[["EXPOSURE", "CCD_NB", "ra_k", "dec_k", "euc_cls", "euc_plp"]].merge(
        d1_s[["EXPOSURE", "CCD_NB", "ra_k", "dec_k", "euc_cls", "euc_plp"]],
        on=["EXPOSURE", "CCD_NB", "ra_k", "dec_k"],
        suffixes=("_q1", "_dr1"),
    )
    cm_stars = {}
    for c_q1 in (0, 1, 2):
        for c_d1 in (0, 1, 2):
            cm_stars[f"q1_{c_q1}_dr1_{c_d1}"] = int(((ps["euc_cls_q1"] == c_q1) & (ps["euc_cls_dr1"] == c_d1)).sum())

    # 2. Calibrated galaxies paired on (TILE_ID, NUMBER)
    q1_c = q1_cal[q1_cal["euc_matched"]][["TILE_ID", "NUMBER", "TOM_BIN_ID", "w_des", "euc_cls", "euc_plp"]].drop_duplicates(
        subset=["TILE_ID", "NUMBER"]
    )
    d1_c = dr1_cal_mc[["TILE_ID", "NUMBER", "euc_cls", "euc_plp", "euc_cvis"]].drop_duplicates(
        subset=["TILE_ID", "NUMBER"]
    )
    pc = q1_c.merge(d1_c, on=["TILE_ID", "NUMBER"], suffixes=("_q1", "_dr1"))
    cm_cal = {}
    for c_q1 in (0, 1, 2):
        for c_d1 in (0, 1, 2):
            cm_cal[f"q1_{c_q1}_dr1_{c_d1}"] = int(((pc["euc_cls_q1"] == c_q1) & (pc["euc_cls_dr1"] == c_d1)).sum())

    by_bin_paired = {}
    for label, sub in [
        ("all", pc),
        ("tomo_1_4", pc[pc["TOM_BIN_ID"] > 0]),
        ("1", pc[pc["TOM_BIN_ID"] == 1]),
        ("2", pc[pc["TOM_BIN_ID"] == 2]),
        ("3", pc[pc["TOM_BIN_ID"] == 3]),
        ("4", pc[pc["TOM_BIN_ID"] == 4]),
        ("0", pc[pc["TOM_BIN_ID"] == 0]),
    ]:
        w = sub["w_des"].to_numpy(dtype=np.float64)
        ws = float(w.sum())
        fq1 = float(w[sub["euc_cls_q1"] == 1].sum() / ws) if ws > 0 else np.nan
        fd1 = float(w[sub["euc_cls_dr1"] == 1].sum() / ws) if ws > 0 else np.nan
        by_bin_paired[label] = {
            "n_paired": int(len(sub)),
            "f_star_w_q1": fq1,
            "f_star_w_dr1": fd1,
            "delta_dr1_minus_q1": float(fd1 - fq1),
        }

    return {
        "n_paired_stars": int(len(ps)),
        "stars_purity_q1": float((ps["euc_cls_q1"] == 1).mean()),
        "stars_purity_dr1": float((ps["euc_cls_dr1"] == 1).mean()),
        "stars_delta_purity": float((ps["euc_cls_dr1"] == 1).mean() - (ps["euc_cls_q1"] == 1).mean()),
        "stars_confusion_matrix": cm_stars,
        "n_paired_cal": int(len(pc)),
        "cal_confusion_matrix": cm_cal,
        "cal_by_tomo_paired": by_bin_paired,
    }


def compute_unions_abs_b_distribution():
    """Measure the exact w_des-weighted Galactic latitude |b| distribution of UNIONS v2.0.0
    calibrated galaxies across all Norder=5 tiles (using pixel centres for speed)."""
    v2_files = sorted(glob.glob(f"{V2_BASE}/calibrated/dataset/Norder=5/Dir=*/Npix=*.parquet"))
    rows = []
    for f in v2_files:
        pix = int(os.path.basename(f).split("=")[1].split(".")[0])
        t = pq.read_table(f, columns=["w_des", "TOM_BIN_ID"])
        w = t["w_des"].to_numpy()
        tb = t["TOM_BIN_ID"].to_numpy()
        m = tb > 0
        if m.any():
            ra, dec = hp.pix2ang(32, pix, nest=True, lonlat=True)
            rows.append((ra, dec, float(w[m].sum()), int(m.sum())))
    ra = np.array([r[0] for r in rows])
    dec = np.array([r[1] for r in rows])
    wsum = np.array([r[2] for r in rows])
    abs_b = np.abs(SkyCoord(ra, dec, unit="deg").galactic.b.deg)
    csc_b = 1.0 / np.sin(np.radians(abs_b))
    # Weighted percentiles and mean csc|b|
    order = np.argsort(abs_b)
    cdf = np.cumsum(wsum[order]) / wsum.sum()
    return {
        "n_tiles": len(rows),
        "mean_abs_b_deg": float(np.sum(wsum * abs_b) / wsum.sum()),
        "median_abs_b_deg": float(np.interp(0.5, cdf, abs_b[order])),
        "p10_abs_b_deg": float(np.interp(0.1, cdf, abs_b[order])),
        "p90_abs_b_deg": float(np.interp(0.9, cdf, abs_b[order])),
        "mean_csc_abs_b": float(np.sum(wsum * csc_b) / wsum.sum()),
        "edfn_csc_abs_b_30deg": float(1.0 / np.sin(np.radians(30.0))),
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"fields": {}}
    wide_stars_list = []
    wide_cal_list = []
    edfn_ms = None
    edfn_mc = None

    for fname, cnames in FIELDS:
        fsum, ms, mc = analyze_field(fname, cnames)
        summary["fields"][fname] = fsum
        if fname == "dr1_edfn_deep":
            edfn_ms = ms
            edfn_mc = mc
        else:
            wide_stars_list.append(ms)
            wide_cal_list.append(mc)

    # Combined DR1 Wide North (all 4 |b| patches)
    wide_ms = pd.concat(wide_stars_list, ignore_index=True)
    wide_mc = pd.concat(wide_cal_list, ignore_index=True)
    b_bins = [(20.0, 32.0), (32.0, 44.0), (44.0, 52.0), (52.0, 70.0)]
    see_bins = [(0.0, 0.55), (0.55, 0.70), (0.70, 0.85), (0.85, 2.0)]
    mag_bins = [(18.0, 19.5), (19.5, 20.5), (20.5, 21.25), (21.25, 22.0)]

    summary["dr1_wide_north_combined"] = {
        "n_stars": int(len(wide_ms)),
        "n_cal": int(len(wide_mc)),
        "psf_stars": {
            "overall": summarize_stars(wide_ms),
            "by_abs_b": {f"{a:.0f}-{b:.0f}": summarize_stars(wide_ms[(wide_ms["abs_b"] >= a) & (wide_ms["abs_b"] < b)]) for a, b in b_bins},
            "by_seeing": {f"{a:.2f}-{b:.2f}": summarize_stars(wide_ms[(wide_ms["seeing"] >= a) & (wide_ms["seeing"] < b)]) for a, b in see_bins},
            "by_mag": {f"{a:.2f}-{b:.2f}": summarize_stars(wide_ms[(wide_ms["MAG"] >= a) & (wide_ms["MAG"] < b)]) for a, b in mag_bins},
        },
        "calibrated_galaxies": {
            "overall": summarize_gal(wide_mc),
            "tomo_1_4": summarize_gal(wide_mc[wide_mc["TOM_BIN_ID"] > 0]),
            "by_tomo_bin": {str(b): summarize_gal(wide_mc[wide_mc["TOM_BIN_ID"] == b]) for b in [0, 1, 2, 3, 4]},
            "by_abs_b_tomo14": {
                f"{a:.0f}-{b:.0f}": summarize_gal(wide_mc[(wide_mc["TOM_BIN_ID"] > 0) & (wide_mc["abs_b"] >= a) & (wide_mc["abs_b"] < b)])
                for a, b in b_bins
            },
            "by_abs_b_bin4": {
                f"{a:.0f}-{b:.0f}": summarize_gal(wide_mc[(wide_mc["TOM_BIN_ID"] == 4) & (wide_mc["abs_b"] >= a) & (wide_mc["abs_b"] < b)])
                for a, b in b_bins
            },
            "by_seeing_tomo14": {
                f"{a:.2f}-{b:.2f}": summarize_gal(wide_mc[(wide_mc["TOM_BIN_ID"] > 0) & (wide_mc["seeing"] >= a) & (wide_mc["seeing"] < b)])
                for a, b in see_bins
            },
            "by_mag": {
                f"{a}-{b}": summarize_gal(wide_mc[(wide_mc["MAG_AUTO"] >= a) & (wide_mc["MAG_AUTO"] < b)])
                for a, b in [(18, 20), (20, 21), (21, 22), (22, 23), (23, 24), (24, 25)]
            },
            "by_size_ratio": {
                f"{a:.2f}-{b:.2f}": summarize_gal(wide_mc[(wide_mc["SIZE_RATIO"] >= a) & (wide_mc["SIZE_RATIO"] < b)])
                for a, b in [(0.707, 0.9), (0.9, 1.2), (1.2, 1.8), (1.8, 3.0), (3.0, 9.0)]
            },
        },
    }

    # Direct paired Q1 vs DR1 comparison on EDF-N
    print("\n--- Direct paired Q1 vs DR1 comparison on EDF-N ---", flush=True)
    summary["paired_q1_vs_dr1_edfn"] = paired_q1_vs_dr1_edfn(edfn_ms, edfn_mc)
    p = summary["paired_q1_vs_dr1_edfn"]
    print(
        f"Paired EDF-N stars (n={p['n_paired_stars']:,}): Q1={100*p['stars_purity_q1']:.3f}% -> DR1={100*p['stars_purity_dr1']:.3f}% "
        f"(delta={100*p['stars_delta_purity']:+.3f} pp)",
        flush=True,
    )
    for k in ("all", "tomo_1_4", "1", "2", "3", "4"):
        r = p["cal_by_tomo_paired"][k]
        print(
            f"Paired EDF-N cal [{k:>8s}] (n={r['n_paired']:7,d}): Q1={100*r['f_star_w_q1']:.3f}% -> DR1={100*r['f_star_w_dr1']:.3f}% "
            f"(delta={100*r['delta_dr1_minus_q1']:+.3f} pp)",
            flush=True,
        )

    # Full UNIONS v2.0.0 Galactic latitude distribution for footprint-averaged dilution
    print("\n--- UNIONS v2.0.0 full-footprint |b| distribution ---", flush=True)
    summary["unions_v2_abs_b"] = compute_unions_abs_b_distribution()
    print(json.dumps(summary["unions_v2_abs_b"], indent=2), flush=True)

    # Save compact Wide North matched tables for plotting
    wide_ms[["RA", "DEC", "MAG", "SNR", "seeing", "dT_T", "de1", "de2", "de_abs", "abs_b", "field",
             "euc_cls", "euc_plp", "euc_cvis", "euc_sep2", "euc_binary", "euc_blended_prob"]].to_parquet(
        OUT_DIR / "dr1_wide_stars_x_euclid.parquet", index=False
    )
    wide_mc[["RA", "Dec", "w_des", "SIZE_RATIO", "SNR", "TOM_BIN_ID", "MAG_AUTO", "seeing", "abs_b", "field",
             "euc_cls", "euc_cls2", "euc_plp", "euc_cvis", "euc_sep2", "euc_blended_prob", "euc_deblended"]].to_parquet(
        OUT_DIR / "dr1_wide_calibrated_x_euclid.parquet", index=False
    )

    out_json = OUT_DIR / "euclid_dr1_validation_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
