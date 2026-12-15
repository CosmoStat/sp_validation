#!/usr/bin/env python3
"""Cross-match UNIONS v2.0.0 (stars, calibrated, comprehensive) in EDF-N against
Euclid Q1 0.16" VIS truth (euclid_q1_edfn.parquet).

Computes:
  1. PSF star purity, galaxy-leakage fraction, and completeness vs seeing & magnitude.
  2. PSF size residual (dT/T) & ellipticity residual RMS for true stars vs leaked galaxies,
     and implied PSF size bias & shear bias.
  3. Faint-star contamination in UNIONS v2.0.0 calibrated weak-lensing galaxies
     (unweighted and w_des-weighted) by tomographic bin, magnitude, SIZE_RATIO, SNR, and seeing,
     and implied shear dilution bias dm = -f_star.
  4. Coadd-level star-galaxy separation in comprehensive at 18 < MAG_AUTO < 22.5
     (directly testing the 22.0-22.5 faint extension from faint-star-contamination).

Outputs JSON summary and matched parquet tables to /project/6001537/cmurray/sharp_seeing_sg_sep/results/.
"""
import json
import os
import time

import healpy as hp
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
EUCLID_PATH = "/project/6001537/cmurray/sharp_seeing_sg_sep/data/euclid_q1_edfn.parquet"
OUT_DIR = "/project/6001537/cmurray/sharp_seeing_sg_sep/results"

MATCH_ARCSEC = 0.5


def radec_to_xyz(ra_deg, dec_deg):
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


def classify_euclid(df):
    """Return integer truth class for Euclid Q1 VIS detections:
      1 = true point source (star)
      0 = true extended source (galaxy)
      2 = ambiguous / flagged
    Validated against Gaia matches and VIS FWHM.
    """
    plp = pd.to_numeric(df["point_like_prob"], errors="coerce").to_numpy(dtype=np.float32)
    extp = pd.to_numeric(df["extended_prob"], errors="coerce").to_numpy(dtype=np.float32)
    plf = pd.to_numeric(df["point_like_flag"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    extf = pd.to_numeric(df["extended_flag"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    spur = pd.to_numeric(df["spurious_flag"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)

    cls = np.full(len(df), 2, dtype=np.int8)
    # Clean point source: point_like_flag == 1 OR (spurious==0 & point_like_prob >= 0.8)
    is_star = (spur == 0) & ((plf == 1) | (plp >= 0.8))
    # Clean extended galaxy: spurious==0 & not star & (extended_flag == 1 or point_like_prob <= 0.2)
    is_gal = (spur == 0) & (~is_star) & ((extf == 1) | (plp <= 0.2) | (extp >= 0.8))
    cls[is_gal] = 0
    cls[is_star] = 1
    return cls


def load_unions_edfn(cat_name, columns, ra_bounds, dec_bounds):
    vec = hp.ang2vec(269.73, 66.02, lonlat=True)
    pix5 = hp.query_disc(2**5, vec, np.radians(3.5), nest=True)
    dfs = []
    for p in pix5:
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
        dfs.append(df.loc[m])
    return pd.concat(dfs, ignore_index=True)


def match_to_tree(tree, ra_deg, dec_deg, max_arcsec=MATCH_ARCSEC):
    xyz = radec_to_xyz(ra_deg, dec_deg)
    max_chord = 2.0 * np.sin(np.radians(max_arcsec / 3600.0) / 2.0)
    dist, idx = tree.query(xyz, k=1, distance_upper_bound=max_chord, workers=-1)
    matched = np.isfinite(dist) & (idx < tree.n)
    sep_arcsec = np.where(matched, 2.0 * np.degrees(np.arcsin(np.clip(dist / 2.0, 0, 1))) * 3600.0, np.nan)
    return matched, idx, sep_arcsec


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Loading Euclid Q1 EDF-N truth from {EUCLID_PATH}...", flush=True)
    if not os.path.exists(EUCLID_PATH):
        import glob
        cell_files = sorted(glob.glob("/project/6001537/cmurray/sharp_seeing_sg_sep/data/euclid_cells/cell_*.parquet"))
        print(f"Merging {len(cell_files)} Euclid cell files into {EUCLID_PATH}...", flush=True)
        euc = pd.concat([pd.read_parquet(f) for f in cell_files], ignore_index=True)
        if euc["object_id"].nunique() != len(euc):
            euc = euc.drop_duplicates(subset=["object_id"]).reset_index(drop=True)
        euc.to_parquet(EUCLID_PATH, index=False)
        print(f"Merged and saved {len(euc):,} unique Euclid rows in {time.time()-t0:.1f}s", flush=True)
    else:
        euc = pd.read_parquet(EUCLID_PATH)
    flux_tot = pd.to_numeric(euc["flux_detection_total"], errors="coerce").to_numpy(dtype=np.float64)
    euc["vis_mag"] = (23.9 - 2.5 * np.log10(np.clip(np.where(np.isfinite(flux_tot), flux_tot, 1e-6), 1e-6, None))).astype(
        np.float32
    )
    euc["gaia_id"] = pd.to_numeric(euc["gaia_id"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
    euc["truth_cls"] = classify_euclid(euc)
    ra_bounds = (float(euc["right_ascension"].min()), float(euc["right_ascension"].max()))
    dec_bounds = (float(euc["declination"].min()), float(euc["declination"].max()))
    print(
        f"Loaded {len(euc):,} Euclid objects: stars={(euc.truth_cls==1).sum():,}, "
        f"galaxies={(euc.truth_cls==0).sum():,}, ambig={(euc.truth_cls==2).sum():,} "
        f"in {time.time()-t0:.1f}s",
        flush=True,
    )

    # Validate Euclid truth classification against Gaia matches
    has_gaia = euc["gaia_id"].notna() & (euc["gaia_id"] > 0)
    euc_gaia_star_frac = float((euc.loc[has_gaia, "truth_cls"] == 1).mean())
    euc_star_fwhm_med = float(euc.loc[euc["truth_cls"] == 1, "fwhm"].median())
    euc_gal_fwhm_med = float(euc.loc[euc["truth_cls"] == 0, "fwhm"].median())
    print(
        f"Euclid truth sanity: Gaia-matched star frac={euc_gaia_star_frac:.4f}, "
        f"median FWHM star={euc_star_fwhm_med:.3f}\", gal={euc_gal_fwhm_med:.3f}\"",
        flush=True,
    )

    # Build KDTree on Euclid Q1
    euc_xyz = radec_to_xyz(euc["right_ascension"].to_numpy(), euc["declination"].to_numpy())
    euc_tree = cKDTree(euc_xyz)
    # Also build a coarse HEALPix nside=256 mask of Euclid Q1 coverage so we only count
    # UNIONS objects strictly inside Euclid's footprint (avoiding edge-of-field unmatches)
    nside_cov = 256
    euc_hpix = hp.ang2pix(nside_cov, euc["right_ascension"].to_numpy(), euc["declination"].to_numpy(), lonlat=True)
    pix_counts = np.bincount(euc_hpix, minlength=hp.nside2npix(nside_cov))
    euc_cov_mask = pix_counts >= 50  # interior Euclid Q1 pixels

    summary = {
        "euclid_edfn": {
            "n_total": int(len(euc)),
            "n_star": int((euc["truth_cls"] == 1).sum()),
            "n_gal": int((euc["truth_cls"] == 0).sum()),
            "n_ambig": int((euc["truth_cls"] == 2).sum()),
            "gaia_matched_star_frac": euc_gaia_star_frac,
            "median_fwhm_star_arcsec": euc_star_fwhm_med,
            "median_fwhm_gal_arcsec": euc_gal_fwhm_med,
            "footprint_deg2": float(euc_cov_mask.sum() * hp.nside2pixarea(nside_cov, degrees=True)),
        }
    }

    # =========================================================================
    # PART 1: UNIONS v2.0.0 STARS (PSF reserve/validation stars) vs Euclid Q1
    # =========================================================================
    print("\n--- Part 1: UNIONS v2.0.0 stars vs Euclid Q1 ---", flush=True)
    star_cols = [
        "RA", "DEC", "EXPOSURE", "CCD_NB", "MAG", "SNR",
        "HSM_T_PSF", "HSM_T_STAR", "HSM_G1_PSF", "HSM_G2_PSF",
        "HSM_G1_STAR", "HSM_G2_STAR", "HSM_FLAG_PSF", "HSM_FLAG_STAR",
    ]
    stars = load_unions_edfn("stars", star_cols, ra_bounds, dec_bounds)
    s_hpix = hp.ang2pix(nside_cov, stars["RA"].to_numpy(), stars["DEC"].to_numpy(), lonlat=True)
    stars = stars.loc[euc_cov_mask[s_hpix]].reset_index(drop=True)
    matched, idx, sep = match_to_tree(euc_tree, stars["RA"].to_numpy(), stars["DEC"].to_numpy())
    stars["euc_matched"] = matched
    stars["euc_sep"] = sep
    stars["euc_cls"] = np.where(matched, euc["truth_cls"].to_numpy()[np.minimum(idx, len(euc) - 1)], -1)
    stars["euc_plp"] = np.where(matched, euc["point_like_prob"].to_numpy()[np.minimum(idx, len(euc) - 1)], np.nan)
    stars["euc_fwhm"] = np.where(matched, euc["fwhm"].to_numpy()[np.minimum(idx, len(euc) - 1)], np.nan)
    stars["euc_vis_mag"] = np.where(matched, euc["vis_mag"].to_numpy()[np.minimum(idx, len(euc) - 1)], np.nan)
    stars["euc_gaia"] = np.where(
        matched, (euc["gaia_id"].to_numpy()[np.minimum(idx, len(euc) - 1)] > 0), False
    )

    stars["seeing"] = 2.355 * np.sqrt(np.clip(stars["HSM_T_PSF"], 0, None) / 2.0)
    stars["dT_T"] = (stars["HSM_T_STAR"] - stars["HSM_T_PSF"]) / stars["HSM_T_PSF"]
    stars["de1"] = stars["HSM_G1_STAR"] - stars["HSM_G1_PSF"]
    stars["de2"] = stars["HSM_G2_STAR"] - stars["HSM_G2_PSF"]
    stars["de_abs"] = np.hypot(stars["de1"], stars["de2"])
    # Exposure-level median seeing
    exp_see = stars.groupby("EXPOSURE")["seeing"].median()
    stars["exp_seeing"] = stars["EXPOSURE"].map(exp_see)

    ms = stars[stars["euc_matched"] & (stars["HSM_FLAG_PSF"] == 0) & (stars["HSM_FLAG_STAR"] == 0)].copy()
    print(
        f"UNIONS stars in Euclid EDF-N: {len(stars):,} total, {stars.euc_matched.sum():,} matched "
        f"({100*stars.euc_matched.mean():.2f}%), {len(ms):,} with valid HSM flags",
        flush=True,
    )

    def summarize_stars(df_sub):
        n = len(df_sub)
        if n == 0:
            return {"n": 0}
        is_s = df_sub["euc_cls"] == 1
        is_g = df_sub["euc_cls"] == 0
        is_a = df_sub["euc_cls"] == 2
        clean_res = df_sub[(df_sub["dT_T"].abs() < 0.3) & (df_sub["de_abs"] < 0.08)]
        s_res = clean_res[clean_res["euc_cls"] == 1]
        g_res = clean_res[clean_res["euc_cls"] == 0]
        return {
            "n": int(n),
            "n_star": int(is_s.sum()),
            "n_gal": int(is_g.sum()),
            "n_ambig": int(is_a.sum()),
            "purity": float(is_s.mean()),
            "gal_leakage": float(is_g.mean()),
            "ambig_frac": float(is_a.mean()),
            "med_dT_T_all": float(clean_res["dT_T"].median()) if len(clean_res) else np.nan,
            "mean_dT_T_all": float(clean_res["dT_T"].mean()) if len(clean_res) else np.nan,
            "med_dT_T_star": float(s_res["dT_T"].median()) if len(s_res) else np.nan,
            "mean_dT_T_star": float(s_res["dT_T"].mean()) if len(s_res) else np.nan,
            "med_dT_T_gal": float(g_res["dT_T"].median()) if len(g_res) else np.nan,
            "mean_dT_T_gal": float(g_res["dT_T"].mean()) if len(g_res) else np.nan,
            "rms_de_star": float(np.sqrt(0.5 * (s_res["de1"] ** 2 + s_res["de2"] ** 2).mean())) if len(s_res) else np.nan,
            "rms_de_gal": float(np.sqrt(0.5 * (g_res["de1"] ** 2 + g_res["de2"] ** 2).mean())) if len(g_res) else np.nan,
            "outlier_frac_star": float(((df_sub.loc[is_s, "dT_T"].abs() >= 0.3) | (df_sub.loc[is_s, "de_abs"] >= 0.08)).mean()) if is_s.sum() else np.nan,
            "outlier_frac_gal": float(((df_sub.loc[is_g, "dT_T"].abs() >= 0.3) | (df_sub.loc[is_g, "de_abs"] >= 0.08)).mean()) if is_g.sum() else np.nan,
        }

    star_overall = summarize_stars(ms)
    print(
        f"Overall UNIONS v2.0.0 PSF stars: purity={100*star_overall['purity']:.2f}%, "
        f"gal_leakage={100*star_overall['gal_leakage']:.2f}%, ambig={100*star_overall['ambig_frac']:.2f}%, "
        f"med dT/T star={1e3*star_overall['med_dT_T_star']:+.2f}e-3 vs gal={1e3*star_overall['med_dT_T_gal']:+.2f}e-3, "
        f"rms_de star={star_overall['rms_de_star']:.4f} vs gal={star_overall['rms_de_gal']:.4f}",
        flush=True,
    )

    mag_bins = [(18.0, 19.5), (19.5, 20.5), (20.5, 21.25), (21.25, 22.0)]
    see_bins = [(0.0, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 2.0)]
    by_mag = {f"{a:.2f}-{b:.2f}": summarize_stars(ms[(ms["MAG"] >= a) & (ms["MAG"] < b)]) for a, b in mag_bins}
    by_see = {f"{a:.2f}-{b:.2f}": summarize_stars(ms[(ms["seeing"] >= a) & (ms["seeing"] < b)]) for a, b in see_bins}
    by_2d = {}
    for sa, sb in [(0.0, 0.65), (0.65, 0.80), (0.80, 0.90), (0.90, 2.0)]:
        for ma, mb in mag_bins:
            k = f"see_{sa:.2f}_{sb:.2f}__mag_{ma:.2f}_{mb:.2f}"
            by_2d[k] = summarize_stars(ms[(ms["seeing"] >= sa) & (ms["seeing"] < sb) & (ms["MAG"] >= ma) & (ms["MAG"] < mb)])

    # Save compact stars-matched table for plotting
    stars.to_parquet(os.path.join(OUT_DIR, "edfn_stars_x_euclid.parquet"), index=False)

    # =========================================================================
    # PART 2: UNIONS v2.0.0 CALIBRATED WEAK-LENSING GALAXIES vs Euclid Q1
    # =========================================================================
    print("\n--- Part 2: UNIONS v2.0.0 calibrated galaxies vs Euclid Q1 ---", flush=True)
    cal_cols = ["RA", "Dec", "w_des", "SIZE_RATIO", "SNR", "N_EPOCH", "TOM_BIN_ID", "TILE_ID", "NUMBER"]
    cal = load_unions_edfn("calibrated", cal_cols, ra_bounds, dec_bounds)
    c_hpix = hp.ang2pix(nside_cov, cal["RA"].to_numpy(), cal["Dec"].to_numpy(), lonlat=True)
    cal = cal.loc[euc_cov_mask[c_hpix]].reset_index(drop=True)

    # Join MAG_AUTO and NGMIX_T_PSF_RECONV_NOSHEAR from comprehensive on (TILE_ID, NUMBER)
    comp_cols = ["XWIN_WORLD", "YWIN_WORLD", "TILE_ID", "NUMBER", "MAG_AUTO", "NGMIX_T_PSF_RECONV_NOSHEAR", "FLAGS"]
    comp = load_unions_edfn("comprehensive", comp_cols, ra_bounds, dec_bounds)
    comp_join = comp[["TILE_ID", "NUMBER", "MAG_AUTO", "NGMIX_T_PSF_RECONV_NOSHEAR"]].drop_duplicates(
        subset=["TILE_ID", "NUMBER"]
    )
    cal = cal.merge(comp_join, on=["TILE_ID", "NUMBER"], how="left")
    cal["seeing"] = 2.355 * np.sqrt(np.clip(cal["NGMIX_T_PSF_RECONV_NOSHEAR"], 0, None) / 2.0)

    c_matched, c_idx, c_sep = match_to_tree(euc_tree, cal["RA"].to_numpy(), cal["Dec"].to_numpy())
    cal["euc_matched"] = c_matched
    cal["euc_sep"] = c_sep
    cal["euc_cls"] = np.where(c_matched, euc["truth_cls"].to_numpy()[np.minimum(c_idx, len(euc) - 1)], -1)
    cal["euc_plp"] = np.where(c_matched, euc["point_like_prob"].to_numpy()[np.minimum(c_idx, len(euc) - 1)], np.nan)
    cal["euc_fwhm"] = np.where(c_matched, euc["fwhm"].to_numpy()[np.minimum(c_idx, len(euc) - 1)], np.nan)
    cal["euc_vis_mag"] = np.where(c_matched, euc["vis_mag"].to_numpy()[np.minimum(c_idx, len(euc) - 1)], np.nan)

    mc = cal[cal["euc_matched"]].copy()
    print(
        f"UNIONS calibrated galaxies in Euclid EDF-N: {len(cal):,} total, {len(mc):,} matched "
        f"({100*cal.euc_matched.mean():.2f}%)",
        flush=True,
    )

    def summarize_gal(df_sub):
        n = len(df_sub)
        if n == 0:
            return {"n": 0}
        w = df_sub["w_des"].to_numpy(dtype=np.float64)
        wsum = float(w.sum())
        is_s = (df_sub["euc_cls"] == 1).to_numpy()
        is_g = (df_sub["euc_cls"] == 0).to_numpy()
        is_a = (df_sub["euc_cls"] == 2).to_numpy()
        # Strict point source (point_like_prob >= 0.95) for sensitivity check
        is_s95 = (df_sub["euc_cls"] == 1).to_numpy() & (df_sub["euc_plp"].to_numpy() >= 0.95)
        return {
            "n": int(n),
            "w_sum": wsum,
            "n_star": int(is_s.sum()),
            "f_star_unw": float(is_s.mean()),
            "f_star_w": float(w[is_s].sum() / wsum) if wsum > 0 else np.nan,
            "f_star95_w": float(w[is_s95].sum() / wsum) if wsum > 0 else np.nan,
            "f_gal_w": float(w[is_g].sum() / wsum) if wsum > 0 else np.nan,
            "f_ambig_w": float(w[is_a].sum() / wsum) if wsum > 0 else np.nan,
            "dm_dilution": float(-w[is_s].sum() / wsum) if wsum > 0 else np.nan,
        }

    gal_overall = summarize_gal(mc)
    gal_tomo_all = summarize_gal(mc[mc["TOM_BIN_ID"] > 0])
    print(
        f"Calibrated WL sample star contamination: ALL f_star(w)={100*gal_overall['f_star_w']:.3f}% "
        f"(strict p>=0.95: {100*gal_overall['f_star95_w']:.3f}%), "
        f"TOMO 1-4 f_star(w)={100*gal_tomo_all['f_star_w']:.3f}%",
        flush=True,
    )

    gal_by_tomo = {str(b): summarize_gal(mc[mc["TOM_BIN_ID"] == b]) for b in [0, 1, 2, 3, 4]}
    for b in [1, 2, 3, 4, 0]:
        r = gal_by_tomo[str(b)]
        print(f"  TOM_BIN {b}: n={r['n']:7d}, f_star(unw)={100*r['f_star_unw']:.3f}%, f_star(w)={100*r['f_star_w']:.3f}%, dm={1e3*r['dm_dilution']:+.2f}e-3", flush=True)

    gal_mag_bins = [(18, 20), (20, 21), (21, 22), (22, 23), (23, 24), (24, 25)]
    gal_by_mag = {f"{a}-{b}": summarize_gal(mc[(mc["MAG_AUTO"] >= a) & (mc["MAG_AUTO"] < b)]) for a, b in gal_mag_bins}
    gal_size_bins = [(0.707, 0.9), (0.9, 1.2), (1.2, 1.8), (1.8, 3.0), (3.0, 9.0)]
    gal_by_size = {f"{a:.2f}-{b:.2f}": summarize_gal(mc[(mc["SIZE_RATIO"] >= a) & (mc["SIZE_RATIO"] < b)]) for a, b in gal_size_bins}
    gal_snr_bins = [(10, 15), (15, 25), (25, 50), (50, 100), (100, 500)]
    gal_by_snr = {f"{a}-{b}": summarize_gal(mc[(mc["SNR"] >= a) & (mc["SNR"] < b)]) for a, b in gal_snr_bins}
    gal_see_bins = [(0.0, 0.65), (0.65, 0.75), (0.75, 0.85), (0.85, 2.0)]
    gal_by_see = {f"{a:.2f}-{b:.2f}": summarize_gal(mc[(mc["seeing"] >= a) & (mc["seeing"] < b)]) for a, b in gal_see_bins}

    cal.to_parquet(os.path.join(OUT_DIR, "edfn_calibrated_x_euclid.parquet"), index=False)

    # =========================================================================
    # PART 3: UNIONS COMPREHENSIVE (18 < MAG_AUTO < 23) vs Euclid Q1
    # Directly measures stellar completeness & the r=22.0-22.5 star/galaxy mix
    # =========================================================================
    print("\n--- Part 3: UNIONS comprehensive (18-23 mag) vs Euclid Q1 ---", flush=True)
    comp_hpix = hp.ang2pix(nside_cov, comp["XWIN_WORLD"].to_numpy(), comp["YWIN_WORLD"].to_numpy(), lonlat=True)
    comp_in = comp.loc[
        euc_cov_mask[comp_hpix] & (comp["MAG_AUTO"] >= 18.0) & (comp["MAG_AUTO"] < 23.0) & (comp["FLAGS"] <= 2)
    ].reset_index(drop=True)
    cm, cidx, _ = match_to_tree(euc_tree, comp_in["XWIN_WORLD"].to_numpy(), comp_in["YWIN_WORLD"].to_numpy())
    comp_in["euc_matched"] = cm
    comp_in["euc_cls"] = np.where(cm, euc["truth_cls"].to_numpy()[np.minimum(cidx, len(euc) - 1)], -1)

    comp_mag_bins = [(18.0, 19.5), (19.5, 20.5), (20.5, 21.25), (21.25, 22.0), (22.0, 22.5), (22.5, 23.0)]
    comp_star_frac = {}
    for a, b in comp_mag_bins:
        sub = comp_in[comp_in["euc_matched"] & (comp_in["MAG_AUTO"] >= a) & (comp_in["MAG_AUTO"] < b)]
        comp_star_frac[f"{a:.2f}-{b:.2f}"] = {
            "n": int(len(sub)),
            "true_star_frac": float((sub["euc_cls"] == 1).mean()) if len(sub) else np.nan,
            "true_gal_frac": float((sub["euc_cls"] == 0).mean()) if len(sub) else np.nan,
        }
        print(
            f"  comp MAG [{a:.2f},{b:.2f}): n={len(sub):6d}, "
            f"true_star={100*comp_star_frac[f'{a:.2f}-{b:.2f}']['true_star_frac']:.1f}%, "
            f"true_gal={100*comp_star_frac[f'{a:.2f}-{b:.2f}']['true_gal_frac']:.1f}%",
            flush=True,
        )

    # Unique Euclid true stars in EDF-N vs unique UNIONS PSF star sky objects (completeness)
    euc_stars_bright = euc[euc_cov_mask[euc_hpix] & (euc["truth_cls"] == 1) & (euc["vis_mag"] >= 18.0) & (euc["vis_mag"] < 22.5)].copy()
    # Deduplicate UNIONS stars by 0.5" sky clustering (or just build KDTree of UNIONS stars!)
    u_star_tree = cKDTree(radec_to_xyz(stars["RA"].to_numpy(), stars["DEC"].to_numpy()))
    es_matched, _, _ = match_to_tree(
        u_star_tree, euc_stars_bright["right_ascension"].to_numpy(), euc_stars_bright["declination"].to_numpy()
    )
    euc_stars_bright["in_unions_stars"] = es_matched
    completeness_by_vis = {}
    for a, b in [(18.0, 19.5), (19.5, 20.5), (20.5, 21.25), (21.25, 22.0), (22.0, 22.5)]:
        sub = euc_stars_bright[(euc_stars_bright["vis_mag"] >= a) & (euc_stars_bright["vis_mag"] < b)]
        completeness_by_vis[f"{a:.2f}-{b:.2f}"] = {
            "n_euclid_stars": int(len(sub)),
            "in_unions_star_cat_frac": float(sub["in_unions_stars"].mean()) if len(sub) else np.nan,
        }

    summary["psf_stars"] = {
        "overall": star_overall,
        "by_mag": by_mag,
        "by_seeing": by_see,
        "by_2d": by_2d,
        "completeness_by_vis_mag": completeness_by_vis,
    }
    summary["calibrated_galaxies"] = {
        "overall": gal_overall,
        "tomo_1_4": gal_tomo_all,
        "by_tomo_bin": gal_by_tomo,
        "by_mag": gal_by_mag,
        "by_size_ratio": gal_by_size,
        "by_snr": gal_by_snr,
        "by_seeing": gal_by_see,
    }
    summary["comprehensive_mix"] = comp_star_frac

    out_json = os.path.join(OUT_DIR, "edfn_euclid_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
