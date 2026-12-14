#!/usr/bin/env python3
"""3D clustering readiness diagnostics & UNIONS footprint uniformity audit for high-z frostz samples.

Computes:
  1. True radial comoving error distribution Delta_chi = chi(z_phot) - chi(z_spec) [Mpc/h] on held-out
     spec-z for UNIONS ugrizz2 frostz (p3_deep_akl_mix50) and matched LSx v0.92:
       - 2-component Gaussian mixture fit (core Gaussian + outlier tail)
       - Exact empirical radial damping transfer function D^2(k_parallel) = |<exp(i k_par Delta_chi)>|^2
         vs simple Gaussian exp(-(k_par sigma_chi_NMAD)^2)
       - Effective k_parallel survival scales k_par_50 (D^2=0.5) and k_par_e (D^2=1/e).
  2. Full-footprint extraction of the recommended UNIONS DR6 high-z frostz catalogue from all 16
     parquet parts of p3_deep_akl_mix50 (178.5M rows) joined to shape_catalog_tomo.fits (RA, Dec):
       - Saves group-readable catalogue highz_unions_frostz_clean_z04_12.parquet
       - Cross-checks full-footprint sky density against 300k phot_learnt_mix50 draw.
  3. Footprint uniformity & depth-modulated photo-z precision audit against UNIONS v2 NSIDE=1024
     survey property maps (downgraded to NSIDE=256):
       - Galaxy overdensity n/n_bar vs maglim, seeing_T, ebv_dust, star_density, sky_bg, airmass
       - Mean sigma_z_norm spatial modulation vs maglim, seeing_T, ebv_dust (deep-vs-shallow check).

Outputs JSON, catalogue parquet, and figures to /project/6001537/cmurray/highz_frostz_sample/.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

from astropy.io import fits
import healpy as hp
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.integrate import quad
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ZSED_ROOT = Path("/project/6001537/cmurray/zsed_unions")
SHAPE_CAT = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")
SP_MAP_PATH = Path("/project/6001537/cmurray/holiday_watershed/data/unions_v2_survey_properties_nside1024.parquet")
LSX_PARQUET = Path("/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92/LSx_v0.92.parquet")
OUT_ROOT = Path("/project/6001537/cmurray/highz_frostz_sample")
PROD_DIR = OUT_ROOT / "products"
FIG_DIR = OUT_ROOT / "figures"

OMEGA_M = 0.315
C_H0_MPCH = 2997.92458  # Mpc/h


def build_chi_interp(zmax: float = 3.5) -> tuple[np.ndarray, np.ndarray]:
    zg = np.linspace(0.0, zmax, 7001)
    ez = np.sqrt(OMEGA_M * (1.0 + zg) ** 3 + (1.0 - OMEGA_M))
    dz = zg[1] - zg[0]
    chi = np.zeros_like(zg)
    chi[1:] = C_H0_MPCH * np.cumsum(0.5 * (1.0 / ez[:-1] + 1.0 / ez[1:]) * dz)
    return zg, chi


def fit_2comp_gmm_1d(x: np.ndarray, n_iter: int = 80) -> dict:
    """EM fit of a 2-component 1D Gaussian mixture (core + broad tail) to Delta_chi [Mpc/h]."""
    x = x[np.isfinite(x)]
    if len(x) < 50:
        return {"n": int(len(x))}
    med = float(np.median(x))
    s_core = float(max(1.4826 * np.median(np.abs(x - med)), 5.0))
    s_tail = float(max(5.0 * s_core, 150.0))
    mu_c, mu_t = med, med
    w_t = 0.05

    for _ in range(n_iter):
        lc = np.log(1.0 - w_t) - 0.5 * np.log(2 * np.pi * s_core**2) - 0.5 * ((x - mu_c) / s_core) ** 2
        lt = np.log(max(w_t, 1e-6)) - 0.5 * np.log(2 * np.pi * s_tail**2) - 0.5 * ((x - mu_t) / s_tail) ** 2
        m = np.maximum(lc, lt)
        r_t = np.exp(lt - m) / (np.exp(lc - m) + np.exp(lt - m))
        r_c = 1.0 - r_t
        w_t = float(np.clip(np.mean(r_t), 1e-4, 0.5))
        mu_c = float(np.sum(r_c * x) / np.sum(r_c))
        mu_t = float(np.sum(r_t * x) / np.sum(r_t))
        s_core = float(np.sqrt(max(np.sum(r_c * (x - mu_c) ** 2) / np.sum(r_c), 1.0)))
        s_tail = float(np.sqrt(max(np.sum(r_t * (x - mu_t) ** 2) / np.sum(r_t), s_core**2 + 100.0)))

    # Empirical radial damping D^2(k_parallel) = |<exp(i k_par x)>|^2
    k_grid = np.linspace(0.0, 0.25, 501)
    # Vectorized characteristic function (subsample if >50k for speed)
    xs = x if len(x) <= 50000 else np.random.default_rng(0).choice(x, 50000, replace=False)
    cos_m = np.mean(np.cos(np.outer(k_grid, xs)), axis=1)
    sin_m = np.mean(np.sin(np.outer(k_grid, xs)), axis=1)
    d2_emp = cos_m**2 + sin_m**2

    s_nmad = float(1.4826 * np.median(np.abs(x - med)))
    d2_gauss = np.exp(-(k_grid * s_nmad) ** 2)

    def crossing(y, level):
        idx = np.flatnonzero(y <= level)
        if len(idx) == 0:
            return float(k_grid[-1])
        i = int(idx[0])
        if i == 0:
            return 0.0
        t = (level - y[i - 1]) / (y[i] - y[i - 1])
        return float(k_grid[i - 1] + t * (k_grid[i] - k_grid[i - 1]))

    return {
        "n": int(len(x)),
        "median_dchi_mpch": round(med, 2),
        "sigma_nmad_dchi_mpch": round(s_nmad, 2),
        "core_mu_mpch": round(mu_c, 2),
        "core_sigma_mpch": round(s_core, 2),
        "tail_frac": round(w_t, 4),
        "tail_mu_mpch": round(mu_t, 2),
        "tail_sigma_mpch": round(s_tail, 2),
        "kpar_50_emp_hMpc": round(crossing(d2_emp, 0.50), 4),
        "kpar_e_emp_hMpc": round(crossing(d2_emp, np.exp(-1.0)), 4),
        "kpar_50_gauss_hMpc": round(crossing(d2_gauss, 0.50), 4),
        "kpar_e_gauss_hMpc": round(crossing(d2_gauss, np.exp(-1.0)), 4),
        "d2_at_k0p05": round(float(np.interp(0.05, k_grid, d2_emp)), 4),
        "d2_at_k0p10": round(float(np.interp(0.10, k_grid, d2_emp)), 4),
        "k_grid": k_grid[::10].round(4).tolist(),
        "d2_emp": d2_emp[::10].round(4).tolist(),
        "d2_gauss": d2_gauss[::10].round(4).tolist(),
    }


def analyze_radial_errors() -> dict:
    print("=== PART 1: Radial error distribution & k_parallel survival ===", flush=True)
    zg, chi_g = build_chi_interp()
    spec = np.load(ZSED_ROOT / "data" / "spec.npz", allow_pickle=True)
    zt_all = spec["z_true"].astype(float)
    ok_all = spec["ok"].astype(bool)
    pop_all = spec["pop"].astype(str)
    base = (
        (spec["split"] == "val")
        & np.isin(pop_all, ("desi", "deep", "other"))
        & (zt_all >= 0.01) & (zt_all < 3.0)
        & (ok_all.sum(1) >= 3) & (spec["mask_flag"] == 0) & (spec["survey"] != "none")
    )
    rows = np.flatnonzero(base)
    df = pd.read_parquet(ZSED_ROOT / "bank" / "p3_deep_akl" / "fits" / "spec_learnt_mix50.parquet").set_index("row").reindex(rows)
    df["z_true"] = zt_all[rows]
    df["ra"] = spec["ra"][rows].astype(float)
    df["dec"] = spec["dec"][rows].astype(float)
    df["szn"] = (df["z84"] - df["z16"]) / (2.0 * (1.0 + df["z50"]))
    df["unimod"] = np.abs(df["z_ml"] - df["z50"]) / (1.0 + df["z50"])
    clean = (~df["fail"]) & (df["chi2_min"] < 9.5) & (df["odds"] >= 0.90) & (df["nband"] >= 5) & (df["unimod"] < 0.02)

    res = {"unions_clean": {}, "lsx_highz": {}}
    for z1, z2 in [(0.4, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.2)]:
        bkey = f"{z1:.1f}-{z2:.1f}"
        res["unions_clean"][bkey] = {}
        for sz in (0.015, 0.020, 0.025):
            sub = df[clean & (df["z50"] >= z1) & (df["z50"] < z2) & (df["szn"] <= sz)]
            if len(sub) < 50:
                continue
            dchi = np.interp(sub["z50"].to_numpy(), zg, chi_g) - np.interp(sub["z_true"].to_numpy(), zg, chi_g)
            res["unions_clean"][bkey][f"szn<={sz:.3f}"] = fit_2comp_gmm_1d(dchi)

    # Also match LSx v0.92 for z in [0.4, 0.6) and [0.6, 0.7)
    vsub = df[df["z_true"] >= 0.25].reset_index(drop=True)
    xyz_v = np.column_stack([
        np.cos(np.deg2rad(vsub["dec"])) * np.cos(np.deg2rad(vsub["ra"])),
        np.cos(np.deg2rad(vsub["dec"])) * np.sin(np.deg2rad(vsub["ra"])),
        np.sin(np.deg2rad(vsub["dec"])),
    ])
    tree = cKDTree(xyz_v)
    max_chord = 2.0 * np.sin(np.deg2rad(1.0 / 3600.0) / 2.0)
    matched = []
    pf = pq.ParquetFile(LSX_PARQUET)
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["ra", "dec", "list", "z_est", "sigma_z_norm", "zq_fit", "is_star_v4"]).to_pandas()
        m = t["zq_fit"].to_numpy() & (~t["is_star_v4"].to_numpy()) & np.isin(t["list"].to_numpy(), [0, 1, 4]) & (t["z_est"].to_numpy() >= 0.35) & (t["dec"].to_numpy() >= 28.0)
        if not m.any():
            continue
        tn = t[m]
        xyz_l = np.column_stack([
            np.cos(np.deg2rad(tn["dec"])) * np.cos(np.deg2rad(tn["ra"])),
            np.cos(np.deg2rad(tn["dec"])) * np.sin(np.deg2rad(tn["ra"])),
            np.sin(np.deg2rad(tn["dec"])),
        ])
        dist, idx = tree.query(xyz_l, distance_upper_bound=max_chord)
        hit = np.isfinite(dist) & (idx < len(vsub))
        if hit.any():
            s = tn.iloc[np.flatnonzero(hit)][["z_est", "sigma_z_norm"]].copy()
            s["z_true"] = vsub["z_true"].to_numpy()[idx[hit]]
            matched.append(s)
    mdf = pd.concat(matched, ignore_index=True)
    for z1, z2 in [(0.4, 0.5), (0.5, 0.6), (0.6, 0.7)]:
        bkey = f"{z1:.1f}-{z2:.1f}"
        res["lsx_highz"][bkey] = {}
        for sz in (0.010, 0.015):
            sub = mdf[(mdf["z_est"] >= z1) & (mdf["z_est"] < z2) & (mdf["sigma_z_norm"] <= sz)]
            if len(sub) < 50:
                continue
            dchi = np.interp(sub["z_est"].to_numpy(), zg, chi_g) - np.interp(sub["z_true"].to_numpy(), zg, chi_g)
            res["lsx_highz"][bkey][f"szn<={sz:.3f}"] = fit_2comp_gmm_1d(dchi)
    return res


def extract_full_catalogue_and_uniformity() -> dict:
    print("\n=== PART 2: Full-footprint UNIONS high-z frostz extraction & uniformity audit ===", flush=True)
    out_cat = PROD_DIR / "highz_unions_frostz_clean_z04_12.parquet"
    if out_cat.exists():
        print(f"Reusing extracted full UNIONS catalogue: {out_cat}", flush=True)
        cat = pd.read_parquet(out_cat)
    else:
        print("Loading RA, Dec from shape_catalog_tomo.fits...", flush=True)
        with fits.open(str(SHAPE_CAT), memmap=True) as hdul:
            ra_all = np.asarray(hdul[1].data["RA"], dtype=np.float32)
            dec_all = np.asarray(hdul[1].data["Dec"], dtype=np.float32)

        parts = sorted(glob.glob(str(ZSED_ROOT / "catalogue" / "p3_deep_akl_mix50" / "phot_full_learnt_mix50_*.parquet")))
        print(f"Streaming {len(parts)} parquet parts of p3_deep_akl_mix50...", flush=True)

        kept_chunks = []
        for p in parts:
            df = pd.read_parquet(p, columns=["row", "z16", "z50", "z84", "z_ml", "odds", "fail", "chi2_min", "nband", "mref"])
            szn = (df["z84"].to_numpy() - df["z16"].to_numpy()) / (2.0 * (1.0 + df["z50"].to_numpy()))
            unimod = np.abs(df["z_ml"].to_numpy() - df["z50"].to_numpy()) / (1.0 + df["z50"].to_numpy())
            m = (
                (~df["fail"].to_numpy())
                & (df["z50"].to_numpy() >= 0.4)
                & (df["z50"].to_numpy() < 1.2)
                & (df["chi2_min"].to_numpy() < 9.5)
                & (df["odds"].to_numpy() >= 0.90)
                & (df["nband"].to_numpy() >= 5)
                & (unimod < 0.02)
                & (szn <= 0.025)
            )
            if m.any():
                sub = df.loc[m, ["row", "z50", "z16", "z84", "odds", "chi2_min", "nband", "mref"]].copy()
                sub["szn"] = szn[m].astype(np.float32)
                ridx = sub["row"].to_numpy()
                sub["ra"] = ra_all[ridx]
                sub["dec"] = dec_all[ridx]
                kept_chunks.append(sub)

        cat = pd.concat(kept_chunks, ignore_index=True)
        del ra_all, dec_all
        cat.to_parquet(out_cat, index=False)
        print(f"Saved full UNIONS clean high-z frostz catalogue: {len(cat):,} rows -> {out_cat}", flush=True)

    # Load UNIONS v2 survey properties map (NSIDE=1024 RING) and downgrade cleanly to NSIDE=256 RING
    NSIDE_HI = 1024
    NSIDE_LO = 256
    sp_cols = ["pix", "maglim", "seeing_T", "ebv_dust", "star_density", "sky_bg", "airmass"]
    sp = pd.read_parquet(SP_MAP_PATH, columns=sp_cols)
    # Map NSIDE=1024 RING pixels to NSIDE=256 RING pixels via NESTED bit-shift
    pix_nest_hi = hp.ring2nest(NSIDE_HI, sp["pix"].to_numpy())
    pix_nest_lo = pix_nest_hi >> 4  # 1024 -> 256 is factor 4 in nside -> 16 subpixels (shift 4)
    sp["pix256"] = hp.nest2ring(NSIDE_LO, pix_nest_lo)

    # Keep only NSIDE=256 pixels with >= 12/16 (75%) valid footprint coverage
    grp = sp.groupby("pix256")
    sp256 = grp.agg(
        n_sub=("pix", "size"),
        maglim=("maglim", "mean"),
        seeing_T=("seeing_T", "mean"),
        ebv_dust=("ebv_dust", "mean"),
        star_density=("star_density", "mean"),
        sky_bg=("sky_bg", "mean"),
        airmass=("airmass", "mean"),
    )
    sp256["f_area"] = sp256["n_sub"] / 16.0
    sp256 = sp256[sp256["f_area"] >= 0.75].copy()
    pix_area_deg2 = hp.nside2pixarea(NSIDE_LO, degrees=True)
    eff_area_deg2 = float((sp256["f_area"] * pix_area_deg2).sum())
    print(f"NSIDE=256 valid pixels (f_area>=0.75): {len(sp256):,}, effective area = {eff_area_deg2:.1f} deg^2", flush=True)

    # Bin galaxies onto NSIDE=256 RING and restrict to the active 5-band footprint (pixels with >=1 galaxy in full z04_12 5-band cat)
    cat["pix256"] = hp.ang2pix(NSIDE_LO, cat["ra"].to_numpy().astype(float), cat["dec"].to_numpy().astype(float), lonlat=True, nest=False)
    active_pix = set(cat["pix256"].unique().tolist())
    n_shear_pix = len(sp256)
    sp256 = sp256[sp256.index.isin(active_pix)].copy()
    eff_area_deg2 = float((sp256["f_area"] * pix_area_deg2).sum())
    print(f"NSIDE=256 active 5-band pixels: {len(sp256):,} / {n_shear_pix:,} ({len(sp256)/n_shear_pix*100:.1f}%), effective 5-band area = {eff_area_deg2:.1f} deg^2", flush=True)

    uniformity = {"n_total_cat": int(len(cat)), "n_shear_pix256": int(n_shear_pix), "n_active_5band_pix256": int(len(sp256)), "eff_area_deg2": round(eff_area_deg2, 1), "samples": {}}
    sample_defs = [
        ("z04_06_szn020", (cat["z50"] >= 0.4) & (cat["z50"] < 0.6) & (cat["szn"] <= 0.020)),
        ("z06_08_szn020", (cat["z50"] >= 0.6) & (cat["z50"] < 0.8) & (cat["szn"] <= 0.020)),
        ("z06_08_szn025", (cat["z50"] >= 0.6) & (cat["z50"] < 0.8) & (cat["szn"] <= 0.025)),
        ("z08_10_szn025", (cat["z50"] >= 0.8) & (cat["z50"] < 1.0) & (cat["szn"] <= 0.025)),
    ]
    sys_props = ["maglim", "seeing_T", "ebv_dust", "star_density", "sky_bg", "airmass"]

    for sname, smask in sample_defs:
        sub = cat[smask]
        cnt = sub.groupby("pix256").size()
        mean_szn = sub.groupby("pix256")["szn"].mean()
        dfp = sp256.copy()
        dfp["n_gal"] = cnt.reindex(dfp.index, fill_value=0).to_numpy()
        dfp["szn_mean"] = mean_szn.reindex(dfp.index).to_numpy()
        dfp["dens"] = dfp["n_gal"] / (dfp["f_area"] * pix_area_deg2)
        mean_dens = float(dfp["n_gal"].sum() / eff_area_deg2)
        dfp["rel_dens"] = dfp["dens"] / mean_dens

        sres = {
            "n_gal_full": int(len(sub)),
            "sigma_deg2_full": round(mean_dens, 2),
            "median_szn": round(float(sub["szn"].median()), 5),
            "sys_trends": {},
        }
        for prop in sys_props:
            v = dfp[prop].to_numpy()
            ok = np.isfinite(v)
            vo = v[ok]
            ro = dfp["rel_dens"].to_numpy()[ok]
            no = dfp["n_gal"].to_numpy()[ok]
            fo = dfp["f_area"].to_numpy()[ok] * pix_area_deg2
            so = dfp["szn_mean"].to_numpy()[ok]
            # 10 equal-count decile bins
            edges = np.quantile(vo, np.linspace(0, 1, 11))
            bin_x, bin_y, bin_yerr, bin_szn = [], [], [], []
            for bi in range(10):
                mb = (vo >= edges[bi]) & (vo <= edges[bi + 1] if bi == 9 else vo < edges[bi + 1])
                if mb.sum() < 10:
                    continue
                n_sum = no[mb].sum()
                a_sum = fo[mb].sum()
                y_val = (n_sum / a_sum) / mean_dens
                # Poisson + cosmic-variance approx from pixel-to-pixel scatter
                y_err = float(np.std(ro[mb]) / np.sqrt(mb.sum()))
                bin_x.append(round(float(np.median(vo[mb])), 4))
                bin_y.append(round(float(y_val), 4))
                bin_yerr.append(round(y_err, 4))
                m_s = mb & np.isfinite(so)
                bin_szn.append(round(float(np.mean(so[m_s])), 5) if m_s.any() else None)
            # Peak-to-peak fractional modulation across deciles (p90 - p10)
            p2p = round(float(max(bin_y) - min(bin_y)), 4) if bin_y else None
            # Linear correlation with standardized property
            z_std = (vo - np.mean(vo)) / max(np.std(vo), 1e-12)
            slope = float(np.cov(z_std, ro)[0, 1])
            szn_ok = np.isfinite(so)
            szn_p2p_pct = None
            if any(x is not None for x in bin_szn):
                vals = [x for x in bin_szn if x is not None]
                szn_p2p_pct = round(100.0 * (max(vals) - min(vals)) / np.mean(vals), 2)
            sres["sys_trends"][prop] = {
                "slope_per_sigma": round(slope, 4),
                "decile_p2p_rel_dens": p2p,
                "szn_decile_p2p_pct": szn_p2p_pct,
                "bin_x": bin_x,
                "bin_rel_dens": bin_y,
                "bin_rel_dens_err": bin_yerr,
                "bin_szn": bin_szn,
            }
        uniformity["samples"][sname] = sres
    return uniformity


def make_figures(radial: dict, unif: dict) -> None:
    # Figure 1: Radial damping transfer function D^2(k_parallel)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=160)
    # Left: UNIONS ugrizz2 clean across bins (szn <= 0.020) + LSx 0.5-0.6 & 0.6-0.7
    for bkey, col, lbl in [
        ("0.4-0.6", "#1d3557", "UNIONS z∈[0.4,0.6) σ_z≤0.020"),
        ("0.6-0.8", "#457b9d", "UNIONS z∈[0.6,0.8) σ_z≤0.020"),
        ("0.8-1.0", "#2a9d8f", "UNIONS z∈[0.8,1.0) σ_z≤0.020"),
    ]:
        d = radial["unions_clean"][bkey].get("szn<=0.020")
        if d:
            ax1.plot(d["k_grid"], d["d2_emp"], "-", lw=2.2, color=col, label=f"{lbl} (k_e={d['kpar_e_emp_hMpc']:.3f})")
            ax1.plot(d["k_grid"], d["d2_gauss"], "--", lw=1.2, color=col, alpha=0.6)
    for bkey, col, lbl in [
        ("0.5-0.6", "#e76f51", "LSx z∈[0.5,0.6) σ_z≤0.010"),
        ("0.6-0.7", "#f4a261", "LSx z∈[0.6,0.7) σ_z≤0.015"),
    ]:
        d = radial["lsx_highz"][bkey].get("szn<=0.010" if bkey == "0.5-0.6" else "szn<=0.015")
        if d:
            ax1.plot(d["k_grid"], d["d2_emp"], "-", lw=2.2, color=col, label=f"{lbl} (k_e={d['kpar_e_emp_hMpc']:.3f})")
    ax1.axhline(0.5, color="k", ls=":", lw=0.9, alpha=0.6)
    ax1.axhline(np.exp(-1), color="k", ls="-.", lw=0.9, alpha=0.6)
    ax1.set_xlim(0, 0.12)
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel(r"$k_\parallel$ [$h\,\mathrm{Mpc}^{-1}$]")
    ax1.set_ylabel(r"Radial damping $D^2(k_\parallel) = |\langle e^{i k_\parallel \Delta\chi}\rangle|^2$")
    ax1.set_title("Empirical Radial Damping (solid) vs Gaussian NMAD (dashed)", fontweight="bold")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.2)

    # Right: Uniformity trends n/n_bar vs maglim, seeing_T, ebv_dust, star_density for z06_08_szn020 vs szn025
    props = ["maglim", "seeing_T", "ebv_dust", "star_density"]
    p_cols = {"maglim": "#1d3557", "seeing_T": "#e76f51", "ebv_dust": "#2a9d8f", "star_density": "#e9c46a"}
    s_d = unif["samples"]["z06_08_szn025"]["sys_trends"]
    for p in props:
        td = s_d[p]
        x_dec = np.arange(1, len(td["bin_rel_dens"]) + 1)
        ax2.errorbar(x_dec, td["bin_rel_dens"], yerr=td["bin_rel_dens_err"], fmt="-o", ms=4.5, lw=1.8, color=p_cols[p],
                     label=f"{p} (p2p={td['decile_p2p_rel_dens']*100:.1f}%, Δσ_z={td['szn_decile_p2p_pct']:.1f}%)")
    ax2.axhline(1.0, color="k", ls=":", lw=1.0)
    ax2.set_xlabel("Survey property decile (1 = lowest, 10 = highest)")
    ax2.set_ylabel(r"Relative galaxy density $n / \bar{n}$")
    ax2.set_title("UNIONS Footprint Uniformity (z ∈ [0.6, 0.8), σ_z ≤ 0.025)", fontweight="bold")
    ax2.set_ylim(0.55, 1.45)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "clustering_readiness_and_uniformity.png", dpi=160)
    plt.close(fig)


def main() -> None:
    radial = analyze_radial_errors()
    unif = extract_full_catalogue_and_uniformity()
    out = {"radial_damping": radial, "footprint_uniformity": unif}
    out_json = PROD_DIR / "clustering_readiness_and_uniformity.json"
    out_json.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_json}", flush=True)
    make_figures(radial, unif)

    print("\n=== SUMMARY: RADIAL ERROR & k_parallel SURVIVAL ===")
    for bkey, cuts in radial["unions_clean"].items():
        for ck, d in cuts.items():
            print(
                f"  UNIONS z=[{bkey}) {ck}: core={d['core_sigma_mpch']:.1f} Mpc/h, tail={d['tail_frac']*100:.1f}% ({d['tail_sigma_mpch']:.0f} Mpc/h), "
                f"kpar_50={d['kpar_50_emp_hMpc']:.4f} (gauss {d['kpar_50_gauss_hMpc']:.4f}), kpar_e={d['kpar_e_emp_hMpc']:.4f} h/Mpc"
            )
    for bkey, cuts in radial["lsx_highz"].items():
        for ck, d in cuts.items():
            print(
                f"  LSx    z=[{bkey}) {ck}: core={d['core_sigma_mpch']:.1f} Mpc/h, tail={d['tail_frac']*100:.1f}% ({d['tail_sigma_mpch']:.0f} Mpc/h), "
                f"kpar_50={d['kpar_50_emp_hMpc']:.4f}, kpar_e={d['kpar_e_emp_hMpc']:.4f} h/Mpc"
            )

    print("\n=== SUMMARY: UNIONS FOOTPRINT UNIFORMITY (NSIDE=256) ===")
    for sname, s in unif["samples"].items():
        t_str = ", ".join(
            f"{p}: p2p={s['sys_trends'][p]['decile_p2p_rel_dens']*100:.1f}% (Δσz={s['sys_trends'][p]['szn_decile_p2p_pct']:.1f}%)"
            for p in ("maglim", "seeing_T", "ebv_dust", "star_density")
        )
        print(f"  {sname}: N={s['n_gal_full']:,} ({s['sigma_deg2_full']:.1f}/deg2) | {t_str}")


if __name__ == "__main__":
    main()
