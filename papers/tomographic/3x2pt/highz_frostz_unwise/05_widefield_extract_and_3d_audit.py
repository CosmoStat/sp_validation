#!/usr/bin/env python3
"""Wide-field catalogue extraction, 3D full-shape k_parallel damping, and spatial uniformity
audit (including unWISE PSFDEPTH_W1) for retrained 8-band UNIONS ugrizz2 + unWISE W1/W2 frostz.

Outputs:
  - products/highz_unions_frostz_unwise_clean_z04_14.parquet (group-readable full-footprint cat)
  - products/widefield_3d_and_uniformity_unwise.json
  - figures/clustering_3d_and_uniformity_unwise.png
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import healpy as hp
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ZSED_ROOT = Path("/project/6001537/cmurray/zsed_unions")
OUT_ROOT = Path("/project/6001537/cmurray/highz_frostz_unwise")
SP_MAP_PATH = Path("/project/6001537/cmurray/holiday_watershed/data/unions_v2_survey_properties_nside1024.parquet")

OMEGA_M = 0.315
C_H0_MPCH = 2997.92458
Z_BINS = [(0.6, 0.8), (0.8, 1.0), (1.0, 1.2), (1.2, 1.4)]


def build_chi_interp(zmax: float = 3.5) -> tuple[np.ndarray, np.ndarray]:
    zg = np.linspace(0.0, zmax, 7001)
    ez = np.sqrt(OMEGA_M * (1.0 + zg) ** 3 + (1.0 - OMEGA_M))
    dz = zg[1] - zg[0]
    chi = np.zeros_like(zg)
    chi[1:] = C_H0_MPCH * np.cumsum(0.5 * (1.0 / ez[:-1] + 1.0 / ez[1:]) * dz)
    return zg, chi


def shell_volume_mpch3(z1: float, z2: float, area_deg2: float, zg: np.ndarray, chi_g: np.ndarray) -> float:
    c1 = float(np.interp(z1, zg, chi_g))
    c2 = float(np.interp(z2, zg, chi_g))
    fsky = area_deg2 / 41252.96125
    return (4.0 * np.pi / 3.0) * (c2**3 - c1**3) * fsky


def fit_2comp_gmm_1d(x: np.ndarray, n_iter: int = 80) -> dict:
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

    k_grid = np.linspace(0.0, 0.25, 501)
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
        "tail_sigma_mpch": round(s_tail, 2),
        "kpar_50_emp_hMpc": round(crossing(d2_emp, 0.50), 4),
        "kpar_e_emp_hMpc": round(crossing(d2_emp, np.exp(-1.0)), 4),
        "kpar_50_gauss_hMpc": round(crossing(d2_gauss, 0.50), 4),
        "kpar_e_gauss_hMpc": round(crossing(d2_gauss, np.exp(-1.0)), 4),
        "d2_at_k0p05": round(float(np.interp(0.05, k_grid, d2_emp)), 4),
        "k_grid": k_grid[::10].round(4).tolist(),
        "d2_emp": d2_emp[::10].round(4).tolist(),
        "d2_gauss": d2_gauss[::10].round(4).tolist(),
    }


def compute_radial_damping(zg: np.ndarray, chi_g: np.ndarray) -> dict:
    print("=== Part 1: 3D radial comoving error & k_parallel damping ===", flush=True)
    spec = np.load(OUT_ROOT / "data" / "spec_unwise.npz", allow_pickle=False)
    val_idx = np.flatnonzero((spec["split"] == "val") & spec["use"])
    zt = spec["z_true"][val_idx].astype(float)

    fit_8b = pd.read_parquet(OUT_ROOT / "bank" / "p3_deep_unwise" / "fits" / "spec_unwise_learnt_mix50.parquet")
    fit_8b = fit_8b.set_index("row").reindex(val_idx).reset_index()
    fit_6b = pd.read_parquet(ZSED_ROOT / "bank" / "p3_deep_akl" / "fits" / "spec_learnt_mix50.parquet")
    fit_6b = fit_6b.set_index("row").reindex(val_idx).reset_index()

    out = {"ugrizz2_unwise": {}, "ugrizz2_only": {}}
    for label, df, chi2_cut in [("ugrizz2_unwise", fit_8b, 12.5), ("ugrizz2_only", fit_6b, 9.5)]:
        szn = (df["z84"].to_numpy() - df["z16"].to_numpy()) / (2.0 * (1.0 + df["z50"].to_numpy()))
        uni = np.abs(df["z_ml"].to_numpy() - df["z50"].to_numpy()) / (1.0 + df["z50"].to_numpy())
        nb_opt = df["nband_opt"].to_numpy() if "nband_opt" in df.columns else df["nband"].to_numpy()
        clean = (~df["fail"].to_numpy(dtype=bool)) & (nb_opt >= 5) & (df["chi2_min"].to_numpy() < chi2_cut) & (df["odds"].to_numpy() >= 0.90) & (uni < 0.02)
        z50 = df["z50"].to_numpy()
        for zlo, zhi in Z_BINS:
            bkey = f"{zlo:.1f}-{zhi:.1f}"
            out[label][bkey] = {}
            for sz_cut in (0.015, 0.020, 0.025, 0.030):
                m = clean & (szn <= sz_cut) & (z50 >= zlo) & (z50 < zhi)
                dchi = np.interp(z50[m], zg, chi_g) - np.interp(zt[m], zg, chi_g)
                out[label][bkey][f"szn<={sz_cut:.3f}"] = fit_2comp_gmm_1d(dchi)
    return out


def extract_widefield_and_audit(zg: np.ndarray, chi_g: np.ndarray) -> dict:
    print("=== Part 2: Wide-field extraction & spatial uniformity audit ===", flush=True)
    wf_dir = OUT_ROOT / "data" / "widefield_unwise"
    ra_all = np.load(wf_dir / "ra.npy", mmap_mode="r")
    dec_all = np.load(wf_dir / "dec.npy", mmap_mode="r")
    psfdepth_w1_all = np.load(wf_dir / "psfdepth_w1.npy", mmap_mode="r")
    wise_matched_all = np.load(wf_dir / "wise_matched.npy", mmap_mode="r")
    z50_opt_all = np.load(wf_dir / "z50_opt.npy", mmap_mode="r")
    szn_opt_all = np.load(wf_dir / "szn_opt.npy", mmap_mode="r")

    parts = sorted(glob.glob(str(OUT_ROOT / "catalogue" / "p3_deep_unwise_mix50" / "widefield_unwise_learnt_mix50_*.parquet")))
    print(f"Found {len(parts)} wide-field inference shards", flush=True)

    kept = []
    offset = 0
    for p in parts:
        df = pd.read_parquet(p)
        n_part = len(df)
        szn = (df["z84"].to_numpy() - df["z16"].to_numpy()) / (2.0 * (1.0 + df["z50"].to_numpy()))
        uni = np.abs(df["z_ml"].to_numpy() - df["z50"].to_numpy()) / (1.0 + df["z50"].to_numpy())
        m = (
            (~df["fail"].to_numpy(dtype=bool))
            & (df["z50"].to_numpy() >= 0.4)
            & (df["z50"].to_numpy() < 1.4)
            & (df["chi2_min"].to_numpy() < 12.5)
            & (df["odds"].to_numpy() >= 0.90)
            & (df["nband_opt"].to_numpy() >= 5)
            & (uni < 0.02)
            & (szn <= 0.030)
        )
        if m.any():
            sub = df.loc[m, ["row", "z16", "z50", "z84", "z_ml", "odds", "chi2_min", "nband", "nband_opt", "has_w1", "has_w2", "mref"]].copy()
            sub["szn"] = szn[m].astype(np.float32)
            loc_idx = offset + np.flatnonzero(m)
            sub["ra"] = np.asarray(ra_all[loc_idx], dtype=np.float32)
            sub["dec"] = np.asarray(dec_all[loc_idx], dtype=np.float32)
            sub["psfdepth_w1"] = np.asarray(psfdepth_w1_all[loc_idx], dtype=np.float32)
            sub["wise_matched"] = np.asarray(wise_matched_all[loc_idx], dtype=bool)
            sub["z50_opt"] = np.asarray(z50_opt_all[loc_idx], dtype=np.float32)
            sub["szn_opt"] = np.asarray(szn_opt_all[loc_idx], dtype=np.float32)
            kept.append(sub)
        offset += n_part

    cat = pd.concat(kept, ignore_index=True)
    out_cat = OUT_ROOT / "products" / "highz_unions_frostz_unwise_clean_z04_14.parquet"
    cat.to_parquet(out_cat, compression="zstd", index=False)
    os.chmod(out_cat, 0o640)
    print(f"Saved clean wide-field catalogue: {len(cat):,} rows -> {out_cat}", flush=True)

    # Downgrade UNIONS v2 survey properties NSIDE=1024 -> 256
    NSIDE_HI, NSIDE_LO = 1024, 256
    sp_cols = ["pix", "maglim", "seeing_T", "ebv_dust", "star_density", "sky_bg", "airmass"]
    sp = pd.read_parquet(SP_MAP_PATH, columns=sp_cols)
    pix_nest_hi = hp.ring2nest(NSIDE_HI, sp["pix"].to_numpy())
    sp["pix256"] = hp.nest2ring(NSIDE_LO, pix_nest_hi >> 4)
    sp256 = sp.groupby("pix256").agg(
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

    cat["pix256"] = hp.ang2pix(NSIDE_LO, cat["ra"].to_numpy(dtype=float), cat["dec"].to_numpy(dtype=float), lonlat=True, nest=False)
    # Add median PSFDEPTH_W1 per NSIDE=256 pixel from matched galaxies
    w1_depth_map = cat.loc[np.isfinite(cat["psfdepth_w1"]) & (cat["psfdepth_w1"] > 0)].groupby("pix256")["psfdepth_w1"].median()
    sp256["psfdepth_w1"] = w1_depth_map.reindex(sp256.index)

    active_pix = set(cat["pix256"].unique().tolist())
    sp256 = sp256[sp256.index.isin(active_pix)].copy()
    eff_area_deg2 = float((sp256["f_area"] * pix_area_deg2).sum())
    print(f"Active 5-band footprint: {len(sp256):,} NSIDE=256 pixels, eff_area = {eff_area_deg2:.1f} deg^2", flush=True)

    # Full density & comoving nbar table across all z bins and szn cuts
    density_table = {}
    for zlo, zhi in Z_BINS:
        bkey = f"{zlo:.1f}-{zhi:.1f}"
        vol = shell_volume_mpch3(zlo, zhi, eff_area_deg2, zg, chi_g)
        density_table[bkey] = {}
        for sz_cut in (0.015, 0.020, 0.025, 0.030):
            m = (cat["z50"] >= zlo) & (cat["z50"] < zhi) & (cat["szn"] <= sz_cut) & cat["pix256"].isin(sp256.index)
            n_g = int(m.sum())
            density_table[bkey][f"szn<={sz_cut:.3f}"] = {
                "n_gal": n_g,
                "sigma_deg2": round(n_g / eff_area_deg2, 2),
                "nbar_h3Mpc3": float(f"{n_g / vol:.4e}"),
                "has_w1_frac": round(float(cat.loc[m, "has_w1"].mean()), 4) if n_g else 0.0,
            }

    # Spatial uniformity audit for key high-z samples
    sample_defs = [
        ("z06_08_szn020", (cat["z50"] >= 0.6) & (cat["z50"] < 0.8) & (cat["szn"] <= 0.020)),
        ("z08_10_szn020", (cat["z50"] >= 0.8) & (cat["z50"] < 1.0) & (cat["szn"] <= 0.020)),
        ("z08_10_szn025", (cat["z50"] >= 0.8) & (cat["z50"] < 1.0) & (cat["szn"] <= 0.025)),
        ("z10_12_szn025", (cat["z50"] >= 1.0) & (cat["z50"] < 1.2) & (cat["szn"] <= 0.025)),
    ]
    sys_props = ["maglim", "seeing_T", "ebv_dust", "star_density", "sky_bg", "airmass", "psfdepth_w1"]
    uniformity = {"n_total_cat": int(len(cat)), "eff_area_deg2": round(eff_area_deg2, 1), "samples": {}}

    for sname, smask in sample_defs:
        sub = cat[smask]
        cnt = sub.groupby("pix256").size()
        szn_m = sub.groupby("pix256")["szn"].mean()
        dfp = sp256.copy()
        dfp["n_gal"] = cnt.reindex(dfp.index, fill_value=0).to_numpy()
        dfp["szn_mean"] = szn_m.reindex(dfp.index).to_numpy()
        dfp["dens"] = dfp["n_gal"] / (dfp["f_area"] * pix_area_deg2)
        mean_dens = float(dfp["n_gal"].sum() / eff_area_deg2)
        dfp["rel_dens"] = dfp["dens"] / max(mean_dens, 1e-12)

        sres = {"n_gal": int(dfp["n_gal"].sum()), "sigma_deg2": round(mean_dens, 2), "props": {}}
        for prop in sys_props:
            v = dfp[prop].to_numpy()
            ok = np.isfinite(v)
            if ok.sum() < 100:
                continue
            qs = np.percentile(v[ok], np.linspace(0, 100, 9))
            qs[0] -= 1e-6; qs[-1] += 1e-6
            b_x, b_rd, b_szn = [], [], []
            for bi in range(8):
                bm = ok & (v >= qs[bi]) & (v < qs[bi + 1])
                if bm.sum() < 10:
                    continue
                b_x.append(float(np.median(v[bm])))
                b_rd.append(float(np.average(dfp["rel_dens"].to_numpy()[bm], weights=dfp["f_area"].to_numpy()[bm])))
                ok_s = bm & np.isfinite(dfp["szn_mean"].to_numpy())
                b_szn.append(float(np.average(dfp["szn_mean"].to_numpy()[ok_s], weights=dfp["n_gal"].to_numpy()[ok_s])) if ok_s.any() else np.nan)
            b_rd = np.asarray(b_rd)
            b_szn = np.asarray(b_szn)
            sres["props"][prop] = {
                "x_med": [round(float(x), 4) for x in b_x],
                "rel_dens": [round(float(x), 4) for x in b_rd],
                "szn_mean": [round(float(x), 5) if np.isfinite(x) else None for x in b_szn],
                "dens_ptp_pct": round(float((np.nanmax(b_rd) - np.nanmin(b_rd)) * 100.0), 2),
                "szn_ptp_pct": round(float((np.nanmax(b_szn) - np.nanmin(b_szn)) / np.nanmean(b_szn) * 100.0), 2) if np.isfinite(b_szn).any() else None,
            }
        uniformity["samples"][sname] = sres
    return {"density_table": density_table, "uniformity": uniformity}


def make_figure(damping: dict, wf: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=150)

    # Panel A: D^2(k_par) for z=0.8-1.0 and z=1.0-1.2 (szn<=0.025)
    ax = axes[0, 0]
    for bkey, col in [("0.6-0.8", "#2ca02c"), ("0.8-1.0", "#1f77b4"), ("1.0-1.2", "#d62728")]:
        d8 = damping["ugrizz2_unwise"][bkey].get("szn<=0.025", {})
        d6 = damping["ugrizz2_only"][bkey].get("szn<=0.025", {})
        if "k_grid" in d8:
            ax.plot(d8["k_grid"], d8["d2_emp"], color=col, lw=2.2, label=f"z={bkey} +W1/W2 ($k_{{\\parallel,e}}={d8['kpar_e_emp_hMpc']:.3f}$)")
        if "k_grid" in d6:
            ax.plot(d6["k_grid"], d6["d2_emp"], color=col, lw=1.3, ls="--", alpha=0.6, label=f"z={bkey} opt-only ($k_{{\\parallel,e}}={d6['kpar_e_emp_hMpc']:.3f}$)")
    ax.axhline(np.exp(-1), color="k", ls=":", lw=1)
    ax.set_xlim(0, 0.08)
    ax.set_xlabel("$k_\\parallel$ [$h\\,\\mathrm{Mpc}^{-1}$]")
    ax.set_ylabel("Empirical radial damping $D^2(k_\\parallel)$")
    ax.set_title("3D full-shape radial survival ($\\sigma_{z,\\mathrm{norm}} \\leq 0.025$)")
    ax.legend(fontsize=7.8)
    ax.grid(alpha=0.25)

    # Panel B: Comoving n_bar across z = 0.6 - 1.4
    ax = axes[0, 1]
    z_mids = [0.5 * (a + b) for a, b in Z_BINS]
    for sz_cut, col, mk in [(0.015, "#9467bd", "^"), (0.020, "#1f77b4", "s"), (0.025, "#ff7f0e", "o"), (0.030, "#2ca02c", "d")]:
        ck = f"szn<={sz_cut:.3f}"
        nb = [wf["density_table"][f"{a:.1f}-{b:.1f}"][ck]["nbar_h3Mpc3"] for a, b in Z_BINS]
        ax.plot(z_mids, nb, marker=mk, lw=2.0, color=col, label=ck)
    ax.set_yscale("log")
    ax.axhline(1e-4, color="k", ls="--", lw=1, label="$\\bar{n} = 10^{-4}\\,h^3\\,\\mathrm{Mpc}^{-3}$")
    ax.set_xlabel("Photo-z bin centre $z_{50}$")
    ax.set_ylabel("Comoving density $\\bar{n}$ [$h^3\\,\\mathrm{Mpc}^{-3}$]")
    ax.set_title(f"Full-footprint UNIONS + unWISE comoving density ({wf['uniformity']['eff_area_deg2']:,.0f} deg$^2$)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25, which="both")

    # Panel C: Spatial uniformity of mean sigma_z_norm vs maglim & PSFDEPTH_W1
    ax = axes[1, 0]
    for sname, col, ls in [("z08_10_szn025", "#1f77b4", "-"), ("z10_12_szn025", "#d62728", "-")]:
        s = wf["uniformity"]["samples"][sname]["props"]
        for prop, mk, lab_p in [("maglim", "o", "UNIONS maglim"), ("psfdepth_w1", "s", "unWISE PSFDEPTH_W1")]:
            if prop in s:
                y = np.asarray(s[prop]["szn_mean"], dtype=float)
                y_norm = y / np.nanmean(y)
                x_pct = np.linspace(6.25, 93.75, len(y))
                ax.plot(x_pct, y_norm, marker=mk, ls=ls if prop == "maglim" else "--", color=col, lw=1.8, label=f"{sname} vs {lab_p}")
    ax.axhline(1.0, color="k", ls=":", lw=1)
    ax.set_ylim(0.90, 1.10)
    ax.set_xlabel("Survey property quantile [%]")
    ax.set_ylabel("$\\langle\\sigma_{z,\\mathrm{norm}}\\rangle / \\overline{\\sigma}_{z,\\mathrm{norm}}$")
    ax.set_title("Spatial uniformity of radial precision vs optical & unWISE depth")
    ax.legend(fontsize=7.8)
    ax.grid(alpha=0.25)

    # Panel D: 2D galaxy overdensity vs maglim, ebv_dust, psfdepth_w1 for z=0.8-1.0 & 1.0-1.2
    ax = axes[1, 1]
    for sname, ls in [("z08_10_szn025", "-"), ("z10_12_szn025", "--")]:
        s = wf["uniformity"]["samples"][sname]["props"]
        for prop, col in [("maglim", "#1f77b4"), ("ebv_dust", "#2ca02c"), ("psfdepth_w1", "#d62728")]:
            if prop in s:
                y = np.asarray(s[prop]["rel_dens"], dtype=float)
                x_pct = np.linspace(6.25, 93.75, len(y))
                ax.plot(x_pct, y, ls=ls, color=col, lw=1.8, label=f"{sname}: {prop} ({s[prop]['dens_ptp_pct']:.0f}% ptp)")
    ax.axhline(1.0, color="k", ls=":", lw=1)
    ax.set_xlabel("Survey property quantile [%]")
    ax.set_ylabel("Relative 2D galaxy density $n / \\bar{n}$")
    ax.set_title("2D density systematics (requires standard 2D imaging weights)")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    out_fig = OUT_ROOT / "figures" / "clustering_3d_and_uniformity_unwise.png"
    fig.savefig(out_fig)
    plt.close(fig)
    print(f"Saved 3D & uniformity figure -> {out_fig}", flush=True)


def main() -> None:
    zg, chi_g = build_chi_interp()
    damping = compute_radial_damping(zg, chi_g)
    wf = extract_widefield_and_audit(zg, chi_g)
    payload = {"radial_damping": damping, "widefield": wf}
    out_json = OUT_ROOT / "products" / "widefield_3d_and_uniformity_unwise.json"
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"Saved 3D & uniformity JSON -> {out_json}", flush=True)
    make_figure(damping, wf)


if __name__ == "__main__":
    main()
