#!/usr/bin/env python3
"""Survey multi-band catalogues & map the Pareto frontier for a high-z sigma_NMAD ~ 0.01 frostz sample.

Evaluates on Nibi:
  1. UNIONS DR6 ugrizz2 frostz (p3_deep_akl_mix50) on held-out spec.npz (all + deep-field)
     and unbiased wide-field phot_learnt_mix50 (300k draw of 191.0M galaxies over 4,861 deg^2).
  2. Systematic Pareto grid over posterior width sigma_z_norm, chi2_min, odds, nband, and
     unimodality |z_ml - z50|/(1+z50) (no harsh magnitude prior) across z = 0.4 - 1.5.
  3. Direct head-to-head comparison against PhotoPipe BPZ Z_B on identical objects.
  4. LSx v0.92 (SPHEREx 102-ch + Legacy griz, r < 20.55) high-z extension (z = 0.4 - 0.8)
     matched to UNIONS DR6 spec-z truth and counted over the UNIONS Northern sky.

Outputs JSON tables and summary figures to /project/6001537/cmurray/highz_frostz_sample/.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.integrate import quad
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ZSED_ROOT = Path("/project/6001537/cmurray/zsed_unions")
LSX_PARQUET = Path("/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92/LSx_v0.92.parquet")
OUT_ROOT = Path("/project/6001537/cmurray/highz_frostz_sample")
PROD_DIR = OUT_ROOT / "products"
FIG_DIR = OUT_ROOT / "figures"
PROD_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# UNIONS v2 bound-9 totals (4,861 deg^2, 191,016,178 rows; phot_learnt_mix50 is 300k uniform draw)
N_BOUND9_TOTAL = 191_016_178
AREA_UNIONS_DEG2 = 4861.0
AREA_LSX_UNIONS_DEG2 = 4099.3  # LSx v0.92 x UNIONS v2 overlap from joint forecast

# Flat LCDM (Planck18) for comoving volume per deg^2 in (Mpc/h)^3
OMEGA_M = 0.315
C_H0_MPCH = 2997.92458  # c / (100 km/s/Mpc) in Mpc/h


def comoving_dist_mpch(z: float) -> float:
    val, _ = quad(lambda zp: 1.0 / np.sqrt(OMEGA_M * (1.0 + zp) ** 3 + (1.0 - OMEGA_M)), 0.0, z)
    return C_H0_MPCH * val


def shell_vol_per_deg2_mpch3(z1: float, z2: float) -> float:
    """Comoving volume of a redshift shell [z1, z2] per deg^2 in (Mpc/h)^3."""
    chi1 = comoving_dist_mpch(z1)
    chi2 = comoving_dist_mpch(z2)
    sr_per_deg2 = (np.pi / 180.0) ** 2
    return (sr_per_deg2 / 3.0) * (chi2**3 - chi1**3)


def photoz_metrics(z_est: np.ndarray, z_true: np.ndarray) -> dict:
    ok = np.isfinite(z_est) & np.isfinite(z_true)
    n = int(ok.sum())
    if n < 20:
        return {"n": n}
    dz = (z_est[ok] - z_true[ok]) / (1.0 + z_true[ok])
    med = float(np.median(dz))
    nmad = float(1.4826 * np.median(np.abs(dz - med)))
    sig68 = float(0.5 * (np.percentile(dz, 84) - np.percentile(dz, 16)))
    eta05 = float(np.mean(np.abs(dz) > 0.05))
    eta10 = float(np.mean(np.abs(dz) > 0.10))
    eta15 = float(np.mean(np.abs(dz) > 0.15))
    return {
        "n": n,
        "sigma_nmad": round(nmad, 5),
        "sigma_68": round(sig68, 5),
        "median_dz": round(med, 5),
        "eta_0p05": round(eta05, 5),
        "eta_0p10": round(eta10, 5),
        "eta_0p15": round(eta15, 5),
    }


def load_unions_val() -> pd.DataFrame:
    spec = np.load(ZSED_ROOT / "data" / "spec.npz", allow_pickle=True)
    zt_all = spec["z_true"].astype(float)
    ok_all = spec["ok"].astype(bool)
    pop_all = spec["pop"].astype(str)
    srv_all = spec["survey"].astype(str)
    base = (
        (spec["split"] == "val")
        & np.isin(pop_all, ("desi", "deep", "other"))
        & (zt_all >= 0.01)
        & (zt_all < 3.0)
        & (ok_all.sum(1) >= 3)
        & (spec["mask_flag"] == 0)
        & (srv_all != "none")
    )
    rows = np.flatnonzero(base)
    df = pd.read_parquet(ZSED_ROOT / "bank" / "p3_deep_akl" / "fits" / "spec_learnt_mix50.parquet")
    df = df.set_index("row").reindex(rows)
    df["z_true"] = zt_all[rows]
    df["pop"] = pop_all[rows]
    df["survey"] = srv_all[rows]
    df["ra"] = spec["ra"][rows].astype(float)
    df["dec"] = spec["dec"][rows].astype(float)
    df["Z_B"] = spec["Z_B"][rows].astype(float)
    df["ODDS_BPZ"] = spec["ODDS"][rows].astype(float)
    df["szn"] = (df["z84"] - df["z16"]) / (2.0 * (1.0 + df["z50"]))
    df["unimod"] = np.abs(df["z_ml"] - df["z50"]) / (1.0 + df["z50"])
    # Band presence flags: u=0, g=1, r=2, i=3, z=4, z2=5
    for idx_b, b in enumerate(("u", "g", "r", "i", "z", "z2")):
        df[f"has_{b}"] = ok_all[rows, idx_b]
    return df


def load_unions_phot() -> tuple[pd.DataFrame, float]:
    df = pd.read_parquet(ZSED_ROOT / "bank" / "p3_deep_akl" / "fits" / "phot_learnt_mix50.parquet")
    df["szn"] = (df["z84"] - df["z16"]) / (2.0 * (1.0 + df["z50"]))
    df["unimod"] = np.abs(df["z_ml"] - df["z50"]) / (1.0 + df["z50"])
    scale_deg2 = (N_BOUND9_TOTAL / len(df)) / AREA_UNIONS_DEG2
    return df, scale_deg2


def benchmark_lsx_highz(val_df: pd.DataFrame) -> dict:
    """Stream LSx v0.92, count galaxies at z>=0.4 in Dec>=30 (UNIONS North), and match to held-out spec-z."""
    print("Streaming LSx v0.92 for high-z counts and spec-z match...", flush=True)
    # Build 3D unit-sphere KDTree on val_df at z_true >= 0.30 (avoid edge truncation)
    vsub = val_df[val_df["z_true"] >= 0.25].reset_index(drop=True)
    ra_v = np.deg2rad(vsub["ra"].to_numpy())
    dec_v = np.deg2rad(vsub["dec"].to_numpy())
    xyz_v = np.column_stack([np.cos(dec_v) * np.cos(ra_v), np.cos(dec_v) * np.sin(ra_v), np.sin(dec_v)])
    tree = cKDTree(xyz_v)
    max_chord = 2.0 * np.sin(np.deg2rad(1.0 / 3600.0) / 2.0)  # 1 arcsec

    bins = [(0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.4, 0.6), (0.6, 0.8)]
    szn_cuts = [0.0429, 0.020, 0.015, 0.010, 0.008]
    # Approximate UNIONS Northern sky box for density scaling: Dec >= 30, |b| > 20 -> measure exact area from LSx Dec>=30 footprint
    # Better: use LSx_v0.92 Dec>=30 & RA in UNIONS range OR scale from LSx all-sky (~20,000 deg^2) and UNIONS overlap (4,099.3 deg^2)
    counts_allsky = np.zeros((len(bins), len(szn_cuts)), dtype=np.int64)
    counts_dec30 = np.zeros((len(bins), len(szn_cuts)), dtype=np.int64)

    matched_rows = []
    pf = pq.ParquetFile(LSX_PARQUET)
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(
            i, columns=["ra", "dec", "mag_r", "list", "z_est", "z_ml", "odds", "sigma_z_norm", "zq_fit", "is_star_v4"]
        ).to_pandas()
        m = t["zq_fit"].to_numpy() & (~t["is_star_v4"].to_numpy()) & np.isin(t["list"].to_numpy(), [0, 1, 4]) & (t["z_est"].to_numpy() >= 0.35)
        if not m.any():
            continue
        t = t[m]
        z = t["z_est"].to_numpy()
        dec = t["dec"].to_numpy()
        szn = t["sigma_z_norm"].to_numpy()
        for bi, (z1, z2) in enumerate(bins):
            mz = (z >= z1) & (z < z2)
            if not mz.any():
                continue
            for si, sc in enumerate(szn_cuts):
                ms = mz & (szn <= sc)
                counts_allsky[bi, si] += int(ms.sum())
                counts_dec30[bi, si] += int((ms & (dec >= 30.0)).sum())

        # Match Dec >= 28 to UNIONS val spec-z
        mn = dec >= 28.0
        if mn.any():
            tn = t[mn]
            ra_l = np.deg2rad(tn["ra"].to_numpy())
            dec_l = np.deg2rad(tn["dec"].to_numpy())
            xyz_l = np.column_stack([np.cos(dec_l) * np.cos(ra_l), np.cos(dec_l) * np.sin(ra_l), np.sin(dec_l)])
            dist, idx = tree.query(xyz_l, distance_upper_bound=max_chord)
            hit = np.isfinite(dist) & (idx < len(vsub))
            if hit.any():
                sub = tn.iloc[np.flatnonzero(hit)].copy()
                sub["z_true"] = vsub["z_true"].to_numpy()[idx[hit]]
                sub["pop"] = vsub["pop"].to_numpy()[idx[hit]]
                sub["z50_unions"] = vsub["z50"].to_numpy()[idx[hit]]
                sub["szn_unions"] = vsub["szn"].to_numpy()[idx[hit]]
                matched_rows.append(sub)

    mdf = pd.concat(matched_rows, ignore_index=True) if matched_rows else pd.DataFrame()
    print(f"LSx v0.92 matched to UNIONS held-out val spec-z (z_est>=0.35): {len(mdf):,}", flush=True)

    # Effective LSx area: ~20,000 deg^2 all-sky, ~5,500 deg^2 at Dec>=30 (we report exact counts & all-sky density / 20000)
    AREA_LSX_ALLSKY = 20000.0
    res = {"n_matched_val": int(len(mdf)), "bins": {}}
    for bi, (z1, z2) in enumerate(bins):
        bkey = f"{z1:.1f}-{z2:.1f}"
        vol = shell_vol_per_deg2_mpch3(z1, z2)
        res["bins"][bkey] = {}
        for si, sc in enumerate(szn_cuts):
            n_all = int(counts_allsky[bi, si])
            n_d30 = int(counts_dec30[bi, si])
            dens_deg2 = n_all / AREA_LSX_ALLSKY
            nbar_mpch3 = dens_deg2 / vol
            sm = mdf[(mdf["z_est"] >= z1) & (mdf["z_est"] < z2) & (mdf["sigma_z_norm"] <= sc)]
            met = photoz_metrics(sm["z_est"].to_numpy(), sm["z_true"].to_numpy()) if len(sm) else {"n": 0}
            # Also check matched UNIONS frostz on exact same LSx galaxies
            met_u = photoz_metrics(sm["z50_unions"].to_numpy(), sm["z_true"].to_numpy()) if len(sm) else {"n": 0}
            res["bins"][bkey][f"szn<={sc:.4f}"] = {
                "n_allsky": n_all,
                "n_dec30": n_d30,
                "sigma_deg2": round(dens_deg2, 2),
                "nbar_h3Mpc3": float(f"{nbar_mpch3:.3e}"),
                "lsx_val": met,
                "unions_on_same": met_u,
            }
    return res


def run_pareto_unions(val_df: pd.DataFrame, phot_df: pd.DataFrame, scale_deg2: float) -> dict:
    """Compute Pareto frontier across (sigma_z_norm, chi2_min, odds, nband, unimod) in redshift bins."""
    z_bins = [(0.4, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.2), (1.2, 1.5)]
    szn_grid = [0.012, 0.014, 0.015, 0.016, 0.018, 0.020, 0.022, 0.025, 0.030, 0.040, 0.100]

    # Define named quality tiers (no harsh magnitude cuts)
    tiers = {
        "raw_szn_only": lambda d: (~d["fail"]),
        "clean_chi2_9p5": lambda d: (~d["fail"]) & (d["chi2_min"] < 9.5) & (d["odds"] >= 0.90) & (d["nband"] >= 5) & (d["unimod"] < 0.02),
        "strict_chi2_9p0_6band": lambda d: (~d["fail"]) & (d["chi2_min"] < 9.0) & (d["odds"] >= 0.95) & (d["nband"] >= 6) & (d["unimod"] < 0.015),
        "relaxed_chi2_10p5_4band": lambda d: (~d["fail"]) & (d["chi2_min"] < 10.5) & (d["odds"] >= 0.85) & (d["nband"] >= 4) & (d["unimod"] < 0.025),
    }

    out = {"scale_deg2_per_phot_row": scale_deg2, "tiers": {}}
    for tname, tfn in tiers.items():
        vmask = tfn(val_df)
        pmask = tfn(phot_df)
        out["tiers"][tname] = {}
        for z1, z2 in z_bins:
            bkey = f"{z1:.1f}-{z2:.1f}"
            vol = shell_vol_per_deg2_mpch3(z1, z2)
            vbin = val_df[vmask & (val_df["z50"] >= z1) & (val_df["z50"] < z2)]
            pbin = phot_df[pmask & (phot_df["z50"] >= z1) & (phot_df["z50"] < z2)]
            rows = []
            for sc in szn_grid:
                vs = vbin[vbin["szn"] <= sc]
                ps = pbin[pbin["szn"] <= sc]
                dens = float(len(ps) * scale_deg2)
                nbar = dens / vol
                m_all = photoz_metrics(vs["z50"].to_numpy(), vs["z_true"].to_numpy())
                vs_d = vs[vs["pop"] == "deep"]
                m_deep = photoz_metrics(vs_d["z50"].to_numpy(), vs_d["z_true"].to_numpy())
                # Head-to-head BPZ on exact same objects
                vs_bpz = vs[vs["Z_B"] > 0]
                m_bpz = photoz_metrics(vs_bpz["Z_B"].to_numpy(), vs_bpz["z_true"].to_numpy())
                rows.append({
                    "szn_max": sc,
                    "sigma_deg2": round(dens, 2),
                    "nbar_h3Mpc3": float(f"{nbar:.3e}"),
                    "n_phot_draw": int(len(ps)),
                    "med_mref": round(float(ps["mref"].median()), 3) if len(ps) else None,
                    "val_all": m_all,
                    "val_deep": m_deep,
                    "bpz_same": m_bpz,
                })
            out["tiers"][tname][bkey] = rows
    return out


def make_pareto_figure(unions_res: dict, lsx_res: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=160)
    z_bins = [("0.4-0.6", "z ∈ [0.4, 0.6)"), ("0.6-0.8", "z ∈ [0.6, 0.8)"), ("0.8-1.0", "z ∈ [0.8, 1.0)"), ("1.0-1.2", "z ∈ [1.0, 1.2)")]
    colors = {"clean_chi2_9p5": "#1b6ca8", "strict_chi2_9p0_6band": "#0d3b66", "relaxed_chi2_10p5_4band": "#4ea8de", "raw_szn_only": "#b56576"}
    labels = {
        "clean_chi2_9p5": "UNIONS ugrizz2 (χ²<9.5, odds≥0.90, ≥5 bands)",
        "strict_chi2_9p0_6band": "UNIONS ugrizz2 strict (χ²<9.0, odds≥0.95, 6 bands)",
        "relaxed_chi2_10p5_4band": "UNIONS ugrizz2 relaxed (χ²<10.5, odds≥0.85, ≥4 bands)",
        "raw_szn_only": "UNIONS ugrizz2 raw σ_z cut only (no χ² clean)",
    }

    for ax, (bkey, title) in zip(axes.flat, z_bins):
        # Forecast sweet-spot band
        ax.axhspan(0.005, 0.010, color="#2a9d8f", alpha=0.10, label="Forecast target σ_NMAD ∈ [0.005, 0.010]" if bkey == "0.4-0.6" else None)
        ax.axvspan(3e-4, 1e-3, color="#e9c46a", alpha=0.15, label="Shot-noise knee n̄ ∈ [3×10⁻⁴, 10⁻³]" if bkey == "0.4-0.6" else None)

        for tname in ("raw_szn_only", "relaxed_chi2_10p5_4band", "clean_chi2_9p5", "strict_chi2_9p0_6band"):
            rows = unions_res["tiers"][tname][bkey]
            xs, ys, etas = [], [], []
            for r in rows:
                if r["nbar_h3Mpc3"] > 0 and "sigma_nmad" in r["val_all"]:
                    xs.append(r["nbar_h3Mpc3"])
                    ys.append(r["val_all"]["sigma_nmad"])
                    etas.append(r["val_all"]["eta_0p10"])
            if xs:
                ls = "--" if tname == "raw_szn_only" else "-"
                ax.plot(xs, ys, ls=ls, marker="o", ms=4.5, lw=1.8, color=colors[tname], label=labels[tname] if bkey == "0.4-0.6" else None)
                if tname == "clean_chi2_9p5":
                    for x, y, e in zip(xs, ys, etas):
                        if y < 0.032:
                            ax.annotate(f"{e*100:.1f}%", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7.5, color="#1b6ca8")

        # Overlay LSx v0.92 if available in this bin
        if bkey in lsx_res["bins"]:
            lxs, lys = [], []
            for k, v in lsx_res["bins"][bkey].items():
                if v["nbar_h3Mpc3"] > 0 and "sigma_nmad" in v["lsx_val"]:
                    lxs.append(v["nbar_h3Mpc3"])
                    lys.append(v["lsx_val"]["sigma_nmad"])
            if lxs:
                ax.plot(lxs, lys, "-s", ms=6, lw=2.0, color="#e76f51", label="LSx v0.92 (SPHEREx+griz, r<20.55)" if bkey == "0.4-0.6" else None)

        ax.set_xscale("log")
        ax.set_xlim(5e-6, 5e-3)
        ax.set_ylim(0.004, 0.036)
        ax.axhline(0.010, color="#264653", ls=":", lw=1.0)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel(r"Comoving density $\bar{n}$ [$h^3\,\mathrm{Mpc}^{-3}$]")
        ax.set_ylabel(r"$\sigma_{\mathrm{NMAD}}$ [held-out spec-$z$]")
        ax.grid(True, which="both", alpha=0.25)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=2, fontsize=8.8, frameon=True, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Pareto Frontier: UNIONS DR6 frostz (ugrizz2) vs LSx v0.92 (SPHEREx+griz) — labels show η(|Δz|>0.10)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.09, 1, 0.96])
    fig.savefig(FIG_DIR / "pareto_frontier_unions_vs_lsx.png", dpi=160)
    plt.close(fig)


def main() -> None:
    print("Loading UNIONS held-out val & phot_learnt_mix50...", flush=True)
    val_df = load_unions_val()
    phot_df, scale_deg2 = load_unions_phot()
    print(f"Loaded val_df: {len(val_df):,} rows (deep: {(val_df['pop']=='deep').sum():,}), phot_df: {len(phot_df):,} rows", flush=True)

    unions_res = run_pareto_unions(val_df, phot_df, scale_deg2)
    lsx_res = benchmark_lsx_highz(val_df)

    summary = {"unions_pareto": unions_res, "lsx_highz": lsx_res}
    out_json = PROD_DIR / "pareto_unions_and_lsx.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved {out_json}", flush=True)

    make_pareto_figure(unions_res, lsx_res)
    print(f"Saved {FIG_DIR / 'pareto_frontier_unions_vs_lsx.png'}", flush=True)

    # Print concise headline table
    print("\n=== HEADLINE: UNIONS ugrizz2 clean_chi2_9p5 (chi2<9.5, odds>=0.90, nband>=5, unimod<0.02) ===")
    for bkey in ("0.4-0.6", "0.6-0.8", "0.8-1.0", "1.0-1.2"):
        print(f"-- z in [{bkey}) --")
        for r in unions_res["tiers"]["clean_chi2_9p5"][bkey]:
            if r["szn_max"] in (0.015, 0.018, 0.020, 0.025, 0.030):
                va = r["val_all"]
                vd = r["val_deep"]
                vb = r["bpz_same"]
                if "sigma_nmad" not in va:
                    continue
                dstr = f"deep={vd['sigma_nmad']:.4f}/{vd['eta_0p10']*100:.1f}%({vd['n']})" if "sigma_nmad" in vd else f"deep(N={vd['n']})"
                bstr = f"bpz={vb['sigma_nmad']:.4f}/{vb['eta_0p10']*100:.1f}%" if "sigma_nmad" in vb else ""
                print(
                    f"  szn<={r['szn_max']:.3f}: {r['sigma_deg2']:6.1f}/deg2 (nbar={r['nbar_h3Mpc3']:.2e}) "
                    f"nmad={va['sigma_nmad']:.4f} eta10={va['eta_0p10']*100:4.2f}% eta05={va['eta_0p05']*100:4.2f}% "
                    f"mref={r['med_mref']} | {dstr} | {bstr}"
                )

    print("\n=== HEADLINE: LSx v0.92 (SPHEREx + Legacy griz, r < 20.55) ===")
    for bkey in ("0.4-0.5", "0.5-0.6", "0.6-0.7", "0.7-0.8", "0.4-0.6", "0.6-0.8"):
        for sc in ("szn<=0.0429", "szn<=0.0150", "szn<=0.0100"):
            v = lsx_res["bins"][bkey][sc]
            lv = v["lsx_val"]
            uv = v["unions_on_same"]
            if "sigma_nmad" in lv:
                print(
                    f"  z=[{bkey}) {sc}: {v['sigma_deg2']:6.1f}/deg2 (nbar={v['nbar_h3Mpc3']:.2e}) "
                    f"LSx nmad={lv['sigma_nmad']:.4f} eta10={lv['eta_0p10']*100:4.2f}% (N={lv['n']}) "
                    f"| UNIONS-same nmad={uv.get('sigma_nmad','-')}"
                )


if __name__ == "__main__":
    main()
