#!/usr/bin/env python3
"""River 2 Wave 2: Two-tier lens n(z) calibration (SOM + DESI WZ), magnification alpha_mag,
full-sky phot_full completeness correction, and NSIDE=1024 imaging-systematics weights.

Strictly framed for 3x2pt & catalogue understanding (respects eddy-around-cosmic-shear-nz).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ZSED_ROOT = Path("/project/6001537/cmurray/zsed_unions")
LSX_MATCHED = Path("/project/6001537/cmurray/zsed_vs_bpz/products/matched.parquet")
LSX_NZ_CSV = Path(
    "/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92/LSx_v0.92_nz_r2.csv"
)
SURVEY_PROPS = Path(
    "/project/6001537/cmurray/holiday_watershed/data/unions_v2_survey_properties_nside1024.parquet"
)
OUT_DIR = Path("/project/6001537/cmurray/holiday_watershed/river2")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")

AREA_UNIONS_DEG2 = 4861.0
ARCMIN2_PER_DEG2 = 3600.0
N_BOUND9_TOTAL = 191_016_178

BIN_EDGES_5 = np.array([0.20, 0.33, 0.46, 0.59, 0.72, 0.85])
BIN_EDGES_8 = np.array([0.20, 0.28, 0.36, 0.44, 0.52, 0.60, 0.68, 0.76, 0.84])
LSX_EDGES_3 = np.array([0.05, 0.20, 0.35, 0.50])


def flux_to_mag(f: np.ndarray, ok: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(
            ok & (f > 0), 23.9 - 2.5 * np.log10(np.maximum(f, 1e-30)), np.nan
        )


def ang2pix_ring(nside: int, ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Exact Gorski+2005 HEALPix RING pixel index from (ra_deg, dec_deg)."""
    theta = np.deg2rad(90.0 - dec_deg)
    phi = np.deg2rad(np.mod(ra_deg, 360.0))
    z = np.cos(theta)
    za = np.abs(z)
    tt = np.mod(phi, 2.0 * np.pi) / (0.5 * np.pi)  # in [0, 4)

    pix = np.empty(len(z), dtype=np.int64)
    eq = za <= (2.0 / 3.0)
    if np.any(eq):
        temp1 = nside * (0.5 + tt[eq])
        temp2 = nside * z[eq] * 0.75
        jp = np.floor(temp1 - temp2).astype(np.int64)
        jm = np.floor(temp1 + temp2).astype(np.int64)
        ir = nside + 1 + jp - jm  # in [1, 2*nside+1]
        kshift = 1 - (ir & 1)
        ip = (jp + jm - nside + kshift + 1) // 2
        ip = np.mod(ip, 4 * nside)
        pix[eq] = 2 * nside * (nside - 1) + (ir - 1) * 4 * nside + ip

    pol = ~eq
    if np.any(pol):
        tp = tt[pol] - np.floor(tt[pol])
        tmp = nside * np.sqrt(3.0 * (1.0 - za[pol]))
        jp = np.floor(tp * tmp).astype(np.int64)
        jm = np.floor((1.0 - tp) * tmp).astype(np.int64)
        ir = jp + jm + 1
        ip = np.floor(tt[pol] * ir).astype(np.int64)
        ip = np.mod(ip, 4 * ir)
        north = z[pol] > 0
        p_pol = np.empty_like(ir)
        p_pol[north] = 2 * ir[north] * (ir[north] - 1) + ip[north]
        p_pol[~north] = (
            12 * nside * nside - 2 * ir[~north] * (ir[~north] + 1) + ip[~north]
        )
        pix[pol] = p_pol
    return pix


def build_color_features(
    f: np.ndarray,
    ok: np.ndarray,
    ref_med: np.ndarray | None = None,
    ref_std: np.ndarray | None = None,
):
    """Build 6D standardized feature matrix [u-g, g-r, r-i, i-z, z-z2, i_mag]."""
    m = flux_to_mag(f, ok)
    cols = np.column_stack(
        [
            m[:, 0] - m[:, 1],
            m[:, 1] - m[:, 2],
            m[:, 2] - m[:, 3],
            m[:, 3] - m[:, 4],
            m[:, 4] - m[:, 5],
            m[:, 3],
        ]
    )
    # Clip extreme outlier colors to [-3, 6]
    cols[:, :5] = np.clip(cols[:, :5], -3.0, 6.0)
    if ref_med is None:
        ref_med = np.nanmedian(cols, axis=0)
        filled = np.where(np.isfinite(cols), cols, ref_med[None, :])
        ref_std = np.maximum(np.nanstd(filled, axis=0), 1e-3)
    else:
        filled = np.where(np.isfinite(cols), cols, ref_med[None, :])
    X = (filled - ref_med[None, :]) / ref_std[None, :]
    return X, ref_med, ref_std


def train_batch_som(
    X: np.ndarray,
    grid_shape: tuple[int, int] = (20, 20),
    n_epochs: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """Fast vectorized batch Kohonen SOM on (N, D) -> codebooks (M, D)."""
    rng = np.random.default_rng(seed)
    gh, gw = grid_shape
    M = gh * gw
    D = X.shape[1]
    idx = rng.choice(len(X), size=M, replace=False)
    W = X[idx].copy()

    gy, gx = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    coords = np.column_stack([gy.ravel(), gx.ravel()]).astype(float)
    d2_grid = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1)  # (M, M)

    # Subsample up to 80k points for fast training
    if len(X) > 80_000:
        X_tr = X[rng.choice(len(X), size=80_000, replace=False)]
    else:
        X_tr = X

    x2 = np.sum(X_tr**2, axis=1, keepdims=True)
    for ep in range(n_epochs):
        sigma = 4.0 * (0.6 / 4.0) ** (ep / max(n_epochs - 1, 1))
        H = np.exp(-0.5 * d2_grid / (sigma**2))  # (M, M)

        # Assign BMUs in chunks to keep RAM modest
        bmu = np.empty(len(X_tr), dtype=np.int32)
        w2 = np.sum(W**2, axis=1)[None, :]
        for s in range(0, len(X_tr), 10_000):
            e = min(s + 10_000, len(X_tr))
            dist2 = x2[s:e] + w2 - 2.0 * (X_tr[s:e] @ W.T)
            bmu[s:e] = np.argmin(dist2, axis=1)

        # Batch update
        counts = np.bincount(bmu, minlength=M).astype(float)
        sums = np.zeros((M, D), dtype=float)
        np.add.at(sums, bmu, X_tr)
        num = H @ sums
        den = (H @ counts)[:, None]
        W = np.where(den > 1e-8, num / np.maximum(den, 1e-8), W)
    return W


def assign_som_bmu(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    bmu = np.empty(len(X), dtype=np.int32)
    w2 = np.sum(W**2, axis=1)[None, :]
    for s in range(0, len(X), 20_000):
        e = min(s + 20_000, len(X))
        x2 = np.sum(X[s:e] ** 2, axis=1, keepdims=True)
        dist2 = x2 + w2 - 2.0 * (X[s:e] @ W.T)
        bmu[s:e] = np.argmin(dist2, axis=1)
    return bmu


def audit_phot_full() -> dict:
    """Stream all 191M rows of phot_full to measure full-sky i-band completeness & alpha_mag."""
    print("Auditing full-sky phot_full (191M objects, chunked memmap)...", flush=True)
    pf = ZSED_ROOT / "data" / "phot_full"
    f_mm = np.load(pf / "f.npy", mmap_mode="r")
    ok_mm = np.load(pf / "ok.npy", mmap_mode="r")
    zb_mm = np.load(pf / "Z_B.npy", mmap_mode="r")
    odds_mm = np.load(pf / "ODDS.npy", mmap_mode="r")

    N = f_mm.shape[0]
    chunk = 10_000_000
    n_ok3 = 0
    n_has_i = 0
    n_i_cut = 0
    n_i_cut_plus = 0
    n_i_cut_minus = 0
    dkappa = 0.01
    dm = 2.5 * np.log10(1.0 + 2.0 * dkappa)  # ~0.02150 mag

    # Also measure per-BPZ-bin full-sky alpha_mag as a cross-check
    bpz_bin_n = np.zeros(len(BIN_EDGES_5) - 1, dtype=np.int64)
    bpz_bin_np = np.zeros(len(BIN_EDGES_5) - 1, dtype=np.int64)
    bpz_bin_nm = np.zeros(len(BIN_EDGES_5) - 1, dtype=np.int64)

    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        ok = np.asarray(ok_mm[s:e])
        fi = np.asarray(f_mm[s:e, 3], dtype=np.float64)
        zb = np.asarray(zb_mm[s:e], dtype=np.float64)
        od = np.asarray(odds_mm[s:e], dtype=np.float64)

        ok3 = ok.sum(axis=1) >= 3
        has_i = ok[:, 3] & (fi > 0)
        n_ok3 += int(ok3.sum())
        n_has_i += int((ok3 & has_i).sum())

        mi = np.where(has_i, 23.9 - 2.5 * np.log10(np.maximum(fi, 1e-30)), np.nan)
        m0 = ok3 & (mi > 17.5) & (mi < 22.5)
        mp = ok3 & (mi - dm > 17.5) & (mi - dm < 22.5)
        mm = ok3 & (mi + dm > 17.5) & (mi + dm < 22.5)
        n_i_cut += int(m0.sum())
        n_i_cut_plus += int(mp.sum())
        n_i_cut_minus += int(mm.sum())

        # Per-bin BPZ alpha_mag on full sky (odds >= 0.7)
        for bi in range(len(BIN_EDGES_5) - 1):
            in_z = (zb >= BIN_EDGES_5[bi]) & (zb < BIN_EDGES_5[bi + 1]) & (od >= 0.7)
            bpz_bin_n[bi] += int((m0 & in_z).sum())
            bpz_bin_np[bi] += int((mp & in_z).sum())
            bpz_bin_nm[bi] += int((mm & in_z).sum())

    # d ln N / d kappa = (N(+dk) - N(-dk)) / (2 * dkappa * N0) = 2 * (alpha_mag - 1)
    # Wait: flux magnification increases N(m < m_lim) by +2*alpha_mag*dkappa, while area dilution
    # decreases surface density by -2*dkappa; hence d ln n_obs / d kappa = 2*(alpha_mag - 1).
    # From pure flux perturbation of catalogue counts N(f*(1+2dk)): d ln N_cat / d kappa = 2 * alpha_mag!
    dlnN_dkappa_all = (n_i_cut_plus - n_i_cut_minus) / (2.0 * dkappa * max(n_i_cut, 1))
    alpha_all = 0.5 * dlnN_dkappa_all

    alpha_bpz_bins = []
    for bi in range(len(BIN_EDGES_5) - 1):
        dln = (bpz_bin_np[bi] - bpz_bin_nm[bi]) / (2.0 * dkappa * max(bpz_bin_n[bi], 1))
        alpha_bpz_bins.append(round(float(0.5 * dln), 4))

    return {
        "n_total": int(N),
        "n_ok3": int(n_ok3),
        "frac_ok3": round(n_ok3 / N, 5),
        "n_ok3_has_i": int(n_has_i),
        "frac_has_i_given_ok3": round(n_has_i / max(n_ok3, 1), 5),
        "n_i_17p5_22p5": int(n_i_cut),
        "frac_i_17p5_22p5": round(n_i_cut / N, 5),
        "alpha_mag_full_i22p5": round(float(alpha_all), 4),
        "alpha_mag_bpz_5bins_fullsky": alpha_bpz_bins,
    }


def som_nz_calibration(phot_full_stats: dict) -> tuple[dict, pd.DataFrame]:
    """Train 20x20 SOM on wide-field frostz DeepOpt, calibrate n(z) & alpha_mag for 5-bin and 8-bin schemes."""
    print(
        "Running color-space SOM n(z) calibration & magnification alpha_mag...",
        flush=True,
    )
    spec = np.load(ZSED_ROOT / "data" / "spec.npz", allow_pickle=True)
    zt_all = spec["z_true"].astype(float)
    f_all = spec["f"].astype(float)
    ok_all = spec["ok"].astype(bool)
    zb_all = spec["Z_B"].astype(float)
    pop_all = spec["pop"].astype(str)
    c16_all = spec["c16"].astype(int)

    base = (
        (spec["split"] == "val")
        & np.isin(pop_all, ("desi", "deep", "other"))
        & (zt_all >= 0.01)
        & (zt_all < 3.0)
        & (ok_all.sum(1) >= 3)
        & (zb_all > 0)
        & (spec["mask_flag"] == 0)
        & (spec["survey"] != "none")
    )
    rows = np.flatnonzero(base)
    zt = zt_all[rows]
    pop = pop_all[rows]
    c16 = c16_all[rows]
    sp_f = f_all[rows]
    sp_ok = ok_all[rows]
    sp_mi = flux_to_mag(sp_f[:, 3], sp_ok[:, 3])

    sp_fits = {}
    for tag in ("p2_sup_akm", "p3_deep_akm"):
        df = (
            pd.read_parquet(ZSED_ROOT / "bank" / tag / "fits" / "spec_learnt.parquet")
            .set_index("row")
            .reindex(rows)
        )
        z50 = df["z50"].to_numpy(float)
        z16 = df["z16"].to_numpy(float)
        z84 = df["z84"].to_numpy(float)
        odds = df["odds"].to_numpy(float)
        fail = df["fail"].fillna(True).to_numpy(bool) | (~np.isfinite(z50))
        sig_norm = (z84 - z16) / (2.0 * (1.0 + np.maximum(z50, 0.0)))
        sp_fits[tag] = dict(
            z50=z50, z16=z16, z84=z84, odds=odds, fail=fail, sig_norm=sig_norm
        )

    phot = np.load(ZSED_ROOT / "data" / "phot.npz", allow_pickle=True)
    ph_fits = {}
    ph_rows = None
    for tag in ("p2_sup_akm", "p3_deep_akm"):
        dfp = pd.read_parquet(
            ZSED_ROOT / "bank" / tag / "fits" / "phot_learnt.parquet"
        ).sort_values("row")
        if ph_rows is None:
            ph_rows = dfp["row"].to_numpy(int)
        else:
            dfp = dfp.set_index("row").reindex(ph_rows)
        z50 = dfp["z50"].to_numpy(float)
        z16 = dfp["z16"].to_numpy(float)
        z84 = dfp["z84"].to_numpy(float)
        odds = dfp["odds"].to_numpy(float)
        fail = dfp["fail"].fillna(True).to_numpy(bool) | (~np.isfinite(z50))
        sig_norm = (z84 - z16) / (2.0 * (1.0 + np.maximum(z50, 0.0)))
        ph_fits[tag] = dict(
            z50=z50, z16=z16, z84=z84, odds=odds, fail=fail, sig_norm=sig_norm
        )

    ph_f = phot["f"][ph_rows].astype(float)
    ph_ok = phot["ok"][ph_rows].astype(bool)
    ph_mi = flux_to_mag(ph_f[:, 3], ph_ok[:, 3])

    # Full-sky completeness correction factor (resolving Wave 1 Caveat #3)
    phot300k_frac_i = float(
        (
            (ph_ok.sum(1) >= 3) & np.isfinite(ph_mi) & (ph_mi > 17.5) & (ph_mi < 22.5)
        ).mean()
    )
    fullsky_corr = phot_full_stats["frac_i_17p5_22p5"] / max(phot300k_frac_i, 1e-9)
    density_scale_raw = (N_BOUND9_TOTAL / float(len(ph_rows))) / (
        AREA_UNIONS_DEG2 * ARCMIN2_PER_DEG2
    )
    density_scale_corr = density_scale_raw * fullsky_corr

    # DeepOpt selection on p2_sup_akm
    p2_ph = ph_fits["p2_sup_akm"]
    p2_sp = sp_fits["p2_sup_akm"]
    sel_ph = (
        (~p2_ph["fail"])
        & np.isfinite(ph_mi)
        & (ph_mi > 17.5)
        & (ph_mi < 22.5)
        & (p2_ph["sig_norm"] <= 0.035)
        & (p2_ph["odds"] >= 0.7)
        & (p2_ph["z50"] >= 0.20)
        & (p2_ph["z50"] < 0.85)
    )
    sel_sp = (
        (~p2_sp["fail"])
        & np.isfinite(sp_mi)
        & (sp_mi > 17.5)
        & (sp_mi < 22.5)
        & (p2_sp["sig_norm"] <= 0.035)
        & (p2_sp["odds"] >= 0.7)
        & (p2_sp["z50"] >= 0.20)
        & (p2_sp["z50"] < 0.85)
    )

    # Train 20x20 SOM on wide-field DeepOpt galaxies
    X_ph_sel, ref_med, ref_std = build_color_features(ph_f[sel_ph], ph_ok[sel_ph])
    W_som = train_batch_som(X_ph_sel, grid_shape=(20, 20), n_epochs=20, seed=42)
    M_cells = W_som.shape[0]

    X_ph_all, _, _ = build_color_features(ph_f, ph_ok, ref_med, ref_std)
    X_sp_all, _, _ = build_color_features(sp_f, sp_ok, ref_med, ref_std)
    bmu_ph = assign_som_bmu(X_ph_all, W_som)
    bmu_sp = assign_som_bmu(X_sp_all, W_som)

    z_grid = np.linspace(0.0, 1.5, 151)
    z_mid = 0.5 * (z_grid[:-1] + z_grid[1:])
    dz_grid = z_grid[1] - z_grid[0]

    def calibrate_scheme(edges: np.ndarray, scheme_name: str):
        bins_out = []
        nz_rows = []
        dkappa = 0.01
        dm = 2.5 * np.log10(1.0 + 2.0 * dkappa)
        for bi in range(len(edges) - 1):
            zlo, zhi = float(edges[bi]), float(edges[bi + 1])
            m_ph = sel_ph & (p2_ph["z50"] >= zlo) & (p2_ph["z50"] < zhi)
            m_sp = sel_sp & (p2_sp["z50"] >= zlo) & (p2_sp["z50"] < zhi)
            m_sp_deep = m_sp & (pop == "deep")

            # Wide-field SOM cell occupation
            n_wide_c = np.bincount(bmu_ph[m_ph], minlength=M_cells).astype(float)

            def som_nz_from_mask(mask_s: np.ndarray):
                cells_s = bmu_sp[mask_s]
                zs = zt[mask_s]
                n_spec_c = np.bincount(cells_s, minlength=M_cells).astype(float)
                valid_c = (n_spec_c > 0) & (n_wide_c > 0)
                cov_frac = float(n_wide_c[valid_c].sum() / max(n_wide_c.sum(), 1.0))
                w_gal = np.where(
                    n_spec_c[cells_s] > 0,
                    n_wide_c[cells_s] / np.maximum(n_spec_c[cells_s], 1.0),
                    0.0,
                )
                hist, _ = np.histogram(zs, bins=z_grid, weights=w_gal)
                norm = np.sum(hist) * dz_grid
                nz = hist / max(norm, 1e-30)
                mean_z = float(np.sum(z_mid * nz) * dz_grid)
                std_z = float(
                    np.sqrt(max(np.sum(((z_mid - mean_z) ** 2) * nz) * dz_grid, 0.0))
                )
                return nz, mean_z, std_z, cov_frac

            nz_all, zmean_all, zstd_all, cov_all = som_nz_from_mask(m_sp)
            nz_deep, zmean_deep, zstd_deep, cov_deep = som_nz_from_mask(m_sp_deep)

            # Prior-swap p3_deep_akm check
            p3_sp = sp_fits["p3_deep_akm"]
            m_sp_p3 = (
                (~p3_sp["fail"])
                & np.isfinite(sp_mi)
                & (sp_mi > 17.5)
                & (sp_mi < 22.5)
                & (p3_sp["sig_norm"] <= 0.035)
                & (p3_sp["odds"] >= 0.7)
                & (p3_sp["z50"] >= zlo)
                & (p3_sp["z50"] < zhi)
            )
            _, zmean_p3, zstd_p3, _ = som_nz_from_mask(m_sp_p3)

            # Spatial jackknife across c16 HEALPix patches (for statistical + sample-variance sigma(Delta z))
            patches = np.unique(c16[m_sp])
            # Group into 16 deterministic spatial jackknife blocks
            jk_means = []
            jk_stds = []
            if len(patches) >= 4:
                blocks = np.array_split(patches, min(16, len(patches)))
                for blk in blocks:
                    m_jk = m_sp & (~np.isin(c16, blk))
                    if m_jk.sum() > 20:
                        _, zm_j, zs_j, _ = som_nz_from_mask(m_jk)
                        jk_means.append(zm_j)
                        jk_stds.append(zs_j)
            K = len(jk_means)
            if K >= 2:
                jk_m = np.array(jk_means)
                jk_s = np.array(jk_stds)
                sig_dz_jk = float(
                    np.sqrt((K - 1) / K * np.sum((jk_m - jk_m.mean()) ** 2))
                )
                sig_std_jk = float(
                    np.sqrt((K - 1) / K * np.sum((jk_s - jk_s.mean()) ** 2))
                )
            else:
                sig_dz_jk, sig_std_jk = 0.005, 0.005

            zmean_phot = float(np.mean(p2_ph["z50"][m_ph]))
            dz_shift = zmean_all - zmean_phot
            sys_prior = abs(zmean_p3 - zmean_all)
            sys_deep = abs(zmean_deep - zmean_all)
            sig_dz_tot = float(
                np.sqrt(sig_dz_jk**2 + (0.5 * sys_deep) ** 2 + sys_prior**2)
            )
            sig_stretch_tot = float(
                np.sqrt(
                    (sig_std_jk / max(zstd_all, 1e-4)) ** 2
                    + (abs(zstd_deep - zstd_all) / max(2.0 * zstd_all, 1e-4)) ** 2
                )
            )

            # Magnification alpha_mag via flux perturbation of i_GAAP cut on phot.npz
            m_ph_base_z = (
                (~p2_ph["fail"])
                & np.isfinite(ph_mi)
                & (p2_ph["sig_norm"] <= 0.035)
                & (p2_ph["odds"] >= 0.7)
                & (p2_ph["z50"] >= zlo)
                & (p2_ph["z50"] < zhi)
            )
            n0 = int((m_ph_base_z & (ph_mi > 17.5) & (ph_mi < 22.5)).sum())
            np_ = int((m_ph_base_z & (ph_mi - dm > 17.5) & (ph_mi - dm < 22.5)).sum())
            nm_ = int((m_ph_base_z & (ph_mi + dm > 17.5) & (ph_mi + dm < 22.5)).sum())
            alpha_mag = float(0.5 * (np_ - nm_) / (2.0 * dkappa * max(n0, 1)))

            n_bar_raw = float(m_ph.sum() * density_scale_raw)
            n_bar_corr = float(m_ph.sum() * density_scale_corr)

            bins_out.append(
                {
                    "bin": bi + 1,
                    "z_lo": zlo,
                    "z_hi": zhi,
                    "n_phot_sample": int(m_ph.sum()),
                    "n_spec_all": int(m_sp.sum()),
                    "n_spec_deep": int(m_sp_deep.sum()),
                    "n_bar_raw_arcmin2": round(n_bar_raw, 4),
                    "n_bar_fullsky_corr_arcmin2": round(n_bar_corr, 4),
                    "z_mean_phot": round(zmean_phot, 5),
                    "z_mean_som_all": round(zmean_all, 5),
                    "z_mean_som_deep": round(zmean_deep, 5),
                    "z_mean_som_p3": round(zmean_p3, 5),
                    "delta_z_som_minus_phot": round(dz_shift, 5),
                    "sigma_dz_jk": round(sig_dz_jk, 5),
                    "sigma_dz_prior": round(sys_prior, 5),
                    "sigma_dz_deep_diff": round(sys_deep, 5),
                    "sigma_dz_total": round(sig_dz_tot, 5),
                    "z_std_som": round(zstd_all, 5),
                    "sigma_stretch_total": round(sig_stretch_tot, 4),
                    "som_wide_coverage_all": round(cov_all, 4),
                    "som_wide_coverage_deep": round(cov_deep, 4),
                    "alpha_mag": round(alpha_mag, 4),
                }
            )
            for k_z in range(len(z_mid)):
                nz_rows.append(
                    {
                        "scheme": scheme_name,
                        "bin": bi + 1,
                        "z": float(z_mid[k_z]),
                        "nz_som_all": float(nz_all[k_z]),
                        "nz_som_deep": float(nz_deep[k_z]),
                    }
                )
        return bins_out, nz_rows

    bins5, nz5 = calibrate_scheme(BIN_EDGES_5, "frostz_DeepOpt_5bin")
    bins8, nz8 = calibrate_scheme(BIN_EDGES_8, "frostz_DeepOpt_8bin")
    df_nz = pd.DataFrame(nz5 + nz8)

    return {
        "phot300k_frac_i_17p5_22p5": round(phot300k_frac_i, 5),
        "fullsky_completeness_corr_factor": round(fullsky_corr, 5),
        "n_bar_5bin_total_raw": round(sum(b["n_bar_raw_arcmin2"] for b in bins5), 4),
        "n_bar_5bin_total_fullsky_corr": round(
            sum(b["n_bar_fullsky_corr_arcmin2"] for b in bins5), 4
        ),
        "frostz_DeepOpt_5bin": bins5,
        "frostz_DeepOpt_8bin": bins8,
    }, df_nz


def desi_clustering_z_check() -> dict:
    """DESI DR1 clustering-z (w_ur) cross-check on NSIDE=128 HEALPix overdensity maps."""
    print(
        "Running DESI DR1 clustering-z (w_ur) spatial cross-check on NSIDE=128...",
        flush=True,
    )
    nside = 128
    npix = 12 * nside * nside

    # Load DESI DR1 spectroscopic reference sample from spec.npz
    spec = np.load(ZSED_ROOT / "data" / "spec.npz", allow_pickle=True)
    is_desi = (
        (spec["survey"].astype(str) == "DESI_dr1_iron")
        & (spec["z_true"] > 0.02)
        & (spec["z_true"] < 1.2)
    )
    ra_r = spec["ra"][is_desi].astype(float)
    dec_r = spec["dec"][is_desi].astype(float)
    z_r = spec["z_true"][is_desi].astype(float)
    pix_r = ang2pix_ring(nside, ra_r, dec_r)

    # Load UNIONS x LSx matched catalogue (7.13M galaxies with RA, Dec, lsx_z_est, Z_B, MAG_GAAP_i)
    df_m = pd.read_parquet(
        LSX_MATCHED,
        columns=[
            "RA",
            "Dec",
            "lsx_z_est",
            "lsx_mag_r",
            "lsx_sigma_z_norm",
            "Z_B",
            "ODDS",
            "MAG_GAAP_i",
        ],
    )
    pix_u = ang2pix_ring(nside, df_m["RA"].to_numpy(float), df_m["Dec"].to_numpy(float))

    # Define common footprint mask: pixels with >= 30 DESI spectra AND >= 50 UNIONSxLSx galaxies
    cnt_r_tot = np.bincount(pix_r, minlength=npix)
    cnt_u_tot = np.bincount(pix_u, minlength=npix)
    mask_pix = (cnt_r_tot >= 30) & (cnt_u_tot >= 50)
    n_mask_pix = int(mask_pix.sum())
    area_overlap_deg2 = n_mask_pix * (41252.96 / npix)

    # Partition footprint pixels into 16 contiguous RA-ordered jackknife regions
    mask_idx = np.flatnonzero(mask_pix)
    jk_blocks = np.array_split(mask_idx, 16)

    # Reference DESI z-slices (dz = 0.03 from 0.05 to 0.95)
    z_s_edges = np.arange(0.05, 0.96, 0.03)
    z_s_mid = 0.5 * (z_s_edges[:-1] + z_s_edges[1:])
    n_slices = len(z_s_mid)

    # Precompute DESI overdensity maps and bias proxy sqrt(w_rr - shot) on mask_idx
    delta_r_slices = np.zeros((n_slices, n_mask_pix), dtype=np.float64)
    br_proxy = np.ones(n_slices, dtype=np.float64)
    valid_slice = np.zeros(n_slices, dtype=bool)
    for k in range(n_slices):
        in_s = (z_r >= z_s_edges[k]) & (z_r < z_s_edges[k + 1])
        c_s = np.bincount(pix_r[in_s], minlength=npix)[mask_idx].astype(float)
        mean_c = c_s.mean()
        if mean_c < 0.5:
            continue
        dr = (c_s / mean_c) - 1.0
        var_rr = float(np.mean(dr**2) - 1.0 / mean_c)
        if var_rr > 1e-4:
            delta_r_slices[k] = dr
            br_proxy[k] = np.sqrt(var_rr)
            valid_slice[k] = True

    # Build unknown sample overdensity maps:
    # 1) Tier 1 LSx bins [0.05-0.20, 0.20-0.35, 0.35-0.50] (r < 20.5)
    # 2) Tier 2 UNIONS i_GAAP < 22.5 (Z_B bins [0.20-0.35, 0.35-0.50, 0.50-0.65, 0.65-0.85] as wide-sky WZ check)
    samples = []
    lsx_z = df_m["lsx_z_est"].to_numpy(float)
    lsx_r = df_m["lsx_mag_r"].to_numpy(float)
    zb = df_m["Z_B"].to_numpy(float)
    od = df_m["ODDS"].to_numpy(float)
    mi = df_m["MAG_GAAP_i"].to_numpy(float)

    for bi in range(len(LSX_EDGES_3) - 1):
        zlo, zhi = float(LSX_EDGES_3[bi]), float(LSX_EDGES_3[bi + 1])
        m = np.isfinite(lsx_z) & (lsx_r < 20.5) & (lsx_z >= zlo) & (lsx_z < zhi)
        samples.append((f"LSx_bin{bi + 1}", zlo, zhi, m, lsx_z[m]))

    unions_wz_edges = [0.20, 0.35, 0.50, 0.65, 0.85]
    for bi in range(len(unions_wz_edges) - 1):
        zlo, zhi = unions_wz_edges[bi], unions_wz_edges[bi + 1]
        m = (
            np.isfinite(zb)
            & (mi > 17.5)
            & (mi < 22.5)
            & (od >= 0.7)
            & (zb >= zlo)
            & (zb < zhi)
        )
        samples.append((f"UNIONS_i22p5_bin{bi + 1}", zlo, zhi, m, zb[m]))

    # Precompute pixel-index mapping for jackknife
    jk_masks = []
    for blk in jk_blocks:
        jk_masks.append(~np.isin(mask_idx, blk))

    wz_results = {}
    for name, zlo, zhi, m, z_est_vals in samples:
        c_u = np.bincount(pix_u[m], minlength=npix)[mask_idx].astype(float)
        mean_u = c_u.mean()
        du = (c_u / max(mean_u, 1e-12)) - 1.0

        w_ur = np.zeros(n_slices, dtype=np.float64)
        w_ur_err = np.zeros(n_slices, dtype=np.float64)
        for k in range(n_slices):
            if not valid_slice[k]:
                continue
            dr = delta_r_slices[k]
            w_ur[k] = float(np.mean(du * dr)) / br_proxy[k]
            jk_vals = [float(np.mean(du[jm] * dr[jm])) / br_proxy[k] for jm in jk_masks]
            jk_arr = np.array(jk_vals)
            w_ur_err[k] = float(
                np.sqrt(
                    (len(jk_arr) - 1)
                    / len(jk_arr)
                    * np.sum((jk_arr - jk_arr.mean()) ** 2)
                )
            )

        # Compute WZ mean and std within positive core (w_ur > 0 and within [zlo-0.15, zhi+0.15])
        core = (
            valid_slice
            & (z_s_mid >= max(0.05, zlo - 0.15))
            & (z_s_mid <= min(0.95, zhi + 0.15))
        )
        w_pos = np.maximum(w_ur[core], 0.0)
        z_core = z_s_mid[core]
        if w_pos.sum() > 0:
            z_mean_wz = float(np.sum(z_core * w_pos) / np.sum(w_pos))
            z_std_wz = float(
                np.sqrt(np.sum(((z_core - z_mean_wz) ** 2) * w_pos) / np.sum(w_pos))
            )
            # Error on WZ mean via linear propagation of w_ur_err
            sig_mean_wz = float(
                np.sqrt(np.sum(((z_core - z_mean_wz) * w_ur_err[core]) ** 2))
                / np.sum(w_pos)
            )
        else:
            z_mean_wz, z_std_wz, sig_mean_wz = np.nan, np.nan, np.nan

        wz_results[name] = {
            "z_lo": zlo,
            "z_hi": zhi,
            "n_gal": int(m.sum()),
            "z_mean_phot": round(float(np.mean(z_est_vals)), 5),
            "z_mean_wz": round(z_mean_wz, 5),
            "sigma_z_mean_wz": round(sig_mean_wz, 5),
            "delta_z_wz_minus_phot": round(z_mean_wz - float(np.mean(z_est_vals)), 5),
            "z_std_wz": round(z_std_wz, 5),
            "z_s_mid": [round(float(x), 4) for x in z_s_mid],
            "w_ur_norm": [round(float(x / max(w_pos.max(), 1e-12)), 4) for x in w_ur],
            "w_ur_err_norm": [
                round(float(x / max(w_pos.max(), 1e-12)), 4) for x in w_ur_err
            ],
        }

    return {
        "nside": nside,
        "n_desi_spectra": int(is_desi.sum()),
        "n_overlap_pixels": n_mask_pix,
        "area_overlap_deg2": round(area_overlap_deg2, 1),
        "samples": wz_results,
    }


def imaging_systematics_audit() -> dict:
    """Measure 1D density-vs-SP trends and fit 5-fold CV ridge w_sys on NSIDE=1024."""
    print(
        "Running NSIDE=1024 imaging-systematics audit & ridge w_sys calibration...",
        flush=True,
    )
    sp_cols = [
        "seeing_T",
        "ebv_dust",
        "star_density",
        "sky_bg",
        "airmass",
        "exp_depth",
        "maglim",
    ]
    df_sp = pd.read_parquet(
        SURVEY_PROPS, columns=["pix", "n_gal", "footprint_mask"] + sp_cols
    )
    df_sp = df_sp[(df_sp["footprint_mask"] > 0.5) & (df_sp["n_gal"] > 0)].copy()

    # Map LSx x UNIONS matched lenses onto the same NSIDE=1024 RING pixels
    df_m = pd.read_parquet(LSX_MATCHED, columns=["RA", "Dec", "lsx_mag_r", "lsx_z_est"])
    m_lsx = (
        np.isfinite(df_m["lsx_z_est"])
        & (df_m["lsx_mag_r"] < 20.5)
        & (df_m["lsx_z_est"] >= 0.05)
        & (df_m["lsx_z_est"] < 0.50)
    )
    pix_lsx = ang2pix_ring(
        1024, df_m["RA"].to_numpy(float)[m_lsx], df_m["Dec"].to_numpy(float)[m_lsx]
    )
    lsx_counts = pd.Series(pix_lsx).value_counts()
    df_sp["n_lsx"] = df_sp["pix"].map(lsx_counts).fillna(0.0).to_numpy(float)

    # Filter to valid SP rows
    valid = np.ones(len(df_sp), dtype=bool)
    for c in sp_cols:
        v = df_sp[c].to_numpy(float)
        valid &= np.isfinite(v)
    df_sp = df_sp[valid].reset_index(drop=True)

    # Standardize SP features (clip at 3.5 sigma)
    X_raw = np.column_stack([df_sp[c].to_numpy(float) for c in sp_cols])
    med = np.median(X_raw, axis=0)
    std = np.maximum(np.std(X_raw, axis=0), 1e-6)
    X = np.clip((X_raw - med) / std, -3.5, 3.5)
    # Design matrix: intercept + linear + quadratic SP terms
    Phi = np.column_stack([np.ones(len(X)), X, X**2])

    out = {"n_pix_valid": int(len(df_sp)), "sp_names": sp_cols, "samples": {}}
    for label, col in [("UNIONS_v2_ngal", "n_gal"), ("LSx_x_UNIONS_r20p5", "n_lsx")]:
        y = df_sp[col].to_numpy(float)
        y_mean = float(np.mean(y))
        delta = y / y_mean - 1.0

        # 5-fold spatial cross-validation (contiguous pixel blocks) to prevent LSS overfitting
        folds = np.array_split(np.arange(len(y)), 5)
        w_sys = np.ones(len(y), dtype=float)
        lam = 100.0 * np.eye(Phi.shape[1])
        lam[0, 0] = 0.0
        for f_idx in range(5):
            val_i = folds[f_idx]
            tr_i = np.concatenate([folds[j] for j in range(5) if j != f_idx])
            beta = np.linalg.solve(
                Phi[tr_i].T @ Phi[tr_i] + lam, Phi[tr_i].T @ (y[tr_i] / y_mean)
            )
            pred = np.clip(Phi[val_i] @ beta, 0.5, 2.0)
            w_sys[val_i] = 1.0 / pred

        y_w = y * w_sys
        delta_w = y_w / np.mean(y_w) - 1.0

        # Measure 1D binned chi2_null across 10 quantile bins for each SP before and after w_sys
        sp_trends = {}
        chi2_before_tot = 0.0
        chi2_after_tot = 0.0
        dof_tot = 0
        for j, name in enumerate(sp_cols):
            vals = df_sp[name].to_numpy(float)
            qs = np.quantile(vals, np.linspace(0.02, 0.98, 11))
            qs = np.unique(qs)
            b_x, b_raw, b_cor, b_err = [], [], [], []
            c2_raw, c2_cor = 0.0, 0.0
            for k in range(len(qs) - 1):
                in_b = (vals >= qs[k]) & (vals < qs[k + 1])
                if in_b.sum() < 100:
                    continue
                mr = float(np.mean(delta[in_b]))
                mc = float(np.mean(delta_w[in_b]))
                # Conservative error: std / sqrt(N_eff) with N_eff = N / 25 to account for pixel LSS correlation
                se = float(np.std(delta[in_b]) / np.sqrt(max(in_b.sum() / 25.0, 1.0)))
                b_x.append(round(float(np.median(vals[in_b])), 4))
                b_raw.append(round(mr, 5))
                b_cor.append(round(mc, 5))
                b_err.append(round(se, 5))
                c2_raw += (mr / max(se, 1e-6)) ** 2
                c2_cor += (mc / max(se, 1e-6)) ** 2
                dof_tot += 1
            chi2_before_tot += c2_raw
            chi2_after_tot += c2_cor
            sp_trends[name] = {
                "x": b_x,
                "delta_raw": b_raw,
                "delta_wsys": b_cor,
                "err": b_err,
                "chi2_raw": round(c2_raw, 2),
                "chi2_wsys": round(c2_cor, 2),
            }

        var_raw = float(np.var(delta))
        var_cor = float(np.var(delta_w))
        out["samples"][label] = {
            "mean_count_per_pix": round(y_mean, 3),
            "w_sys_p05_p95": [
                round(float(np.quantile(w_sys, 0.05)), 4),
                round(float(np.quantile(w_sys, 0.95)), 4),
            ],
            "chi2_null_before": round(chi2_before_tot, 1),
            "chi2_null_after": round(chi2_after_tot, 1),
            "dof": int(dof_tot),
            "frac_var_reduction_pct": round(
                100.0 * (var_raw - var_cor) / max(var_raw, 1e-12), 2
            ),
            "sp_trends": sp_trends,
        }
    return out


def make_figure(som_res: dict, wz_res: dict, sys_res: dict, df_nz: pd.DataFrame):
    print("Generating multi-panel calibration figure...", flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, 5))

    # Panel A: 5-bin SOM n(z) (all vs deep) + LSx reference n(z)
    ax = axes[0, 0]
    sub5 = df_nz[df_nz["scheme"] == "frostz_DeepOpt_5bin"]
    for bi in range(1, 6):
        g = sub5[sub5["bin"] == bi]
        binfo = som_res["frostz_DeepOpt_5bin"][bi - 1]
        ax.plot(
            g["z"],
            g["nz_som_all"],
            color=colors[bi - 1],
            lw=2.0,
            label=f"B{bi} [{binfo['z_lo']:.2f}-{binfo['z_hi']:.2f}] (Δz={binfo['delta_z_som_minus_phot']:+.3f}±{binfo['sigma_dz_total']:.3f})",
        )
        ax.plot(
            g["z"], g["nz_som_deep"], color=colors[bi - 1], lw=1.2, ls="--", alpha=0.8
        )
    ax.set_xlim(0.05, 1.05)
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel("Calibrated $n(z)$")
    ax.set_title(
        "A. SOM-Calibrated $n(z)$: frostz DeepOpt 5-bin (solid: all, dashed: deep-only)"
    )
    ax.legend(fontsize=7.5, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: DESI DR1 Clustering-z (w_ur) cross-check
    ax = axes[0, 1]
    lsx_keys = [k for k in wz_res["samples"] if k.startswith("LSx_")]
    c_lsx = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for k, col in zip(lsx_keys, c_lsx):
        s = wz_res["samples"][k]
        ax.errorbar(
            s["z_s_mid"],
            s["w_ur_norm"],
            yerr=s["w_ur_err_norm"],
            fmt="o-",
            ms=3.5,
            lw=1.4,
            color=col,
            label=f"{k}: ⟨z⟩_WZ={s['z_mean_wz']:.3f}±{s['sigma_z_mean_wz']:.3f} (phot {s['z_mean_phot']:.3f})",
        )
    ax.axhline(0, color="k", lw=0.8, alpha=0.5)
    ax.set_xlim(0.05, 0.70)
    ax.set_ylim(-0.35, 1.25)
    ax.set_xlabel("DESI DR1 Spectroscopic Slice $z_s$")
    ax.set_ylabel("Normalized $w_{ur}(z_s) / \\sqrt{w_{rr}(z_s)}$")
    ax.set_title(
        f"B. DESI DR1 Clustering-$z$ Verification ({wz_res['area_overlap_deg2']:.0f} deg² overlap)"
    )
    ax.legend(fontsize=8, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: Error budget sigma(Delta z) & magnification alpha_mag(z) across 5-bin & 8-bin
    ax = axes[1, 0]
    b5 = som_res["frostz_DeepOpt_5bin"]
    z5 = [b["z_mean_som_all"] for b in b5]
    ax.plot(
        z5,
        [b["sigma_dz_total"] for b in b5],
        "o-",
        color="#1b9e77",
        lw=2.2,
        label="Total $\\sigma(\\Delta z)$ (5-bin)",
    )
    ax.plot(
        z5,
        [b["sigma_dz_jk"] for b in b5],
        "s--",
        color="#7570b3",
        lw=1.4,
        label="Spatial JK $\\sigma_{\\rm jk}$",
    )
    ax.plot(
        z5,
        [b["sigma_dz_prior"] for b in b5],
        "^:",
        color="#d95f02",
        lw=1.4,
        label="Prior swap $|p_3 - p_2|$",
    )
    ax.axhline(
        0.005, color="k", ls=":", alpha=0.5, label="DES Y3 MagLim target (~0.005)"
    )
    ax.set_xlabel("Bin Mean Redshift $\\langle z \\rangle$")
    ax.set_ylabel("Redshift Calibration Uncertainty $\\sigma(\\Delta z)$")
    ax.set_title("C. Calibration Error Budget & Magnification $\\alpha_{\\rm mag}(z)$")
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(
        z5,
        [b["alpha_mag"] for b in b5],
        "D-",
        color="#e7298a",
        lw=2.0,
        label="$\\alpha_{\\rm mag}(z)$ (right axis)",
    )
    ax2.set_ylabel("Magnification Slope $\\alpha_{\\rm mag}$", color="#e7298a")
    ax2.tick_params(axis="y", labelcolor="#e7298a")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left", frameon=True)

    # Panel D: Imaging systematics 1D trends before vs after w_sys (top 3 SPs for UNIONS v2)
    ax = axes[1, 1]
    u_sys = sys_res["samples"]["UNIONS_v2_ngal"]
    top_sps = [
        ("seeing_T", "Seeing $T$"),
        ("ebv_dust", "Dust $E(B-V)$"),
        ("star_density", "Star Density"),
    ]
    sp_cols_plot = ["#1f77b4", "#d62728", "#2ca02c"]
    for idx_s, (sp_k, sp_lab) in enumerate(top_sps):
        tr = u_sys["sp_trends"][sp_k]
        xq = np.linspace(0.05, 0.95, len(tr["x"]))
        offset = idx_s * 0.14
        ax.errorbar(
            xq,
            np.array(tr["delta_raw"]) + offset,
            yerr=tr["err"],
            fmt="o--",
            ms=3.5,
            lw=1.2,
            color=sp_cols_plot[idx_s],
            alpha=0.55,
            label=f"{sp_lab} raw ($\\chi^2$={tr['chi2_raw']:.0f})",
        )
        ax.plot(
            xq,
            np.array(tr["delta_wsys"]) + offset,
            "s-",
            ms=3.5,
            lw=2.0,
            color=sp_cols_plot[idx_s],
            label=f"{sp_lab} + $w_{{\\rm sys}}$ ($\\chi^2$={tr['chi2_wsys']:.0f})",
        )
        ax.axhline(offset, color=sp_cols_plot[idx_s], lw=0.6, alpha=0.4)
    ax.set_xlabel("Survey-Property Quantile Rank")
    ax.set_ylabel("Relative Density $\\delta_g$ (offset by +0.14 per SP)")
    ax.set_title(
        f"D. NSIDE=1024 Imaging Systematics (total $\\chi^2$: {u_sys['chi2_null_before']:.0f} → {u_sys['chi2_null_after']:.0f})"
    )
    ax.legend(fontsize=7.3, loc="upper right", ncol=2, frameon=True)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig_path = FIG_DIR / "r2_lens_nz_calibration.png"
    fig.savefig(fig_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fig_path}", flush=True)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    phot_full_stats = audit_phot_full()
    som_res, df_nz = som_nz_calibration(phot_full_stats)
    wz_res = desi_clustering_z_check()
    sys_res = imaging_systematics_audit()

    nz_curves = {}
    for scheme, grp in df_nz.groupby("scheme"):
        nz_curves[scheme] = {}
        for bi, bg in grp.groupby("bin"):
            bg = bg.sort_values("z")
            nz_curves[scheme][str(int(bi))] = {
                "z": [round(float(x), 4) for x in bg["z"].to_numpy()],
                "nz_som_all": [round(float(x), 6) for x in bg["nz_som_all"].to_numpy()],
                "nz_som_deep": [
                    round(float(x), 6) for x in bg["nz_som_deep"].to_numpy()
                ],
            }

    summary = {
        "note": "Strictly for 3x2pt & catalogue understanding (respects eddy-around-cosmic-shear-nz).",
        "wall_time_s": round(time.time() - t0, 1),
        "phot_full_audit": phot_full_stats,
        "som_calibration": som_res,
        "nz_curves": nz_curves,
        "desi_clustering_z": wz_res,
        "imaging_systematics": sys_res,
    }
    json_path = OUT_DIR / "lens_nz_calibration.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    nz_path = OUT_DIR / "lens_nz_calibrated.parquet"
    df_nz.to_parquet(nz_path, index=False)
    print(f"Saved {json_path} and {nz_path}", flush=True)

    make_figure(som_res, wz_res, sys_res, df_nz)
    print(f"ALL DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
