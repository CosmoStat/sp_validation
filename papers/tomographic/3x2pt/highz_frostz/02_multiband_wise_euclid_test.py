#!/usr/bin/env python3
"""Matched-population multi-band frostz test: adding WISE W1/W2 and Euclid DR1 NIR to UNIONS ugrizz2.

Tests on identical held-out spectroscopic galaxies (z = 0.4 - 1.4):
  1. UNIONS DR6 ugrizz2 matched to DESI DR1 LRG_full.dat.fits (FLUX_W1, FLUX_W2, FLUX_IVAR_W1/W2,
     MW_TRANSMISSION_W1/W2): runs exact frostz template likelihood (p3_deep_akl bank + mix50 prior)
     on ugrizz2 alone (verifying parity with stored spec_learnt_mix50.parquet) vs ugrizz2 + W1 + W2
     (using exact WISE W1/W2 filter curves wise-W1.ecsv, wise-W2.ecsv and empirical W1/W2 zero-point
     and error-floor calibration on the training split, evaluated strictly on the held-out val split).
  2. UNIONS DR6 ugrizz2 matched to Euclid DR1 north_h225 (RA 128-188, Dec +60 to +80):
     compares UNIONS ugrizz2 frostz vs Euclid DR1 pz_phz_median (VIS+YJH+ext) on identical held-out
     galaxies across z = 0.4 - 1.4, and quantifies NIR gain at z > 0.8.

Outputs JSON and comparison figure to /project/6001537/cmurray/highz_frostz_sample/.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import fitsio
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ZSED_ROOT = Path("/project/6001537/cmurray/zsed_unions")
WISE_FILT_DIR = Path("/home/cmurray/spherex-allsky/src/stellarmass/filters")
DESI_LRG_FITS = Path("/project/6001537/cmurray/spherex-allsky/truth/desi_dr1/LRG_full.dat.fits")
EUCLID_N_DIR = Path("/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225")
OUT_ROOT = Path("/project/6001537/cmurray/highz_frostz_sample")
PROD_DIR = OUT_ROOT / "products"
FIG_DIR = OUT_ROOT / "figures"

BANDS_UNIONS = ("u", "g", "r", "i", "z", "z2")
FILTERS_UNIONS = dict(
    u="CFHT_MegaCam.u",
    g="Subaru_HSC.g",
    r="CFHT_MegaCam.r",
    i="PAN-STARRS_PS1.i",
    z="Subaru_HSC.z",
    z2="PAN-STARRS_PS1.z",
)
LMAX_REST = 1.2
LN_KNOT = 0.05
M0 = 22.0
MCLIP = (17.0, 26.5)


def zgrid(zmax: float = 3.5, step: float = 0.008) -> np.ndarray:
    return np.expm1(np.arange(np.log(1.005), np.log1p(zmax), step))


def trap_weights(z: np.ndarray) -> np.ndarray:
    w = np.empty_like(z)
    w[1:-1] = 0.5 * (z[2:] - z[:-2])
    w[0], w[-1] = 0.5 * (z[1] - z[0]), 0.5 * (z[-1] - z[-2])
    return w


def igm(lam_obs_um: np.ndarray, z: float) -> np.ndarray:
    lo = lam_obs_um * 1e4
    tau = np.zeros_like(lo)
    for lj, aj in ((1216.0, 0.0036), (1026.0, 0.0017), (973.0, 0.0012), (950.0, 0.00093)):
        tau += np.where(lo < lj * (1 + z), aj * (lo / lj) ** 3.46, 0.0)
    return np.exp(-tau)


def hat_basis(wave_um: np.ndarray, step: float = LN_KNOT) -> np.ndarray:
    x = np.log(wave_um)
    knots = np.arange(np.log(0.0912), np.log(LMAX_REST) + step, step)
    H = np.zeros((len(x), len(knots)), np.float32)
    i = np.clip(np.searchsorted(knots, x) - 1, 0, len(knots) - 2)
    t = np.clip((x - knots[i]) / step, 0, 1)
    H[np.arange(len(x)), i] = 1 - t
    H[np.arange(len(x)), i + 1] = t
    # Zero out corrections beyond LMAX_REST so rest-frame NIR (>1.2 um) stays unmodified CIGALE
    H[wave_um > LMAX_REST] = 0.0
    return H


def colour_groups(wave_um: np.ndarray, T0: np.ndarray, G: int = 6) -> np.ndarray:
    def band(lo, hi):
        return T0[:, (wave_um > lo) & (wave_um < hi)].mean(1)
    c = -2.5 * np.log10(band(0.33, 0.39) / band(0.56, 0.68))
    rank = np.argsort(np.argsort(c))
    return (rank * G // len(c)).astype(np.int64)


def load_ecsv_filter(path: Path) -> tuple[np.ndarray, np.ndarray]:
    waves, resps = [], []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("wavelength"):
                continue
            parts = s.split()
            waves.append(float(parts[0]) / 1e4)  # Angstrom -> um
            resps.append(max(float(parts[1]), 0.0))
    return np.asarray(waves, dtype=np.float64), np.asarray(resps, dtype=np.float64)


def build_response(wave_um: np.ndarray, zg: np.ndarray, include_wise: bool = True) -> np.ndarray:
    dln = np.gradient(np.log(wave_um))
    n_bands = 8 if include_wise else 6
    R = np.zeros((len(zg), n_bands, len(wave_um)), dtype=np.float32)
    curves = []
    for b in BANDS_UNIONS:
        d = np.loadtxt(ZSED_ROOT / "filters" / f"{FILTERS_UNIONS[b]}.dat")
        curves.append((d[:, 0] / 1e4, np.clip(d[:, 1], 0, None)))
    if include_wise:
        curves.append(load_ecsv_filter(WISE_FILT_DIR / "wise-W1.ecsv"))
        curves.append(load_ecsv_filter(WISE_FILT_DIR / "wise-W2.ecsv"))

    for bi, (lam, s) in enumerate(curves):
        norm = np.trapz(s / lam, lam)
        for i, z in enumerate(zg):
            lo = wave_um * (1.0 + z)
            R[i, bi] = np.interp(lo, lam, s, left=0.0, right=0.0) * igm(lo, z) * dln / norm
    return R


def logsumexp_np(a: np.ndarray, axis: int, keepdims: bool = False) -> np.ndarray:
    amax = np.max(a, axis=axis, keepdims=True)
    out = amax + np.log(np.sum(np.exp(a - amax), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def softplus_np(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def compute_lnprior_mix50(m: np.ndarray, zg: np.ndarray, lntw: np.ndarray, grp: np.ndarray, p_deep: dict, p_sup: dict) -> np.ndarray:
    """Exact 50/50 mixture prior of p3_deep_akl and p2_sup_akm: [B, nz, K]."""
    def one_prior(p):
        G = len(p["pc"])
        mt = m[:, None] - M0
        logits = p["pc"][None] + p["pd"][None] * mt
        lnPg = logits - logsumexp_np(logits, axis=1, keepdims=True)
        al = np.exp(p["pal"])[None, None, :]
        z0 = np.maximum(softplus_np(p["pz0"][None] + p["pzk"][None] * mt), 0.02)[:, None, :]
        zz = zg[None, :, None]
        pdb = p["pdb"] if "pdb" in p else np.zeros(G, dtype=np.float32)
        lnpz = al * np.log(zz) - (zz / z0) ** (al * np.exp(pdb)[None, None, :])
        lnpz = lnpz - logsumexp_np(lnpz + lntw[None, :, None], axis=1, keepdims=True)
        lnw = p["lnw"].copy()
        for g in range(G):
            mg = grp == g
            lnw[mg] -= logsumexp_np(lnw[mg], axis=0)
        return (lnPg[:, None, :] + lnpz)[:, :, grp] + lnw[None, None, :]

    lp1 = one_prior(p_deep)
    lp2 = one_prior(p_sup)
    return np.logaddexp(lp1 + np.log(0.5), lp2 + np.log(0.5))


def fit_frostz_numpy(
    f: np.ndarray,
    e: np.ndarray,
    ok: np.ndarray,
    mref: np.ndarray,
    Phi: np.ndarray,
    lnalpha: np.ndarray,
    lnsig: np.ndarray,
    zg: np.ndarray,
    lntw: np.ndarray,
    grp: np.ndarray,
    p_deep: dict,
    p_sup: dict,
    batch_size: int = 512,
) -> pd.DataFrame:
    """Pure-NumPy exact frostz posterior evaluation."""
    N = len(f)
    nz, K, B = Phi.shape
    alpha = np.exp(lnalpha)[None, :]
    sig = np.exp(lnsig)[None, :]
    Phi_f = Phi.reshape(nz * K, B).astype(np.float32)
    Phi2_f = Phi_f * Phi_f

    out = {k: np.empty(N, dtype=np.float32) for k in ("z16", "z50", "z84", "z_ml", "odds", "chi2_min")}
    out["fail"] = np.zeros(N, dtype=bool)
    out["nband"] = ok.sum(1).astype(np.int8)

    for s in range(0, N, batch_size):
        sl = slice(s, min(s + batch_size, N))
        fb = f[sl].astype(np.float32)
        eb = e[sl].astype(np.float32)
        okb = ok[sl]
        mb = mref[sl].astype(np.float32)
        bs = len(fb)

        v = (eb * alpha) ** 2 + (np.maximum(fb, 0.0) * sig) ** 2
        v = np.where(okb, v, 1.0)
        w = np.where(okb, 1.0 / v, 0.0).astype(np.float32)
        ff = np.where(okb, fb, 0.0).astype(np.float32)
        wf = w * ff
        q = np.sum(w * ff * ff, axis=1)  # [bs]

        num = (Phi_f @ wf.T).reshape(nz, K, bs)  # [nz, K, bs]
        den = np.maximum((Phi2_f @ w.T).reshape(nz, K, bs), 1e-30)
        sA = 1.0 / np.sqrt(den)
        A = np.maximum(num / den, sA)
        chi2 = q[None, None, :] - 2.0 * A * num + A * A * den
        Lzk = (-0.5 * chi2 + np.log(np.clip(sA / A, 1e-5, 1.0))).transpose(2, 0, 1)  # [bs, nz, K]

        best_val = np.max(Lzk.reshape(bs, -1), axis=1)
        out["chi2_min"][sl] = -2.0 * best_val

        lnp = compute_lnprior_mix50(mb, zg, lntw, grp, p_deep, p_sup)
        Lp = Lzk + lnp
        L = logsumexp_np(Lp, axis=2)  # [bs, nz]
        Lnorm = L - logsumexp_np(L + lntw[None, :], axis=1, keepdims=True)
        pz = np.exp(Lnorm)  # density per unit z
        dz_seg = np.diff(zg)
        seg = 0.5 * (pz[:, :-1] + pz[:, 1:]) * dz_seg[None, :]
        cdf = np.zeros_like(pz)
        cdf[:, 1:] = np.cumsum(seg, axis=1)
        cdf /= np.maximum(cdf[:, -1:], 1e-30)
        w_pz = pz * np.exp(lntw)[None, :]

        for i in range(bs):
            ci = cdf[i]
            if not np.all(np.isfinite(ci)) or ci[-1] <= 0:
                out["fail"][s + i] = True
                continue
            z16, z50, z84 = np.interp([0.16, 0.50, 0.84], ci, zg)
            out["z16"][s + i] = z16
            out["z50"][s + i] = z50
            out["z84"][s + i] = z84
            out["z_ml"][s + i] = zg[int(np.argmax(L[i]))]
            in_win = np.abs(zg - z50) <= 0.06 * (1.0 + z50)
            out["odds"][s + i] = float(np.sum(w_pz[i, in_win]))

    return pd.DataFrame(out)


def photoz_metrics(z_est: np.ndarray, z_true: np.ndarray) -> dict:
    ok = np.isfinite(z_est) & np.isfinite(z_true)
    n = int(ok.sum())
    if n < 20:
        return {"n": n}
    dz = (z_est[ok] - z_true[ok]) / (1.0 + z_true[ok])
    med = float(np.median(dz))
    nmad = float(1.4826 * np.median(np.abs(dz - med)))
    sig68 = float(0.5 * (np.percentile(dz, 84) - np.percentile(dz, 16)))
    return {
        "n": n,
        "sigma_nmad": round(nmad, 5),
        "sigma_68": round(sig68, 5),
        "median_dz": round(med, 5),
        "eta_0p05": round(float(np.mean(np.abs(dz) > 0.05)), 5),
        "eta_0p10": round(float(np.mean(np.abs(dz) > 0.10)), 5),
    }


def run_wise_test(spec: dict) -> dict:
    print("=== TEST 1: UNIONS ugrizz2 vs ugrizz2 + WISE W1/W2 (matched DESI DR1 LRG) ===", flush=True)
    # Load DESI DR1 LRG_full.dat.fits columns
    cols = ["RA", "DEC", "Z_not4clus", "ZWARN", "FLUX_W1", "FLUX_W2", "FLUX_IVAR_W1", "FLUX_IVAR_W2", "MW_TRANSMISSION_W1", "MW_TRANSMISSION_W2"]
    lrg = fitsio.read(str(DESI_LRG_FITS), ext=1, columns=cols)
    # Keep Northern sky Dec >= 28 for fast matching to UNIONS
    m_lrg = (lrg["DEC"] >= 28.0) & (lrg["ZWARN"] == 0) & (lrg["Z_not4clus"] >= 0.30) & (lrg["Z_not4clus"] < 1.6)
    lrg = lrg[m_lrg]
    print(f"DESI LRG Dec>=28 clean rows: {len(lrg):,}", flush=True)

    # Match to UNIONS spec.npz (both train for W1/W2 ZP calibration, and val for blind scoring!)
    zt_all = spec["z_true"].astype(float)
    ok_all = spec["ok"].astype(bool)
    f_all = spec["f"].astype(float)
    e_all = spec["e"].astype(float)
    ra_u = spec["ra"].astype(float)
    dec_u = spec["dec"].astype(float)
    split_u = spec["split"].astype(str)
    base_u = (zt_all >= 0.30) & (zt_all < 1.6) & (ok_all.sum(1) >= 3) & (spec["mask_flag"] == 0)
    idx_u = np.flatnonzero(base_u)

    xyz_l = np.column_stack([
        np.cos(np.deg2rad(lrg["DEC"])) * np.cos(np.deg2rad(lrg["RA"])),
        np.cos(np.deg2rad(lrg["DEC"])) * np.sin(np.deg2rad(lrg["RA"])),
        np.sin(np.deg2rad(lrg["DEC"])),
    ])
    tree = cKDTree(xyz_l)
    xyz_u = np.column_stack([
        np.cos(np.deg2rad(dec_u[idx_u])) * np.cos(np.deg2rad(ra_u[idx_u])),
        np.cos(np.deg2rad(dec_u[idx_u])) * np.sin(np.deg2rad(ra_u[idx_u])),
        np.sin(np.deg2rad(dec_u[idx_u])),
    ])
    max_chord = 2.0 * np.sin(np.deg2rad(1.0 / 3600.0) / 2.0)
    dist, j_lrg = tree.query(xyz_u, distance_upper_bound=max_chord)
    hit = np.isfinite(dist) & (j_lrg < len(lrg))
    u_rows = idx_u[hit]
    l_rows = j_lrg[hit]
    print(f"Matched UNIONS spec.npz x DESI LRG: {len(u_rows):,} (val: {(split_u[u_rows]=='val').sum():,}, train: {(split_u[u_rows]=='train').sum():,})", flush=True)

    # Convert Legacy WISE nanomaggies -> dereddened uJy (1 nanomaggie = 3.631 uJy)
    fw1 = 3.631 * lrg["FLUX_W1"][l_rows] / np.maximum(lrg["MW_TRANSMISSION_W1"][l_rows], 0.1)
    fw2 = 3.631 * lrg["FLUX_W2"][l_rows] / np.maximum(lrg["MW_TRANSMISSION_W2"][l_rows], 0.1)
    iv1 = lrg["FLUX_IVAR_W1"][l_rows]
    iv2 = lrg["FLUX_IVAR_W2"][l_rows]
    ew1 = np.where(iv1 > 0, 3.631 / np.sqrt(np.maximum(iv1, 1e-30)) / np.maximum(lrg["MW_TRANSMISSION_W1"][l_rows], 0.1), np.nan)
    ew2 = np.where(iv2 > 0, 3.631 / np.sqrt(np.maximum(iv2, 1e-30)) / np.maximum(lrg["MW_TRANSMISSION_W2"][l_rows], 0.1), np.nan)
    ok_w1 = (iv1 > 0) & np.isfinite(fw1) & np.isfinite(ew1)
    ok_w2 = (iv2 > 0) & np.isfinite(fw2) & np.isfinite(ew2)

    # Load frostz library & trained p3_deep_akl + p2_sup_akm parameters
    meta = np.load(ZSED_ROOT / "data" / "library_lib1000uv_meta.npz")
    wave_um = meta["wave_um"].astype(np.float64)
    T0 = np.load(ZSED_ROOT / "data" / "library_lib1000uv_flux.npy").astype(np.float64)
    p_deep = dict(np.load(ZSED_ROOT / "bank" / "p3_deep_akl" / "params.npz"))
    p_sup = dict(np.load(ZSED_ROOT / "bank" / "p2_sup_akm" / "params.npz"))
    zg = zgrid()
    lntw = np.log(trap_weights(zg)).astype(np.float32)
    grp = colour_groups(wave_um, T0, G=6)
    H = hat_basis(wave_um)

    # Build modified template bank T_k(lam) = T0_k * exp((a0 + a_k) @ H^T)
    T_mod = T0 * np.exp((p_deep["a"] + p_deep["a0"][None, :]) @ H.T)
    R8 = build_response(wave_um, zg, include_wise=True)
    # Phi8: [nz, K, 8]
    Phi8 = np.einsum("zbl,kl->zkb", R8, T_mod).astype(np.float32)
    g6 = np.exp(p_deep["g"]).astype(np.float32)
    Phi8[:, :, :6] *= g6[None, None, :]

    # Calibrate W1/W2 zero-point scale (g_w1, g_w2) and fractional floor on TRAIN split (strictly no val leakage!)
    is_tr = split_u[u_rows] == "train"
    is_va = split_u[u_rows] == "val"
    rng = np.random.default_rng(42)
    tr_idx = np.flatnonzero(is_tr)
    if len(tr_idx) > 8000:
        tr_idx = rng.choice(tr_idx, 8000, replace=False)

    # For each train galaxy at its true z, compute best optical amplitude A and median observed/model ratio in W1, W2
    ratios_w1, ratios_w2 = [], []
    alpha6 = np.exp(p_deep["lnalpha"])
    sig6 = np.exp(p_deep["lnsig"])
    for idx_i in tr_idx:
        ur = u_rows[idx_i]
        zt = zt_all[ur]
        iz = int(np.argmin(np.abs(zg - zt)))
        fb6, eb6, okb6 = f_all[ur], e_all[ur], ok_all[ur]
        v6 = (eb6 * alpha6) ** 2 + (np.maximum(fb6, 0.0) * sig6) ** 2
        w6 = np.where(okb6, 1.0 / v6, 0.0)
        p6 = Phi8[iz, :, :6]  # [K, 6]
        num = p6 @ (w6 * fb6)
        den = np.maximum((p6 * p6) @ w6, 1e-30)
        A = np.maximum(num / den, 1.0 / np.sqrt(den))
        chi2 = np.sum(w6 * fb6 * fb6) - 2 * A * num + A * A * den
        kb = int(np.argmin(chi2))
        Ab = A[kb]
        if ok_w1[idx_i] and fw1[idx_i] > 0 and Phi8[iz, kb, 6] > 0:
            ratios_w1.append(fw1[idx_i] / (Ab * Phi8[iz, kb, 6]))
        if ok_w2[idx_i] and fw2[idx_i] > 0 and Phi8[iz, kb, 7] > 0:
            ratios_w2.append(fw2[idx_i] / (Ab * Phi8[iz, kb, 7]))

    g_w1 = float(np.median(ratios_w1))
    g_w2 = float(np.median(ratios_w2))
    sig_w1 = float(np.clip(1.4826 * np.median(np.abs(np.log(ratios_w1) - np.log(g_w1))), 0.05, 0.25))
    sig_w2 = float(np.clip(1.4826 * np.median(np.abs(np.log(ratios_w2) - np.log(g_w2))), 0.08, 0.30))
    print(f"Calibrated WISE on train split: g_W1={g_w1:.3f} (sig={sig_w1:.3f}), g_W2={g_w2:.3f} (sig={sig_w2:.3f})", flush=True)
    Phi8[:, :, 6] *= g_w1
    Phi8[:, :, 7] *= g_w2

    # Evaluate on held-out VAL split (10,000 random val galaxies -> ~2,500+ per bin, ~5 min runtime)
    va_idx = np.flatnonzero(is_va)
    if len(va_idx) > 10000:
        va_idx = np.sort(rng.choice(va_idx, 10000, replace=False))
    u_va = u_rows[va_idx]
    f6_va = f_all[u_va]
    e6_va = e_all[u_va]
    ok6_va = ok_all[u_va]
    zt_va = zt_all[u_va]

    # Reference magnitude (same as model.py)
    mref = np.full(len(u_va), np.nan)
    for b in (2, 3, 1):
        use = np.isnan(mref) & ok6_va[:, b]
        mref[use] = 23.9 - 2.5 * np.log10(np.maximum(f6_va[use, b], 1e-3))
    mref = np.clip(np.nan_to_num(mref, nan=M0), *MCLIP).astype(np.float32)

    print(f"Fitting {len(u_va):,} held-out val LRG galaxies with ugrizz2 alone vs ugrizz2 + W1/W2...", flush=True)
    res_6 = fit_frostz_numpy(
        f6_va, e6_va, ok6_va, mref, Phi8[:, :, :6],
        p_deep["lnalpha"], p_deep["lnsig"], zg, lntw, grp, p_deep, p_sup,
    )
    f8_va = np.column_stack([f6_va, fw1[va_idx], fw2[va_idx]])
    e8_va = np.column_stack([e6_va, ew1[va_idx], ew2[va_idx]])
    ok8_va = np.column_stack([ok6_va, ok_w1[va_idx], ok_w2[va_idx]])
    lnalpha8 = np.concatenate([p_deep["lnalpha"], [0.0, 0.0]])
    lnsig8 = np.concatenate([p_deep["lnsig"], [np.log(sig_w1), np.log(sig_w2)]])
    res_8 = fit_frostz_numpy(
        f8_va, e8_va, ok8_va, mref, Phi8,
        lnalpha8, lnsig8, zg, lntw, grp, p_deep, p_sup,
    )

    # Parity check against stored spec_learnt_mix50.parquet
    stored = pd.read_parquet(ZSED_ROOT / "bank" / "p3_deep_akl" / "fits" / "spec_learnt_mix50.parquet").set_index("row").reindex(u_va)
    parity_dz = float(np.nanmedian(np.abs(res_6["z50"].to_numpy() - stored["z50"].to_numpy())))
    print(f"Parity check |z50_numpy - z50_stored| median = {parity_dz:.6f}", flush=True)

    # Compare ugrizz2 vs ugrizz2+W1W2 across z bins and szn cuts
    out = {
        "n_matched_total": int(len(u_rows)),
        "n_val_tested": int(len(u_va)),
        "parity_median_abs_dz": round(parity_dz, 6),
        "wise_cal": {"g_w1": round(g_w1, 4), "g_w2": round(g_w2, 4), "sig_w1": round(sig_w1, 4), "sig_w2": round(sig_w2, 4)},
        "bins": {},
    }
    for name, df in (("ugrizz2", res_6), ("ugrizz2_W1W2", res_8)):
        df["szn"] = (df["z84"] - df["z16"]) / (2.0 * (1.0 + df["z50"]))
        df["unimod"] = np.abs(df["z_ml"] - df["z50"]) / (1.0 + df["z50"])
        df["z_true"] = zt_va

    for z1, z2 in [(0.4, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.2)]:
        bkey = f"{z1:.1f}-{z2:.1f}"
        out["bins"][bkey] = {}
        # Fixed true-z shell AND photo-z selected comparisons
        m_true = (zt_va >= z1) & (zt_va < z2)
        out["bins"][bkey]["fixed_ztrue_ugrizz2"] = photoz_metrics(res_6.loc[m_true, "z50"].to_numpy(), zt_va[m_true])
        out["bins"][bkey]["fixed_ztrue_ugrizz2_W1W2"] = photoz_metrics(res_8.loc[m_true, "z50"].to_numpy(), zt_va[m_true])

        for sz_cut in (0.030, 0.020, 0.015):
            # Clean chi2 cut scaled by number of bands (chi2_min < 9.5 for 6-band, < 12.5 for 8-band)
            m6 = (~res_6["fail"]) & (res_6["chi2_min"] < 9.5) & (res_6["odds"] >= 0.90) & (res_6["nband"] >= 5) & (res_6["z50"] >= z1) & (res_6["z50"] < z2) & (res_6["szn"] <= sz_cut)
            m8 = (~res_8["fail"]) & (res_8["chi2_min"] < 12.5) & (res_8["odds"] >= 0.90) & (res_8["nband"] >= 7) & (res_8["z50"] >= z1) & (res_8["z50"] < z2) & (res_8["szn"] <= sz_cut)
            out["bins"][bkey][f"szn<={sz_cut:.3f}_ugrizz2"] = photoz_metrics(res_6.loc[m6, "z50"].to_numpy(), zt_va[m6])
            out["bins"][bkey][f"szn<={sz_cut:.3f}_ugrizz2_W1W2"] = photoz_metrics(res_8.loc[m8, "z50"].to_numpy(), zt_va[m8])
    return out


def run_euclid_test(spec: dict) -> dict:
    print("\n=== TEST 2: UNIONS ugrizz2 frostz vs Euclid DR1 north_h225 (VIS+YJH+ext) ===", flush=True)
    efiles = sorted(glob.glob(str(EUCLID_N_DIR / "*.fits")))
    # Load held-out val UNIONS rows in the Euclid north_h225 box: RA 127-189, Dec 59-81
    zt_all = spec["z_true"].astype(float)
    ok_all = spec["ok"].astype(bool)
    ra_u = spec["ra"].astype(float)
    dec_u = spec["dec"].astype(float)
    in_box = (
        (spec["split"] == "val")
        & (ra_u >= 127.0) & (ra_u <= 189.0)
        & (dec_u >= 59.0) & (dec_u <= 81.0)
        & (zt_all >= 0.30) & (zt_all < 1.8)
        & (ok_all.sum(1) >= 3)
        & (spec["mask_flag"] == 0)
    )
    u_rows = np.flatnonzero(in_box)
    print(f"UNIONS val spec-z in Euclid north_h225 box: {len(u_rows):,}", flush=True)
    if len(u_rows) == 0:
        return {"n_matched": 0}

    stored = pd.read_parquet(ZSED_ROOT / "bank" / "p3_deep_akl" / "fits" / "spec_learnt_mix50.parquet").set_index("row").reindex(u_rows)
    xyz_u = np.column_stack([
        np.cos(np.deg2rad(dec_u[u_rows])) * np.cos(np.deg2rad(ra_u[u_rows])),
        np.cos(np.deg2rad(dec_u[u_rows])) * np.sin(np.deg2rad(ra_u[u_rows])),
        np.sin(np.deg2rad(dec_u[u_rows])),
    ])
    tree_u = cKDTree(xyz_u)
    max_chord = 2.0 * np.sin(np.deg2rad(1.0 / 3600.0) / 2.0)

    matches = []
    for ef in efiles:
        d = fitsio.read(ef, ext=1, columns=["m_right_ascension", "m_declination", "pz_phz_median", "pz_phz_70_int", "pz_phz_flags", "cl_phz_star_prob"])
        ra_e = d["m_right_ascension"].astype(float)
        dec_e = d["m_declination"].astype(float)
        xyz_e = np.column_stack([np.cos(np.deg2rad(dec_e)) * np.cos(np.deg2rad(ra_e)), np.cos(np.deg2rad(dec_e)) * np.sin(np.deg2rad(ra_e)), np.sin(np.deg2rad(dec_e))])
        dist, idx = tree_u.query(xyz_e, distance_upper_bound=max_chord)
        hit = np.isfinite(dist) & (idx < len(u_rows))
        if hit.any():
            hi = np.flatnonzero(hit)
            ui = idx[hit]
            matches.append(pd.DataFrame({
                "u_idx": ui,
                "z_true": zt_all[u_rows[ui]],
                "z_unions": stored["z50"].to_numpy()[ui],
                "szn_unions": ((stored["z84"] - stored["z16"]) / (2.0 * (1.0 + stored["z50"]))).to_numpy()[ui],
                "chi2_unions": stored["chi2_min"].to_numpy()[ui],
                "fail_unions": stored["fail"].to_numpy()[ui],
                "z_euclid": d["pz_phz_median"][hi].astype(float),
                "szn_euclid": ((d["pz_phz_70_int"][hi, 1].astype(float) - d["pz_phz_70_int"][hi, 0].astype(float)) / (2.0 * (1.0 + np.maximum(d["pz_phz_median"][hi].astype(float), 0.0)))),
                "euc_flag": d["pz_phz_flags"][hi].astype(np.int64),
                "star_prob": d["cl_phz_star_prob"][hi].astype(float),
            }))

    if not matches:
        return {"n_matched": 0}
    mdf = pd.concat(matches, ignore_index=True).drop_duplicates("u_idx")
    mdf = mdf[(mdf["z_euclid"] > 0) & (mdf["euc_flag"] == 0) & (mdf["star_prob"] < 0.5) & (~mdf["fail_unions"])]
    print(f"Matched UNIONS val x Euclid DR1 north_h225 clean rows: {len(mdf):,}", flush=True)

    out = {"n_matched": int(len(mdf)), "bins": {}}
    for z1, z2 in [(0.4, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.2), (1.2, 1.5)]:
        bkey = f"{z1:.1f}-{z2:.1f}"
        sub = mdf[(mdf["z_true"] >= z1) & (mdf["z_true"] < z2)]
        # Also test simple inverse-variance combination of UNIONS frostz + Euclid DR1
        w_u = 1.0 / np.maximum(sub["szn_unions"].to_numpy(), 0.01) ** 2
        w_e = 1.0 / np.maximum(sub["szn_euclid"].to_numpy(), 0.01) ** 2
        z_comb = (w_u * sub["z_unions"].to_numpy() + w_e * sub["z_euclid"].to_numpy()) / (w_u + w_e)
        out["bins"][bkey] = {
            "unions_frostz": photoz_metrics(sub["z_unions"].to_numpy(), sub["z_true"].to_numpy()),
            "euclid_dr1_phz": photoz_metrics(sub["z_euclid"].to_numpy(), sub["z_true"].to_numpy()),
            "invvar_combined": photoz_metrics(z_comb, sub["z_true"].to_numpy()),
        }
    return out


def make_multiband_figure(wise_res: dict, euc_res: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=160)
    z_bins = ["0.4-0.6", "0.6-0.8", "0.8-1.0", "1.0-1.2"]
    xc = np.array([0.5, 0.7, 0.9, 1.1])

    # Panel 1: WISE W1/W2 gain on matched DESI LRGs
    y6 = [wise_res["bins"][b]["fixed_ztrue_ugrizz2"].get("sigma_nmad", np.nan) for b in z_bins]
    y8 = [wise_res["bins"][b]["fixed_ztrue_ugrizz2_W1W2"].get("sigma_nmad", np.nan) for b in z_bins]
    y6_q = [wise_res["bins"][b]["szn<=0.020_ugrizz2"].get("sigma_nmad", np.nan) for b in z_bins]
    y8_q = [wise_res["bins"][b]["szn<=0.020_ugrizz2_W1W2"].get("sigma_nmad", np.nan) for b in z_bins]
    ax1.plot(xc, y6, "--o", color="#457b9d", lw=2, label="UNIONS ugrizz2 (all matched LRGs)")
    ax1.plot(xc, y8, "-o", color="#1d3557", lw=2.2, label="UNIONS ugrizz2 + WISE W1/W2 (all matched LRGs)")
    ax1.plot(xc, y6_q, "--s", color="#e9c46a", lw=1.8, label="UNIONS ugrizz2 (clean, σ_z ≤ 0.020)")
    ax1.plot(xc, y8_q, "-s", color="#e76f51", lw=2.2, label="UNIONS ugrizz2 + W1/W2 (clean, σ_z ≤ 0.020)")
    ax1.axhline(0.010, color="#2a9d8f", ls=":", lw=1.3, label="Target σ_NMAD = 0.010")
    ax1.set_title("Matched DESI DR1 LRGs: Adding WISE W1/W2 to frostz", fontweight="bold")
    ax1.set_xlabel("Redshift bin center z")
    ax1.set_ylabel(r"$\sigma_{\mathrm{NMAD}}$ [held-out val]")
    ax1.set_ylim(0.005, 0.040)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.2)

    # Panel 2: Euclid DR1 north_h225 NIR comparison
    zb2 = ["0.4-0.6", "0.6-0.8", "0.8-1.0", "1.0-1.2", "1.2-1.5"]
    xc2 = np.array([0.5, 0.7, 0.9, 1.1, 1.35])
    if euc_res.get("n_matched", 0) > 0:
        yu = [euc_res["bins"][b]["unions_frostz"].get("sigma_nmad", np.nan) for b in zb2]
        ye = [euc_res["bins"][b]["euclid_dr1_phz"].get("sigma_nmad", np.nan) for b in zb2]
        yc = [euc_res["bins"][b]["invvar_combined"].get("sigma_nmad", np.nan) for b in zb2]
        ax2.plot(xc2, yu, "--o", color="#457b9d", lw=2, label="UNIONS ugrizz2 frostz")
        ax2.plot(xc2, ye, "-^", color="#2a9d8f", lw=2.2, label="Euclid DR1 PHZ (VIS+YJH+ext)")
        ax2.plot(xc2, yc, "-s", color="#e76f51", lw=2.2, label="Inv-var combined UNIONS + Euclid")
    ax2.axhline(0.010, color="#2a9d8f", ls=":", lw=1.3)
    ax2.set_title("Matched Euclid DR1 North (Dec +60°–+80°): NIR Gain", fontweight="bold")
    ax2.set_xlabel("Redshift bin center z")
    ax2.set_ylabel(r"$\sigma_{\mathrm{NMAD}}$ [held-out val]")
    ax2.set_ylim(0.005, 0.090)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "multiband_wise_euclid_comparison.png", dpi=160)
    plt.close(fig)


def main() -> None:
    spec = np.load(ZSED_ROOT / "data" / "spec.npz", allow_pickle=True)
    wise_res = run_wise_test(spec)
    euc_res = run_euclid_test(spec)
    out = {"wise_w1w2_test": wise_res, "euclid_north_test": euc_res}
    out_json = PROD_DIR / "multiband_wise_euclid.json"
    out_json.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_json}", flush=True)
    make_multiband_figure(wise_res, euc_res)

    print("\n=== SUMMARY: WISE W1/W2 GAIN ON MATCHED DESI LRGs ===")
    for b in ("0.4-0.6", "0.6-0.8", "0.8-1.0", "1.0-1.2"):
        d = wise_res["bins"][b]
        f6, f8 = d["fixed_ztrue_ugrizz2"], d["fixed_ztrue_ugrizz2_W1W2"]
        q6, q8 = d["szn<=0.020_ugrizz2"], d["szn<=0.020_ugrizz2_W1W2"]
        print(
            f"  z=[{b}): ALL ugrizz2={f6.get('sigma_nmad','-')} (eta10={f6.get('eta_0p10',0)*100:.2f}%, N={f6.get('n',0)}) "
            f"-> +W1W2={f8.get('sigma_nmad','-')} (eta10={f8.get('eta_0p10',0)*100:.2f}%) | "
            f"szn<=0.020: {q6.get('sigma_nmad','-')} (N={q6.get('n',0)}) -> +W1W2={q8.get('sigma_nmad','-')} (N={q8.get('n',0)}, eta10={q8.get('eta_0p10',0)*100:.2f}%)"
        )

    if euc_res.get("n_matched", 0) > 0:
        print("\n=== SUMMARY: EUCLID DR1 NORTH MATCHED ===")
        for b in ("0.4-0.6", "0.6-0.8", "0.8-1.0", "1.0-1.2", "1.2-1.5"):
            d = euc_res["bins"][b]
            u, e, c = d["unions_frostz"], d["euclid_dr1_phz"], d["invvar_combined"]
            print(
                f"  z=[{b}) N={u.get('n',0):5d}: UNIONS={u.get('sigma_nmad','-')} (eta10={u.get('eta_0p10',0)*100:.1f}%) "
                f"| Euclid={e.get('sigma_nmad','-')} (eta10={e.get('eta_0p10',0)*100:.1f}%, med={e.get('median_dz',0):+.4f}) "
                f"| Comb={c.get('sigma_nmad','-')} (eta10={c.get('eta_0p10',0)*100:.1f}%)"
            )


if __name__ == "__main__":
    main()
