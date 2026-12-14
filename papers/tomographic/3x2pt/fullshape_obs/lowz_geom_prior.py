#!/usr/bin/env python
"""Test pure geometric comoving-volume prior on real LSx v0.92 z0_lowz (0.05-0.15).

Follows `spherex/spherex-allsky/lowz-desi-features-diagnosis-and-fix`:
Applies the zero-retraining, magnitude/colour-free pure geometric prior
    P_prior(z) proportional to min(z / z_cap, 1)^2
(testing z_cap = 0.10 recommended default and z_cap = 0.12) directly to the
full-sky stored L11 P(z) posteriors (`fullsky_v2/pz/L11/*.pz.parquet`),
recomputes (z16, z50, z84, sigma_z_norm), re-applies the clustering selection
(0.05 <= z < 0.15, sigma_z_norm <= 0.0429) on the clustering mask, and tests:
  1. Spec-z truth scatter (bright r<19.5 vs faint r>=19.5 sigma_NMAD(chi),
     3.2x blow-up ratio, low-z downward plume fraction, radial bias).
  2. Full-sky 5-fold spatial CV imaging weights (`w_cv`) and North (DR9N) vs
     South (DR10S) 3D P_l(k) & xi_l(s) null test (checking whether the +15%
     N-S excess clears).
  3. Radial photo-z smearing check (observed P_2/P_0 vs updated truth kernel).

Strictly blinded for cosmology.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_LSX_RELEASE = Path("/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92")
DEFAULT_PZ_DIR = Path("/project/6001537/cmurray/spherex-allsky/zsed_2026-11-07/fullsky_v2/pz/L11")
DEFAULT_TRUTH_PARQUET = Path("/scratch/cmurray/spherex-allsky/bao_2026-11-14/work/thin/truth_rows.parquet")

PRIOR_VARIANTS = ("flat", "geom010", "geom012")
Z_LO, Z_HI = 0.05, 0.15
SIGMA_Z_CUT = 0.0429


def _cdf_and_quantiles(p: np.ndarray, zg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (z16, z50, z84) from unnormalized PDF array p (N, Nz) on grid zg."""
    dz = np.diff(zg)
    seg = 0.5 * (p[:, 1:] + p[:, :-1]) * dz[None, :]
    F = np.concatenate([np.zeros((p.shape[0], 1), dtype=np.float64), np.cumsum(seg, axis=1)], axis=1)
    tot = F[:, -1:]
    ok = tot[:, 0] > 0
    F = np.divide(F, np.where(tot > 0, tot, 1.0))

    nz = F.shape[1]
    rows = np.arange(p.shape[0])
    qs = []
    for lv in (0.16, 0.50, 0.84):
        k = np.clip((F < lv).sum(axis=1), 1, nz - 1)
        f0 = F[rows, k - 1]
        f1 = F[rows, k]
        denom = np.where(f1 > f0, f1 - f0, 1.0)
        t = np.where(f1 > f0, (lv - f0) / denom, 1.0)
        z_q = zg[k - 1] + np.clip(t, 0.0, 1.0) * (zg[k] - zg[k - 1])
        z_q = np.where(ok, z_q, np.nan)
        qs.append(z_q.astype(np.float32))
    return qs[0], qs[1], qs[2]


def _process_cell_pz(args: tuple[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Worker: decode u8log P(z) for targetids in one cell and compute flat/geom010/geom012 quantiles."""
    import pyarrow.parquet as pq

    pz_path_str, wanted_tids = args
    pf = pq.ParquetFile(pz_path_str)
    meta = json.loads(pf.schema_arrow.metadata[b"pz"].decode())
    zg = np.asarray(meta["zgrid"], dtype=np.float64)
    u8_range = float(meta.get("u8log_range", 20.0))

    tbl = pf.read(columns=["targetid", "pz_ok", "pz_u8log_v"])
    tids = tbl["targetid"].to_numpy(zero_copy_only=False)
    # Match wanted_tids (sorted)
    pos = np.searchsorted(wanted_tids, tids)
    in_bounds = pos < wanted_tids.size
    hit = np.zeros(tids.size, dtype=bool)
    hit[in_bounds] = wanted_tids[pos[in_bounds]] == tids[in_bounds]
    if not np.any(hit):
        return np.empty(0, dtype=np.int64), {}

    hit_idx = np.flatnonzero(hit)
    matched_tids = tids[hit_idx].astype(np.int64)
    pz_ok = tbl["pz_ok"].to_numpy(zero_copy_only=False)[hit_idx].astype(bool)

    # Extract fixed-length uint8 array (N_hit, Nz) via PyArrow list values
    sub_col = tbl["pz_u8log_v"].take(hit_idx)
    # Handle any null rows safely
    nz = zg.size
    u = np.zeros((hit_idx.size, nz), dtype=np.uint8)
    valid_list = np.zeros(hit_idx.size, dtype=bool)
    for i, val in enumerate(sub_col.to_pylist()):
        if val is not None and len(val) == nz:
            u[i] = val
            valid_list[i] = True
    ok = pz_ok & valid_list

    # Decode in chunks to keep RAM modest
    n = hit_idx.size
    out = {
        "z50_flat": np.full(n, np.nan, dtype=np.float32),
        "z16_flat": np.full(n, np.nan, dtype=np.float32),
        "z84_flat": np.full(n, np.nan, dtype=np.float32),
        "z50_g10": np.full(n, np.nan, dtype=np.float32),
        "z16_g10": np.full(n, np.nan, dtype=np.float32),
        "z84_g10": np.full(n, np.nan, dtype=np.float32),
        "z50_g12": np.full(n, np.nan, dtype=np.float32),
        "z16_g12": np.full(n, np.nan, dtype=np.float32),
        "z84_g12": np.full(n, np.nan, dtype=np.float32),
    }

    prior_g10 = np.minimum(zg / 0.10, 1.0) ** 2
    prior_g12 = np.minimum(zg / 0.12, 1.0) ** 2

    ok_idx = np.flatnonzero(ok)
    chunk = 8192
    for s in range(0, ok_idx.size, chunk):
        sl = ok_idx[s : s + chunk]
        uc = u[sl].astype(np.float64)
        p_flat = np.where(uc > 0, np.exp(-(255.0 - uc) * u8_range / 255.0), 0.0)
        z16, z50, z84 = _cdf_and_quantiles(p_flat, zg)
        out["z16_flat"][sl], out["z50_flat"][sl], out["z84_flat"][sl] = z16, z50, z84

        z16, z50, z84 = _cdf_and_quantiles(p_flat * prior_g10[None, :], zg)
        out["z16_g10"][sl], out["z50_g10"][sl], out["z84_g10"][sl] = z16, z50, z84

        z16, z50, z84 = _cdf_and_quantiles(p_flat * prior_g12[None, :], zg)
        out["z16_g12"][sl], out["z50_g12"][sl], out["z84_g12"][sl] = z16, z50, z84

    return matched_tids, out


def stage_prep(
    prep_dir: Path,
    out_dir: Path,
    release_dir: Path = DEFAULT_LSX_RELEASE,
    pz_dir: Path = DEFAULT_PZ_DIR,
    truth_parquet: Path = DEFAULT_TRUTH_PARQUET,
    workers: int = 16,
) -> None:
    """Apply pure geometric volume prior to full-sky L11 P(z) for low-z galaxies & truth."""
    import healpy as hp
    import pandas as pd
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build clustering mask pix256 -> modal region from ran.npz
    ran = np.load(prep_dir / "ran.npz")
    n_pix = hp.nside2npix(256)
    pix_reg = np.full(n_pix, -1, dtype=np.int8)
    counts = np.zeros((3, n_pix), dtype=np.int32)
    for reg in (0, 1, 2):
        mr = ran["region"] == reg
        counts[reg] = np.bincount(ran["pix256"][mr], minlength=n_pix)
    has_ran = counts.sum(axis=0) > 0
    pix_reg[has_ran] = np.argmax(counts[:, has_ran], axis=0).astype(np.int8)
    print(f"[lowz-prep] Clustering mask covers {int(np.sum(has_ran)):,} NSIDE=256 pixels", flush=True)

    # 2. Load r2 weights for exact region/w_sel/w_sys on existing clustering galaxies
    W = pd.read_parquet(
        release_dir / "LSx_v0.92_weights_r2.parquet",
        columns=["targetid", "region", "w_sel", "w_sys", "w"],
    )
    w_tid = W["targetid"].to_numpy(np.int64)
    w_order = np.argsort(w_tid)
    w_tid_s = w_tid[w_order]
    w_reg_s = W["region"].to_numpy(np.int8)[w_order]
    w_sel_s = W["w_sel"].to_numpy(np.float32)[w_order]
    w_sys_s = W["w_sys"].to_numpy(np.float32)[w_order]
    w_tot_s = W["w"].to_numpy(np.float32)[w_order]
    del W, w_tid, w_order

    # 3. Load truth_rows for z_true < 0.25 or z_est < 0.25
    T = pd.read_parquet(truth_parquet)
    tm = (T["z_true"].to_numpy() < 0.25) | (T["z_est"].to_numpy() < 0.25)
    T = T.loc[tm].reset_index(drop=True)
    truth_tids = np.sort(T["targetid"].to_numpy(np.int64))
    print(f"[lowz-prep] Selected {len(T):,} low-z spec-z truth rows", flush=True)

    # 4. Stream LSx_v0.92.parquet for galaxies on the clustering mask with z_est < 0.25
    #    (plus any truth_tids even if z_est >= 0.25)
    cat_path = release_dir / "LSx_v0.92.parquet"
    cols = [
        "targetid", "ra", "dec", "z_est", "z16", "z84", "sigma_z_norm",
        "mag_r", "zq_fit", "is_star_v4", "list", "ckey",
    ]
    pf = pq.ParquetFile(cat_path)
    parts = []
    for batch in pf.iter_batches(batch_size=4_000_000, columns=cols):
        df = batch.to_pandas()
        tids_b = df["targetid"].to_numpy(np.int64)
        is_gal = (
            df["zq_fit"].to_numpy(bool)
            & (~df["is_star_v4"].to_numpy(bool))
            & df["list"].isin([0, 1, 4]).to_numpy(bool)
        )
        z_b = df["z_est"].to_numpy(np.float32)
        low_z = is_gal & np.isfinite(z_b) & (z_b > 0.0) & (z_b < 0.25)
        # Check clustering mask for low-z galaxies
        keep = np.zeros(len(df), dtype=bool)
        if np.any(low_z):
            idx_lz = np.flatnonzero(low_z)
            px = hp.ang2pix(256, df["ra"].to_numpy(np.float64)[idx_lz], df["dec"].to_numpy(np.float64)[idx_lz], lonlat=True)
            in_mask = pix_reg[px] >= 0
            keep[idx_lz[in_mask]] = True
        # Also keep any truth_tids so we get their ckey & P(z)
        pos_t = np.searchsorted(truth_tids, tids_b)
        in_b = pos_t < truth_tids.size
        is_tr = np.zeros(len(df), dtype=bool)
        is_tr[in_b] = truth_tids[pos_t[in_b]] == tids_b[in_b]
        keep |= is_tr
        if np.any(keep):
            parts.append(df.loc[keep])

    G = pd.concat(parts, ignore_index=True)
    del parts
    print(f"[lowz-prep] Streamed {len(G):,} low-z mask/truth candidate galaxies across {G['ckey'].nunique()} cells", flush=True)

    # 5. Decode P(z) in parallel by cell
    tasks = []
    for ckey, grp in G.groupby("ckey", sort=False):
        pz_file = pz_dir / f"{ckey}.pz.parquet"
        if not pz_file.exists():
            continue
        tids_c = np.sort(grp["targetid"].to_numpy(np.int64))
        tasks.append((str(pz_file), tids_c))

    all_tids = []
    all_res: dict[str, list[np.ndarray]] = {
        k: [] for k in (
            "z50_flat", "z16_flat", "z84_flat",
            "z50_g10", "z16_g10", "z84_g10",
            "z50_g12", "z16_g12", "z84_g12",
        )
    }
    print(f"[lowz-prep] Decoding {len(tasks)} cell P(z) files with {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for tids_c, res_c in ex.map(_process_cell_pz, tasks, chunksize=4):
            if tids_c.size > 0:
                all_tids.append(tids_c)
                for k in all_res:
                    all_res[k].append(res_c[k])

    dec_tids = np.concatenate(all_tids)
    dec_order = np.argsort(dec_tids)
    dec_tids = dec_tids[dec_order]
    dec = {k: np.concatenate(v)[dec_order] for k, v in all_res.items()}
    print(f"[lowz-prep] Decoded P(z) for {dec_tids.size:,} galaxies", flush=True)

    # Map decoded columns back to G
    g_tids = G["targetid"].to_numpy(np.int64)
    pos = np.searchsorted(dec_tids, g_tids)
    in_b = pos < dec_tids.size
    hit = np.zeros(g_tids.size, dtype=bool)
    hit[in_b] = dec_tids[pos[in_b]] == g_tids[in_b]

    for k, arr in dec.items():
        col = np.full(g_tids.size, np.nan, dtype=np.float32)
        col[hit] = arr[pos[hit]]
        G[k] = col

    # Closure check: |z50_flat - z_est|
    m_cl = np.isfinite(G["z50_flat"].to_numpy()) & np.isfinite(G["z_est"].to_numpy()) & (G["z_est"].to_numpy() >= 0.05) & (G["z_est"].to_numpy() < 0.15)
    closure_med = float(np.median(np.abs(G["z50_flat"].to_numpy()[m_cl] - G["z_est"].to_numpy()[m_cl])))
    print(f"[lowz-prep] u8log closure check on [0.05, 0.15): median |z50_flat - z_est| = {closure_med:.6f}", flush=True)

    # Assign pix256, region, and r2 weights
    ra = G["ra"].to_numpy(np.float64)
    dec_deg = G["dec"].to_numpy(np.float64)
    pix256 = hp.ang2pix(256, ra, dec_deg, lonlat=True).astype(np.int32)
    region = pix_reg[pix256].copy()

    # Override region & weights where present in LSx_v0.92_weights_r2.parquet
    pos_w = np.searchsorted(w_tid_s, g_tids)
    in_bw = pos_w < w_tid_s.size
    hit_w = np.zeros(g_tids.size, dtype=bool)
    hit_w[in_bw] = w_tid_s[pos_w[in_bw]] == g_tids[in_bw]

    w_tot = np.ones(g_tids.size, dtype=np.float32)
    w_sel = np.ones(g_tids.size, dtype=np.float32)
    w_sys = np.ones(g_tids.size, dtype=np.float32)
    region[hit_w] = w_reg_s[pos_w[hit_w]]
    w_tot[hit_w] = w_tot_s[pos_w[hit_w]]
    w_sel[hit_w] = w_sel_s[pos_w[hit_w]]
    w_sys[hit_w] = w_sys_s[pos_w[hit_w]]

    in_mask_gal = (
        (region >= 0)
        & G["zq_fit"].to_numpy(bool)
        & (~G["is_star_v4"].to_numpy(bool))
        & G["list"].isin([0, 1, 4]).to_numpy(bool)
    )
    mag_r = G["mag_r"].to_numpy(np.float32)

    # 6. Export per-variant clustering samples for [0.05, 0.15) with sigma_z_norm <= 0.0429
    summary: dict[str, Any] = {
        "closure_median_abs_dz": closure_med,
        "variants": {},
        "truth": {},
    }

    z_est = G["z_est"].to_numpy(np.float64)
    sig_est = G["sigma_z_norm"].to_numpy(np.float32)
    base_sel = in_mask_gal & (z_est >= Z_LO) & (z_est < Z_HI) & (sig_est <= SIGMA_Z_CUT)

    variant_defs = {
        "flat": (
            G["z_est"].to_numpy(np.float64),
            (0.5 * (G["z84"].to_numpy(np.float32) - G["z16"].to_numpy(np.float32))).astype(np.float32),
            sig_est,
        ),
        "geom010": (
            G["z50_g10"].to_numpy(np.float64),
            (0.5 * (G["z84_g10"].to_numpy(np.float32) - G["z16_g10"].to_numpy(np.float32))).astype(np.float32),
            (0.5 * (G["z84_g10"].to_numpy(np.float32) - G["z16_g10"].to_numpy(np.float32)) / np.maximum(1.0 + G["z50_g10"].to_numpy(np.float32), 1e-6)).astype(np.float32),
        ),
        "geom012": (
            G["z50_g12"].to_numpy(np.float64),
            (0.5 * (G["z84_g12"].to_numpy(np.float32) - G["z16_g12"].to_numpy(np.float32))).astype(np.float32),
            (0.5 * (G["z84_g12"].to_numpy(np.float32) - G["z16_g12"].to_numpy(np.float32)) / np.maximum(1.0 + G["z50_g12"].to_numpy(np.float32), 1e-6)).astype(np.float32),
        ),
    }

    for vname, (zv, szv, sgnv) in variant_defs.items():
        m = in_mask_gal & np.isfinite(zv) & np.isfinite(sgnv) & (zv >= Z_LO) & (zv < Z_HI) & (sgnv <= SIGMA_Z_CUT)
        out_path = out_dir / f"gal_z0_lowz_{vname}.npz"
        np.savez(
            out_path,
            ra=ra[m],
            dec=dec_deg[m],
            z=zv[m],
            sigma_z=szv[m],
            sigma_z_norm=sgnv[m],
            w=w_tot[m],
            w_sel=w_sel[m],
            w_sys=w_sys[m],
            region=region[m],
            pix256=pix256[m],
            mag_r=mag_r[m],
        )
        n_dr9n = int(np.sum(m & (region == 0)))
        n_dr10s = int(np.sum(m & (region == 1)))
        n_inflow = int(np.sum(m & (~base_sel)))
        n_outflow = int(np.sum((~m) & base_sel))
        summary["variants"][vname] = {
            "n_gal": int(np.sum(m)),
            "n_dr9n": n_dr9n,
            "n_dr10s": n_dr10s,
            "n_inflow_from_outside": n_inflow,
            "n_outflow_from_base": n_outflow,
            "z_mean": float(np.mean(zv[m])),
            "med_sigma_z_norm": float(np.median(sgnv[m])),
            "med_mag_r": float(np.nanmedian(mag_r[m])),
            "file": str(out_path),
        }
        print(
            f"[lowz-prep] {vname:8s}: n_gal={int(np.sum(m)):,} (DR9N={n_dr9n:,}, DR10S={n_dr10s:,}, "
            f"+{n_inflow:,}/-{n_outflow:,}), z_mean={summary['variants'][vname]['z_mean']:.4f}, "
            f"med_sig={summary['variants'][vname]['med_sigma_z_norm']:.5f}",
            flush=True,
        )

    # 7. Evaluate spec-z truth scatter for flat vs geom010 vs geom012
    t_tids = T["targetid"].to_numpy(np.int64)
    pos_td = np.searchsorted(dec_tids, t_tids)
    in_btd = pos_td < dec_tids.size
    hit_td = np.zeros(t_tids.size, dtype=bool)
    hit_td[in_btd] = dec_tids[pos_td[in_btd]] == t_tids[in_btd]

    # Also get region for truth rows via G
    g_order = np.argsort(g_tids)
    g_tids_s = g_tids[g_order]
    g_reg_s = region[g_order]
    pos_tr = np.searchsorted(g_tids_s, t_tids)
    in_btr = pos_tr < g_tids_s.size
    hit_tr = np.zeros(t_tids.size, dtype=bool)
    hit_tr[in_btr] = g_tids_s[pos_tr[in_btr]] == t_tids[in_btr]
    t_reg = np.full(t_tids.size, -1, dtype=np.int8)
    t_reg[hit_tr] = g_reg_s[pos_tr[hit_tr]]

    z_true = T["z_true"].to_numpy(np.float64)
    t_mag_r = T["r"].to_numpy(np.float32)
    t_z_est = T["z_est"].to_numpy(np.float64)
    t_sig_est = T["sigma_z_norm"].to_numpy(np.float32)

    t_z50_g10 = np.full(t_tids.size, np.nan, dtype=np.float64)
    t_sig_g10 = np.full(t_tids.size, np.nan, dtype=np.float32)
    t_z50_g12 = np.full(t_tids.size, np.nan, dtype=np.float64)
    t_sig_g12 = np.full(t_tids.size, np.nan, dtype=np.float32)

    t_z50_g10[hit_td] = dec["z50_g10"][pos_td[hit_td]]
    t_sig_g10[hit_td] = (
        0.5 * (dec["z84_g10"][pos_td[hit_td]] - dec["z16_g10"][pos_td[hit_td]])
        / np.maximum(1.0 + dec["z50_g10"][pos_td[hit_td]], 1e-6)
    )
    t_z50_g12[hit_td] = dec["z50_g12"][pos_td[hit_td]]
    t_sig_g12[hit_td] = (
        0.5 * (dec["z84_g12"][pos_td[hit_td]] - dec["z16_g12"][pos_td[hit_td]])
        / np.maximum(1.0 + dec["z50_g12"][pos_td[hit_td]], 1e-6)
    )

    np.savez(
        out_dir / "truth_lowz_prior.npz",
        targetid=t_tids,
        z_true=z_true,
        mag_r=t_mag_r,
        region=t_reg,
        z_est=t_z_est,
        sigma_z_norm_flat=t_sig_est,
        z50_g10=t_z50_g10,
        sigma_z_norm_g10=t_sig_g10,
        z50_g12=t_z50_g12,
        sigma_z_norm_g12=t_sig_g12,
    )

    # Comoving distance helper (flat LCDM Omega_m=0.31)
    from scipy.integrate import quad

    om = 0.31
    zg_chi = np.linspace(0.0, 0.5, 5001)
    chi_g = np.array([quad(lambda zz: 2997.92458 / np.sqrt(om * (1 + zz) ** 3 + (1 - om)), 0.0, z)[0] for z in zg_chi])

    def _chi(z_arr):
        return np.interp(z_arr, zg_chi, chi_g)

    def _nmad(x):
        return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size >= 20 else float("nan")

    for vname, (zv, sgnv) in [
        ("flat", (t_z_est, t_sig_est)),
        ("geom010", (t_z50_g10, t_sig_g10)),
        ("geom012", (t_z50_g12, t_sig_g12)),
    ]:
        m = np.isfinite(zv) & np.isfinite(sgnv) & (zv >= Z_LO) & (zv < Z_HI) & (sgnv <= SIGMA_Z_CUT)
        dchi = _chi(zv[m]) - _chi(z_true[m])
        dz_norm = (zv[m] - z_true[m]) / (1.0 + z_true[m])
        mr = t_mag_r[m]
        reg_m = t_reg[m]
        m_br = mr < 19.5
        m_fa = mr >= 19.5
        sig_all = _nmad(dchi)
        sig_br = _nmad(dchi[m_br])
        sig_fa = _nmad(dchi[m_fa])
        plume = float(np.mean((z_true[m] > 0.08) & (z_true[m] < 0.15) & (zv[m] < z_true[m] - 0.025)))
        plume_deep = float(np.mean((z_true[m] > 0.08) & (z_true[m] < 0.15) & (zv[m] < z_true[m] - 0.045)))
        summary["truth"][vname] = {
            "n_truth": int(np.sum(m)),
            "sigma_nmad_chi_all": sig_all,
            "sigma_nmad_chi_bright_r195": sig_br,
            "sigma_nmad_chi_faint_r195": sig_fa,
            "faint_to_bright_ratio": float(sig_fa / sig_br) if sig_br > 0 else float("nan"),
            "sigma_nmad_dz_all": _nmad(dz_norm),
            "median_dchi": float(np.median(dchi)),
            "outlier_frac_dz005": float(np.mean(np.abs(dz_norm) > 0.05)),
            "lowz_plume_frac_d25": plume,
            "lowz_plume_frac_d45": plume_deep,
            "sigma_nmad_chi_dr9n": _nmad(dchi[reg_m == 0]),
            "sigma_nmad_chi_dr10s": _nmad(dchi[reg_m == 1]),
            "sigma_nmad_chi_faint_dr9n": _nmad(dchi[m_fa & (reg_m == 0)]),
            "sigma_nmad_chi_faint_dr10s": _nmad(dchi[m_fa & (reg_m == 1)]),
        }
        tr = summary["truth"][vname]
        print(
            f"[lowz-truth] {vname:8s}: n={tr['n_truth']:,}, sig_chi={tr['sigma_nmad_chi_all']:.2f} "
            f"(bright={tr['sigma_nmad_chi_bright_r195']:.2f}, faint={tr['sigma_nmad_chi_faint_r195']:.2f}, "
            f"ratio={tr['faint_to_bright_ratio']:.2f}x), plume_d25={100*tr['lowz_plume_frac_d25']:.2f}%, "
            f"med_dchi={tr['median_dchi']:+.2f}, DR9N/DR10S={tr['sigma_nmad_chi_dr9n']:.2f}/{tr['sigma_nmad_chi_dr10s']:.2f}",
            flush=True,
        )

    with open(out_dir / "lowz_prior_catalog_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[lowz-prep] Wrote {out_dir / 'lowz_prior_catalog_summary.json'}", flush=True)


def _eval_ns_split_fast(
    split_name: str,
    gal: dict[str, np.ndarray],
    ran: dict[str, np.ndarray],
    w_arr: np.ndarray,
    g_n: np.ndarray,
    g_s: np.ndarray,
    r_n: np.ndarray,
    r_s: np.ndarray,
    full_area_sr: dict[int, float],
    bg: Any,
    nthreads: int = 16,
    run_xi: bool = True,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Measure North vs South P_l(k) (100% gals/rans) and optionally xi_l(s) (20-patch JK)."""
    from scipy.stats import chi2 as chi2_dist
    from fullshape_obs.measure import K_EDGES, measure_pk_pypower, measure_xi_and_wp_pycorr, prepare_weighted_slice
    from fullshape_obs.null_tests import _chi2_pte, _split_area_sr, _subset_dict

    area_a = _split_area_sr(ran["region"], r_n, full_area_sr)
    area_b = _split_area_sr(ran["region"], r_s, full_area_sr)
    cat_a = prepare_weighted_slice(_subset_dict(gal, g_n), _subset_dict(ran, r_n), Z_LO, Z_HI, area_a, bg, w_override=w_arr[g_n], seed=3001)
    cat_b = prepare_weighted_slice(_subset_dict(gal, g_s), _subset_dict(ran, r_s), Z_LO, Z_HI, area_b, bg, w_override=w_arr[g_s], seed=3002)

    pk_a = measure_pk_pypower(cat_a, k_edges=K_EDGES, nmesh=384)
    pk_b = measure_pk_pypower(cat_b, k_edges=K_EDGES, nmesh=384)

    k = pk_a["k"]
    dpk = pk_a["poles"] - pk_b["poles"]
    var_dpk = pk_a["sigma_gauss"] ** 2 + pk_b["sigma_gauss"] ** 2
    m_sci = np.isfinite(k) & (k >= 0.02) & (k <= 0.20)
    m_lowk = np.isfinite(k) & (k < 0.02)

    pk_stats: dict[str, Any] = {}
    for idx, ell in enumerate((0, 2, 4)):
        pk_stats[f"P{ell}_sci"] = _chi2_pte(dpk[idx, m_sci], var_dpk[idx, m_sci])
        pk_stats[f"P{ell}_lowk"] = _chi2_pte(dpk[idx, m_lowk], var_dpk[idx, m_lowk])
        if ell == 0:
            pmean = 0.5 * (pk_a["poles"][0, m_sci] + pk_b["poles"][0, m_sci])
            pk_stats["P0_mean_frac_diff"] = float(np.mean(dpk[0, m_sci] / np.maximum(np.abs(pmean), 1.0)))

    arrays: dict[str, np.ndarray] = {
        "k": k,
        "pk_A": pk_a["poles"],
        "pk_B": pk_b["poles"],
        "sigma_pk_A": pk_a["sigma_gauss"],
        "sigma_pk_B": pk_b["sigma_gauss"],
    }
    xi_stats: dict[str, Any] = {}
    if run_xi:
        xi_a = measure_xi_and_wp_pycorr(cat_a, nthreads=nthreads, n_jk=20, max_gal_pair=250_000, max_ran_pair=750_000, seed=4001)
        xi_b = measure_xi_and_wp_pycorr(cat_b, nthreads=nthreads, n_jk=20, max_gal_pair=250_000, max_ran_pair=750_000, seed=4002)
        s = xi_a["s"]
        dxi = xi_a["xi_poles"] - xi_b["xi_poles"]
        var_dxi = xi_a["xi_err"] ** 2 + xi_b["xi_err"] ** 2
        m_s = np.isfinite(s) & (s >= 20.0) & (s <= 140.0)
        n_s = s.size
        for idx, ell in enumerate((0, 2)):
            sl = slice(idx * n_s, (idx + 1) * n_s)
            cov_d = xi_a["xi_cov"][sl, sl] + xi_b["xi_cov"][sl, sl]
            cov_sub = cov_d[np.ix_(m_s, m_s)]
            d_sub = dxi[idx, m_s]
            try:
                c2_full = float(d_sub @ np.linalg.solve(cov_sub, d_sub))
                dof = int(d_sub.size)
                xi_stats[f"xi{ell}_fullcov"] = {"chi2": c2_full, "dof": dof, "chi2_red": float(c2_full / dof), "pte": float(chi2_dist.sf(c2_full, dof))}
            except np.linalg.LinAlgError:
                xi_stats[f"xi{ell}_fullcov"] = _chi2_pte(dxi[idx, m_s], var_dxi[idx, m_s])
            xi_stats[f"xi{ell}_diag"] = _chi2_pte(dxi[idx, m_s], var_dxi[idx, m_s])
        arrays.update({"s": s, "xi_A": xi_a["xi_poles"], "xi_B": xi_b["xi_poles"], "err_xi_A": xi_a["xi_err"], "err_xi_B": xi_b["xi_err"]})

    summary = {
        "split": split_name,
        "n_gal_A": cat_a["n_gal"],
        "n_gal_B": cat_b["n_gal"],
        "z_eff_A": cat_a["z_eff"],
        "z_eff_B": cat_b["z_eff"],
        "pk_null": pk_stats,
        "xi_null": xi_stats,
    }
    xi_msg = f", xi0 fullcov PTE={xi_stats['xi0_fullcov']['pte']:.3f}" if run_xi else ""
    print(
        f"[lowz-null] {split_name}: P0 sci chi2/dof={pk_stats['P0_sci']['chi2']:.1f}/{pk_stats['P0_sci']['dof']} "
        f"(PTE={pk_stats['P0_sci']['pte']:.3g}, frac={100*pk_stats['P0_mean_frac_diff']:+.2f}%), "
        f"P2 sci PTE={pk_stats['P2_sci']['pte']:.3g}{xi_msg}",
        flush=True,
    )
    return summary, arrays


def stage_measure(prep_dir: Path, out_dir: Path, nthreads: int = 32, variant: str = "all") -> None:
    """Derive fresh 5-fold CV weights and run North vs South P_l(k) & xi_l(s) null tests."""
    from fullshape_obs import FIDUCIAL_COSMO
    from fullshape_obs.measure import K_EDGES, measure_pk_pypower, prepare_weighted_slice
    from fullshape_obs.systematics import DEFAULT_MAPS_FITS, analyze_slice_systematics
    from fullshape_obs.utils import FlatLCDMBackground, compute_region_areas_sr, write_json

    bg = FlatLCDMBackground(FIDUCIAL_COSMO["Omega_m"])
    ran_path = prep_dir / "ran.npz"
    ran = dict(np.load(ran_path))
    area_sr = compute_region_areas_sr(ran["region"], ran["pix256"], DEFAULT_MAPS_FITS)

    variants_to_run = PRIOR_VARIANTS if variant == "all" else (variant,)
    meas_summary: dict[str, Any] = {"variants": {}}

    for vname in variants_to_run:
        gal_path = out_dir / f"gal_z0_lowz_{vname}.npz"
        print(f"\n=== [lowz-meas] Variant: {vname} ===", flush=True)

        # 1. Fresh 5-fold spatial CV imaging weights on this exact sample
        sys_res = analyze_slice_systematics(f"z0_lowz_{vname}", gal_path, ran_path, DEFAULT_MAPS_FITS, out_dir)
        w_cv = np.load(out_dir / f"w_cv_z0_lowz_{vname}.npz")["w_cv"].astype(np.float64)

        gal = dict(np.load(gal_path))
        w_unw = np.ones(gal["z"].size, dtype=np.float64)
        g_n, g_s = gal["region"] == 0, gal["region"] == 1
        r_n, r_s = ran["region"] == 0, ran["region"] == 1

        # 2. North vs South null test: P_l(k) for unweighted & cv (& r2 for flat), xi_l(s) for cv
        splits = {}
        weight_list = [("unweighted", w_unw, False), ("cv", w_cv, True)]
        if vname == "flat":
            weight_list.append(("r2", gal["w"].astype(np.float64), False))

        for wtag, wvec, do_xi in weight_list:
            key = f"north_vs_south_{wtag}"
            summ, arrs = _eval_ns_split_fast(
                f"{vname}_{key}", gal, ran, wvec, g_n, g_s, r_n, r_s, area_sr, bg, nthreads=nthreads, run_xi=do_xi
            )
            splits[key] = summ
            np.savez(out_dir / f"null_z0_lowz_{vname}_{key}.npz", **arrs)

        # 3. Full-sky P_l(k) with w_cv (for P_2/P_0 radial damping check)
        cat_full = prepare_weighted_slice(gal, ran, Z_LO, Z_HI, area_sr, bg, w_override=w_cv, seed=6001)
        pk_full = measure_pk_pypower(cat_full, k_edges=K_EDGES, nmesh=512)
        np.savez(out_dir / f"pk_z0_lowz_{vname}_cv.npz", **pk_full)

        v_entry = {
            "n_gal": int(gal["z"].size),
            "z_eff": float(cat_full["z_eff"]),
            "cv_oof_r2": {r: d["cv_diagnostics"]["oof_r2"] for r, d in sys_res["regions"].items()},
            "splits": splits,
        }
        meas_summary["variants"][vname] = v_entry
        write_json(out_dir / f"lowz_prior_null_{vname}.json", v_entry)

    if variant == "all":
        write_json(out_dir / "lowz_prior_null_summary.json", meas_summary)
        print(f"[lowz-meas] Wrote {out_dir / 'lowz_prior_null_summary.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Test pure geometric volume prior on LSx v0.92 z0_lowz.")
    ap.add_argument("--stage", required=True, choices=("prep", "measure"))
    ap.add_argument("--prep-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--variant", default="all", choices=("all", "flat", "geom010", "geom012"))
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()

    if args.stage == "prep":
        stage_prep(args.prep_dir, args.out_dir, workers=min(args.threads, 16))
    else:
        stage_measure(args.prep_dir, args.out_dir, nthreads=args.threads, variant=args.variant)


if __name__ == "__main__":
    main()
