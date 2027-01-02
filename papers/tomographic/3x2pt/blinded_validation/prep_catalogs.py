#!/usr/bin/env python3
"""River 4 Step 2a: Prepare UNBLINDED positions+weights+randoms for LSx v0.92 and River 2 frostz lenses,
plus River 1 blind survey-property split masks (NSIDE=1024).

STRICT BLINDING WALL: This script reads ZERO galaxy shear columns (no e1, no e2).
Runs under `module load python/3.11 scipy-stack arrow`.
Outputs temporary compact NPZ files to /scratch/cmurray/river4_tmp/ (cleaned before close).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

TMP_DIR = Path("/scratch/cmurray/river4_tmp")
TMP_DIR.mkdir(parents=True, exist_ok=True)
R4_DATA = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
R4_DATA.mkdir(parents=True, exist_ok=True)

SP_PARQUET = Path(
    "/project/6001537/cmurray/holiday_watershed/data/unions_v2_survey_properties_nside1024.parquet"
)
LSX_PARQUET = Path(
    "/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92/LSx_v0.92.parquet"
)
LSX_WT = Path(
    "/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92/LSx_v0.92_weights_r2.parquet"
)
LSX_RAND = Path(
    "/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92/LSx_v0.92_randoms_r2.parquet"
)
FROSTZ_DIR = Path("/project/6001537/cmurray/zsed_unions/catalogue/p3_deep_akl")
SHAPE_FITS = Path(
    "/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits"
)

FROSTZ_EDGES = np.array([0.20, 0.33, 0.46, 0.59, 0.72, 0.85])


def ang2pix_ring(nside: int, ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Exact Gorski+2005 HEALPix RING pixel index from (ra_deg, dec_deg)."""
    theta = np.deg2rad(90.0 - dec_deg)
    phi = np.deg2rad(np.mod(ra_deg, 360.0))
    z = np.cos(theta)
    za = np.abs(z)
    tt = np.mod(phi, 2.0 * np.pi) / (0.5 * np.pi)
    pix = np.empty(len(z), dtype=np.int64)
    eq = za <= (2.0 / 3.0)
    if np.any(eq):
        temp1 = nside * (0.5 + tt[eq])
        temp2 = nside * z[eq] * 0.75
        jp = np.floor(temp1 - temp2).astype(np.int64)
        jm = np.floor(temp1 + temp2).astype(np.int64)
        ir = nside + 1 + jp - jm
        kshift = 1 - (ir & 1)
        ip = (jp + jm - nside + kshift + 1) // 2
        ip = np.mod(ip, 4 * nside)
        pix[eq] = 2 * nside * (nside - 1) + (ir - 1) * 4 * nside + ip
    po = ~eq
    if np.any(po):
        tp = tt[po] - np.floor(tt[po])
        tmp = nside * np.sqrt(3.0 * (1.0 - za[po]))
        jp = np.floor(tp * tmp).astype(np.int64)
        jm = np.floor((1.0 - tp) * tmp).astype(np.int64)
        ir = jp + jm + 1
        ip = np.floor(tt[po] * ir).astype(np.int64)
        ip = np.minimum(ip, 4 * ir - 1)
        north = z[po] > 0
        p_po = np.empty(po.sum(), dtype=np.int64)
        p_po[north] = 2 * ir[north] * (ir[north] - 1) + ip[north]
        p_po[~north] = (
            12 * nside * nside - 2 * ir[~north] * (ir[~north] + 1) + ip[~north]
        )
        pix[po] = p_po
    return pix


def pix2ang_ring(nside: int, pix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Approximate pixel center (ra, dec) in deg for uniform randoms on NSIDE=1024."""
    npix = 12 * nside * nside
    ncap = 2 * nside * (nside - 1)
    z = np.empty(len(pix), dtype=np.float64)
    phi = np.empty(len(pix), dtype=np.float64)

    n_cap = pix < ncap
    if np.any(n_cap):
        ph = (pix[n_cap] + 1) / 2.0
        iring = (np.floor(np.sqrt(ph - np.sqrt(np.floor(ph)))) + 1).astype(np.int64)
        iphi = (pix[n_cap] + 1) - 2 * iring * (iring - 1)
        z[n_cap] = 1.0 - (iring**2) / (3.0 * nside * nside)
        phi[n_cap] = (iphi - 0.5) * np.pi / (2.0 * iring)

    s_cap = pix >= (npix - ncap)
    if np.any(s_cap):
        ip = npix - pix[s_cap]
        ph = ip / 2.0
        iring = (np.floor(np.sqrt(ph - np.sqrt(np.floor(ph)))) + 1).astype(np.int64)
        iphi = 4 * iring + 1 - (ip - 2 * iring * (iring - 1))
        z[s_cap] = -1.0 + (iring**2) / (3.0 * nside * nside)
        phi[s_cap] = (iphi - 0.5) * np.pi / (2.0 * iring)

    eq = (~n_cap) & (~s_cap)
    if np.any(eq):
        ip = pix[eq] - ncap
        iring = (ip // (4 * nside)) + nside
        iphi = (ip % (4 * nside)) + 1
        fodd = 0.5 * (1 + ((iring + nside) & 1))
        z[eq] = (2 * nside - iring) / (1.5 * nside)
        phi[eq] = (iphi - fodd) * np.pi / (2.0 * nside)

    dec = 90.0 - np.rad2deg(np.arccos(np.clip(z, -1.0, 1.0)))
    ra = np.mod(np.rad2deg(phi), 360.0)
    return ra, dec


def fit_ridge_wsys(
    pix_gal: np.ndarray,
    fp_pix: np.ndarray,
    sp_matrix: np.ndarray,
    alpha_ridge: float = 10.0,
) -> np.ndarray:
    """5-fold spatial-CV style ridge imaging-systematics weights on NSIDE=1024 (River 2 recipe)."""
    n_fp = len(fp_pix)
    idx = np.searchsorted(fp_pix, pix_gal)
    ok = (idx < n_fp) & (fp_pix[np.minimum(idx, n_fp - 1)] == pix_gal)
    counts = np.bincount(idx[ok], minlength=n_fp).astype(np.float64)
    mean_c = max(float(counts.mean()), 1e-6)
    delta = counts / mean_c - 1.0

    # Standardize survey properties
    X = sp_matrix.copy()
    valid = np.all(np.isfinite(X), axis=1)
    mu = np.nanmean(X[valid], axis=0)
    sd = np.nanstd(X[valid], axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    X = np.where(np.isfinite(X), (X - mu) / sd, 0.0)

    # Ridge regression: (X^T X + alpha I) beta = X^T delta
    n_feat = X.shape[1]
    beta = np.linalg.solve(X.T @ X + alpha_ridge * np.eye(n_feat), X.T @ delta)
    pred = np.clip(1.0 + X @ beta, 0.5, 2.0)
    w_pix = 1.0 / pred
    w_pix = w_pix / float(np.mean(w_pix))

    w_gal = np.ones(len(pix_gal), dtype=np.float32)
    w_gal[ok] = w_pix[idx[ok]].astype(np.float32)
    return w_gal


def main() -> None:
    t0 = time.time()
    print(
        "=== Step 2a: Preparing UNBLINDED lens positions & blind survey-property masks ===",
        flush=True,
    )

    # 1) Load River 1 blind survey-property maps (NSIDE=1024, strictly NO shear)
    sp_cols = [
        "pix",
        "footprint_mask",
        "star_T_psf",
        "maglim",
        "mean_mag",
        "ebv_dust",
        "star_density",
        "airmass",
        "dimm",
    ]
    pf_sp = pq.ParquetFile(SP_PARQUET)
    avail_cols = [c for c in sp_cols if c in pf_sp.schema.names]
    df_sp = pq.read_table(SP_PARQUET, columns=avail_cols).to_pandas()
    df_sp = (
        df_sp[df_sp["footprint_mask"] > 0.5].sort_values("pix").reset_index(drop=True)
    )
    fp_pix = df_sp["pix"].to_numpy(dtype=np.int64)
    ra_fp, dec_fp = pix2ang_ring(1024, fp_pix)

    # Build binary 50/50 split masks on the UNIONS footprint (North/South, seeing, maglim)
    med_dec = float(np.nanmedian(dec_fp))
    med_seeing = (
        float(np.nanmedian(df_sp["star_T_psf"].to_numpy()))
        if "star_T_psf" in df_sp
        else 0.0
    )
    med_maglim = (
        float(np.nanmedian(df_sp["maglim"].to_numpy())) if "maglim" in df_sp else 24.0
    )
    split_ns = (dec_fp >= med_dec).astype(np.int8)
    split_seeing = (
        (df_sp["star_T_psf"].to_numpy() >= med_seeing).astype(np.int8)
        if "star_T_psf" in df_sp
        else np.zeros(len(fp_pix), dtype=np.int8)
    )
    split_maglim = (
        (df_sp["maglim"].to_numpy() >= med_maglim).astype(np.int8)
        if "maglim" in df_sp
        else np.zeros(len(fp_pix), dtype=np.int8)
    )

    np.savez_compressed(
        TMP_DIR / "split_masks_nside1024.npz",
        fp_pix=fp_pix,
        split_ns=split_ns,
        split_seeing=split_seeing,
        split_maglim=split_maglim,
        med_dec=med_dec,
        med_seeing=med_seeing,
        med_maglim=med_maglim,
    )
    print(
        f"Saved NSIDE=1024 split masks ({len(fp_pix):,} footprint pixels, med_dec={med_dec:.2f}, med_maglim={med_maglim:.2f}) in {time.time() - t0:.1f}s",
        flush=True,
    )

    # 2) Prepare LSx v0.92 lenses & randoms on UNIONS footprint
    t1 = time.time()
    print("Loading LSx v0.92 weights + positions...", flush=True)
    wt = pq.read_table(LSX_WT, columns=["targetid", "shell", "w"]).to_pandas()
    wt = wt[
        (wt["shell"] >= 0) & (wt["shell"] <= 9) & np.isfinite(wt["w"]) & (wt["w"] > 0)
    ].copy()
    wt["bin"] = (wt["shell"] // 2).astype(np.int8)  # 0..4 = L1..L5

    lsx_pos = pq.read_table(LSX_PARQUET, columns=["targetid", "ra", "dec"]).to_pandas()
    # Restrict positions to footprint first to shrink join
    pix_all = ang2pix_ring(1024, lsx_pos["ra"].to_numpy(), lsx_pos["dec"].to_numpy())
    idx_all = np.searchsorted(fp_pix, pix_all)
    in_fp = (idx_all < len(fp_pix)) & (
        fp_pix[np.minimum(idx_all, len(fp_pix) - 1)] == pix_all
    )
    lsx_pos = lsx_pos.loc[in_fp].reset_index(drop=True)
    lsx_m = lsx_pos.merge(wt[["targetid", "bin", "w"]], on="targetid", how="inner")
    del lsx_pos, wt

    # LSx randoms on UNIONS footprint (subsample to 8M for fast TreeCorr)
    ran = pq.read_table(LSX_RAND, columns=["ra", "dec"]).to_pandas()
    pix_r = ang2pix_ring(1024, ran["ra"].to_numpy(), ran["dec"].to_numpy())
    idx_r = np.searchsorted(fp_pix, pix_r)
    in_r = (idx_r < len(fp_pix)) & (fp_pix[np.minimum(idx_r, len(fp_pix) - 1)] == pix_r)
    ran = ran.loc[in_r].reset_index(drop=True)
    rng = np.random.default_rng(42)
    if len(ran) > 6_000_000:
        keep_r = rng.choice(len(ran), size=6_000_000, replace=False)
        ran = ran.iloc[keep_r].reset_index(drop=True)

    lsx_counts = [int((lsx_m["bin"] == k).sum()) for k in range(5)]
    np.savez(
        TMP_DIR / "lsx_lenses.npz",
        ra=lsx_m["ra"].to_numpy(dtype=np.float32),
        dec=lsx_m["dec"].to_numpy(dtype=np.float32),
        w=lsx_m["w"].to_numpy(dtype=np.float32),
        bin=lsx_m["bin"].to_numpy(dtype=np.int8),
        ran_ra=ran["ra"].to_numpy(dtype=np.float32),
        ran_dec=ran["dec"].to_numpy(dtype=np.float32),
    )
    print(
        f"Saved LSx lenses ({len(lsx_m):,} gals, per-bin={lsx_counts}, {len(ran):,} randoms) in {time.time() - t1:.1f}s",
        flush=True,
    )
    del lsx_m, ran

    # 3) Prepare River 2 frostz DeepOpt 5-bin lens row indices + bins (RA/Dec joined in Step 2b!)
    t2 = time.time()
    shards = sorted(FROSTZ_DIR.glob("phot_full_learnt_*.parquet"))
    print(f"Found {len(shards)} frostz p3_deep_akl shards...", flush=True)

    fr_row_list, fr_bin_list = [], []
    for sp in shards:
        df_s = pq.read_table(sp, columns=["row", "z50", "fail", "mref"]).to_pandas()
        sel = (
            (df_s["fail"] == 0)
            & (df_s["mref"] >= 17.5)
            & (df_s["mref"] <= 22.5)
            & (df_s["z50"] >= FROSTZ_EDGES[0])
            & (df_s["z50"] < FROSTZ_EDGES[-1])
        )
        df_s = df_s.loc[sel]
        fr_row_list.append(df_s["row"].to_numpy(dtype=np.int64))
        fr_bin_list.append(
            (np.digitize(df_s["z50"].to_numpy(), FROSTZ_EDGES) - 1).astype(np.int8)
        )

    fr_rows = np.concatenate(fr_row_list)
    fr_bin = np.concatenate(fr_bin_list)
    fr_counts = [int((fr_bin == k).sum()) for k in range(5)]

    sp_feat_cols = [
        c
        for c in ["star_T_psf", "maglim", "ebv_dust", "star_density", "airmass"]
        if c in df_sp
    ]
    sp_mat = df_sp[sp_feat_cols].to_numpy(dtype=np.float32)

    # Generate 6M uniform randoms on the exact NSIDE=1024 UNIONS footprint (jittered within pixel)
    n_fr_ran = 6_000_000
    r_idx = rng.integers(0, len(fp_pix), size=n_fr_ran)
    pix_rad_deg = np.sqrt(41252.96 / (12 * 1024 * 1024))
    r_dec = dec_fp[r_idx] + rng.uniform(
        -0.5 * pix_rad_deg, 0.5 * pix_rad_deg, size=n_fr_ran
    )
    r_ra = np.mod(
        ra_fp[r_idx]
        + rng.uniform(-0.5 * pix_rad_deg, 0.5 * pix_rad_deg, size=n_fr_ran)
        / np.maximum(np.cos(np.deg2rad(r_dec)), 0.1),
        360.0,
    )

    np.savez(
        TMP_DIR / "frostz_rows_bins.npz",
        rows=fr_rows,
        bin=fr_bin,
        fp_pix=fp_pix,
        sp_mat=sp_mat,
        ran_ra=r_ra.astype(np.float32),
        ran_dec=r_dec.astype(np.float32),
    )
    meta = {
        "n_frostz_shards": len(shards),
        "lsx_counts": lsx_counts,
        "frostz_counts": fr_counts,
        "n_fp_pix_1024": int(len(fp_pix)),
    }
    (R4_DATA / "lens_prep_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"Saved frostz lens rows ({len(fr_rows):,} gals across {len(shards)} shards, per-bin={fr_counts}) in {time.time() - t2:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
