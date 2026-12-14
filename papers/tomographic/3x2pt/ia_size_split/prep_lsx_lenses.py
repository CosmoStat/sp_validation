#!/usr/bin/env python3
"""Prepare unblinded LSx v0.92 lens positions, weights, and randoms on the UNIONS footprint.

STRICT BLINDING: Reads zero galaxy shear columns.
Runs under `module load python/3.11 scipy-stack arrow`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SP_PARQUET = Path(
    "/project/6001537/cmurray/holiday_watershed/data/unions_v2_survey_properties_nside1024.parquet"
)
LSX_PARQUET = Path("/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92/LSx_v0.92.parquet")
LSX_WT = Path(
    "/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92/LSx_v0.92_weights_r2.parquet"
)
LSX_RAND = Path(
    "/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92/LSx_v0.92_randoms_r2.parquet"
)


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
        p_po = np.empty(int(po.sum()), dtype=np.int64)
        p_po[north] = 2 * ir[north] * (ir[north] - 1) + ip[north]
        p_po[~north] = 12 * nside * nside - 2 * ir[~north] * (ir[~north] + 1) + ip[~north]
        pix[po] = p_po
    return pix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/scratch/cmurray/unions_size_split_ia/lsx_lenses.npz"),
    )
    parser.add_argument("--n-randoms", type=int, default=4_000_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    df_sp = pq.read_table(SP_PARQUET, columns=["pix", "footprint_mask"]).to_pandas()
    fp_pix = np.sort(
        df_sp.loc[df_sp["footprint_mask"] > 0.5, "pix"].to_numpy(dtype=np.int64)
    )
    print(f"[{time.time()-t0:5.1f}s] Loaded {len(fp_pix):,} UNIONS NSIDE=1024 footprint pixels", flush=True)

    wt = pq.read_table(LSX_WT, columns=["targetid", "shell", "w"]).to_pandas()
    wt = wt[(wt["shell"] >= 0) & (wt["shell"] <= 9) & np.isfinite(wt["w"]) & (wt["w"] > 0)].copy()
    wt["bin"] = (wt["shell"] // 2).astype(np.int8)

    lsx_pos = pq.read_table(LSX_PARQUET, columns=["targetid", "ra", "dec"]).to_pandas()
    pix_all = ang2pix_ring(1024, lsx_pos["ra"].to_numpy(), lsx_pos["dec"].to_numpy())
    idx_all = np.searchsorted(fp_pix, pix_all)
    in_fp = (idx_all < len(fp_pix)) & (fp_pix[np.minimum(idx_all, len(fp_pix) - 1)] == pix_all)
    lsx_pos = lsx_pos.loc[in_fp].reset_index(drop=True)
    lsx_m = lsx_pos.merge(wt[["targetid", "bin", "w"]], on="targetid", how="inner")
    del lsx_pos, wt

    ran = pq.read_table(LSX_RAND, columns=["ra", "dec"]).to_pandas()
    pix_r = ang2pix_ring(1024, ran["ra"].to_numpy(), ran["dec"].to_numpy())
    idx_r = np.searchsorted(fp_pix, pix_r)
    in_r = (idx_r < len(fp_pix)) & (fp_pix[np.minimum(idx_r, len(fp_pix) - 1)] == pix_r)
    ran = ran.loc[in_r].reset_index(drop=True)
    rng = np.random.default_rng(args.seed)
    if len(ran) > args.n_randoms:
        keep_r = rng.choice(len(ran), size=args.n_randoms, replace=False)
        ran = ran.iloc[keep_r].reset_index(drop=True)

    counts = [int((lsx_m["bin"] == k).sum()) for k in range(5)]
    np.savez(
        args.out,
        ra=lsx_m["ra"].to_numpy(dtype=np.float32),
        dec=lsx_m["dec"].to_numpy(dtype=np.float32),
        w=lsx_m["w"].to_numpy(dtype=np.float32),
        bin=lsx_m["bin"].to_numpy(dtype=np.int8),
        ran_ra=ran["ra"].to_numpy(dtype=np.float32),
        ran_dec=ran["dec"].to_numpy(dtype=np.float32),
    )
    print(
        f"[{time.time()-t0:5.1f}s] Saved {args.out}: {len(lsx_m):,} lenses "
        f"(L1..L5={counts}), {len(ran):,} randoms",
        flush=True,
    )


if __name__ == "__main__":
    main()
