#!/usr/bin/env python3
"""Burst 32 Phase 1: Extract frostz rows and NSIDE=1024 survey-property maps into $SLURM_TMPDIR.

Runs under `module load python/3.11 scipy-stack arrow`. Reads ZERO shear columns.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

FROSTZ_DIR = Path("/project/6001537/cmurray/zsed_unions/catalogue/p3_deep_akl")
SP_PARQUET = Path("/project/6001537/cmurray/holiday_watershed/data/unions_v2_survey_properties_nside1024.parquet")
TMP_DIR = Path(os.environ.get("SLURM_TMPDIR", "/tmp/b32_tmp"))
TMP_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    # 1. Extract survey properties (exp_depth, exptime, ebv_dust, seeing_T, maglim)
    cols = ["pix", "footprint_mask", "exp_depth", "exptime", "ebv_dust", "seeing_T", "maglim"]
    pf = pq.ParquetFile(SP_PARQUET)
    avail = [c for c in cols if c in pf.schema.names]
    df_sp = pq.read_table(SP_PARQUET, columns=avail).to_pandas()
    if "footprint_mask" in df_sp.columns:
        df_sp = df_sp[df_sp["footprint_mask"] > 0].copy()
    df_sp = df_sp.sort_values("pix").reset_index(drop=True)

    sp_out = TMP_DIR / "b32_sp_maps.npz"
    save_kw = {"pix": df_sp["pix"].to_numpy(dtype=np.int64)}
    for c in avail:
        if c not in ("pix", "footprint_mask"):
            save_kw[c] = df_sp[c].to_numpy(dtype=np.float32)
    np.savez(sp_out, **save_kw)
    print(f"[Prep] Saved {sp_out} ({len(df_sp):,} footprint pixels, cols={avail}) in {time.time()-t0:.1f}s", flush=True)

    # 2. Extract frostz p3_deep_akl rows for L1-L4 (z50 in [0.20, 0.85))
    t1 = time.time()
    shards = sorted(FROSTZ_DIR.glob("phot_full_learnt_*.parquet"))
    row_l, z50_l, sig_l, odds_l, mref_l = [], [], [], [], []
    for sp in shards:
        df = pq.read_table(sp, columns=["row", "z16", "z50", "z84", "odds", "fail", "mref"]).to_pandas()
        sel = (
            (df["fail"] == 0)
            & (df["mref"] >= 17.5)
            & (df["mref"] <= 22.5)
            & (df["z50"] >= 0.20)
            & (df["z50"] < 0.85)
        )
        df = df.loc[sel]
        z50 = df["z50"].to_numpy(dtype=np.float32)
        sig_rel = (
            0.5 * (df["z84"].to_numpy(dtype=np.float32) - df["z16"].to_numpy(dtype=np.float32)) / (1.0 + z50)
        ).astype(np.float32)
        row_l.append(df["row"].to_numpy(dtype=np.int64))
        z50_l.append(z50)
        sig_l.append(sig_rel)
        odds_l.append(df["odds"].to_numpy(dtype=np.float32))
        mref_l.append(df["mref"].to_numpy(dtype=np.float32))

    fr_out = TMP_DIR / "b32_frostz_rows.npz"
    rows = np.concatenate(row_l)
    np.savez(
        fr_out,
        rows=rows,
        z50=np.concatenate(z50_l),
        sig_rel=np.concatenate(sig_l),
        odds=np.concatenate(odds_l),
        mref=np.concatenate(mref_l),
    )
    print(f"[Prep] Saved {fr_out} ({len(rows):,} frostz rows) in {time.time()-t1:.1f}s", flush=True)


if __name__ == "__main__":
    main()
