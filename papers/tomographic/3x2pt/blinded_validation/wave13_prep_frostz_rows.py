#!/usr/bin/env python3
"""River 4 Wave 13: Fast Phase-1 extractor of frostz p3_deep_akl rows into $SLURM_TMPDIR.

Runs under `module load python/3.11 scipy-stack arrow`. Strictly zero shear columns.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

FROSTZ_DIR = Path("/project/6001537/cmurray/zsed_unions/catalogue/p3_deep_akl")
TMP_DIR = Path(os.environ.get("SLURM_TMPDIR", "/tmp/r4w13_tmp"))
TMP_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    shards = sorted(FROSTZ_DIR.glob("phot_full_learnt_*.parquet"))
    print(f"[Prep] Extracting {len(shards)} frostz p3_deep_akl shards into {TMP_DIR}...", flush=True)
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

    rows = np.concatenate(row_l)
    out_p = TMP_DIR / "frostz_w13_rows.npz"
    np.savez(
        out_p,
        rows=rows,
        z50=np.concatenate(z50_l),
        sig_rel=np.concatenate(sig_l),
        odds=np.concatenate(odds_l),
        mref=np.concatenate(mref_l),
    )
    print(f"[Prep] Saved {out_p} ({len(rows):,} rows) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
