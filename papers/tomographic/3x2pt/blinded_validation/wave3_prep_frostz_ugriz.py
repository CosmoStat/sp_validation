#!/usr/bin/env python3
"""River 4 Wave 3 Step 2a: Extract frostz DeepOpt 5-bin lens rows & survey properties.

Runs under `module load python/3.11 scipy-stack arrow`. Zero shear columns touched.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

TMP_DIR = Path("/scratch/cmurray/river4_w3_tmp")
TMP_DIR.mkdir(parents=True, exist_ok=True)
SP_PARQUET = Path(
    "/project/6001537/cmurray/holiday_watershed/data/unions_v2_survey_properties_nside1024.parquet"
)
FROSTZ_DIR = Path("/project/6001537/cmurray/zsed_unions/catalogue/p3_deep_akl")
FROSTZ_EDGES = np.array([0.20, 0.33, 0.46, 0.59, 0.72, 0.85])


def main() -> None:
    t0 = time.time()
    sp_cols = [
        "pix",
        "footprint_mask",
        "star_T_psf",
        "maglim",
        "ebv_dust",
        "star_density",
        "airmass",
    ]
    pf_sp = pq.ParquetFile(SP_PARQUET)
    avail = [c for c in sp_cols if c in pf_sp.schema.names]
    df_sp = pq.read_table(SP_PARQUET, columns=avail).to_pandas()
    df_sp = (
        df_sp[df_sp["footprint_mask"] > 0.5].sort_values("pix").reset_index(drop=True)
    )
    fp_pix = df_sp["pix"].to_numpy(dtype=np.int64)
    feat_cols = [
        c
        for c in ["star_T_psf", "maglim", "ebv_dust", "star_density", "airmass"]
        if c in df_sp
    ]
    sp_mat = df_sp[feat_cols].to_numpy(dtype=np.float32)

    shards = sorted(FROSTZ_DIR.glob("phot_full_learnt_*.parquet"))
    print(f"Reading {len(shards)} frostz p3_deep_akl shards...", flush=True)
    row_list, bin_list, nband_list = [], [], []
    for sp in shards:
        df_s = pq.read_table(
            sp, columns=["row", "z50", "fail", "mref", "nband"]
        ).to_pandas()
        sel = (
            (df_s["fail"] == 0)
            & (df_s["mref"] >= 17.5)
            & (df_s["mref"] <= 22.5)
            & (df_s["z50"] >= FROSTZ_EDGES[0])
            & (df_s["z50"] < FROSTZ_EDGES[-1])
        )
        df_s = df_s.loc[sel]
        row_list.append(df_s["row"].to_numpy(dtype=np.int64))
        bin_list.append(
            (np.digitize(df_s["z50"].to_numpy(), FROSTZ_EDGES) - 1).astype(np.int8)
        )
        nband_list.append(df_s["nband"].to_numpy(dtype=np.int8))

    fr_rows = np.concatenate(row_list)
    fr_bin = np.concatenate(bin_list)
    fr_nband = np.concatenate(nband_list)
    counts = [int((fr_bin == k).sum()) for k in range(5)]
    nb_hist = {int(b): int((fr_nband == b).sum()) for b in np.unique(fr_nband)}
    print(
        f"Extracted {len(fr_rows):,} frostz lenses (per-bin={counts}, nband_hist={nb_hist}) in {time.time() - t0:.1f}s",
        flush=True,
    )

    np.savez(
        TMP_DIR / "frostz_rows_bins.npz",
        rows=fr_rows,
        bin=fr_bin,
        nband=fr_nband,
        fp_pix=fp_pix,
        sp_mat=sp_mat,
        feat_cols=np.array(feat_cols),
    )


if __name__ == "__main__":
    main()
