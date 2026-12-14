#!/usr/bin/env python3
"""River 4 Wave 5 Step 2a: Extract frostz rows with z16, z50, z84, odds, mref, nband
and audit the Wave 3/4 vs DeepOpt (sigma_z/(1+z)<=0.035, odds>=0.7) selection mismatch.

Runs under `module load python/3.11 scipy-stack arrow`. Zero shear columns touched.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

TMP_DIR = Path("/scratch/cmurray/river4_w5_tmp")
TMP_DIR.mkdir(parents=True, exist_ok=True)
FROSTZ_DIR = Path("/project/6001537/cmurray/zsed_unions/catalogue/p3_deep_akl")
FROSTZ_EDGES = np.array([0.20, 0.33, 0.46, 0.59, 0.72, 0.85])


def main() -> None:
    t0 = time.time()
    shards = sorted(FROSTZ_DIR.glob("phot_full_learnt_*.parquet"))
    print(f"Reading {len(shards)} frostz p3_deep_akl shards with z16/z50/z84/odds...", flush=True)

    row_l, bin_l, nb_l, sig_l, odds_l, deep_l = [], [], [], [], [], []
    for sp in shards:
        df = pq.read_table(sp, columns=["row", "z16", "z50", "z84", "odds", "fail", "mref", "nband"]).to_pandas()
        sel = (
            (df["fail"] == 0)
            & (df["mref"] >= 17.5)
            & (df["mref"] <= 22.5)
            & (df["z50"] >= FROSTZ_EDGES[0])
            & (df["z50"] < FROSTZ_EDGES[-1])
        )
        df = df.loc[sel]
        z50 = df["z50"].to_numpy(dtype=np.float32)
        sig_z = 0.5 * (df["z84"].to_numpy(dtype=np.float32) - df["z16"].to_numpy(dtype=np.float32)) / (1.0 + z50)
        odds = df["odds"].to_numpy(dtype=np.float32)
        is_deep = (sig_z <= 0.035) & (odds >= 0.70)

        row_l.append(df["row"].to_numpy(dtype=np.int64))
        bin_l.append((np.digitize(z50, FROSTZ_EDGES) - 1).astype(np.int8))
        nb_l.append(df["nband"].to_numpy(dtype=np.int8))
        sig_l.append(sig_z)
        odds_l.append(odds)
        deep_l.append(is_deep)

    rows = np.concatenate(row_l)
    bins = np.concatenate(bin_l)
    nband = np.concatenate(nb_l)
    sig_z = np.concatenate(sig_l)
    odds = np.concatenate(odds_l)
    is_deep = np.concatenate(deep_l)

    audit = {"total_wave4_sel": int(len(rows)), "total_deepopt_sel": int(is_deep.sum()), "bins": {}}
    for k in range(5):
        mk = bins == k
        mk_d = mk & is_deep
        audit["bins"][f"L{k+1}"] = {
            "n_wave4": int(mk.sum()),
            "n_deepopt": int(mk_d.sum()),
            "frac_passing_deepopt": round(float(mk_d.sum() / max(mk.sum(), 1)), 4),
            "wave4_median_sigz_1pz": round(float(np.median(sig_z[mk])), 4),
            "wave4_p90_sigz_1pz": round(float(np.percentile(sig_z[mk], 90)), 4),
            "deepopt_median_sigz_1pz": round(float(np.median(sig_z[mk_d])), 4),
            "wave4_frac_low_odds_lt0p7": round(float(np.mean(odds[mk] < 0.70)), 4),
            "wave4_frac_broad_sigz_gt0p05": round(float(np.mean(sig_z[mk] > 0.05)), 4),
        }
        print(f"  L{k+1}: {audit['bins'][f'L{k+1}']}", flush=True)

    (TMP_DIR / "frostz_w5_selection_audit.json").write_text(json.dumps(audit, indent=2))
    np.savez(
        TMP_DIR / "frostz_w5_rows.npz",
        rows=rows,
        bin=bins,
        nband=nband,
        is_deepopt=is_deep,
    )
    print(f"Saved frostz_w5_rows.npz ({len(rows):,} total, {is_deep.sum():,} DeepOpt) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
