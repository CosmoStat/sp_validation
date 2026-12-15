#!/usr/bin/env python3
"""Export per-exposure Euclid DR1 EDF-N Deep truth .npz files for exposures
2617273 (0.54"), 2617492 (0.77"), and 2621086 (0.91")."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path("/project/6001537/cmurray/euclid_dr1_sg_validation/data/dr1_edfn_deep.parquet")
OUT_DIR = Path("/project/6001537/cmurray/euclid_dr1_sg_validation/results")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    euc = pd.read_parquet(DATA_PATH)
    plp = pd.to_numeric(euc["point_like_prob"], errors="coerce").to_numpy(dtype=np.float32)
    extp = pd.to_numeric(euc["extended_prob"], errors="coerce").to_numpy(dtype=np.float32)
    plf = pd.to_numeric(euc["point_like_flag"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    extf = pd.to_numeric(euc["extended_flag"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    spur = pd.to_numeric(euc["spurious_flag"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    is_star = (spur == 0) & ((plf == 1) | (plp >= 0.8))
    is_gal = (spur == 0) & (~is_star) & ((extf == 1) | (plp <= 0.2) | (extp >= 0.8))
    cls_all = np.full(len(euc), 2, dtype=np.int8)
    cls_all[is_gal] = 0
    cls_all[is_star] = 1
    has_gaia = pd.to_numeric(euc["gaia_id"], errors="coerce").fillna(0).to_numpy(dtype=np.int64) > 0

    edfn_centers = {
        "2617273": (273.60, 66.26),
        "2617492": (268.55, 67.23),
        "2621086": (272.10, 66.59),
    }
    ra_all = euc["right_ascension"].to_numpy(dtype=np.float64)
    dec_all = euc["declination"].to_numpy(dtype=np.float64)
    for exp_id, (ra0, dec0) in edfn_centers.items():
        cosd = np.cos(np.radians(dec0))
        m = (np.abs(ra_all - ra0) * cosd < 0.85) & (np.abs(dec_all - dec0) < 0.85)
        out = OUT_DIR / f"truth_{exp_id}.npz"
        np.savez(
            out,
            ra=ra_all[m],
            dec=dec_all[m],
            cls=cls_all[m],
            is_gaia_star=(cls_all[m] == 1) & has_gaia[m],
            is_gaia_ext=np.zeros(m.sum(), dtype=bool),
        )
        print(
            f"Saved {out}: {m.sum():,} Euclid DR1 Deep sources "
            f"(stars={(cls_all[m]==1).sum():,}, gals={(cls_all[m]==0).sum():,})",
            flush=True,
        )


if __name__ == "__main__":
    main()
