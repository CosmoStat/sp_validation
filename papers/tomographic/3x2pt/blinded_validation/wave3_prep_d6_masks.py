#!/usr/bin/env python3
"""River 4 Wave 3 Step 3a: Extract NSIDE=1024 split masks (N/S, seeing, maglim) from survey properties."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

TMP_DIR = Path("/scratch/cmurray/river4_w3_tmp")
TMP_DIR.mkdir(parents=True, exist_ok=True)
SP_PARQUET = Path(
    "/project/6001537/cmurray/holiday_watershed/data/unions_v2_survey_properties_nside1024.parquet"
)


def main() -> None:
    df_sp = pq.read_table(
        SP_PARQUET, columns=["pix", "footprint_mask", "star_T_psf", "maglim"]
    ).to_pandas()
    df_sp = (
        df_sp[df_sp["footprint_mask"] > 0.5].sort_values("pix").reset_index(drop=True)
    )
    fp_pix = df_sp["pix"].to_numpy(dtype=np.int64)
    star_T = df_sp["star_T_psf"].to_numpy(dtype=np.float64)
    maglim = df_sp["maglim"].to_numpy(dtype=np.float64)
    np.savez_compressed(
        TMP_DIR / "d6_sp_nside1024.npz",
        fp_pix=fp_pix,
        star_T_psf=star_T,
        maglim=maglim,
    )
    print(f"Saved d6_sp_nside1024.npz ({len(fp_pix):,} pixels)", flush=True)


if __name__ == "__main__":
    main()
