#!/usr/bin/env python3
"""Export compact per-exposure truth .npz files (Euclid Q1 for EDF-N exposures,
Gaia DR3 for 2873893 & 2873896) for the ShapePipe container exposure runner."""
import os
import numpy as np
import pandas as pd

DATA_DIR = "/project/6001537/cmurray/sharp_seeing_sg_sep/data"
OUT_DIR = "/project/6001537/cmurray/sharp_seeing_sg_sep/results"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    # 1. Gaia DR3 truth for 2873893 & 2873896
    for exp_id in ("2873893", "2873896"):
        df = pd.read_parquet(os.path.join(DATA_DIR, f"gaia_{exp_id}.parquet"))
        ruwe = df["ruwe"].fillna(1.0).to_numpy()
        aen = df["astrometric_excess_noise_sig"].fillna(0.0).to_numpy()
        gmag = df["phot_g_mean_mag"].fillna(99.0).to_numpy()
        pstar = df["classprob_dsc_combmod_star"].fillna(1.0).to_numpy()
        pgal = df["classprob_dsc_combmod_galaxy"].fillna(0.0).to_numpy()
        pm = df["pm"].fillna(0.0).to_numpy()

        is_gaia_ext = (aen > 2.0) & (gmag < 20.5) & (pm < 2.0)
        is_gaia_star = (ruwe < 1.4) & (~is_gaia_ext) & (pgal < 0.2) & (pstar > 0.5)
        cls = np.where(is_gaia_star, 1, np.where(is_gaia_ext | (pgal > 0.5), 0, 2)).astype(np.int8)
        out = os.path.join(OUT_DIR, f"truth_{exp_id}.npz")
        np.savez(
            out,
            ra=df["ra"].to_numpy(dtype=np.float64),
            dec=df["dec"].to_numpy(dtype=np.float64),
            cls=cls,
            is_gaia_star=is_gaia_star,
            is_gaia_ext=is_gaia_ext,
        )
        print(f"Saved {out}: {len(df)} Gaia sources (stars={is_gaia_star.sum()}, ext={is_gaia_ext.sum()})")

    # 2. Euclid Q1 truth for EDF-N exposures (2617273, 2617492, 2621086)
    euc = pd.read_parquet(os.path.join(DATA_DIR, "euclid_q1_edfn.parquet"))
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
        out = os.path.join(OUT_DIR, f"truth_{exp_id}.npz")
        np.savez(
            out,
            ra=ra_all[m],
            dec=dec_all[m],
            cls=cls_all[m],
            is_gaia_star=(cls_all[m] == 1) & has_gaia[m],
            is_gaia_ext=np.zeros(m.sum(), dtype=bool),
        )
        print(f"Saved {out}: {m.sum():,} Euclid sources (stars={(cls_all[m]==1).sum():,}, gals={(cls_all[m]==0).sum():,})")


if __name__ == "__main__":
    main()
