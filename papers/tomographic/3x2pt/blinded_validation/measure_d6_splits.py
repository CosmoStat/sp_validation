#!/usr/bin/env python3
"""River 4 standalone blinded 2-pt systematics splits (Gate D6: N/S, seeing, maglim, deeper shape cuts).

Low-memory (<25 GB): builds and frees each split's TreeCorr catalogs one at a time with gc.collect().
Applies the EXACT SAME sealed Muir-style 3x2pt blind shift (from .blind_secret.json) atomically
in memory before saving; never prints or writes unblinded shear spectra.
"""

from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import healpy as hp
import numpy as np
import treecorr
from astropy.io import fits

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
TMP_DIR = Path("/scratch/cmurray/river4_tmp")
SHAPE_FITS = Path(
    "/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits"
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blinding import apply_blind_atomic  # noqa: E402
from theory_3x2pt import (  # noqa: E402
    ThreeByTwoEngine,
    build_scale_cut_mask,
    load_analysis_config,
)

THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def measure_cs_10(
    cats: list[treecorr.Catalog], tc_kw: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    nb = tc_kw["nbins"]
    xp = np.zeros((10, nb), dtype=np.float64)
    xm = np.zeros((10, nb), dtype=np.float64)
    r_nom = None
    for p_idx, (i, j) in enumerate(pairs):
        gg = treecorr.GGCorrelation(**tc_kw)
        if i == j:
            gg.process(cats[i])
        else:
            gg.process(cats[i], cats[j])
        xp[p_idx] = gg.xip
        xm[p_idx] = gg.xim
        if r_nom is None:
            r_nom = gg.meanr.copy()
    return xp, xm, r_nom


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    tb = cfg["survey"]["theta_binning"]

    # Compute the exact same blind shift via apply_blind_atomic on zero arrays (never printed!)
    eng = ThreeByTwoEngine.create("lsx", cfg)
    masks = build_scale_cut_mask(
        eng.theta_arcmin, eng.lens_meta["z_means"], cfg, "eft_1loop"
    )
    zero_dv = {
        "xi_p": np.zeros((10, tb["nbins"]), dtype=np.float64),
        "xi_m": np.zeros((10, tb["nbins"]), dtype=np.float64),
        "gt": np.zeros((5, 4, tb["nbins"]), dtype=np.float64),
        "w": np.zeros((5, tb["nbins"]), dtype=np.float64),
    }
    shift_dv, stamp = apply_blind_atomic(zero_dv, eng, masks)
    shift_xip = shift_dv["xi_p"]
    shift_xim = shift_dv["xi_m"]
    del shift_dv, zero_dv
    log(
        f"Loaded sealed blind shift (stamp={stamp['BLIND_ID']}:{stamp['BLIND_SHA256']}).",
        t0,
    )

    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        tbin = np.asarray(d["TOM_BIN_ID"], dtype=np.int8)
        sel = tbin >= 1
        ra_s = np.asarray(d["RA"][sel], dtype=np.float32)
        dec_s = np.asarray(d["Dec"][sel], dtype=np.float32)
        e1_s = np.asarray(d["e1"][sel], dtype=np.float32)
        e2_s = np.asarray(d["e2"][sel], dtype=np.float32)
        w_s = np.asarray(d["w_des"][sel], dtype=np.float32)
        sr_s = np.asarray(d["SIZE_RATIO"][sel], dtype=np.float32)
        snr_s = np.asarray(d["SNR"][sel], dtype=np.float32)
        tbin = tbin[sel]
    log(f"Loaded {len(ra_s):,} tomographic sources.", t0)

    sm = np.load(TMP_DIR / "split_masks_nside1024.npz")
    fp_pix = sm["fp_pix"]
    pix_s = hp.ang2pix(
        1024, ra_s.astype(np.float64), dec_s.astype(np.float64), lonlat=True
    )
    idx_s = np.searchsorted(fp_pix, pix_s)
    in_s = (idx_s < len(fp_pix)) & (fp_pix[np.minimum(idx_s, len(fp_pix) - 1)] == pix_s)
    idx_safe = np.minimum(idx_s, len(fp_pix) - 1)
    del pix_s, idx_s

    split_defs = {
        "north": in_s & (sm["split_ns"][idx_safe] == 1),
        "south": in_s & (sm["split_ns"][idx_safe] == 0),
        "seeing_high": in_s & (sm["split_seeing"][idx_safe] == 1),
        "seeing_low": in_s & (sm["split_seeing"][idx_safe] == 0),
        "maglim_deep": in_s & (sm["split_maglim"][idx_safe] == 1),
        "maglim_shallow": in_s & (sm["split_maglim"][idx_safe] == 0),
        "deep_size_sr0p5": sr_s > 0.5,
        "high_snr_15": snr_s > 15.0,
    }
    del sm, in_s, idx_safe, sr_s, snr_s
    gc.collect()

    tc_split = dict(
        min_sep=tb["min_arcmin"],
        max_sep=tb["max_arcmin"],
        nbins=tb["nbins"],
        sep_units="arcmin",
        bin_slop=0.50,
        num_threads=THREADS,
    )
    splits_out = {"blind_id": stamp["BLIND_ID"]}
    for sname, smask in split_defs.items():
        cats = []
        for k in range(1, 5):
            mk = (tbin == k) & smask
            wk = w_s[mk].astype(np.float64)
            wsum = max(float(wk.sum()), 1e-12)
            c1 = float(np.sum(wk * e1_s[mk], dtype=np.float64) / wsum)
            c2 = float(np.sum(wk * e2_s[mk], dtype=np.float64) / wsum)
            cats.append(
                treecorr.Catalog(
                    ra=ra_s[mk],
                    dec=dec_s[mk],
                    g1=(e1_s[mk] - c1).astype(np.float64),
                    g2=(e2_s[mk] - c2).astype(np.float64),
                    w=wk,
                    ra_units="deg",
                    dec_units="deg",
                )
            )
        xp, xm, r_nom = measure_cs_10(cats, tc_split)
        splits_out["theta_arcmin"] = r_nom
        splits_out[f"{sname}_xi_p"] = xp + shift_xip
        splits_out[f"{sname}_xi_m"] = xm + shift_xim
        splits_out[f"{sname}_n_gal"] = int(smask.sum())
        del cats, xp, xm
        gc.collect()
        log(f"  Split '{sname}' measured & blinded (N={int(smask.sum()):,}).", t0)

    del shift_xip, shift_xim
    np.savez_compressed(DATA_DIR / "unions_splits_blinded.npz", **splits_out)
    log("Saved unions_splits_blinded.npz!", t0)


if __name__ == "__main__":
    main()
