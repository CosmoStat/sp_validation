#!/usr/bin/env python3
"""River 4 Wave 4 Step 1b: Stream 191M phot_full rows to build NSIDE=1024 multi-band
u/g/r/i/z/z2 survey-property maps (completeness, 5-sigma GAaP depth proxy, extinction),
save permanent HDF5 map table, and diagnose multi-band drivers of frostz density variance.

Zero shear columns touched. Imports `narcissus.wsys` from `feat/frostz-multiband-wsys`.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import h5py
import healpy as hp
import numpy as np
from astropy.io import fits

NARCISSUS_SRC = "/project/6001537/cmurray/holiday_watershed/narcissus-river4/src"
if NARCISSUS_SRC not in sys.path:
    sys.path.insert(0, NARCISSUS_SRC)

from narcissus import wsys  # noqa: E402

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
TMP_DIR = Path("/scratch/cmurray/river4_w4_tmp")
SHAPE_FITS = Path(
    "/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits"
)
PHOT_FULL_DIR = Path("/project/6001537/cmurray/zsed_unions/data/phot_full")

BANDS = ("u", "g", "r", "i", "z", "z2")


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def main() -> None:
    t0 = time.time()
    prep = np.load(TMP_DIR / "frostz_w4_prep.npz", allow_pickle=True)
    fr_rows = prep["rows"]
    fr_bin = prep["bin"]
    fr_nband = prep["nband"]
    fp_pix = prep["fp_pix"]
    r_sp_mat = prep["sp_mat"].astype(np.float64)
    r_feat_cols = [str(x) for x in prep["r_feat_cols"]]
    n_fp = len(fp_pix)
    log(
        f"Loaded prep: n_fp={n_fp:,}, {len(r_feat_cols)} r-band SP features, {len(fr_rows):,} frostz lenses.",
        t0,
    )

    found = np.load(PHOT_FULL_DIR / "found.npy", mmap_mode="r")
    ok = np.load(PHOT_FULL_DIR / "ok.npy", mmap_mode="r")
    err = np.load(PHOT_FULL_DIR / "e.npy", mmap_mode="r")
    ext = np.load(PHOT_FULL_DIR / "EXTINCTION.npy", mmap_mode="r")
    n_tot = len(found)

    # Accumulators per fp_pix
    n_all = np.zeros(n_fp, dtype=np.int64)
    n_3b = np.zeros(n_fp, dtype=np.int64)
    n_5b = np.zeros(n_fp, dtype=np.int64)
    sum_nband = np.zeros(n_fp, dtype=np.float64)
    sum_ext = np.zeros(n_fp, dtype=np.float64)
    n_ext = np.zeros(n_fp, dtype=np.int64)

    n_ok_band = np.zeros((n_fp, 6), dtype=np.int64)
    sum_depth_band = np.zeros((n_fp, 6), dtype=np.float64)
    n_depth_band = np.zeros((n_fp, 6), dtype=np.int64)

    chunk = 8_000_000
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        ra_full = np.asarray(d["RA"], dtype=np.float32)
        dec_full = np.asarray(d["Dec"], dtype=np.float32)

        log(
            f"Streaming {n_tot:,} phot_full rows into NSIDE=1024 multi-band maps...", t0
        )
        for start in range(0, n_tot, chunk):
            end = min(start + chunk, n_tot)
            pix_c = hp.ang2pix(
                1024,
                ra_full[start:end].astype(np.float64),
                dec_full[start:end].astype(np.float64),
                lonlat=True,
            )
            idx_c = np.searchsorted(fp_pix, pix_c)
            in_c = (idx_c < n_fp) & (fp_pix[np.minimum(idx_c, n_fp - 1)] == pix_c)
            idx_in = idx_c[in_c]
            if len(idx_in) == 0:
                continue

            f_c = np.asarray(found[start:end])[in_c]
            ok_c = np.asarray(ok[start:end])[in_c]
            e_c = np.asarray(err[start:end])[in_c]
            ext_c = np.asarray(ext[start:end])[in_c]

            n_all += np.bincount(idx_in, minlength=n_fp)
            nb_c = ok_c.sum(axis=1)
            f3 = f_c & (nb_c >= 3)
            f5 = f_c & (nb_c >= 5)
            n_3b += np.bincount(idx_in[f3], minlength=n_fp)
            n_5b += np.bincount(idx_in[f5], minlength=n_fp)
            sum_nband += np.bincount(
                idx_in[f_c], weights=nb_c[f_c].astype(np.float64), minlength=n_fp
            )

            ext_ok = f_c & np.isfinite(ext_c) & (ext_c >= 0.0) & (ext_c < 5.0)
            sum_ext += np.bincount(
                idx_in[ext_ok], weights=ext_c[ext_ok].astype(np.float64), minlength=n_fp
            )
            n_ext += np.bincount(idx_in[ext_ok], minlength=n_fp)

            for b in range(6):
                ok_b = f_c & ok_c[:, b]
                n_ok_band[:, b] += np.bincount(idx_in[ok_b], minlength=n_fp)
                eb = e_c[:, b]
                val_e = ok_b & np.isfinite(eb) & (eb > 1e-5) & (eb < 50.0)
                if np.any(val_e):
                    # -2.5 * log10(e_b) is an exact linear proxy for 5-sigma GAaP depth (mag)
                    depth_proxy = -2.5 * np.log10(eb[val_e].astype(np.float64))
                    sum_depth_band[:, b] += np.bincount(
                        idx_in[val_e], weights=depth_proxy, minlength=n_fp
                    )
                    n_depth_band[:, b] += np.bincount(idx_in[val_e], minlength=n_fp)

        # Extract frostz lens RA/Dec before freeing ra_full/dec_full
        fr_ra = ra_full[fr_rows].copy()
        fr_dec = dec_full[fr_rows].copy()
        del ra_full, dec_full
    gc.collect()
    log("Finished streaming 191M phot_full rows.", t0)

    # Compute per-pixel maps
    denom_all = np.maximum(n_all, 1)
    f_3b = n_3b / denom_all
    f_5b = n_5b / denom_all
    nband_mean = sum_nband / np.maximum(n_ok_band.max(axis=1), 1)
    ebv_phot = np.where(n_ext > 0, sum_ext / np.maximum(n_ext, 1), np.nan)

    f_ok_maps = n_ok_band / denom_all[:, None]
    depth_maps = np.where(
        n_depth_band >= 3, sum_depth_band / np.maximum(n_depth_band, 1), np.nan
    )

    clean_3b = (n_all >= 10) & (f_3b >= 0.90)
    clean_5b = (n_all >= 10) & (f_5b >= 0.80)
    pix_area = hp.nside2pixarea(1024, degrees=True)
    log(
        f"Masks: clean_3b={clean_3b.sum():,} pix ({clean_3b.sum() * pix_area:.1f} deg^2), "
        f"clean_5b={clean_5b.sum():,} pix ({clean_5b.sum() * pix_area:.1f} deg^2)",
        t0,
    )

    # Assemble complete multi-band feature matrix
    mb_cols = (
        [f"f_ok_{b}" for b in BANDS]
        + [f"depth_{b}" for b in BANDS]
        + ["f_3b", "f_5b", "nband_mean", "ebv_phot"]
    )
    mb_mat = np.column_stack([f_ok_maps, depth_maps, f_3b, f_5b, nband_mean, ebv_phot])
    all_feat_names = r_feat_cols + mb_cols
    all_sp_mat = np.hstack([r_sp_mat, mb_mat]).astype(np.float32)

    # Map frostz lenses to fp_pix indices and compute 5-bin pixel counts
    fr_pix = hp.ang2pix(
        1024, fr_ra.astype(np.float64), fr_dec.astype(np.float64), lonlat=True
    )
    idx_fr_fp = np.searchsorted(fp_pix, fr_pix)
    in_fp = (idx_fr_fp < n_fp) & (fp_pix[np.minimum(idx_fr_fp, n_fp - 1)] == fr_pix)
    fr_ra = fr_ra[in_fp]
    fr_dec = fr_dec[in_fp]
    fr_bin = fr_bin[in_fp]
    fr_nband = fr_nband[in_fp]
    idx_fr_fp = idx_fr_fp[in_fp]

    counts_5bin = np.zeros((5, n_fp), dtype=np.int32)
    for k in range(5):
        counts_5bin[k] = np.bincount(idx_fr_fp[fr_bin == k], minlength=n_fp)

    # Save permanent HDF5 multi-band survey-property map table
    h5_path = HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5"
    with h5py.File(h5_path, "w") as hf:
        hf.attrs["nside"] = 1024
        hf.attrs["ordering"] = "RING"
        hf.attrs["bands"] = ",".join(BANDS)
        hf.attrs["area_r_deg2"] = float(n_fp * pix_area)
        hf.attrs["area_clean_3b_deg2"] = float(clean_3b.sum() * pix_area)
        hf.attrs["area_clean_5b_deg2"] = float(clean_5b.sum() * pix_area)
        hf.create_dataset("pix", data=fp_pix, compression="gzip", compression_opts=4)
        hf.create_dataset(
            "n_all", data=n_all.astype(np.int32), compression="gzip", compression_opts=4
        )
        hf.create_dataset(
            "clean_3b", data=clean_3b, compression="gzip", compression_opts=4
        )
        hf.create_dataset(
            "clean_5b", data=clean_5b, compression="gzip", compression_opts=4
        )
        hf.create_dataset(
            "features", data=all_sp_mat, compression="gzip", compression_opts=4
        )
        hf.create_dataset("feature_names", data=np.array(all_feat_names, dtype="S32"))
        hf.create_dataset(
            "frostz_counts_5bin",
            data=counts_5bin,
            compression="gzip",
            compression_opts=4,
        )
    log(f"Saved permanent HDF5 multi-band survey-property table to {h5_path}", t0)

    # Save scratch lens coordinates for Job 2 TreeCorr measurements
    np.savez(
        TMP_DIR / "frostz_w4_lenses.npz",
        ra=fr_ra,
        dec=fr_dec,
        bin=fr_bin,
        nband=fr_nband,
        idx_fp=idx_fr_fp.astype(np.int32),
    )

    # Diagnose multi-band property drivers on clean_3b (4,924 deg^2) and clean_5b (3,907 deg^2)
    diag_out = {
        "n_fp": int(n_fp),
        "area_clean_3b_deg2": round(float(clean_3b.sum() * pix_area), 2),
        "area_clean_5b_deg2": round(float(clean_5b.sum() * pix_area), 2),
        "feature_names": all_feat_names,
        "band_coverage_in_clean_3b": {
            b: round(float(np.mean(f_ok_maps[clean_3b, bi])), 4)
            for bi, b in enumerate(BANDS)
        },
        "band_coverage_in_clean_5b": {
            b: round(float(np.mean(f_ok_maps[clean_5b, bi])), 4)
            for bi, b in enumerate(BANDS)
        },
        "clean_3b_diagnosis": {},
        "clean_5b_diagnosis": {},
    }

    r_only_idx = [
        all_feat_names.index(c)
        for c in ["star_T_psf", "maglim", "ebv_dust", "star_density", "airmass", "f_3b"]
        if c in all_feat_names
    ]

    for mask_name, mask_arr in [
        ("clean_3b_diagnosis", clean_3b),
        ("clean_5b_diagnosis", clean_5b),
    ]:
        X_m, _, _ = wsys.standardize_features(all_sp_mat[mask_arr])
        X_r = X_m[:, r_only_idx]
        comp_m = f_3b[mask_arr] if "3b" in mask_name else f_5b[mask_arr]
        for k in range(5):
            cnt_k = counts_5bin[k, mask_arr].astype(np.float64)
            r2_ronly = wsys.fit_ridge_wsys(cnt_k, X_r, l2=25.0, completeness=comp_m)[
                "r2"
            ]
            diag_k = wsys.diagnose_property_importance(
                cnt_k, X_m, all_feat_names, l2=25.0, completeness=comp_m
            )
            diag_out[mask_name][f"bin{k + 1}"] = {
                "r2_rband_only_wave3": round(float(r2_ronly), 6),
                "r2_multiband_linear": diag_k["r2_full_linear"],
                "variance_gain_ratio": round(
                    float(diag_k["r2_full_linear"] / max(r2_ronly, 1e-8)), 2
                ),
                "top8_drivers": diag_k["ranked_features"][:8],
            }
            top3 = [
                (r["feature"], r["r2_single"]) for r in diag_k["ranked_features"][:3]
            ]
            log(
                f"  [{mask_name} bin{k + 1}] R2: r-only={r2_ronly:.5f} -> multiband={diag_k['r2_full_linear']:.5f} "
                f"({diag_k['r2_full_linear'] / max(r2_ronly, 1e-8):.2f}x) | top3={top3}",
                t0,
            )

    (DATA_DIR / "wave4_sp_diagnosis.json").write_text(json.dumps(diag_out, indent=2))
    log("Saved wave4_sp_diagnosis.json!", t0)


if __name__ == "__main__":
    main()
