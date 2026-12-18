#!/usr/bin/env python3
"""River 4 Step 2b: Measure strictly blinded UNIONS v2.0.0 3x2pt data vectors (LSx & frostz)
and blinded 2-pt systematics splits (North/South, seeing, maglim, deeper shape cuts).

HARD BLINDING WALL:
- All raw cosmic shear (xi_+, xi_-) and galaxy-galaxy lensing (gamma_t) are blinded
  atomically in memory via `blinding.apply_blind_atomic` using a single sealed Muir-style
  3x2pt blind before ANY value is written to disk.
- Raw unblinded E-mode / gamma_t vectors are NEVER printed, logged, or saved.
- w(theta), cross-shear gamma_x, boost factors B(theta), and 1-pt mean shear c_k are
  blind-safe and saved directly.
"""

from __future__ import annotations

import json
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
from blinding import apply_blind_atomic, draw_blind  # noqa: E402
from theory_3x2pt import (  # noqa: E402
    ThreeByTwoEngine,
    build_scale_cut_mask,
    load_analysis_config,
)

THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def measure_cosmic_shear(
    src_cats: list[treecorr.Catalog],
    tc_kw: dict,
    t0: float | None = None,
    label: str = "CS",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure 10-pair tomographic xi_+ and xi_- (raw, in-memory only!)."""
    pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    nb = tc_kw["nbins"]
    xi_p = np.zeros((10, nb), dtype=np.float64)
    xi_m = np.zeros((10, nb), dtype=np.float64)
    r_nom = None
    for p_idx, (i, j) in enumerate(pairs):
        gg = treecorr.GGCorrelation(**tc_kw)
        if i == j:
            gg.process(src_cats[i])
        else:
            gg.process(src_cats[i], src_cats[j])
        xi_p[p_idx] = gg.xip
        xi_m[p_idx] = gg.xim
        if r_nom is None:
            r_nom = gg.meanr.copy()
        if t0 is not None:
            log(f"  [{label}] pair ({i + 1},{j + 1}) done ({p_idx + 1}/10)", t0)
    return xi_p, xi_m, r_nom


def measure_2x2pt_for_lenses(
    lens_npz: Path,
    src_cats: list[treecorr.Catalog],
    tc_ng: dict,
    tc_nn: dict,
    t0: float,
    label: str,
) -> dict[str, np.ndarray]:
    """Measure w(theta), random-subtracted gamma_t & gamma_x, and boost factors B(theta)."""
    d = np.load(lens_npz)
    ra_l, dec_l, w_l, bin_l = d["ra"], d["dec"], d["w"], d["bin"]
    ran_ra, ran_dec = d["ran_ra"][:2_500_000], d["ran_dec"][:2_500_000]
    rcat = treecorr.Catalog(ra=ran_ra, dec=ran_dec, ra_units="deg", dec_units="deg")
    W_r = float(len(ran_ra))

    nb = tc_nn["nbins"]
    w_arr = np.zeros((5, nb), dtype=np.float64)
    gt_arr = np.zeros((5, 4, nb), dtype=np.float64)
    gx_arr = np.zeros((5, 4, nb), dtype=np.float64)
    boost_arr = np.ones((5, 4, nb), dtype=np.float64)

    # Precompute RR once (shared across all 5 lens bins!)
    log(f"[{label}] Computing RR on {len(ran_ra):,} randoms...", t0)
    rr = treecorr.NNCorrelation(**tc_nn)
    rr.process(rcat)

    # Precompute random-source RG once per source bin (4 bins)
    log(f"[{label}] Computing RG (random x source) for 4 source bins...", t0)
    rg_list = []
    for j in range(4):
        rg = treecorr.NGCorrelation(**tc_ng)
        rg.process(rcat, src_cats[j])
        rg_list.append(rg)

    for k in range(5):
        mk = bin_l == k
        n_k = int(mk.sum())
        if n_k < 100:
            log(f"[{label}] Bin {k + 1} has only {n_k} galaxies; skipping", t0)
            continue
        lcat = treecorr.Catalog(
            ra=ra_l[mk], dec=dec_l[mk], w=w_l[mk], ra_units="deg", dec_units="deg"
        )
        W_l = float(np.sum(w_l[mk], dtype=np.float64))

        # w(theta) via Landy-Szalay
        dd = treecorr.NNCorrelation(**tc_nn)
        dr = treecorr.NNCorrelation(**tc_nn)
        dd.process(lcat)
        dr.process(lcat, rcat)
        xi_w, _ = dd.calculateXi(rr=rr, dr=dr)
        w_arr[k] = xi_w

        # gamma_t, gamma_x, and boost factor B(theta)
        for j in range(4):
            ng = treecorr.NGCorrelation(**tc_ng)
            ng.process(lcat, src_cats[j])
            gt_arr[k, j] = ng.xi - rg_list[j].xi
            gx_arr[k, j] = ng.xi_im - rg_list[j].xi_im
            # Boost factor: (sum_ls w_l w_s / W_l) / (sum_rs w_s / W_r)
            num = ng.weight / max(W_l, 1e-12)
            den = np.maximum(rg_list[j].weight / max(W_r, 1e-12), 1e-30)
            boost_arr[k, j] = num / den
        log(f"[{label}] Finished lens bin {k + 1}/5 (N={n_k:,})", t0)

    return {"w": w_arr, "gt": gt_arr, "gx": gx_arr, "boost": boost_arr}


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    tb = cfg["survey"]["theta_binning"]

    # Draw sealed production blind once before touching any shape data
    draw_blind()
    log("Sealed Muir-style 3x2pt blind initialized (secret never logged).", t0)

    # Load UNIONS v2.0.0 tomographic sources (and build frostz lenses from full RA/Dec in one pass!)
    log(f"Loading tomographic sources from {SHAPE_FITS}...", t0)
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        ra_full = np.asarray(d["RA"], dtype=np.float32)
        dec_full = np.asarray(d["Dec"], dtype=np.float32)

        # Build frostz_lenses.npz only if not already cached in TMP_DIR
        if not (TMP_DIR / "frostz_lenses.npz").exists():
            fr_in = np.load(TMP_DIR / "frostz_rows_bins.npz")
            fr_rows = fr_in["rows"]
            fr_ra = ra_full[fr_rows]
            fr_dec = dec_full[fr_rows]
            fr_bin = fr_in["bin"]
            fp_pix_fr = fr_in["fp_pix"]
            sp_mat = fr_in["sp_mat"].astype(np.float64)
            fr_pix = hp.ang2pix(
                1024, fr_ra.astype(np.float64), fr_dec.astype(np.float64), lonlat=True
            )
            fr_w = np.ones(len(fr_ra), dtype=np.float32)
            n_fp = len(fp_pix_fr)
            valid_sp = np.all(np.isfinite(sp_mat), axis=1)
            mu_sp = np.nanmean(sp_mat[valid_sp], axis=0)
            sd_sp = np.where(
                np.nanstd(sp_mat[valid_sp], axis=0) > 1e-12,
                np.nanstd(sp_mat[valid_sp], axis=0),
                1.0,
            )
            X_sp = np.where(np.isfinite(sp_mat), (sp_mat - mu_sp) / sd_sp, 0.0)
            XtX_inv = np.linalg.inv(X_sp.T @ X_sp + 25.0 * np.eye(X_sp.shape[1]))
            for k in range(5):
                mk = fr_bin == k
                if mk.sum() > 1000:
                    idx_k = np.searchsorted(fp_pix_fr, fr_pix[mk])
                    ok_k = (idx_k < n_fp) & (
                        fp_pix_fr[np.minimum(idx_k, n_fp - 1)] == fr_pix[mk]
                    )
                    cnt = np.bincount(idx_k[ok_k], minlength=n_fp).astype(np.float64)
                    delta = cnt / max(float(cnt.mean()), 1e-6) - 1.0
                    beta = XtX_inv @ (X_sp.T @ delta)
                    w_pix = 1.0 / np.clip(1.0 + X_sp @ beta, 0.5, 2.0)
                    w_pix /= float(np.mean(w_pix))
                    wk = np.ones(int(mk.sum()), dtype=np.float32)
                    wk[ok_k] = w_pix[idx_k[ok_k]].astype(np.float32)
                    fr_w[mk] = wk
            np.savez(
                TMP_DIR / "frostz_lenses.npz",
                ra=fr_ra,
                dec=fr_dec,
                w=fr_w,
                bin=fr_bin,
                ran_ra=fr_in["ran_ra"],
                ran_dec=fr_in["ran_dec"],
            )
            del fr_in, fr_rows, fr_ra, fr_dec, fr_bin, fr_pix, fr_w, X_sp, sp_mat
            log("Assembled frostz_lenses.npz with NSIDE=1024 ridge w_sys weights.", t0)
        else:
            log("Reusing cached frostz_lenses.npz from TMP_DIR.", t0)

        tbin = np.asarray(d["TOM_BIN_ID"], dtype=np.int8)
        sel = tbin >= 1
        ra_s = ra_full[sel]
        dec_s = dec_full[sel]
        del ra_full, dec_full
        e1_s = np.asarray(d["e1"][sel], dtype=np.float32)
        e2_s = np.asarray(d["e2"][sel], dtype=np.float32)
        w_s = np.asarray(d["w_des"][sel], dtype=np.float32)
        sr_s = np.asarray(d["SIZE_RATIO"][sel], dtype=np.float32)
        snr_s = np.asarray(d["SNR"][sel], dtype=np.float32)
        tbin = tbin[sel]
    log(f"Loaded {len(ra_s):,} tomographic sources (TOM_BIN_ID 1..4).", t0)

    # Subtract per-bin weighted mean shear c_k (and save for Gate S5)
    c_bias = {}
    src_cats = []
    for k in range(1, 5):
        mk = tbin == k
        wk = w_s[mk].astype(np.float64)
        wsum = float(wk.sum())
        c1 = float(np.sum(wk * e1_s[mk], dtype=np.float64) / wsum)
        c2 = float(np.sum(wk * e2_s[mk], dtype=np.float64) / wsum)
        e1_k = (e1_s[mk] - c1).astype(np.float64)
        e2_k = (e2_s[mk] - c2).astype(np.float64)
        # Note: TreeCorr uses standard (-g1, g2) or (g1, g2) depending on convention;
        # UNIONS ShapePipe uses standard TreeCorr flip_g1=False, g2=+e2 (verify consistent with cosmo_val)
        src_cats.append(
            treecorr.Catalog(
                ra=ra_s[mk],
                dec=dec_s[mk],
                g1=e1_k,
                g2=e2_k,
                w=wk,
                ra_units="deg",
                dec_units="deg",
            )
        )
        c_bias[f"bin{k}"] = {
            "n_gal": int(mk.sum()),
            "c1": c1,
            "c2": c2,
            "sum_w": wsum,
        }
    (DATA_DIR / "source_additive_bias_s5.json").write_text(json.dumps(c_bias, indent=2))
    log(
        "Recorded per-bin additive bias c_k (Gate S5) and built 4 source TreeCorr catalogs.",
        t0,
    )

    tc_gg = dict(
        min_sep=tb["min_arcmin"],
        max_sep=tb["max_arcmin"],
        nbins=tb["nbins"],
        sep_units="arcmin",
        bin_slop=0.35,
        num_threads=THREADS,
    )
    tc_ng = dict(
        min_sep=tb["min_arcmin"],
        max_sep=tb["max_arcmin"],
        nbins=tb["nbins"],
        sep_units="arcmin",
        bin_slop=0.25,
        num_threads=THREADS,
    )
    tc_nn = dict(
        min_sep=tb["min_arcmin"],
        max_sep=tb["max_arcmin"],
        nbins=tb["nbins"],
        sep_units="arcmin",
        bin_slop=0.15,
        num_threads=THREADS,
    )

    # 1) Measure raw cosmic shear in memory (NEVER printed or written!)
    log("Measuring tomographic cosmic shear xi_pm (10 pairs, bin_slop=0.35)...", t0)
    raw_xip, raw_xim, theta_meas = measure_cosmic_shear(
        src_cats, tc_gg, t0=t0, label="CS"
    )
    log(
        "Cosmic shear measured in memory (held strictly unprinted pending atomic blind).",
        t0,
    )

    # 2) Measure LSx 2x2pt & atomically blind full 3x2pt
    lsx_2x2 = measure_2x2pt_for_lenses(
        TMP_DIR / "lsx_lenses.npz", src_cats, tc_ng, tc_nn, t0, "LSx"
    )
    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    masks_lsx = build_scale_cut_mask(
        eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, "eft_1loop"
    )
    raw_lsx = {"xi_p": raw_xip, "xi_m": raw_xim, "gt": lsx_2x2["gt"], "w": lsx_2x2["w"]}
    blinded_lsx, stamp_lsx = apply_blind_atomic(raw_lsx, eng_lsx, masks_lsx)
    del raw_lsx, lsx_2x2["gt"]
    np.savez_compressed(
        DATA_DIR / "unions_3x2pt_lsx_blinded.npz",
        xi_p=blinded_lsx["xi_p"],
        xi_m=blinded_lsx["xi_m"],
        gt=blinded_lsx["gt"],
        w=blinded_lsx["w"],
        gx=lsx_2x2["gx"],
        boost=lsx_2x2["boost"],
        theta_arcmin=theta_meas,
        blind_id=stamp_lsx["BLIND_ID"],
        blind_sha256=stamp_lsx["BLIND_SHA256"],
        blind_mode=stamp_lsx["BLIND_MODE"],
    )
    (DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").write_text(
        json.dumps(stamp_lsx, indent=2)
    )
    log(
        f"Saved STRICTLY BLINDED LSx 3x2pt vector (stamp={stamp_lsx['BLIND_ID']}:{stamp_lsx['BLIND_SHA256']}).",
        t0,
    )

    # 3) Measure frostz 2x2pt & atomically blind full 3x2pt with the EXACT SAME blind
    fr_2x2 = measure_2x2pt_for_lenses(
        TMP_DIR / "frostz_lenses.npz", src_cats, tc_ng, tc_nn, t0, "frostz"
    )
    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    masks_fr = build_scale_cut_mask(
        eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, "eft_1loop"
    )
    raw_fr = {"xi_p": raw_xip, "xi_m": raw_xim, "gt": fr_2x2["gt"], "w": fr_2x2["w"]}
    blinded_fr, stamp_fr = apply_blind_atomic(raw_fr, eng_fr, masks_fr)
    del raw_fr, fr_2x2["gt"]
    np.savez_compressed(
        DATA_DIR / "unions_3x2pt_frostz_blinded.npz",
        xi_p=blinded_fr["xi_p"],
        xi_m=blinded_fr["xi_m"],
        gt=blinded_fr["gt"],
        w=blinded_fr["w"],
        gx=fr_2x2["gx"],
        boost=fr_2x2["boost"],
        theta_arcmin=theta_meas,
        blind_id=stamp_fr["BLIND_ID"],
        blind_sha256=stamp_fr["BLIND_SHA256"],
        blind_mode=stamp_fr["BLIND_MODE"],
    )
    (DATA_DIR / "unions_3x2pt_frostz_blinded.stamp.json").write_text(
        json.dumps(stamp_fr, indent=2)
    )
    log(
        f"Saved STRICTLY BLINDED frostz 3x2pt vector (stamp={stamp_fr['BLIND_ID']}:{stamp_fr['BLIND_SHA256']}).",
        t0,
    )

    # Compute shear shift (blinded - raw) ONLY in memory to apply identically to 2-pt splits, then delete raw!
    shift_xip = blinded_lsx["xi_p"] - raw_xip
    shift_xim = blinded_lsx["xi_m"] - raw_xim
    del raw_xip, raw_xim

    # 4) Measure blinded 2-pt systematics splits (Gate D6): North/South, seeing, maglim, deeper shape cuts
    log(
        "Measuring blinded 2-pt systematics splits (Gate D6: N/S, seeing, maglim, deeper shape cuts)...",
        t0,
    )
    sm = np.load(TMP_DIR / "split_masks_nside1024.npz")
    fp_pix = sm["fp_pix"]
    pix_s = hp.ang2pix(
        1024, ra_s.astype(np.float64), dec_s.astype(np.float64), lonlat=True
    )
    idx_s = np.searchsorted(fp_pix, pix_s)
    in_s = (idx_s < len(fp_pix)) & (fp_pix[np.minimum(idx_s, len(fp_pix) - 1)] == pix_s)
    idx_safe = np.minimum(idx_s, len(fp_pix) - 1)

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
    tc_split = dict(
        min_sep=tb["min_arcmin"],
        max_sep=tb["max_arcmin"],
        nbins=tb["nbins"],
        sep_units="arcmin",
        bin_slop=0.50,
        num_threads=THREADS,
    )
    splits_out = {"theta_arcmin": theta_meas, "blind_id": stamp_lsx["BLIND_ID"]}
    for sname, smask in split_defs.items():
        cats_sp = []
        for k in range(1, 5):
            mk = (tbin == k) & smask
            wk = w_s[mk].astype(np.float64)
            wsum = max(float(wk.sum()), 1e-12)
            c1 = float(np.sum(wk * e1_s[mk], dtype=np.float64) / wsum)
            c2 = float(np.sum(wk * e2_s[mk], dtype=np.float64) / wsum)
            cats_sp.append(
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
        sp_xip, sp_xim, _ = measure_cosmic_shear(cats_sp, tc_split)
        # Apply identical blind shift atomically in memory!
        splits_out[f"{sname}_xi_p"] = sp_xip + shift_xip
        splits_out[f"{sname}_xi_m"] = sp_xim + shift_xim
        splits_out[f"{sname}_n_gal"] = int(smask.sum())
        del sp_xip, sp_xim
        log(f"  Split '{sname}' measured & blinded (N={int(smask.sum()):,}).", t0)

    del shift_xip, shift_xim
    np.savez_compressed(DATA_DIR / "unions_splits_blinded.npz", **splits_out)
    log("All blinded 3x2pt measurements and D6 splits complete!", t0)


if __name__ == "__main__":
    main()
