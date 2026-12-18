#!/usr/bin/env python3
"""River 4 Wave 4 Step 2: Fit multi-band linear/poly2/MLP (sysnet-style) w_sys weights,
run mock-injection over-subtraction audits, compare 4,924 deg^2 phot_full vs 3,907 deg^2
5-band ugriz footprints, and measure strictly blinded frostz 3x2pt data vectors.

HARD BLINDING WALL:
- Applies the exact sealed Muir-style 3x2pt blind (unions-r4-3x2pt-v1) atomically in memory
  to gamma_t; reuses already-blinded cosmic shear xi_p, xi_m from unions_3x2pt_lsx_blinded.npz.
- Never prints, logs, or saves unblinded gamma_t or cosmic shear.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import h5py
import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import treecorr
from astropy.io import fits

jax.config.update("jax_enable_x64", True)

import importlib.util

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
if str(R4_DIR) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

# Load narcissus.wsys directly from feat/frostz-multiband-wsys worktree (avoiding theory_3x2pt's R2_SRC shadow)
_wsys_spec = importlib.util.spec_from_file_location(
    "narcissus_wsys",
    "/project/6001537/cmurray/holiday_watershed/narcissus-river4/src/narcissus/wsys.py",
)
wsys = importlib.util.module_from_spec(_wsys_spec)
_wsys_spec.loader.exec_module(wsys)

from blinding import apply_blind_atomic, require_blind_stamp  # noqa: E402
from theory_3x2pt import (  # noqa: E402
    ThreeByTwoEngine,
    build_scale_cut_mask,
    load_analysis_config,
)

DATA_DIR = R4_DIR / "data"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
TMP_DIR = Path("/scratch/cmurray/river4_w4_tmp")
SHAPE_FITS = Path(
    "/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits"
)

THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def make_uniform_randoms(
    mask_pix: np.ndarray, n_ran: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mask_nest = hp.ring2nest(1024, mask_pix)
    r_parent = mask_nest[rng.integers(0, len(mask_pix), size=n_ran)]
    r_sub = rng.integers(0, 256, size=n_ran)
    r_pix_hi = r_parent * 256 + r_sub
    ran_ra, ran_dec = hp.pix2ang(16384, r_pix_hi, nest=True, lonlat=True)
    return ran_ra.astype(np.float32), ran_dec.astype(np.float32)


def measure_w_for_weights(
    fr_ra: np.ndarray,
    fr_dec: np.ndarray,
    fr_bin: np.ndarray,
    idx_m: np.ndarray,
    w_pix_5bin: np.ndarray,
    rcat: treecorr.Catalog,
    rr: treecorr.NNCorrelation,
    tc_nn: dict,
    nb: int,
) -> np.ndarray:
    w_arr = np.zeros((5, nb), dtype=np.float64)
    for k in range(5):
        mk = fr_bin == k
        wk = w_pix_5bin[k, idx_m[mk]].astype(np.float32)
        lcat = treecorr.Catalog(
            ra=fr_ra[mk], dec=fr_dec[mk], w=wk, ra_units="deg", dec_units="deg"
        )
        dd = treecorr.NNCorrelation(**tc_nn)
        dr = treecorr.NNCorrelation(**tc_nn)
        dd.process(lcat)
        dr.process(lcat, rcat)
        w_arr[k], _ = dd.calculateXi(rr=rr, dr=dr)
    return w_arr


def measure_gt_gx_boost(
    fr_ra: np.ndarray,
    fr_dec: np.ndarray,
    fr_bin: np.ndarray,
    idx_m: np.ndarray,
    w_pix_5bin: np.ndarray,
    src_cats: list[treecorr.Catalog],
    rg_list: list[treecorr.NGCorrelation],
    W_r: float,
    tc_ng: dict,
    nb: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gt_raw = np.zeros((5, 4, nb), dtype=np.float64)
    gx_arr = np.zeros((5, 4, nb), dtype=np.float64)
    boost_arr = np.ones((5, 4, nb), dtype=np.float64)
    for k in range(5):
        mk = fr_bin == k
        wk = w_pix_5bin[k, idx_m[mk]].astype(np.float32)
        lcat = treecorr.Catalog(
            ra=fr_ra[mk], dec=fr_dec[mk], w=wk, ra_units="deg", dec_units="deg"
        )
        W_l = float(np.sum(wk, dtype=np.float64))
        for j in range(4):
            ng = treecorr.NGCorrelation(**tc_ng)
            ng.process(lcat, src_cats[j])
            gt_raw[k, j] = ng.xi - rg_list[j].xi
            gx_arr[k, j] = ng.xi_im - rg_list[j].xi_im
            num = ng.weight / max(W_l, 1e-12)
            den = np.maximum(rg_list[j].weight / max(W_r, 1e-12), 1e-30)
            boost_arr[k, j] = num / den
    return gt_raw, gx_arr, boost_arr


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    tb = cfg["survey"]["theta_binning"]
    nb = tb["nbins"]

    # 1. Load already-blinded cosmic shear & sealed frostz blind shift
    lsx_stamp = json.loads(
        (DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text()
    )
    require_blind_stamp(lsx_stamp)
    lsx_d = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    blinded_xip = np.asarray(lsx_d["xi_p"], dtype=np.float64)
    blinded_xim = np.asarray(lsx_d["xi_m"], dtype=np.float64)
    theta_meas = np.asarray(lsx_d["theta_arcmin"], dtype=np.float64)

    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    masks_fr = build_scale_cut_mask(
        eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, "eft_1loop"
    )
    zero_dv = {
        "xi_p": np.zeros((10, nb), dtype=np.float64),
        "xi_m": np.zeros((10, nb), dtype=np.float64),
        "gt": np.zeros((5, 4, nb), dtype=np.float64),
        "w": np.zeros((5, nb), dtype=np.float64),
    }
    shift_dv, stamp = apply_blind_atomic(zero_dv, eng_fr, masks_fr)
    assert float(np.max(np.abs(shift_dv["w"]))) == 0.0, (
        "Blinding wall violation: w(theta) must not shift!"
    )
    shift_gt = shift_dv["gt"]
    del shift_dv, zero_dv
    log(
        f"Loaded sealed frostz blind shift ({stamp['BLIND_ID']}:{stamp['BLIND_SHA256']}).",
        t0,
    )

    # 2. Load multi-band NSIDE=1024 survey-property HDF5 table
    h5_path = HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5"
    with h5py.File(h5_path, "r") as hf:
        fp_pix = hf["pix"][:]
        clean_3b = hf["clean_3b"][:]
        clean_5b = hf["clean_5b"][:]
        features = hf["features"][:].astype(np.float64)
        feat_names = [x.decode("utf-8") for x in hf["feature_names"][:]]
        counts_5bin = hf["frostz_counts_5bin"][:].astype(np.float64)
        area_3b = float(hf.attrs["area_clean_3b_deg2"])
        area_5b = float(hf.attrs["area_clean_5b_deg2"])

    f3b_col = feat_names.index("f_3b")
    f5b_col = feat_names.index("f_5b")
    r_only_cols = [
        feat_names.index(c)
        for c in ["star_T_psf", "maglim", "ebv_dust", "star_density", "airmass", "f_3b"]
        if c in feat_names
    ]
    # Select top physical interaction columns for poly2 (depths + completeness + dust + seeing + stars)
    inter_names = [
        "depth_u",
        "depth_g",
        "depth_r",
        "depth_i",
        "depth_z",
        "depth_z2",
        "f_ok_u",
        "f_ok_g",
        "f_ok_i",
        "f_ok_z",
        "f_5b",
        "ebv_dust",
        "star_density",
        "maglim",
    ]
    inter_idx = [feat_names.index(c) for c in inter_names if c in feat_names]

    # 3. Fit all 4 w_sys methods on clean_3b (4,924 deg^2)
    pix_3b = fp_pix[clean_3b]
    n_3b = len(pix_3b)
    X_3b, _, _ = wsys.standardize_features(features[clean_3b])
    comp_3b = features[clean_3b, f3b_col]
    fold_3b = wsys.assign_spatial_folds(
        pix_3b, nside_in=1024, nside_patch=8, n_folds=5, seed=20261213
    )
    log(
        f"clean_3b: {n_3b:,} pix ({area_3b:.1f} deg^2), {X_3b.shape[1]} features, 5 spatial folds (NSIDE=8).",
        t0,
    )

    w3b = {
        m: np.ones((5, n_3b), dtype=np.float64)
        for m in ("r_ridge", "mb_ridge", "mb_poly2_cv", "mb_mlp_cv")
    }
    rel_pred_mlp_3b = np.ones((5, n_3b), dtype=np.float64)
    fit_summary_3b = {}

    for k in range(5):
        cnt_k = counts_5bin[k, clean_3b]
        r_lin = wsys.fit_ridge_wsys(
            cnt_k, X_3b[:, r_only_cols], l2=25.0, completeness=comp_3b
        )
        mb_lin = wsys.fit_ridge_wsys(cnt_k, X_3b, l2=50.0, completeness=comp_3b)
        mb_poly = wsys.fit_poly_ridge_wsys(
            cnt_k,
            X_3b,
            fold_3b,
            l2_grid=(100.0, 500.0, 2000.0, 10000.0),
            completeness=comp_3b,
            interaction_indices=inter_idx,
        )
        mb_mlp = wsys.fit_mlp_sysnet_wsys(
            cnt_k,
            X_3b,
            fold_3b,
            hidden_dims=(32, 16),
            l2=2e-4,
            lr=5e-3,
            n_epochs=35,
            batch_size=65536,
            n_ensemble=2,
            seed=2026 + k,
            completeness=comp_3b,
        )
        w3b["r_ridge"][k] = r_lin["weights"]
        w3b["mb_ridge"][k] = mb_lin["weights"]
        w3b["mb_poly2_cv"][k] = mb_poly["weights"]
        w3b["mb_mlp_cv"][k] = mb_mlp["weights"]
        rel_pred_mlp_3b[k] = mb_mlp["rel_pred"]

        fit_summary_3b[f"bin{k + 1}"] = {
            "r_ridge": {
                "r2": round(r_lin["r2"], 5),
                "dev": round(r_lin["poisson_deviance"], 5),
                "w_std": round(r_lin["w_std"], 4),
            },
            "mb_ridge": {
                "r2": round(mb_lin["r2"], 5),
                "dev": round(mb_lin["poisson_deviance"], 5),
                "w_std": round(mb_lin["w_std"], 4),
            },
            "mb_poly2_cv": {
                "r2_oof": round(mb_poly["r2_oof"], 5),
                "dev_oof": round(mb_poly["poisson_deviance_oof"], 5),
                "best_l2": mb_poly["best_l2"],
                "w_std": round(mb_poly["w_std"], 4),
            },
            "mb_mlp_cv": {
                "r2_oof": round(mb_mlp["r2_oof"], 5),
                "dev_oof": round(mb_mlp["poisson_deviance_oof"], 5),
                "w_std": round(mb_mlp["w_std"], 4),
            },
        }
        log(
            f"  [3b bin{k + 1}] dev: r_ridge={r_lin['poisson_deviance']:.5f} -> mb_ridge={mb_lin['poisson_deviance']:.5f} "
            f"-> poly2_oof={mb_poly['poisson_deviance_oof']:.5f} -> mlp_oof={mb_mlp['poisson_deviance_oof']:.5f}",
            t0,
        )

    # 4. Fit mb_ridge & mb_mlp_cv on clean_5b (3,907 deg^2 uniform 5-band footprint)
    pix_5b = fp_pix[clean_5b]
    n_5b = len(pix_5b)
    X_5b, _, _ = wsys.standardize_features(features[clean_5b])
    comp_5b = features[clean_5b, f5b_col]
    fold_5b = wsys.assign_spatial_folds(
        pix_5b, nside_in=1024, nside_patch=8, n_folds=5, seed=20261214
    )
    log(
        f"clean_5b: {n_5b:,} pix ({area_5b:.1f} deg^2), fitting mb_ridge and mb_mlp_cv...",
        t0,
    )

    w5b = {m: np.ones((5, n_5b), dtype=np.float64) for m in ("mb_ridge", "mb_mlp_cv")}
    fit_summary_5b = {}
    for k in range(5):
        cnt_k = counts_5bin[k, clean_5b]
        mb_lin = wsys.fit_ridge_wsys(cnt_k, X_5b, l2=50.0, completeness=comp_5b)
        mb_mlp = wsys.fit_mlp_sysnet_wsys(
            cnt_k,
            X_5b,
            fold_5b,
            hidden_dims=(32, 16),
            l2=2e-4,
            lr=5e-3,
            n_epochs=35,
            batch_size=65536,
            n_ensemble=2,
            seed=3026 + k,
            completeness=comp_5b,
        )
        w5b["mb_ridge"][k] = mb_lin["weights"]
        w5b["mb_mlp_cv"][k] = mb_mlp["weights"]
        fit_summary_5b[f"bin{k + 1}"] = {
            "mb_ridge": {
                "r2": round(mb_lin["r2"], 5),
                "dev": round(mb_lin["poisson_deviance"], 5),
                "w_std": round(mb_lin["w_std"], 4),
            },
            "mb_mlp_cv": {
                "r2_oof": round(mb_mlp["r2_oof"], 5),
                "dev_oof": round(mb_mlp["poisson_deviance_oof"], 5),
                "w_std": round(mb_mlp["w_std"], 4),
            },
        }
        log(
            f"  [5b bin{k + 1}] dev: mb_ridge={mb_lin['poisson_deviance']:.5f} -> mlp_oof={mb_mlp['poisson_deviance_oof']:.5f}",
            t0,
        )

    # 5. Mock-injection over-subtraction audit on exact clean_3b mask (bin 3 fiducial C_ell)
    log(
        "Running mock-injection over-subtraction audit (6 null-sys + 6 injected-nonlinear-sys mocks)...",
        t0,
    )
    fid = cfg["fiducial_cosmology"]
    b1_fid = jnp.asarray(eng_fr.lens_meta["b1_fid"], dtype=jnp.float64)
    cls_fid = eng_fr.compute_cls(omega_m=fid["omega_m"], S_8=fid["S_8"], b1=b1_fid)
    cl_b3_grid = np.asarray(cls_fid["C_ll"][2], dtype=np.float64)
    ell_int = np.arange(0, 1025, dtype=np.float64)
    cl_b3 = np.interp(
        ell_int, eng_fr.ell_grid, cl_b3_grid, left=cl_b3_grid[0], right=0.0
    )
    cl_b3[:2] = 0.0
    n_bar_b3_pix = float(np.mean(counts_5bin[2, clean_3b]))

    mock_audit = {}
    audit_methods = {
        "mb_ridge": lambda c, X, fld: wsys.fit_ridge_wsys(c, X, l2=50.0),
        "mb_poly2_cv": lambda c, X, fld: wsys.fit_poly_ridge_wsys(
            c, X, fld, l2_grid=(500.0, 2000.0, 10000.0), interaction_indices=inter_idx
        ),
        "mb_mlp_cv": lambda c, X, fld: wsys.fit_mlp_sysnet_wsys(
            c,
            X,
            fld,
            hidden_dims=(32, 16),
            l2=2e-4,
            lr=5e-3,
            n_epochs=25,
            batch_size=65536,
            n_ensemble=1,
            seed=9001,
        ),
    }
    for mname, fn in audit_methods.items():
        res_null = wsys.audit_wsys_over_subtraction(
            pix_3b,
            1024,
            X_3b,
            fold_3b,
            cl_b3,
            n_bar_b3_pix,
            fn,
            sys_rel_map=None,
            n_mocks=6,
            seed=7001,
        )
        res_inj = wsys.audit_wsys_over_subtraction(
            pix_3b,
            1024,
            X_3b,
            fold_3b,
            cl_b3,
            n_bar_b3_pix,
            fn,
            sys_rel_map=rel_pred_mlp_3b[2],
            n_mocks=6,
            seed=8001,
        )
        mock_audit[mname] = {"null_sys": res_null, "injected_nonlinear_sys": res_inj}
        log(
            f"  [Mock audit {mname:11s}] null max|bias|={res_null['max_abs_frac_bias_corrected']:.4f} "
            f"(bins={res_null['mean_frac_bias_corrected']}) | "
            f"inj raw={res_inj['mean_frac_bias_raw'][:3]} -> corr={res_inj['mean_frac_bias_corrected'][:3]}",
            t0,
        )
    (DATA_DIR / "wave4_wsys_mock_audit.json").write_text(
        json.dumps(mock_audit, indent=2)
    )

    # 6. Load frostz lenses and tomographic sources for TreeCorr measurements
    fr_l = np.load(TMP_DIR / "frostz_w4_lenses.npz")
    fr_ra_all = fr_l["ra"]
    fr_dec_all = fr_l["dec"]
    fr_bin_all = fr_l["bin"]
    idx_fp_all = fr_l["idx_fp"]

    # Map fp_pix index -> clean_3b index and clean_5b index
    fp_to_3b = np.full(len(fp_pix), -1, dtype=np.int32)
    fp_to_3b[clean_3b] = np.arange(n_3b, dtype=np.int32)
    fp_to_5b = np.full(len(fp_pix), -1, dtype=np.int32)
    fp_to_5b[clean_5b] = np.arange(n_5b, dtype=np.int32)

    idx_3b_all = fp_to_3b[idx_fp_all]
    in_3b = idx_3b_all >= 0
    ra_3b, dec_3b, bin_3b, idx_3b = (
        fr_ra_all[in_3b],
        fr_dec_all[in_3b],
        fr_bin_all[in_3b],
        idx_3b_all[in_3b],
    )

    idx_5b_all = fp_to_5b[idx_fp_all]
    in_5b = idx_5b_all >= 0
    ra_5b, dec_5b, bin_5b, idx_5b = (
        fr_ra_all[in_5b],
        fr_dec_all[in_5b],
        fr_bin_all[in_5b],
        idx_5b_all[in_5b],
    )
    del fr_ra_all, fr_dec_all, fr_bin_all, idx_fp_all
    gc.collect()

    counts_3b = [int((bin_3b == k).sum()) for k in range(5)]
    counts_5b = [int((bin_5b == k).sum()) for k in range(5)]
    nbar_3b = [float(c / (area_3b * 3600.0)) for c in counts_3b]
    nbar_5b = [float(c / (area_5b * 3600.0)) for c in counts_5b]
    log(
        f"Lenses: clean_3b={sum(counts_3b):,} ({counts_3b}), clean_5b={sum(counts_5b):,} ({counts_5b})",
        t0,
    )

    # Load sources (for gamma_t / gamma_x / boost)
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        tbin = np.asarray(d["TOM_BIN_ID"], dtype=np.int8)
        sel_s = tbin >= 1
        ra_s = np.asarray(d["RA"][sel_s], dtype=np.float32)
        dec_s = np.asarray(d["Dec"][sel_s], dtype=np.float32)
        e1_s = np.asarray(d["e1"][sel_s], dtype=np.float32)
        e2_s = np.asarray(d["e2"][sel_s], dtype=np.float32)
        w_s = np.asarray(d["w_des"][sel_s], dtype=np.float32)
        tbin = tbin[sel_s]
    src_cats = []
    for k in range(1, 5):
        mk = tbin == k
        wk = w_s[mk].astype(np.float64)
        wsum = float(wk.sum())
        c1 = float(np.sum(wk * e1_s[mk], dtype=np.float64) / wsum)
        c2 = float(np.sum(wk * e2_s[mk], dtype=np.float64) / wsum)
        src_cats.append(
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
    del ra_s, dec_s, e1_s, e2_s, w_s, tbin
    gc.collect()
    log("Built 4 tomographic source TreeCorr catalogs.", t0)

    tc_ng = dict(
        min_sep=tb["min_arcmin"],
        max_sep=tb["max_arcmin"],
        nbins=nb,
        sep_units="arcmin",
        bin_slop=0.25,
        num_threads=THREADS,
    )
    tc_nn = dict(
        min_sep=tb["min_arcmin"],
        max_sep=tb["max_arcmin"],
        nbins=nb,
        sep_units="arcmin",
        bin_slop=0.15,
        num_threads=THREADS,
    )

    # 7. Measure clean_3b (4,924 deg^2): RR + RG + all 4 w(theta) variants + blinded gamma_t for mb_mlp_cv & mb_poly2_cv
    ran_ra_3b, ran_dec_3b = make_uniform_randoms(pix_3b, 4_000_000, seed=20261213)
    rcat_3b = treecorr.Catalog(
        ra=ran_ra_3b, dec=ran_dec_3b, ra_units="deg", dec_units="deg"
    )
    W_r_3b = float(len(ran_ra_3b))
    log("Computing RR and RG on clean_3b (4M randoms)...", t0)
    rr_3b = treecorr.NNCorrelation(**tc_nn)
    rr_3b.process(rcat_3b)
    rg_3b = []
    for j in range(4):
        rg = treecorr.NGCorrelation(**tc_ng)
        rg.process(rcat_3b, src_cats[j])
        rg_3b.append(rg)

    w_3b_all = {}
    for mname in ("r_ridge", "mb_ridge", "mb_poly2_cv", "mb_mlp_cv"):
        w_m = measure_w_for_weights(
            ra_3b, dec_3b, bin_3b, idx_3b, w3b[mname], rcat_3b, rr_3b, tc_nn, nb
        )
        w_3b_all[mname] = w_m
        log(
            f"  [clean_3b {mname:11s}] w(100') = {[round(float(w_m[k, -3]), 5) for k in range(5)]}",
            t0,
        )

    # Measure strictly blinded gamma_t for mb_mlp_cv (primary) and mb_poly2_cv on clean_3b
    gt_raw_mlp_3b, gx_mlp_3b, boost_mlp_3b = measure_gt_gx_boost(
        ra_3b,
        dec_3b,
        bin_3b,
        idx_3b,
        w3b["mb_mlp_cv"],
        src_cats,
        rg_3b,
        W_r_3b,
        tc_ng,
        nb,
    )
    gt_blinded_mlp_3b = gt_raw_mlp_3b + shift_gt
    del gt_raw_mlp_3b

    gt_raw_poly_3b, gx_poly_3b, boost_poly_3b = measure_gt_gx_boost(
        ra_3b,
        dec_3b,
        bin_3b,
        idx_3b,
        w3b["mb_poly2_cv"],
        src_cats,
        rg_3b,
        W_r_3b,
        tc_ng,
        nb,
    )
    gt_blinded_poly_3b = gt_raw_poly_3b + shift_gt
    del gt_raw_poly_3b

    np.savez_compressed(
        DATA_DIR / "unions_3x2pt_frostz_w4_3b_mlp_blinded.npz",
        xi_p=blinded_xip,
        xi_m=blinded_xim,
        gt=gt_blinded_mlp_3b,
        w=w_3b_all["mb_mlp_cv"],
        w_r_ridge=w_3b_all["r_ridge"],
        w_mb_ridge=w_3b_all["mb_ridge"],
        w_mb_poly2_cv=w_3b_all["mb_poly2_cv"],
        w_mb_mlp_cv=w_3b_all["mb_mlp_cv"],
        gx=gx_mlp_3b,
        boost=boost_mlp_3b,
        theta_arcmin=theta_meas,
        blind_id=stamp["BLIND_ID"],
    )
    (DATA_DIR / "unions_3x2pt_frostz_w4_3b_mlp_blinded.stamp.json").write_text(
        json.dumps(stamp, indent=2)
    )

    np.savez_compressed(
        DATA_DIR / "unions_3x2pt_frostz_w4_3b_poly2_blinded.npz",
        xi_p=blinded_xip,
        xi_m=blinded_xim,
        gt=gt_blinded_poly_3b,
        w=w_3b_all["mb_poly2_cv"],
        gx=gx_poly_3b,
        boost=boost_poly_3b,
        theta_arcmin=theta_meas,
        blind_id=stamp["BLIND_ID"],
    )
    (DATA_DIR / "unions_3x2pt_frostz_w4_3b_poly2_blinded.stamp.json").write_text(
        json.dumps(stamp, indent=2)
    )
    del rcat_3b, rr_3b, rg_3b, ran_ra_3b, ran_dec_3b
    gc.collect()

    # 8. Measure clean_5b (3,907 deg^2 uniform 5-band footprint): RR + RG + mb_ridge & mb_mlp_cv + blinded gamma_t
    ran_ra_5b, ran_dec_5b = make_uniform_randoms(pix_5b, 4_000_000, seed=20261214)
    rcat_5b = treecorr.Catalog(
        ra=ran_ra_5b, dec=ran_dec_5b, ra_units="deg", dec_units="deg"
    )
    W_r_5b = float(len(ran_ra_5b))
    log("Computing RR and RG on clean_5b (4M randoms)...", t0)
    rr_5b = treecorr.NNCorrelation(**tc_nn)
    rr_5b.process(rcat_5b)
    rg_5b = []
    for j in range(4):
        rg = treecorr.NGCorrelation(**tc_ng)
        rg.process(rcat_5b, src_cats[j])
        rg_5b.append(rg)

    w_5b_all = {}
    for mname in ("mb_ridge", "mb_mlp_cv"):
        w_m = measure_w_for_weights(
            ra_5b, dec_5b, bin_5b, idx_5b, w5b[mname], rcat_5b, rr_5b, tc_nn, nb
        )
        w_5b_all[mname] = w_m
        log(
            f"  [clean_5b {mname:11s}] w(100') = {[round(float(w_m[k, -3]), 5) for k in range(5)]}",
            t0,
        )

    gt_raw_mlp_5b, gx_mlp_5b, boost_mlp_5b = measure_gt_gx_boost(
        ra_5b,
        dec_5b,
        bin_5b,
        idx_5b,
        w5b["mb_mlp_cv"],
        src_cats,
        rg_5b,
        W_r_5b,
        tc_ng,
        nb,
    )
    gt_blinded_mlp_5b = gt_raw_mlp_5b + shift_gt
    del gt_raw_mlp_5b, shift_gt

    np.savez_compressed(
        DATA_DIR / "unions_3x2pt_frostz_w4_5b_mlp_blinded.npz",
        xi_p=blinded_xip,
        xi_m=blinded_xim,
        gt=gt_blinded_mlp_5b,
        w=w_5b_all["mb_mlp_cv"],
        w_mb_ridge=w_5b_all["mb_ridge"],
        w_mb_mlp_cv=w_5b_all["mb_mlp_cv"],
        gx=gx_mlp_5b,
        boost=boost_mlp_5b,
        theta_arcmin=theta_meas,
        blind_id=stamp["BLIND_ID"],
    )
    (DATA_DIR / "unions_3x2pt_frostz_w4_5b_mlp_blinded.stamp.json").write_text(
        json.dumps(stamp, indent=2)
    )

    meta = {
        "area_clean_3b_deg2": round(area_3b, 2),
        "area_clean_5b_deg2": round(area_5b, 2),
        "counts_clean_3b": counts_3b,
        "counts_clean_5b": counts_5b,
        "n_bar_arcmin2_3b": [round(x, 5) for x in nbar_3b],
        "n_bar_arcmin2_5b": [round(x, 5) for x in nbar_5b],
        "fit_summary_3b": fit_summary_3b,
        "fit_summary_5b": fit_summary_5b,
        "w_100arcmin_3b": {
            m: [round(float(w_3b_all[m][k, -3]), 5) for k in range(5)] for m in w_3b_all
        },
        "w_100arcmin_5b": {
            m: [round(float(w_5b_all[m][k, -3]), 5) for k in range(5)] for m in w_5b_all
        },
        "wall_time_s": round(time.time() - t0, 2),
    }
    (DATA_DIR / "wave4_wsys_measurement_meta.json").write_text(
        json.dumps(meta, indent=2)
    )
    log(
        "Completed Wave 4 Step 2 (w_sys + mock audit + blinded 3x2pt measurements)!", t0
    )


if __name__ == "__main__":
    main()
