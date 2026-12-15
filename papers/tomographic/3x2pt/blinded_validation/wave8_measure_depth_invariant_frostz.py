#!/usr/bin/env python3
"""River 2 Wave 2 — Real-Data Strictly-Blinded Measurement & Cosmology Evaluation
of Depth-Invariant frostz Lens Selections (with Delta Burst 5b tier2_recommended mask).

Measures w(theta) and strictly-blinded gamma_t(theta) (plus gamma_x, boost) on the real
clean_5b + tier2_recommended UNIONS frostz footprint for 4 depth-invariant candidates:
  1. bright_i21p5         : 17.5 < mref < 21.5, 5-bin (homogeneous bright-limit cut)
  2. depth_stratified_q70 : 17.5 < mref < 22.5, best 70% (sig_z, odds) in 10x3 (depth, seeing) strata, 5-bin
  3. depth_decorrelated_q70: 17.5 < mref < 22.5, best 70% of sig_z / sig_z_pred(SP), 5-bin
  4. opt_4bin_strat_q70   : 17.5 < mref < 22.5, 4-bin [0.20, 0.36, 0.52, 0.68, 0.85] + depth_stratified_q70

Then runs strictly-blinded MCMC fits (EFT 8/6, theta <= 100') and drop_L1..L5 internal
consistency against the Wave 6 baseline (`unions_3x2pt_frostz_w6_b5b_rec_blinded.npz`).

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file.
- Applies exact sealed Muir-style 3x2pt blind atomically in memory to every gamma_t vector.
- NEVER prints, logs, or writes unblinded shear spectra, gamma_t, or absolute (Omega_m, S_8).
- Uses $SLURM_TMPDIR for all temporary intermediates (zero /scratch usage).
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import h5py
import healpy as hp
import jax
import numpy as np
import treecorr
from astropy.io import fits
from scipy.stats import chi2 as chi2_dist

jax.config.update("jax_enable_x64", True)

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
TMP_DIR = Path(os.environ.get("SLURM_TMPDIR", "/tmp/r2w2_tmp"))
SHAPE_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

_wsys_spec = importlib.util.spec_from_file_location(
    "narcissus_wsys",
    "/project/6001537/cmurray/holiday_watershed/narcissus-river4/src/narcissus/wsys.py",
)
wsys = importlib.util.module_from_spec(_wsys_spec)
_wsys_spec.loader.exec_module(wsys)

from blinding import apply_blind_atomic, require_blind_stamp  # noqa: E402
from bright_star_mask import (  # noqa: E402
    BIT_TIER2_RECOMMENDED,
    apply_burst5b_healpix_mask,
    load_burst5b_healpix_bitmask,
)
from depth_invariant_selection import (  # noqa: E402
    FROSTZ_EDGES_4BIN,
    FROSTZ_EDGES_5BIN,
    compute_composite_depth_and_seeing,
    depth_selection_coupling_slope,
    extract_depth_design_matrix,
    select_depth_decorrelated_sigma_z,
    select_depth_stratified_quality,
)
from stage_p_blinded_chains import make_subset_mask  # noqa: E402
from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config  # noqa: E402
from wave3_verify_cov_and_chains import compute_physical_covariance, run_converged_blinded_fit  # noqa: E402
from wave4_wsys_and_measure import make_uniform_randoms  # noqa: E402
from wave5_frostz_closure import build_custom_scale_mask, load_frostz_nz_variant  # noqa: E402
from wave6_bstar_eval import fast_subset_fit  # noqa: E402

THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def _measure_w_nbins(
    ra: np.ndarray,
    dec: np.ndarray,
    b_arr: np.ndarray,
    i_arr: np.ndarray,
    w_mlp: np.ndarray,
    rc: treecorr.Catalog,
    rr: treecorr.NNCorrelation,
    tc_nn: dict,
    nb: int,
    n_bins: int,
) -> np.ndarray:
    w_out = np.zeros((n_bins, nb), dtype=np.float64)
    for k in range(n_bins):
        mk = b_arr == k
        wk = w_mlp[k, i_arr[mk]]
        dc = treecorr.Catalog(ra=ra[mk], dec=dec[mk], w=wk, ra_units="deg", dec_units="deg")
        dd = treecorr.NNCorrelation(**tc_nn)
        dr = treecorr.NNCorrelation(**tc_nn)
        dd.process(dc)
        dr.process(dc, rc)
        xi, _ = dd.calculateXi(rr=rr, dr=dr)
        w_out[k] = xi
    return w_out


def _measure_gt_nbins(
    ra: np.ndarray,
    dec: np.ndarray,
    b_arr: np.ndarray,
    i_arr: np.ndarray,
    w_mlp: np.ndarray,
    src_cats: list[treecorr.Catalog],
    rgs: list[treecorr.NGCorrelation],
    Wr: float,
    tc_ng: dict,
    nb: int,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gt = np.zeros((n_bins, 4, nb), dtype=np.float64)
    gx = np.zeros((n_bins, 4, nb), dtype=np.float64)
    boost = np.ones((n_bins, 4, nb), dtype=np.float64)
    for k in range(n_bins):
        mk = b_arr == k
        wk = w_mlp[k, i_arr[mk]]
        Wd = float(np.sum(wk))
        dc = treecorr.Catalog(ra=ra[mk], dec=dec[mk], w=wk, ra_units="deg", dec_units="deg")
        for j in range(4):
            dg = treecorr.NGCorrelation(**tc_ng)
            dg.process(dc, src_cats[j])
            gt[k, j] = dg.xi - rgs[j].xi
            gx[k, j] = dg.xi_im - rgs[j].xi_im
            boost[k, j] = (Wr / max(Wd, 1e-12)) * (dg.weight / np.maximum(rgs[j].weight, 1e-12))
    return gt, gx, boost


def _build_engine_for_variant(
    variant: str,
    nz_cal: dict,
    n_bar: list[float],
    cfg: dict,
    alpha_flux_5bin: list[float],
) -> ThreeByTwoEngine:
    """Create a ThreeByTwoEngine configured with the variant's spec-z calibrated n(z)."""
    eng = ThreeByTwoEngine.create("frostz", cfg)
    c = nz_cal[variant]
    n_bins = int(c["n_bins"])
    z_grid = np.asarray(c["nz_curves"]["1"]["z"], dtype=np.float64)
    nz_list, z_means, dz_sigs = [], [], []
    for k in range(n_bins):
        p = np.clip(np.asarray(c["nz_curves"][str(k + 1)]["nz_deep"], dtype=np.float64), 0.0, None)
        p /= max(float(np.trapezoid(p, z_grid)), 1e-12)
        nz_list.append(p)
        z_means.append(float(np.trapezoid(z_grid * p, z_grid)))
        dz_sigs.append(float(c["bins"][k]["sigma_dz_total"]))

    eng.z_l = z_grid
    eng.nz_l = np.stack(nz_list, axis=1)
    eng.lens_meta = dict(eng.lens_meta)
    eng.lens_meta["n_bins"] = n_bins
    eng.lens_meta["z_means"] = z_means
    eng.lens_meta["n_bar_arcmin2"] = list(n_bar)
    eng.lens_meta["dz_sigma"] = dz_sigs
    eng.lens_meta["b1_fid"] = [1.25 + 0.65 * zm for zm in z_means]
    # Interpolate flux-perturbed alpha_mag smoothly to the variant's bin z_means
    z_5 = np.array([0.27, 0.40, 0.53, 0.66, 0.78])
    eng.lens_meta["alpha_mag"] = [float(np.interp(zm, z_5, alpha_flux_5bin)) for zm in z_means]
    return eng


def _eval_w_gt_chi2(
    dv: dict[str, np.ndarray],
    pred: dict[str, np.ndarray],
    cov: np.ndarray,
    masks_86_100: dict[str, np.ndarray],
    theta: np.ndarray,
    n_bins: int,
) -> dict:
    """Compute per-probe w(theta <= 100'), w(theta > 100'), and gt chi2/dof."""
    n_cs = 2 * 10 * len(theta)
    n_gt = n_bins * 4 * len(theta)
    n_w = n_bins * len(theta)

    # w(theta <= 100') and w(theta > 100')
    w_res = (dv["w"] - pred["w"]).reshape(-1)
    C_w = cov[n_cs + n_gt :, n_cs + n_gt :]
    m_w_le = masks_86_100["w"].reshape(-1)
    # w(theta > 100') on all lens bins
    m_w_gt = np.broadcast_to((theta > 100.0)[None, :], (n_bins, len(theta))).reshape(-1)

    def _blk_chi2(res: np.ndarray, C: np.ndarray, m: np.ndarray) -> tuple[float, int, float]:
        idx = np.flatnonzero(m)
        if idx.size == 0:
            return 0.0, 0, 1.0
        Cm = 0.5 * (C[np.ix_(idx, idx)] + C[np.ix_(idx, idx)].T)
        L = np.linalg.cholesky(Cm + 1e-18 * np.eye(idx.size))
        z = np.linalg.solve(L, res[idx])
        c2 = float(z @ z)
        return round(c2 / idx.size, 3), int(idx.size), round(float(chi2_dist.sf(c2, idx.size)), 4)

    w_le_r, w_le_n, w_le_p = _blk_chi2(w_res, C_w, m_w_le)
    w_gt_r, w_gt_n, w_gt_p = _blk_chi2(w_res, C_w, m_w_gt)

    gt_res = (dv["gt"] - pred["gt"]).reshape(-1)
    C_gt = cov[n_cs : n_cs + n_gt, n_cs : n_cs + n_gt]
    m_gt = masks_86_100["gt"].reshape(-1)
    gt_r, gt_n, gt_p = _blk_chi2(gt_res, C_gt, m_gt)
    return {
        "w_le100_rchi2": w_le_r, "w_le100_n": w_le_n, "w_le100_pte": w_le_p,
        "w_gt100_rchi2": w_gt_r, "w_gt100_n": w_gt_n, "w_gt100_pte": w_gt_p,
        "gt_rchi2": gt_r, "gt_n": gt_n, "gt_pte": gt_p,
    }


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    tb = cfg["survey"]["theta_binning"]
    nb = int(tb["nbins"])
    fid = cfg["fiducial_cosmology"]
    area_cs = float(cfg["survey"]["area_tomo_deg2"])

    # 1. Verify Hard Blinding Wall stamps & load blinded cosmic shear
    lsx_stamp = json.loads((DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text())
    base_stamp = json.loads((DATA_DIR / "unions_3x2pt_frostz_w6_b5b_rec_blinded.stamp.json").read_text())
    require_blind_stamp(lsx_stamp)
    require_blind_stamp(base_stamp)

    dl = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    blinded_xip = np.asarray(dl["xi_p"], dtype=np.float64)
    blinded_xim = np.asarray(dl["xi_m"], dtype=np.float64)
    theta_meas = np.asarray(dl["theta_arcmin"], dtype=np.float64)

    nz_cal = json.loads((DATA_DIR / "wave8_frostz_selection_nz.json").read_text())
    alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    alpha_flux = [float(b["alpha_mag_flux"]) for b in alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]

    # 2. Load clean_5b multi-band SP map & Delta Burst 5b NSIDE=4096 bitmask
    with h5py.File(HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5", "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp_mat = hf["features"][:].astype(np.float64)
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]

    pix_5b = fp_pix[clean_5b]
    sp_5b = all_sp_mat[clean_5b]
    n_5b = len(pix_5b)
    area_5b = float(n_5b * hp.nside2pixarea(1024, degrees=True))
    X_5b, _, _ = wsys.standardize_features(sp_5b)
    fold_5b = wsys.assign_spatial_folds(pix_5b, nside_in=1024, nside_patch=8, n_folds=5, seed=20261214)
    f5b_col = sp_5b[:, feat_names.index("f_5b")]
    depth_5b, seeing_5b = compute_composite_depth_and_seeing(sp_5b, feat_names)
    sp_des_5b = extract_depth_design_matrix(sp_5b, feat_names)

    nside_b5, b5_pix, b5_bits = load_burst5b_healpix_bitmask()

    # 3. Load extracted frostz rows from $SLURM_TMPDIR & map RA/Dec (NO shear columns!)
    prep = np.load(TMP_DIR / "frostz_w8_rows.npz")
    fr_rows = prep["rows"]
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        ra_full = np.asarray(d["RA"], dtype=np.float32)
        dec_full = np.asarray(d["Dec"], dtype=np.float32)
        fr_ra = ra_full[fr_rows]
        fr_dec = dec_full[fr_rows]
        del ra_full, dec_full
    gc.collect()

    fr_pix = hp.ang2pix(1024, fr_ra.astype(np.float64), fr_dec.astype(np.float64), lonlat=True)
    idx_5b_raw = np.searchsorted(pix_5b, fr_pix)
    in_5b = (idx_5b_raw < n_5b) & (pix_5b[np.minimum(idx_5b_raw, n_5b - 1)] == fr_pix)
    ra_5b = fr_ra[in_5b]
    dec_5b = fr_dec[in_5b]
    idx_5b = idx_5b_raw[in_5b].astype(np.int32)
    z50_5b = prep["z50"][in_5b].astype(np.float64)
    sig_5b = prep["sig_rel"][in_5b].astype(np.float64)
    odds_5b = prep["odds"][in_5b].astype(np.float64)
    mref_5b = prep["mref"][in_5b].astype(np.float64)
    del fr_ra, fr_dec, fr_pix, idx_5b_raw, in_5b, prep
    gc.collect()

    # Apply Delta Burst 5b tier2_recommended bright-star mask to lenses & randoms
    keep_l_rec = apply_burst5b_healpix_mask(ra_5b, dec_5b, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    ra_l = ra_5b[keep_l_rec]
    dec_l = dec_5b[keep_l_rec]
    idx_l = idx_5b[keep_l_rec]
    z50_l = z50_5b[keep_l_rec]
    sig_l = sig_5b[keep_l_rec]
    odds_l = odds_5b[keep_l_rec]
    mref_l = mref_5b[keep_l_rec]
    del ra_5b, dec_5b, idx_5b, z50_5b, sig_5b, odds_5b, mref_5b, keep_l_rec
    gc.collect()

    ran_ra, ran_dec = make_uniform_randoms(pix_5b, 4_000_000, seed=20261216)
    keep_r_rec = apply_burst5b_healpix_mask(ran_ra, ran_dec, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    ran_ra = ran_ra[keep_r_rec]
    ran_dec = ran_dec[keep_r_rec]
    area_eff = float(area_5b * float(keep_r_rec.mean()))
    Wr = float(len(ran_ra))
    del keep_r_rec
    log(f"Prepared {len(ra_l):,} real clean_5b+tier2_recommended frostz lenses (area_eff={area_eff:.2f} deg^2).", t0)

    # Measure real-data depth-selection coupling slope for raw_deepopt vs our depth-invariant candidates!
    depth_l = depth_5b[idx_l]
    seeing_l = seeing_5b[idx_l]
    sp_des_l = sp_des_5b[idx_l]
    base_all = np.ones(len(ra_l), dtype=bool)

    mask_raw_deepopt = (sig_l <= 0.035) & (odds_l >= 0.70)
    mask_bright_2d = np.column_stack([(mref_l <= 21.5) & (z50_l >= FROSTZ_EDGES_5BIN[b]) & (z50_l < FROSTZ_EDGES_5BIN[b + 1]) for b in range(5)])
    mask_strat_2d = select_depth_stratified_quality(
        z50_l, sig_l, odds_l, depth_l, seeing_l, FROSTZ_EDGES_5BIN,
        keep_frac=0.70, n_depth_bins=10, n_seeing_bins=3,
    )
    mask_decorr_2d, _ = select_depth_decorrelated_sigma_z(
        z50_l, sig_l, sp_des_l, FROSTZ_EDGES_5BIN, keep_frac=0.70, l2=10.0,
    )
    mask_4bin_2d = select_depth_stratified_quality(
        z50_l, sig_l, odds_l, depth_l, seeing_l, FROSTZ_EDGES_4BIN,
        keep_frac=0.70, n_depth_bins=10, n_seeing_bins=3,
    )

    real_depth_coupling = {
        "raw_deepopt": depth_selection_coupling_slope(mask_raw_deepopt, base_all, depth_l),
        "bright_i21p5": depth_selection_coupling_slope(np.any(mask_bright_2d, axis=1), base_all, depth_l),
        "depth_stratified_q70": depth_selection_coupling_slope(np.any(mask_strat_2d, axis=1), base_all, depth_l),
        "depth_decorrelated_q70": depth_selection_coupling_slope(np.any(mask_decorr_2d, axis=1), base_all, depth_l),
        "opt_4bin_strat_q70": depth_selection_coupling_slope(np.any(mask_4bin_2d, axis=1), base_all, depth_l),
    }
    for k, v in real_depth_coupling.items():
        log(f"  [Real depth coupling {k:22s}] slope/sig_depth={v['slope_per_sigma_depth']:+.5f}, max-min={v['max_min_frac_diff']:.4f}, mean_frac={v['mean_frac']:.4f}", t0)
    del depth_l, seeing_l, sp_des_l, mask_raw_deepopt, sig_l, odds_l, mref_l, z50_l
    gc.collect()

    # 4. Load tomographic sources & build TreeCorr randoms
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
        wsum = max(float(wk.sum()), 1e-12)
        c1 = float(np.sum(wk * e1_s[mk], dtype=np.float64) / wsum)
        c2 = float(np.sum(wk * e2_s[mk], dtype=np.float64) / wsum)
        src_cats.append(treecorr.Catalog(ra=ra_s[mk], dec=dec_s[mk], g1=(e1_s[mk] - c1).astype(np.float64), g2=(e2_s[mk] - c2).astype(np.float64), w=wk, ra_units="deg", dec_units="deg"))
    del ra_s, dec_s, e1_s, e2_s, w_s, tbin
    gc.collect()

    tc_nn = dict(min_sep=tb["min_arcmin"], max_sep=tb["max_arcmin"], nbins=nb, sep_units="arcmin", bin_slop=0.15, num_threads=THREADS)
    tc_ng = dict(min_sep=tb["min_arcmin"], max_sep=tb["max_arcmin"], nbins=nb, sep_units="arcmin", bin_slop=0.25, num_threads=THREADS)

    rc = treecorr.Catalog(ra=ran_ra, dec=ran_dec, ra_units="deg", dec_units="deg")
    rr = treecorr.NNCorrelation(**tc_nn)
    rr.process(rc)
    rgs = []
    for j in range(4):
        rg = treecorr.NGCorrelation(**tc_ng)
        rg.process(rc, src_cats[j])
        rgs.append(rg)
    log("Computed TreeCorr RR and RG random pair counts.", t0)

    # 5. Measure w(theta) and strictly-blinded gamma_t(theta) for each candidate
    variants_spec = [
        ("bright_i21p5", mask_bright_2d),
        ("depth_stratified_q70", mask_strat_2d),
        ("depth_decorrelated_q70", mask_decorr_2d),
        ("opt_4bin_strat_q70", mask_4bin_2d),
    ]
    measured_dvs = {}
    engines = {}
    covs = {}
    meta_variants = {}

    for vname, m2d in variants_spec:
        n_bins = m2d.shape[1]
        m_any = np.any(m2d, axis=1)
        b_arr = np.argmax(m2d[m_any], axis=1).astype(np.int8)
        ra_v = ra_l[m_any]
        dec_v = dec_l[m_any]
        idx_v = idx_l[m_any]

        # Fit spatial-CV mb_mlp_cv w_sys weights per bin
        w_mlp = np.ones((n_bins, n_5b), dtype=np.float64)
        wsys_diag = []
        for k in range(n_bins):
            cnt_k = np.bincount(idx_v[b_arr == k], minlength=n_5b).astype(np.float64)
            res = wsys.fit_mlp_sysnet_wsys(
                cnt_k, X_5b, fold_5b, completeness=f5b_col,
                hidden_dims=(32, 16), l2=2e-4, lr=5e-3, n_epochs=25, batch_size=65536, n_ensemble=2, seed=9700 + k,
            )
            w_mlp[k] = res["weights"]
            wsys_diag.append({"bin": k + 1, "r2_oof": round(float(res["r2_oof"]), 5), "w_std": round(float(res["w_std"]), 4)})

        n_lens_per_bin = [int(np.sum(b_arr == k)) for k in range(n_bins)]
        n_bar = [float(n_k / (area_eff * 3600.0)) for n_k in n_lens_per_bin]
        eng_v = _build_engine_for_variant(vname, nz_cal, n_bar, cfg, alpha_flux)
        masks_v_eft = build_scale_cut_mask(eng_v.theta_arcmin, eng_v.lens_meta["z_means"], cfg, "eft_1loop")

        # Compute exact sealed blind shift for this variant's lens geometry (never printed!)
        zeros_v = {
            "xi_p": np.zeros_like(blinded_xip),
            "xi_m": np.zeros_like(blinded_xim),
            "gt": np.zeros((n_bins, 4, nb), dtype=np.float64),
            "w": np.zeros((n_bins, nb), dtype=np.float64),
        }
        shift_v, blind_stamp = apply_blind_atomic(zeros_v, eng_v, masks_v_eft)
        shift_gt_v = np.asarray(shift_v["gt"], dtype=np.float64)
        del shift_v, zeros_v

        w_arr = _measure_w_nbins(ra_v, dec_v, b_arr, idx_v, w_mlp, rc, rr, tc_nn, nb, n_bins)
        gt_raw, gx_arr, boost_arr = _measure_gt_nbins(ra_v, dec_v, b_arr, idx_v, w_mlp, src_cats, rgs, Wr, tc_ng, nb, n_bins)
        gt_bl = gt_raw + shift_gt_v
        del gt_raw

        out_stem = f"unions_3x2pt_frostz_w8_{vname}_blinded"
        np.savez_compressed(
            DATA_DIR / f"{out_stem}.npz",
            xi_p=blinded_xip, xi_m=blinded_xim, gt=gt_bl, w=w_arr,
            gx=gx_arr, boost=boost_arr, theta_arcmin=theta_meas,
            blind_id=blind_stamp["BLIND_ID"],
        )
        (DATA_DIR / f"{out_stem}.stamp.json").write_text(json.dumps(blind_stamp, indent=2))
        measured_dvs[vname] = {"xi_p": blinded_xip, "xi_m": blinded_xim, "gt": gt_bl, "w": w_arr}
        engines[vname] = eng_v
        covs[vname] = compute_physical_covariance(
            eng_v, fid["omega_m"], fid["S_8"],
            np.asarray(eng_v.lens_meta["b1_fid"], dtype=np.float64),
            area_cs_deg2=area_cs, area_lens_deg2=area_eff, area_overlap_deg2=area_eff,
            n_lens_arcmin2_override=n_bar, include_ssc=True, include_cng=True,
        )["cov_total"]
        meta_variants[vname] = {
            "n_bins": n_bins,
            "area_eff_deg2": round(area_eff, 2),
            "n_lens_total": int(sum(n_lens_per_bin)),
            "n_lens_per_bin": n_lens_per_bin,
            "n_bar_arcmin2": [round(x, 5) for x in n_bar],
            "n_bar_total_arcmin2": round(float(sum(n_bar)), 4),
            "wsys_diag": wsys_diag,
        }
        log(f"  Measured & saved {out_stem}.npz (N_lens={sum(n_lens_per_bin):,}, n_bar={sum(n_bar):.3f} arcmin^-2)", t0)

    del src_cats, rc, rr, rgs, ra_l, dec_l, idx_l
    gc.collect()

    # 6. Run strictly-blinded EFT 8/6 (theta <= 100') cosmology fits & drop_L1..L_N
    #    anchored to the Wave 6 baseline (`unions_3x2pt_frostz_w6_b5b_rec_blinded.npz`)!
    log("=== Running strictly-blinded cosmology & LOO evaluation vs Wave 6 baseline ===", t0)
    rng = np.random.default_rng(20261235)
    df_base = np.load(DATA_DIR / "unions_3x2pt_frostz_w6_b5b_rec_blinded.npz")
    dv_base = {k: np.asarray(df_base[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    w6_meta = json.loads((DATA_DIR / "wave6_bstar_splits_meta.json").read_text())
    _, nz_deep, dz_tot_sigs, _ = load_frostz_nz_variant("som_deep")
    n_base = list(w6_meta["variants"]["b5b_rec"]["n_bar_arcmin2"])
    eng_base = ThreeByTwoEngine.create("frostz", cfg)
    eng_base.nz_l = nz_deep
    eng_base.lens_meta["alpha_mag"] = list(alpha_flux)
    eng_base.lens_meta["dz_sigma"] = list(dz_tot_sigs)
    cov_base = compute_physical_covariance(
        eng_base, fid["omega_m"], fid["S_8"],
        np.asarray(eng_base.lens_meta["b1_fid"], dtype=np.float64),
        area_cs_deg2=area_cs, area_lens_deg2=area_eff, area_overlap_deg2=area_eff,
        n_lens_arcmin2_override=n_base, include_ssc=True, include_cng=True,
    )["cov_total"]
    masks_base = build_custom_scale_mask(eng_base.theta_arcmin, eng_base.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    r_base = run_converged_blinded_fit(eng_base, dv_base, masks_base, cov_base, cfg, rng, variant="fiducial", max_gn=3, n_steps=16000)
    ref_om, ref_s8 = float(r_base["mean"][0]), float(r_base["mean"][1])
    base_sig_om, base_sig_s8 = float(r_base["std"][0]), float(r_base["std"][1])

    def _eval_pred_center(eng: ThreeByTwoEngine, center: dict) -> dict[str, np.ndarray]:
        n_l = eng.lens_meta["n_bins"]
        d = eng.predict_real_space(
            omega_m=center["omega_m"], S_8=center["S_8"], A_IA=center.get("A_IA", 0.0),
            log10_T_AGN=center.get("log10_T_AGN", float(cfg["fiducial_cosmology"]["log10_T_AGN"])),
            b1=np.array([center[f"b1_{k}"] for k in range(n_l)]),
            b2=np.array([center[f"b2_{k}"] for k in range(n_l)]),
            m_s=np.array([center[f"m_{i}"] for i in range(4)]),
            dz_s=np.array([center[f"dz_s_{i}"] for i in range(4)]),
            dz_l=np.array([center[f"dz_l_{k}"] for k in range(n_l)]),
        )
        return {k: np.asarray(v, dtype=np.float64) for k, v in d.items()}

    base_probes = _eval_w_gt_chi2(dv_base, _eval_pred_center(eng_base, r_base["center"]), cov_base, masks_base, theta_meas, 5)
    eval_results = {
        "baseline_5b_rec": {
            "n_bins": 5,
            "n_bar_total_arcmin2": round(float(sum(n_base)), 4),
            "rchi2": round(float(r_base["chi2_map"] / max(r_base["dof_eff"], 1.0)), 3),
            "pte": round(float(r_base["pte_analytic"]), 4),
            "sigma_S8": round(base_sig_s8, 4),
            "sigma_Om": round(base_sig_om, 4),
            "dS8_vs_baseline": 0.0,
            "dOm_vs_baseline": 0.0,
            "b1_fit": [round(float(r_base["center"][f"b1_{k}"]), 3) for k in range(5)],
            "rhat_max": round(float(r_base["rhat_max"]), 4),
            **base_probes,
        }
    }

    for vname, _ in variants_spec:
        eng_v = engines[vname]
        dv_v = measured_dvs[vname]
        cov_v = covs[vname]
        n_b = eng_v.lens_meta["n_bins"]
        masks_v = build_custom_scale_mask(eng_v.theta_arcmin, eng_v.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
        rv = run_converged_blinded_fit(eng_v, dv_v, masks_v, cov_v, cfg, rng, variant="fiducial", max_gn=3, n_steps=16000)
        if float(rv["rhat_max"]) >= 1.0095:
            rv = run_converged_blinded_fit(eng_v, dv_v, masks_v, cov_v, cfg, rng, variant="fiducial", max_gn=1, n_steps=40000, init_center=rv["center"])
        v_om, v_s8 = float(rv["mean"][0]), float(rv["mean"][1])
        probes_v = _eval_w_gt_chi2(dv_v, _eval_pred_center(eng_v, rv["center"]), cov_v, masks_v, theta_meas, n_b)

        # drop_L1..L_N internal consistency
        loo_v = {}
        for k in range(1, n_b + 1):
            mk = make_subset_mask(masks_v, f"drop_L{k}", eng_v.theta_arcmin)
            rk = fast_subset_fit(eng_v, dv_v, mk, cov_v, cfg, rng, init_center=rv["center"])
            sd_om = float(np.sqrt(max(abs(float(rk["P_cov"][0, 0] - rv["P_cov"][0, 0])), 1e-8)))
            sd_s8 = float(np.sqrt(max(abs(float(rk["P_cov"][1, 1] - rv["P_cov"][1, 1])), 1e-8)))
            loo_v[f"drop_L{k}"] = {
                "dS8_sigma_diff": round(float((rk["mean"][1] - v_s8) / sd_s8), 3),
                "dOm_sigma_diff": round(float((rk["mean"][0] - v_om) / sd_om), 3),
                "rchi2": round(float(rk.get("rchi2", rk["chi2_map"] / max(rk["dof_eff"], 1.0))), 3),
                "rhat_max": round(float(rk["rhat_max"]), 4),
            }

        eval_results[vname] = {
            **meta_variants[vname],
            "rchi2": round(float(rv["chi2_map"] / max(rv["dof_eff"], 1.0)), 3),
            "pte": round(float(rv["pte_analytic"]), 4),
            "sigma_S8": round(float(rv["std"][1]), 4),
            "sigma_Om": round(float(rv["std"][0]), 4),
            "dS8_vs_baseline": round(v_s8 - ref_s8, 5),
            "dOm_vs_baseline": round(v_om - ref_om, 5),
            "dS8_over_base_sigma": round((v_s8 - ref_s8) / max(base_sig_s8, 1e-6), 3),
            "dOm_over_base_sigma": round((v_om - ref_om) / max(base_sig_om, 1e-6), 3),
            "b1_fit": [round(float(rv["center"][f"b1_{k}"]), 3) for k in range(n_b)],
            "rhat_max": round(float(rv["rhat_max"]), 4),
            **probes_v,
            "tomographic_loo": loo_v,
        }
        max_loo_s8 = max(abs(x["dS8_sigma_diff"]) for x in loo_v.values())
        max_loo_om = max(abs(x["dOm_sigma_diff"]) for x in loo_v.values())
        log(
            f"  [{vname:22s}] rchi2={eval_results[vname]['rchi2']:.3f} | "
            f"w(<=100/>100)={probes_v['w_le100_rchi2']:.2f}/{probes_v['w_gt100_rchi2']:.2f} | "
            f"gt={probes_v['gt_rchi2']:.2f} | sig(S8)={rv['std'][1]:.4f} sig(Om)={rv['std'][0]:.4f} | "
            f"dS8={v_s8 - ref_s8:+.4f} dOm={v_om - ref_om:+.4f} | max|LOO|={max_loo_s8:.2f}/{max_loo_om:.2f}s | rhat={rv['rhat_max']:.4f}",
            t0,
        )

    out = {
        "blind_id": base_stamp["BLIND_ID"],
        "blind_sha256": base_stamp["BLIND_SHA256"],
        "real_depth_coupling": real_depth_coupling,
        "variants": eval_results,
        "wall_time_s": round(time.time() - t0, 1),
    }
    out_path = DATA_DIR / "wave8_real_frostz_depth_invariant.json"
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved {out_path} in {time.time() - t0:.1f}s.", t0)


if __name__ == "__main__":
    main()
