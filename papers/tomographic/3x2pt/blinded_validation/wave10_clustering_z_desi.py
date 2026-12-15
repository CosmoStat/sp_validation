#!/usr/bin/env python3
"""River 2 Wave 3: Independent Spectroscopic Clustering-Redshift (w_ur) Cross-Check
against DESI DR1 LSScats-v1.5 (BGS_BRIGHT + LRG + ELG_LOPnotqso, NGC+SGC) for
real UNIONS clean_5b+tier2_recommended depth_stratified_q70 5-bin and 4-bin lenses.

Measures physical-scale integrated angular cross-correlations W_ur(z_s) over
R_p in [1.0, 5.0] Mpc/h (primary) and [0.5, 3.0] Mpc/h (scale-stability check),
with 1/theta weighting, Landy-Szalay estimator using official DESI DR1 clustering
randoms + UNIONS randoms, reference-bias correction b_r(z_s) ~ sqrt(W_rr(z_s)),
and 24-patch spatial jackknife uncertainties.

Strictly for 3x2pt lens science (zero shear columns touched).
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

BV_DIR = Path(__file__).resolve().parent
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from depth_invariant_selection import (  # noqa: E402
    FROSTZ_EDGES_4BIN,
    FROSTZ_EDGES_5BIN,
    compute_composite_depth_and_seeing,
    select_depth_stratified_quality,
)

HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
R4_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
DESI_LSS_DIR = Path("/project/6001537/cdaley/desi-dr1/LSScats-v1.5")
SHAPE_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def comoving_distance_hmpc(z: np.ndarray | float, omega_m: float = 0.315) -> np.ndarray:
    """Flat LCDM comoving distance chi(z) in Mpc/h (c/H0 = 2997.92458 Mpc/h)."""
    z_arr = np.atleast_1d(np.asarray(z, dtype=np.float64))
    out = np.empty_like(z_arr)
    for i, zi in enumerate(z_arr):
        if zi <= 0.0:
            out[i] = 0.0
            continue
        zg = np.linspace(0.0, float(zi), 256)
        ez = np.sqrt(omega_m * (1.0 + zg) ** 3 + (1.0 - omega_m))
        out[i] = 2997.92458 * float(np.trapezoid(1.0 / ez, zg))
    return out


def integrate_w_theta(
    theta_arcmin: np.ndarray,
    w: np.ndarray,
    cov_w: np.ndarray,
    theta_min: float,
    theta_max: float,
) -> tuple[float, float]:
    """Compute 1/theta-weighted integral W = sum(w_i / theta_i) / sum(1 / theta_i)
    and its propagated error sqrt(u^T C u) over [theta_min, theta_max].
    """
    m = (theta_arcmin >= theta_min) & (theta_arcmin <= theta_max) & np.isfinite(w)
    if not np.any(m):
        return 0.0, 1e9
    th = theta_arcmin[m]
    u = (1.0 / th) / np.sum(1.0 / th)
    val = float(u @ w[m])
    sub_cov = cov_w[np.ix_(m, m)]
    var = float(u @ sub_cov @ u)
    err = float(np.sqrt(max(var, 1e-18)))
    return val, err


def fit_clustering_z_template(
    z_s: np.ndarray,
    y_wz: np.ndarray,
    y_err: np.ndarray,
    z_grid: np.ndarray,
    nz_template: np.ndarray,
    *,
    z_window: tuple[float, float] | None = None,
    alpha_prior_sigma: float = 1.5,
) -> dict:
    """Fit clustering-z estimator y_wz(z_s) = W_ur(z_s)/sqrt(W_rr(z_s)) against a
    shifted+stretched template:
        model(z) = A * ((1+z)/(1+z_piv))^alpha_u * nz_template(z_piv + (z - z_piv - dz)/s)
    with Gaussian prior alpha_u ~ N(0, alpha_prior_sigma^2).

    Also computes direct positive-peak clustering-z mean & width inside z_window.
    """
    z_s = np.asarray(z_s, dtype=np.float64)
    y_wz = np.asarray(y_wz, dtype=np.float64)
    y_err = np.asarray(y_err, dtype=np.float64)
    z_grid = np.asarray(z_grid, dtype=np.float64)
    nz_t = np.clip(np.asarray(nz_template, dtype=np.float64), 0.0, None)
    nz_t /= max(float(np.trapezoid(nz_t, z_grid)), 1e-30)
    z_piv = float(np.trapezoid(z_grid * nz_t, z_grid))
    z_std_t = float(np.sqrt(max(float(np.trapezoid(((z_grid - z_piv) ** 2) * nz_t, z_grid)), 1e-12)))

    m = np.isfinite(y_wz) & np.isfinite(y_err) & (y_err > 0) & (y_err < 1e6)
    if z_window is not None:
        m = m & (z_s >= z_window[0]) & (z_s <= z_window[1])
    zs_m = z_s[m]
    ym = y_wz[m]
    em = y_err[m]
    iv = 1.0 / (em**2)

    # Direct positive-weight moments inside window
    ypos = np.clip(ym, 0.0, None)
    ysum = float(np.sum(ypos))
    if ysum > 1e-12:
        zm_dir = float(np.sum(zs_m * ypos) / ysum)
        zs_dir = float(np.sqrt(max(float(np.sum(((zs_m - zm_dir) ** 2) * ypos) / ysum), 0.0)))
        # Propagated error on direct mean
        dz_dy = (zs_m - zm_dir) / ysum
        zm_dir_err = float(np.sqrt(np.sum((dz_dy * em) ** 2)))
    else:
        zm_dir, zs_dir, zm_dir_err = z_piv, z_std_t, 0.05

    if zs_m.size < 4:
        return {
            "n_slices": int(zs_m.size),
            "z_mean_template": round(z_piv, 5),
            "z_std_template": round(z_std_t, 5),
            "z_mean_wz_direct": round(zm_dir, 5),
            "z_mean_wz_direct_err": round(zm_dir_err, 5),
            "z_std_wz_direct": round(zs_dir, 5),
            "dz_wz": 0.0,
            "dz_wz_err": 0.05,
            "stretch_wz": 1.0,
            "stretch_wz_err": 0.2,
            "alpha_u": 0.0,
            "chi2": 0.0,
            "dof": 0,
        }

    def _eval_model(dz: float, stretch: float, alpha_u: float) -> tuple[np.ndarray, float]:
        zq = z_piv + (zs_m - z_piv - dz) / max(stretch, 0.25)
        f_raw = np.interp(zq, z_grid, nz_t, left=0.0, right=0.0) * (((1.0 + zs_m) / (1.0 + z_piv)) ** alpha_u)
        den = float(np.sum(iv * f_raw * f_raw))
        if den <= 1e-30:
            return np.zeros_like(zs_m), 0.0
        amp = max(float(np.sum(iv * ym * f_raw)) / den, 0.0)
        return amp * f_raw, amp

    # 1) Shift-only fit (stretch = 1.0 fixed, profiling amplitude A and bias evolution alpha_u)
    def _obj_shift(p: np.ndarray) -> float:
        dz, au = float(p[0]), float(p[1])
        mod, _ = _eval_model(dz, 1.0, au)
        c2 = float(np.sum(iv * (ym - mod) ** 2))
        return c2 + (au / alpha_prior_sigma) ** 2

    best_s = None
    for dz0 in (-0.04, -0.02, 0.0, 0.02, 0.04):
        res = minimize(_obj_shift, x0=np.array([dz0, 0.0]), bounds=[(-0.15, 0.15), (-4.0, 4.0)], method="L-BFGS-B")
        if best_s is None or res.fun < best_s.fun:
            best_s = res
    dz_opt, au_opt = float(best_s.x[0]), float(best_s.x[1])
    mod_opt, amp_opt = _eval_model(dz_opt, 1.0, au_opt)
    chi2_shift = float(np.sum(iv * (ym - mod_opt) ** 2))

    # Numerical Hessian for (dz, alpha_u) uncertainty
    eps_dz, eps_au = 2e-3, 5e-2
    H2 = np.zeros((2, 2), dtype=np.float64)
    f00 = _obj_shift(np.array([dz_opt, au_opt]))
    H2[0, 0] = (_obj_shift(np.array([dz_opt + eps_dz, au_opt])) - 2.0 * f00 + _obj_shift(np.array([dz_opt - eps_dz, au_opt]))) / (eps_dz**2)
    H2[1, 1] = (_obj_shift(np.array([dz_opt, au_opt + eps_au])) - 2.0 * f00 + _obj_shift(np.array([dz_opt, au_opt - eps_au]))) / (eps_au**2)
    H2[0, 1] = H2[1, 0] = (
        _obj_shift(np.array([dz_opt + eps_dz, au_opt + eps_au]))
        - _obj_shift(np.array([dz_opt + eps_dz, au_opt - eps_au]))
        - _obj_shift(np.array([dz_opt - eps_dz, au_opt + eps_au]))
        + _obj_shift(np.array([dz_opt - eps_dz, au_opt - eps_au]))
    ) / (4.0 * eps_dz * eps_au)
    try:
        cov2 = np.linalg.inv(0.5 * H2 + 1e-8 * np.eye(2))
        dz_err = float(np.sqrt(max(cov2[0, 0], 1e-8)))
    except np.linalg.LinAlgError:
        dz_err = float(1.0 / np.sqrt(max(0.5 * H2[0, 0], 1e-4)))

    # 2) Shift + stretch fit
    def _obj_ss(p: np.ndarray) -> float:
        dz, st, au = float(p[0]), float(p[1]), float(p[2])
        mod, _ = _eval_model(dz, st, au)
        return float(np.sum(iv * (ym - mod) ** 2)) + (au / alpha_prior_sigma) ** 2

    res_ss = minimize(
        _obj_ss,
        x0=np.array([dz_opt, 1.0, au_opt]),
        bounds=[(-0.15, 0.15), (0.50, 1.80), (-4.0, 4.0)],
        method="L-BFGS-B",
    )
    dz_ss, st_opt, au_ss = float(res_ss.x[0]), float(res_ss.x[1]), float(res_ss.x[2])
    eps_st = 1e-2
    f_ss = _obj_ss(res_ss.x)
    d2_st = (_obj_ss(np.array([dz_ss, st_opt + eps_st, au_ss])) - 2.0 * f_ss + _obj_ss(np.array([dz_ss, st_opt - eps_st, au_ss]))) / (eps_st**2)
    st_err = float(1.0 / np.sqrt(max(0.5 * d2_st, 1e-4)))

    return {
        "n_slices": int(zs_m.size),
        "z_mean_template": round(z_piv, 5),
        "z_std_template": round(z_std_t, 5),
        "z_mean_wz_direct": round(zm_dir, 5),
        "z_mean_wz_direct_err": round(zm_dir_err, 5),
        "z_std_wz_direct": round(zs_dir, 5),
        "dz_wz": round(dz_opt, 5),
        "dz_wz_err": round(dz_err, 5),
        "dz_wz_sigma": round(dz_opt / max(dz_err, 1e-6), 2),
        "stretch_wz": round(st_opt, 4),
        "stretch_wz_err": round(st_err, 4),
        "alpha_u": round(au_opt, 3),
        "amp": round(amp_opt, 5),
        "chi2_shift": round(chi2_shift, 2),
        "dof_shift": int(max(zs_m.size - 3, 1)),
    }


def _load_desi_tracer(
    tracer: str,
    z_min: float,
    z_max: float,
    pix_5b: np.ndarray,
    nside_b5: int,
    b5_pix: np.ndarray,
    b5_bits: np.ndarray,
    max_ran_factor: float = 8.0,
    seed: int = 20261215,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load DESI DR1 LSScats-v1.5 NGC+SGC data & randoms restricted to UNIONS clean_5b+tier2_recommended."""
    import healpy as hp
    from astropy.io import fits
    from bright_star_mask import BIT_TIER2_RECOMMENDED, apply_burst5b_healpix_mask

    n_5b = len(pix_5b)

    def _read_files(suffix: str) -> dict[str, np.ndarray]:
        ra_l, dec_l, z_l, w_l = [], [], [], []
        for cap in ("NGC", "SGC"):
            fp = DESI_LSS_DIR / f"{tracer}_{cap}{suffix}"
            if not fp.exists():
                continue
            with fits.open(fp, memmap=True) as hdul:
                d = hdul[1].data
                z = np.asarray(d["Z"], dtype=np.float32)
                mz = (z >= z_min) & (z < z_max) & np.isfinite(z)
                if not np.any(mz):
                    continue
                ra = np.asarray(d["RA"][mz], dtype=np.float64)
                dec = np.asarray(d["DEC"][mz], dtype=np.float64)
                z = z[mz].astype(np.float64)
                w = np.asarray(d["WEIGHT"][mz], dtype=np.float64)

            pix = hp.ang2pix(1024, ra, dec, lonlat=True)
            i5 = np.searchsorted(pix_5b, pix)
            in5 = (i5 < n_5b) & (pix_5b[np.minimum(i5, n_5b - 1)] == pix)
            if not np.any(in5):
                continue
            ra, dec, z, w = ra[in5], dec[in5], z[in5], w[in5]
            krec = apply_burst5b_healpix_mask(ra, dec, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
            if not np.any(krec):
                continue
            ra_l.append(ra[krec])
            dec_l.append(dec[krec])
            z_l.append(z[krec])
            w_l.append(w[krec])
        if not ra_l:
            return {"ra": np.array([]), "dec": np.array([]), "z": np.array([]), "w": np.array([])}
        return {
            "ra": np.concatenate(ra_l),
            "dec": np.concatenate(dec_l),
            "z": np.concatenate(z_l),
            "w": np.concatenate(w_l),
        }

    dat = _read_files("_clustering.dat.fits")
    ran = _read_files("_0_clustering.ran.fits")
    # Cap randoms at max_ran_factor * N_dat for fast TreeCorr while keeping shot noise negligible
    rng = np.random.default_rng(seed)
    n_cap = int(max(len(dat["ra"]) * max_ran_factor, 200_000))
    if len(ran["ra"]) > n_cap:
        sel = rng.choice(len(ran["ra"]), size=n_cap, replace=False)
        ran = {k: v[sel] for k, v in ran.items()}
    return dat, ran


def main() -> None:
    import h5py
    import healpy as hp
    import treecorr
    from astropy.io import fits
    from bright_star_mask import (
        BIT_TIER2_RECOMMENDED,
        apply_burst5b_healpix_mask,
        load_burst5b_healpix_bitmask,
    )
    from wave4_wsys_and_measure import make_uniform_randoms

    _wsys_spec = importlib.util.spec_from_file_location(
        "narcissus_wsys",
        "/project/6001537/cmurray/holiday_watershed/narcissus-river4/src/narcissus/wsys.py",
    )
    wsys = importlib.util.module_from_spec(_wsys_spec)
    _wsys_spec.loader.exec_module(wsys)

    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp-dir", type=Path, default=None)
    ap.add_argument("--som-nz-json", type=Path, default=R4_DATA_DIR / "wave10_frostz_som_nz.json")
    ap.add_argument("--out", type=Path, default=R4_DATA_DIR / "wave10_desi_clustering_z.json")
    ap.add_argument("--npatch", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    tmp_dir = args.tmp_dir or Path(os.environ.get("SLURM_TMPDIR", "/tmp/r2w3_tmp"))
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))

    log("Loading clean_5b SP map & Delta Burst 5b bitmask...", t0)
    with h5py.File(HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5", "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp_mat = hf["features"][:].astype(np.float64)
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]

    pix_5b = fp_pix[clean_5b]
    sp_5b = all_sp_mat[clean_5b]
    n_5b = len(pix_5b)
    X_5b, _, _ = wsys.standardize_features(sp_5b)
    fold_5b = wsys.assign_spatial_folds(pix_5b, nside_in=1024, nside_patch=8, n_folds=5, seed=20261214)
    f5b_col = sp_5b[:, feat_names.index("f_5b")]
    depth_5b, seeing_5b = compute_composite_depth_and_seeing(sp_5b, feat_names)
    nside_b5, b5_pix, b5_bits = load_burst5b_healpix_bitmask()

    # Load staged real frostz rows & map RA/Dec ONLY (zero shear columns!)
    prep = np.load(tmp_dir / "r2w3_frostz_rows.npz")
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
    ra_5b = fr_ra[in_5b].astype(np.float64)
    dec_5b = fr_dec[in_5b].astype(np.float64)
    idx_5b = idx_5b_raw[in_5b].astype(np.int32)
    z50_5b = prep["z50"][in_5b].astype(np.float64)
    sig_5b = prep["sig_rel"][in_5b].astype(np.float64)
    odds_5b = prep["odds"][in_5b].astype(np.float64)
    del fr_ra, fr_dec, fr_pix, idx_5b_raw, in_5b, prep
    gc.collect()

    keep_rec = apply_burst5b_healpix_mask(ra_5b, dec_5b, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    ra_l = ra_5b[keep_rec]
    dec_l = dec_5b[keep_rec]
    idx_l = idx_5b[keep_rec]
    z50_l = z50_5b[keep_rec]
    sig_l = sig_5b[keep_rec]
    odds_l = odds_5b[keep_rec]
    depth_l = depth_5b[idx_l]
    seeing_l = seeing_5b[idx_l]
    del ra_5b, dec_5b, idx_5b, z50_5b, sig_5b, odds_5b, keep_rec
    gc.collect()
    log(f"Loaded {len(ra_l):,} real clean_5b+tier2_recommended frostz lenses.", t0)

    # Exact depth_stratified_q70 masks for 5-bin and 4-bin
    mask_5b = select_depth_stratified_quality(
        z50_l, sig_l, odds_l, depth_l, seeing_l, FROSTZ_EDGES_5BIN,
        keep_frac=0.70, n_depth_bins=10, n_seeing_bins=3,
    )
    mask_4b = select_depth_stratified_quality(
        z50_l, sig_l, odds_l, depth_l, seeing_l, FROSTZ_EDGES_4BIN,
        keep_frac=0.70, n_depth_bins=10, n_seeing_bins=3,
    )
    del z50_l, sig_l, odds_l, depth_l, seeing_l
    gc.collect()

    # Fit exact narcissus.wsys MLP weights per bin (matching Wave 2 3x2pt weights)
    def _fit_mlp_weights(mask_2d: np.ndarray, seed_off: int) -> np.ndarray:
        n_bins = mask_2d.shape[1]
        w_mlp = np.ones((n_bins, n_5b), dtype=np.float64)
        for k in range(n_bins):
            cnt_k = np.bincount(idx_l[mask_2d[:, k]], minlength=n_5b).astype(np.float64)
            res = wsys.fit_mlp_sysnet_wsys(
                cnt_k, X_5b, fold_5b, completeness=f5b_col,
                hidden_dims=(32, 16), l2=2e-4, lr=5e-3, n_epochs=25, batch_size=65536, n_ensemble=2,
                seed=9700 + seed_off + k,
            )
            w_mlp[k] = np.asarray(res["weights"], dtype=np.float64)
        return w_mlp

    log("Fitting neural w_sys weights for 5-bin and 4-bin depth_stratified_q70...", t0)
    w_mlp_5b = _fit_mlp_weights(mask_5b, 10)
    w_mlp_4b = _fit_mlp_weights(mask_4b, 20)

    # Build UNIONS randoms on clean_5b+tier2_recommended
    ran_ra, ran_dec = make_uniform_randoms(pix_5b, 3_000_000, seed=20261217)
    keep_rr = apply_burst5b_healpix_mask(ran_ra, ran_dec, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    ran_ra = ran_ra[keep_rr]
    ran_dec = ran_dec[keep_rr]
    del keep_rr

    # Load DESI DR1 LSScats-v1.5 overlapping UNIONS clean_5b+tier2_recommended
    log("Loading DESI DR1 LSScats-v1.5 (BGS_BRIGHT, LRG, ELG_LOPnotqso) inside UNIONS footprint...", t0)
    bgs_d, bgs_r = _load_desi_tracer("BGS_BRIGHT", 0.10, 0.44, pix_5b, nside_b5, b5_pix, b5_bits, seed=101)
    lrg_d, lrg_r = _load_desi_tracer("LRG", 0.38, 1.01, pix_5b, nside_b5, b5_pix, b5_bits, seed=102)
    elg_d, elg_r = _load_desi_tracer("ELG_LOPnotqso", 0.80, 1.10, pix_5b, nside_b5, b5_pix, b5_bits, seed=103)
    log(
        f"Overlap DESI counts: BGS={len(bgs_d['ra']):,} (ran {len(bgs_r['ra']):,}), "
        f"LRG={len(lrg_d['ra']):,} (ran {len(lrg_r['ra']):,}), "
        f"ELG={len(elg_d['ra']):,} (ran {len(elg_r['ra']):,})",
        t0,
    )

    # Restrict UNIONS lenses & randoms to the DESI overlap footprint (NSIDE=64 pixels with DESI randoms)
    desi_all_ra = np.concatenate([bgs_r["ra"], lrg_r["ra"]])
    desi_all_dec = np.concatenate([bgs_r["dec"], lrg_r["dec"]])
    nside_ov = 64
    desi_pix64 = np.unique(hp.ang2pix(nside_ov, desi_all_ra, desi_all_dec, lonlat=True))
    area_ov_deg2 = float(len(desi_pix64) * hp.nside2pixarea(nside_ov, degrees=True))
    log(f"UNIONS x DESI DR1 common overlap area (NSIDE=64): {area_ov_deg2:.1f} deg^2 ({len(desi_pix64)} pix).", t0)

    def _in_ov(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        p = hp.ang2pix(nside_ov, ra, dec, lonlat=True)
        i = np.searchsorted(desi_pix64, p)
        return (i < len(desi_pix64)) & (desi_pix64[np.minimum(i, len(desi_pix64) - 1)] == p)

    m_u_ov = _in_ov(ra_l, dec_l)
    ra_l = ra_l[m_u_ov]
    dec_l = dec_l[m_u_ov]
    idx_l = idx_l[m_u_ov]
    mask_5b = mask_5b[m_u_ov]
    mask_4b = mask_4b[m_u_ov]

    m_r_ov = _in_ov(ran_ra, ran_dec)
    ran_ra = ran_ra[m_r_ov]
    ran_dec = ran_dec[m_r_ov]
    log(f"Restricted to UNIONSxDESI overlap: {len(ra_l):,} lenses, {len(ran_ra):,} UNIONS randoms.", t0)

    # Define 24 kmeans jackknife patch centers on UNIONSxDESI overlap randoms
    cat_centers = treecorr.Catalog(ra=ran_ra, dec=ran_dec, ra_units="deg", dec_units="deg", npatch=args.npatch)
    patch_centers = cat_centers.patch_centers
    cat_u_ran = treecorr.Catalog(
        ra=ran_ra, dec=ran_dec, ra_units="deg", dec_units="deg", patch_centers=patch_centers
    )

    # Pre-build TreeCorr catalogs for all 5-bin and 4-bin lens bins
    lens_cats: dict[str, list[treecorr.Catalog]] = {"depth_stratified_q70": [], "opt_4bin_strat_q70": []}
    for k in range(5):
        mk = mask_5b[:, k]
        lens_cats["depth_stratified_q70"].append(
            treecorr.Catalog(
                ra=ra_l[mk], dec=dec_l[mk], w=w_mlp_5b[k, idx_l[mk]],
                ra_units="deg", dec_units="deg", patch_centers=patch_centers,
            )
        )
    for k in range(4):
        mk = mask_4b[:, k]
        lens_cats["opt_4bin_strat_q70"].append(
            treecorr.Catalog(
                ra=ra_l[mk], dec=dec_l[mk], w=w_mlp_4b[k, idx_l[mk]],
                ra_units="deg", dec_units="deg", patch_centers=patch_centers,
            )
        )

    # Spectroscopic redshift slices: dz = 0.03 from 0.11 to 1.04 (31 slices)
    # BGS_BRIGHT for z_mid < 0.41, LRG for 0.41 <= z_mid < 0.95, ELG_LOPnotqso for z_mid >= 0.95
    z_edges = np.round(np.arange(0.11, 1.05, 0.03), 4)
    z_mids = 0.5 * (z_edges[:-1] + z_edges[1:])
    n_slices = len(z_mids)
    chi_mids = comoving_distance_hmpc(z_mids)

    slice_meta = []
    # Store per-scheme, per-bin W_ur and normalized y_wz = W_ur / sqrt(W_rr) for primary [1,5] & small [0.5,3] Mpc/h
    results_arr: dict[str, dict[str, np.ndarray]] = {}
    for scheme, nb in [("depth_stratified_q70", 5), ("opt_4bin_strat_q70", 4)]:
        results_arr[scheme] = {
            "y_wz_1_5": np.full((nb, n_slices), np.nan),
            "y_err_1_5": np.full((nb, n_slices), np.nan),
            "y_wz_0p5_3": np.full((nb, n_slices), np.nan),
            "y_err_0p5_3": np.full((nb, n_slices), np.nan),
            "w_ur_1_5": np.full((nb, n_slices), np.nan),
        }

    log(f"Measuring TreeCorr w_rr & w_ur across {n_slices} DESI DR1 slices ({args.npatch} JK patches)...", t0)
    for s_idx in range(n_slices):
        zlo, zhi = float(z_edges[s_idx]), float(z_edges[s_idx + 1])
        zm = float(z_mids[s_idx])
        chi = float(chi_mids[s_idx])
        if zm < 0.41:
            tr_name, tr_d, tr_r = "BGS_BRIGHT", bgs_d, bgs_r
        elif zm < 0.95:
            tr_name, tr_d, tr_r = "LRG", lrg_d, lrg_r
        else:
            tr_name, tr_d, tr_r = "ELG_LOPnotqso", elg_d, elg_r

        md = (tr_d["z"] >= zlo) & (tr_d["z"] < zhi)
        mr = (tr_r["z"] >= zlo) & (tr_r["z"] < zhi)
        n_d = int(md.sum())
        n_r = int(mr.sum())
        if n_d < 500 or n_r < 2000:
            slice_meta.append({"z_lo": zlo, "z_hi": zhi, "z_mid": zm, "tracer": tr_name, "n_spec": n_d, "valid": False})
            continue

        # Angular range covering R_p in [0.5, 5.0] Mpc/h in 8 log-spaced bins
        th_min_05 = float(np.rad2deg(0.5 / chi) * 60.0)
        th_min_10 = float(np.rad2deg(1.0 / chi) * 60.0)
        th_max_30 = float(np.rad2deg(3.0 / chi) * 60.0)
        th_max_50 = float(np.rad2deg(5.0 / chi) * 60.0)
        tc_cfg = dict(
            min_sep=th_min_05, max_sep=th_max_50, nbins=8, sep_units="arcmin",
            bin_slop=0.05, num_threads=threads, var_method="jackknife",
        )

        cat_rd = treecorr.Catalog(
            ra=tr_d["ra"][md], dec=tr_d["dec"][md], w=tr_d["w"][md],
            ra_units="deg", dec_units="deg", patch_centers=patch_centers,
        )
        cat_rr = treecorr.Catalog(
            ra=tr_r["ra"][mr], dec=tr_r["dec"][mr], w=tr_r["w"][mr],
            ra_units="deg", dec_units="deg", patch_centers=patch_centers,
        )

        # Reference auto-correlation w_rr for b_r(z_s) ~ sqrt(W_rr)
        dd_r = treecorr.NNCorrelation(**tc_cfg)
        dr_r = treecorr.NNCorrelation(**tc_cfg)
        rr_r = treecorr.NNCorrelation(**tc_cfg)
        dd_r.process(cat_rd)
        dr_r.process(cat_rd, cat_rr)
        rr_r.process(cat_rr)
        w_rr, _ = dd_r.calculateXi(rr=rr_r, dr=dr_r)
        th_eff = np.exp(dd_r.meanlogr)
        W_rr_1_5, W_rr_1_5_err = integrate_w_theta(th_eff, w_rr, dd_r.cov, th_min_10, th_max_50)
        W_rr_05_3, W_rr_05_3_err = integrate_w_theta(th_eff, w_rr, dd_r.cov, th_min_05, th_max_30)

        if W_rr_1_5 <= 0.0 or W_rr_05_3 <= 0.0:
            slice_meta.append({"z_lo": zlo, "z_hi": zhi, "z_mid": zm, "tracer": tr_name, "n_spec": n_d, "valid": False})
            continue
        br_1_5 = float(np.sqrt(W_rr_1_5))
        br_05_3 = float(np.sqrt(W_rr_05_3))

        # Precompute cross-randoms R_u x R_r and R_u x D_r ONCE per slice
        ru_rr = treecorr.NNCorrelation(**tc_cfg)
        ru_dr = treecorr.NNCorrelation(**tc_cfg)
        ru_rr.process(cat_u_ran, cat_rr)
        ru_dr.process(cat_u_ran, cat_rd)

        for scheme in ("depth_stratified_q70", "opt_4bin_strat_q70"):
            for k, cat_u in enumerate(lens_cats[scheme]):
                du_dr = treecorr.NNCorrelation(**tc_cfg)
                du_rr = treecorr.NNCorrelation(**tc_cfg)
                du_dr.process(cat_u, cat_rd)
                du_rr.process(cat_u, cat_rr)
                w_ur, _ = du_dr.calculateXi(rr=ru_rr, dr=du_rr, rd=ru_dr)
                th_u = np.exp(du_dr.meanlogr)
                W_ur_15, E_ur_15 = integrate_w_theta(th_u, w_ur, du_dr.cov, th_min_10, th_max_50)
                W_ur_05, E_ur_05 = integrate_w_theta(th_u, w_ur, du_dr.cov, th_min_05, th_max_30)
                results_arr[scheme]["w_ur_1_5"][k, s_idx] = W_ur_15
                results_arr[scheme]["y_wz_1_5"][k, s_idx] = W_ur_15 / br_1_5
                results_arr[scheme]["y_err_1_5"][k, s_idx] = E_ur_15 / br_1_5
                results_arr[scheme]["y_wz_0p5_3"][k, s_idx] = W_ur_05 / br_05_3
                results_arr[scheme]["y_err_0p5_3"][k, s_idx] = E_ur_05 / br_05_3

        slice_meta.append({
            "z_lo": zlo, "z_hi": zhi, "z_mid": round(zm, 4), "tracer": tr_name,
            "n_spec": n_d, "valid": True,
            "W_rr_1_5": round(W_rr_1_5, 5), "W_rr_1_5_err": round(W_rr_1_5_err, 5),
        })
        if s_idx % 5 == 0 or s_idx == n_slices - 1:
            log(f"  slice {s_idx+1:2d}/{n_slices} z={zm:.3f} ({tr_name:13s}, N={n_d:6d}) W_rr={W_rr_1_5:.4f}", t0)

    # Fit clustering-z against SOM nz_som_deep (if available, else fallback to wave8_frostz_selection_nz.json)
    som_json_path = args.som_nz_json
    if som_json_path.exists():
        nz_src = json.loads(som_json_path.read_text())
        nz_key = "nz_som_deep"
        nz_source_label = str(som_json_path.name)
    else:
        nz_src = json.loads((R4_DATA_DIR / "wave8_frostz_selection_nz.json").read_text())
        nz_key = "nz_deep"
        nz_source_label = "wave8_frostz_selection_nz.json"

    fits_out = {}
    for scheme, edges in [("depth_stratified_q70", FROSTZ_EDGES_5BIN), ("opt_4bin_strat_q70", FROSTZ_EDGES_4BIN)]:
        nb = len(edges) - 1
        bins_fit = []
        for k in range(nb):
            curve = nz_src[scheme]["nz_curves"][str(k + 1)]
            z_g = np.asarray(curve["z"], dtype=np.float64)
            nz_t = np.asarray(curve[nz_key], dtype=np.float64)
            # Fitting window: [max(0.11, edge_lo - 0.18), min(1.04, edge_hi + 0.18)]
            z_win = (max(0.11, float(edges[k]) - 0.18), min(1.04, float(edges[k + 1]) + 0.18))
            f_1_5 = fit_clustering_z_template(
                z_mids, results_arr[scheme]["y_wz_1_5"][k], results_arr[scheme]["y_err_1_5"][k],
                z_g, nz_t, z_window=z_win,
            )
            f_05_3 = fit_clustering_z_template(
                z_mids, results_arr[scheme]["y_wz_0p5_3"][k], results_arr[scheme]["y_err_0p5_3"][k],
                z_g, nz_t, z_window=z_win,
            )
            bins_fit.append({
                "bin": k + 1,
                "z_edges": [float(edges[k]), float(edges[k + 1])],
                "scale_1_5_hmpc": f_1_5,
                "scale_0p5_3_hmpc": f_05_3,
                "y_wz_1_5": [None if not np.isfinite(x) else round(float(x), 6) for x in results_arr[scheme]["y_wz_1_5"][k]],
                "y_err_1_5": [None if not np.isfinite(x) else round(float(x), 6) for x in results_arr[scheme]["y_err_1_5"][k]],
                "y_wz_0p5_3": [None if not np.isfinite(x) else round(float(x), 6) for x in results_arr[scheme]["y_wz_0p5_3"][k]],
                "y_err_0p5_3": [None if not np.isfinite(x) else round(float(x), 6) for x in results_arr[scheme]["y_err_0p5_3"][k]],
            })
            log(
                f"  [DESI WZ {scheme:20s} B{k+1}] dz_wz(1-5)={f_1_5['dz_wz']:+.4f}+/-{f_1_5['dz_wz_err']:.4f} "
                f"({f_1_5['dz_wz_sigma']:+.2f}s) | stretch={f_1_5['stretch_wz']:.3f}+/-{f_1_5['stretch_wz_err']:.3f} | "
                f"dz_wz(0.5-3)={f_05_3['dz_wz']:+.4f}+/-{f_05_3['dz_wz_err']:.4f}",
                t0,
            )
        fits_out[scheme] = bins_fit

    out = {
        "note": (
            "Independent spectroscopic clustering-redshift (w_ur) cross-check against DESI DR1 "
            "LSScats-v1.5 (BGS_BRIGHT + LRG + ELG_LOPnotqso, NGC+SGC) on real UNIONS "
            "clean_5b+tier2_recommended depth_stratified_q70 lenses. Strictly for 3x2pt lens science."
        ),
        "area_overlap_deg2": round(area_ov_deg2, 2),
        "npatch_jk": int(args.npatch),
        "nz_template_source": nz_source_label,
        "z_mids": [round(float(x), 4) for x in z_mids],
        "slices": slice_meta,
        "schemes": fits_out,
        "wall_time_s": round(time.time() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    log(f"Saved DESI DR1 clustering-z results to {args.out}.", t0)


if __name__ == "__main__":
    main()
