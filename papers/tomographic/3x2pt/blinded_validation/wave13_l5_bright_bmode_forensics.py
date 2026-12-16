#!/usr/bin/env python3
"""River 2 Wave 6 (Part 1): Forensics & Closure of the L5_unwise_bright gamma_x B-Mode Residual.

Diagnoses the Wave 12 gamma_x B-mode null (rchi2 = 1.56, pte = 0.000 at theta >= 7' using
diagonal TreeCorr shape-noise variance across [7', 250']) on L5_unwise_bright
(mref <= 22.7, W1 SNR >= 8, depth_opt >= q15, q70; N = 132,557 lenses):

  1. Exact per-source-bin (S1-S4) and angular-scale cut decomposition:
     [7', 250'], [7', 100'], [10', 100'] (~EFT 6 Mpc/h), [15', 100'], [20', 100'].
  2. Full 24-patch spatial Jackknife covariance of gamma_x (comparing TreeCorr diagonal
     shape-noise variance vs Jackknife diagonal & full covariance with Hartlap factor).
  3. PSF cross-correlation around L5_unwise_bright lenses: (gamma_t^PSF, gamma_x^PSF)
     using (e1_PSF, e2_PSF) per source bin S1-S4.
  4. High/low footprint systematics splits of gamma_x on:
     star_density, ebv_dust, psfdepth_w1, depth_opt, and star_T_psf.
  5. Tile-edge source masking (outer 10% of each TILE_KEY footprint) and HEALPix
     footprint-boundary lens masking (f_5b >= 0.95 & interior pixels).

HARD BLINDING WALL:
- Strictly B-mode (xi_im) and PSF-only diagnostics on real galaxy shear.
- NEVER accesses, prints, logs, or writes unblinded galaxy gamma_t (dg.xi - rg.xi).
- Uses $SLURM_TMPDIR for any temporary intermediates (zero /scratch writes).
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
import numpy as np
import treecorr
from astropy.io import fits
from scipy.stats import chi2 as chi2_dist

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
SHAPE_FITS = Path(
    "/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits"
)

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from theory_3x2pt import build_theta_grid, load_analysis_config  # noqa: E402
from wave4_wsys_and_measure import make_uniform_randoms  # noqa: E402


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def evaluate_gx_null(
    gx: np.ndarray,
    gx_err: np.ndarray,
    theta: np.ndarray,
    th_min: float,
    th_max: float,
    jk_cov: np.ndarray | None = None,
    n_patches: int = 24,
) -> dict:
    """Evaluate gamma_x null statistics on [th_min, th_max] across all 4 source bins
    and per source bin S1-S4, using both TreeCorr diagonal variance and optional JK covariance.
    """
    ms = (theta >= th_min) & (theta <= th_max)
    n_th_kept = int(ms.sum())
    n_src, n_th = gx.shape
    dof = n_src * n_th_kept

    # Diagonal TreeCorr shape-noise chi2
    chi2_diag = float(np.sum((gx[:, ms] / np.maximum(gx_err[:, ms], 1e-18)) ** 2))
    rchi2_diag = chi2_diag / max(dof, 1)
    pte_diag = float(chi2_dist.sf(chi2_diag, max(dof, 1)))

    per_bin = {}
    for j in range(n_src):
        c2_j = float(np.sum((gx[j, ms] / np.maximum(gx_err[j, ms], 1e-18)) ** 2))
        per_bin[f"S{j + 1}"] = {
            "chi2_diag": round(c2_j, 2),
            "dof": n_th_kept,
            "rchi2_diag": round(c2_j / max(n_th_kept, 1), 3),
            "pte_diag": round(float(chi2_dist.sf(c2_j, max(n_th_kept, 1))), 4),
            "mean_gx": round(float(np.mean(gx[j, ms])), 7),
            "max_abs_snr_diag": round(
                float(np.max(np.abs(gx[j, ms] / np.maximum(gx_err[j, ms], 1e-18)))), 2
            ),
        }

    out = {
        "theta_min_arcmin": float(th_min),
        "theta_max_arcmin": float(th_max),
        "n_theta_per_bin": n_th_kept,
        "dof": dof,
        "chi2_diag": round(chi2_diag, 2),
        "rchi2_diag": round(rchi2_diag, 3),
        "pte_diag": round(pte_diag, 4),
        "per_bin": per_bin,
    }

    if jk_cov is not None:
        # Build flat index mask matching (n_src, n_th)
        keep_flat = np.tile(ms, n_src)
        idx = np.flatnonzero(keep_flat)
        v_flat = gx.reshape(-1)[idx]
        C_sub = jk_cov[np.ix_(idx, idx)]
        jk_diag_var = np.maximum(np.diag(C_sub), 1e-18)
        chi2_jk_diag = float(np.sum((v_flat**2) / jk_diag_var))
        rchi2_jk_diag = chi2_jk_diag / max(dof, 1)
        pte_jk_diag = float(chi2_dist.sf(chi2_jk_diag, max(dof, 1)))
        var_ratio_med = float(
            np.median(jk_diag_var / np.maximum(gx_err.reshape(-1)[idx] ** 2, 1e-18))
        )
        out["chi2_jk_diag"] = round(chi2_jk_diag, 2)
        out["rchi2_jk_diag"] = round(rchi2_jk_diag, 3)
        out["pte_jk_diag"] = round(pte_jk_diag, 4)
        out["jk_to_shape_var_ratio_med"] = round(var_ratio_med, 3)

        # Per-bin JK diagonal stats + full JK per-bin (when n_patches > n_th_kept + 2)
        for j in range(n_src):
            idx_j = j * n_th + np.flatnonzero(ms)
            vj = gx.reshape(-1)[idx_j]
            Cj = jk_cov[np.ix_(idx_j, idx_j)]
            c2_jkd_j = float(np.sum((vj**2) / np.maximum(np.diag(Cj), 1e-18)))
            per_bin[f"S{j + 1}"]["rchi2_jk_diag"] = round(
                c2_jkd_j / max(n_th_kept, 1), 3
            )
            per_bin[f"S{j + 1}"]["pte_jk_diag"] = round(
                float(chi2_dist.sf(c2_jkd_j, max(n_th_kept, 1))), 4
            )
            if n_patches > n_th_kept + 2:
                hartlap = (n_patches - n_th_kept - 2.0) / (n_patches - 1.0)
                Cj_reg = 0.5 * (Cj + Cj.T) + 1e-18 * np.eye(n_th_kept)
                try:
                    c2_full_j = float(hartlap * (vj @ np.linalg.solve(Cj_reg, vj)))
                    per_bin[f"S{j + 1}"]["rchi2_jk_full_hartlap"] = round(
                        c2_full_j / max(n_th_kept, 1), 3
                    )
                    per_bin[f"S{j + 1}"]["pte_jk_full_hartlap"] = round(
                        float(chi2_dist.sf(c2_full_j, max(n_th_kept, 1))), 4
                    )
                except np.linalg.LinAlgError:
                    pass

        # Full joint JK covariance when n_patches > dof + 2
        if n_patches > dof + 2:
            hartlap_all = (n_patches - dof - 2.0) / (n_patches - 1.0)
            C_reg = 0.5 * (C_sub + C_sub.T) + 1e-18 * np.eye(dof)
            try:
                c2_full = float(hartlap_all * (v_flat @ np.linalg.solve(C_reg, v_flat)))
                out["chi2_jk_full_hartlap"] = round(c2_full, 2)
                out["rchi2_jk_full_hartlap"] = round(c2_full / max(dof, 1), 3)
                out["pte_jk_full_hartlap"] = round(
                    float(chi2_dist.sf(c2_full, max(dof, 1))), 4
                )
            except np.linalg.LinAlgError:
                pass

    return out


def compute_tile_interior_mask(
    ra: np.ndarray, dec: np.ndarray, tile_key: np.ndarray, edge_frac: float = 0.10
) -> np.ndarray:
    """Flag sources strictly inside the central (1 - 2*edge_frac) of each TILE_KEY's
    (RA, Dec) bounding box to test whether tile-edge PSF/astrometry drives gamma_x.
    """
    keep = np.ones(len(ra), dtype=bool)
    uniq_tiles, inv = np.unique(tile_key, return_inverse=True)
    # Vectorized min/max per tile using np.minimum.at / np.maximum.at
    n_t = len(uniq_tiles)
    ra_min = np.full(n_t, np.inf, dtype=np.float64)
    ra_max = np.full(n_t, -np.inf, dtype=np.float64)
    dec_min = np.full(n_t, np.inf, dtype=np.float64)
    dec_max = np.full(n_t, -np.inf, dtype=np.float64)
    np.minimum.at(ra_min, inv, ra)
    np.maximum.at(ra_max, inv, ra)
    np.minimum.at(dec_min, inv, dec)
    np.maximum.at(dec_max, inv, dec)

    dra = ra_max - ra_min
    ddec = dec_max - dec_min
    # Guard against RA wraparound at 0/360 deg (dra > 10 deg)
    normal = dra < 10.0
    m_ra = (~normal[inv]) | (
        (ra >= ra_min[inv] + edge_frac * dra[inv])
        & (ra <= ra_max[inv] - edge_frac * dra[inv])
    )
    m_dec = (dec >= dec_min[inv] + edge_frac * ddec[inv]) & (
        dec <= dec_max[inv] - edge_frac * ddec[inv]
    )
    keep = m_ra & m_dec
    return keep


def main() -> None:
    t0 = time.time()
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))
    cfg = load_analysis_config()
    tb = cfg["survey"]["theta_binning"]
    nb = int(tb["nbins"])
    _, theta_meas = build_theta_grid(cfg)

    # 1. Load clean L5_unwise_bright lens catalogue & footprint
    cat_l5 = np.load(DATA_DIR / "l5_unwise_bright_clean_lens_cat.npz")
    ra_l = np.asarray(cat_l5["ra"], dtype=np.float64)
    dec_l = np.asarray(cat_l5["dec"], dtype=np.float64)
    w_sys_l = np.asarray(cat_l5["w_sys"], dtype=np.float64)
    depth_opt_l = np.asarray(cat_l5["depth_opt"], dtype=np.float64)
    psfdepth_w1_l = np.asarray(cat_l5["psfdepth_w1"], dtype=np.float64)
    pix_5b_wise = np.asarray(cat_l5["pix_5b_wise"], dtype=np.int64)
    n_l = len(ra_l)
    log(
        f"Loaded L5_unwise_bright clean cat: N={n_l:,}, footprint pixels={len(pix_5b_wise):,}",
        t0,
    )

    # 2. Load SP maps at NSIDE=1024 to attach star_density, ebv_dust, star_T_psf, f_5b
    with h5py.File(HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5", "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp = hf["features"][:].astype(np.float64)
        feat_names = [
            x.decode() if isinstance(x, bytes) else str(x)
            for x in hf["feature_names"][:]
        ]

    pix_5b = fp_pix[clean_5b]
    sp_5b = all_sp[clean_5b]
    fidx = {n: i for i, n in enumerate(feat_names)}

    # Map lens pixels and footprint pixels into clean_5b table (RING ordering)
    l_pix = hp.ang2pix(1024, ra_l, dec_l, lonlat=True)
    pos_l = np.searchsorted(pix_5b, l_pix)
    assert np.all(pix_5b[pos_l] == l_pix), "Lens pixel not found in clean_5b!"

    pos_fp = np.searchsorted(pix_5b, pix_5b_wise)
    assert np.all(pix_5b[pos_fp] == pix_5b_wise), "Footprint pixel not found in clean_5b!"

    star_dens_l = sp_5b[pos_l, fidx["star_density"]]
    ebv_l = sp_5b[pos_l, fidx["ebv_dust"]]
    star_t_l = sp_5b[pos_l, fidx["star_T_psf"]]
    f5b_l = sp_5b[pos_l, fidx["f_5b"]]

    # Interior footprint mask: f_5b >= 0.95 AND all 8 HEALPix neighbors inside pix_5b_wise
    nbrs = hp.get_all_neighbours(1024, pix_5b_wise)  # (8, n_fp), RING ordering
    pix_set = set(pix_5b_wise.tolist())
    # Fast vectorized membership via searchsorted
    nbr_flat = nbrs.ravel()
    nbr_pos = np.clip(np.searchsorted(pix_5b_wise, nbr_flat), 0, len(pix_5b_wise) - 1)
    nbr_in = (pix_5b_wise[nbr_pos] == nbr_flat).reshape(8, -1)
    n_nbr_in = nbr_in.sum(axis=0)
    f5b_fp = sp_5b[pos_fp, fidx["f_5b"]]
    fp_interior_mask = (f5b_fp >= 0.95) & (n_nbr_in == 8)
    pix_interior = pix_5b_wise[fp_interior_mask]
    pos_l_fp = np.searchsorted(pix_5b_wise, l_pix)
    l_interior_mask = fp_interior_mask[pos_l_fp]
    log(
        f"Footprint interior mask (f_5b>=0.95 & 8/8 nbrs): keeps {fp_interior_mask.mean()*100:.1f}% pixels, "
        f"{l_interior_mask.mean()*100:.1f}% lenses ({l_interior_mask.sum():,})",
        t0,
    )

    # 3. Generate uniform randoms on exact pix_5b_wise footprint (matching Wave 12)
    r_ra, r_dec = make_uniform_randoms(pix_5b_wise, 2_000_000, 20261301)
    r_pix = hp.ang2pix(1024, r_ra, r_dec, lonlat=True)
    pos_r = np.searchsorted(pix_5b, r_pix)
    pos_r_fp = np.searchsorted(pix_5b_wise, r_pix)
    r_star_dens = sp_5b[pos_r, fidx["star_density"]]
    r_ebv = sp_5b[pos_r, fidx["ebv_dust"]]
    r_star_t = sp_5b[pos_r, fidx["star_T_psf"]]
    r_interior_mask = fp_interior_mask[pos_r_fp]

    # Attach depth_opt and psfdepth_w1 to randoms from pixel means of lenses/SP map
    # For depth_opt, use clean_5b composite depth or lens-pixel lookup; better: compute depth_opt directly from SP!
    from depth_invariant_selection import compute_composite_depth_and_seeing  # noqa: E402

    dopt_5b, _ = compute_composite_depth_and_seeing(sp_5b, feat_names)
    r_dopt = dopt_5b[pos_r]
    # For WISE W1 depth on randoms, map from lens pixel averages at NSIDE=256
    pix256_l = hp.ang2pix(256, ra_l, dec_l, lonlat=True)
    pix256_r = hp.ang2pix(256, r_ra, r_dec, lonlat=True)
    u256, inv256 = np.unique(pix256_l, return_inverse=True)
    w1_sum = np.bincount(inv256, weights=psfdepth_w1_l)
    w1_cnt = np.bincount(inv256)
    w1_256 = w1_sum / np.maximum(w1_cnt, 1)
    p256_r = np.clip(np.searchsorted(u256, pix256_r), 0, len(u256) - 1)
    r_w1 = np.where(u256[p256_r] == pix256_r, w1_256[p256_r], np.median(psfdepth_w1_l))

    # Build 32 spatial Jackknife patches using TreeCorr KMeans on the lens catalog
    n_patches = 32
    lens_cat_full = treecorr.Catalog(
        ra=ra_l, dec=dec_l, w=w_sys_l, ra_units="deg", dec_units="deg", npatch=n_patches
    )
    patch_centers = lens_cat_full.patch_centers
    rand_cat_full = treecorr.Catalog(
        ra=r_ra, dec=r_dec, ra_units="deg", dec_units="deg", patch_centers=patch_centers
    )
    log(f"Built {n_patches} TreeCorr KMeans patches on L5_unwise_bright footprint", t0)

    # 4. Load source catalog (4 bins) in float32 to keep peak RAM < 25 GB
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        sd = hdul[1].data
        s_ra = np.asarray(sd["RA"], dtype=np.float32)
        s_dec = np.asarray(sd["Dec"], dtype=np.float32)
        s_e1 = np.asarray(sd["e1"], dtype=np.float32)
        s_e2 = np.asarray(sd["e2"], dtype=np.float32)
        s_w = np.asarray(sd["w_des"], dtype=np.float32)
        s_e1p = np.asarray(sd["e1_PSF"], dtype=np.float32)
        s_e2p = np.asarray(sd["e2_PSF"], dtype=np.float32)
        s_tile = np.asarray(sd["TILE_KEY"])
        s_bin = np.asarray(sd["TOM_BIN_ID"], dtype=np.int8)

    tile_int_mask = compute_tile_interior_mask(s_ra, s_dec, s_tile, edge_frac=0.10)
    del s_tile
    gc.collect()
    log(
        f"Loaded {len(s_ra):,} sources; tile-interior mask (10% border trim) keeps {tile_int_mask.mean()*100:.1f}%",
        t0,
    )

    tc_ng = dict(
        min_sep=tb["min_arcmin"],
        max_sep=tb["max_arcmin"],
        nbins=nb,
        sep_units="arcmin",
        bin_slop=0.1,
        num_threads=threads,
        var_method="jackknife",
        cross_patch_weight="simple",
    )
    tc_ng_fast = dict(
        min_sep=tb["min_arcmin"],
        max_sep=tb["max_arcmin"],
        nbins=nb,
        sep_units="arcmin",
        bin_slop=0.1,
        num_threads=threads,
    )

    # Pre-build lens & random catalogs for footprint-interior and 5 systematics splits
    lens_cat_fp_int = treecorr.Catalog(
        ra=ra_l[l_interior_mask],
        dec=dec_l[l_interior_mask],
        w=w_sys_l[l_interior_mask],
        ra_units="deg",
        dec_units="deg",
    )
    rand_cat_fp_int = treecorr.Catalog(
        ra=r_ra[r_interior_mask],
        dec=r_dec[r_interior_mask],
        ra_units="deg",
        dec_units="deg",
    )

    splits_spec = [
        ("star_density", star_dens_l, r_star_dens),
        ("ebv_dust", ebv_l, r_ebv),
        ("psfdepth_w1", psfdepth_w1_l, r_w1),
        ("depth_opt", depth_opt_l, r_dopt),
        ("star_T_psf", star_t_l, r_star_t),
    ]
    split_cats = {}
    split_arrays = {}
    for sname, l_val, r_val in splits_spec:
        med = float(np.nanmedian(l_val))
        m_l_fin = np.isfinite(l_val)
        m_r_fin = np.isfinite(r_val)
        m_l_hi = m_l_fin & (l_val >= med)
        m_l_lo = m_l_fin & (l_val < med)
        m_r_hi = m_r_fin & (r_val >= med)
        m_r_lo = m_r_fin & (r_val < med)
        split_cats[sname] = (
            med,
            treecorr.Catalog(ra=ra_l[m_l_hi], dec=dec_l[m_l_hi], w=w_sys_l[m_l_hi], ra_units="deg", dec_units="deg"),
            treecorr.Catalog(ra=ra_l[m_l_lo], dec=dec_l[m_l_lo], w=w_sys_l[m_l_lo], ra_units="deg", dec_units="deg"),
            treecorr.Catalog(ra=r_ra[m_r_hi], dec=r_dec[m_r_hi], ra_units="deg", dec_units="deg"),
            treecorr.Catalog(ra=r_ra[m_r_lo], dec=r_dec[m_r_lo], ra_units="deg", dec_units="deg"),
        )
        split_arrays[sname] = {
            "gx_hi": np.zeros((4, nb), dtype=np.float64),
            "err_hi": np.zeros((4, nb), dtype=np.float64),
            "gx_lo": np.zeros((4, nb), dtype=np.float64),
            "err_lo": np.zeros((4, nb), dtype=np.float64),
        }

    # 5. Process ONE source bin at a time (baseline JK + PSF + tile-edge + fp-edge + 5 splits)
    gx_base = np.zeros((4, nb), dtype=np.float64)
    gx_err_base = np.zeros((4, nb), dtype=np.float64)
    gx_dg_only = np.zeros((4, nb), dtype=np.float64)
    gx_rg_only = np.zeros((4, nb), dtype=np.float64)
    gx_jk_patches = np.zeros((n_patches, 4, nb), dtype=np.float64)

    gt_psf = np.zeros((4, nb), dtype=np.float64)
    gx_psf = np.zeros((4, nb), dtype=np.float64)
    gx_psf_err = np.zeros((4, nb), dtype=np.float64)

    gx_tile_int = np.zeros((4, nb), dtype=np.float64)
    gx_tile_int_err = np.zeros((4, nb), dtype=np.float64)

    gx_fp_int = np.zeros((4, nb), dtype=np.float64)
    gx_fp_int_err = np.zeros((4, nb), dtype=np.float64)

    for j in range(4):
        mj = s_bin == (j + 1)
        # Galaxy shear catalog with patches
        sc_j = treecorr.Catalog(
            ra=s_ra[mj],
            dec=s_dec[mj],
            g1=s_e1[mj],
            g2=s_e2[mj],
            w=s_w[mj],
            ra_units="deg",
            dec_units="deg",
            patch_centers=patch_centers,
        )

        # Baseline gamma_x (ONLY xi_im — NEVER access dg.xi or rg.xi!)
        dg = treecorr.NGCorrelation(**tc_ng)
        rg = treecorr.NGCorrelation(**tc_ng)
        dg.process(lens_cat_full, sc_j)
        rg.process(rand_cat_full, sc_j)

        gx_dg_only[j] = dg.xi_im
        gx_rg_only[j] = rg.xi_im
        gx_base[j] = dg.xi_im - rg.xi_im
        gx_err_base[j] = np.sqrt(np.maximum(dg.varxi + rg.varxi, 1e-18))

        dg_w_tot = np.zeros(nb, dtype=np.float64)
        dg_im_tot = np.zeros(nb, dtype=np.float64)
        rg_w_tot = np.zeros(nb, dtype=np.float64)
        rg_im_tot = np.zeros(nb, dtype=np.float64)
        dg_w_p = np.zeros((n_patches, nb), dtype=np.float64)
        dg_im_p = np.zeros((n_patches, nb), dtype=np.float64)
        rg_w_p = np.zeros((n_patches, nb), dtype=np.float64)
        rg_im_p = np.zeros((n_patches, nb), dtype=np.float64)

        for (p1, p2), res in dg.results.items():
            w_pair = np.asarray(res.weight, dtype=np.float64)
            im_pair = np.asarray(res.xi_im, dtype=np.float64) * w_pair
            dg_w_tot += w_pair
            dg_im_tot += im_pair
            dg_w_p[p1] += w_pair
            dg_im_p[p1] += im_pair
            if p2 != p1:
                dg_w_p[p2] += w_pair
                dg_im_p[p2] += im_pair

        for (p1, p2), res in rg.results.items():
            w_pair = np.asarray(res.weight, dtype=np.float64)
            im_pair = np.asarray(res.xi_im, dtype=np.float64) * w_pair
            rg_w_tot += w_pair
            rg_im_tot += im_pair
            rg_w_p[p1] += w_pair
            rg_im_p[p1] += im_pair
            if p2 != p1:
                rg_w_p[p2] += w_pair
                rg_im_p[p2] += im_pair

        for p in range(n_patches):
            dg_im_loo = (dg_im_tot - dg_im_p[p]) / np.maximum(dg_w_tot - dg_w_p[p], 1e-18)
            rg_im_loo = (rg_im_tot - rg_im_p[p]) / np.maximum(rg_w_tot - rg_w_p[p], 1e-18)
            gx_jk_patches[p, j] = dg_im_loo - rg_im_loo
        del sc_j, dg, rg
        gc.collect()

        # Fast unpatched source catalog for fp-edge & 5 systematics splits
        sc_j_fast = treecorr.Catalog(
            ra=s_ra[mj],
            dec=s_dec[mj],
            g1=s_e1[mj],
            g2=s_e2[mj],
            w=s_w[mj],
            ra_units="deg",
            dec_units="deg",
        )
        # Footprint-interior lenses (ONLY xi_im!)
        dg_fi = treecorr.NGCorrelation(**tc_ng_fast)
        rg_fi = treecorr.NGCorrelation(**tc_ng_fast)
        dg_fi.process(lens_cat_fp_int, sc_j_fast)
        rg_fi.process(rand_cat_fp_int, sc_j_fast)
        gx_fp_int[j] = dg_fi.xi_im - rg_fi.xi_im
        gx_fp_int_err[j] = np.sqrt(np.maximum(dg_fi.varxi + rg_fi.varxi, 1e-18))

        # 5 systematics splits (ONLY xi_im!)
        for sname, (_, lc_hi, lc_lo, rc_hi, rc_lo) in split_cats.items():
            d_hi = treecorr.NGCorrelation(**tc_ng_fast)
            r_hi = treecorr.NGCorrelation(**tc_ng_fast)
            d_hi.process(lc_hi, sc_j_fast)
            r_hi.process(rc_hi, sc_j_fast)
            split_arrays[sname]["gx_hi"][j] = d_hi.xi_im - r_hi.xi_im
            split_arrays[sname]["err_hi"][j] = np.sqrt(np.maximum(d_hi.varxi + r_hi.varxi, 1e-18))

            d_lo = treecorr.NGCorrelation(**tc_ng_fast)
            r_lo = treecorr.NGCorrelation(**tc_ng_fast)
            d_lo.process(lc_lo, sc_j_fast)
            r_lo.process(rc_lo, sc_j_fast)
            split_arrays[sname]["gx_lo"][j] = d_lo.xi_im - r_lo.xi_im
            split_arrays[sname]["err_lo"][j] = np.sqrt(np.maximum(d_lo.varxi + r_lo.varxi, 1e-18))
        del sc_j_fast, dg_fi, rg_fi
        gc.collect()

        # PSF tangential & cross-shear (e1_PSF, e2_PSF — pure systematic, zero cosmology)
        sc_psf = treecorr.Catalog(
            ra=s_ra[mj],
            dec=s_dec[mj],
            g1=s_e1p[mj],
            g2=s_e2p[mj],
            w=s_w[mj],
            ra_units="deg",
            dec_units="deg",
        )
        dg_p = treecorr.NGCorrelation(**tc_ng_fast)
        rg_p = treecorr.NGCorrelation(**tc_ng_fast)
        dg_p.process(lens_cat_full, sc_psf)
        rg_p.process(rand_cat_full, sc_psf)
        gt_psf[j] = dg_p.xi - rg_p.xi
        gx_psf[j] = dg_p.xi_im - rg_p.xi_im
        gx_psf_err[j] = np.sqrt(np.maximum(dg_p.varxi + rg_p.varxi, 1e-18))
        del sc_psf, dg_p, rg_p
        gc.collect()

        # Tile-edge masked sources (ONLY xi_im!)
        mj_ti = mj & tile_int_mask
        sc_ti = treecorr.Catalog(
            ra=s_ra[mj_ti],
            dec=s_dec[mj_ti],
            g1=s_e1[mj_ti],
            g2=s_e2[mj_ti],
            w=s_w[mj_ti],
            ra_units="deg",
            dec_units="deg",
        )
        dg_ti = treecorr.NGCorrelation(**tc_ng_fast)
        rg_ti = treecorr.NGCorrelation(**tc_ng_fast)
        dg_ti.process(lens_cat_full, sc_ti)
        rg_ti.process(rand_cat_full, sc_ti)
        gx_tile_int[j] = dg_ti.xi_im - rg_ti.xi_im
        gx_tile_int_err[j] = np.sqrt(np.maximum(dg_ti.varxi + rg_ti.varxi, 1e-18))
        del sc_ti, dg_ti, rg_ti
        gc.collect()

        log(f"  Completed S{j + 1} baseline JK + PSF + tile-edge + fp-edge + 5 splits", t0)

    # Compute 48-patch JK covariance across all (4, nb) = 80 elements
    jk_flat = gx_jk_patches.reshape(n_patches, -1)
    jk_mean = jk_flat.mean(axis=0, keepdims=True)
    jk_cov = ((n_patches - 1.0) / n_patches) * ((jk_flat - jk_mean).T @ (jk_flat - jk_mean))

    # 6. Evaluate scale-cut scan on baseline gamma_x
    scale_cuts = [
        ("theta_ge_7_full", 7.0, 250.0),
        ("theta_7_100", 7.0, 100.0),
        ("theta_9p6_100_eft6", 9.6, 100.0),
        ("theta_10_100", 10.0, 100.0),
        ("theta_15_100", 15.0, 100.0),
        ("theta_20_100", 20.0, 100.0),
        ("theta_gt_100_large", 100.0, 250.0),
    ]
    scale_scan = {}
    for label, th_lo, th_hi in scale_cuts:
        res = evaluate_gx_null(
            gx_base, gx_err_base, theta_meas, th_lo, th_hi, jk_cov=jk_cov, n_patches=n_patches
        )
        scale_scan[label] = res
        log(
            f"  [Scale {label:20s}] diag rchi2={res['rchi2_diag']:.3f} (pte={res['pte_diag']:.4f}) | "
            f"JK-diag rchi2={res['rchi2_jk_diag']:.3f} (pte={res['pte_jk_diag']:.4f}, var_ratio={res['jk_to_shape_var_ratio_med']:.2f}x)",
            t0,
        )

    # Check dg-only vs rg-only on [7', 250'] and [10', 100']
    dg_rg_decomp = {
        "theta_ge_7_full": {
            "dg_only": evaluate_gx_null(gx_dg_only, gx_err_base, theta_meas, 7.0, 250.0),
            "rg_only": evaluate_gx_null(gx_rg_only, gx_err_base, theta_meas, 7.0, 250.0),
        },
        "theta_10_100": {
            "dg_only": evaluate_gx_null(gx_dg_only, gx_err_base, theta_meas, 10.0, 100.0),
            "rg_only": evaluate_gx_null(gx_rg_only, gx_err_base, theta_meas, 10.0, 100.0),
        },
    }

    # Check PSF cross-correlation significance & correlation with galaxy gamma_x
    ms_7_250 = (theta_meas >= 7.0) & (theta_meas <= 250.0)
    ms_10_100 = (theta_meas >= 10.0) & (theta_meas <= 100.0)
    psf_diag = {
        "gx_psf_theta_ge_7": evaluate_gx_null(gx_psf, gx_psf_err, theta_meas, 7.0, 250.0),
        "gx_psf_theta_10_100": evaluate_gx_null(gx_psf, gx_psf_err, theta_meas, 10.0, 100.0),
        "corr_gx_gal_vs_gx_psf_7_250": round(
            float(np.corrcoef(gx_base[:, ms_7_250].ravel(), gx_psf[:, ms_7_250].ravel())[0, 1]),
            4,
        ),
        "corr_gx_gal_vs_gx_psf_10_100": round(
            float(np.corrcoef(gx_base[:, ms_10_100].ravel(), gx_psf[:, ms_10_100].ravel())[0, 1]),
            4,
        ),
        "max_abs_gx_psf_7_250": round(float(np.max(np.abs(gx_psf[:, ms_7_250]))), 7),
        "max_abs_gt_psf_7_250": round(float(np.max(np.abs(gt_psf[:, ms_7_250]))), 7),
        "rms_gx_psf_7_250": round(float(np.sqrt(np.mean(gx_psf[:, ms_7_250] ** 2))), 7),
        "rms_gx_gal_7_250": round(float(np.sqrt(np.mean(gx_base[:, ms_7_250] ** 2))), 7),
    }
    log(
        f"  [PSF check] corr(gx_gal, gx_psf)={psf_diag['corr_gx_gal_vs_gx_psf_7_250']:+.3f}, "
        f"rms(gx_psf)={psf_diag['rms_gx_psf_7_250']:.2e} vs rms(gx_gal)={psf_diag['rms_gx_gal_7_250']:.2e}",
        t0,
    )

    # Check tile-edge and footprint-edge masking
    edge_tests = {
        "tile_interior_sources": {
            "theta_ge_7_full": evaluate_gx_null(gx_tile_int, gx_tile_int_err, theta_meas, 7.0, 250.0),
            "theta_10_100": evaluate_gx_null(gx_tile_int, gx_tile_int_err, theta_meas, 10.0, 100.0),
            "kept_source_frac": round(float(tile_int_mask.mean()), 4),
        },
        "footprint_interior_lenses": {
            "theta_ge_7_full": evaluate_gx_null(gx_fp_int, gx_fp_int_err, theta_meas, 7.0, 250.0),
            "theta_10_100": evaluate_gx_null(gx_fp_int, gx_fp_int_err, theta_meas, 10.0, 100.0),
            "kept_lens_frac": round(float(l_interior_mask.mean()), 4),
        },
    }
    log(
        f"  [Tile-edge trim] [7',250'] rchi2={edge_tests['tile_interior_sources']['theta_ge_7_full']['rchi2_diag']:.3f} | "
        f"[10',100'] rchi2={edge_tests['tile_interior_sources']['theta_10_100']['rchi2_diag']:.3f}",
        t0,
    )
    log(
        f"  [Footprint-edge trim] [7',250'] rchi2={edge_tests['footprint_interior_lenses']['theta_ge_7_full']['rchi2_diag']:.3f} | "
        f"[10',100'] rchi2={edge_tests['footprint_interior_lenses']['theta_10_100']['rchi2_diag']:.3f}",
        t0,
    )

    # 7. Summarize High/low systematics splits on gamma_x (already computed per source bin!)
    sys_splits = {}
    for sname, (med, _, _, _, _) in split_cats.items():
        gx_hi = split_arrays[sname]["gx_hi"]
        err_hi = split_arrays[sname]["err_hi"]
        gx_lo = split_arrays[sname]["gx_lo"]
        err_lo = split_arrays[sname]["err_lo"]
        dgx = gx_hi - gx_lo
        edgx = np.sqrt(err_hi**2 + err_lo**2)
        sys_splits[sname] = {
            "median_split": round(med, 5),
            "high_7_250": evaluate_gx_null(gx_hi, err_hi, theta_meas, 7.0, 250.0),
            "low_7_250": evaluate_gx_null(gx_lo, err_lo, theta_meas, 7.0, 250.0),
            "diff_7_250": evaluate_gx_null(dgx, edgx, theta_meas, 7.0, 250.0),
            "high_10_100": evaluate_gx_null(gx_hi, err_hi, theta_meas, 10.0, 100.0),
            "low_10_100": evaluate_gx_null(gx_lo, err_lo, theta_meas, 10.0, 100.0),
            "diff_10_100": evaluate_gx_null(dgx, edgx, theta_meas, 10.0, 100.0),
        }
        log(
            f"  [Split {sname:12s}] [7',250'] hi={sys_splits[sname]['high_7_250']['rchi2_diag']:.2f}, "
            f"lo={sys_splits[sname]['low_7_250']['rchi2_diag']:.2f}, diff={sys_splits[sname]['diff_7_250']['rchi2_diag']:.2f} "
            f"(pte={sys_splits[sname]['diff_7_250']['pte_diag']:.3f}) | "
            f"[10',100'] diff={sys_splits[sname]['diff_10_100']['rchi2_diag']:.2f} (pte={sys_splits[sname]['diff_10_100']['pte_diag']:.3f})",
            t0,
        )

    # 8. Save full forensics JSON (strictly B-mode & PSF only — ZERO unblinded cosmology!)
    out = {
        "sample": "L5_unwise_bright (m22p7_snr8_dopt15_q70)",
        "n_lenses": int(n_l),
        "n_patches_jk": int(n_patches),
        "theta_arcmin": theta_meas.round(4).tolist(),
        "gx_base": gx_base.round(8).tolist(),
        "gx_err_diag": gx_err_base.round(8).tolist(),
        "gx_err_jk_diag": np.sqrt(np.maximum(np.diag(jk_cov), 1e-18)).reshape(4, nb).round(8).tolist(),
        "gx_psf": gx_psf.round(8).tolist(),
        "gt_psf": gt_psf.round(8).tolist(),
        "gx_psf_err": gx_psf_err.round(8).tolist(),
        "scale_cut_scan": scale_scan,
        "dg_vs_rg_decomp": dg_rg_decomp,
        "psf_diagnostics": psf_diag,
        "edge_masking_tests": edge_tests,
        "systematics_splits": sys_splits,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = DATA_DIR / "wave13_l5_bright_bmode_forensics.json"
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved {out_path}", t0)


if __name__ == "__main__":
    main()
