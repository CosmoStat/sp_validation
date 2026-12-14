#!/usr/bin/env python3
"""Strictly blinded real-data UNIONS v2.0.0 x LSx v0.92 size-split GGL IA test.

Tests the Wave 1 & Wave 2 prediction that splitting UNIONS blue sources by physical
size around R_e ~ 4.6 kpc detects the blue-source IA sign reversal while cancelling
cosmology and lens galaxy bias.

STRICT BLINDING WALL:
- Individual unblinded gamma_t(theta) vectors for large, small, or combined samples
  are NEVER written to disk, printed, or logged.
- Only cosmology-cancelling differences (Delta gamma_t = gamma_t^large - alpha * gamma_t^small),
  ratios (gamma_t^large / gamma_t^small), cross-component null tests (gamma_x),
  boost factors B(theta), and zero-shear sample diagnostics are saved.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import treecorr
from astropy.io import fits
from scipy.integrate import cumulative_trapezoid

SHAPE_FITS = Path(
    "/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits"
)
SIDE_TABLE = Path("/project/6001537/cmurray/leakage_by_galaxy_type/table.npz")
LSX_NZ_DIR = Path("/project/6001537/cdaley/3x2pt-first/lens/products")

# Global metacal calibration applied in calibrated-all-tiles/deliver/response.json
R_SHEAR_GLOBAL = 0.5 * (0.7573894123561368 + 0.7588652776600452)
R_SEL_GLOBAL = 0.5 * (0.028371662695342335 + 0.029087668729827716)
R_GLOBAL = R_SHEAR_GLOBAL + R_SEL_GLOBAL  # 0.786857

# Planck18 flat LCDM (matching UNIONS River 4 analysis_cosmology.json)
OM_M = 0.3153
H0_KMS_MPC = 67.36
C_KMS = 299792.458

# UNIONS NGMIX Gaussian sigma -> Tractor R_e calibration from overlap (2.8M galaxies)
SIGMA_TO_RE_RATIO = 0.45
RE_SPLIT_KPC = 4.6
TB_BLUE_CUT = 1.7

THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def build_distance_interp(z_max: float = 3.5, n_grid: int = 3501) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (z_grid, chi_Mpc, D_A_kpc) for flat LCDM."""
    z = np.linspace(0.0, z_max, n_grid)
    ez = np.sqrt(OM_M * (1.0 + z) ** 3 + (1.0 - OM_M))
    chi = (C_KMS / H0_KMS_MPC) * cumulative_trapezoid(1.0 / ez, z, initial=0.0)
    da_kpc = (chi / (1.0 + z)) * 1000.0
    return z, chi, da_kpc


def load_lens_nz() -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Load LSx v0.92 clustering/photo-z n(z) for L1..L5."""
    out = []
    for k in range(1, 6):
        d = np.load(LSX_NZ_DIR / f"nz_lens_L{k}.npz")
        zm = np.asarray(d["z_mid"], dtype=np.float64)
        # Prefer smooth photoz fit (exact match to clustering mean/width, noise-free); fallback to n
        nz = np.asarray(d["n_photoz_fit"] if "n_photoz_fit" in d else d["n"], dtype=np.float64)
        nz = np.maximum(nz, 0.0)
        area = float(np.trapezoid(nz, zm))
        if area > 0:
            nz /= area
        z_mean = float(np.trapezoid(zm * nz, zm))
        out.append((zm, nz, z_mean))
    return out


def compute_sigma_crit_inv(
    z_l: np.ndarray,
    nz_l: np.ndarray,
    z_s: np.ndarray,
    nz_s: np.ndarray,
    z_grid: np.ndarray,
    chi_grid: np.ndarray,
) -> float:
    """Compute dimensionless lensing kernel < (1+z_l) * chi_l * (chi_s - chi_l) / chi_s >."""
    chi_l = np.interp(z_l, z_grid, chi_grid)
    chi_s = np.interp(z_s, z_grid, chi_grid)
    # Outer matrix (n_l, n_s)
    dls_over_ds = np.maximum(chi_s[None, :] - chi_l[:, None], 0.0) / np.maximum(chi_s[None, :], 1e-6)
    kernel = (1.0 + z_l[:, None]) * chi_l[:, None] * dls_over_ds
    # Integrate over z_s then z_l
    int_s = np.trapezoid(kernel * nz_s[None, :], z_s, axis=1)
    return float(np.trapezoid(int_s * nz_l, z_l))


def weighted_quantiles(x: np.ndarray, w: np.ndarray, qs: tuple[float, ...] = (0.16, 0.50, 0.84)) -> list[float]:
    if len(x) == 0:
        return [float("nan")] * len(qs)
    if len(x) > 500_000:
        step = max(len(x) // 500_000, 1)
        x = x[::step]
        w = w[::step]
    order = np.argsort(x)
    xs = x[order]
    cw = np.cumsum(w[order], dtype=np.float64)
    cw /= cw[-1]
    return [float(np.interp(q, cw, xs)) for q in qs]


def compute_zmatch_weights(
    zb_sm: np.ndarray,
    w_sm: np.ndarray,
    zb_lg: np.ndarray,
    w_lg: np.ndarray,
    z_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reweight small and large subsamples in fine Z_B bins to share the exact overlap p(Z_B).

    Uses target density p_target(z) = min(p_sm(z), p_lg(z)) so weights are bounded in [0, 1]
    (zero noise inflation from upweighting sparse tails).
    """
    h_sm, _ = np.histogram(zb_sm, bins=z_edges, weights=w_sm)
    h_lg, _ = np.histogram(zb_lg, bins=z_edges, weights=w_lg)
    p_sm = h_sm / max(float(h_sm.sum()), 1e-30)
    p_lg = h_lg / max(float(h_lg.sum()), 1e-30)
    p_tgt = np.minimum(p_sm, p_lg)

    fac_sm = np.where(p_sm > 0, p_tgt / np.maximum(p_sm, 1e-30), 0.0)
    fac_lg = np.where(p_lg > 0, p_tgt / np.maximum(p_lg, 1e-30), 0.0)

    idx_sm = np.clip(np.searchsorted(z_edges, zb_sm, side="right") - 1, 0, len(fac_sm) - 1)
    idx_lg = np.clip(np.searchsorted(z_edges, zb_lg, side="right") - 1, 0, len(fac_lg) - 1)
    return (w_sm * fac_sm[idx_sm]).astype(np.float64), (w_lg * fac_lg[idx_lg]).astype(np.float64)


def jk_xi_from_corr(corr: treecorr.NGCorrelation, npatch: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact leave-one-out jackknife (xi_re, xi_im, weight) matching TreeCorr cross_patch_weight='simple'."""
    nb = len(corr.xi)
    tot_re = np.zeros(nb, dtype=np.float64)
    tot_im = np.zeros(nb, dtype=np.float64)
    tot_w = np.zeros(nb, dtype=np.float64)
    ex_re = np.zeros((npatch, nb), dtype=np.float64)
    ex_im = np.zeros((npatch, nb), dtype=np.float64)
    ex_w = np.zeros((npatch, nb), dtype=np.float64)
    for (i, j), v in corr.results.items():
        w = v.weight
        re = v.xi
        im = v.xi_im
        tot_re += re
        tot_im += im
        tot_w += w
        if i == j:
            ex_re[i] += re
            ex_im[i] += im
            ex_w[i] += w
        else:
            ex_re[i] += re
            ex_im[i] += im
            ex_w[i] += w
            ex_re[j] += re
            ex_im[j] += im
            ex_w[j] += w
    w_jk = np.maximum(tot_w - ex_w, 1e-30)
    return (tot_re - ex_re) / w_jk, (tot_im - ex_im) / w_jk, w_jk


def build_source_catalog_and_diag(
    ra: np.ndarray,
    dec: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    w: np.ndarray,
    R_gal: np.ndarray,
    zb: np.ndarray,
    re_kpc: np.ndarray,
    snr: np.ndarray,
    sr: np.ndarray,
    patch_centers: np.ndarray,
    z_hist_edges: np.ndarray,
) -> tuple[treecorr.Catalog, dict]:
    """Recalibrate shear response, subtract mean additive shear, build TreeCorr Catalog + zero-shear diag."""
    w64 = w.astype(np.float64)
    pos = w64 > 0
    if not np.all(pos):
        ra, dec, e1, e2, w64 = ra[pos], dec[pos], e1[pos], e2[pos], w64[pos]
        R_gal, zb, re_kpc, snr, sr = R_gal[pos], zb[pos], re_kpc[pos], snr[pos], sr[pos]

    wsum = float(w64.sum())
    R_gamma_mean = float(np.sum(w64 * R_gal.astype(np.float64)) / wsum)
    # Undo global R_global applied in shape_catalog_tomo.fits and apply subsample response
    R_sub_eff = R_gamma_mean + R_SEL_GLOBAL
    r_scale = R_GLOBAL / R_sub_eff

    e1_cal = e1.astype(np.float64) * r_scale
    e2_cal = e2.astype(np.float64) * r_scale
    c1 = float(np.sum(w64 * e1_cal) / wsum)
    c2 = float(np.sum(w64 * e2_cal) / wsum)
    e1_cal -= c1
    e2_cal -= c2

    sigma_e = float(np.sqrt(0.5 * np.sum(w64 * (e1_cal**2 + e2_cal**2)) / wsum))

    pz_hist, _ = np.histogram(zb, bins=z_hist_edges, weights=w64, density=True)
    re_q = weighted_quantiles(re_kpc, w64)
    zb_q = weighted_quantiles(zb, w64)

    diag = {
        "n_gal": int(len(w64)),
        "sum_w": wsum,
        "R_gamma_mean": R_gamma_mean,
        "R_sub_eff": R_sub_eff,
        "r_scale_applied": r_scale,
        "c1": c1,
        "c2": c2,
        "sigma_e": sigma_e,
        "re_kpc_q16_50_84": re_q,
        "zb_mean": float(np.sum(w64 * zb.astype(np.float64)) / wsum),
        "zb_q16_50_84": zb_q,
        "snr_mean": float(np.sum(w64 * snr.astype(np.float64)) / wsum),
        "size_ratio_mean": float(np.sum(w64 * sr.astype(np.float64)) / wsum),
        "pz_hist": pz_hist,
    }

    cat = treecorr.Catalog(
        ra=ra,
        dec=dec,
        g1=e1_cal,
        g2=e2_cal,
        w=w64,
        ra_units="deg",
        dec_units="deg",
        patch_centers=patch_centers,
    )
    return cat, diag


def measure_paired_suite(
    suite_name: str,
    lens_cats: list[treecorr.Catalog],
    W_l_list: list[float],
    rcat: treecorr.Catalog,
    W_r: float,
    src_sm_list: list[treecorr.Catalog],
    src_lg_list: list[treecorr.Catalog],
    alpha_mat: np.ndarray,
    tc_ng: dict,
    npatch: int,
    t0: float,
    pair_mode: str = "grid",
) -> dict[str, np.ndarray]:
    """Measure paired small vs large GGL and return ONLY blind-safe differences, ratios, gamma_x, boosts.

    pair_mode:
      - 'grid': all 5 lens bins x len(src_sm_list) source bins -> shape (5, n_s, nb)
      - 'diagonal': lens bin k paired with src_sm_list[k] (for direct overlap / bg) -> shape (5, nb)
    """
    nb = tc_ng["nbins"]
    n_l = len(lens_cats)
    n_s = len(src_sm_list) if pair_mode == "grid" else 1

    # Precompute RG for every source catalog
    rg_sm_list = []
    rg_lg_list = []
    for idx in range(len(src_sm_list)):
        rg_sm = treecorr.NGCorrelation(**tc_ng)
        rg_sm.process(rcat, src_sm_list[idx])
        rg_lg = treecorr.NGCorrelation(**tc_ng)
        rg_lg.process(rcat, src_lg_list[idx])
        rg_sm_list.append(rg_sm)
        rg_lg_list.append(rg_lg)

    shape_mean = (n_l, n_s, nb) if pair_mode == "grid" else (n_l, nb)
    shape_jk = (n_l, n_s, npatch, nb) if pair_mode == "grid" else (n_l, npatch, nb)

    out = {
        "dgt_raw": np.zeros(shape_mean, dtype=np.float64),
        "dgt_raw_jk": np.zeros(shape_jk, dtype=np.float64),
        "dgt_zcorr": np.zeros(shape_mean, dtype=np.float64),
        "dgt_zcorr_jk": np.zeros(shape_jk, dtype=np.float64),
        "dgt_boost": np.zeros(shape_mean, dtype=np.float64),
        "dgt_boost_jk": np.zeros(shape_jk, dtype=np.float64),
        "ratio_gt": np.full(shape_mean, np.nan, dtype=np.float64),
        "ratio_gt_jk": np.full(shape_jk, np.nan, dtype=np.float64),
        "gx_sm": np.zeros(shape_mean, dtype=np.float64),
        "gx_sm_jk": np.zeros(shape_jk, dtype=np.float64),
        "gx_lg": np.zeros(shape_mean, dtype=np.float64),
        "gx_lg_jk": np.zeros(shape_jk, dtype=np.float64),
        "dgx": np.zeros(shape_mean, dtype=np.float64),
        "dgx_jk": np.zeros(shape_jk, dtype=np.float64),
        "boost_sm": np.ones(shape_mean, dtype=np.float64),
        "boost_lg": np.ones(shape_mean, dtype=np.float64),
        "theta_arcmin": np.zeros(nb, dtype=np.float64),
    }

    theta_saved = False
    gt_sign_check_positive = None

    for k in range(n_l):
        s_indices = range(len(src_sm_list)) if pair_mode == "grid" else [k]
        for j_pos, j in enumerate(s_indices):
            ng_sm = treecorr.NGCorrelation(**tc_ng)
            ng_sm.process(lens_cats[k], src_sm_list[j])
            ng_lg = treecorr.NGCorrelation(**tc_ng)
            ng_lg.process(lens_cats[k], src_lg_list[j])

            if not theta_saved:
                out["theta_arcmin"] = ng_lg.meanr.copy()
                theta_saved = True

            # Full-sample (IN MEMORY ONLY — raw gt_sm / gt_lg are NEVER stored or printed!)
            gt_sm = ng_sm.xi - rg_sm_list[j].xi
            gt_lg = ng_lg.xi - rg_lg_list[j].xi
            gx_sm = ng_sm.xi_im - rg_sm_list[j].xi_im
            gx_lg = ng_lg.xi_im - rg_lg_list[j].xi_im

            # Sign convention check on L1 x S4 (boolean only!)
            if pair_mode == "grid" and k == 0 and j == 3:
                gt_sign_check_positive = bool(np.mean(gt_lg) > 0 and np.mean(gt_sm) > 0)

            # Boost factors
            b_sm = (ng_sm.weight / max(W_l_list[k], 1e-12)) / np.maximum(
                rg_sm_list[j].weight / max(W_r, 1e-12), 1e-30
            )
            b_lg = (ng_lg.weight / max(W_l_list[k], 1e-12)) / np.maximum(
                rg_lg_list[j].weight / max(W_r, 1e-12), 1e-30
            )

            # Jackknife leave-one-out vectors (IN MEMORY ONLY for raw gt!)
            re_d_sm, im_d_sm, _ = jk_xi_from_corr(ng_sm, npatch)
            re_r_sm, im_r_sm, _ = jk_xi_from_corr(rg_sm_list[j], npatch)
            re_d_lg, im_d_lg, _ = jk_xi_from_corr(ng_lg, npatch)
            re_r_lg, im_r_lg, _ = jk_xi_from_corr(rg_lg_list[j], npatch)

            gt_sm_jk = re_d_sm - re_r_sm
            gt_lg_jk = re_d_lg - re_r_lg
            gx_sm_jk = im_d_sm - im_r_sm
            gx_lg_jk = im_d_lg - im_r_lg

            alpha = float(alpha_mat[k, j]) if pair_mode == "grid" else float(alpha_mat[k])

            # Store ONLY blind-safe quantities
            idx_m = (k, j_pos) if pair_mode == "grid" else (k,)
            out["dgt_raw"][idx_m] = gt_lg - gt_sm
            out["dgt_raw_jk"][idx_m] = gt_lg_jk - gt_sm_jk
            out["dgt_zcorr"][idx_m] = gt_lg - alpha * gt_sm
            out["dgt_zcorr_jk"][idx_m] = gt_lg_jk - alpha * gt_sm_jk
            out["dgt_boost"][idx_m] = b_lg * gt_lg - alpha * b_sm * gt_sm
            out["dgt_boost_jk"][idx_m] = b_lg[None, :] * gt_lg_jk - alpha * b_sm[None, :] * gt_sm_jk

            safe = np.abs(gt_sm) > 1e-7
            r_mean = np.full(nb, np.nan, dtype=np.float64)
            r_mean[safe] = gt_lg[safe] / gt_sm[safe]
            out["ratio_gt"][idx_m] = r_mean

            safe_jk = np.abs(gt_sm_jk) > 1e-7
            r_jk = np.full((npatch, nb), np.nan, dtype=np.float64)
            r_jk[safe_jk] = gt_lg_jk[safe_jk] / gt_sm_jk[safe_jk]
            out["ratio_gt_jk"][idx_m] = r_jk

            out["gx_sm"][idx_m] = gx_sm
            out["gx_sm_jk"][idx_m] = gx_sm_jk
            out["gx_lg"][idx_m] = gx_lg
            out["gx_lg_jk"][idx_m] = gx_lg_jk
            out["dgx"][idx_m] = gx_lg - gx_sm
            out["dgx_jk"][idx_m] = gx_lg_jk - gx_sm_jk
            out["boost_sm"][idx_m] = b_sm
            out["boost_lg"][idx_m] = b_lg

            # Explicitly discard raw gt references
            del gt_sm, gt_lg, gt_sm_jk, gt_lg_jk
        log(f"  [{suite_name}] Finished lens bin L{k+1}/{n_l}", t0)

    if gt_sign_check_positive is not None:
        out["gt_sign_L1S4_positive"] = np.array(gt_sign_check_positive, dtype=bool)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lenses",
        type=Path,
        default=Path("/scratch/cmurray/unions_size_split_ia/lsx_lenses.npz"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/project/6001537/cmurray/unions_size_split_ia/results"),
    )
    parser.add_argument("--npatch", type=int, default=100)
    parser.add_argument("--nbins", type=int, default=12)
    parser.add_argument("--min-sep", type=float, default=2.5)
    parser.add_argument("--max-sep", type=float, default=250.0)
    parser.add_argument("--bin-slop", type=float, default=0.25)
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Starting strictly blinded size-split GGL measurement (THREADS={THREADS}, npatch={args.npatch})", t0)

    # 1) Load LSx lenses + randoms and define shared K-means patch centers
    d_l = np.load(args.lenses)
    ra_l, dec_l, w_l, bin_l = d_l["ra"], d_l["dec"], d_l["w"], d_l["bin"]
    ran_ra, ran_dec = d_l["ran_ra"], d_l["ran_dec"]
    rng = np.random.default_rng(12345)
    sub_idx = rng.choice(len(ran_ra), size=min(500_000, len(ran_ra)), replace=False)
    c_patch = treecorr.Catalog(
        ra=ran_ra[sub_idx],
        dec=ran_dec[sub_idx],
        ra_units="deg",
        dec_units="deg",
        npatch=args.npatch,
        rng=rng,
    )
    patch_centers = c_patch.patch_centers
    del c_patch
    log(f"Built {args.npatch} shared K-means patch centers across UNIONS x LSx footprint.", t0)

    rcat = treecorr.Catalog(
        ra=ran_ra, dec=ran_dec, ra_units="deg", dec_units="deg", patch_centers=patch_centers
    )
    W_r = float(len(ran_ra))
    lens_cats = []
    W_l_list = []
    for k in range(5):
        mk = bin_l == k
        lens_cats.append(
            treecorr.Catalog(
                ra=ra_l[mk],
                dec=dec_l[mk],
                w=w_l[mk],
                ra_units="deg",
                dec_units="deg",
                patch_centers=patch_centers,
            )
        )
        W_l_list.append(float(np.sum(w_l[mk], dtype=np.float64)))
    log(f"Built 5 LSx lens catalogs (N={[int((bin_l==k).sum()) for k in range(5)]}).", t0)
    del d_l, ra_l, dec_l, w_l, bin_l, ran_ra, ran_dec

    # 2) Load UNIONS v2.0.0 tomographic shapes in sequential 10M-row chunks (1 pass, fast Lustre I/O)
    log(f"Loading {SHAPE_FITS} in 10M-row chunks...", t0)
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        n_total = int(hdul[1].header["NAXIS2"])
        d = hdul[1].data
        sel_tomo = np.zeros(n_total, dtype=bool)
        ra_chunks, dec_chunks, e1_chunks, e2_chunks = [], [], [], []
        w_chunks, sr_chunks, snr_chunks, tbin_chunks = [], [], [], []
        chunk_sz = 10_000_000
        for i0 in range(0, n_total, chunk_sz):
            i1 = min(i0 + chunk_sz, n_total)
            ch = d[i0:i1]
            tb_c = np.asarray(ch["TOM_BIN_ID"], dtype=np.int8)
            m_c = tb_c >= 1
            sel_tomo[i0:i1] = m_c
            if np.any(m_c):
                ra_chunks.append(np.asarray(ch["RA"][m_c], dtype=np.float32))
                dec_chunks.append(np.asarray(ch["Dec"][m_c], dtype=np.float32))
                e1_chunks.append(np.asarray(ch["e1"][m_c], dtype=np.float32))
                e2_chunks.append(np.asarray(ch["e2"][m_c], dtype=np.float32))
                w_chunks.append(np.asarray(ch["w_des"][m_c], dtype=np.float32))
                sr_chunks.append(np.asarray(ch["SIZE_RATIO"][m_c], dtype=np.float32))
                snr_chunks.append(np.asarray(ch["SNR"][m_c], dtype=np.float32))
                tbin_chunks.append(tb_c[m_c])
            if (i0 // chunk_sz) % 5 == 0 or i1 == n_total:
                log(f"  Read {i1:,}/{n_total:,} FITS rows ({int(sel_tomo[:i1].sum()):,} tomo)...", t0)
    ra_s = np.concatenate(ra_chunks); del ra_chunks
    dec_s = np.concatenate(dec_chunks); del dec_chunks
    e1_s = np.concatenate(e1_chunks); del e1_chunks
    e2_s = np.concatenate(e2_chunks); del e2_chunks
    w_s = np.concatenate(w_chunks); del w_chunks
    sr_s = np.concatenate(sr_chunks); del sr_chunks
    snr_s = np.concatenate(snr_chunks); del snr_chunks
    tbin_s = np.concatenate(tbin_chunks); del tbin_chunks
    log(f"Loaded {len(ra_s):,} / {n_total:,} tomographic sources (TOM_BIN_ID 1..4).", t0)

    log(f"Loading row-aligned side table {SIDE_TABLE}...", t0)
    side = np.load(SIDE_TABLE)
    assert len(side["matched"]) == n_total, f"Row count mismatch: {len(side['matched'])} vs {n_total}"
    matched = np.asarray(side["matched"][sel_tomo], dtype=bool)
    T_s = np.asarray(side["T"][sel_tomo], dtype=np.float32)
    Tpsf_s = np.asarray(side["Tpsf"][sel_tomo], dtype=np.float32)
    zb_s = np.asarray(side["zb"][sel_tomo], dtype=np.float32)
    tb_s = np.asarray(side["tb"][sel_tomo], dtype=np.float32)
    R_s = np.asarray(side["R"][sel_tomo], dtype=np.float32)
    side.close()

    # Alignment sanity check: SIZE_RATIO vs T/Tpsf
    valid_align = matched & np.isfinite(T_s) & np.isfinite(Tpsf_s) & (T_s > 0) & (Tpsf_s > 0)
    corr_sr = float(np.corrcoef(sr_s[valid_align][::100], (T_s[valid_align] / Tpsf_s[valid_align])[::100])[0, 1])
    log(
        f"Side table matched fraction on tomo sources: {matched.mean():.5f}; "
        f"corr(SIZE_RATIO, T/Tpsf) = {corr_sr:.4f}",
        t0,
    )
    assert corr_sr > 0.7, f"Unexpectedly low SIZE_RATIO vs T/Tpsf correlation: {corr_sr}"

    # Filter to valid galaxies with finite size, photo-z, type, and response
    valid = (
        matched
        & np.isfinite(T_s)
        & (T_s > 0)
        & np.isfinite(zb_s)
        & (zb_s > 0.01)
        & (zb_s < 3.4)
        & np.isfinite(tb_s)
        & np.isfinite(R_s)
        & (R_s > -5.0)
        & (R_s < 5.0)
        & (w_s > 0)
    )
    log(f"Valid sources after side-table QC: {valid.sum():,} / {len(ra_s):,} ({valid.mean():.4f})", t0)

    ra_s, dec_s = ra_s[valid], dec_s[valid]
    e1_s, e2_s, w_s = e1_s[valid], e2_s[valid], w_s[valid]
    sr_s, snr_s, tbin_s = sr_s[valid], snr_s[valid], tbin_s[valid]
    T_s, zb_s, tb_s, R_s = T_s[valid], zb_s[valid], tb_s[valid], R_s[valid]
    del matched, Tpsf_s, valid

    # Compute physical effective radius R_e [kpc/h] = sqrt(T/2) * D_A(Z_B)[kpc/h] * (pi/(180*3600)) / 0.45
    # Matches the exact UNIONS Wave 2 crossing fractions [0.85, 0.70, 0.53, 0.37] at R_e = 4.6 kpc/h
    # (equivalent to 6.83 physical kpc for h = 0.6736). Note that blue_med50 is scale-invariant.
    z_grid, chi_grid, da_kpc_grid = build_distance_interp()
    da_kpch = np.interp(zb_s, z_grid, da_kpc_grid * (H0_KMS_MPC / 100.0)).astype(np.float32)
    arcsec_to_rad = np.float32(np.pi / (180.0 * 3600.0))
    sigma_kpch = np.sqrt(0.5 * T_s) * arcsec_to_rad * da_kpch
    re_kpc = (sigma_kpch / np.float32(SIGMA_TO_RE_RATIO)).astype(np.float32)
    del da_kpch, sigma_kpch, T_s

    is_blue = tb_s > TB_BLUE_CUT
    is_red = ~is_blue
    log(f"Blue (T_B>{TB_BLUE_CUT}) fraction: {is_blue.mean():.4f}", t0)

    lens_nz = load_lens_nz()
    z_hist_edges = np.linspace(0.0, 2.5, 251)
    z_hist_mid = 0.5 * (z_hist_edges[:-1] + z_hist_edges[1:])
    zmatch_edges = np.linspace(0.0, 2.5, 126)  # dz = 0.02

    tc_ng = dict(
        min_sep=args.min_sep,
        max_sep=args.max_sep,
        nbins=args.nbins,
        sep_units="arcmin",
        bin_slop=args.bin_slop,
        num_threads=THREADS,
        cross_patch_weight="simple",
    )

    diagnostics: dict = {
        "alignment": {
            "n_tomo": int(len(ra_s)),
            "corr_size_ratio_T_over_Tpsf": corr_sr,
            "blue_fraction_all": float(is_blue.mean()),
        },
        "constants": {
            "R_global": R_GLOBAL,
            "R_shear_global": R_SHEAR_GLOBAL,
            "R_sel_global": R_SEL_GLOBAL,
            "re_split_kpc": RE_SPLIT_KPC,
            "tb_blue_cut": TB_BLUE_CUT,
            "sigma_to_re_ratio": SIGMA_TO_RE_RATIO,
        },
        "suites": {},
    }
    save_npz: dict[str, np.ndarray] = {}

    def save_checkpoint(tag: str) -> None:
        save_npz["z_hist_mid"] = z_hist_mid
        out_npz = args.out_dir / "size_split_measurements.npz"
        out_json = args.out_dir / "size_split_diagnostics.json"
        tmp_npz = args.out_dir / "size_split_measurements.tmp.npz"
        np.savez_compressed(tmp_npz, **save_npz)
        tmp_npz.replace(out_npz)
        out_json.write_text(json.dumps(diagnostics, indent=2) + "\n")
        log(f"Checkpointed blinded outputs after {tag} -> {out_npz}", t0)

    def run_tomo_suite(suite_name: str, colour_mask: np.ndarray, mode: str) -> None:
        log(f"=== Running tomographic suite: {suite_name} (mode={mode}) ===", t0)
        src_sm_list, src_lg_list = [], []
        suite_diag: dict = {"bins": {}, "alpha_lensing_ratio": np.ones((5, 4), dtype=np.float64).tolist()}
        alpha_mat = np.ones((5, 4), dtype=np.float64)

        for b in range(1, 5):
            mb = (tbin_s == b) & colour_mask
            if mode == "re46" or mode == "re46_zmatch":
                split_val = RE_SPLIT_KPC
            elif mode == "med50":
                split_val = weighted_quantiles(re_kpc[mb], w_s[mb].astype(np.float64), (0.50,))[0]
            else:
                raise ValueError(mode)

            m_sm = mb & (re_kpc < split_val)
            m_lg = mb & (re_kpc >= split_val)

            w_sm = w_s[m_sm].astype(np.float64)
            w_lg = w_s[m_lg].astype(np.float64)
            if mode == "re46_zmatch":
                w_sm, w_lg = compute_zmatch_weights(zb_s[m_sm], w_sm, zb_s[m_lg], w_lg, zmatch_edges)

            cat_sm, d_sm = build_source_catalog_and_diag(
                ra_s[m_sm], dec_s[m_sm], e1_s[m_sm], e2_s[m_sm], w_sm,
                R_s[m_sm], zb_s[m_sm], re_kpc[m_sm], snr_s[m_sm], sr_s[m_sm],
                patch_centers, z_hist_edges,
            )
            cat_lg, d_lg = build_source_catalog_and_diag(
                ra_s[m_lg], dec_s[m_lg], e1_s[m_lg], e2_s[m_lg], w_lg,
                R_s[m_lg], zb_s[m_lg], re_kpc[m_lg], snr_s[m_lg], sr_s[m_lg],
                patch_centers, z_hist_edges,
            )
            src_sm_list.append(cat_sm)
            src_lg_list.append(cat_lg)

            # Lensing kernel ratio alpha[k, b-1] = <Sigma_crit^-1>_lg / <Sigma_crit^-1>_sm
            pz_sm = d_sm.pop("pz_hist")
            pz_lg = d_lg.pop("pz_hist")
            save_npz[f"{suite_name}_S{b}_pz_sm"] = pz_sm
            save_npz[f"{suite_name}_S{b}_pz_lg"] = pz_lg
            for k in range(5):
                zl, nzl, _ = lens_nz[k]
                k_sm = compute_sigma_crit_inv(zl, nzl, z_hist_mid, pz_sm, z_grid, chi_grid)
                k_lg = compute_sigma_crit_inv(zl, nzl, z_hist_mid, pz_lg, z_grid, chi_grid)
                alpha_mat[k, b - 1] = k_lg / k_sm if k_sm > 1e-12 else 1.0

            w_tot = d_sm["sum_w"] + d_lg["sum_w"]
            suite_diag["bins"][f"S{b}"] = {
                "split_kpc": float(split_val),
                "w_frac_small": float(d_sm["sum_w"] / max(w_tot, 1e-30)),
                "small": d_sm,
                "large": d_lg,
            }
            log(
                f"  [{suite_name}] S{b}: split={split_val:.2f} kpc, "
                f"f_sm={d_sm['sum_w']/max(w_tot,1e-30):.3f}, "
                f"R_sm={d_sm['R_gamma_mean']:.4f}, R_lg={d_lg['R_gamma_mean']:.4f}, "
                f"dz_med={d_lg['zb_q16_50_84'][1]-d_sm['zb_q16_50_84'][1]:+.4f}",
                t0,
            )

        suite_diag["alpha_lensing_ratio"] = alpha_mat.tolist()
        diagnostics["suites"][suite_name] = suite_diag

        res = measure_paired_suite(
            suite_name, lens_cats, W_l_list, rcat, W_r, src_sm_list, src_lg_list,
            alpha_mat, tc_ng, args.npatch, t0, pair_mode="grid",
        )
        for key, val in res.items():
            save_npz[f"{suite_name}__{key}"] = val
        del src_sm_list, src_lg_list, res
        gc.collect()
        save_checkpoint(suite_name)

    # Run tomographic suites A-E
    run_tomo_suite("blue_re46", is_blue, "re46")
    run_tomo_suite("blue_med50", is_blue, "med50")
    run_tomo_suite("blue_re46_zmatch", is_blue, "re46_zmatch")
    run_tomo_suite("all_re46", np.ones(len(ra_s), dtype=bool), "re46")
    run_tomo_suite("red_med50", is_red, "med50")

    # Suite F: Direct photometric-overlap IA concentrator & paired high-z background control
    # Process one lens bin at a time to keep peak RAM low (<30 GB).
    for mode_f, label_f in [("overlap", "blue_overlap_zmatch"), ("bg", "blue_bg_zmatch")]:
        log(f"=== Running direct-{mode_f} suite: {label_f} ===", t0)
        f_diag: dict = {"bins": {}}
        nb = tc_ng["nbins"]
        res_f = {
            "dgt_raw": np.zeros((5, nb), dtype=np.float64),
            "dgt_raw_jk": np.zeros((5, args.npatch, nb), dtype=np.float64),
            "dgt_zcorr": np.zeros((5, nb), dtype=np.float64),
            "dgt_zcorr_jk": np.zeros((5, args.npatch, nb), dtype=np.float64),
            "dgt_boost": np.zeros((5, nb), dtype=np.float64),
            "dgt_boost_jk": np.zeros((5, args.npatch, nb), dtype=np.float64),
            "ratio_gt": np.full((5, nb), np.nan, dtype=np.float64),
            "ratio_gt_jk": np.full((5, args.npatch, nb), np.nan, dtype=np.float64),
            "gx_sm": np.zeros((5, nb), dtype=np.float64),
            "gx_sm_jk": np.zeros((5, args.npatch, nb), dtype=np.float64),
            "gx_lg": np.zeros((5, nb), dtype=np.float64),
            "gx_lg_jk": np.zeros((5, args.npatch, nb), dtype=np.float64),
            "dgx": np.zeros((5, nb), dtype=np.float64),
            "dgx_jk": np.zeros((5, args.npatch, nb), dtype=np.float64),
            "boost_sm": np.ones((5, nb), dtype=np.float64),
            "boost_lg": np.ones((5, nb), dtype=np.float64),
            "theta_arcmin": np.zeros(nb, dtype=np.float64),
        }
        for k in range(5):
            zl, nzl, z_mean_l = lens_nz[k]
            if mode_f == "overlap":
                m_sel = is_blue & (np.abs(zb_s - z_mean_l) < 0.08)
            else:
                m_sel = is_blue & (zb_s > z_mean_l + 0.30)
            m_sm = m_sel & (re_kpc < RE_SPLIT_KPC)
            m_lg = m_sel & (re_kpc >= RE_SPLIT_KPC)
            w_sm, w_lg = compute_zmatch_weights(
                zb_s[m_sm], w_s[m_sm].astype(np.float64),
                zb_s[m_lg], w_s[m_lg].astype(np.float64),
                zmatch_edges,
            )
            cat_sm, d_sm = build_source_catalog_and_diag(
                ra_s[m_sm], dec_s[m_sm], e1_s[m_sm], e2_s[m_sm], w_sm,
                R_s[m_sm], zb_s[m_sm], re_kpc[m_sm], snr_s[m_sm], sr_s[m_sm],
                patch_centers, z_hist_edges,
            )
            cat_lg, d_lg = build_source_catalog_and_diag(
                ra_s[m_lg], dec_s[m_lg], e1_s[m_lg], e2_s[m_lg], w_lg,
                R_s[m_lg], zb_s[m_lg], re_kpc[m_lg], snr_s[m_lg], sr_s[m_lg],
                patch_centers, z_hist_edges,
            )
            pz_sm = d_sm.pop("pz_hist")
            pz_lg = d_lg.pop("pz_hist")
            save_npz[f"{label_f}_L{k+1}_pz_sm"] = pz_sm
            save_npz[f"{label_f}_L{k+1}_pz_lg"] = pz_lg
            k_sm = compute_sigma_crit_inv(zl, nzl, z_hist_mid, pz_sm, z_grid, chi_grid)
            k_lg = compute_sigma_crit_inv(zl, nzl, z_hist_mid, pz_lg, z_grid, chi_grid)
            alpha_k = k_lg / k_sm if k_sm > 1e-12 else 1.0
            f_diag["bins"][f"L{k+1}"] = {
                "z_mean_lens": z_mean_l,
                "alpha_lensing_ratio": float(alpha_k),
                "small": d_sm,
                "large": d_lg,
            }
            sub = measure_paired_suite(
                f"{label_f}_L{k+1}",
                [lens_cats[k]],
                [W_l_list[k]],
                rcat,
                W_r,
                [cat_sm],
                [cat_lg],
                np.array([alpha_k]),
                tc_ng,
                args.npatch,
                t0,
                pair_mode="diagonal",
            )
            for key, val in sub.items():
                if key == "theta_arcmin":
                    res_f["theta_arcmin"] = val
                elif key in res_f:
                    res_f[key][k] = val[0]
            log(
                f"  [{label_f}] L{k+1} (z_l={z_mean_l:.3f}): N_sm={d_sm['n_gal']:,}, "
                f"N_lg={d_lg['n_gal']:,}, R_sm={d_sm['R_gamma_mean']:.4f}, R_lg={d_lg['R_gamma_mean']:.4f}, "
                f"alpha={alpha_k:.4f}",
                t0,
            )
            del cat_sm, cat_lg, sub
            gc.collect()
        diagnostics["suites"][label_f] = f_diag
        for key, val in res_f.items():
            save_npz[f"{label_f}__{key}"] = val
        save_checkpoint(label_f)

    log("All suites completed and checkpointed. Done!", t0)


if __name__ == "__main__":
    main()
