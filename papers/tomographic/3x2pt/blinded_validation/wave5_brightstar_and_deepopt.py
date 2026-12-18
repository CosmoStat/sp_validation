#!/usr/bin/env python3
"""River 4 Wave 5 Part B:
1) Directly test Delta Burst 4's Gaia DR3 bright-star N-S/E-W diffraction-spike (G<10)
   and ~6.5' optical ghost-ring (G<8) masks on real frostz 5b_mlp w(theta) and blinded 3x2pt.
2) Measure and validate the TRUE frostz DeepOpt quality cut (sigma_z/(1+z)<=0.035, odds>=0.7,
   matching lens_nz_calibration.json!) + multi-band mb_mlp_cv w_sys + bright-star spike mask,
   checking w(theta) chi2/dof, drop_L1..L5, full 3x2pt chi2/dof, and blinded LSx vs frostz Delta-Omega_m.

HARD BLINDING WALL:
- Applies the exact sealed Muir-style 3x2pt blind (unions-r4-3x2pt-v1) atomically in memory to gamma_t.
- Reuses already-blinded cosmic shear xi_p, xi_m from unions_3x2pt_lsx_blinded.npz.
- NEVER prints, logs, or saves unblinded gamma_t, cosmic shear, or absolute (Omega_m, S_8, sigma_8).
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
from scipy.spatial import cKDTree

jax.config.update("jax_enable_x64", True)

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
TMP_DIR = Path("/scratch/cmurray/river4_w5_tmp")
SHAPE_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")
R2_LENS_CAL_JSON = Path("/project/6001537/cmurray/holiday_watershed/river2/lens_nz_calibration.json")
sys.path.insert(0, str(Path(__file__).resolve().parent))

_wsys_spec = importlib.util.spec_from_file_location(
    "narcissus_wsys",
    "/project/6001537/cmurray/holiday_watershed/narcissus-river4/src/narcissus/wsys.py",
)
wsys = importlib.util.module_from_spec(_wsys_spec)
_wsys_spec.loader.exec_module(wsys)

from blinding import apply_blind_atomic, require_blind_stamp  # noqa: E402
from stage_p_blinded_chains import build_param_spec, make_subset_mask  # noqa: E402
from stage_v_and_cov import build_fast_surrogate_and_fisher, make_keep_flat  # noqa: E402
from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config  # noqa: E402
from wave3_verify_cov_and_chains import compute_physical_covariance, run_converged_blinded_fit  # noqa: E402
from wave4_wsys_and_measure import make_uniform_randoms, measure_gt_gx_boost, measure_w_for_weights  # noqa: E402

THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def bright_star_spike_ghost_mask(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    s_ra: np.ndarray,
    s_dec: np.ndarray,
    s_gmag: np.ndarray,
    include_ghost: bool = False,
) -> np.ndarray:
    """Return boolean mask (True = KEEP, False = MASKED) removing Delta Burst 4's
    oriented N-S / E-W MegaCam diffraction spikes/bleed trails around Gaia G<10 stars
    and optionally the 5.5'-7.5' optical ghost ring around G<8 stars."""
    ra_s = np.deg2rad(s_ra)
    dec_s = np.deg2rad(s_dec)
    s_xyz = np.column_stack([np.cos(dec_s) * np.cos(ra_s), np.cos(dec_s) * np.sin(ra_s), np.sin(dec_s)])
    tree = cKDTree(s_xyz)
    d_max = 2.0 * np.sin(0.5 * np.deg2rad(10.5 / 60.0))

    n = len(ra_deg)
    keep = np.ones(n, dtype=bool)
    chunk = 2_000_000
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        r_rad = np.deg2rad(ra_deg[i0:i1].astype(np.float64))
        d_rad = np.deg2rad(dec_deg[i0:i1].astype(np.float64))
        g_xyz = np.column_stack([np.cos(d_rad) * np.cos(r_rad), np.cos(d_rad) * np.sin(r_rad), np.sin(d_rad)])
        # Check up to 3 nearest bright stars within 10.5 arcmin
        dists, j_idx = tree.query(g_xyz, k=3, distance_upper_bound=d_max, workers=THREADS)
        bad = np.zeros(i1 - i0, dtype=bool)
        for kk in range(3):
            hit = np.isfinite(dists[:, kk]) & (j_idx[:, kk] < len(s_ra))
            if not np.any(hit):
                continue
            hi = np.flatnonzero(hit)
            js = j_idx[hi, kk]
            dra = (ra_deg[i0 + hi] - s_ra[js] + 180.0) % 360.0 - 180.0
            dx = dra * np.cos(np.deg2rad(s_dec[js])) * 60.0  # arcmin E-W
            dy = (dec_deg[i0 + hi] - s_dec[js]) * 60.0       # arcmin N-S
            gm = s_gmag[js]

            # G < 8: N-S bleed/spike ±10' x ±0.75', E-W spike ±8' x ±0.75'
            b8 = gm < 8.0
            m_spike8 = b8 & (
                ((np.abs(dx) < 0.75) & (np.abs(dy) < 10.0))
                | ((np.abs(dy) < 0.75) & (np.abs(dx) < 8.0))
            )
            # 8 <= G < 10: N-S & E-W spikes ±4.5' x ±0.50'
            b10 = ~b8
            m_spike10 = b10 & (
                ((np.abs(dx) < 0.50) & (np.abs(dy) < 4.5))
                | ((np.abs(dy) < 0.50) & (np.abs(dx) < 4.5))
            )
            m_hit = m_spike8 | m_spike10
            if include_ghost:
                rad = np.hypot(dx, dy)
                m_hit = m_hit | (b8 & (rad >= 5.5) & (rad <= 7.5))
            bad[hi] |= m_hit
        keep[i0:i1] = ~bad
    return keep


def eval_w_and_3x2pt(
    label: str,
    w_arr: np.ndarray,
    gt_blinded: np.ndarray,
    blinded_xip: np.ndarray,
    blinded_xim: np.ndarray,
    area_eff: float,
    n_bar: list[float],
    eng_fr: ThreeByTwoEngine,
    eng_lsx: ThreeByTwoEngine,
    dv_lsx: dict[str, np.ndarray],
    cov_lsx: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
    ref_om_lsx: float,
    ref_s8_lsx: float,
    t0: float,
) -> dict:
    """Run strictly blinded w(theta)-only, full 3x2pt, and drop_L1..L5 on a measured frostz vector."""
    dv_b = {"xi_p": blinded_xip, "xi_m": blinded_xim, "gt": gt_blinded, "w": w_arr}
    masks_eft = build_scale_cut_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, "eft_1loop")
    fid = cfg["fiducial_cosmology"]
    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    cov_tot = compute_physical_covariance(
        eng_fr, fid["omega_m"], fid["S_8"], np.asarray(eng_fr.lens_meta["b1_fid"]),
        area_cs_deg2=area_cs, area_lens_deg2=area_eff, area_overlap_deg2=min(area_cs, area_eff),
        n_lens_arcmin2_override=n_bar, include_ssc=True, include_cng=True,
    )["cov_total"]

    fid_r = run_converged_blinded_fit(eng_fr, dv_b, masks_eft, cov_tot, cfg, rng, variant="fiducial", n_steps=8000)
    m_w = {k: (v.copy() if k == "w" else np.zeros_like(v)) for k, v in masks_eft.items()}
    w_r = run_converged_blinded_fit(eng_fr, dv_b, m_w, cov_tot, cfg, rng, variant="fiducial", max_gn=3, n_steps=4000, init_center=fid_r["center"])

    all_t = {k: np.ones_like(v, dtype=bool) for k, v in masks_eft.items()}
    pnames, _, psig, _, _ = build_param_spec(eng_fr, cfg, "fiducial")
    _, J_all, _, _, _, _, _ = build_fast_surrogate_and_fisher(
        eng_fr, all_t, np.eye(cov_tot.shape[0]), fid_r["center"], pnames, psig, use_eft=True
    )
    piv = np.array([0.0 if not np.isfinite(psig[p]) else 1.0 / (psig[p] ** 2) for p in pnames])
    drops = {}
    for sub in ("drop_L1", "drop_L2", "drop_L3", "drop_L4", "drop_L5"):
        m_sub = make_subset_mask(masks_eft, sub, eng_fr.theta_arcmin)
        r_sub = run_converged_blinded_fit(eng_fr, dv_b, m_sub, cov_tot, cfg, rng, variant="fiducial", max_gn=2, n_steps=6000, init_center=fid_r["center"])
        k_sub = make_keep_flat(m_sub)
        P_sub = np.linalg.inv(J_all[k_sub].T @ np.linalg.solve(cov_tot[np.ix_(k_sub, k_sub)], J_all[k_sub]) + np.diag(piv))
        sd = float(np.sqrt(max(float(P_sub[1, 1] - fid_r["P_cov"][1, 1]), 1e-8)))
        drops[sub] = {
            "dS8_sigma_diff": round(float(r_sub["mean"][1] - fid_r["mean"][1]) / sd, 3),
            "chi2_map": round(r_sub["chi2_map"], 2),
            "pte": round(r_sub["pte_analytic"], 4),
        }

    out = {
        "label": label,
        "area_eff_deg2": round(area_eff, 2),
        "n_bar_arcmin2": [round(x, 5) for x in n_bar],
        "w_100arcmin": [round(float(w_arr[k, -3]), 5) for k in range(5)],
        "w_only_chi2": round(w_r["chi2_map"], 2),
        "w_only_dof": round(w_r["dof_eff"], 1),
        "w_only_rchi2": round(w_r["chi2_map"] / w_r["dof_eff"], 3),
        "w_only_pte": round(w_r["pte_analytic"], 4),
        "chi2_3x2": round(fid_r["chi2_map"], 2),
        "dof_3x2": round(fid_r["dof_eff"], 1),
        "rchi2_3x2": round(fid_r["chi2_map"] / fid_r["dof_eff"], 3),
        "pte_3x2": round(fid_r["pte_analytic"], 4),
        "rhat_max": round(fid_r["rhat_max"], 4),
        "sigma_S8": round(float(fid_r["std"][1]), 4),
        "sigma_Om": round(float(fid_r["std"][0]), 4),
        "dS8_vs_lsx": round(float(fid_r["mean"][1]) - ref_s8_lsx, 4),
        "dOm_vs_lsx": round(float(fid_r["mean"][0]) - ref_om_lsx, 4),
        "drops": drops,
    }
    log(
        f"  [{label:22s}] w rchi2={out['w_only_rchi2']:.3f} (p={out['w_only_pte']:.4f}) | "
        f"3x2 rchi2={out['rchi2_3x2']:.3f} (p={out['pte_3x2']:.3f}) | "
        f"drop_L2={drops['drop_L2']['dS8_sigma_diff']:+.2f}s, drop_L5={drops['drop_L5']['dS8_sigma_diff']:+.2f}s | "
        f"dOm_vs_lsx={out['dOm_vs_lsx']:+.4f}, sig(S8)={out['sigma_S8']:.4f}",
        t0,
    )
    return out


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261215)
    cfg = load_analysis_config()
    tb = cfg["survey"]["theta_binning"]
    nb = int(tb["nbins"])

    # Load blind stamps & already-blinded cosmic shear
    lsx_stamp = json.loads((DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text())
    require_blind_stamp(lsx_stamp)
    dl = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    blinded_xip = np.asarray(dl["xi_p"], dtype=np.float64)
    blinded_xim = np.asarray(dl["xi_m"], dtype=np.float64)
    dv_lsx = {k: np.asarray(dl[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    cov_lsx = np.asarray(np.load(DATA_DIR / "covariances_lsx_w3.npz")["cov_total_full"], dtype=np.float64)

    # Compute LSx blinded reference mean (internal only, never printed!)
    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    masks_lsx = build_scale_cut_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, "eft_1loop")
    lsx_fid = run_converged_blinded_fit(eng_lsx, dv_lsx, masks_lsx, cov_lsx, cfg, rng, variant="fiducial", n_steps=6000)
    ref_om_lsx, ref_s8_lsx = float(lsx_fid["mean"][0]), float(lsx_fid["mean"][1])

    # Load frostz engine with River 3 Wave 2 alpha_flux AND fixed sigma_dz_total
    alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    alpha_flux = [float(b["alpha_mag_flux"]) for b in alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]
    cal = json.loads(R2_LENS_CAL_JSON.read_text())
    dz_tot_sigs = [float(b["sigma_dz_total"]) for b in cal["som_calibration"]["frostz_DeepOpt_5bin"]]

    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr.lens_meta["alpha_mag"] = list(alpha_flux)
    eng_fr.lens_meta["dz_sigma"] = list(dz_tot_sigs)

    # Atomic Muir blind shift for frostz gamma_t (using exact sealed unions-r4-3x2pt-v1)
    zeros_dv = {
        "xi_p": np.zeros_like(blinded_xip),
        "xi_m": np.zeros_like(blinded_xim),
        "gt": np.zeros((5, 4, nb), dtype=np.float64),
        "w": np.zeros((5, nb), dtype=np.float64),
    }
    masks_fr_eft = build_scale_cut_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, "eft_1loop")
    shift_dv, blind_stamp = apply_blind_atomic(zeros_dv, eng_fr, masks_fr_eft)
    shift_gt = np.asarray(shift_dv["gt"], dtype=np.float64)
    log(f"Loaded sealed blind shift (blind_id={blind_stamp['BLIND_ID']}).", t0)

    # Load multi-band SP HDF5 and Gaia DR3 G<10 stars
    with h5py.File(HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5", "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp_mat = hf["features"][:].astype(np.float64)
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]

    pix_5b = fp_pix[clean_5b]
    n_5b = len(pix_5b)
    pix_area = hp.nside2pixarea(1024, degrees=True)
    area_5b = float(n_5b * pix_area)
    X_5b, _, _ = wsys.standardize_features(all_sp_mat[clean_5b])
    fold_5b = wsys.assign_spatial_folds(pix_5b, nside_in=1024, nside_patch=8, n_folds=5, seed=20261214)
    f5b_col = all_sp_mat[clean_5b, feat_names.index("f_5b")]

    gaia = np.load(TMP_DIR / "gaia_dr3_g10_unions.npz")
    s_ra, s_dec, s_gmag = gaia["ra"], gaia["dec"], gaia["gmag"]
    log(f"Loaded {len(s_ra):,} Gaia DR3 G<10 stars and clean_5b ({n_5b:,} pix, {area_5b:.1f} deg^2).", t0)

    # Load extracted frostz rows and map RA/Dec from SHAPE_FITS (NO shear columns!)
    prep = np.load(TMP_DIR / "frostz_w5_rows.npz")
    fr_rows = prep["rows"]
    fr_bin = prep["bin"]
    fr_deep = prep["is_deepopt"].astype(bool)

    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        ra_full = np.asarray(d["RA"], dtype=np.float32)
        dec_full = np.asarray(d["Dec"], dtype=np.float32)
        fr_ra = ra_full[fr_rows]
        fr_dec = dec_full[fr_rows]
        del ra_full, dec_full
    gc.collect()

    # Map to clean_5b pixels
    fr_pix = hp.ang2pix(1024, fr_ra.astype(np.float64), fr_dec.astype(np.float64), lonlat=True)
    idx_5b_raw = np.searchsorted(pix_5b, fr_pix)
    in_5b = (idx_5b_raw < n_5b) & (pix_5b[np.minimum(idx_5b_raw, n_5b - 1)] == fr_pix)
    ra_5b = fr_ra[in_5b]
    dec_5b = fr_dec[in_5b]
    bin_5b = fr_bin[in_5b]
    deep_5b = fr_deep[in_5b]
    idx_5b = idx_5b_raw[in_5b].astype(np.int32)
    del fr_ra, fr_dec, fr_bin, fr_deep, fr_pix, idx_5b_raw, in_5b
    gc.collect()
    log(f"Mapped clean_5b lenses: all={len(ra_5b):,}, DeepOpt={int(deep_5b.sum()):,}", t0)

    # Compute Delta Burst 4 bright-star masks on lenses AND uniform randoms
    ran_ra, ran_dec = make_uniform_randoms(pix_5b, 4_000_000, seed=20261215)
    log("Applying Delta Burst 4 bright-star masks (spikes G<10 & spikes+ghost G<8) to lenses and randoms...", t0)
    keep_l_sp = bright_star_spike_ghost_mask(ra_5b, dec_5b, s_ra, s_dec, s_gmag, include_ghost=False)
    keep_l_sg = bright_star_spike_ghost_mask(ra_5b, dec_5b, s_ra, s_dec, s_gmag, include_ghost=True)
    keep_r_sp = bright_star_spike_ghost_mask(ran_ra, ran_dec, s_ra, s_dec, s_gmag, include_ghost=False)
    keep_r_sg = bright_star_spike_ghost_mask(ran_ra, ran_dec, s_ra, s_dec, s_gmag, include_ghost=True)

    f_area_sp = float(keep_r_sp.mean())
    f_area_sg = float(keep_r_sg.mean())
    f_lens_sp = float(keep_l_sp.mean())
    f_lens_sg = float(keep_l_sg.mean())
    log(
        f"  Mask retention: spikes(G<10) randoms={100*f_area_sp:.2f}% (area lost {100*(1-f_area_sp):.2f}%), "
        f"lenses={100*f_lens_sp:.2f}% | spikes+ghost(G<8) randoms={100*f_area_sg:.2f}% (area lost {100*(1-f_area_sg):.2f}%), "
        f"lenses={100*f_lens_sg:.2f}%",
        t0,
    )

    # Fit spatial-CV mb_mlp_cv weights for (a) Wave 4 all-5b and (b) TRUE DeepOpt 5b
    def fit_mlp_5bins(b_arr, i_arr, label_tag):
        w_out = np.ones((5, n_5b), dtype=np.float64)
        for k in range(5):
            cnt_k = np.bincount(i_arr[b_arr == k], minlength=n_5b).astype(np.float64)
            res = wsys.fit_mlp_sysnet_wsys(
                cnt_k, X_5b, fold_5b, completeness=f5b_col,
                hidden_dims=(32, 16), l2=2e-4, lr=5e-3, n_epochs=25, batch_size=65536, n_ensemble=2, seed=9100 + k,
            )
            w_out[k] = res["weights"]
            log(f"  [MLP {label_tag} L{k+1}] r2_oof={res['r2_oof']:.5f}, w_std={res['w_std']:.4f}", t0)
        return w_out

    w_mlp_all = fit_mlp_5bins(bin_5b[keep_l_sp], idx_5b[keep_l_sp], "all_sp")
    m_do_sp = deep_5b & keep_l_sp
    w_mlp_deep = fit_mlp_5bins(bin_5b[m_do_sp], idx_5b[m_do_sp], "deepopt_sp")

    # Load tomographic source catalogs for blinded gamma_t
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
                ra=ra_s[mk], dec=dec_s[mk],
                g1=(e1_s[mk] - c1).astype(np.float64),
                g2=(e2_s[mk] - c2).astype(np.float64),
                w=wk, ra_units="deg", dec_units="deg",
            )
        )
    del ra_s, dec_s, e1_s, e2_s, w_s, tbin
    gc.collect()

    tc_ng = dict(min_sep=tb["min_arcmin"], max_sep=tb["max_arcmin"], nbins=nb, sep_units="arcmin", bin_slop=0.25, num_threads=THREADS)
    tc_nn = dict(min_sep=tb["min_arcmin"], max_sep=tb["max_arcmin"], nbins=nb, sep_units="arcmin", bin_slop=0.15, num_threads=THREADS)

    # Build RR and RG for spike-masked randoms and spike+ghost-masked randoms
    def build_rr_rg(r_ra, r_dec, tag):
        rc = treecorr.Catalog(ra=r_ra, dec=r_dec, ra_units="deg", dec_units="deg")
        rr = treecorr.NNCorrelation(**tc_nn)
        rr.process(rc)
        rgs = []
        for j in range(4):
            rg = treecorr.NGCorrelation(**tc_ng)
            rg.process(rc, src_cats[j])
            rgs.append(rg)
        log(f"  Built RR & RG for {tag} ({len(r_ra):,} randoms).", t0)
        return rc, rr, rgs, float(len(r_ra))

    rc_sp, rr_sp, rg_sp, Wr_sp = build_rr_rg(ran_ra[keep_r_sp], ran_dec[keep_r_sp], "spikes")
    rc_sg, rr_sg, rg_sg, Wr_sg = build_rr_rg(ran_ra[keep_r_sg], ran_dec[keep_r_sg], "spikes+ghost")

    # Measure Exp 1a: Wave 4 all-5b + bright-star spike mask
    w_all_sp = measure_w_for_weights(ra_5b[keep_l_sp], dec_5b[keep_l_sp], bin_5b[keep_l_sp], idx_5b[keep_l_sp], w_mlp_all, rc_sp, rr_sp, tc_nn, nb)
    gt_raw_sp, gx_sp, boost_sp = measure_gt_gx_boost(ra_5b[keep_l_sp], dec_5b[keep_l_sp], bin_5b[keep_l_sp], idx_5b[keep_l_sp], w_mlp_all, src_cats, rg_sp, Wr_sp, tc_ng, nb)
    gt_bl_sp = gt_raw_sp + shift_gt
    del gt_raw_sp

    # Measure Exp 1b: Wave 4 all-5b + bright-star spike + 6.5' ghost-ring mask
    w_all_sg = measure_w_for_weights(ra_5b[keep_l_sg], dec_5b[keep_l_sg], bin_5b[keep_l_sg], idx_5b[keep_l_sg], w_mlp_all, rc_sg, rr_sg, tc_nn, nb)
    gt_raw_sg, gx_sg, boost_sg = measure_gt_gx_boost(ra_5b[keep_l_sg], dec_5b[keep_l_sg], bin_5b[keep_l_sg], idx_5b[keep_l_sg], w_mlp_all, src_cats, rg_sg, Wr_sg, tc_ng, nb)
    gt_bl_sg = gt_raw_sg + shift_gt
    del gt_raw_sg

    # Measure Exp 2: TRUE DeepOpt (sigma_z/(1+z)<=0.035, odds>=0.7) + mb_mlp_cv + bright-star spike mask
    w_do_sp = measure_w_for_weights(ra_5b[m_do_sp], dec_5b[m_do_sp], bin_5b[m_do_sp], idx_5b[m_do_sp], w_mlp_deep, rc_sp, rr_sp, tc_nn, nb)
    gt_raw_do, gx_do, boost_do = measure_gt_gx_boost(ra_5b[m_do_sp], dec_5b[m_do_sp], bin_5b[m_do_sp], idx_5b[m_do_sp], w_mlp_deep, src_cats, rg_sp, Wr_sp, tc_ng, nb)
    gt_bl_do = gt_raw_do + shift_gt
    del gt_raw_do

    # Save strictly blinded DeepOpt data vector + stamp
    np.savez_compressed(
        DATA_DIR / "unions_3x2pt_frostz_w5_deepopt_blinded.npz",
        xi_p=blinded_xip, xi_m=blinded_xim, gt=gt_bl_do, w=w_do_sp,
        gx=gx_do, boost=boost_do, theta_arcmin=eng_fr.theta_arcmin,
        blind_id=blind_stamp["BLIND_ID"],
    )
    (DATA_DIR / "unions_3x2pt_frostz_w5_deepopt_blinded.stamp.json").write_text(json.dumps(blind_stamp, indent=2))

    # Evaluate all 3 experiments strictly blindly
    area_sp = area_5b * f_area_sp
    area_sg = area_5b * f_area_sg
    nbar_all_sp = [float((bin_5b[keep_l_sp] == k).sum() / (area_sp * 3600.0)) for k in range(5)]
    nbar_all_sg = [float((bin_5b[keep_l_sg] == k).sum() / (area_sg * 3600.0)) for k in range(5)]
    nbar_do_sp = [float((bin_5b[m_do_sp] == k).sum() / (area_sp * 3600.0)) for k in range(5)]

    res_sp = eval_w_and_3x2pt("5b_all_plus_spikes", w_all_sp, gt_bl_sp, blinded_xip, blinded_xim, area_sp, nbar_all_sp, eng_fr, eng_lsx, dv_lsx, cov_lsx, cfg, rng, ref_om_lsx, ref_s8_lsx, t0)
    res_sg = eval_w_and_3x2pt("5b_all_spikes_ghost", w_all_sg, gt_bl_sg, blinded_xip, blinded_xim, area_sg, nbar_all_sg, eng_fr, eng_lsx, dv_lsx, cov_lsx, cfg, rng, ref_om_lsx, ref_s8_lsx, t0)
    res_do = eval_w_and_3x2pt("5b_true_deepopt_spikes", w_do_sp, gt_bl_do, blinded_xip, blinded_xim, area_sp, nbar_do_sp, eng_fr, eng_lsx, dv_lsx, cov_lsx, cfg, rng, ref_om_lsx, ref_s8_lsx, t0)

    sel_audit = json.loads((TMP_DIR / "frostz_w5_selection_audit.json").read_text())
    out = {
        "blind_id": blind_stamp["BLIND_ID"],
        "blind_sha256": blind_stamp["BLIND_SHA256"],
        "gaia_stars_g10": int(len(s_ra)),
        "gaia_stars_g8": int((s_gmag < 8.0).sum()),
        "mask_retention": {
            "spikes_g10_area_kept_pct": round(100.0 * f_area_sp, 3),
            "spikes_g10_area_lost_pct": round(100.0 * (1.0 - f_area_sp), 3),
            "spikes_g10_lens_kept_pct": round(100.0 * f_lens_sp, 3),
            "spikes_ghost_area_kept_pct": round(100.0 * f_area_sg, 3),
            "spikes_ghost_area_lost_pct": round(100.0 * (1.0 - f_area_sg), 3),
            "spikes_ghost_lens_kept_pct": round(100.0 * f_lens_sg, 3),
        },
        "selection_mismatch_audit": sel_audit,
        "experiments": {
            "5b_all_plus_spikes": res_sp,
            "5b_all_spikes_ghost": res_sg,
            "5b_true_deepopt_spikes": res_do,
        },
        "wall_time_s": round(time.time() - t0, 1),
    }
    (DATA_DIR / "wave5_brightstar_and_deepopt.json").write_text(json.dumps(out, indent=2))
    log(f"Saved {DATA_DIR / 'wave5_brightstar_and_deepopt.json'} in {time.time()-t0:.1f}s.", t0)


if __name__ == "__main__":
    main()
