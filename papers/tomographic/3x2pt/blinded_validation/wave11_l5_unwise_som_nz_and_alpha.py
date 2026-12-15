#!/usr/bin/env python3
"""River 2 Wave 4 (Part 2B): Full 8-band SOM-reweighted `nz_som_deep` and Exact
Flux-Perturbed Magnification Slope `alpha_mag` for high-z `L5_unwise` (z in [0.80, 1.05]).

- Mode `prep-spec`: extracts `spec_unwise_learnt_mix50.parquet` + `spec_learnt_mix50.parquet`
  into $SLURM_TMPDIR/l5_spec_prep.npz (uses pyarrow).
- Mode `som-nz`: computes 8-band (`ugrizz2 + W1/W2`) SOM-reweighted `nz_som_deep`
  (10x10 primary + 8x8/12x12 resolution checks + deep-field spatial jackknife sigma_dz
  & sigma_stretch + all-val cross-check) and saves the alpha-mag candidate sample.
- Mode `alpha-mag`: runs exact `p3_deep_unwise` (+ `p2_sup_unwise:0.5` mix prior)
  PyTorch inference on 8-band fluxes perturbed by delta_kappa = +/-0.01 (+/-0.005
  linearity check) through the exact fixed L5_unwise selection thresholds.

Strictly for 3x2pt lens science (zero shear columns touched).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

BV_DIR = Path(__file__).resolve().parent
R4_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
UNWISE_ROOT = Path("/project/6001537/cmurray/highz_frostz_unwise")
ZSED_ROOT = Path("/project/6001537/cmurray/zsed_unions")

L5_Z_MIN = 0.80
L5_Z_MAX = 1.05
L5_KEEP_FRAC = 0.70


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def build_8band_color_features(
    f: np.ndarray,
    ok: np.ndarray,
    ref_mean: np.ndarray | None = None,
    ref_std: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 8-feature vector [u-g, g-r, r-i, i-z, z-z2, i-W1, W1-W2, m_i] from 8-band fluxes."""
    f = np.asarray(f, dtype=np.float64)
    ok = np.asarray(ok, dtype=bool)
    pos = ok & np.isfinite(f) & (f > 1e-4)
    mag = np.where(pos, 23.9 - 2.5 * np.log10(np.maximum(f, 1e-4)), np.nan)
    feats = np.column_stack([
        mag[:, 0] - mag[:, 1],  # u - g
        mag[:, 1] - mag[:, 2],  # g - r
        mag[:, 2] - mag[:, 3],  # r - i
        mag[:, 3] - mag[:, 4],  # i - z
        mag[:, 4] - mag[:, 5],  # z - z2
        mag[:, 3] - mag[:, 6],  # i - W1
        mag[:, 6] - mag[:, 7],  # W1 - W2
        mag[:, 3],              # m_i
    ])
    # Clip extreme colours and impute missing bands with median
    for j in range(feats.shape[1] - 1):
        feats[:, j] = np.clip(feats[:, j], -3.0, 5.0)
    feats[:, -1] = np.clip(feats[:, -1], 17.0, 26.0)
    if ref_mean is None or ref_std is None:
        med = np.nanmedian(feats, axis=0)
        feats = np.where(np.isfinite(feats), feats, med[None, :])
        ref_mean = np.mean(feats, axis=0)
        ref_std = np.maximum(np.std(feats, axis=0), 1e-3)
    else:
        feats = np.where(np.isfinite(feats), feats, ref_mean[None, :])
    X = (feats - ref_mean[None, :]) / ref_std[None, :]
    return X.astype(np.float64), ref_mean, ref_std


def run_prep_spec(tmp_dir: Path) -> None:
    """Read spec_unwise_learnt_mix50.parquet & optical spec_learnt_mix50.parquet into $SLURM_TMPDIR."""
    import pandas as pd

    t0 = time.time()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fit8 = pd.read_parquet(UNWISE_ROOT / "bank" / "p3_deep_unwise" / "fits" / "spec_unwise_learnt_mix50.parquet")
    fit6 = pd.read_parquet(ZSED_ROOT / "bank" / "p3_deep_akl" / "fits" / "spec_learnt_mix50.parquet")
    rows = fit8["row"].to_numpy(dtype=np.int64)
    fit6_m = fit6.set_index("row").reindex(rows)

    z50 = fit8["z50"].to_numpy(dtype=np.float32)
    z16 = fit8["z16"].to_numpy(dtype=np.float32)
    z84 = fit8["z84"].to_numpy(dtype=np.float32)
    szn = (0.5 * (z84 - z16) / (1.0 + z50)).astype(np.float32)

    out_p = tmp_dir / "l5_spec_prep.npz"
    np.savez(
        out_p,
        row=rows,
        z50=z50,
        szn=szn,
        odds=fit8["odds"].to_numpy(dtype=np.float32),
        chi2_min=fit8["chi2_min"].to_numpy(dtype=np.float32),
        nband_opt=fit8["nband_opt"].to_numpy(dtype=np.int8),
        mref=fit8["mref"].to_numpy(dtype=np.float32),
        z50_opt=fit6_m["z50"].to_numpy(dtype=np.float32),
    )
    log(f"Prepared spec_unwise fits ({len(rows):,} rows) -> {out_p}", t0)


def run_som_nz_and_prep_alpha(tmp_dir: Path, n_alpha: int = 80_000) -> None:
    import h5py
    import healpy as hp

    if str(BV_DIR) not in sys.path:
        sys.path.insert(0, str(BV_DIR))

    from bright_star_mask import (  # noqa: E402
        BIT_TIER2_RECOMMENDED,
        apply_burst5b_healpix_mask,
        load_burst5b_healpix_bitmask,
    )
    from depth_invariant_selection import compute_composite_depth_and_seeing  # noqa: E402
    from frostz_som_nz_and_alpha import (  # noqa: E402
        assign_som_bmu,
        compute_som_reweighted_nz,
        smooth_nz_histogram,
        train_batch_som,
    )

    t0 = time.time()
    rng = np.random.default_rng(20261252)

    # 1. Load selected L5_unwise clean catalogue & extract its 8-band fluxes from widefield_unwise/
    l5_cat = np.load(R4_DATA_DIR / "l5_unwise_clean_lens_cat.npz")
    l5_rows = l5_cat["row"].astype(np.int64)
    l5_w_sys = l5_cat["w_sys"].astype(np.float64)
    n_l5 = len(l5_rows)

    wf_dir = UNWISE_ROOT / "data" / "widefield_unwise"
    wf_row = np.load(wf_dir / "row.npy", mmap_mode="r")
    wf_f = np.load(wf_dir / "f.npy", mmap_mode="r")
    wf_e = np.load(wf_dir / "e.npy", mmap_mode="r")
    wf_ok = np.load(wf_dir / "ok.npy", mmap_mode="r")

    pos = np.searchsorted(wf_row, l5_rows)
    assert np.all(wf_row[pos] == l5_rows), "Failed exact row match in widefield_unwise/row.npy!"
    f_l5 = np.asarray(wf_f[pos], dtype=np.float32)
    ok_l5 = np.asarray(wf_ok[pos], dtype=bool)
    log(f"Matched {n_l5:,} L5_unwise lenses to 8-band widefield_unwise fluxes.", t0)

    X_wide, ref_mean, ref_std = build_8band_color_features(f_l5, ok_l5)

    # 2. Load spec_unwise validation spectra passing exact disjoint L5_unwise base cuts
    spec = np.load(UNWISE_ROOT / "data" / "spec_unwise.npz", allow_pickle=False)
    sp_prep = np.load(tmp_dir / "l5_spec_prep.npz")
    s_rows = sp_prep["row"]
    z50_s = sp_prep["z50"]
    szn_s = sp_prep["szn"]
    odds_s = sp_prep["odds"]
    chi2_s = sp_prep["chi2_min"]
    nb_s = sp_prep["nband_opt"]
    mref_s = sp_prep["mref"]
    z50_opt_s = sp_prep["z50_opt"]

    use_s = spec["use"][s_rows]
    split_s = spec["split"][s_rows]
    pop_s = spec["pop"][s_rows]
    wm_s = spec["wise_matched"][s_rows]
    zt_s = spec["z_true"][s_rows].astype(np.float64)
    c16_s = spec["c16"][s_rows].astype(np.int32)

    in_4bin_s = (z50_opt_s >= 0.20) & (z50_opt_s < 0.85) & (mref_s > 17.5) & (mref_s < 22.5)
    m_val_l5 = (
        use_s & (split_s == "val") & wm_s & (nb_s >= 5)
        & (z50_s >= L5_Z_MIN) & (z50_s < L5_Z_MAX)
        & (odds_s >= 0.90) & (chi2_s < 12.5) & (szn_s <= 0.030)
        & (~in_4bin_s)
    )
    # Apply q70 quality rank cut matching wide-field L5_unwise
    idx_val = np.flatnonzero(m_val_l5)
    r_sz = np.argsort(np.argsort(szn_s[idx_val])) / max(len(idx_val), 1)
    r_od = np.argsort(np.argsort(-odds_s[idx_val])) / max(len(idx_val), 1)
    q_score = r_sz + 0.35 * r_od
    keep_q70 = q_score <= np.quantile(q_score, L5_KEEP_FRAC)
    idx_q70 = idx_val[keep_q70]

    sel_deep = idx_q70[pop_s[idx_q70] == "deep"]
    sel_all = idx_q70

    f_deep = np.asarray(spec["f"][s_rows[sel_deep]], dtype=np.float32)
    ok_deep = np.asarray(spec["ok"][s_rows[sel_deep]], dtype=bool)
    zt_deep = zt_s[sel_deep]
    c16_deep = c16_s[sel_deep]

    f_all = np.asarray(spec["f"][s_rows[sel_all]], dtype=np.float32)
    ok_all = np.asarray(spec["ok"][s_rows[sel_all]], dtype=bool)
    zt_all = zt_s[sel_all]
    c16_all = c16_s[sel_all]

    X_deep, _, _ = build_8band_color_features(f_deep, ok_deep, ref_mean, ref_std)
    X_all, _, _ = build_8band_color_features(f_all, ok_all, ref_mean, ref_std)
    log(f"Spec-z in L5_unwise (q70): N_deep={len(sel_deep):,}, N_all_val={len(sel_all):,}", t0)

    # 3. Train 10x10 primary SOM (+ 8x8 and 12x12 resolution checks) on wide-field L5_unwise
    z_grid = np.linspace(0.0, 1.5, 301)
    sub_idx = rng.choice(n_l5, size=min(n_l5, 250_000), replace=False)
    X_train = X_wide[sub_idx]

    som_res = {}
    for gsize in (8, 10, 12):
        W = train_batch_som(X_train, grid_shape=(gsize, gsize), n_epochs=25, max_train=120_000, seed=20261252 + gsize)
        bmu_w = assign_som_bmu(X_wide, W)
        bmu_d = assign_som_bmu(X_deep, W)
        bmu_a = assign_som_bmu(X_all, W)
        n_cells = gsize * gsize

        res_d = compute_som_reweighted_nz(zt_deep, bmu_d, bmu_w, z_grid, n_cells=n_cells, bw_smooth=0.010, jk_ids=c16_deep)
        res_a = compute_som_reweighted_nz(zt_all, bmu_a, bmu_w, z_grid, n_cells=n_cells, bw_smooth=0.010, jk_ids=c16_all)
        som_res[f"grid_{gsize}x{gsize}"] = {
            "deep": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res_d.items()},
            "all_val": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res_a.items()},
        }
        log(
            f"  SOM {gsize}x{gsize}: deep z_mean={res_d['z_mean']:.4f}+/-{res_d['sigma_dz_jk']:.4f} (cov={res_d['cov_frac']:.3f}) | "
            f"all_val z_mean={res_a['z_mean']:.4f}+/-{res_a['sigma_dz_jk']:.4f} (cov={res_a['cov_frac']:.3f})",
            t0,
        )

    # Primary 10x10 SOM + uncertainty budget
    p_deep = som_res["grid_10x10"]["deep"]
    p_all = som_res["grid_10x10"]["all_val"]
    nz_raw_deep, z_mean_raw_deep, z_std_raw_deep = smooth_nz_histogram(zt_deep, np.ones_like(zt_deep), z_grid, bw_smooth=0.012)

    # Resolution spread across 8x8, 10x10, 12x12
    z_means_grid = [som_res[f"grid_{g}x{g}"]["deep"]["z_mean"] for g in (8, 10, 12)]
    z_stds_grid = [som_res[f"grid_{g}x{g}"]["deep"]["z_std"] for g in (8, 10, 12)]
    sig_dz_res = float(0.5 * (max(z_means_grid) - min(z_means_grid)))
    sig_st_res = float(0.5 * (max(z_stds_grid) - min(z_stds_grid)) / max(p_deep["z_std"], 1e-4))
    # Deep vs all_val half-difference as spectroscopic-prior systematic floor
    sig_dz_spec = float(0.5 * abs(p_deep["z_mean"] - p_all["z_mean"]))
    sig_dz_tot = float(np.sqrt(p_deep["sigma_dz_jk"] ** 2 + sig_dz_res ** 2 + sig_dz_spec ** 2 + 0.005 ** 2))
    sig_st_jk = float(p_deep["sigma_std_jk"] / max(p_deep["z_std"], 1e-4))
    sig_st_tot = float(np.sqrt(sig_st_jk ** 2 + sig_st_res ** 2 + 0.03 ** 2))

    # Also compute all_val 10x10 primary budget (much higher SOM coverage at z~0.9!)
    z_means_all_g = [som_res[f"grid_{g}x{g}"]["all_val"]["z_mean"] for g in (8, 10, 12)]
    sig_dz_all_res = float(0.5 * (max(z_means_all_g) - min(z_means_all_g)))
    sig_dz_all_tot = float(np.sqrt(p_all["sigma_dz_jk"] ** 2 + sig_dz_all_res ** 2 + sig_dz_spec ** 2 + 0.005 ** 2))

    som_out = {
        "z_edges": [L5_Z_MIN, L5_Z_MAX],
        "n_real_lenses": n_l5,
        "n_spec_deep": int(len(sel_deep)),
        "n_spec_all_val": int(len(sel_all)),
        "z_mean_raw_deep": round(z_mean_raw_deep, 5),
        "z_std_raw_deep": round(z_std_raw_deep, 5),
        "z_mean_som_deep": round(float(p_deep["z_mean"]), 5),
        "z_std_som_deep": round(float(p_deep["z_std"]), 5),
        "som_cov10_deep": round(float(p_deep["cov_frac"]), 4),
        "sigma_dz_jk_deep": round(float(p_deep["sigma_dz_jk"]), 5),
        "sigma_dz_res_deep": round(sig_dz_res, 5),
        "sigma_dz_spec_sys": round(sig_dz_spec, 5),
        "sigma_dz_total_deep": round(sig_dz_tot, 5),
        "sigma_stretch_total_deep": round(sig_st_tot, 4),
        "z_mean_som_all": round(float(p_all["z_mean"]), 5),
        "z_std_som_all": round(float(p_all["z_std"]), 5),
        "som_cov10_all": round(float(p_all["cov_frac"]), 4),
        "sigma_dz_total_all": round(sig_dz_all_tot, 5),
        "nz_curves": {
            "z": z_grid.round(4).tolist(),
            "nz_som_deep": [round(float(x), 6) for x in p_deep["nz"]],
            "nz_som_all": [round(float(x), 6) for x in p_all["nz"]],
            "nz_raw_deep": [round(float(x), 6) for x in nz_raw_deep],
        },
        "grid_checks": {
            f"{g}x{g}": {
                "deep_z_mean": round(float(som_res[f"grid_{g}x{g}"]["deep"]["z_mean"]), 5),
                "deep_cov": round(float(som_res[f"grid_{g}x{g}"]["deep"]["cov_frac"]), 4),
                "all_z_mean": round(float(som_res[f"grid_{g}x{g}"]["all_val"]["z_mean"]), 5),
                "all_cov": round(float(som_res[f"grid_{g}x{g}"]["all_val"]["cov_frac"]), 4),
            }
            for g in (8, 10, 12)
        },
    }
    (tmp_dir / "l5_som_nz_part.json").write_text(json.dumps(som_out, indent=2))
    log(
        f"SOM n(z) done: deep z_mean={som_out['z_mean_som_deep']:.4f} +/- {som_out['sigma_dz_total_deep']:.4f} "
        f"(cov10={som_out['som_cov10_deep']:.3f}) | all_val z_mean={som_out['z_mean_som_all']:.4f} (cov10={som_out['som_cov10_all']:.3f})",
        t0,
    )

    # 4. Prepare N=80,000 widefield high-z candidates for exact 8-band flux-perturbed alpha_mag
    # Include z50_opt >= 0.60 so galaxies can scatter INTO and OUT OF [0.80, 1.05) under flux perturbation!
    wf_z50o = np.load(wf_dir / "z50_opt.npy", mmap_mode="r")
    wf_wm = np.load(wf_dir / "wise_matched.npy", mmap_mode="r")
    wf_ra = np.load(wf_dir / "ra.npy", mmap_mode="r")
    wf_dec = np.load(wf_dir / "dec.npy", mmap_mode="r")
    wf_w1d = np.load(wf_dir / "psfdepth_w1.npy", mmap_mode="r")

    cand = np.flatnonzero((wf_z50o[:] >= 0.60) & (wf_wm[:] == True))
    draw_n = min(len(cand), int(n_alpha * 1.5))
    cand_sub = np.sort(rng.choice(cand, size=draw_n, replace=False))

    ra_c = np.asarray(wf_ra[cand_sub], dtype=np.float64)
    dec_c = np.asarray(wf_dec[cand_sub], dtype=np.float64)

    with h5py.File(HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5", "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp_mat = hf["features"][:].astype(np.float64)
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]
    pix_5b = fp_pix[clean_5b]
    sp_5b = all_sp_mat[clean_5b]
    depth_opt_5b, seeing_5b = compute_composite_depth_and_seeing(sp_5b, feat_names)
    nside_b5, b5_pix, b5_bits = load_burst5b_healpix_bitmask()

    pix_c = hp.ang2pix(1024, ra_c, dec_c, lonlat=True)
    i5_c = np.searchsorted(pix_5b, pix_c)
    in5 = (i5_c < len(pix_5b)) & (pix_5b[np.minimum(i5_c, len(pix_5b) - 1)] == pix_c)
    krec = np.zeros(len(ra_c), dtype=bool)
    krec[in5] = apply_burst5b_healpix_mask(ra_c[in5], dec_c[in5], nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    keep_idx = np.flatnonzero(in5 & krec)
    if len(keep_idx) > n_alpha:
        keep_idx = np.sort(rng.choice(keep_idx, size=n_alpha, replace=False))

    sel_wf = cand_sub[keep_idx]
    i5_sel = i5_c[keep_idx]
    w1d_sel = np.asarray(wf_w1d[sel_wf], dtype=np.float64)
    med_w1 = float(np.nanmedian(w1d_sel[np.isfinite(w1d_sel) & (w1d_sel > 0)]))
    log_w1 = np.log10(np.maximum(np.where(np.isfinite(w1d_sel) & (w1d_sel > 0), w1d_sel, med_w1), 1e-3))
    w1_std = (log_w1 - float(np.median(log_w1))) / max(float(np.std(log_w1)), 1e-6)
    depth_comb = 0.75 * depth_opt_5b[i5_sel] + 0.25 * w1_std
    seeing = seeing_5b[i5_sel]

    np.savez(
        tmp_dir / "l5_alpha_sample.npz",
        f=np.asarray(wf_f[sel_wf], dtype=np.float32),
        e=np.asarray(wf_e[sel_wf], dtype=np.float32),
        ok=np.asarray(wf_ok[sel_wf], dtype=bool),
        z50_opt=np.asarray(wf_z50o[sel_wf], dtype=np.float32),
        depth_comb=depth_comb.astype(np.float32),
        seeing=seeing.astype(np.float32),
    )
    log(f"Prepared {len(sel_wf):,} wide-field candidates for exact 8-band flux-perturbed alpha_mag.", t0)


def run_alpha_mag(tmp_dir: Path, batch_size: int = 1024) -> None:
    """Run exact p3_deep_unwise (+ p2_sup_unwise:0.5) flux-perturbation inference for alpha_mag."""
    import torch

    if str(BV_DIR) not in sys.path:
        sys.path.insert(0, str(BV_DIR))
    if str(UNWISE_ROOT / "code") not in sys.path:
        sys.path.insert(0, str(UNWISE_ROOT / "code"))

    import importlib
    m03 = importlib.import_module("03_model_unwise")
    from frostz_som_nz_and_alpha import (  # noqa: E402
        apply_fixed_stratum_selection,
        calibrate_stratum_rank_thresholds,
        compute_paired_alpha_mag,
    )

    t0 = time.time()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "16")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    M = m03.Model(dev, K=0, G=6, sig0=0.03)
    M.load(UNWISE_ROOT / "bank" / "p3_deep_unwise" / "params.npz")
    M2 = m03.Model(dev, K=0, G=6, sig0=0.03)
    M2.load(UNWISE_ROOT / "bank" / "p2_sup_unwise" / "params.npz")
    lf = float(np.log(0.5))
    lnprior = lambda m: torch.logaddexp(lf + M.lnprior(m, "learnt"), lf + M2.lnprior(m, "learnt"))

    samp = np.load(tmp_dir / "l5_alpha_sample.npz")
    f0 = samp["f"].astype(np.float32)
    e0 = samp["e"].astype(np.float32)
    ok0 = samp["ok"].astype(bool)
    z50_opt = samp["z50_opt"].astype(np.float64)
    depth_comb = samp["depth_comb"].astype(np.float64)
    seeing = samp["seeing"].astype(np.float64)
    n_tot = len(f0)

    def _infer(f_arr: np.ndarray, e_arr: np.ndarray, ok_arr: np.ndarray, tag: str) -> dict[str, np.ndarray]:
        z50 = np.empty(n_tot, dtype=np.float64)
        szn = np.empty(n_tot, dtype=np.float64)
        odds = np.empty(n_tot, dtype=np.float64)
        chi2_min = np.empty(n_tot, dtype=np.float64)
        mref = np.empty(n_tot, dtype=np.float64)
        nb_opt = np.sum(ok_arr[:, :6], axis=1).astype(np.int8)

        with torch.no_grad():
            Phi = M.phi()
            for s in range(0, n_tot, batch_size):
                sl = slice(s, min(s + batch_size, n_tot))
                fj = f_arr[sl]
                ej = e_arr[sl]
                okj = ok_arr[sl].copy()
                bad = (~np.isfinite(fj)) | (~np.isfinite(ej)) | (np.abs(fj) >= 1e7) | (ej <= 1e-5)
                okj &= ~bad
                mj = m03.ref_mag(dict(f=fj, ok=okj))
                wf, wv, q, _ = M.data_tensors(fj, ej, okj)
                Lzk = M.lnl_zk(Phi, wf, wv, q)
                best = Lzk.reshape(len(fj), -1).max(1)
                Lp = Lzk + lnprior(mj)
                L = torch.logsumexp(Lp, 2)
                sm = m03.summaries(L.cpu().numpy().astype(float), M.zg, None)
                z50[sl] = sm["z50"]
                szn[sl] = 0.5 * (sm["z84"] - sm["z16"]) / (1.0 + sm["z50"])
                odds[sl] = sm["odds"]
                chi2_min[sl] = (-2.0 * best.values.cpu().numpy()).astype(np.float64)
                mref[sl] = mj
        log(f"  p3_deep_unwise inference [{tag}] complete ({n_tot:,} galaxies).", t0)
        return {"z50": z50, "szn": szn, "odds": odds, "chi2_min": chi2_min, "mref": mref, "nb_opt": nb_opt}

    r0 = _infer(f0, e0, ok0, "unperturbed")
    rp1 = _infer(f0 * 1.02, e0, ok0, "dk=+0.01")
    rm1 = _infer(f0 * 0.98, e0, ok0, "dk=-0.01")
    rp05 = _infer(f0 * 1.01, e0, ok0, "dk=+0.005")
    rm05 = _infer(f0 * 0.99, e0, ok0, "dk=-0.005")

    def _base_cut(r: dict[str, np.ndarray]) -> np.ndarray:
        in_4b = (z50_opt >= 0.20) & (z50_opt < 0.85) & (r["mref"] > 17.5) & (r["mref"] < 22.5)
        return (
            (r["nb_opt"] >= 5) & (r["odds"] >= 0.90) & (r["chi2_min"] < 12.5)
            & (r["szn"] <= 0.030) & (~in_4b)
        )

    edges = np.array([L5_Z_MIN, L5_Z_MAX], dtype=np.float64)
    th = calibrate_stratum_rank_thresholds(
        r0["z50"], r0["szn"], r0["odds"], depth_comb, seeing, edges,
        keep_frac=L5_KEEP_FRAC, base_mask=_base_cut(r0),
    )

    def _eval_pair(rp: dict, rm: dict, dk: float) -> dict:
        _, b0 = apply_fixed_stratum_selection(r0["z50"], r0["szn"], r0["odds"], depth_comb, seeing, th, base_mask=_base_cut(r0))
        _, bp = apply_fixed_stratum_selection(rp["z50"], rp["szn"], rp["odds"], depth_comb, seeing, th, base_mask=_base_cut(rp))
        _, bm = apply_fixed_stratum_selection(rm["z50"], rm["szn"], rm["odds"], depth_comb, seeing, th, base_mask=_base_cut(rm))
        full = compute_paired_alpha_mag(b0, bp, bm, 1, dk)["bins"][0]

        # Also no-q70 (flux + z-boundary + base quality only) to separate q70 threshold crossing
        def _b_noq(r: dict) -> np.ndarray:
            m = _base_cut(r) & (r["z50"] >= L5_Z_MIN) & (r["z50"] < L5_Z_MAX)
            return np.where(m, 0, -1).astype(np.int8)

        noq = compute_paired_alpha_mag(_b_noq(r0), _b_noq(rp), _b_noq(rm), 1, dk)["bins"][0]
        return {
            "delta_kappa": dk,
            "n0": full["n0"],
            "n_plus": full["n_plus"],
            "n_minus": full["n_minus"],
            "alpha_mag_flux": full["alpha_mag_flux"],
            "alpha_mag_err": full["alpha_mag_flux_err"],
            "C_mag_5s_minus_2": round(float(2.0 * (full["alpha_mag_flux"] - 1.0)), 4),
            "alpha_mag_noq70": noq["alpha_mag_flux"],
            "alpha_mag_q70_delta": round(float(full["alpha_mag_flux"] - noq["alpha_mag_flux"]), 4),
        }

    res_dk01 = _eval_pair(rp1, rm1, 0.01)
    res_dk005 = _eval_pair(rp05, rm05, 0.005)
    log(
        f"Exact 8-band flux-perturbed alpha_mag (L5_unwise): "
        f"dk=0.01 -> alpha={res_dk01['alpha_mag_flux']:.3f}+/-{res_dk01['alpha_mag_err']:.3f} (C_mag={res_dk01['C_mag_5s_minus_2']:+.3f}) | "
        f"dk=0.005 -> alpha={res_dk005['alpha_mag_flux']:.3f}+/-{res_dk005['alpha_mag_err']:.3f}",
        t0,
    )

    som_part = json.loads((tmp_dir / "l5_som_nz_part.json").read_text())
    out = {
        "som_nz": som_part,
        "alpha_mag": {
            "n_sample": n_tot,
            "full_dk0p01": res_dk01,
            "linearity_dk0p005": res_dk005,
        },
        "wall_time_s": round(time.time() - t0, 1),
    }
    out_path = R4_DATA_DIR / "wave11_l5_unwise_som_nz_and_alpha.json"
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved {out_path}", t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prep-spec", "som-nz", "alpha-mag"], required=True)
    ap.add_argument("--tmp-dir", type=Path, required=True)
    ap.add_argument("--n-alpha", type=int, default=80_000)
    ap.add_argument("--batch-size", type=int, default=1024)
    args = ap.parse_args()
    if args.mode == "prep-spec":
        run_prep_spec(args.tmp_dir)
    elif args.mode == "som-nz":
        run_som_nz_and_prep_alpha(args.tmp_dir, n_alpha=args.n_alpha)
    else:
        run_alpha_mag(args.tmp_dir, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
