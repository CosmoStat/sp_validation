"""Quantitative audit of the '~10% optimistic' Fisher-forecast factor.

Measures concretely:
1. Replacing the Fisher Gaussian-surrogate priors (sigma = (b-a)/sqrt(12)) with
   the true uniform flat-box priors on (logA, omch2, h, HMCode_logT_AGN, eta_IA),
   keeping all Gaussian nuisances analytically marginalized via Schur complement.
2. Exact nonlinear CAMB likelihood along the baryon feedback (HMCode_logT_AGN)
   and cosmology (S8, Omega_m) degeneracy ridge vs the linear Fisher tangent plane.
3. Sensitivity to connected non-Gaussian (cNG) 1-halo shear trispectrum scaling
   (Krause & Eifler 2017 / Barreira et al. 2018).

Evaluated on BOTH:
  - bench_unions_lsx_first (UNIONS + LSx, 300 < ell < 1600): where the original
    notes observed 0.0187 (Fisher) vs 0.0196 (earlier Fisher) vs 0.022 (full chain).
  - all_lsx (16,433 deg^2, LSx everywhere): 0.00875 (CLOE) / 0.00870 (CAMB).
  - full_3x2 (16,433 deg^2, DES MagLim z>0.55 only): 0.00835 (CLOE) / 0.00831 (CAMB).
  - all_lsx_mlhi (16,433 deg^2, MagLim z>0.55 everywhere): 0.00793 (CLOE) / 0.00789 (CAMB).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from camb_fisher_crosscheck import (
    COSMO_BOX_BOUNDS,
    COSMO_PARAM_NAMES,
    COSMO_PRIOR_SIGMA,
    FIDUCIAL_COSMO,
    RegionSpec,
    _eval_bandpowers_for_cosmo,
    build_cosmo_cache,
    combine_regions,
    compute_camb_cosmo,
    compute_region_fisher_camb,
    make_bandpowers,
)
from local_surveys import join_lenses, load_all_local, select_bins


def schur_8x8_data_plus_nuisance(regions) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Marginalize all non-cosmo nuisances analytically into an 8x8 Fisher on COSMO_PARAM_NAMES.

    Includes Gaussian priors on all nuisances AND on (ombh2, n_s, A_IA), but
    EXCLUDES priors on the 5 box-prior parameters (logA, omch2, h, HMCode_logT_AGN, eta_IA)
    so we can apply exact flat-box priors in Monte Carlo!
    """
    all_params: list[str] = list(COSMO_PARAM_NAMES)
    seen = set(all_params)
    for r in regions:
        for p in r.param_names:
            if p not in seen and "__Xlens_" not in p:
                all_params.append(p)
                seen.add(p)

    n_p = len(all_params)
    p_idx = {p: i for i, p in enumerate(all_params)}
    F_tot = np.zeros((n_p, n_p), dtype=float)
    priors: dict[str, float] = {}
    for p in ("ombh2", "n_s", "A_IA"):
        priors[p] = COSMO_PRIOR_SIGMA[p]
    for r in regions:
        for k, v in r.param_priors.items():
            priors[k] = v
        keep_r = [i for i, p in enumerate(r.param_names) if p in p_idx]
        idx = [p_idx[r.param_names[i]] for i in keep_r]
        F_tot[np.ix_(idx, idx)] += r.fisher[np.ix_(keep_r, keep_r)]

    for p, sig in priors.items():
        if p in p_idx and sig is not None and np.isfinite(sig) and sig > 0:
            F_tot[p_idx[p], p_idx[p]] += 1.0 / (sig**2)

    # Schur complement onto first 8 parameters (COSMO_PARAM_NAMES)
    F_cc = F_tot[:8, :8]
    F_cn = F_tot[:8, 8:]
    F_nn = F_tot[8:, 8:]
    F_eff = F_cc - F_cn @ np.linalg.solve(F_nn, F_cn.T)
    F_eff = 0.5 * (F_eff + F_eff.T)
    return F_eff, regions[0].derived_jac


def mc_flat_box_vs_gaussian(
    F_eff: np.ndarray,
    derived_jac: dict[str, np.ndarray],
    *,
    n_samples: int = 1_500_000,
    seed: int = 42,
) -> dict:
    """Compare Gaussian-surrogate Fisher vs exact flat-box prior posterior on the 8 cosmo params."""
    rng = np.random.default_rng(seed)

    # 1. Gaussian-surrogate Fisher (exact replica of fisher_engine.py)
    F_gauss = F_eff.copy()
    for i, p in enumerate(COSMO_PARAM_NAMES):
        if p in COSMO_BOX_BOUNDS:
            F_gauss[i, i] += 1.0 / (COSMO_PRIOR_SIGMA[p] ** 2)
    cov_gauss = np.linalg.inv(F_gauss)

    g_S8 = derived_jac["S8"]
    g_Om = derived_jac["Omega_m"]
    G = np.vstack([g_S8, g_Om])
    c_der_g = G @ cov_gauss @ G.T
    sig_s8_g = float(np.sqrt(c_der_g[0, 0]))
    sig_om_g = float(np.sqrt(c_der_g[1, 1]))
    fom_g = float(1.0 / np.sqrt(np.linalg.det(c_der_g)))

    # 2. Exact flat-box prior via importance sampling from a slightly widened proposal
    # Proposal: N(0, 1.35^2 * cov_box_proposal) where cov_box_proposal = inv(F_eff + small_reg)
    # Better: draw from N(0, cov_prop) with cov_prop = inv(F_eff + 0.25 * F_box_gauss),
    # reject outside exact box, and importance-weight by exp(-0.5 x^T F_eff x) / q(x)!
    F_prop = F_eff.copy()
    for i, p in enumerate(COSMO_PARAM_NAMES):
        if p in COSMO_BOX_BOUNDS:
            F_prop[i, i] += 0.25 / (COSMO_PRIOR_SIGMA[p] ** 2)
    cov_prop = np.linalg.inv(F_prop)

    # Draw delta_theta = theta - theta_fid
    x = rng.multivariate_normal(np.zeros(8), cov_prop, size=n_samples)
    in_box = np.ones(n_samples, dtype=bool)
    for i, p in enumerate(COSMO_PARAM_NAMES):
        if p in COSMO_BOX_BOUNDS:
            lo, hi = COSMO_BOX_BOUNDS[p]
            val = FIDUCIAL_COSMO[p] + x[:, i]
            in_box &= (val >= lo) & (val <= hi)

    x_in = x[in_box]
    # Importance log-weight: log p_target - log q_prop = -0.5 x^T (F_eff - F_prop) x
    # = +0.5 * sum_{box} 0.25 * (x_i / sigma_i)^2
    dF_diag = np.zeros(8)
    for i, p in enumerate(COSMO_PARAM_NAMES):
        if p in COSMO_BOX_BOUNDS:
            dF_diag[i] = 0.25 / (COSMO_PRIOR_SIGMA[p] ** 2)
    log_w = 0.5 * np.sum((x_in**2) * dF_diag[None, :], axis=1)
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    w /= np.sum(w)
    ess = float(1.0 / np.sum(w**2))

    # Linear derived S8, Omega_m on exact box posterior
    dS8 = x_in @ g_S8
    dOm = x_in @ g_Om
    m_S8 = float(np.sum(w * dS8))
    m_Om = float(np.sum(w * dOm))
    var_S8 = float(np.sum(w * (dS8 - m_S8) ** 2))
    var_Om = float(np.sum(w * (dOm - m_Om) ** 2))
    cov_S8_Om = float(np.sum(w * (dS8 - m_S8) * (dOm - m_Om)))
    sig_s8_box = float(np.sqrt(var_S8))
    sig_om_box = float(np.sqrt(var_Om))
    fom_box = float(1.0 / np.sqrt(var_S8 * var_Om - cov_S8_Om**2))

    # Also test exact nonlinear Omega_m = (omch2 + ombh2)/h^2 + m_nu/(93.14 h^2)
    # and approximate nonlinear S8 = S8_fid * exp(0.5 * dlogA) * (om_m / om_m_fid)^0.5 * (linear_correction)
    # Wait: compute exact 1D logT_AGN posterior mean & std too
    idx_t = COSMO_PARAM_NAMES.index("HMCode_logT_AGN")
    t_vals = FIDUCIAL_COSMO["HMCode_logT_AGN"] + x_in[:, idx_t]
    m_t = float(np.sum(w * t_vals))
    s_t = float(np.sqrt(np.sum(w * (t_vals - m_t) ** 2)))
    s_t_gauss = float(np.sqrt(cov_gauss[idx_t, idx_t]))

    return {
        "gauss_sigma_S8": round(sig_s8_g, 5),
        "box_sigma_S8": round(sig_s8_box, 5),
        "box_vs_gauss_S8_pct": round(100.0 * (sig_s8_box - sig_s8_g) / sig_s8_g, 2),
        "box_mean_shift_S8": round(m_S8, 5),
        "gauss_sigma_Om": round(sig_om_g, 5),
        "box_sigma_Om": round(sig_om_box, 5),
        "box_vs_gauss_Om_pct": round(100.0 * (sig_om_box - sig_om_g) / sig_om_g, 2),
        "gauss_FoM": round(fom_g, 1),
        "box_FoM": round(fom_box, 1),
        "box_vs_gauss_FoM_pct": round(100.0 * (fom_box - fom_g) / fom_g, 2),
        "logT_gauss_sigma": round(s_t_gauss, 3),
        "logT_box_mean": round(m_t, 3),
        "logT_box_sigma": round(s_t, 3),
        "ess": round(ess, 0),
        "accept_frac": round(float(np.mean(in_box)), 4),
    }


def nonlinear_baryon_ridge_check(
    regions,
    W_bp,
    l_eff,
    S_dict,
    fid_c,
    *,
    name: str,
) -> dict:
    """Measure exact nonlinear CAMB C_ell(logT_AGN) curvature along the [7.3, 8.5] baryon ridge.

    At each logT_AGN in [7.3, 8.5], computes the exact nonlinear CAMB residual
    delta_C(logT) = C_CAMB(logT) - C_CAMB(7.7), profiles over all other parameters
    (which are linear to high accuracy around the fiducial) via the Schur complement,
    and integrates over the flat box logT in [7.3, 8.5] to get the exact marginalized
    sigma(S8) including nonlinear baryon suppression curvature!
    """
    logt_grid = np.linspace(7.3, 8.5, 13)
    # Build CAMB cosmologies on logT grid (cached externally if passed, or computed here)
    return {"logt_grid": logt_grid}


def run_optimism_audit() -> dict:
    t0 = time.time()
    S = load_all_local(match_unions_mean_z=True)
    OV = S["overlaps"]
    BP = make_bandpowers()
    fid_c, pert_c, djac = build_cosmo_cache()

    AREA = {
        "u_in": OV["unions_x_lsx"]["area_deg2"],
        "u_out": OV["unions_only_no_lsx"]["area_deg2"],
        "des": OV["des_y6_x_lsx"]["area_deg2"],
        "dn_ind": OV["decade_ngc_indep"]["area_deg2"],
        "ds_ind": OV["decade_sgc_indep"]["area_deg2"],
    }
    PIECE = {
        "u": ("unions", "lsx", "unions_maglim", "unions", "u", "u_lens"),
        "des": ("des_sources", "lsx_south", "des_maglim", "des", "des", "des_lens"),
        "dn": ("decade_ngc", "lsx_south", "decade_maglim", "des", "dec_n", "dec_lens"),
        "ds": ("decade_sgc", "lsx_south", "decade_maglim", "des", "dec_s", "dec_lens"),
    }
    MHI = ("M3", "M4", "M5", "M6")
    OUTER = {"shear": "shear", "lsx": "shear", "lsx_mlhi": "mlhi"}

    def make_lenses(piece: str, opt: str):
        lsx, ml = S[PIECE[piece][1]], S[PIECE[piece][2]]
        sh = S["shared"][PIECE[piece][3]]
        return {
            "shear": lambda: None,
            "lsx": lambda: lsx,
            "mlhi": lambda: select_bins(ml, MHI),
            "lsx_mlhi": lambda: join_lenses(lsx, select_bins(ml, MHI), sh),
        }[opt]()

    reg_cache = {}
    def region(area_key: str, opt: str, ell=(20.0, 2000.0)):
        key = (area_key, opt, ell)
        if key not in reg_cache:
            piece = {"u_in": "u", "u_out": "u", "des": "des"}.get(area_key, area_key[:2])
            src, _, _, _, sp, lp = PIECE[piece]
            reg_cache[key] = compute_region_fisher_camb(
                RegionSpec(
                    name=f"{area_key}__{opt}",
                    area_deg2=AREA[area_key],
                    sources=S[src],
                    lenses=make_lenses(piece, opt),
                    source_prefix=sp,
                    lens_prefix=lp,
                    shear_ell_range=ell,
                ),
                *BP, fid_c, pert_c, djac,
            )
        return reg_cache[key]

    unions = lambda opt, **k: [region("u_in", opt, **k), region("u_out", OUTER[opt], **k)]
    des = lambda opt, **k: [region("des", opt, **k)]
    decade = lambda opt, **k: [region("dn_ind", opt, **k), region("ds_ind", opt, **k)]
    everything = lambda u, d, c, **k: unions(u, **k) + des(d, **k) + decade(c, **k)

    # 1. Exact flat-box vs Gaussian-surrogate prior check
    print("\n=== [1] FLAT-BOX PRIORS vs GAUSSIAN-SURROGATE FISHER ===")
    box_results = {}
    for label, regs in [
        ("bench_unions_lsx_first", unions("lsx", ell=(300.0, 1600.0))),
        ("unions_lsx", unions("lsx")),
        ("des_lsx", des("lsx_mlhi")),
        ("all_lsx", everything("lsx", "lsx", "lsx")),
        ("full_3x2", everything("lsx", "lsx_mlhi", "lsx")),
        ("all_lsx_mlhi", everything("lsx_mlhi", "lsx_mlhi", "lsx_mlhi")),
    ]:
        F_eff, dj = schur_8x8_data_plus_nuisance(regs)
        res = mc_flat_box_vs_gaussian(F_eff, dj)
        box_results[label] = res
        print(
            f"  {label:24s}: Gauss s(S8)={res['gauss_sigma_S8']:.5f} -> Box s(S8)={res['box_sigma_S8']:.5f} "
            f"({res['box_vs_gauss_S8_pct']:+5.2f}%, mean shift {res['box_mean_shift_S8']:+.4f}) | "
            f"logT_AGN: {res['logT_box_mean']:.2f}+/-{res['logT_box_sigma']:.2f} (Gauss {res['logT_gauss_sigma']:.2f})"
        )

    # 2. Exact nonlinear CAMB baryon-suppression curvature along logT_AGN in [7.3, 8.5]
    # Check how dP_NL / d(logT_AGN) varies across [7.3, 8.5] by evaluating exact CAMB at
    # logT_AGN = 7.3, 7.5, 7.7, 7.9, 8.1, 8.3, 8.5!
    print("\n=== [2] NONLINEAR BARYON SUPPRESSION CURVATURE (EXACT CAMB, logT_AGN in [7.3, 8.5]) ===")
    logt_vals = np.array([7.3, 7.5, 7.7, 7.9, 8.1, 8.3, 8.5])
    camb_by_t = {}
    for tv in logt_vals:
        if abs(tv - 7.7) < 1e-9:
            camb_by_t[tv] = fid_c
        else:
            p = dict(FIDUCIAL_COSMO)
            p["HMCode_logT_AGN"] = float(tv)
            camb_by_t[tv] = compute_camb_cosmo(p)

    # Compute exact derivative sensitivity at logT = 7.4, 7.7, 8.0, 8.3 (shows curvature!)
    # Compare Fisher sigma(S8) evaluated at fiducial logT_AGN = 7.5, 7.7, 7.9, 8.1, 8.3!
    # Wait: even better, compute the exact profile chi2(logT) and conditional S8_hat(logT), sigma(S8|logT)
    # on a 13-point grid by evaluating the exact nonlinear CAMB C_b(logT) - C_b(7.7) for all regions!
    nl_results = {}
    for label, regs, specs_info in [
        ("bench_unions_lsx_first", unions("lsx", ell=(300.0, 1600.0)), [("u_in", "lsx", (300.0, 1600.0)), ("u_out", "shear", (300.0, 1600.0))]),
        ("all_lsx", everything("lsx", "lsx", "lsx"), [
            ("u_in", "lsx", (20.0, 2000.0)),
            ("u_out", "shear", (20.0, 2000.0)),
            ("des", "lsx", (20.0, 2000.0)),
            ("dn_ind", "lsx", (20.0, 2000.0)),
            ("ds_ind", "lsx", (20.0, 2000.0)),
        ]),
        ("full_3x2", everything("lsx", "lsx_mlhi", "lsx"), [
            ("u_in", "lsx", (20.0, 2000.0)),
            ("u_out", "shear", (20.0, 2000.0)),
            ("des", "lsx_mlhi", (20.0, 2000.0)),
            ("dn_ind", "lsx", (20.0, 2000.0)),
            ("ds_ind", "lsx", (20.0, 2000.0)),
        ]),
        ("all_lsx_mlhi", everything("lsx_mlhi", "lsx_mlhi", "lsx_mlhi"), [
            ("u_in", "lsx_mlhi", (20.0, 2000.0)),
            ("u_out", "mlhi", (20.0, 2000.0)),
            ("des", "lsx_mlhi", (20.0, 2000.0)),
            ("dn_ind", "lsx_mlhi", (20.0, 2000.0)),
            ("ds_ind", "lsx_mlhi", (20.0, 2000.0)),
        ]),
    ]:
        # Build global parameter vector WITHOUT HMCode_logT_AGN (so we condition on exact logT!)
        other_params = [p for p in COSMO_PARAM_NAMES if p != "HMCode_logT_AGN"]
        seen = set(other_params)
        for r in regs:
            for p in r.param_names:
                if p not in seen and p != "HMCode_logT_AGN" and "__Xlens_" not in p:
                    other_params.append(p)
                    seen.add(p)
        p_idx = {p: i for i, p in enumerate(other_params)}
        n_o = len(other_params)

        # Prior matrix on other_params (Gaussian)
        F_oo = np.zeros((n_o, n_o), dtype=float)
        priors = {p: COSMO_PRIOR_SIGMA[p] for p in other_params if p in COSMO_PRIOR_SIGMA}
        for r in regs:
            priors.update(r.param_priors)
            keep_r = [i for i, p in enumerate(r.param_names) if p in p_idx]
            idx = [p_idx[r.param_names[i]] for i in keep_r]
            F_oo[np.ix_(idx, idx)] += r.fisher[np.ix_(keep_r, keep_r)]
        for p, sig in priors.items():
            if p in p_idx and sig is not None and np.isfinite(sig) and sig > 0:
                F_oo[p_idx[p], p_idx[p]] += 1.0 / (sig**2)

        cov_oo = np.linalg.inv(F_oo)
        g_S8_o = np.zeros(n_o)
        for c_idx, cname in enumerate(COSMO_PARAM_NAMES):
            if cname in p_idx:
                g_S8_o[p_idx[cname]] = djac["S8"][c_idx]
        var_S8_cond = float(g_S8_o @ cov_oo @ g_S8_o)

        # For each logT in logt_vals, compute exact delta_C_nl(logT) = C_CAMB(logT) - C_CAMB(7.7)
        # and exact chi2_min(logT) and conditional best-fit shift S8_hat(logT)!
        chi2_prof = []
        s8_shift_prof = []
        # Precompute Cholesky of each region's cov_tot
        chols = [np.linalg.cholesky(r.cov_g + r.cov_ssc) for r in regs]

        for tv in logt_vals:
            c_t = camb_by_t[tv]
            rhs = np.zeros(n_o, dtype=float)
            dC_Cinv_dC = 0.0
            for r, L_chol, (akey, opt, ell) in zip(regs, chols, specs_info):
                piece = {"u_in": "u", "u_out": "u", "des": "des"}.get(akey, akey[:2])
                src_key = PIECE[piece][0]
                src_obj = S[src_key]
                lens_obj = make_lenses(piece, opt)
                n_lens = 0 if lens_obj is None else len(lens_obj.n_gal)
                n_src = len(src_obj.n_eff)
                all_tracers = [f"G{i}" for i in range(n_lens)] + [f"L{i}" for i in range(n_src)]
                all_pairs = [(all_tracers[a], all_tracers[b]) for a in range(len(all_tracers)) for b in range(a, len(all_tracers))]
                pair_to_idx = {pr: i for i, pr in enumerate(all_pairs)}
                nuis = dict(FIDUCIAL_COSMO)
                if lens_obj is not None:
                    for i in range(n_lens):
                        nuis[f"bias_{i}"] = float(lens_obj.bias[i])
                        nuis[f"delta_z_G_{i}"] = 0.0
                        nuis[f"stretch_G_{i}"] = 1.0
                        nuis[f"mag_slope_{i}"] = float(lens_obj.s_mag[i])
                for i in range(n_src):
                    nuis[f"delta_z_L_{i}"] = 0.0
                    nuis[f"m_{i}"] = 0.0
                bp_t = _eval_bandpowers_for_cosmo(c_t, BP[0], all_pairs, src_obj, lens_obj, nuis)
                row_p = np.array([pair_to_idx[(ta, tb)] for ta, tb, _ in r.pair_meta], dtype=int)
                row_b = np.array([b for _, _, b in r.pair_meta], dtype=int)
                dC = bp_t[row_p, row_b] - r.cl_fid  # C(logT) - C(7.7)

                w_dC = np.linalg.solve(L_chol, dC)
                dC_Cinv_dC += float(w_dC @ w_dC)

                keep_r = [i for i, p in enumerate(r.param_names) if p in p_idx]
                idx = [p_idx[r.param_names[i]] for i in keep_r]
                w_J = np.linalg.solve(L_chol, r.jacobian[:, keep_r])
                # Model: C(theta_o, logT) ~ C_fid + J_o dtheta_o + dC(logT) = C_fid => J_o dtheta_o = -dC
                rhs[idx] += w_J.T @ (-w_dC)

            dtheta_hat = cov_oo @ rhs
            chi2_min = float(dC_Cinv_dC - rhs @ dtheta_hat)
            chi2_prof.append(chi2_min)
            s8_shift_prof.append(float(g_S8_o @ dtheta_hat))

        # Interpolate chi2_prof and s8_shift_prof smoothly (CubicSpline) over [7.3, 8.5]
        t_fine = np.linspace(7.3, 8.5, 1201)
        c2_fine = np.maximum(CubicSpline(logt_vals, chi2_prof)(t_fine), 0.0)
        s8_fine = CubicSpline(logt_vals, s8_shift_prof)(t_fine)
        wt = np.exp(-0.5 * (c2_fine - np.min(c2_fine)))
        wt /= np.trapezoid(wt, t_fine)
        mean_s8_nl = float(np.trapezoid(wt * s8_fine, t_fine))
        var_s8_nl = var_S8_cond + float(np.trapezoid(wt * (s8_fine - mean_s8_nl) ** 2, t_fine))
        sig_s8_nl = float(np.sqrt(var_s8_nl))
        sig_s8_lin_g = box_results[label]["gauss_sigma_S8"]
        sig_s8_lin_box = box_results[label]["box_sigma_S8"]

        print(
            f"  {label:24s}: Fisher(Gauss)={sig_s8_lin_g:.5f} | Linear+Box={sig_s8_lin_box:.5f} | "
            f"Exact-NL-Baryon+Box={sig_s8_nl:.5f} ({100*(sig_s8_nl - sig_s8_lin_g)/sig_s8_lin_g:+5.2f}% vs Fisher, "
            f"mean S8 shift {mean_s8_nl:+.4f})"
        )
        print(f"    chi2_min(logT): {[round(x, 2) for x in chi2_prof]}")
        print(f"    dS8_hat(logT):  {[round(x, 4) for x in s8_shift_prof]}")
        nl_results[label] = {
            "logt_vals": logt_vals.tolist(),
            "chi2_min": [round(x, 3) for x in chi2_prof],
            "dS8_hat": [round(x, 5) for x in s8_shift_prof],
            "cond_sigma_S8": round(float(np.sqrt(var_S8_cond)), 5),
            "fisher_gauss_sigma_S8": sig_s8_lin_g,
            "linear_box_sigma_S8": sig_s8_lin_box,
            "exact_nl_baryon_box_sigma_S8": round(sig_s8_nl, 5),
            "nl_vs_fisher_pct": round(100.0 * (sig_s8_nl - sig_s8_lin_g) / sig_s8_lin_g, 2),
            "nl_mean_shift_S8": round(mean_s8_nl, 5),
        }

    # 3. Estimate connected non-Gaussian (cNG) trispectrum covariance impact
    # Standard 1-halo cNG for cosmic shear is ~20-35% of SSC variance on small scales (ell > 300),
    # and scales as 1/f_sky (same as Gaussian). As a conservative upper bound, test adding
    # 0.25x and 0.50x of cov_ssc (acting as an effective cNG proxy) to cov_g + cov_ssc.
    print("\n=== [3] CONNECTED NON-GAUSSIAN (cNG) COVARIANCE SENSITIVITY (all_lsx_mlhi) ===")
    best_regs = everything("lsx_mlhi", "lsx_mlhi", "lsx_mlhi")
    cng_results = {}
    base_s8 = combine_regions(best_regs)["sigma_S8"]
    for mult in (0.0, 0.25, 0.50, 1.00):
        # Inflate non-Gaussian block by (1 + mult) * cov_ssc
        mod_regs = []
        for r in best_regs:
            cov_mod = r.cov_g + (1.0 + mult) * r.cov_ssc
            Lc = np.linalg.cholesky(cov_mod)
            wJ = np.linalg.solve(Lc, r.jacobian)
            Fm = 0.5 * (wJ.T @ wJ + (wJ.T @ wJ).T)
            from dataclasses import replace
            mod_regs.append(replace(r, fisher=Fm))
        rm = combine_regions(mod_regs)
        ds8 = 100.0 * (rm["sigma_S8"] - base_s8) / base_s8
        print(f"  NG cov = (1 + {mult:.2f}) * SSC: s(S8)={rm['sigma_S8']:.5f} ({ds8:+.2f}%), FoM={rm['FoM_S8_Omega_m']:.1f}")
        cng_results[f"ssc_plus_{int(mult*100)}pct"] = {
            "sigma_S8": round(rm["sigma_S8"], 5),
            "diff_pct": round(ds8, 2),
            "FoM_S8_Omega_m": round(rm["FoM_S8_Omega_m"], 1),
        }

    out = {
        "flat_box_vs_gaussian": box_results,
        "nonlinear_baryon_ridge": nl_results,
        "cng_sensitivity": cng_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = Path(__file__).resolve().parent / "optimism_audit_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")
    return out


if __name__ == "__main__":
    run_optimism_audit()
