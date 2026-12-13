"""Wave 2: Mitigate UNIONS blue-source IA size zero-crossing stealth bias.

Compares four candidate IA mitigation families on synthetic UNIONS v2.0.0 3x2pt
data vectors (both LSx 5-bin and LSx+frostz+overlap 7-bin) injected with realistic
red/blue size zero-crossing IA profiles:
  (a) Two-population red/blue IA model (constant, size-slope, + LSx red prior, + TATT)
  (b) Free per-bin linear A_IA(z_i) (NLA-perbin, TATT-perbin)
  (c) Low-order continuous Chebyshev A_IA(z) (Cheb-1, Cheb-2, + TATT)
  (d) Source size-splitting at R_e = 4.6 kpc (8 source bins, exact UNIONS fractions)
      + external LSx IA priors

Quantifies residual S8 bias (Fisher + direct nonlinear MAP cross-checks, targeting
< 0.15 sigma), sigma(S8) penalty, and internal detection significance of the
zero-crossing (unsplit chi^2, slope SNR, bin-4 negative sign SNR, and size-split
Delta A1 SNR).

Strictly synthetic / noiseless theory forecasts only (never touches real UNIONS shear).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from ia_3x2pt_engine import (
    CHEB_Z_RANGE_DEFAULT,
    FIDUCIAL_COSMO,
    UNIONS_DZ_S_CORR,
    UNIONS_DZ_S_SIGMA,
    UNIONS_F_BLUE,
    UNIONS_F_RED,
    UNIONS_RE_MED_KPC,
    BinSpec,
    IAParams,
    SurveySpec,
    Theory3x2ptTATT,
    build_default_survey,
    build_fit_model,
    build_layout,
    evaluate_model_vector,
    fisher_bias_and_chi2,
    nonlinear_map_fit,
)

IA_PARAM_NAMES = {
    "A1",
    "eta1",
    "A2",
    "eta2",
    "b_TA",
    "c0",
    "c1",
    "c2",
    "A1_red",
    "A1_blue",
    "A1_blue0",
    "alpha_blue",
}


def compute_fisher_cached(
    engine: Theory3x2ptTATT,
    layout,
    model,
    cov: np.ndarray,
    icov: np.ndarray,
    col_cache: dict[str, np.ndarray],
    d0_cached: np.ndarray | None = None,
) -> dict:
    """Exact central-difference Fisher reusing identical non-IA Jacobian columns at the same fiducial."""
    n_p = len(model.param_names)
    d0 = (
        evaluate_model_vector(engine, layout, model, model.fiducial)
        if d0_cached is None
        else d0_cached
    )
    jac = np.zeros((layout.n_data, n_p), dtype=float)
    for k, pname in enumerate(model.param_names):
        is_ia = pname in IA_PARAM_NAMES or pname.startswith("A1_b")
        if (not is_ia) and (pname in col_cache):
            jac[:, k] = col_cache[pname]
            continue
        step = model.steps[k]
        tp = model.fiducial.copy()
        tm = model.fiducial.copy()
        tp[k] += step
        tm[k] -= step
        dp = evaluate_model_vector(engine, layout, model, tp)
        dm = evaluate_model_vector(engine, layout, model, tm)
        col = (dp - dm) / (2.0 * step)
        jac[:, k] = col
        if not is_ia:
            col_cache[pname] = col

    fisher_data = jac.T @ icov @ jac
    fisher_tot = fisher_data + model.prior_prec
    diag_s = np.sqrt(np.diag(fisher_tot))
    f_scaled = fisher_tot / np.outer(diag_s, diag_s)
    param_cov = np.linalg.inv(f_scaled) / np.outer(diag_s, diag_s)
    sigmas = np.sqrt(np.diag(param_cov))
    return {
        "d0": d0,
        "jac": jac,
        "icov": icov,
        "fisher_data": fisher_data,
        "fisher_tot": fisher_tot,
        "param_cov": param_cov,
        "sigmas": dict(zip(model.param_names, sigmas.tolist())),
    }


# Exact UNIONS v2.0.0 shear-weighted fractions below R_e = 4.6 kpc from Pando
# (intrinsic_alignments/size-alignment-paper/unions-blue-sources-straddle-the-crossing)
UNIONS_F_SMALL_46 = np.array([0.85, 0.70, 0.53, 0.37])
UNIONS_F_LARGE_46 = 1.0 - UNIONS_F_SMALL_46

# Blue small/large A1 at R_e = 4.6 kpc from Pando table
A1_BLUE_SMALL_46 = np.array([1.31, 1.04, 0.86, 0.72])
A1_BLUE_LARGE_46 = np.array([-0.31, -0.48, -0.67, -0.85])


def build_zero_crossing_injections(z_means: list[float]) -> dict[str, dict]:
    """Build 7 synthetic IA truths probing the UNIONS blue size zero-crossing."""
    a1_blue_pooled = np.array([1.06, 0.59, 0.14, -0.27])
    a1_blue_z0 = np.array([0.93, 0.24, -0.33, -0.82])
    a1_blue_faint = a1_blue_pooled - 0.50  # luminosity/mass shift (-0.5)
    a1_red_4 = np.full(4, 4.0)
    a1_red_45 = np.full(4, 4.5)
    zm = np.asarray(z_means, dtype=float)
    a1_red_evol = 4.0 * ((1.0 + zm) / (1.0 + 0.62)) ** (-1.0)

    mix_pooled = (UNIONS_F_RED * a1_red_4 + UNIONS_F_BLUE * a1_blue_pooled).tolist()
    mix_strong = (UNIONS_F_RED * a1_red_4 + UNIONS_F_BLUE * a1_blue_z0).tolist()
    mix_faint = (UNIONS_F_RED * a1_red_4 + UNIONS_F_BLUE * a1_blue_faint).tolist()
    mix_redevol = (UNIONS_F_RED * a1_red_evol + UNIONS_F_BLUE * a1_blue_z0).tolist()

    # Smooth continuous A1(z) crossing zero across the tomographic bin widths
    z_knots = (0.0, float(zm[0]), float(zm[1]), float(zm[2]), float(zm[3]), 1.5, 2.0)
    a_knots = (
        float(mix_strong[0] + 0.35),
        float(mix_strong[0]),
        float(mix_strong[1]),
        float(mix_strong[2]),
        float(mix_strong[3]),
        float(mix_strong[3] - 0.35),
        float(mix_strong[3] - 0.35),
    )

    # Simultaneous blue zero-crossing + Red TATT (A1_red=4.5, b_TA_red=1, A2_red=-1)
    mix_redtatt_a1 = (UNIONS_F_RED * a1_red_45 + UNIONS_F_BLUE * a1_blue_z0).tolist()
    mix_redtatt_a1d = (UNIONS_F_RED * a1_red_45 * 1.0).tolist()
    mix_redtatt_a2 = (UNIONS_F_RED * (-1.0)).tolist()

    return {
        "Mix-SizeCross": {
            "desc": f"Pooled LSx blue A1(R_e) + red A1=4.0 -> A1_mix={[round(x, 2) for x in mix_pooled]}",
            "ia": IAParams(A1_bins=mix_pooled, A2=0.0, b_TA=0.0),
            "a1_bins_true": mix_pooled,
        },
        "Mix-StrongCross": {
            "desc": f"z0 LSx blue A1(R_e) (sign flip!) + red A1=4.0 -> A1_mix={[round(x, 2) for x in mix_strong]}",
            "ia": IAParams(A1_bins=mix_strong, A2=0.0, b_TA=0.0),
            "a1_bins_true": mix_strong,
        },
        "Mix-ContinuousCross": {
            "desc": "Continuous z-evolving zero-crossing A1(z) matching Mix-StrongCross at bin z_mean",
            "ia": IAParams(A1_z_knots=(z_knots, a_knots), A2=0.0, b_TA=0.0),
            "a1_bins_true": mix_strong,
        },
        "Mix-FaintShift": {
            "desc": f"Faint/mass-shifted blue (-0.5) + red A1=4.0 -> A1_mix={[round(x, 2) for x in mix_faint]}",
            "ia": IAParams(A1_bins=mix_faint, A2=0.0, b_TA=0.0),
            "a1_bins_true": mix_faint,
        },
        "Mix-StrongCross-RedEvol": {
            "desc": f"z0 blue crossing + evolving red (eta_red=-1) -> A1_mix={[round(x, 2) for x in mix_redevol]}",
            "ia": IAParams(A1_bins=mix_redevol, A2=0.0, b_TA=0.0),
            "a1_bins_true": mix_redevol,
        },
        "Mix-StrongCross-RedTATT": {
            "desc": f"z0 blue crossing + Red TATT (A1r=4.5, bTAr=1, A2r=-1) -> A1_mix={[round(x, 2) for x in mix_redtatt_a1]}",
            "ia": IAParams(
                A1_bins=mix_redtatt_a1,
                A1delta_bins=mix_redtatt_a1d,
                A2_bins=mix_redtatt_a2,
            ),
            "a1_bins_true": mix_redtatt_a1,
        },
        "Null-NLA": {
            "desc": "Control: constant NLA A1=0.83 (no zero-crossing)",
            "ia": IAParams(A1=0.83, A2=0.0, b_TA=0.0),
            "a1_bins_true": [0.83, 0.83, 0.83, 0.83],
        },
    }


def _recompute_fisher_with_prior(
    fisher_res: dict,
    model_prior_prec: np.ndarray,
    extra_prec: np.ndarray,
    d_true: np.ndarray,
    param_names: list[str],
    d0: np.ndarray,
    replace_diag_indices: list[int] | None = None,
) -> dict:
    """Fast analytic Fisher bias/sigma update when applying external Gaussian priors.

    Note: The external prior is centered at model.fiducial; pass replace_diag_indices
    to replace (rather than add to) wide flat base priors on those diagonal entries.
    """
    prec = model_prior_prec.copy()
    if replace_diag_indices:
        for idx in replace_diag_indices:
            prec[idx, idx] = 0.0
    prec = prec + extra_prec
    ftot = fisher_res["fisher_data"] + prec
    diag_s = np.sqrt(np.diag(ftot))
    pcov = np.linalg.inv(ftot / np.outer(diag_s, diag_s)) / np.outer(diag_s, diag_s)
    sigmas = dict(zip(param_names, np.sqrt(np.diag(pcov)).tolist()))

    delta_d = d_true - d0
    icov = fisher_res["icov"]
    jac = fisher_res["jac"]
    delta_theta = pcov @ (jac.T @ icov @ delta_d)
    resid = delta_d - jac @ delta_theta
    chi2_resid = float(resid @ icov @ resid)
    chi2_prior = float(delta_theta @ prec @ delta_theta)
    biases = dict(zip(param_names, delta_theta.tolist()))
    return {
        "biases": biases,
        "sigmas": sigmas,
        "param_cov": pcov,
        "dS8": biases["S8"],
        "sigma_S8": sigmas["S8"],
        "dS8_over_sigma": biases["S8"] / sigmas["S8"],
        "dOm": biases["Omega_m"],
        "sigma_Om": sigmas["Omega_m"],
        "dOm_over_sigma": biases["Omega_m"] / sigmas["Omega_m"],
        "chi2_resid": chi2_resid,
        "chi2_tot": chi2_resid + chi2_prior,
    }


def _unsplit_crossing_diagnostics(
    model_name: str,
    model_spec,
    fisher_res: dict,
    fit_res: dict,
    z_means: list[float],
) -> dict:
    """Compute internal zero-crossing detection diagnostics from an unsplit fit."""
    names = model_spec.param_names
    pcov = fisher_res["param_cov"]
    theta_hat = model_spec.fiducial + np.array([fit_res["biases"][k] for k in names])
    diag: dict[str, float] = {}

    if model_name in ("cheb_1", "cheb_2", "cheb_1_tatt", "cheb_2_tatt"):
        i_c1 = names.index("c1")
        sig_c1 = float(math.sqrt(pcov[i_c1, i_c1]))
        diag["c1_hat"] = float(theta_hat[i_c1])
        diag["sigma_c1"] = sig_c1
        diag["slope_snr"] = float(-theta_hat[i_c1] / sig_c1)

        # Evaluate A1(z) at bin 1 and bin 4 z_mean, plus their difference
        z_arr = np.array([z_means[0], z_means[-1]])
        z_lo, z_hi = CHEB_Z_RANGE_DEFAULT
        u = np.clip(2.0 * (z_arr - z_lo) / (z_hi - z_lo) - 1.0, -1.0, 1.0)
        v1 = np.zeros(len(names))
        v4 = np.zeros(len(names))
        i_c0 = names.index("c0")
        v1[i_c0], v4[i_c0] = 1.0, 1.0
        v1[i_c1], v4[i_c1] = u[0], u[1]
        if "c2" in names:
            i_c2 = names.index("c2")
            v1[i_c2] = 2.0 * u[0] ** 2 - 1.0
            v4[i_c2] = 2.0 * u[1] ** 2 - 1.0
        a1_1 = float(v1 @ theta_hat)
        a1_4 = float(v4 @ theta_hat)
        sig_4 = float(math.sqrt(v4 @ pcov @ v4))
        vd = v1 - v4
        sig_diff = float(math.sqrt(vd @ pcov @ vd))
        diag["A1_z1_hat"] = a1_1
        diag["A1_z4_hat"] = a1_4
        diag["sigma_A1_z4"] = sig_4
        diag["z4_negative_snr"] = float(-a1_4 / sig_4)
        diag["delta_A1_14_snr"] = float((a1_1 - a1_4) / sig_diff)

    elif model_name in ("nla_perbin", "tatt_perbin"):
        i0 = names.index("A1_b0")
        i3 = names.index("A1_b3")
        a1_1 = float(theta_hat[i0])
        a1_4 = float(theta_hat[i3])
        sig_4 = float(math.sqrt(pcov[i3, i3]))
        vd = np.zeros(len(names))
        vd[i0] = 1.0
        vd[i3] = -1.0
        sig_diff = float(math.sqrt(vd @ pcov @ vd))
        diag["A1_z1_hat"] = a1_1
        diag["A1_z4_hat"] = a1_4
        diag["sigma_A1_z4"] = sig_4
        diag["z4_negative_snr"] = float(-a1_4 / sig_4)
        diag["delta_A1_14_snr"] = float((a1_1 - a1_4) / sig_diff)

    elif model_name in ("twopop_size", "twopop_size_tatt"):
        i_a = names.index("alpha_blue")
        sig_a = float(math.sqrt(pcov[i_a, i_a]))
        diag["alpha_blue_hat"] = float(theta_hat[i_a])
        diag["sigma_alpha_blue"] = sig_a
        diag["slope_snr"] = float(-theta_hat[i_a] / sig_a)

    return diag


def build_realistic_size_split_survey(
    base: SurveySpec,
    use_exact_unions_fractions: bool = True,
) -> tuple[SurveySpec, dict[str, IAParams]]:
    """Build 8-source-bin size-split survey at R_e = 4.6 kpc with exact UNIONS fractions.

    Constructs small (R_e < 4.6 kpc) and large (R_e > 4.6 kpc) sub-bins in each of
    the 4 UNIONS tomographic bins. In each bin, the weighted mean of small & large IA
    matches the unsplit Mix-SizeCross / Mix-StrongCross / Mix-FaintShift truths while
    preserving the LSx size-split amplitude difference Delta A1_blue ~ 1.5.
    """
    f_sm = UNIONS_F_SMALL_46 if use_exact_unions_fractions else np.full(4, 0.5)
    f_lg = 1.0 - f_sm

    new_sources: list[BinSpec] = []
    for j, b in enumerate(base.sources):
        for tag, frac in (("small", float(f_sm[j])), ("large", float(f_lg[j]))):
            new_sources.append(
                BinSpec(
                    name=f"{b.name}_{tag}",
                    z=b.z,
                    nz=b.nz,
                    n_eff_arcmin2=frac * b.n_eff_arcmin2,
                    z_mean=b.z_mean,
                    sigma_e=b.sigma_e,
                    dz_sigma=b.dz_sigma,
                    m_sigma=b.m_sigma,
                )
            )

    # 8x8 source dz covariance: inherit 4x4 inter-bin correlation, 0.95 intra-bin small-large corr
    dz_cov = np.zeros((8, 8), dtype=float)
    for a in range(8):
        ba, ta = divmod(a, 2)
        for c in range(8):
            bc, tc = divmod(c, 2)
            r = UNIONS_DZ_S_CORR[ba, bc]
            if ba == bc and ta != tc:
                r = 0.95
            dz_cov[a, c] = r * UNIONS_DZ_S_SIGMA[ba] * UNIONS_DZ_S_SIGMA[bc]

    survey_split = SurveySpec(
        name=f"{base.name}_sizesplit_{'exact' if use_exact_unions_fractions else '5050'}",
        area_deg2=base.area_deg2,
        lenses=base.lenses,
        sources=new_sources,
        ell_edges=base.ell_edges,
        ell_eff=base.ell_eff,
        shear_ell_range=base.shear_ell_range,
        lens_ell_min=base.lens_ell_min,
        lens_kmax_gg=base.lens_kmax_gg,
        lens_kmax_gl=base.lens_kmax_gl,
        include_overlapping_gl=base.include_overlapping_gl,
        source_dz_cov=dz_cov,
        include_ssc=base.include_ssc,
    )

    # Build consistent 8-bin IA truths whose f_sm * A_sm + f_lg * A_lg = A_mix
    # Red galaxies (f_red) contribute +4.0 to both halves; blue galaxies split with Delta A1_blue
    delta_blue = A1_BLUE_SMALL_46 - A1_BLUE_LARGE_46  # [1.62, 1.52, 1.53, 1.57]
    delta_mix = UNIONS_F_BLUE * delta_blue  # [1.377, 1.201, 1.346, 1.413]

    def _split_from_mix(a1_mix: np.ndarray, d_mix: np.ndarray) -> list[float]:
        # Solve: f_sm * a_sm + f_lg * a_lg = a_mix,  a_sm - a_lg = d_mix
        # => a_lg = a_mix - f_sm * d_mix,  a_sm = a_lg + d_mix
        a_lg = a1_mix - f_sm * d_mix
        a_sm = a_lg + d_mix
        out: list[float] = []
        for j in range(4):
            out.extend([float(a_sm[j]), float(a_lg[j])])
        return out

    a1_blue_pooled = np.array([1.06, 0.59, 0.14, -0.27])
    a1_blue_z0 = np.array([0.93, 0.24, -0.33, -0.82])
    a1_blue_faint = a1_blue_pooled - 0.50
    a1_red_4 = np.full(4, 4.0)
    a1_red_45 = np.full(4, 4.5)

    mix_pooled = UNIONS_F_RED * a1_red_4 + UNIONS_F_BLUE * a1_blue_pooled
    mix_strong = UNIONS_F_RED * a1_red_4 + UNIONS_F_BLUE * a1_blue_z0
    mix_faint = UNIONS_F_RED * a1_red_4 + UNIONS_F_BLUE * a1_blue_faint
    mix_redtatt_a1 = UNIONS_F_RED * a1_red_45 + UNIONS_F_BLUE * a1_blue_z0

    a1_rt_8 = _split_from_mix(mix_redtatt_a1, delta_mix)
    a1d_rt_8 = []
    a2_rt_8 = []
    for j in range(4):
        a1d_rt_8.extend([float(UNIONS_F_RED[j] * 4.5), float(UNIONS_F_RED[j] * 4.5)])
        a2_rt_8.extend(
            [float(UNIONS_F_RED[j] * (-1.0)), float(UNIONS_F_RED[j] * (-1.0))]
        )

    ia_truths = {
        "Mix-SizeCross": IAParams(A1_bins=_split_from_mix(mix_pooled, delta_mix)),
        "Mix-StrongCross": IAParams(A1_bins=_split_from_mix(mix_strong, delta_mix)),
        "Mix-FaintShift": IAParams(A1_bins=_split_from_mix(mix_faint, delta_mix)),
        "Mix-StrongCross-RedTATT": IAParams(
            A1_bins=a1_rt_8, A1delta_bins=a1d_rt_8, A2_bins=a2_rt_8
        ),
    }
    return survey_split, ia_truths


def run_size_split_benchmark(
    base_survey: SurveySpec,
    sigma_s8_nla_unsplit: float,
    use_exact_unions_fractions: bool = True,
) -> dict:
    """Benchmark size-split 3x2pt (8 source bins) with and without external LSx priors."""
    s_split, ia_truths = build_realistic_size_split_survey(
        base_survey, use_exact_unions_fractions=use_exact_unions_fractions
    )
    eng = Theory3x2ptTATT(s_split)
    lay = build_layout(s_split, eng.cosmo_fid)

    # Fiducial for covariance & Fisher: Mix-SizeCross (realistic crossing)
    ia_fid = ia_truths["Mix-SizeCross"]
    cls_fid = eng.compute_all_cls(FIDUCIAL_COSMO, ia_fid)
    cov = eng.compute_covariance(cls_fid, lay)
    icov = np.linalg.inv(cov)

    # Precompute injected 8-bin data vectors
    d_injs = {
        name: eng.pack_vector(eng.compute_all_cls(FIDUCIAL_COSMO, ia_t), lay)
        for name, ia_t in ia_truths.items()
    }

    # Fit models: (1) 8-bin free NLA-perbin, (2) 8-bin free TATT-perbin (10 IA params)
    out = {
        "n_data": lay.n_data,
        "n_pairs": len(lay.pairs),
        "exact_fractions": use_exact_unions_fractions,
        "models": {},
    }

    col_cache_split: dict[str, np.ndarray] = {}
    for fm_base in ("nla_perbin", "tatt_perbin"):
        ia_f = (
            IAParams(A1_bins=ia_fid.A1_bins, A2=0.0, b_TA=0.0)
            if fm_base == "tatt_perbin"
            else ia_fid
        )
        m = build_fit_model(s_split, fm_base, ia_fid=ia_f)
        f = compute_fisher_cached(eng, lay, m, cov, icov, col_cache_split)
        names = m.param_names
        n_p = len(names)

        # Build external LSx prior precision matrices:
        # (i) uninformative
        # (ii) LSx Delta-A1 prior: sigma(A_sm - A_lg) = 0.25 per bin (immune to mass/lum offset!)
        # (iii) LSx Delta-A1 + (A2, b_TA) prior (if tatt_perbin)
        # (iv) LSx full per-subbin prior: sigma(A_sm, A_lg) = 0.35 (+ A2, b_TA = 0.25)
        prec_delta = np.zeros((n_p, n_p))
        for j in range(4):
            ism = names.index(f"A1_b{2 * j}")
            ilg = names.index(f"A1_b{2 * j + 1}")
            v = np.zeros(n_p)
            v[ism] = 1.0
            v[ilg] = -1.0
            prec_delta += np.outer(v, v) / (0.25**2)

        prec_delta_tatt = prec_delta.copy()
        if fm_base == "tatt_perbin":
            prec_delta_tatt[names.index("A2"), names.index("A2")] += 1.0 / (0.25**2)
            prec_delta_tatt[names.index("b_TA"), names.index("b_TA")] += 1.0 / (0.25**2)

        prec_full = np.zeros((n_p, n_p))
        for j in range(8):
            idx = names.index(f"A1_b{j}")
            prec_full[idx, idx] += 1.0 / (0.35**2)
        if fm_base == "tatt_perbin":
            prec_full[names.index("A2"), names.index("A2")] += 1.0 / (0.25**2)
            prec_full[names.index("b_TA"), names.index("b_TA")] += 1.0 / (0.25**2)

        prior_variants = [
            (f"sizesplit_{fm_base}_uninf", np.zeros((n_p, n_p))),
            (f"sizesplit_{fm_base}_lsx_delta", prec_delta_tatt),
            (f"sizesplit_{fm_base}_lsx_full", prec_full),
        ]

        for vname, extra_p in prior_variants:
            fits_out = {}
            for inj_name, d_true in d_injs.items():
                res = _recompute_fisher_with_prior(
                    f, m.prior_prec, extra_p, d_true, names, f["d0"]
                )
                # Compute Delta A1 = A_sm - A_lg posterior SNR (purely internal for _uninf;
                # includes external LSx prior precision for _lsx_delta / _lsx_full)
                pcov = res["param_cov"]
                theta_hat = m.fiducial + np.array([res["biases"][k] for k in names])
                # 4xN contrast matrix D for Delta A1_j = A1_sm_j - A1_lg_j
                D = np.zeros((4, n_p))
                for j in range(4):
                    D[j, names.index(f"A1_b{2 * j}")] = 1.0
                    D[j, names.index(f"A1_b{2 * j + 1}")] = -1.0
                delta_hat = D @ theta_hat
                cov_delta = D @ pcov @ D.T
                per_bin_snr = [
                    round(float(delta_hat[j] / math.sqrt(cov_delta[j, j])), 2)
                    for j in range(4)
                ]
                combined_snr = float(
                    math.sqrt(delta_hat @ np.linalg.inv(cov_delta) @ delta_hat)
                )

                # Check if A_large < 0 is detected in bin 4
                i_lg4 = names.index("A1_b7")
                lg4_neg_snr = float(-theta_hat[i_lg4] / math.sqrt(pcov[i_lg4, i_lg4]))

                fits_out[inj_name] = {
                    "dS8": res["dS8"],
                    "sigma_S8": res["sigma_S8"],
                    "dS8_over_sigma": res["dS8_over_sigma"],
                    "dOm_over_sigma": res["dOm_over_sigma"],
                    "chi2_resid": res["chi2_resid"],
                    "delta_A1_perbin_snr": per_bin_snr,
                    "delta_A1_combined_snr": round(combined_snr, 2),
                    "large_bin4_neg_snr": round(lg4_neg_snr, 2),
                }

            sig_s8 = fits_out["Mix-StrongCross"]["sigma_S8"]
            out["models"][vname] = {
                "sigma_S8": sig_s8,
                "s8_penalty_pct_vs_unsplit_nla": round(
                    100.0 * (sig_s8 / sigma_s8_nla_unsplit - 1.0), 2
                ),
                "fits": fits_out,
            }
            sc = fits_out["Mix-StrongCross"]
            rt = fits_out["Mix-StrongCross-RedTATT"]
            print(
                f"  {vname:34s}: sig(S8)={sig_s8:.4f} ({out['models'][vname]['s8_penalty_pct_vs_unsplit_nla']:+5.1f}%) | "
                f"StrongCross dS8/s={sc['dS8_over_sigma']:+.2f}, DeltaA1 SNR={sc['delta_A1_combined_snr']:.1f}σ | "
                f"RedTATT dS8/s={rt['dS8_over_sigma']:+.2f}"
            )

    return out


def run_benchmark(out_path: Path) -> dict:
    t_start = time.time()
    ia_fid_nla = IAParams(A1=0.83, eta1=0.0, A2=0.0, eta2=0.0, b_TA=0.0)
    ia_fid_tatt = IAParams(A1=0.70, eta1=-1.7, A2=-1.0, eta2=-2.0, b_TA=1.0)
    ia_fid_cheb = IAParams(cheb_coeffs=(0.83, 0.0, 0.0), A2=0.0, b_TA=0.0)
    ia_fid_cheb_tatt = IAParams(cheb_coeffs=(0.83, 0.0, 0.0), A2=0.0, b_TA=0.0)
    ia_fid_perbin_tatt = IAParams(A1=0.83, A2=0.0, b_TA=0.0)

    unsplit_models = [
        ("nla", ia_fid_nla, {}),
        ("nla_z", ia_fid_nla, {}),
        ("tatt", ia_fid_tatt, {}),
        ("twopop_const", ia_fid_nla, {}),
        ("twopop_size", ia_fid_nla, {}),
        ("twopop_size_lsxred", ia_fid_nla, {"A1_red": 0.5}),
        ("twopop_size_tatt", ia_fid_perbin_tatt, {}),
        ("cheb_1", ia_fid_cheb, {}),
        ("cheb_2", ia_fid_cheb, {}),
        ("cheb_1_tatt", ia_fid_cheb_tatt, {}),
        ("cheb_2_tatt", ia_fid_cheb_tatt, {}),
        ("nla_perbin", ia_fid_nla, {}),
        ("tatt_perbin", ia_fid_perbin_tatt, {}),
    ]

    # Map display name -> engine ia_model name
    engine_model_map = {
        "twopop_size_lsxred": "twopop_size",
    }

    configs = [
        ("unions_lsx_3x2pt", "lsx", False),
        ("unions_lsx_frostz_overlap", "lsx_frostz", True),
    ]

    results = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cheb_z_range": list(CHEB_Z_RANGE_DEFAULT),
            "unions_f_blue": UNIONS_F_BLUE.tolist(),
            "unions_re_med_kpc": UNIONS_RE_MED_KPC.tolist(),
            "unions_f_small_46": UNIONS_F_SMALL_46.tolist(),
        },
        "surveys": {},
    }

    for cfg_name, lens_kind, overlap in configs:
        print(f"\n================ {cfg_name} ================")
        survey = build_default_survey(
            lens_kind, shear_ell_range=(300.0, 1600.0), include_overlapping_gl=overlap
        )
        engine = Theory3x2ptTATT(survey)
        layout = build_layout(survey, engine.cosmo_fid, families=("gg", "gl", "ll"))
        z_means = [b.z_mean for b in survey.sources]
        injections = build_zero_crossing_injections(z_means)

        cls_fid = engine.compute_all_cls(FIDUCIAL_COSMO, ia_fid_nla)
        cov = engine.compute_covariance(cls_fid, layout)
        icov = np.linalg.inv(cov)

        # Precompute injected data vectors
        d_inj = {
            inj_name: engine.pack_vector(
                engine.compute_all_cls(FIDUCIAL_COSMO, spec["ia"]), layout
            )
            for inj_name, spec in injections.items()
        }

        # Compute Fisher matrices for all unsplit models (sharing identical non-IA columns per fiducial group)
        fishers = {}
        models = {}
        fid_groups = {
            "nla": "nla83",
            "nla_z": "nla83",
            "cheb_1": "nla83",
            "cheb_2": "nla83",
            "cheb_1_tatt": "nla83",
            "cheb_2_tatt": "nla83",
            "nla_perbin": "nla83",
            "tatt_perbin": "nla83",
            "tatt": "tatt",
            "twopop_const": "twopop_const",
            "twopop_size": "twopop_size",
            "twopop_size_lsxred": "twopop_size",
            "twopop_size_tatt": "twopop_size",
        }
        group_col_caches: dict[str, dict[str, np.ndarray]] = {}
        for label, ia_f, ia_priors in unsplit_models:
            eng_name = engine_model_map.get(label, label)
            m = build_fit_model(
                survey,
                eng_name,
                families=("gg", "gl", "ll"),
                ia_fid=ia_f,
                ia_prior_sigmas=ia_priors,
            )
            grp = fid_groups[label]
            if grp not in group_col_caches:
                group_col_caches[grp] = {}
            t1 = time.time()
            f = compute_fisher_cached(
                engine, layout, m, cov, icov, group_col_caches[grp]
            )
            models[label] = m
            fishers[label] = f
            n_ia = len(
                [
                    k
                    for k in m.param_names
                    if k in IA_PARAM_NAMES or k.startswith("A1_b")
                ]
            )
            print(
                f"  Fisher {label:20s} (n_ia={n_ia:d}, {time.time() - t1:4.1f}s): "
                f"sigma(S8)={f['sigmas']['S8']:.4f}, sigma(Om)={f['sigmas']['Omega_m']:.4f}"
            )

        sig_s8_nla = fishers["nla"]["sigmas"]["S8"]

        # Evaluate full bias matrix + internal crossing diagnostics
        matrix = {}
        for inj_name, spec in injections.items():
            matrix[inj_name] = {"desc": spec["desc"], "fits": {}}
            for label, _, _ in unsplit_models:
                res = fisher_bias_and_chi2(
                    d_inj[inj_name], fishers[label], models[label]
                )
                diag = _unsplit_crossing_diagnostics(
                    engine_model_map.get(label, label),
                    models[label],
                    fishers[label],
                    res,
                    z_means,
                )
                matrix[inj_name]["fits"][label] = {
                    "dS8": res["dS8"],
                    "sigma_S8": res["sigma_S8"],
                    "s8_penalty_pct_vs_nla": round(
                        100.0 * (res["sigma_S8"] / sig_s8_nla - 1.0), 2
                    ),
                    "dS8_over_sigma": res["dS8_over_sigma"],
                    "dOm_over_sigma": res["dOm_over_sigma"],
                    "chi2_resid": res["chi2_resid"],
                    "chi2_tot": res["chi2_tot"],
                    "diagnostics": diag,
                }

            # Also evaluate TATT hybrids with external LSx (A2, b_TA) priors (sigma=0.25)
            for tatt_lbl in (
                "tatt",
                "cheb_1_tatt",
                "cheb_2_tatt",
                "tatt_perbin",
                "twopop_size_tatt",
            ):
                m = models[tatt_lbl]
                f = fishers[tatt_lbl]
                n_p = len(m.param_names)
                extra_p = np.zeros((n_p, n_p))
                extra_p[m.param_names.index("A2"), m.param_names.index("A2")] = 1.0 / (
                    0.25**2
                )
                extra_p[m.param_names.index("b_TA"), m.param_names.index("b_TA")] = (
                    1.0 / (0.25**2)
                )
                if tatt_lbl == "twopop_size_tatt":
                    extra_p[
                        m.param_names.index("A1_red"), m.param_names.index("A1_red")
                    ] = 1.0 / (0.5**2)
                res_p = _recompute_fisher_with_prior(
                    f, m.prior_prec, extra_p, d_inj[inj_name], m.param_names, f["d0"]
                )
                matrix[inj_name]["fits"][f"{tatt_lbl}_lsxprior"] = {
                    "dS8": res_p["dS8"],
                    "sigma_S8": res_p["sigma_S8"],
                    "s8_penalty_pct_vs_nla": round(
                        100.0 * (res_p["sigma_S8"] / sig_s8_nla - 1.0), 2
                    ),
                    "dS8_over_sigma": res_p["dS8_over_sigma"],
                    "dOm_over_sigma": res_p["dOm_over_sigma"],
                    "chi2_resid": res_p["chi2_resid"],
                    "chi2_tot": res_p["chi2_tot"],
                }

        # Print compact summary table for Mix-StrongCross, Mix-ContinuousCross, Mix-StrongCross-RedTATT
        print(f"\n  --- Unsplit Summary ({cfg_name}) ---")
        for label, _, _ in unsplit_models:
            f_sc = matrix["Mix-StrongCross"]["fits"][label]
            f_cc = matrix["Mix-ContinuousCross"]["fits"][label]
            f_rt = matrix["Mix-StrongCross-RedTATT"]["fits"][label]
            print(
                f"  {label:20s} | sig(S8)={f_sc['sigma_S8']:.4f} ({f_sc['s8_penalty_pct_vs_nla']:+5.1f}%) | "
                f"StrongCross={f_sc['dS8_over_sigma']:+.2f}σ (χ²={f_sc['chi2_resid']:.2f}) | "
                f"ContCross={f_cc['dS8_over_sigma']:+.2f}σ | RedTATT={f_rt['dS8_over_sigma']:+.2f}σ"
            )

        # Direct nonlinear MAP cross-checks on key truths & mitigation models
        print(f"\n  --- Nonlinear MAP Cross-Checks ({cfg_name}) ---")
        map_checks = {}
        key_injs = ["Mix-StrongCross", "Mix-ContinuousCross", "Mix-StrongCross-RedTATT"]
        key_models = [
            "nla_z",
            "tatt",
            "twopop_size",
            "twopop_size_lsxred",
            "cheb_1",
            "cheb_2",
            "nla_perbin",
            "cheb_1_tatt",
            "cheb_2_tatt",
            "tatt_perbin",
        ]
        for inj_name in key_injs:
            map_checks[inj_name] = {}
            for lbl in key_models:
                m = models[lbl]
                f = fishers[lbl]
                f_res = fisher_bias_and_chi2(d_inj[inj_name], f, m)
                t_init = m.fiducial + np.array(
                    [f_res["biases"][k] for k in m.param_names]
                )
                # Two starts for nonlinear power-law models; Fisher start for linear-IA models
                if lbl in ("nla_z", "tatt"):
                    mres_fid = nonlinear_map_fit(
                        engine,
                        layout,
                        m,
                        cov,
                        d_inj[inj_name],
                        theta_init=m.fiducial,
                        max_nfev=12,
                        fisher_res=f,
                    )
                    mres_fsh = nonlinear_map_fit(
                        engine,
                        layout,
                        m,
                        cov,
                        d_inj[inj_name],
                        theta_init=t_init,
                        max_nfev=12,
                        fisher_res=f,
                    )
                    mres = (
                        mres_fid
                        if mres_fid["chi2_tot"] <= mres_fsh["chi2_tot"]
                        else mres_fsh
                    )
                else:
                    mres = nonlinear_map_fit(
                        engine,
                        layout,
                        m,
                        cov,
                        d_inj[inj_name],
                        theta_init=t_init,
                        max_nfev=10,
                        fisher_res=f,
                    )
                sig_s8 = f["sigmas"]["S8"]
                map_checks[inj_name][lbl] = {
                    "success": mres["success"],
                    "nfev": mres["nfev"],
                    "dS8": mres["dS8"],
                    "dS8_over_sigma": mres["dS8"] / sig_s8,
                    "dOm_over_sigma": mres["dOm"] / f["sigmas"]["Omega_m"],
                    "chi2_resid": mres["chi2_resid"],
                    "chi2_tot": mres["chi2_tot"],
                    "fisher_dS8_over_sigma": f_res["dS8_over_sigma"],
                    "theta_bf_ia": {
                        k: round(v, 4)
                        for k, v in mres["theta_bf"].items()
                        if k in IA_PARAM_NAMES or k.startswith("A1_b")
                    },
                }
                print(
                    f"    MAP {inj_name:23s} / {lbl:18s}: "
                    f"dS8/s={mres['dS8'] / sig_s8:+.2f} (Fsh {f_res['dS8_over_sigma']:+.2f}), "
                    f"χ²={mres['chi2_resid']:.2f}"
                )

        # Part 2: Size-split benchmark (exact UNIONS fractions, plus 50/50 check on lsx_frostz)
        print(
            f"\n  --- Size-Split Benchmark ({cfg_name}, exact UNIONS R_e=4.6 kpc fractions) ---"
        )
        size_split_exact = run_size_split_benchmark(
            survey, sig_s8_nla, use_exact_unions_fractions=True
        )
        size_split_5050 = None
        if cfg_name == "unions_lsx_frostz_overlap":
            print(
                f"\n  --- Size-Split Sensitivity ({cfg_name}, 50/50 per-bin median split) ---"
            )
            size_split_5050 = run_size_split_benchmark(
                survey, sig_s8_nla, use_exact_unions_fractions=False
            )

        results["surveys"][cfg_name] = {
            "n_data": layout.n_data,
            "n_pairs": len(layout.pairs),
            "z_means": z_means,
            "sigma_S8_nla": sig_s8_nla,
            "sigmas": {lbl: fishers[lbl]["sigmas"] for lbl, _, _ in unsplit_models},
            "matrix": matrix,
            "nonlinear_map_checks": map_checks,
            "size_split_exact": size_split_exact,
            "size_split_5050": size_split_5050,
        }

    results["meta"]["wall_seconds"] = round(time.time() - t_start, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(
        f"\nSaved Wave 2 blue-IA mitigation benchmark to {out_path} ({results['meta']['wall_seconds']}s)"
    )
    return results


if __name__ == "__main__":
    out = Path(__file__).parent / "results" / "blue_ia_zero_crossing_mitigation.json"
    run_benchmark(out)
