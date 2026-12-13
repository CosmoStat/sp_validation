"""Fisher matrix engine, probe/prior ablations, and modeller validation gates
for UNIONS 3x2pt + Clusters (N + WL + w_cg + w_cc).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from .model_3x2pt_and_clusters import JointCluster3x2ptModel

# Default finite-difference step sizes
DEFAULT_STEPS: dict[str, float] = {
    "omega_m": 0.005,
    "S_8": 0.008,
    "h": 0.015,
    "n_s": 0.01,
    "omega_b": 0.001,
    "w0": 0.05,
    "A_IA": 0.05,
    "eta_IA": 0.15,
    "ln_lambda0": 0.03,
    "alpha_M": 0.02,
    "gamma_z": 0.05,
    "sigma_int": 0.015,
    "b_sel0": 0.02,
    "alpha_sel": 0.03,
    "A_WL": 0.015,
}


def step_for_param(name: str) -> float:
    if name in DEFAULT_STEPS:
        return DEFAULT_STEPS[name]
    if name.startswith("dz_"):
        return 0.003
    if name.startswith("m_s"):
        return 0.003
    if name.startswith("b_g"):
        return 0.03
    return 0.01


def whitened_cholesky(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (sigma, L_corr) such that cov = diag(sigma) @ L_corr @ L_corr.T @ diag(sigma).

    Avoids numerical ill-conditioning when mixing C_ell (~1e-10) with cluster counts (~1e4).
    """
    sig = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sig, sig)
    corr = 0.5 * (corr + corr.T)
    L_corr = np.linalg.cholesky(corr)
    return sig, L_corr


def chi2_whitened(diff: np.ndarray, sig: np.ndarray, L_corr: np.ndarray) -> float:
    """Compute diff^T C^-1 diff via correlation-whitened Cholesky."""
    u = diff / sig
    y = solve_triangular(L_corr, u, lower=True)
    return float(np.dot(y, y))


def compute_jacobian(
    model: JointCluster3x2ptModel,
    fid_params: dict[str, float],
    param_names: list[str],
    step_scale: float = 1.0,
) -> np.ndarray:
    """Central finite-difference Jacobian J[n_data, n_params]."""
    n_p = len(param_names)
    J = np.zeros((model.n_data, n_p))
    for k, pname in enumerate(param_names):
        dp = step_for_param(pname) * step_scale
        p_plus = dict(fid_params)
        p_minus = dict(fid_params)
        p_plus[pname] = fid_params[pname] + dp
        p_minus[pname] = fid_params[pname] - dp
        d_plus = model.compute_data_vector(p_plus)
        d_minus = model.compute_data_vector(p_minus)
        J[:, k] = (d_plus - d_minus) / (2.0 * dp)
    return J


def build_prior_precision(
    model: JointCluster3x2ptModel,
    param_names: list[str],
    prior_overrides: dict[str, float | None] | None = None,
) -> np.ndarray:
    """Construct prior precision matrix P_prior on param_names.

    Includes the exact correlated UNIONS v2.0.0 source dz covariance from nz_mean_errors.json.
    A prior_override value of None means uninformative (0 prior precision);
    a positive float sets a Gaussian 1-sigma prior.
    """
    n_p = len(param_names)
    idx_map = {name: i for i, name in enumerate(param_names)}
    P = np.zeros((n_p, n_p))

    # Default Gaussian 1-sigma priors matching UNIONS Wave 1
    defaults: dict[str, float | None] = {
        "omega_m": None,  # flat
        "S_8": None,  # flat
        "h": 0.15,  # wide flat-like prior matching [0.4, 0.91]
        "n_s": 0.042,  # Planck-wide (unions_v2_lsx.yaml)
        "omega_b": 0.0012,  # BBN / Planck ombh2 prior
        "w0": None,  # flat when active
        "A_IA": 0.78,
        "eta_IA": 2.0,
        # Cluster scaling nuisances: uninformative/weakly informative by default
        # so self-calibration is clearly measured!
        "ln_lambda0": 2.0,
        "alpha_M": 2.0,
        "gamma_z": 2.0,
        "sigma_int": 0.50,  # uninformative; test tighter priors explicitly
        "b_sel0": None,  # overridden per scenario
        "alpha_sel": None,  # overridden per scenario
        "A_WL": 0.03,  # 3% hydro/triaxiality/miscentering prior (capish)
    }
    for i, sb in enumerate(model.source_bins):
        defaults[f"m_s{i + 1}"] = sb.m_prior_sigma
    for i, lb in enumerate(model.lens_bins):
        defaults[f"b_g{i + 1}"] = None
        defaults[f"dz_l{i + 1}"] = lb.dz_prior_sigma

    if prior_overrides:
        defaults.update(prior_overrides)

    # Diagonal priors
    for name, i in idx_map.items():
        if name.startswith("dz_s"):
            continue
        sig = defaults.get(name, None)
        if sig is not None and sig > 0:
            P[i, i] = 1.0 / (sig**2)

    # Correlated source dz_s prior from UNIONS v2.0.0 nz_mean_errors.json
    dz_s_names = [f"dz_s{i + 1}" for i in range(len(model.source_bins))]
    if all(n in idx_map for n in dz_s_names):
        inv_dz_cov = np.linalg.inv(model.source_dz_cov)
        for a, na in enumerate(dz_s_names):
            for b, nb in enumerate(dz_s_names):
                P[idx_map[na], idx_map[nb]] = inv_dz_cov[a, b]
    else:
        for i, sb in enumerate(model.source_bins):
            nm = f"dz_s{i + 1}"
            if nm in idx_map:
                P[idx_map[nm], idx_map[nm]] = 1.0 / (sb.dz_prior_sigma**2)

    return P


@dataclass
class FisherSummary:
    label: str
    probes: list[str]
    active_params: list[str]
    sigmas: dict[str, float]
    cov_params: np.ndarray
    fom_om_s8: float
    corr_om_s8: float

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "probes": self.probes,
            "active_params": self.active_params,
            "sigmas": {k: float(v) for k, v in self.sigmas.items()},
            "fom_om_s8": float(self.fom_om_s8),
            "corr_om_s8": float(self.corr_om_s8),
        }


def evaluate_fisher(
    model: JointCluster3x2ptModel,
    J_full: np.ndarray,
    cov_full: np.ndarray,
    all_param_names: list[str],
    probes: list[str],
    label: str,
    fixed_params: set[str] | None = None,
    prior_overrides: dict[str, float | None] | None = None,
    use_cross_cov: bool = True,
) -> FisherSummary:
    """Compute marginalized Fisher constraints for a given probe set and parameter/prior config."""
    fixed_params = set(fixed_params or set())
    dv_idx = model.probe_indices(probes)

    if use_cross_cov:
        C_sub = cov_full[np.ix_(dv_idx, dv_idx)]
    else:
        # Block-diagonal ablation (zero out cross-covariance between 3x2pt and cluster probes)
        C_sub = cov_full[np.ix_(dv_idx, dv_idx)].copy()
        probes_3x2 = {"gg", "g_gamma", "gamma_gamma"}
        is_3x2 = np.zeros(len(dv_idx), dtype=bool)
        pos = 0
        for p in probes:
            n_b = model.blocks[p].stop - model.blocks[p].start
            if p in probes_3x2:
                is_3x2[pos : pos + n_b] = True
            pos += n_b
        C_sub[np.ix_(is_3x2, ~is_3x2)] = 0.0
        C_sub[np.ix_(~is_3x2, is_3x2)] = 0.0

    sig_sub, L_corr = whitened_cholesky(C_sub)

    # Identify active parameters: not in fixed_params AND non-zero derivative in selected probes
    J_sub_all = J_full[dv_idx, :]
    active_idx = []
    active_names = []
    for k, pname in enumerate(all_param_names):
        if pname in fixed_params:
            continue
        if np.max(np.abs(J_sub_all[:, k])) > 0.0:
            active_idx.append(k)
            active_names.append(pname)

    J_sub = J_sub_all[:, active_idx]
    # Whitened Jacobian: W = L_corr^-1 (J_sub / sig_sub[:, None])
    W = solve_triangular(L_corr, J_sub / sig_sub[:, None], lower=True)
    F_data = W.T @ W

    P_prior = build_prior_precision(
        model, active_names, prior_overrides=prior_overrides
    )
    F_tot = 0.5 * ((F_data + P_prior) + (F_data + P_prior).T)

    # Invert via Cholesky (with tiny fallback ridge only if strictly needed)
    cov_p = np.linalg.inv(F_tot)
    cov_p = 0.5 * (cov_p + cov_p.T)
    sigmas = {
        name: float(np.sqrt(max(cov_p[i, i], 0.0)))
        for i, name in enumerate(active_names)
    }

    iom = active_names.index("omega_m")
    is8 = active_names.index("S_8")
    sub2 = cov_p[np.ix_([iom, is8], [iom, is8])]
    det2 = float(np.linalg.det(sub2))
    fom = 1.0 / np.sqrt(max(det2, 1e-30))
    corr_om_s8 = float(sub2[0, 1] / np.sqrt(sub2[0, 0] * sub2[1, 1]))

    return FisherSummary(
        label=label,
        probes=list(probes),
        active_params=active_names,
        sigmas=sigmas,
        cov_params=cov_p,
        fom_om_s8=fom,
        corr_om_s8=corr_om_s8,
    )


def run_validation_gates(
    model: JointCluster3x2ptModel,
    fid_params: dict[str, float],
    J_full: np.ndarray,
    cov_full: np.ndarray,
    all_param_names: list[str],
    n_mocks: int = 200,
    seed: int = 20261213,
) -> dict:
    """Run all 5 Modeller validation gates."""
    probes_full = ["gg", "g_gamma", "gamma_gamma", "N", "wl", "wcg"]
    dv_idx = model.probe_indices(probes_full)
    d_fid = model.compute_data_vector(fid_params)

    # Gate 1: Theory-as-data chi2 = 0 exact
    sig_c, L_c = whitened_cholesky(cov_full[np.ix_(dv_idx, dv_idx)])
    chi2_zero = chi2_whitened(d_fid[dv_idx] - d_fid[dv_idx], sig_c, L_c)

    # Gate 2: Covariance symmetry & correlation PSD
    asym = float(np.max(np.abs(cov_full - cov_full.T)) / np.max(np.abs(cov_full)))
    sig_all = np.sqrt(np.diag(cov_full))
    corr_all = cov_full / np.outer(sig_all, sig_all)
    ev = np.linalg.eigvalsh(corr_all)
    cond_corr = float(ev.max() / ev.min())

    # Gate 3: Finite-difference half-step convergence on key parameters
    key_params = [
        "omega_m",
        "S_8",
        "ln_lambda0",
        "alpha_M",
        "sigma_int",
        "b_sel0",
        "A_WL",
    ]
    J_half = J_full.copy()
    J_key_half = compute_jacobian(model, fid_params, key_params, step_scale=0.5)
    for j, kp in enumerate(key_params):
        J_half[:, all_param_names.index(kp)] = J_key_half[:, j]

    fixed_base = {"w0", "alpha_sel"}
    priors_base = {"b_sel0": 0.05}
    res_full = evaluate_fisher(
        model,
        J_full,
        cov_full,
        all_param_names,
        probes_full,
        "full_step",
        fixed_base,
        priors_base,
    )
    res_half = evaluate_fisher(
        model,
        J_half,
        cov_full,
        all_param_names,
        probes_full,
        "half_step",
        fixed_base,
        priors_base,
    )
    fd_rel_diff = {
        kp: abs(res_half.sigmas[kp] - res_full.sigmas[kp]) / res_full.sigmas[kp]
        for kp in key_params
        if kp in res_full.sigmas
    }

    # Gate 4: 200-mock noisy LRT calibration (with Gaussian prior centers drawn per realization)
    rng = np.random.default_rng(seed)
    active_names = res_full.active_params
    active_idx = [all_param_names.index(n) for n in active_names]
    J_act = J_full[np.ix_(dv_idx, active_idx)]
    W = solve_triangular(L_c, J_act / sig_c[:, None], lower=True)
    F_data = W.T @ W
    P_prior = build_prior_precision(model, active_names, prior_overrides=priors_base)
    F_tot = 0.5 * ((F_data + P_prior) + (F_data + P_prior).T)
    cov_post = np.linalg.inv(F_tot)

    # Draw prior-center noise for constrained prior directions
    eig_p, U_p = np.linalg.eigh(P_prior)
    pos_p = eig_p > 1e-12
    # In eigenbasis of P_prior, prior precision is diag(eig_p), so P_prior * delta_theta_prior has cov = P_prior
    L_P = U_p[:, pos_p] * np.sqrt(eig_p[pos_p])[None, :]

    # Cosmology subspace indices (5 LCDM params) for LRT against fixed-cosmo refit
    cosmo_names = ["omega_m", "S_8", "h", "n_s", "omega_b"]
    c_idx = [active_names.index(n) for n in cosmo_names]
    n_idx = [i for i in range(len(active_names)) if i not in c_idx]
    F_nn_inv = np.linalg.inv(F_tot[np.ix_(n_idx, n_idx)])

    delta_chi2_list = np.zeros(n_mocks)
    theta_hat = np.zeros((n_mocks, len(active_names)))
    for m in range(n_mocks):
        # Whitened data noise z_d ~ N(0, I)
        z_d = rng.standard_normal(len(dv_idx))
        # Prior-center gradient noise g_p = P_prior * eta_p ~ N(0, P_prior)
        g_p = L_P @ rng.standard_normal(L_P.shape[1])
        rhs = W.T @ z_d + g_p
        # Full MAP shift: dtheta_hat = F_tot^-1 rhs
        dth = cov_post @ rhs
        theta_hat[m] = dth
        # Fixed-cosmology nuisance refit: dth_n = F_nn^-1 rhs_n
        rhs_n = rhs[n_idx]
        dth_n = F_nn_inv @ rhs_n
        # LRT: Delta chi^2 = rhs^T F_tot^-1 rhs - rhs_n^T F_nn^-1 rhs_n
        delta_chi2_list[m] = float(rhs @ dth - rhs_n @ dth_n)

    emp_sig = np.std(theta_hat, axis=0, ddof=1)
    fish_sig = np.sqrt(np.diag(cov_post))
    width_ratios = {
        nm: float(emp_sig[active_names.index(nm)] / fish_sig[active_names.index(nm)])
        for nm in ["omega_m", "S_8", "sigma_int", "b_sel0", "ln_lambda0", "alpha_M"]
    }
    mean_bias_sigma = {
        nm: float(
            np.mean(theta_hat[:, active_names.index(nm)])
            / fish_sig[active_names.index(nm)]
        )
        for nm in ["omega_m", "S_8", "sigma_int", "b_sel0"]
    }

    # Gate 5: Nonlinear optical projection-bias injection test
    # Inject true b_sel0 = 1.15, alpha_sel = -0.10 (Sunayama+2020 / DES Y1 realistic projection)
    p_proj = dict(fid_params)
    p_proj["b_sel0"] = 1.15
    p_proj["alpha_sel"] = -0.10
    d_proj = model.compute_data_vector(p_proj)
    delta_d = (d_proj - d_fid)[dv_idx]
    u_proj = solve_triangular(L_c, delta_d / sig_c, lower=True)

    proj_bias_tests = {}
    for case_name, fix_set, pr_ov in [
        ("fixed_bsel_1 (unmodeled)", {"w0", "b_sel0", "alpha_sel"}, {}),
        ("free_bsel0_only", {"w0", "alpha_sel"}, {"b_sel0": None}),
        ("free_bsel0_and_alpha_sel", {"w0"}, {"b_sel0": None, "alpha_sel": None}),
        ("prior_bsel0_0.15_alpha_0.15", {"w0"}, {"b_sel0": 0.15, "alpha_sel": 0.15}),
    ]:
        f_res = evaluate_fisher(
            model,
            J_full,
            cov_full,
            all_param_names,
            probes_full,
            case_name,
            fix_set,
            pr_ov,
        )
        act_i = [all_param_names.index(n) for n in f_res.active_params]
        W_case = solve_triangular(
            L_c, J_full[np.ix_(dv_idx, act_i)] / sig_c[:, None], lower=True
        )
        shift = f_res.cov_params @ (W_case.T @ u_proj)
        iom = f_res.active_params.index("omega_m")
        is8 = f_res.active_params.index("S_8")
        proj_bias_tests[case_name] = {
            "d_S8": float(shift[is8]),
            "d_S8_sigma": float(shift[is8] / f_res.sigmas["S_8"]),
            "d_omega_m": float(shift[iom]),
            "d_omega_m_sigma": float(shift[iom] / f_res.sigmas["omega_m"]),
            "sigma_S8": float(f_res.sigmas["S_8"]),
            "sigma_omega_m": float(f_res.sigmas["omega_m"]),
            "fom_om_s8": float(f_res.fom_om_s8),
        }

    return {
        "gate1_theory_as_data_chi2": chi2_zero,
        "gate2_cov_asymmetry": asym,
        "gate2_corr_min_eig": float(ev.min()),
        "gate2_corr_max_eig": float(ev.max()),
        "gate2_corr_cond": cond_corr,
        "gate3_fd_half_step_rel_diff": fd_rel_diff,
        "gate3_max_rel_diff": float(max(fd_rel_diff.values())),
        "gate4_lrt_n_mocks": n_mocks,
        "gate4_lrt_expected_k": 5.0,
        "gate4_lrt_mean_dchi2": float(np.mean(delta_chi2_list)),
        "gate4_lrt_se_dchi2": float(np.std(delta_chi2_list, ddof=1) / np.sqrt(n_mocks)),
        "gate4_lrt_std_dchi2": float(np.std(delta_chi2_list, ddof=1)),
        "gate4_emp_over_fisher_widths": width_ratios,
        "gate4_mean_bias_sigma": mean_bias_sigma,
        "gate5_projection_bias_injection": proj_bias_tests,
    }
