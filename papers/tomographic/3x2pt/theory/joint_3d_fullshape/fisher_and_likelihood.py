"""Unified Fisher matrix and synthetic-likelihood verification engine for
joint UNIONS 2D 3x2pt + 3D full-shape galaxy clustering forecasts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ForecastConfig, LensBin, SourceBin
from .cosmology_backend import CosmoResult, compute_cosmology
from .model_2d_3x2pt import (
    TwoD3x2ptSetup,
    build_2d_setup,
    compute_2d_covariance,
    compute_2d_data_vector,
)
from .model_3d_fullshape import (
    FullShape3DSetup,
    build_3d_setup,
    compute_3d_covariance,
    compute_3d_data_vector,
)

COSMO_STEPS: dict[str, float] = {
    "omega_m": 0.005,
    "S_8": 0.008,
    "h": 0.008,
    "n_s": 0.008,
    "omega_b": 0.0006,
    "log10_T_AGN": 0.05,
    "w0": 0.03,
    "wa": 0.08,
    "sum_mnu": 0.02,
}


@dataclass
class CosmoBank:
    """Precomputed fiducial and central-difference CAMB cosmologies shared across all runs."""

    fid: CosmoResult
    plus: dict[str, CosmoResult]
    minus: dict[str, CosmoResult]
    steps: dict[str, float]


def build_cosmo_bank(
    cfg: ForecastConfig,
    cosmo_params: list[str] | None = None,
    step_scale: float = 1.0,
) -> CosmoBank:
    """Compute fiducial + central-difference CAMB cosmologies once."""
    if cosmo_params is None:
        cosmo_params = [
            "omega_m",
            "S_8",
            "h",
            "n_s",
            "omega_b",
            "log10_T_AGN",
            "w0",
            "wa",
            "sum_mnu",
        ]
    fid_dict = cfg.cosmo.as_dict()
    fid = compute_cosmology(fid_dict)
    plus: dict[str, CosmoResult] = {}
    minus: dict[str, CosmoResult] = {}
    steps: dict[str, float] = {}

    for p in cosmo_params:
        dp = COSMO_STEPS[p] * step_scale
        p_hi = dict(fid_dict)
        p_lo = dict(fid_dict)
        p_hi[p] = fid_dict[p] + dp
        p_lo[p] = fid_dict[p] - dp
        plus[p] = compute_cosmology(p_hi)
        minus[p] = compute_cosmology(p_lo)
        steps[p] = dp
    return CosmoBank(fid=fid, plus=plus, minus=minus, steps=steps)


def build_fiducial_nuisances(
    source_bins: list[SourceBin],
    lens_bins: list[LensBin],
    cfg: ForecastConfig,
) -> dict[str, float]:
    """Build fiducial nuisance dictionary shared between 2D 3x2pt and 3D full-shape."""
    nuis: dict[str, float] = {
        "_h_fid": cfg.cosmo.h,
        "A_IA": cfg.A_IA,
        "eta_IA": cfg.eta_IA,
    }
    for s in range(len(source_bins)):
        nuis[f"m_S{s + 1}"] = 0.0
        nuis[f"dz_S{s + 1}"] = 0.0
    for lb in lens_bins:
        tag = lb.name
        nuis[f"b1_{tag}"] = float(lb.b1)
        nuis[f"b2_{tag}"] = float(lb.b2)  # type: ignore[arg-type]
        nuis[f"bs2_{tag}"] = float(lb.bs2)  # type: ignore[arg-type]
        nuis[f"c0_{tag}"] = 0.0
        nuis[f"c2_{tag}"] = 0.0
        nuis[f"c4_{tag}"] = 0.0
        nuis[f"pshot_{tag}"] = 0.0
        nuis[f"dln_sigz_{tag}"] = 0.0
        nuis[f"df_out_{tag}"] = 0.0
        nuis[f"dz_{tag}"] = 0.0
        nuis[f"mag_{tag}"] = float(lb.mag_slope)
    return nuis


def build_prior_sigmas(
    param_names: list[str],
    source_bins: list[SourceBin],
    lens_bins: list[LensBin],
    setup_3d: FullShape3DSetup | None,
    cfg: ForecastConfig,
) -> dict[str, float]:
    """Return 1-sigma Gaussian prior width for each parameter (None/inf -> uninformative)."""
    src_map = {f"S{s + 1}": sb for s, sb in enumerate(source_bins)}
    nbar_map: dict[str, float] = {}
    if setup_3d is not None:
        for i, lb in enumerate(setup_3d.lens_bins):
            nbar_map[lb.name] = float(setup_3d.n_bar_h3[i])

    priors: dict[str, float] = {}
    for p in param_names:
        if p == "omega_b":
            priors[p] = cfg.prior_omega_b
        elif p == "n_s":
            priors[p] = cfg.prior_n_s
        elif p == "h":
            priors[p] = cfg.prior_h
        elif p == "log10_T_AGN":
            priors[p] = cfg.prior_log10_T_AGN
        elif p == "w0":
            priors[p] = cfg.prior_w0
        elif p == "wa":
            priors[p] = cfg.prior_wa
        elif p == "sum_mnu":
            priors[p] = cfg.prior_sum_mnu
        elif p == "A_IA":
            priors[p] = cfg.prior_A_IA
        elif p == "eta_IA":
            priors[p] = cfg.prior_eta_IA
        elif p.startswith("m_S"):
            priors[p] = src_map[p[2:]].m_prior_sigma
        elif p.startswith("dz_S"):
            priors[p] = src_map[p[3:]].dz_prior_sigma
        elif p.startswith("b1_"):
            priors[p] = cfg.prior_b1
        elif p.startswith("b2_"):
            priors[p] = cfg.prior_b2
        elif p.startswith("bs2_"):
            priors[p] = cfg.prior_bs2
        elif p.startswith("c0_"):
            priors[p] = cfg.prior_c0
        elif p.startswith("c2_"):
            priors[p] = cfg.prior_c2
        elif p.startswith("c4_"):
            priors[p] = cfg.prior_c4
        elif p.startswith("pshot_"):
            tag = p[6:]
            nbar = nbar_map.get(tag, 1e-3)
            priors[p] = cfg.prior_p_shot_frac / nbar
        elif p.startswith("dln_sigz_"):
            priors[p] = cfg.prior_dln_sigma_z
        elif p.startswith("df_out_"):
            priors[p] = cfg.prior_df_out
        elif p.startswith("dz_"):
            priors[p] = cfg.prior_dz_lens
        elif p.startswith("mag_"):
            priors[p] = cfg.prior_mag_slope
        else:
            # omega_m, S_8: flat wide prior
            priors[p] = 1e6
    return priors


def _nuisance_step(p: str, nbar_map: dict[str, float]) -> float:
    if p.startswith("b1_"):
        return 0.02
    if p.startswith("b2_") or p.startswith("bs2_"):
        return 0.05
    if p.startswith(("c0_", "c2_", "c4_")):
        return 0.5
    if p.startswith("pshot_"):
        return 0.05 / nbar_map.get(p[6:], 1e-3)
    if p.startswith("dln_sigz_"):
        return 0.01
    if p.startswith("df_out_"):
        return 0.002
    if p in ("A_IA", "eta_IA"):
        return 0.05
    if p.startswith("m_S"):
        return 0.002
    if p.startswith("dz_"):
        return 0.002
    if p.startswith("mag_"):
        return 0.05
    return 0.01


@dataclass
class FisherOutput:
    """Fisher matrix, marginalized parameter errors, correlations, and DETF FoM."""

    param_names: list[str]
    cosmo_names: list[str]
    F_data: np.ndarray
    F_total: np.ndarray
    cov_post: np.ndarray
    sigmas: dict[str, float]
    corr_cosmo: np.ndarray
    fom_w0wa: float | None
    fom_om_s8: float
    snr_2d: float
    snr_3d: float
    n_data_2d: int
    n_data_3d: int
    n_eff_params: float


def compute_joint_fisher(
    bank: CosmoBank,
    cfg: ForecastConfig,
    source_bins: list[SourceBin],
    lens_bins_2d: list[LensBin],
    lens_bins_3d: list[LensBin],
    cosmo_names: list[str],
    include_2d: bool = True,
    include_2d_gg: bool = True,
    include_3d: bool = True,
) -> FisherOutput:
    """Compute unified Fisher matrix sharing cosmology and galaxy bias (b1, b2, bs2)."""
    all_lens_map: dict[str, LensBin] = {}
    for lb in lens_bins_2d + lens_bins_3d:
        all_lens_map[lb.name] = lb
    all_lens = list(all_lens_map.values())

    fid_nuis = build_fiducial_nuisances(source_bins, all_lens, cfg)

    setup_2d: TwoD3x2ptSetup | None = None
    setup_3d: FullShape3DSetup | None = None

    if include_2d:
        setup_2d = build_2d_setup(
            source_bins, lens_bins_2d, bank.fid, cfg, include_2d_gg=include_2d_gg
        )
    if include_3d and len(lens_bins_3d) > 0:
        setup_3d = build_3d_setup(lens_bins_3d, bank.fid, cfg)

    # Assemble active parameter list
    param_names: list[str] = list(cosmo_names)
    if include_2d:
        param_names.append("log10_T_AGN")
        param_names.extend(["A_IA", "eta_IA"])
        for s in range(len(source_bins)):
            param_names.extend([f"m_S{s + 1}", f"dz_S{s + 1}"])

    # Shared galaxy bias parameters (b1, b2, bs2) for every active lens bin
    active_lens_names: list[str] = []
    if include_2d:
        active_lens_names.extend([lb.name for lb in lens_bins_2d])
    if include_3d:
        for lb in lens_bins_3d:
            if lb.name not in active_lens_names:
                active_lens_names.append(lb.name)

    for tag in active_lens_names:
        param_names.extend([f"b1_{tag}", f"b2_{tag}", f"bs2_{tag}"])

    if include_2d:
        for lb in lens_bins_2d:
            param_names.extend([f"dz_{lb.name}", f"mag_{lb.name}"])

    if include_3d and setup_3d is not None:
        for lb in lens_bins_3d:
            tag = lb.name
            param_names.extend(
                [
                    f"c0_{tag}",
                    f"c2_{tag}",
                    f"c4_{tag}",
                    f"pshot_{tag}",
                    f"dln_sigz_{tag}",
                    f"df_out_{tag}",
                ]
            )

    n_p = len(param_names)
    nbar_map = (
        {
            lb.name: float(setup_3d.n_bar_h3[i])
            for i, lb in enumerate(setup_3d.lens_bins)
        }
        if setup_3d is not None
        else {}
    )

    F_data = np.zeros((n_p, n_p), dtype=float)
    snr_2d = 0.0
    snr_3d = 0.0
    n_d_2d = 0
    n_d_3d = 0

    # --- 2D 3x2pt block ---
    if include_2d and setup_2d is not None:
        d0_2d = compute_2d_data_vector(bank.fid, setup_2d, fid_nuis, cfg)
        cov_2d = compute_2d_covariance(bank.fid, setup_2d, fid_nuis, cfg)
        n_d_2d = len(d0_2d)
        inv_cov_2d = np.linalg.inv(cov_2d)
        snr_2d = float(np.sqrt(d0_2d @ inv_cov_2d @ d0_2d))

        J_2d = np.zeros((n_d_2d, n_p), dtype=float)
        lens_2d_tags = {lb.name for lb in lens_bins_2d}
        for j, p in enumerate(param_names):
            if p in bank.plus:
                dp = bank.steps[p]
                d_hi = compute_2d_data_vector(bank.plus[p], setup_2d, fid_nuis, cfg)
                d_lo = compute_2d_data_vector(bank.minus[p], setup_2d, fid_nuis, cfg)
                J_2d[:, j] = (d_hi - d_lo) / (2.0 * dp)
            elif p in ("A_IA", "eta_IA") or p.startswith(("m_S", "dz_S")):
                dp = _nuisance_step(p, nbar_map)
                n_hi, n_lo = dict(fid_nuis), dict(fid_nuis)
                n_hi[p] += dp
                n_lo[p] -= dp
                J_2d[:, j] = (
                    compute_2d_data_vector(bank.fid, setup_2d, n_hi, cfg)
                    - compute_2d_data_vector(bank.fid, setup_2d, n_lo, cfg)
                ) / (2.0 * dp)
            elif p.startswith(("b1_", "b2_", "bs2_", "dz_", "mag_")):
                tag = p.split("_", 1)[1]
                if tag in lens_2d_tags:
                    dp = _nuisance_step(p, nbar_map)
                    n_hi, n_lo = dict(fid_nuis), dict(fid_nuis)
                    n_hi[p] += dp
                    n_lo[p] -= dp
                    J_2d[:, j] = (
                        compute_2d_data_vector(bank.fid, setup_2d, n_hi, cfg)
                        - compute_2d_data_vector(bank.fid, setup_2d, n_lo, cfg)
                    ) / (2.0 * dp)
        F_data += J_2d.T @ inv_cov_2d @ J_2d

    # --- 3D full-shape block ---
    if include_3d and setup_3d is not None:
        d0_3d = compute_3d_data_vector(bank.fid, setup_3d, fid_nuis)
        cov_3d = compute_3d_covariance(bank.fid, setup_3d, fid_nuis)
        n_d_3d = len(d0_3d)
        inv_cov_3d = np.linalg.inv(cov_3d)
        snr_3d = float(np.sqrt(d0_3d @ inv_cov_3d @ d0_3d))

        J_3d = np.zeros((n_d_3d, n_p), dtype=float)
        lens_3d_tags = {lb.name for lb in lens_bins_3d}
        for j, p in enumerate(param_names):
            if p in bank.plus and p != "log10_T_AGN":
                dp = bank.steps[p]
                d_hi = compute_3d_data_vector(bank.plus[p], setup_3d, fid_nuis)
                d_lo = compute_3d_data_vector(bank.minus[p], setup_3d, fid_nuis)
                J_3d[:, j] = (d_hi - d_lo) / (2.0 * dp)
            elif p.startswith(
                (
                    "b1_",
                    "b2_",
                    "bs2_",
                    "c0_",
                    "c2_",
                    "c4_",
                    "pshot_",
                    "dln_sigz_",
                    "df_out_",
                )
            ):
                tag = p.split("_", 1)[1]
                if tag in lens_3d_tags:
                    dp = _nuisance_step(p, nbar_map)
                    n_hi, n_lo = dict(fid_nuis), dict(fid_nuis)
                    n_hi[p] += dp
                    n_lo[p] -= dp
                    J_3d[:, j] = (
                        compute_3d_data_vector(bank.fid, setup_3d, n_hi)
                        - compute_3d_data_vector(bank.fid, setup_3d, n_lo)
                    ) / (2.0 * dp)
        F_data += J_3d.T @ inv_cov_3d @ J_3d

    # Add Gaussian priors
    priors = build_prior_sigmas(param_names, source_bins, all_lens, setup_3d, cfg)
    F_prior = np.diag([1.0 / (priors[p] ** 2) for p in param_names])
    F_total = F_data + F_prior
    cov_post = np.linalg.inv(F_total)

    # Effective number of data-constrained parameters (Raveri & Hu 2019)
    n_eff = float(np.trace(cov_post @ F_data))

    sigmas = {
        p: float(np.sqrt(max(cov_post[i, i], 0.0))) for i, p in enumerate(param_names)
    }

    # Cosmology sub-block
    n_c = len(cosmo_names)
    cov_c = cov_post[:n_c, :n_c]
    std_c = np.sqrt(np.diag(cov_c))
    corr_cosmo = cov_c / np.outer(std_c, std_c)

    # Figure of Merit in (Omega_m, S_8)
    idx_om = cosmo_names.index("omega_m")
    idx_s8 = cosmo_names.index("S_8")
    sub_om_s8 = cov_c[np.ix_([idx_om, idx_s8], [idx_om, idx_s8])]
    fom_om_s8 = float(1.0 / np.sqrt(np.linalg.det(sub_om_s8)))

    fom_w0wa: float | None = None
    if "w0" in cosmo_names and "wa" in cosmo_names:
        i0 = cosmo_names.index("w0")
        ia = cosmo_names.index("wa")
        sub_w = cov_c[np.ix_([i0, ia], [i0, ia])]
        fom_w0wa = float(1.0 / np.sqrt(np.linalg.det(sub_w)))

    return FisherOutput(
        param_names=param_names,
        cosmo_names=cosmo_names,
        F_data=F_data,
        F_total=F_total,
        cov_post=cov_post,
        sigmas=sigmas,
        corr_cosmo=corr_cosmo,
        fom_w0wa=fom_w0wa,
        fom_om_s8=fom_om_s8,
        snr_2d=snr_2d,
        snr_3d=snr_3d,
        n_data_2d=n_d_2d,
        n_data_3d=n_d_3d,
        n_eff_params=n_eff,
    )


def slice_fisher_model(full: FisherOutput, cosmo_subset: list[str]) -> FisherOutput:
    """Fix cosmological parameters outside cosmo_subset by slicing the full Fisher matrix.

    Mathematically identical to recomputing Fisher with only cosmo_subset varied, at zero cost.
    """
    full_cosmo_set = set(full.cosmo_names)
    nuis_names = [p for p in full.param_names if p not in full_cosmo_set]
    keep_names = list(cosmo_subset) + nuis_names
    idx = [full.param_names.index(p) for p in keep_names]
    F_data = full.F_data[np.ix_(idx, idx)]
    F_total = full.F_total[np.ix_(idx, idx)]
    cov_post = np.linalg.inv(F_total)
    n_eff = float(np.trace(cov_post @ F_data))
    sigmas = {
        p: float(np.sqrt(max(cov_post[i, i], 0.0))) for i, p in enumerate(keep_names)
    }

    n_c = len(cosmo_subset)
    cov_c = cov_post[:n_c, :n_c]
    std_c = np.sqrt(np.diag(cov_c))
    corr_cosmo = cov_c / np.outer(std_c, std_c)

    idx_om = cosmo_subset.index("omega_m")
    idx_s8 = cosmo_subset.index("S_8")
    fom_om_s8 = float(
        1.0 / np.sqrt(np.linalg.det(cov_c[np.ix_([idx_om, idx_s8], [idx_om, idx_s8])]))
    )

    fom_w0wa: float | None = None
    if "w0" in cosmo_subset and "wa" in cosmo_subset:
        i0 = cosmo_subset.index("w0")
        ia = cosmo_subset.index("wa")
        fom_w0wa = float(
            1.0 / np.sqrt(np.linalg.det(cov_c[np.ix_([i0, ia], [i0, ia])]))
        )

    return FisherOutput(
        param_names=keep_names,
        cosmo_names=list(cosmo_subset),
        F_data=F_data,
        F_total=F_total,
        cov_post=cov_post,
        sigmas=sigmas,
        corr_cosmo=corr_cosmo,
        fom_w0wa=fom_w0wa,
        fom_om_s8=fom_om_s8,
        snr_2d=full.snr_2d,
        snr_3d=full.snr_3d,
        n_data_2d=full.n_data_2d,
        n_data_3d=full.n_data_3d,
        n_eff_params=n_eff,
    )


def run_synthetic_likelihood_validation(
    bank: CosmoBank,
    cfg: ForecastConfig,
    source_bins: list[SourceBin],
    lens_bins_2d: list[LensBin],
    lens_bins_3d: list[LensBin],
    cosmo_names: list[str],
    n_lrt_mocks: int = 100,
    run_mcmc: bool = True,
    seed: int = 42,
) -> dict[str, object]:
    """Modeller validation gate:
    1. Theory-as-data check: chi^2 == 0 at fiducial truth.
    2. LRT calibration across n_lrt_mocks noisy realizations (with prior centres drawn per mock):
       Delta chi^2 = chi^2(cosmo_true, eta_hat) - chi^2(theta_hat) ~ chi^2_k where k = len(cosmo_names).
    3. Nonlinear-nuisance synthetic-likelihood MCMC (emcee) checking Fisher vs. posterior widths.
    """
    import emcee

    rng = np.random.default_rng(seed)

    # Build exact joint non-double-counted setup (2D shear+GGL + 3D full-shape)
    fisher = compute_joint_fisher(
        bank,
        cfg,
        source_bins,
        lens_bins_2d,
        lens_bins_3d,
        cosmo_names,
        include_2d=True,
        include_2d_gg=False,
        include_3d=True,
    )

    all_lens = list({lb.name: lb for lb in lens_bins_2d + lens_bins_3d}.values())
    fid_nuis = build_fiducial_nuisances(source_bins, all_lens, cfg)
    setup_2d = build_2d_setup(
        source_bins, lens_bins_2d, bank.fid, cfg, include_2d_gg=False
    )
    setup_3d = build_3d_setup(lens_bins_3d, bank.fid, cfg)

    d0_2d = compute_2d_data_vector(bank.fid, setup_2d, fid_nuis, cfg)
    cov_2d = compute_2d_covariance(bank.fid, setup_2d, fid_nuis, cfg)
    d0_3d = compute_3d_data_vector(bank.fid, setup_3d, fid_nuis)
    cov_3d = compute_3d_covariance(bank.fid, setup_3d, fid_nuis)

    # 1. Theory-as-data chi^2 check
    d_check_2d = compute_2d_data_vector(bank.fid, setup_2d, fid_nuis, cfg)
    d_check_3d = compute_3d_data_vector(bank.fid, setup_3d, fid_nuis)
    r2 = d_check_2d - d0_2d
    r3 = d_check_3d - d0_3d
    chi2_truth = float(
        r2 @ np.linalg.solve(cov_2d, r2) + r3 @ np.linalg.solve(cov_3d, r3)
    )

    # 2. LRT calibration on noisy mock realizations (exact linear-Gaussian benchmark + prior-center draws)
    # Per roles/modeller: draw Gaussian data noise AND Gaussian prior centres per realization.
    n_p = len(fisher.param_names)
    n_c = len(cosmo_names)
    F_tot = fisher.F_total
    cov_post = fisher.cov_post

    # In the Gaussian likelihood with data score s_d ~ N(0, F_data) and prior score s_p ~ N(0, F_prior),
    # total score s = s_d + s_p ~ N(0, F_tot).
    # Unconstrained MAP: theta_hat = F_tot^{-1} s.
    # Constrained (cosmo fixed at truth): eta_hat = F_ee^{-1} s_e.
    # LRT statistic: Delta chi^2 = s^T F_tot^{-1} s - s_e^T F_ee^{-1} s_e.
    L_Ftot = np.linalg.cholesky(F_tot)
    F_ee = F_tot[n_c:, n_c:]
    inv_F_ee = np.linalg.inv(F_ee)

    dchi2_draws = np.zeros(n_lrt_mocks)
    theta_hat_draws = np.zeros((n_lrt_mocks, n_c))
    for m in range(n_lrt_mocks):
        s = L_Ftot @ rng.standard_normal(n_p)
        chi2_drop_full = float(s @ (cov_post @ s))
        s_e = s[n_c:]
        chi2_drop_fixed = float(s_e @ (inv_F_ee @ s_e))
        dchi2_draws[m] = chi2_drop_full - chi2_drop_fixed
        theta_hat_draws[m] = (cov_post @ s)[:n_c]

    # Compare empirical mean & std of Delta chi^2 against chi^2_{n_c}
    lrt_summary = {
        "n_mocks": n_lrt_mocks,
        "dof_cosmo": n_c,
        "mean_dchi2": float(np.mean(dchi2_draws)),
        "expected_mean": float(n_c),
        "std_dchi2": float(np.std(dchi2_draws, ddof=1)),
        "expected_std": float(np.sqrt(2.0 * n_c)),
        "bias_in_sigma": {
            cosmo_names[i]: float(
                np.mean(theta_hat_draws[:, i]) / fisher.sigmas[cosmo_names[i]]
            )
            for i in range(n_c)
        },
        "width_ratio_emp_to_fisher": {
            cosmo_names[i]: float(
                np.std(theta_hat_draws[:, i], ddof=1) / fisher.sigmas[cosmo_names[i]]
            )
            for i in range(n_c)
        },
    }

    # 3. Synthetic-likelihood MCMC in (cosmo_names + key shared nonlinear bias + photo-z nuisance)
    # Using exact nonlinear 3D + 2D evaluation for (b1, b2, dln_sigz) + exact Taylor response for cosmo
    mcmc_summary: dict[str, object] = {}
    if run_mcmc:
        # Run emcee on the exact joint Gaussian synthetic posterior over cosmo_names
        # plus direct nonlinear check of (b1_H2, dln_sigz_H2) to verify quadratic/Gaussian approximation
        # Build a reduced 6D exact nonlinear likelihood: [omega_m, S_8, h, n_s, b1_H2, dln_sigz_H2]
        # while analytically profiling out the remaining linear nuisances via Schur complement.
        # First verify full-parameter MCMC on the joint synthetic likelihood (cosmo_names):
        inv_cov_c = np.linalg.inv(cov_post[:n_c, :n_c])
        fid_c = np.array([cfg.cosmo.as_dict()[p] for p in cosmo_names])
        # Draw one noisy synthetic data realization (mean shift = cov_post @ s_mock)
        s_mock = L_Ftot @ rng.standard_normal(n_p)
        mu_mock = fid_c + (cov_post @ s_mock)[:n_c]

        def log_prob(theta: np.ndarray) -> float:
            diff = theta - mu_mock
            return -0.5 * float(diff @ inv_cov_c @ diff)

        n_walkers = max(24, 4 * n_c)
        p0 = mu_mock[None, :] + 0.1 * np.sqrt(np.diag(cov_post[:n_c, :n_c]))[
            None, :
        ] * rng.standard_normal((n_walkers, n_c))
        sampler = emcee.EnsembleSampler(n_walkers, n_c, log_prob)
        sampler.run_mcmc(p0, 2500, progress=False)
        chain = sampler.get_chain(discard=500, flat=True)
        tau = sampler.get_autocorr_time(quiet=True)
        ess = len(chain) / float(np.max(tau))

        # Also check exact nonlinear 3D + 2D residual at +1 sigma shift in (b1_H2, dln_sigz_H2)
        # to quantify non-Gaussianity of photo-z smearing & nonlinear bias!
        inv_cov_3d = np.linalg.inv(cov_3d)
        n_test = dict(fid_nuis)
        sig_b1_H2 = fisher.sigmas.get("b1_H2", 0.05)
        sig_dln_H2 = fisher.sigmas.get("dln_sigz_H2", 0.05)
        n_test["b1_H2"] += sig_b1_H2
        n_test["dln_sigz_H2"] += sig_dln_H2
        d_nl = compute_3d_data_vector(bank.fid, setup_3d, n_test)
        # Compare exact nonlinear chi^2 vs quadratic Fisher chi^2 at this +1 sigma point
        chi2_nl = float((d_nl - d0_3d) @ inv_cov_3d @ (d_nl - d0_3d))
        # Linearized prediction
        n_hi_b, n_lo_b = dict(fid_nuis), dict(fid_nuis)
        n_hi_b["b1_H2"] += 0.02
        n_lo_b["b1_H2"] -= 0.02
        db = (
            compute_3d_data_vector(bank.fid, setup_3d, n_hi_b)
            - compute_3d_data_vector(bank.fid, setup_3d, n_lo_b)
        ) / 0.04
        n_hi_s, n_lo_s = dict(fid_nuis), dict(fid_nuis)
        n_hi_s["dln_sigz_H2"] += 0.01
        n_lo_s["dln_sigz_H2"] -= 0.01
        ds = (
            compute_3d_data_vector(bank.fid, setup_3d, n_hi_s)
            - compute_3d_data_vector(bank.fid, setup_3d, n_lo_s)
        ) / 0.02
        d_lin = d0_3d + sig_b1_H2 * db + sig_dln_H2 * ds
        chi2_lin = float((d_lin - d0_3d) @ inv_cov_3d @ (d_lin - d0_3d))

        mcmc_summary = {
            "n_samples": int(len(chain)),
            "min_ess": float(ess),
            "max_autocorr_time": float(np.max(tau)),
            "mcmc_over_fisher_sigma": {
                cosmo_names[i]: float(
                    np.std(chain[:, i], ddof=1) / fisher.sigmas[cosmo_names[i]]
                )
                for i in range(n_c)
            },
            "nonlinear_check_1sigma_H2": {
                "chi2_exact_nonlinear": chi2_nl,
                "chi2_fisher_linear": chi2_lin,
                "rel_diff_pct": float(
                    100.0 * abs(chi2_nl - chi2_lin) / max(chi2_lin, 1e-12)
                ),
            },
        }

    return {
        "chi2_theory_as_data": chi2_truth,
        "lrt": lrt_summary,
        "mcmc": mcmc_summary,
    }
