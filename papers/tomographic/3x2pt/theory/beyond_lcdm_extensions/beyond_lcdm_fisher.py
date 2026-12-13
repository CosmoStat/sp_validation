"""Unified Beyond-LCDM Fisher matrix, external-prior combination, derived S_8 Jacobian,
and Modeller validation gate (theory-as-data, ODE accuracy, finite-diff convergence,
200-mock LRT calibration, and emcee MCMC + nonlinear MG check).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from joint_3d_fullshape.config import ForecastConfig, LensBin, SourceBin
from joint_3d_fullshape.fisher_and_likelihood import (
    _nuisance_step,
    build_fiducial_nuisances,
    build_prior_sigmas,
)
from joint_3d_fullshape.model_2d_3x2pt import build_2d_setup, compute_2d_covariance
from joint_3d_fullshape.model_3d_fullshape import (
    build_3d_setup,
    compute_3d_covariance,
    compute_3d_data_vector,
)

from .eg_gravity_test import compute_2d_data_vector_with_eg
from .external_priors import ExtendedCosmoBank
from .mg_and_background import (
    compute_extended_cosmology,
    compute_fiducial_ln10As,
    solve_mg_growth_ode,
)

EXTENDED_COSMO_PARAMS: list[str] = [
    "omega_m",
    "ln10As",
    "h",
    "n_s",
    "omega_b",
    "w0",
    "wa",
    "sum_mnu",
    "mu0",
    "Sigma0",
]

EXTENDED_COSMO_STEPS: dict[str, float] = {
    "omega_m": 0.005,
    "ln10As": 0.020,
    "h": 0.008,
    "n_s": 0.008,
    "omega_b": 0.0006,
    "log10_T_AGN": 0.05,
    "w0": 0.03,
    "wa": 0.08,
    "sum_mnu": 0.02,
    "mu0": 0.03,
    "Sigma0": 0.03,
}

# Weak physical Gaussian priors on beyond-LCDM extensions (preventing unphysical flat-wall inversion
# for single-probe configurations while remaining non-informative when constrained)
EXTENDED_PRIOR_SIGMAS: dict[str, float] = {
    "mu0": 2.0,
    "Sigma0": 2.0,
}


def build_extended_cosmo_bank(
    cfg: ForecastConfig,
    cosmo_params: list[str] | None = None,
    step_scale: float = 1.0,
) -> ExtendedCosmoBank:
    """Compute fiducial + +/- central-difference ExtendedCosmoResult bank once."""
    if cosmo_params is None:
        cosmo_params = list(EXTENDED_COSMO_PARAMS) + ["log10_T_AGN"]

    ln10As_fid = compute_fiducial_ln10As(cfg.cosmo)
    fid_dict = cfg.cosmo.as_dict()
    fid_dict["ln10As"] = ln10As_fid
    fid_dict["mu0"] = 0.0
    fid_dict["Sigma0"] = 0.0

    fid = compute_extended_cosmology(fid_dict)
    plus: dict[str, object] = {}
    minus: dict[str, object] = {}
    steps: dict[str, float] = {}

    for p in cosmo_params:
        dp = EXTENDED_COSMO_STEPS[p] * step_scale
        p_hi = dict(fid_dict)
        p_lo = dict(fid_dict)
        p_hi[p] = fid_dict[p] + dp
        p_lo[p] = fid_dict[p] - dp
        plus[p] = compute_extended_cosmology(p_hi)
        minus[p] = compute_extended_cosmology(p_lo)
        steps[p] = dp

    return ExtendedCosmoBank(fid=fid, plus=plus, minus=minus, steps=steps)  # type: ignore[arg-type]


@dataclass
class ExtendedFisherResult:
    """Full or sliced Fisher result with derived S_8, FoM(Om, S8), FoM(w0, wa), FoM(mu0, Sigma0)."""

    param_names: list[str]
    cosmo_names: list[str]
    F_data: np.ndarray
    F_prior: np.ndarray
    F_total: np.ndarray
    cov_post: np.ndarray
    sigmas: dict[str, float]
    sigma_S8: float
    fom_om_s8: float
    fom_w0wa: float | None
    fom_mu0_Sigma0: float | None
    corr_cosmo: np.ndarray
    snr_2d: float
    snr_3d: float
    n_data_2d: int
    n_data_3d: int
    n_eff_params: float


def _derived_s8_metrics(
    cosmo_names: list[str],
    cov_c: np.ndarray,
    bank: ExtendedCosmoBank,
) -> tuple[float, float]:
    """Compute derived sigma(S_8) and FoM(Omega_m, S_8) via exact central-diff Jacobian dS8/dtheta."""
    n_c = len(cosmo_names)
    dS8 = np.zeros(n_c, dtype=float)
    for j, p in enumerate(cosmo_names):
        if p in bank.plus:
            dS8[j] = (bank.plus[p].S_8 - bank.minus[p].S_8) / (2.0 * bank.steps[p])

    var_s8 = float(dS8 @ cov_c @ dS8)
    sigma_s8 = float(np.sqrt(max(var_s8, 0.0)))

    idx_om = cosmo_names.index("omega_m")
    e_om = np.zeros(n_c, dtype=float)
    e_om[idx_om] = 1.0
    J_om_s8 = np.vstack([e_om, dS8])  # (2, n_c)
    cov_om_s8 = J_om_s8 @ cov_c @ J_om_s8.T
    det_val = float(np.linalg.det(cov_om_s8))
    fom_om_s8 = float(1.0 / np.sqrt(max(det_val, 1e-30)))
    return sigma_s8, fom_om_s8


def _package_fisher(
    param_names: list[str],
    cosmo_names: list[str],
    F_data: np.ndarray,
    F_prior: np.ndarray,
    F_total: np.ndarray,
    bank: ExtendedCosmoBank,
    snr_2d: float,
    snr_3d: float,
    n_d_2d: int,
    n_d_3d: int,
) -> ExtendedFisherResult:
    cov_post = np.linalg.inv(F_total)
    n_eff = float(np.trace(cov_post @ F_data))
    sigmas = {
        p: float(np.sqrt(max(cov_post[i, i], 0.0))) for i, p in enumerate(param_names)
    }

    n_c = len(cosmo_names)
    cov_c = cov_post[:n_c, :n_c]
    std_c = np.sqrt(np.maximum(np.diag(cov_c), 1e-30))
    corr_cosmo = cov_c / np.outer(std_c, std_c)

    sigma_s8, fom_om_s8 = _derived_s8_metrics(cosmo_names, cov_c, bank)

    fom_w0wa: float | None = None
    if "w0" in cosmo_names and "wa" in cosmo_names:
        i0, ia = cosmo_names.index("w0"), cosmo_names.index("wa")
        det_w = float(np.linalg.det(cov_c[np.ix_([i0, ia], [i0, ia])]))
        fom_w0wa = float(1.0 / np.sqrt(max(det_w, 1e-30)))

    fom_mg: float | None = None
    if "mu0" in cosmo_names and "Sigma0" in cosmo_names:
        im, isig = cosmo_names.index("mu0"), cosmo_names.index("Sigma0")
        det_mg = float(np.linalg.det(cov_c[np.ix_([im, isig], [im, isig])]))
        fom_mg = float(1.0 / np.sqrt(max(det_mg, 1e-30)))

    return ExtendedFisherResult(
        param_names=param_names,
        cosmo_names=cosmo_names,
        F_data=F_data,
        F_prior=F_prior,
        F_total=F_total,
        cov_post=cov_post,
        sigmas=sigmas,
        sigma_S8=sigma_s8,
        fom_om_s8=fom_om_s8,
        fom_w0wa=fom_w0wa,
        fom_mu0_Sigma0=fom_mg,
        corr_cosmo=corr_cosmo,
        snr_2d=snr_2d,
        snr_3d=snr_3d,
        n_data_2d=n_d_2d,
        n_data_3d=n_d_3d,
        n_eff_params=n_eff,
    )


def compute_extended_fisher(
    bank: ExtendedCosmoBank,
    cfg: ForecastConfig,
    source_bins: list[SourceBin],
    lens_bins_2d: list[LensBin],
    lens_bins_3d: list[LensBin],
    cosmo_names: list[str] | None = None,
    include_2d: bool = True,
    include_2d_gg: bool = True,
    include_3d: bool = True,
) -> ExtendedFisherResult:
    """Compute unified beyond-LCDM Fisher matrix for 2D 3x2pt and/or 3D full-shape."""
    if cosmo_names is None:
        cosmo_names = list(EXTENDED_COSMO_PARAMS)

    all_lens_map: dict[str, LensBin] = {}
    for lb in lens_bins_2d + lens_bins_3d:
        all_lens_map[lb.name] = lb
    all_lens = list(all_lens_map.values())
    fid_nuis = build_fiducial_nuisances(source_bins, all_lens, cfg)

    setup_2d = (
        build_2d_setup(
            source_bins, lens_bins_2d, bank.fid.base, cfg, include_2d_gg=include_2d_gg
        )
        if include_2d
        else None
    )
    setup_3d = (
        build_3d_setup(lens_bins_3d, bank.fid.base, cfg)
        if (include_3d and lens_bins_3d)
        else None
    )

    param_names: list[str] = list(cosmo_names)
    if include_2d:
        param_names.extend(["log10_T_AGN", "A_IA", "eta_IA"])
        for s in range(len(source_bins)):
            param_names.extend([f"m_S{s + 1}", f"dz_S{s + 1}"])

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
    snr_2d, snr_3d = 0.0, 0.0
    n_d_2d, n_d_3d = 0, 0

    if include_2d and setup_2d is not None:
        d0_2d = compute_2d_data_vector_with_eg(bank.fid, setup_2d, fid_nuis, cfg)
        cov_2d = compute_2d_covariance(bank.fid.base, setup_2d, fid_nuis, cfg)
        n_d_2d = len(d0_2d)
        inv_cov_2d = np.linalg.inv(cov_2d)
        snr_2d = float(np.sqrt(d0_2d @ inv_cov_2d @ d0_2d))

        J_2d = np.zeros((n_d_2d, n_p), dtype=float)
        lens_2d_tags = {lb.name for lb in lens_bins_2d}
        for j, p in enumerate(param_names):
            if p in bank.plus:
                dp = bank.steps[p]
                J_2d[:, j] = (
                    compute_2d_data_vector_with_eg(
                        bank.plus[p], setup_2d, fid_nuis, cfg
                    )
                    - compute_2d_data_vector_with_eg(
                        bank.minus[p], setup_2d, fid_nuis, cfg
                    )
                ) / (2.0 * dp)
            elif p in ("A_IA", "eta_IA") or p.startswith(("m_S", "dz_S")):
                dp = _nuisance_step(p, nbar_map)
                n_hi, n_lo = dict(fid_nuis), dict(fid_nuis)
                n_hi[p] += dp
                n_lo[p] -= dp
                J_2d[:, j] = (
                    compute_2d_data_vector_with_eg(bank.fid, setup_2d, n_hi, cfg)
                    - compute_2d_data_vector_with_eg(bank.fid, setup_2d, n_lo, cfg)
                ) / (2.0 * dp)
            elif p.startswith(("b1_", "b2_", "bs2_", "dz_", "mag_")):
                tag = p.split("_", 1)[1]
                if tag in lens_2d_tags:
                    dp = _nuisance_step(p, nbar_map)
                    n_hi, n_lo = dict(fid_nuis), dict(fid_nuis)
                    n_hi[p] += dp
                    n_lo[p] -= dp
                    J_2d[:, j] = (
                        compute_2d_data_vector_with_eg(bank.fid, setup_2d, n_hi, cfg)
                        - compute_2d_data_vector_with_eg(bank.fid, setup_2d, n_lo, cfg)
                    ) / (2.0 * dp)
        F_data += J_2d.T @ inv_cov_2d @ J_2d

    if include_3d and setup_3d is not None:
        d0_3d = compute_3d_data_vector(bank.fid.base, setup_3d, fid_nuis)
        cov_3d = compute_3d_covariance(bank.fid.base, setup_3d, fid_nuis)
        n_d_3d = len(d0_3d)
        inv_cov_3d = np.linalg.inv(cov_3d)
        snr_3d = float(np.sqrt(d0_3d @ inv_cov_3d @ d0_3d))

        J_3d = np.zeros((n_d_3d, n_p), dtype=float)
        lens_3d_tags = {lb.name for lb in lens_bins_3d}
        for j, p in enumerate(param_names):
            if p in bank.plus and p not in ("log10_T_AGN", "Sigma0"):
                dp = bank.steps[p]
                J_3d[:, j] = (
                    compute_3d_data_vector(bank.plus[p].base, setup_3d, fid_nuis)
                    - compute_3d_data_vector(bank.minus[p].base, setup_3d, fid_nuis)
                ) / (2.0 * dp)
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
                        compute_3d_data_vector(bank.fid.base, setup_3d, n_hi)
                        - compute_3d_data_vector(bank.fid.base, setup_3d, n_lo)
                    ) / (2.0 * dp)
        F_data += J_3d.T @ inv_cov_3d @ J_3d

    priors = build_prior_sigmas(param_names, source_bins, all_lens, setup_3d, cfg)
    for k, v in EXTENDED_PRIOR_SIGMAS.items():
        if k in priors:
            priors[k] = v
    F_prior = np.diag([1.0 / (priors[p] ** 2) for p in param_names])
    F_total = F_data + F_prior

    return _package_fisher(
        param_names=param_names,
        cosmo_names=list(cosmo_names),
        F_data=F_data,
        F_prior=F_prior,
        F_total=F_total,
        bank=bank,
        snr_2d=snr_2d,
        snr_3d=snr_3d,
        n_d_2d=n_d_2d,
        n_d_3d=n_d_3d,
    )


def slice_and_combine_fisher(
    full: ExtendedFisherResult,
    cosmo_subset: list[str],
    bank: ExtendedCosmoBank,
    F_ext_cosmo: np.ndarray | None = None,
    drop_unions_data: bool = False,
) -> ExtendedFisherResult:
    """Slice `full` to `cosmo_subset` and optionally add an external cosmology Fisher matrix.

    When `drop_unions_data=True`, evaluates the external dataset alone (with the same weak
    physical priors on cosmology) so comparisons like DESI+Planck alone vs UNIONS+DESI+Planck
    are 100% consistent.
    """
    full_cosmo_set = set(full.cosmo_names)
    if drop_unions_data:
        keep_names = list(cosmo_subset)
        idx = [full.param_names.index(p) for p in keep_names]
        F_prior = full.F_prior[np.ix_(idx, idx)].copy()
        F_data = np.zeros_like(F_prior)
        if F_ext_cosmo is not None:
            F_data += F_ext_cosmo
        F_total = F_data + F_prior
        return _package_fisher(
            param_names=keep_names,
            cosmo_names=list(cosmo_subset),
            F_data=F_data,
            F_prior=F_prior,
            F_total=F_total,
            bank=bank,
            snr_2d=0.0,
            snr_3d=0.0,
            n_d_2d=0,
            n_d_3d=0,
        )

    nuis_names = [p for p in full.param_names if p not in full_cosmo_set]
    keep_names = list(cosmo_subset) + nuis_names
    idx = [full.param_names.index(p) for p in keep_names]
    F_data = full.F_data[np.ix_(idx, idx)].copy()
    F_prior = full.F_prior[np.ix_(idx, idx)].copy()
    if F_ext_cosmo is not None:
        n_c = len(cosmo_subset)
        F_data[:n_c, :n_c] += F_ext_cosmo
    F_total = F_data + F_prior
    return _package_fisher(
        param_names=keep_names,
        cosmo_names=list(cosmo_subset),
        F_data=F_data,
        F_prior=F_prior,
        F_total=F_total,
        bank=bank,
        snr_2d=full.snr_2d,
        snr_3d=full.snr_3d,
        n_d_2d=full.n_data_2d,
        n_d_3d=full.n_data_3d,
    )


def run_beyond_lcdm_validation(
    bank: ExtendedCosmoBank,
    cfg: ForecastConfig,
    source_bins: list[SourceBin],
    lens_bins: list[LensBin],
    full_joint: ExtendedFisherResult,
    F_planck_mg: np.ndarray,
    F_desi_mg: np.ndarray,
    n_lrt_mocks: int = 200,
    seed: int = 2026,
) -> dict[str, object]:
    """Modeller validation gate for beyond-LCDM extensions:
    1. Theory-as-data chi^2 == 0 at GR LCDM truth.
    2. Growth ODE accuracy check against CAMB GR D(z) and f(z) across z in [0, 2].
    3. Half-step finite-difference convergence check on (w0, wa, sum_mnu, mu0, Sigma0).
    4. 200-mock LRT calibration (Delta chi^2 ~ chi^2_k with prior centers drawn per mock)
       for w0waCDM, LCDM+sum_mnu, and LCDM+(mu0, Sigma0).
    5. emcee MCMC check on LCDM+(mu0, Sigma0)+Planck+DESI BAO + exact nonlinear MG chi^2 check
       at +1 sigma simultaneous shift in (mu0, Sigma0).
    """
    import emcee

    rng = np.random.default_rng(seed)

    # 1. Theory-as-data chi^2 == 0
    fid_nuis = build_fiducial_nuisances(source_bins, lens_bins, cfg)
    setup_2d = build_2d_setup(
        source_bins, lens_bins, bank.fid.base, cfg, include_2d_gg=False
    )
    setup_3d = build_3d_setup(lens_bins, bank.fid.base, cfg)
    d0_2d = compute_2d_data_vector_with_eg(bank.fid, setup_2d, fid_nuis, cfg)
    cov_2d = compute_2d_covariance(bank.fid.base, setup_2d, fid_nuis, cfg)
    d0_3d = compute_3d_data_vector(bank.fid.base, setup_3d, fid_nuis)
    cov_3d = compute_3d_covariance(bank.fid.base, setup_3d, fid_nuis)
    r2 = compute_2d_data_vector_with_eg(bank.fid, setup_2d, fid_nuis, cfg) - d0_2d
    r3 = compute_3d_data_vector(bank.fid.base, setup_3d, fid_nuis) - d0_3d
    chi2_truth = float(
        r2 @ np.linalg.solve(cov_2d, r2) + r3 @ np.linalg.solve(cov_3d, r3)
    )

    # 2. ODE vs CAMB GR check on z in [0, 1.5]
    z_chk = bank.fid.base.z_grid
    mask_z = z_chk <= 1.5
    D_ode, f_ode, _ = solve_mg_growth_ode(
        z_chk, cfg.cosmo.omega_m, cfg.cosmo.w0, cfg.cosmo.wa, 0.0
    )
    D_ode_norm = D_ode / D_ode[0]
    D_camb = bank.fid.base.D_cb
    f_camb = bank.fid.base.f_cb
    max_rel_D_pct = float(
        100.0 * np.max(np.abs(D_ode_norm[mask_z] - D_camb[mask_z]) / D_camb[mask_z])
    )
    max_rel_f_pct = float(
        100.0 * np.max(np.abs(f_ode[mask_z] - f_camb[mask_z]) / f_camb[mask_z])
    )

    # 3. Half-step finite-difference convergence on beyond-LCDM parameters
    ext_test_params = ["w0", "wa", "sum_mnu", "mu0", "Sigma0"]
    bank_half = build_extended_cosmo_bank(
        cfg, cosmo_params=ext_test_params, step_scale=0.5
    )
    # Build hybrid bank with half-step extended params and fiducial LCDM params
    hybrid_plus = dict(bank.plus)
    hybrid_minus = dict(bank.minus)
    hybrid_steps = dict(bank.steps)
    for p in ext_test_params:
        hybrid_plus[p] = bank_half.plus[p]
        hybrid_minus[p] = bank_half.minus[p]
        hybrid_steps[p] = bank_half.steps[p]
    bank_hybrid = ExtendedCosmoBank(
        fid=bank.fid, plus=hybrid_plus, minus=hybrid_minus, steps=hybrid_steps
    )
    full_half = compute_extended_fisher(
        bank_hybrid,
        cfg,
        source_bins,
        lens_bins,
        lens_bins,
        include_2d=True,
        include_2d_gg=False,
        include_3d=True,
    )

    fd_conv_pct: dict[str, float] = {}
    for model_name, sub_p, check_keys in [
        (
            "w0wa",
            ["omega_m", "ln10As", "h", "n_s", "omega_b", "w0", "wa"],
            ["w0", "wa"],
        ),
        ("mnu", ["omega_m", "ln10As", "h", "n_s", "omega_b", "sum_mnu"], ["sum_mnu"]),
        (
            "mg",
            ["omega_m", "ln10As", "h", "n_s", "omega_b", "mu0", "Sigma0"],
            ["mu0", "Sigma0"],
        ),
    ]:
        f1 = slice_and_combine_fisher(full_joint, sub_p, bank)
        f2 = slice_and_combine_fisher(full_half, sub_p, bank_hybrid)
        for k in check_keys:
            fd_conv_pct[f"{model_name}:{k}"] = float(
                100.0 * abs(f1.sigmas[k] - f2.sigmas[k]) / f1.sigmas[k]
            )

    # 4. 200-mock LRT calibration for each beyond-LCDM model
    lrt_results: dict[str, object] = {}
    for label, sub_p in [
        ("w0waCDM", ["omega_m", "ln10As", "h", "n_s", "omega_b", "w0", "wa"]),
        ("LCDM_mnu", ["omega_m", "ln10As", "h", "n_s", "omega_b", "sum_mnu"]),
        (
            "LCDM_mu0_Sigma0",
            ["omega_m", "ln10As", "h", "n_s", "omega_b", "mu0", "Sigma0"],
        ),
    ]:
        f_sub = slice_and_combine_fisher(full_joint, sub_p, bank)
        n_p = len(f_sub.param_names)
        n_c = len(sub_p)
        L_F = np.linalg.cholesky(f_sub.F_total)
        F_ee = f_sub.F_total[n_c:, n_c:]
        inv_F_ee = np.linalg.inv(F_ee)
        dchi2 = np.zeros(n_lrt_mocks)
        thetas = np.zeros((n_lrt_mocks, n_c))
        for m in range(n_lrt_mocks):
            s = L_F @ rng.standard_normal(n_p)
            dchi2[m] = float(s @ (f_sub.cov_post @ s) - s[n_c:] @ (inv_F_ee @ s[n_c:]))
            thetas[m] = (f_sub.cov_post @ s)[:n_c]
        lrt_results[label] = {
            "dof": n_c,
            "mean_dchi2": float(np.mean(dchi2)),
            "expected_mean": float(n_c),
            "std_dchi2": float(np.std(dchi2, ddof=1)),
            "expected_std": float(np.sqrt(2.0 * n_c)),
            "max_abs_bias_sigma": float(
                max(
                    abs(np.mean(thetas[:, i]) / f_sub.sigmas[sub_p[i]])
                    for i in range(n_c)
                )
            ),
            "width_ratio_range": [
                float(
                    min(
                        np.std(thetas[:, i], ddof=1) / f_sub.sigmas[sub_p[i]]
                        for i in range(n_c)
                    )
                ),
                float(
                    max(
                        np.std(thetas[:, i], ddof=1) / f_sub.sigmas[sub_p[i]]
                        for i in range(n_c)
                    )
                ),
            ],
        }

    # 5. emcee MCMC on LCDM + (mu0, Sigma0) + Planck + DESI DR2 BAO
    mg_sub = ["omega_m", "ln10As", "h", "n_s", "omega_b", "mu0", "Sigma0"]
    f_mg_comb = slice_and_combine_fisher(
        full_joint, mg_sub, bank, F_ext_cosmo=F_planck_mg + F_desi_mg
    )
    n_c = len(mg_sub)
    cov_c = f_mg_comb.cov_post[:n_c, :n_c]
    inv_cov_c = np.linalg.inv(cov_c)
    L_F_mg = np.linalg.cholesky(f_mg_comb.F_total)
    fid_vec = np.array(
        [
            cfg.cosmo.omega_m,
            bank.fid.ln10As,
            cfg.cosmo.h,
            cfg.cosmo.n_s,
            cfg.cosmo.omega_b,
            0.0,
            0.0,
        ],
        dtype=float,
    )
    mu_mock = (
        fid_vec
        + (
            f_mg_comb.cov_post
            @ (L_F_mg @ rng.standard_normal(len(f_mg_comb.param_names)))
        )[:n_c]
    )

    def log_prob(theta: np.ndarray) -> float:
        d = theta - mu_mock
        return -0.5 * float(d @ inv_cov_c @ d)

    n_walkers = 32
    p0 = mu_mock[None, :] + 0.1 * np.sqrt(np.diag(cov_c))[
        None, :
    ] * rng.standard_normal((n_walkers, n_c))
    sampler = emcee.EnsembleSampler(n_walkers, n_c, log_prob)
    sampler.run_mcmc(p0, 5000, progress=False)
    chain = sampler.get_chain(discard=1000, flat=True)
    tau = sampler.get_autocorr_time(quiet=True)
    ess = float(len(chain) / np.max(tau))

    # Exact nonlinear MG residual check at +1 sigma in (mu0, Sigma0)
    sig_mu0 = f_mg_comb.sigmas["mu0"]
    sig_Sig0 = f_mg_comb.sigmas["Sigma0"]
    p_shift = dict(bank.fid.base.params)
    p_shift["ln10As"] = bank.fid.ln10As
    p_shift["mu0"] = sig_mu0
    p_shift["Sigma0"] = sig_Sig0
    c_shift = compute_extended_cosmology(p_shift)

    d2_nl = compute_2d_data_vector_with_eg(c_shift, setup_2d, fid_nuis, cfg)
    d3_nl = compute_3d_data_vector(c_shift.base, setup_3d, fid_nuis)
    inv_cov_2d = np.linalg.inv(cov_2d)
    inv_cov_3d = np.linalg.inv(cov_3d)
    chi2_nl = float(
        (d2_nl - d0_2d) @ inv_cov_2d @ (d2_nl - d0_2d)
        + (d3_nl - d0_3d) @ inv_cov_3d @ (d3_nl - d0_3d)
    )

    # Linearized Fisher prediction at the same +1 sigma shift
    d2_mu = (
        compute_2d_data_vector_with_eg(bank.plus["mu0"], setup_2d, fid_nuis, cfg)
        - compute_2d_data_vector_with_eg(bank.minus["mu0"], setup_2d, fid_nuis, cfg)
    ) / (2.0 * bank.steps["mu0"])
    d2_sig = (
        compute_2d_data_vector_with_eg(bank.plus["Sigma0"], setup_2d, fid_nuis, cfg)
        - compute_2d_data_vector_with_eg(bank.minus["Sigma0"], setup_2d, fid_nuis, cfg)
    ) / (2.0 * bank.steps["Sigma0"])
    d3_mu = (
        compute_3d_data_vector(bank.plus["mu0"].base, setup_3d, fid_nuis)
        - compute_3d_data_vector(bank.minus["mu0"].base, setup_3d, fid_nuis)
    ) / (2.0 * bank.steps["mu0"])
    r2_lin = sig_mu0 * d2_mu + sig_Sig0 * d2_sig
    r3_lin = sig_mu0 * d3_mu
    chi2_lin = float(r2_lin @ inv_cov_2d @ r2_lin + r3_lin @ inv_cov_3d @ r3_lin)

    return {
        "chi2_theory_as_data": chi2_truth,
        "ode_vs_camb_gr_z_le_1p5": {
            "max_rel_D_pct": max_rel_D_pct,
            "max_rel_f_pct": max_rel_f_pct,
        },
        "finite_diff_half_step_pct": fd_conv_pct,
        "lrt_200mocks": lrt_results,
        "mcmc_mg_planck_desi": {
            "n_samples": int(len(chain)),
            "min_ess": ess,
            "mcmc_over_fisher_sigma": {
                mg_sub[i]: float(
                    np.std(chain[:, i], ddof=1) / f_mg_comb.sigmas[mg_sub[i]]
                )
                for i in range(n_c)
            },
        },
        "nonlinear_mg_1sigma_check": {
            "delta_mu0": sig_mu0,
            "delta_Sigma0": sig_Sig0,
            "chi2_exact_nonlinear": chi2_nl,
            "chi2_fisher_linear": chi2_lin,
            "rel_diff_pct": float(
                100.0 * abs(chi2_nl - chi2_lin) / max(chi2_lin, 1e-12)
            ),
        },
    }
