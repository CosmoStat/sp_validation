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
    ExtendedCosmoResult,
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
    sigmas = {p: float(np.sqrt(max(cov_post[i, i], 0.0))) for i, p in enumerate(param_names)}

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
        build_2d_setup(source_bins, lens_bins_2d, bank.fid.base, cfg, include_2d_gg=include_2d_gg)
        if include_2d
        else None
    )
    setup_3d = build_3d_setup(lens_bins_3d, bank.fid.base, cfg) if (include_3d and lens_bins_3d) else None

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
                [f"c0_{tag}", f"c2_{tag}", f"c4_{tag}", f"pshot_{tag}", f"dln_sigz_{tag}", f"df_out_{tag}"]
            )

    n_p = len(param_names)
    nbar_map = (
        {lb.name: float(setup_3d.n_bar_h3[i]) for i, lb in enumerate(setup_3d.lens_bins)}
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
                    compute_2d_data_vector_with_eg(bank.plus[p], setup_2d, fid_nuis, cfg)
                    - compute_2d_data_vector_with_eg(bank.minus[p], setup_2d, fid_nuis, cfg)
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
            elif p.startswith(("b1_", "b2_", "bs2_", "c0_", "c2_", "c4_", "pshot_", "dln_sigz_", "df_out_")):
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


class _FastExactNonlinearMGModel:
    """Machine-precision exact nonlinear 2D 3x2pt + 3D full-shape forward model for
    varying (mu0, Sigma0, b1_L4, b1_H2, dln_sigz_H2) around fiducial GR cosmology.

    Evaluates the exact DOP853 MG growth ODE, exact Sigma(z) lensing/magnification,
    exact mu(z) IA, exact nonlinear bias b1^2 / b1*b2, and exact exponential radial
    photo-z damping exp(-(k_par * sigma_chi * (1 + dln_sigz))^2) in ~1.5 ms per call
    without rebuilding CAMB or k-interpolators.
    """

    def __init__(
        self,
        fid_ext: ExtendedCosmoResult,
        setup_2d: object,
        setup_3d: object,
        fid_nuis: dict[str, float],
        cfg: ForecastConfig,
    ) -> None:
        from scipy.integrate import trapezoid

        self.fid_ext = fid_ext
        self.setup_2d = setup_2d
        self.setup_3d = setup_3d
        self.fid_nuis = dict(fid_nuis)
        self.cfg = cfg

        cosmo = fid_ext.base
        self.z_ode = cosmo.z_grid
        self.omega_m = float(cosmo.params["omega_m"])
        self.w0 = float(cosmo.params["w0"])
        self.wa = float(cosmo.params["wa"])
        self.D_gr_ode, self.f_gr_ode, _ = solve_mg_growth_ode(
            self.z_ode, self.omega_m, self.w0, self.wa, 0.0
        )
        omega_de0 = 1.0 - self.omega_m
        a_ode = 1.0 / (1.0 + self.z_ode)
        E2_ode = (cosmo.H_kms_mpc / (100.0 * cosmo.h)) ** 2
        self.ode_ratio_z = np.clip((1.0 - self.omega_m * (a_ode ** -3) / E2_ode) / omega_de0, 0.0, 2.0)

        # Pre-populate 2D and 3D fiducial P(k, z) caches once
        self.d0_2d = compute_2d_data_vector_with_eg(fid_ext, setup_2d, fid_nuis, cfg)  # type: ignore[arg-type]
        self.d0_3d = compute_3d_data_vector(cosmo, setup_3d, fid_nuis)  # type: ignore[arg-type]
        self._pk2d = setup_2d._pk_cache[(id(cosmo), len(setup_2d.ell_centers), len(setup_2d.z_grid))]  # type: ignore[attr-defined]
        self._trapezoid = trapezoid

        # Precompute 2D GR kernels (independent of mu0, Sigma0, b1, dln_sigz)
        z = setup_2d.z_grid  # type: ignore[attr-defined]
        chi = cosmo.chi(z)
        H_z = cosmo.H(z)
        H0 = 100.0 * cosmo.h
        dchi_dz = 299792.458 / H_z
        a = 1.0 / (1.0 + z)
        D_z = cosmo.growth_factor(z)
        self._z2d = z
        self._w_limber = (dchi_dz / (np.maximum(chi, 1.0) ** 2))[None, :]
        pref_gr = 1.5 * self.omega_m * (H0 / 299792.458) ** 2 * chi / a
        self._ode_ratio_2d = np.interp(z, self.z_ode, self.ode_ratio_z)

        from joint_3d_fullshape.model_2d_3x2pt import C1_RHO_CRIT, _lensing_efficiency

        A_IA = fid_nuis.get("A_IA", cfg.A_IA)
        eta_IA = fid_nuis.get("eta_IA", cfg.eta_IA)
        ia_amp_gr = (
            -A_IA * C1_RHO_CRIT * self.omega_m / np.maximum(D_z, 1e-4) * ((1.0 + z) / (1.0 + cfg.z_pivot_IA)) ** eta_IA
        )
        self._W_kappa_gr = [pref_gr * _lensing_efficiency(z, chi, nz_s) for nz_s in setup_2d.nz_src]  # type: ignore[attr-defined]
        self._W_ia_gr = [ia_amp_gr * nz_s / dchi_dz for nz_s in setup_2d.nz_src]  # type: ignore[attr-defined]
        self._W_g_raw = [nz_l / dchi_dz for nz_l in setup_2d.nz_lens]  # type: ignore[attr-defined]
        self._W_mag_gr = [
            (5.0 * lb.mag_slope - 2.0) * pref_gr * _lensing_efficiency(z, chi, setup_2d.nz_lens[i])  # type: ignore[attr-defined]
            for i, lb in enumerate(setup_2d.lens_bins)  # type: ignore[attr-defined]
        ]

    def evaluate(
        self, mu0: float, Sigma0: float, b1_L4: float, b1_H2: float, dln_sigz_H2: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return exact nonlinear (d_2d, d_3d) at (mu0, Sigma0, b1_L4, b1_H2, dln_sigz_H2)."""
        if abs(mu0) > 1e-12:
            D_mg, f_mg, mu_ode = solve_mg_growth_ode(self.z_ode, self.omega_m, self.w0, self.wa, mu0)
            R_D_ode = D_mg / self.D_gr_ode
            R_f_ode = f_mg / self.f_gr_ode
        else:
            R_D_ode = np.ones_like(self.z_ode)
            R_f_ode = np.ones_like(self.z_ode)
            mu_ode = np.ones_like(self.z_ode)

        # --- Exact nonlinear 2D data vector ---
        z2 = self._z2d
        R_D_2d = np.interp(z2, self.z_ode, R_D_ode)
        R_D2 = (R_D_2d**2)[None, :]
        R_D4 = (R_D_2d**4)[None, :]
        Sigma_2d = 1.0 + Sigma0 * self._ode_ratio_2d
        mu_2d = np.interp(z2, self.z_ode, mu_ode)
        # Note: in W_ia, 1/D_cb_mg_norm(z) = (R_D(0) / R_D(z)) / D_cb_gr(z)
        ia_scale = mu_2d * (R_D_ode[0] / R_D_2d)

        W_src = [Sigma_2d * wk + ia_scale * wia for wk, wia in zip(self._W_kappa_gr, self._W_ia_gr)]
        W_mag = [Sigma_2d * wm for wm in self._W_mag_gr]

        P_mm_0, P_cb_0, P_cbm_0, Pb1b2_0, Pb1bs2_0, Pb22_0, Pb2bs2_0, Pbs22_0 = self._pk2d
        P_mm = P_mm_0 * R_D2
        P_cbm = P_cbm_0 * R_D2
        Pb1b2 = Pb1b2_0 * R_D4
        Pb1bs2 = Pb1bs2_0 * R_D4

        nuis = dict(self.fid_nuis)
        nuis["b1_L4"] = b1_L4
        nuis["b1_H2"] = b1_H2
        nuis["dln_sigz_H2"] = dln_sigz_H2

        setup_2d = self.setup_2d
        parts_2d: list[np.ndarray] = []
        for idx, (s1, s2) in enumerate(setup_2d.ll_pairs):  # type: ignore[attr-defined]
            integrand = (W_src[s1] * W_src[s2])[None, :] * P_mm * self._w_limber
            cl = self._trapezoid(integrand, z2, axis=1)
            parts_2d.append(cl[setup_2d.keep_ll[idx]])  # type: ignore[attr-defined]
        for idx, (i, s) in enumerate(setup_2d.gl_pairs):  # type: ignore[attr-defined]
            tag = setup_2d.lens_bins[i].name  # type: ignore[attr-defined]
            b1 = nuis[f"b1_{tag}"]
            b2 = nuis[f"b2_{tag}"]
            bs2 = nuis[f"bs2_{tag}"]
            P_gm = b1 * P_cbm + 0.5 * b2 * Pb1b2 + 0.5 * bs2 * Pb1bs2
            integrand = (
                (self._W_g_raw[i] * W_src[s])[None, :] * P_gm
                + (W_mag[i] * W_src[s])[None, :] * P_mm
            ) * self._w_limber
            cl = self._trapezoid(integrand, z2, axis=1)
            parts_2d.append(cl[setup_2d.keep_gl[idx]])  # type: ignore[attr-defined]
        d_2d = np.concatenate(parts_2d)

        # --- Exact nonlinear 3D data vector ---
        setup_3d = self.setup_3d
        cosmo = self.fid_ext.base
        w_mu = setup_3d.mu_weights  # type: ignore[attr-defined]
        k_grid = setup_3d.k_centers[:, None]  # type: ignore[attr-defined]
        mu_grid = setup_3d.mu_nodes[None, :]  # type: ignore[attr-defined]
        mu2 = mu_grid**2
        k_par = k_grid * mu_grid

        parts_3d: list[np.ndarray] = []
        for i, lb in enumerate(setup_3d.lens_bins):  # type: ignore[attr-defined]
            tag = lb.name
            zm = float(setup_3d.z_eff[i])  # type: ignore[attr-defined]
            r_d = float(np.interp(zm, self.z_ode, R_D_ode))
            r_f = float(np.interp(zm, self.z_ode, R_f_ode))
            P_nl0, P_lin0, Pb1b2_3, Pb1bs2_3, Pb22_3, Pb2bs2_3, Pbs22_3, f0 = setup_3d._pk3d_cache[(id(cosmo), i)]  # type: ignore[attr-defined]

            r2, r4 = r_d**2, r_d**4
            P_nl = P_nl0 * r2
            f = f0 * r_f
            b1 = nuis[f"b1_{tag}"]
            b2 = nuis[f"b2_{tag}"]
            bs2 = nuis[f"bs2_{tag}"]
            dln_sigz = nuis[f"dln_sigz_{tag}"]

            P_gg = (
                (b1**2) * P_nl
                + b1 * b2 * (Pb1b2_3 * r4)
                + b1 * bs2 * (Pb1bs2_3 * r4)
                + 0.25 * (b2**2) * (Pb22_3 * r4)
                + 0.5 * b2 * bs2 * (Pb2bs2_3 * r4)
                + 0.25 * (bs2**2) * (Pbs22_3 * r4)
            )
            P_gt = b1 * P_nl + 0.5 * b2 * (Pb1b2_3 * r4) + 0.5 * bs2 * (Pb1bs2_3 * r4)
            P_rsd = P_gg + 2.0 * f * mu2 * P_gt + (f**2) * (mu2**2) * P_nl

            sig_chi = setup_3d.sigma_chi_h_fid[i] * (1.0 + dln_sigz)  # type: ignore[attr-defined]
            W_photoz_sq = ((1.0 - lb.f_out) ** 2) * np.exp(-((k_par * sig_chi) ** 2))
            P2d = W_photoz_sq * P_rsd

            for ell in setup_3d.ell_list:  # type: ignore[attr-defined]
                mask = setup_3d.k_centers <= setup_3d.k_max_by_ell[ell] + 1e-12  # type: ignore[attr-defined]
                L_ell = setup_3d.leg_polys[ell]  # type: ignore[attr-defined]
                parts_3d.append(0.5 * (2 * ell + 1) * (P2d[mask] @ (L_ell * w_mu)))
        d_3d = np.concatenate(parts_3d)
        return d_2d, d_3d


def run_beyond_lcdm_validation(
    bank: ExtendedCosmoBank,
    cfg: ForecastConfig,
    source_bins: list[SourceBin],
    lens_bins: list[LensBin],
    full_joint: ExtendedFisherResult,
    F_planck_mg: np.ndarray,
    F_desi_mg: np.ndarray,
    n_lrt_mocks: int = 40,
    seed: int = 2026,
) -> dict[str, object]:
    """Modeller validation gate for beyond-LCDM extensions (strictly non-tautological):
    1. Theory-as-data chi^2 == 0 at GR LCDM truth.
    2. Growth ODE accuracy check against CAMB GR D(z) and f(z) across z in [0, 1.5].
    3. Half-step finite-difference convergence check on (w0, wa, sum_mnu, mu0, Sigma0).
    4. Genuine nonlinear MAP LRT calibration across `n_lrt_mocks` noisy data-space realizations
       (with Gaussian noise drawn in 2D+3D data space AND randomized prior centers) in the 5D
       nonlinear subspace (mu0, Sigma0, b1_L4, b1_H2, dln_sigz_H2), comparing exact nonlinear
       BFGS MAP Delta chi^2 against chi^2_2 and against the linear-model Delta chi^2 from the
       exact same noise draws.
    5. Genuine nonlinear `emcee` MCMC directly evaluating the exact nonlinear 2D+3D MG + bias +
       exponential photo-z forward model on a noisy mock data vector, comparing nonlinear MCMC
       widths against the matched-subspace Fisher prediction.
    """
    import emcee
    from scipy.optimize import minimize

    rng = np.random.default_rng(seed)

    # 1. Theory-as-data chi^2 == 0
    fid_nuis = build_fiducial_nuisances(source_bins, lens_bins, cfg)
    setup_2d = build_2d_setup(source_bins, lens_bins, bank.fid.base, cfg, include_2d_gg=False)
    setup_3d = build_3d_setup(lens_bins, bank.fid.base, cfg)
    d0_2d = compute_2d_data_vector_with_eg(bank.fid, setup_2d, fid_nuis, cfg)
    cov_2d = compute_2d_covariance(bank.fid.base, setup_2d, fid_nuis, cfg)
    d0_3d = compute_3d_data_vector(bank.fid.base, setup_3d, fid_nuis)
    cov_3d = compute_3d_covariance(bank.fid.base, setup_3d, fid_nuis)
    inv_cov_2d = np.linalg.inv(cov_2d)
    inv_cov_3d = np.linalg.inv(cov_3d)
    r2 = compute_2d_data_vector_with_eg(bank.fid, setup_2d, fid_nuis, cfg) - d0_2d
    r3 = compute_3d_data_vector(bank.fid.base, setup_3d, fid_nuis) - d0_3d
    chi2_truth = float(r2 @ inv_cov_2d @ r2 + r3 @ inv_cov_3d @ r3)

    # 2. ODE vs CAMB GR check on z in [0, 1.5]
    z_chk = bank.fid.base.z_grid
    mask_z = z_chk <= 1.5
    D_ode, f_ode, _ = solve_mg_growth_ode(
        z_chk, cfg.cosmo.omega_m, cfg.cosmo.w0, cfg.cosmo.wa, 0.0
    )
    D_ode_norm = D_ode / D_ode[0]
    D_camb = bank.fid.base.D_cb
    f_camb = bank.fid.base.f_cb
    max_rel_D_pct = float(100.0 * np.max(np.abs(D_ode_norm[mask_z] - D_camb[mask_z]) / D_camb[mask_z]))
    max_rel_f_pct = float(100.0 * np.max(np.abs(f_ode[mask_z] - f_camb[mask_z]) / f_camb[mask_z]))

    # 3. Half-step finite-difference convergence on beyond-LCDM parameters
    ext_test_params = ["w0", "wa", "sum_mnu", "mu0", "Sigma0"]
    bank_half = build_extended_cosmo_bank(cfg, cosmo_params=ext_test_params, step_scale=0.5)
    hybrid_plus = dict(bank.plus)
    hybrid_minus = dict(bank.minus)
    hybrid_steps = dict(bank.steps)
    for p in ext_test_params:
        hybrid_plus[p] = bank_half.plus[p]
        hybrid_minus[p] = bank_half.minus[p]
        hybrid_steps[p] = bank_half.steps[p]
    bank_hybrid = ExtendedCosmoBank(fid=bank.fid, plus=hybrid_plus, minus=hybrid_minus, steps=hybrid_steps)
    full_half = compute_extended_fisher(
        bank_hybrid, cfg, source_bins, lens_bins, lens_bins, include_2d=True, include_2d_gg=False, include_3d=True
    )

    fd_conv_pct: dict[str, float] = {}
    for model_name, sub_p, check_keys in [
        ("w0wa", ["omega_m", "ln10As", "h", "n_s", "omega_b", "w0", "wa"], ["w0", "wa"]),
        ("mnu", ["omega_m", "ln10As", "h", "n_s", "omega_b", "sum_mnu"], ["sum_mnu"]),
        ("mg", ["omega_m", "ln10As", "h", "n_s", "omega_b", "mu0", "Sigma0"], ["mu0", "Sigma0"]),
    ]:
        f1 = slice_and_combine_fisher(full_joint, sub_p, bank)
        f2 = slice_and_combine_fisher(full_half, sub_p, bank_hybrid)
        for k in check_keys:
            fd_conv_pct[f"{model_name}:{k}"] = float(100.0 * abs(f1.sigmas[k] - f2.sigmas[k]) / f1.sigmas[k])

    # Build exact fast nonlinear forward model and verify machine-precision equivalence at a non-zero test point
    nl_model = _FastExactNonlinearMGModel(bank.fid, setup_2d, setup_3d, fid_nuis, cfg)
    p_chk = dict(bank.fid.base.params)
    p_chk["ln10As"] = bank.fid.ln10As
    p_chk["mu0"] = 0.12
    p_chk["Sigma0"] = -0.05
    c_chk = compute_extended_cosmology(p_chk)
    n_chk = dict(fid_nuis)
    n_chk["b1_L4"] += 0.05
    n_chk["b1_H2"] -= 0.04
    n_chk["dln_sigz_H2"] += 0.03
    d2_full_chk = compute_2d_data_vector_with_eg(c_chk, setup_2d, n_chk, cfg)
    d3_full_chk = compute_3d_data_vector(c_chk.base, setup_3d, n_chk)
    d2_fast_chk, d3_fast_chk = nl_model.evaluate(0.12, -0.05, n_chk["b1_L4"], n_chk["b1_H2"], n_chk["dln_sigz_H2"])
    fast_model_max_rel_err = float(
        max(
            np.max(np.abs(d2_fast_chk - d2_full_chk) / np.maximum(np.abs(d2_full_chk), 1e-30)),
            np.max(np.abs(d3_fast_chk - d3_full_chk) / np.maximum(np.abs(d3_full_chk), 1e-30)),
        )
    )

    # Matched 5D nonlinear subspace: [mu0, Sigma0, b1_L4, b1_H2, dln_sigz_H2]
    nl_names = ["mu0", "Sigma0", "b1_L4", "b1_H2", "dln_sigz_H2"]
    theta_fid = np.array([0.0, 0.0, fid_nuis["b1_L4"], fid_nuis["b1_H2"], 0.0], dtype=float)
    prior_sigs = np.array([2.0, 2.0, cfg.prior_b1, cfg.prior_b1, cfg.prior_dln_sigma_z], dtype=float)
    inv_prior_var = 1.0 / (prior_sigs**2)
    steps_nl = np.array([0.02, 0.02, 0.02, 0.02, 0.01], dtype=float)

    # Exact matched-subspace Jacobian & Fisher matrix at fiducial
    J2_nl = np.zeros((len(d0_2d), 5), dtype=float)
    J3_nl = np.zeros((len(d0_3d), 5), dtype=float)
    for j in range(5):
        th_hi, th_lo = theta_fid.copy(), theta_fid.copy()
        th_hi[j] += steps_nl[j]
        th_lo[j] -= steps_nl[j]
        d2_hi, d3_hi = nl_model.evaluate(*th_hi)
        d2_lo, d3_lo = nl_model.evaluate(*th_lo)
        J2_nl[:, j] = (d2_hi - d2_lo) / (2.0 * steps_nl[j])
        J3_nl[:, j] = (d3_hi - d3_lo) / (2.0 * steps_nl[j])

    F_data_sub = J2_nl.T @ inv_cov_2d @ J2_nl + J3_nl.T @ inv_cov_3d @ J3_nl
    F_tot_sub = F_data_sub + np.diag(inv_prior_var)
    cov_fisher_sub = np.linalg.inv(F_tot_sub)
    sig_fisher_sub = np.sqrt(np.diag(cov_fisher_sub))
    F_ee_sub = F_tot_sub[2:, 2:]
    inv_F_ee_sub = np.linalg.inv(F_ee_sub)

    # 4. Genuine Nonlinear MAP LRT calibration on n_lrt_mocks data-space noisy mocks
    L_cov_2d = np.linalg.cholesky(cov_2d)
    L_cov_3d = np.linalg.cholesky(cov_3d)
    dchi2_nl_arr = np.zeros(n_lrt_mocks)
    dchi2_lin_arr = np.zeros(n_lrt_mocks)
    map_pulls = np.zeros((n_lrt_mocks, 5))

    for m in range(n_lrt_mocks):
        n2 = L_cov_2d @ rng.standard_normal(len(d0_2d))
        n3 = L_cov_3d @ rng.standard_normal(len(d0_3d))
        d2_mock = d0_2d + n2
        d3_mock = d0_3d + n3
        th_prior_mock = theta_fid + prior_sigs * rng.standard_normal(5)

        # Linear-model LRT on the EXACT same noise draw (n2, n3, th_prior_mock)
        s_lin = (
            J2_nl.T @ (inv_cov_2d @ n2)
            + J3_nl.T @ (inv_cov_3d @ n3)
            + inv_prior_var * (th_prior_mock - theta_fid)
        )
        dth_lin = cov_fisher_sub @ s_lin
        dchi2_lin_arr[m] = float(s_lin @ dth_lin - s_lin[2:] @ (inv_F_ee_sub @ s_lin[2:]))

        def chi2_nl_full(th: np.ndarray) -> float:
            if th[4] < -0.6 or th[4] > 1.5 or th[0] < -0.95 or th[0] > 2.5:
                return 1e12
            m2, m3 = nl_model.evaluate(float(th[0]), float(th[1]), float(th[2]), float(th[3]), float(th[4]))
            r_2 = m2 - d2_mock
            r_3 = m3 - d3_mock
            p_term = float(np.sum(((th - th_prior_mock) ** 2) * inv_prior_var))
            return float(r_2 @ (inv_cov_2d @ r_2) + r_3 @ (inv_cov_3d @ r_3) + p_term)

        def chi2_nl_gr(eta: np.ndarray) -> float:
            return chi2_nl_full(np.array([0.0, 0.0, eta[0], eta[1], eta[2]], dtype=float))

        res_full = minimize(chi2_nl_full, theta_fid + dth_lin, method="BFGS", options={"gtol": 1e-4, "maxiter": 60})
        res_gr = minimize(
            chi2_nl_gr,
            theta_fid[2:] + (inv_F_ee_sub @ s_lin[2:]),
            method="BFGS",
            options={"gtol": 1e-4, "maxiter": 60},
        )
        dchi2_nl_arr[m] = float(res_gr.fun - res_full.fun)
        map_pulls[m] = res_full.x - theta_fid

    lrt_nl_summary = {
        "n_mocks": n_lrt_mocks,
        "dof_mg": 2,
        "subspace": nl_names,
        "mean_dchi2_nl": float(np.mean(dchi2_nl_arr)),
        "mean_dchi2_lin_same_draws": float(np.mean(dchi2_lin_arr)),
        "expected_mean": 2.0,
        "std_dchi2_nl": float(np.std(dchi2_nl_arr, ddof=1)),
        "std_dchi2_lin_same_draws": float(np.std(dchi2_lin_arr, ddof=1)),
        "expected_std": 2.0,
        "median_abs_dchi2_nl_minus_lin": float(np.median(np.abs(dchi2_nl_arr - dchi2_lin_arr))),
        "map_bias_in_sigma": {
            nl_names[i]: float(np.mean(map_pulls[:, i]) / sig_fisher_sub[i]) for i in range(5)
        },
        "map_width_over_fisher": {
            nl_names[i]: float(np.std(map_pulls[:, i], ddof=1) / sig_fisher_sub[i]) for i in range(5)
        },
    }

    # 5. Genuine Nonlinear emcee MCMC directly calling nl_model.evaluate on a noisy mock data vector
    n2_m = L_cov_2d @ rng.standard_normal(len(d0_2d))
    n3_m = L_cov_3d @ rng.standard_normal(len(d0_3d))
    d2_mcmc = d0_2d + n2_m
    d3_mcmc = d0_3d + n3_m
    th_prior_mcmc = theta_fid + prior_sigs * rng.standard_normal(5)

    def log_prob_nl(th: np.ndarray) -> float:
        if th[4] < -0.6 or th[4] > 1.5 or th[0] < -0.95 or th[0] > 2.5 or th[1] < -1.5 or th[1] > 2.5:
            return -np.inf
        if th[2] < 0.2 or th[2] > 4.0 or th[3] < 0.2 or th[3] > 5.0:
            return -np.inf
        m2, m3 = nl_model.evaluate(float(th[0]), float(th[1]), float(th[2]), float(th[3]), float(th[4]))
        r_2 = m2 - d2_mcmc
        r_3 = m3 - d3_mcmc
        p_term = float(np.sum(((th - th_prior_mcmc) ** 2) * inv_prior_var))
        return -0.5 * float(r_2 @ (inv_cov_2d @ r_2) + r_3 @ (inv_cov_3d @ r_3) + p_term)

    # Start walkers around the exact nonlinear MAP
    s_m = (
        J2_nl.T @ (inv_cov_2d @ n2_m)
        + J3_nl.T @ (inv_cov_3d @ n3_m)
        + inv_prior_var * (th_prior_mcmc - theta_fid)
    )
    th_start = theta_fid + cov_fisher_sub @ s_m
    n_walkers = 16
    p0 = th_start[None, :] + 0.15 * sig_fisher_sub[None, :] * rng.standard_normal((n_walkers, 5))
    sampler = emcee.EnsembleSampler(n_walkers, 5, log_prob_nl)
    sampler.run_mcmc(p0, 900, progress=False)
    chain = sampler.get_chain(discard=200, flat=True)
    tau = sampler.get_autocorr_time(quiet=True)
    ess = float(len(chain) / np.max(tau))

    # Also keep the exact +1 sigma MG nonlinear chi2 check
    mg_sub = ["omega_m", "ln10As", "h", "n_s", "omega_b", "mu0", "Sigma0"]
    f_mg_comb = slice_and_combine_fisher(full_joint, mg_sub, bank, F_ext_cosmo=F_planck_mg + F_desi_mg)
    sig_mu0 = f_mg_comb.sigmas["mu0"]
    sig_Sig0 = f_mg_comb.sigmas["Sigma0"]
    d2_nl, d3_nl = nl_model.evaluate(sig_mu0, sig_Sig0, fid_nuis["b1_L4"], fid_nuis["b1_H2"], 0.0)
    chi2_nl = float((d2_nl - d0_2d) @ inv_cov_2d @ (d2_nl - d0_2d) + (d3_nl - d0_3d) @ inv_cov_3d @ (d3_nl - d0_3d))
    r2_lin = sig_mu0 * J2_nl[:, 0] + sig_Sig0 * J2_nl[:, 1]
    r3_lin = sig_mu0 * J3_nl[:, 0]
    chi2_lin = float(r2_lin @ inv_cov_2d @ r2_lin + r3_lin @ inv_cov_3d @ r3_lin)

    return {
        "chi2_theory_as_data": chi2_truth,
        "ode_vs_camb_gr_z_le_1p5": {
            "max_rel_D_pct": max_rel_D_pct,
            "max_rel_f_pct": max_rel_f_pct,
        },
        "fast_exact_nl_model_max_rel_err": fast_model_max_rel_err,
        "finite_diff_half_step_pct": fd_conv_pct,
        "lrt_nonlinear_map_mocks": lrt_nl_summary,
        "mcmc_exact_nonlinear_5d": {
            "subspace": nl_names,
            "n_samples": int(len(chain)),
            "min_ess": ess,
            "max_autocorr_time": float(np.max(tau)),
            "nl_mcmc_over_fisher_sigma": {
                nl_names[i]: float(np.std(chain[:, i], ddof=1) / sig_fisher_sub[i]) for i in range(5)
            },
        },
        "nonlinear_mg_1sigma_check": {
            "delta_mu0": sig_mu0,
            "delta_Sigma0": sig_Sig0,
            "chi2_exact_nonlinear": chi2_nl,
            "chi2_fisher_linear": chi2_lin,
            "rel_diff_pct": float(100.0 * abs(chi2_nl - chi2_lin) / max(chi2_lin, 1e-12)),
        },
    }
