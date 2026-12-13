"""Observable-level external Fisher priors (Planck 2018 CMB, DESI DR1/DR2 BAO, DESI RSD proxy)
and matched-methodology survey benchmark configs (DES Y6-like, KiDS-Legacy-like 2D 3x2pt).

All external priors are computed via exact central finite differences of CAMB observables
on the shared ExtendedCosmoBank, preserving exact (Omega_m, h, w0, wa, sum_mnu, ln10As, mu0, Sigma0)
degeneracy directions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from joint_3d_fullshape.config import ForecastConfig, LensBin, SourceBin

from .mg_and_background import ExtendedCosmoResult


@dataclass
class ExtendedCosmoBank:
    """Precomputed fiducial and +/- perturbed ExtendedCosmoResult bank."""

    fid: ExtendedCosmoResult
    plus: dict[str, ExtendedCosmoResult]
    minus: dict[str, ExtendedCosmoResult]
    steps: dict[str, float]


def _obs_planck_primary(c: ExtendedCosmoResult) -> np.ndarray:
    """Compressed Planck 2018 TTTEEE+lowE (PR3, no lensing) observables:
    [R_shift, l_A, omega_b_h2, n_s, ln10As].
    """
    return np.array(
        [c.R_shift, c.l_A, c.omega_b_h2, float(c.base.params["n_s"]), c.ln10As],
        dtype=float,
    )


def compute_planck_primary_fisher(
    bank: ExtendedCosmoBank,
    cosmo_names: list[str],
    include_cmb_lensing: bool = False,
) -> np.ndarray:
    """Exact Planck 2018 primary CMB Fisher matrix projected onto `cosmo_names`.

    Compressed shift-parameter covariance from Chen, Huang & Wang (2019, JCAP 02, 012,
    arXiv:1808.05724, Table 1 for flat w0-waCDM, Planck 2018 TTTEEE+lowE) augmented with
    Planck 2018 VI Table 2 primordial amplitude uncertainty sigma(ln 10^10 A_s) = 0.016
    (marginalized over reionization optical depth tau).

    When `include_cmb_lensing=True`, adds an independent 2.5% measurement of the CMB lensing
    amplitude proxy A_lens^CMB ~ Sigma(z=2)^2 * sigma_8(z=0)^2 * (Omega_m/0.3)^0.5 (Planck PR4).
    """
    # Standard deviations: [R, l_A, omega_b_h2, n_s, ln10As]
    sig = np.array([0.0046, 0.088, 0.00015, 0.0042, 0.016], dtype=float)
    # Correlation matrix for (R, l_A, omega_b_h2, n_s) from Chen+2019 Table 1 (w0waCDM, TTTEEE+lowE)
    corr = np.array(
        [
            [1.00, 0.46, -0.66, -0.74, 0.00],
            [0.46, 1.00, -0.33, -0.34, 0.00],
            [-0.66, -0.33, 1.00, 0.51, 0.00],
            [-0.74, -0.34, 0.51, 1.00, 0.00],
            [0.00, 0.00, 0.00, 0.00, 1.00],
        ],
        dtype=float,
    )
    cov = np.outer(sig, sig) * corr

    def eval_vec(c: ExtendedCosmoResult) -> np.ndarray:
        v = _obs_planck_primary(c)
        if not include_cmb_lensing:
            return v
        # Effective CMB lensing power spectrum amplitude at z_eff ~ 2:
        # C_ell^{phi phi} ~ Sigma(z=2)^2 * S_8^2 * (Omega_m/0.3)^(-0.5) * (Omega_m/0.3)^0.5
        # More accurately, Planck phi-phi constrains sigma_8 * Omega_m^0.25 * Sigma(z=2) to ~1.25%
        # (so power amplitude to ~2.5%).
        sig_z2 = float(c.Sigma(2.0))
        s8_om025 = c.sigma8_0 * (float(c.base.params["omega_m"]) / 0.3) ** 0.25
        a_lens_proxy = sig_z2 * s8_om025
        return np.append(v, np.log(a_lens_proxy))

    if include_cmb_lensing:
        cov_ext = np.zeros((6, 6), dtype=float)
        cov_ext[:5, :5] = cov
        cov_ext[5, 5] = 0.0125**2  # 1.25% on amplitude -> 2.5% on C_ell^{phi phi}
        cov = cov_ext

    inv_cov = np.linalg.inv(cov)
    n_c = len(cosmo_names)
    n_obs = cov.shape[0]
    J = np.zeros((n_obs, n_c), dtype=float)
    for j, p in enumerate(cosmo_names):
        if p in bank.plus:
            dp = bank.steps[p]
            J[:, j] = (eval_vec(bank.plus[p]) - eval_vec(bank.minus[p])) / (2.0 * dp)
    return J.T @ inv_cov @ J


# Published DESI BAO fractional uncertainties and (D_M/r_d, D_H/r_d) correlations:
# DESI DR1 (2024, arXiv:2404.03002, Table 1)
DESI_DR1_BAO_SPECS: list[dict[str, float | str]] = [
    {"name": "BGS", "z": 0.295, "kind": "DV", "frac_dv": 0.0190},
    {
        "name": "LRG1",
        "z": 0.510,
        "kind": "DM_DH",
        "frac_dm": 0.0184,
        "frac_dh": 0.0290,
        "rho": -0.445,
    },
    {
        "name": "LRG2",
        "z": 0.706,
        "kind": "DM_DH",
        "frac_dm": 0.0188,
        "frac_dh": 0.0298,
        "rho": -0.420,
    },
    {
        "name": "LRG3+ELG1",
        "z": 0.930,
        "kind": "DM_DH",
        "frac_dm": 0.0129,
        "frac_dh": 0.0196,
        "rho": -0.389,
    },
    {
        "name": "ELG2",
        "z": 1.317,
        "kind": "DM_DH",
        "frac_dm": 0.0249,
        "frac_dh": 0.0304,
        "rho": -0.444,
    },
    {"name": "QSO", "z": 1.491, "kind": "DV", "frac_dv": 0.0257},
    {
        "name": "Lya",
        "z": 2.330,
        "kind": "DM_DH",
        "frac_dm": 0.0237,
        "frac_dh": 0.0199,
        "rho": -0.480,
    },
]

# DESI DR2 (2025, arXiv:2503.14738, Table IV)
DESI_DR2_BAO_SPECS: list[dict[str, float | str]] = [
    {"name": "BGS", "z": 0.295, "kind": "DV", "frac_dv": 0.0094},
    {
        "name": "LRG1",
        "z": 0.510,
        "kind": "DM_DH",
        "frac_dm": 0.0123,
        "frac_dh": 0.0196,
        "rho": -0.459,
    },
    {
        "name": "LRG2",
        "z": 0.706,
        "kind": "DM_DH",
        "frac_dm": 0.0102,
        "frac_dh": 0.0167,
        "rho": -0.404,
    },
    {
        "name": "LRG3+ELG1",
        "z": 0.934,
        "kind": "DM_DH",
        "frac_dm": 0.0076,
        "frac_dh": 0.0110,
        "rho": -0.416,
    },
    {
        "name": "ELG2",
        "z": 1.321,
        "kind": "DM_DH",
        "frac_dm": 0.0117,
        "frac_dh": 0.0160,
        "rho": -0.434,
    },
    {
        "name": "QSO",
        "z": 1.484,
        "kind": "DM_DH",
        "frac_dm": 0.0248,
        "frac_dh": 0.0472,
        "rho": -0.500,
    },
    {
        "name": "Lya",
        "z": 2.330,
        "kind": "DM_DH",
        "frac_dm": 0.0136,
        "frac_dh": 0.0117,
        "rho": -0.431,
    },
]


def compute_desi_bao_fisher(
    bank: ExtendedCosmoBank,
    cosmo_names: list[str],
    release: str = "DR2",
) -> np.ndarray:
    """Exact observable-level DESI BAO Fisher matrix projected onto `cosmo_names`."""
    specs = DESI_DR2_BAO_SPECS if release.upper() == "DR2" else DESI_DR1_BAO_SPECS
    fid = bank.fid

    def eval_bao(c: ExtendedCosmoResult) -> np.ndarray:
        vals: list[float] = []
        for s in specs:
            z = float(s["z"])
            if s["kind"] == "DV":
                vals.append(c.D_V_over_rd(z))
            else:
                vals.append(c.D_M_over_rd(z))
                vals.append(c.D_H_over_rd(z))
        return np.array(vals, dtype=float)

    d_fid = eval_bao(fid)
    n_obs = len(d_fid)
    cov = np.zeros((n_obs, n_obs), dtype=float)
    pos = 0
    for s in specs:
        if s["kind"] == "DV":
            sig = float(s["frac_dv"]) * d_fid[pos]
            cov[pos, pos] = sig**2
            pos += 1
        else:
            s_dm = float(s["frac_dm"]) * d_fid[pos]
            s_dh = float(s["frac_dh"]) * d_fid[pos + 1]
            rho = float(s["rho"])
            cov[pos, pos] = s_dm**2
            cov[pos + 1, pos + 1] = s_dh**2
            cov[pos, pos + 1] = rho * s_dm * s_dh
            cov[pos + 1, pos] = rho * s_dm * s_dh
            pos += 2

    inv_cov = np.linalg.inv(cov)
    n_c = len(cosmo_names)
    J = np.zeros((n_obs, n_c), dtype=float)
    for j, p in enumerate(cosmo_names):
        if p in bank.plus:
            dp = bank.steps[p]
            J[:, j] = (eval_bao(bank.plus[p]) - eval_bao(bank.minus[p])) / (2.0 * dp)
    return J.T @ inv_cov @ J


def compute_desi_rsd_proxy_fisher(
    bank: ExtendedCosmoBank,
    cosmo_names: list[str],
    release: str = "DR2",
) -> np.ndarray:
    """DESI 3D RSD f*sigma_8(z) proxy Fisher matrix (sensitive to mu0, blind to Sigma0).

    Used to contrast DESI alone (BAO + RSD) against UNIONS 2D+3D in (mu0, Sigma0).
    Fractional f*sigma_8 uncertainties approximate DESI Y1/DR1 full-shape (arXiv:2411.12021)
    and DR2 projections (~1.4x tighter).
    """
    # (z_eff, frac_err_DR1)
    bins_dr1 = [
        (0.295, 0.085),
        (0.510, 0.048),
        (0.706, 0.042),
        (0.930, 0.032),
        (1.317, 0.045),
        (1.491, 0.075),
    ]
    scale = 1.0 / 1.4 if release.upper() == "DR2" else 1.0

    def eval_fs8(c: ExtendedCosmoResult) -> np.ndarray:
        vals = []
        for z, _ in bins_dr1:
            f_z = float(c.base.growth_rate(z))
            D_z = float(c.base.growth_factor(z))
            # sigma8(z) = sigma8(0) * D_cb(z) (already includes R_D(z)!)
            vals.append(f_z * c.sigma8_0 * D_z)
        return np.array(vals, dtype=float)

    d_fid = eval_fs8(bank.fid)
    sigs = np.array(
        [scale * frac * d_fid[i] for i, (_, frac) in enumerate(bins_dr1)], dtype=float
    )
    inv_cov = np.diag(1.0 / (sigs**2))

    n_c = len(cosmo_names)
    J = np.zeros((len(bins_dr1), n_c), dtype=float)
    for j, p in enumerate(cosmo_names):
        if p in bank.plus:
            dp = bank.steps[p]
            J[:, j] = (eval_fs8(bank.plus[p]) - eval_fs8(bank.minus[p])) / (2.0 * dp)
    return J.T @ inv_cov @ J


def make_des_y6_like_benchmark() -> tuple[
    list[SourceBin], list[LensBin], ForecastConfig
]:
    """Matched-methodology DES Y6-like 2D 3x2pt benchmark (no 3D full-shape RSD).

    4500 deg^2, 4 deeper source bins (total n_eff ~ 8.0 arcmin^-2, sigma_e ~ 0.26),
    6 MagLim-like photo-z lens bins z in [0.20, 1.05] (sigma_NMAD ~ 0.03, 2D only).
    """
    area = 4500.0
    sources = [
        SourceBin(
            "S1",
            z_mean=0.33,
            z_width=0.12,
            n_eff=2.0,
            sigma_e=0.26,
            m_prior_sigma=0.006,
            dz_prior_sigma=0.012,
        ),
        SourceBin(
            "S2",
            z_mean=0.52,
            z_width=0.14,
            n_eff=2.0,
            sigma_e=0.26,
            m_prior_sigma=0.006,
            dz_prior_sigma=0.012,
        ),
        SourceBin(
            "S3",
            z_mean=0.75,
            z_width=0.16,
            n_eff=2.0,
            sigma_e=0.26,
            m_prior_sigma=0.006,
            dz_prior_sigma=0.012,
        ),
        SourceBin(
            "S4",
            z_mean=1.00,
            z_width=0.22,
            n_eff=2.0,
            sigma_e=0.26,
            m_prior_sigma=0.006,
            dz_prior_sigma=0.015,
        ),
    ]
    lenses = [
        LensBin(
            "D1",
            "des",
            0.20,
            0.40,
            n_arcmin2=0.15,
            b1=1.45,
            sigma_nmad=0.030,
            f_out=0.02,
            area_deg2=area,
            mag_slope=0.5,
        ),
        LensBin(
            "D2",
            "des",
            0.40,
            0.55,
            n_arcmin2=0.11,
            b1=1.60,
            sigma_nmad=0.030,
            f_out=0.02,
            area_deg2=area,
            mag_slope=0.5,
        ),
        LensBin(
            "D3",
            "des",
            0.55,
            0.70,
            n_arcmin2=0.11,
            b1=1.75,
            sigma_nmad=0.030,
            f_out=0.02,
            area_deg2=area,
            mag_slope=0.6,
        ),
        LensBin(
            "D4",
            "des",
            0.70,
            0.85,
            n_arcmin2=0.14,
            b1=1.90,
            sigma_nmad=0.030,
            f_out=0.02,
            area_deg2=area,
            mag_slope=0.6,
        ),
        LensBin(
            "D5",
            "des",
            0.85,
            0.95,
            n_arcmin2=0.10,
            b1=2.05,
            sigma_nmad=0.035,
            f_out=0.03,
            area_deg2=area,
            mag_slope=0.7,
        ),
        LensBin(
            "D6",
            "des",
            0.95,
            1.05,
            n_arcmin2=0.09,
            b1=2.15,
            sigma_nmad=0.035,
            f_out=0.03,
            area_deg2=area,
            mag_slope=0.7,
        ),
    ]
    cfg = ForecastConfig(shear_area_deg2=area, overlap_area_deg2=area)
    return sources, lenses, cfg


def make_kids_legacy_like_benchmark() -> tuple[
    list[SourceBin], list[LensBin], ForecastConfig
]:
    """Matched-methodology KiDS-Legacy-like 2D 3x2pt benchmark (no 3D full-shape RSD).

    1347 deg^2 shear, 6 source bins up to z ~ 1.8 (total n_eff ~ 8.8 arcmin^-2),
    ~750 deg^2 2D BOSS/2dFLenS-like lens overlap (3 lens bins in [0.15, 0.75]).
    """
    shear_area = 1347.0
    lens_area = 750.0
    sources = [
        SourceBin(
            "S1",
            z_mean=0.26,
            z_width=0.10,
            n_eff=1.2,
            sigma_e=0.27,
            m_prior_sigma=0.008,
            dz_prior_sigma=0.010,
        ),
        SourceBin(
            "S2",
            z_mean=0.43,
            z_width=0.12,
            n_eff=1.6,
            sigma_e=0.27,
            m_prior_sigma=0.008,
            dz_prior_sigma=0.010,
        ),
        SourceBin(
            "S3",
            z_mean=0.61,
            z_width=0.14,
            n_eff=1.8,
            sigma_e=0.27,
            m_prior_sigma=0.008,
            dz_prior_sigma=0.010,
        ),
        SourceBin(
            "S4",
            z_mean=0.80,
            z_width=0.16,
            n_eff=1.6,
            sigma_e=0.27,
            m_prior_sigma=0.008,
            dz_prior_sigma=0.012,
        ),
        SourceBin(
            "S5",
            z_mean=1.05,
            z_width=0.20,
            n_eff=1.4,
            sigma_e=0.27,
            m_prior_sigma=0.008,
            dz_prior_sigma=0.015,
        ),
        SourceBin(
            "S6",
            z_mean=1.45,
            z_width=0.28,
            n_eff=1.2,
            sigma_e=0.28,
            m_prior_sigma=0.010,
            dz_prior_sigma=0.020,
        ),
    ]
    lenses = [
        LensBin(
            "K1",
            "kids",
            0.15,
            0.35,
            n_arcmin2=0.035,
            b1=1.80,
            sigma_nmad=0.001,
            f_out=0.005,
            area_deg2=lens_area,
            mag_slope=0.5,
        ),
        LensBin(
            "K2",
            "kids",
            0.35,
            0.55,
            n_arcmin2=0.045,
            b1=1.95,
            sigma_nmad=0.001,
            f_out=0.005,
            area_deg2=lens_area,
            mag_slope=0.6,
        ),
        LensBin(
            "K3",
            "kids",
            0.55,
            0.75,
            n_arcmin2=0.035,
            b1=2.10,
            sigma_nmad=0.001,
            f_out=0.005,
            area_deg2=lens_area,
            mag_slope=0.7,
        ),
    ]
    cfg = ForecastConfig(shear_area_deg2=shear_area, overlap_area_deg2=lens_area)
    return sources, lenses, cfg
