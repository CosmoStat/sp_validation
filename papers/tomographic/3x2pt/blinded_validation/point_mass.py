"""Analytic real-space galaxy-galaxy lensing point-mass marginalization (MacCrann et al. 2020).

Removes non-local small-scale enclosed-mass leakage (e.g. 1-loop nonlinear galaxy bias or
1-halo baryonic redistribution below R_min) from real-space gamma_t(theta) via the exact
Woodbury precision update:

    C_marg^{-1} = C^{-1} - C^{-1} U (Sigma_B^{-1} + U^T C^{-1} U)^{-1} U^T C^{-1}

with U_{a, i} = (4 G 10^12 M_sun / c^2) * <D_ls / (D_l D_s)>_{ij} * theta_a^{-2}
in the DES Y3 geometric mode (one marginalized amplitude per lens bin i), or independent
theta_a^{-2} templates per (lens, source) pair or per lens bin.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import cho_factor, cho_solve

POINT_MASS_MODES: tuple[str, ...] = ("geometric", "per_pair", "uniform_per_lens")
_ARCMIN_TO_RAD: float = np.pi / (180.0 * 60.0)
_FOUR_G_1E12MSUN_OVER_C2_MPC: float = 1.91416634e-7


def _flat_lcdm_chi(z: np.ndarray, omega_m: float = 0.315, h: float = 0.67) -> np.ndarray:
    """Comoving distance chi(z) [Mpc] in flat LCDM."""
    z = np.asarray(z, dtype=np.float64)
    c_over_h0 = 299792.458 / (100.0 * h)
    z_fine = np.linspace(0.0, max(float(np.max(z)), 1e-3), 2048)
    ez = np.sqrt(omega_m * (1.0 + z_fine) ** 3 + (1.0 - omega_m))
    chi_fine = cumulative_trapezoid(c_over_h0 / ez, z_fine, initial=0.0)
    return np.interp(z, z_fine, chi_fine)


def compute_geometric_pm_weights(
    z_l: np.ndarray,
    nz_l: np.ndarray,
    z_s: np.ndarray,
    nz_s: np.ndarray,
    *,
    omega_m: float = 0.315,
    h: float = 0.67,
) -> np.ndarray:
    """Compute MacCrann+20 Eq. 7 matrix beta_{ij} = <D_ls / (D_l D_s)> [Mpc^-1], shape (n_l, n_s)."""
    z_l = np.asarray(z_l, dtype=np.float64)
    z_s = np.asarray(z_s, dtype=np.float64)
    nz_l = np.asarray(nz_l, dtype=np.float64)
    nz_s = np.asarray(nz_s, dtype=np.float64)
    chi_l = _flat_lcdm_chi(z_l, omega_m=omega_m, h=h)
    chi_s = _flat_lcdm_chi(z_s, omega_m=omega_m, h=h)
    n_l = nz_l.shape[1]
    n_s = nz_s.shape[1]
    beta = np.zeros((n_l, n_s), dtype=np.float64)
    ratio = np.maximum(0.0, (chi_s[None, :] - chi_l[:, None]) / np.maximum(chi_s[None, :], 1e-12))
    for j in range(n_s):
        ns = nz_s[:, j] / np.trapezoid(nz_s[:, j], z_s)
        src_int = np.trapezoid(ratio * ns[None, :], z_s, axis=1)
        geom = np.where(chi_l > 0.0, (1.0 + z_l) * src_int / np.maximum(chi_l, 1e-12), 0.0)
        for i in range(n_l):
            nl = nz_l[:, i] / np.trapezoid(nz_l[:, i], z_l)
            beta[i, j] = float(np.trapezoid(nl * geom, z_l))
    return beta


def build_gammat_pm_templates(
    n_data: int,
    gammat_rows: list[tuple[int, int, int, float]],
    *,
    mode: str = "geometric",
    beta_ij: np.ndarray | None = None,
) -> np.ndarray:
    """Construct (n_data, n_modes) point-mass template matrix U for kept gamma_t rows.

    Parameters
    ----------
    n_data : int
        Length of the kept 3x2pt data vector.
    gammat_rows : list of (row_idx, lens_bin, source_bin, theta_arcmin)
        Locations and angular separations of kept gamma_t entries inside the data vector.
    mode : {"geometric", "per_pair", "uniform_per_lens"}
        Point-mass parameterization.
    beta_ij : ndarray, shape (n_l, n_s), optional
        Geometric inverse-critical lensing efficiencies [Mpc^-1] (required for mode="geometric").
    """
    if mode not in POINT_MASS_MODES:
        raise ValueError(f"Unknown point-mass mode {mode!r}; choose from {POINT_MASS_MODES}")
    if not gammat_rows:
        return np.zeros((n_data, 0), dtype=np.float64)

    if mode == "geometric":
        if beta_ij is None:
            raise ValueError("beta_ij is required for mode='geometric'")
        lenses = sorted({gi for _, gi, _, _ in gammat_rows})
        col_of = {gi: k for k, gi in enumerate(lenses)}
        u = np.zeros((n_data, len(lenses)), dtype=np.float64)
        for row, gi, lj, th_arcmin in gammat_rows:
            th_rad = th_arcmin * _ARCMIN_TO_RAD
            u[row, col_of[gi]] = _FOUR_G_1E12MSUN_OVER_C2_MPC * float(beta_ij[gi, lj]) / (th_rad**2)
        return u

    if mode == "per_pair":
        pairs = sorted({(gi, lj) for _, gi, lj, _ in gammat_rows})
        col_of = {p: k for k, p in enumerate(pairs)}
        u = np.zeros((n_data, len(pairs)), dtype=np.float64)
        for row, gi, lj, th_arcmin in gammat_rows:
            u[row, col_of[(gi, lj)]] = 1.0 / (th_arcmin**2)
        return u

    lenses = sorted({gi for _, gi, _, _ in gammat_rows})
    col_of = {gi: k for k, gi in enumerate(lenses)}
    u = np.zeros((n_data, len(lenses)), dtype=np.float64)
    for row, gi, _, th_arcmin in gammat_rows:
        u[row, col_of[gi]] = 1.0 / (th_arcmin**2)
    return u


def apply_point_mass_marginalization(
    icov: np.ndarray,
    templates: np.ndarray,
    *,
    prior_sigma: float | np.ndarray | None = None,
) -> np.ndarray:
    """Apply the exact MacCrann+20 Woodbury precision update to ``icov``."""
    icov = np.asarray(icov, dtype=np.float64)
    u = np.asarray(templates, dtype=np.float64)
    if u.ndim != 2 or u.shape[0] != icov.shape[0]:
        raise ValueError(f"templates must have shape ({icov.shape[0]}, n_modes); got {u.shape}")
    if u.shape[1] == 0:
        return 0.5 * (icov + icov.T)

    if prior_sigma is not None:
        sig_all = np.broadcast_to(np.asarray(prior_sigma, dtype=np.float64), (templates.shape[1],))
        if not np.all(np.isfinite(sig_all)) or np.any(sig_all <= 0.0):
            raise ValueError("prior_sigma must be strictly positive and finite")

    cu = icov @ u
    diag_gram = np.einsum("ij,ij->j", u, cu)
    active = diag_gram > 0.0
    if not np.any(active):
        return 0.5 * (icov + icov.T)
    u = u[:, active]
    cu = cu[:, active]
    diag_gram = diag_gram[active]

    if prior_sigma is None:
        scale = np.sqrt(diag_gram)
        u_s = u / scale[None, :]
        cu_s = cu / scale[None, :]
        gram = 0.5 * (u_s.T @ cu_s + (u_s.T @ cu_s).T)
        fac = cho_factor(gram)
        out = icov - cu_s @ cho_solve(fac, cu_s.T)
    else:
        sig = sig_all[active]
        gram = u.T @ cu + np.diag(sig**-2)
        gram = 0.5 * (gram + gram.T)
        d = np.sqrt(np.diag(gram))
        gram_s = gram / np.outer(d, d)
        cu_s = cu / d[None, :]
        fac = cho_factor(gram_s)
        out = icov - cu_s @ cho_solve(fac, cu_s.T)
    return 0.5 * (out + out.T)
