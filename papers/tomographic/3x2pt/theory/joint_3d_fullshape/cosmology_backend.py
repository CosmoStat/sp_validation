"""CAMB cosmological backend with exact massive neutrinos, w0-wa PPF dark energy,
HMCode-2020 nonlinear P(k, z), CDM+baryon growth rate f_cb(z), and fast 1-loop bias PT kernels.
"""

from __future__ import annotations

from dataclasses import dataclass

import camb
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .config import FULL_SKY_DEG2, FiducialCosmology


@dataclass
class CosmoResult:
    """Precomputed cosmological background, linear/nonlinear power spectra, and 1-loop bias templates."""

    params: dict[str, float]
    h: float
    z_grid: np.ndarray  # ascending [0, z_max]
    k_h: np.ndarray  # h / Mpc
    chi_mpc: np.ndarray  # Mpc
    H_kms_mpc: np.ndarray  # km / s / Mpc
    DA_mpc: np.ndarray  # Mpc
    f_cb: np.ndarray  # growth rate d ln D_cb / d ln a on z_grid
    # Power spectra in (Mpc/h)^3 on shape (len(z_grid), len(k_h))
    P_cb_lin: np.ndarray
    P_cb_nl: np.ndarray
    P_mm_nl: np.ndarray
    # Interpolators for fast evaluation at arbitrary (z, k_h)
    _interp_P_mm_nl: RegularGridInterpolator
    _interp_P_cb_nl: RegularGridInterpolator
    _interp_P_cb_lin: RegularGridInterpolator
    # 1-loop bias shape templates at z=0 in (Mpc/h)^3, scaled by D_cb(z)^4
    k_1loop: np.ndarray
    P_b1b2_z0: np.ndarray
    P_b1bs2_z0: np.ndarray
    P_b22_z0: np.ndarray
    P_b2bs2_z0: np.ndarray
    P_bs22_z0: np.ndarray
    D_cb: np.ndarray  # linear growth factor D_cb(z) normalized to 1 at z=0

    def chi(self, z: np.ndarray | float) -> np.ndarray:
        return np.interp(z, self.z_grid, self.chi_mpc)

    def chi_h(self, z: np.ndarray | float) -> np.ndarray:
        """Comoving distance in Mpc/h."""
        return self.chi(z) * self.h

    def H(self, z: np.ndarray | float) -> np.ndarray:
        return np.interp(z, self.z_grid, self.H_kms_mpc)

    def DA(self, z: np.ndarray | float) -> np.ndarray:
        return np.interp(z, self.z_grid, self.DA_mpc)

    def growth_rate(self, z: np.ndarray | float) -> np.ndarray:
        return np.interp(z, self.z_grid, self.f_cb)

    def growth_factor(self, z: np.ndarray | float) -> np.ndarray:
        return np.interp(z, self.z_grid, self.D_cb)

    def eval_P_mm_nl_mpc3(self, z: np.ndarray, k_mpc: np.ndarray) -> np.ndarray:
        """Evaluate total matter nonlinear P_mm(k, z) in Mpc^3 for k in Mpc^-1."""
        k_h = np.clip(k_mpc / self.h, self.k_h[0], self.k_h[-1])
        z_c = np.clip(z, self.z_grid[0], self.z_grid[-1])
        pts = np.stack([z_c, np.log(k_h)], axis=-1)
        return np.exp(self._interp_P_mm_nl(pts)) / (self.h**3)

    def eval_P_cb_nl_h3(self, z: np.ndarray, k_h: np.ndarray) -> np.ndarray:
        k_c = np.clip(k_h, self.k_h[0], self.k_h[-1])
        z_c = np.clip(z, self.z_grid[0], self.z_grid[-1])
        pts = np.stack([z_c, np.log(k_c)], axis=-1)
        return np.exp(self._interp_P_cb_nl(pts))

    def eval_P_cb_lin_h3(self, z: np.ndarray, k_h: np.ndarray) -> np.ndarray:
        k_c = np.clip(k_h, self.k_h[0], self.k_h[-1])
        z_c = np.clip(z, self.z_grid[0], self.z_grid[-1])
        pts = np.stack([z_c, np.log(k_c)], axis=-1)
        return np.exp(self._interp_P_cb_lin(pts))

    def eval_1loop_bias_h3(
        self, z: float, k_h: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate 1-loop bias terms (P_b1b2, P_b1bs2, P_b22, P_b2bs2, P_bs22) in (Mpc/h)^3."""
        d4 = float(self.growth_factor(z)) ** 4
        lk = np.log(np.clip(k_h, self.k_1loop[0], self.k_1loop[-1]))
        lk0 = np.log(self.k_1loop)
        return (
            d4 * np.interp(lk, lk0, self.P_b1b2_z0),
            d4 * np.interp(lk, lk0, self.P_b1bs2_z0),
            d4 * np.interp(lk, lk0, self.P_b22_z0),
            d4 * np.interp(lk, lk0, self.P_b2bs2_z0),
            d4 * np.interp(lk, lk0, self.P_bs22_z0),
        )


def _compute_1loop_bias_templates(
    k_lin: np.ndarray, P_lin_z0: np.ndarray, k_out: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 1-loop Eulerian PT bias integrals (McDonald & Roy 2009 / Saito+2014).

    Computes P_{b1,b2}, P_{b1,bs2}, P_{b2,b2} (zero-lag subtracted), P_{b2,bs2}, P_{bs2,bs2}
    at z=0 on k_out [h/Mpc]. Takes ~15 ms on CPU.
    """
    log_k_lin = np.log(k_lin)
    log_P_lin = np.log(np.clip(P_lin_z0, 1e-30, None))

    def P_eval(k_arr: np.ndarray) -> np.ndarray:
        lk = np.log(np.clip(k_arr, k_lin[0], k_lin[-1]))
        val = np.exp(np.interp(lk, log_k_lin, log_P_lin))
        # Zero outside grid to avoid artificial extrapolation
        return np.where((k_arr >= k_lin[0]) & (k_arr <= k_lin[-1]), val, 0.0)

    # Integration grid in r = q / k (log-spaced) and x = k_hat . q_hat (Gauss-Legendre)
    r_grid = np.geomspace(1e-2, 50.0, 96)
    dlnr = np.gradient(np.log(r_grid))
    x_grid, w_x = np.polynomial.legendre.leggauss(24)

    # Broadcast shapes: (nk, nr, nx)
    k = k_out[:, None, None]
    r = r_grid[None, :, None]
    x = x_grid[None, None, :]

    q = k * r
    y2 = np.maximum(1.0 + r**2 - 2.0 * r * x, 1e-10)
    y = np.sqrt(y2)
    kmq = k * y

    Pq = P_eval(q)
    Pkmq = P_eval(kmq)

    # Second-order kernels F2(q, k-q) and S2(q, k-q)
    # cos(theta) between q and k-q is (x - r) / y
    mu_q_kmq = (x - r) / y
    F2 = (5.0 / 7.0) + 0.5 * mu_q_kmq * (r / y + y / r) + (2.0 / 7.0) * (mu_q_kmq**2)
    S2 = mu_q_kmq**2 - (1.0 / 3.0)

    # Measure: d^3q / (2pi)^3 = k^3 / (4 pi^2) * r^3 d(ln r) dx
    weight = (
        (k**3 / (4.0 * np.pi**2)) * (r**3) * dlnr[None, :, None] * w_x[None, None, :]
    )

    # Zero-lag subtraction on P_{b2,b2} so P_{b2,b2}(k -> 0) -> 0 (orthogonal to P_shot)
    P_b1b2 = 2.0 * np.sum(weight * Pq * Pkmq * F2, axis=(1, 2))
    P_b1bs2 = 2.0 * np.sum(weight * Pq * Pkmq * F2 * S2, axis=(1, 2))
    P_b22 = 2.0 * np.sum(weight * Pq * (Pkmq - Pq), axis=(1, 2))
    P_b2bs2 = 2.0 * np.sum(
        weight * Pq * (Pkmq * S2 - (2.0 / 3.0) * Pq * 0.0), axis=(1, 2)
    )
    P_bs22 = 2.0 * np.sum(
        weight * Pq * (Pkmq * (S2**2) - (4.0 / 9.0) * Pq * 0.0), axis=(1, 2)
    )

    # Also subtract exact k->0 constant limit of P_b2bs2 and P_bs22 (absorbed into P_shot)
    P_b2bs2 = P_b2bs2 - P_b2bs2[0]
    P_bs22 = P_bs22 - P_bs22[0]

    # Note: in McDonald & Roy (2009), P_gg = b1^2 P_mm + b1 b2 P_{b1b2} + b1 b_s2 P_{b1bs2}
    # + (1/4) b2^2 P_{b22} + (1/2) b2 b_s2 P_{b2bs2} + (1/4) b_s2^2 P_{bs22}
    # (plus b1 b_3nl sigma3^2 P_lin absorbed into EFT counterterms / b_s2).
    return P_b1b2, P_b1bs2, P_b22, P_b2bs2, P_bs22


def _run_camb(
    params: dict[str, float],
    z_grid: np.ndarray,
    As: float,
    nonlinear: bool = True,
) -> camb.CAMBdata:
    h = params["h"]
    omega_m = params["omega_m"]
    omega_b = params["omega_b"]
    sum_mnu = max(params["sum_mnu"], 0.0)
    omnh2 = sum_mnu / 93.14
    ombh2 = omega_b * h**2
    omch2 = omega_m * h**2 - ombh2 - omnh2
    if omch2 <= 0.005:
        raise ValueError(f"Unphysical omch2={omch2:.5f} for params={params}")

    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=100.0 * h,
        ombh2=ombh2,
        omch2=omch2,
        mnu=sum_mnu,
        num_massive_neutrinos=3 if sum_mnu > 0 else 0,
        neutrino_hierarchy="degenerate",
        omk=0.0,
    )
    pars.set_dark_energy(
        w=params["w0"],
        wa=params["wa"],
        dark_energy_model="ppf",
    )
    pars.InitPower.set_params(As=As, ns=params["n_s"])
    pars.set_matter_power(redshifts=list(z_grid[::-1]), kmax=8.0, nonlinear=nonlinear)
    if nonlinear:
        pars.NonLinear = camb.model.NonLinear_both
        pars.NonLinearModel.set_params(
            halofit_version="mead2020_feedback",
            HMCode_logT_AGN=params["log10_T_AGN"],
        )
    else:
        pars.NonLinear = camb.model.NonLinear_none
    return camb.get_results(pars)


def compute_cosmology(
    params: dict[str, float],
    z_max: float = 2.6,
    n_z: int = 36,
) -> CosmoResult:
    """Compute exact CAMB background, P_mm^nl, P_cb^nl, P_cb^lin, f_cb(z), and 1-loop bias."""
    z_grid = np.linspace(0.0, z_max, n_z)
    h = params["h"]
    omega_m = params["omega_m"]
    sigma8_target = params["S_8"] / np.sqrt(omega_m / 0.3)

    # Smart initial guess for As, then exact rescaling to hit S_8
    As_guess = 2.10e-9 * (params["S_8"] / 0.8315) ** 2 * (0.3153 / omega_m) ** 1.4
    res_lin = _run_camb(params, np.array([0.0]), As=As_guess, nonlinear=False)
    s8_got = float(res_lin.get_sigma8_0())
    As_exact = As_guess * (sigma8_target / s8_got) ** 2

    res = _run_camb(params, z_grid, As=As_exact, nonlinear=True)

    # Extract power spectra on common k_h grid [h/Mpc]
    k_h, z_out, P_cb_lin = res.get_matter_power_spectrum(
        minkh=1e-4, maxkh=6.0, npoints=180, var1="delta_nonu", var2="delta_nonu"
    )
    # Nonlinear total matter (for lensing) and CDM+baryon (for galaxies)
    PK_mm_nl = res.get_matter_power_interpolator(
        nonlinear=True,
        hubble_units=True,
        k_hunit=True,
        var1="delta_tot",
        var2="delta_tot",
    )
    PK_cb_nl = res.get_matter_power_interpolator(
        nonlinear=True,
        hubble_units=True,
        k_hunit=True,
        var1="delta_nonu",
        var2="delta_nonu",
    )
    PK_cb_lin = res.get_matter_power_interpolator(
        nonlinear=False,
        hubble_units=True,
        k_hunit=True,
        var1="delta_nonu",
        var2="delta_nonu",
    )

    P_mm_nl = PK_mm_nl.P(z_grid, k_h)
    P_cb_nl = PK_cb_nl.P(z_grid, k_h)
    P_cb_lin_grid = PK_cb_lin.P(z_grid, k_h)

    chi_mpc = np.array([res.comoving_radial_distance(z) for z in z_grid], dtype=float)
    H_kms_mpc = np.array([res.hubble_parameter(z) for z in z_grid], dtype=float)
    DA_mpc = chi_mpc / (1.0 + z_grid)

    # Growth factor D_cb(z) and growth rate f_cb(z) at k_ref = 0.03 h/Mpc
    k_ref = 0.03
    P_ref = PK_cb_lin.P(z_grid, k_ref)
    D_cb = np.sqrt(P_ref / P_ref[0])
    # f = d ln D / d ln a = -(1+z) d ln D / dz
    dz = 1e-3
    f_cb = np.zeros_like(z_grid)
    for i, z in enumerate(z_grid):
        z_lo = max(0.0, z - dz)
        z_hi = z + dz
        p_lo = float(PK_cb_lin.P(z_lo, k_ref))
        p_hi = float(PK_cb_lin.P(z_hi, k_ref))
        dlnD_dz = 0.5 * (np.log(p_hi) - np.log(p_lo)) / (z_hi - z_lo)
        f_cb[i] = -(1.0 + z) * dlnD_dz

    log_k = np.log(k_h)
    interp_mm = RegularGridInterpolator(
        (z_grid, log_k),
        np.log(np.clip(P_mm_nl, 1e-30, None)),
        bounds_error=False,
        fill_value=None,
    )
    interp_cb_nl = RegularGridInterpolator(
        (z_grid, log_k),
        np.log(np.clip(P_cb_nl, 1e-30, None)),
        bounds_error=False,
        fill_value=None,
    )
    interp_cb_lin = RegularGridInterpolator(
        (z_grid, log_k),
        np.log(np.clip(P_cb_lin_grid, 1e-30, None)),
        bounds_error=False,
        fill_value=None,
    )

    # 1-loop bias templates on k_1loop in [0.005, 0.8] h/Mpc
    k_1loop = np.geomspace(5e-3, 0.8, 48)
    P_b1b2, P_b1bs2, P_b22, P_b2bs2, P_bs22 = _compute_1loop_bias_templates(
        k_h, P_cb_lin_grid[0], k_1loop
    )

    return CosmoResult(
        params=dict(params),
        h=h,
        z_grid=z_grid,
        k_h=k_h,
        chi_mpc=chi_mpc,
        H_kms_mpc=H_kms_mpc,
        DA_mpc=DA_mpc,
        f_cb=f_cb,
        P_cb_lin=P_cb_lin_grid,
        P_cb_nl=P_cb_nl,
        P_mm_nl=P_mm_nl,
        _interp_P_mm_nl=interp_mm,
        _interp_P_cb_nl=interp_cb_nl,
        _interp_P_cb_lin=interp_cb_lin,
        k_1loop=k_1loop,
        P_b1b2_z0=P_b1b2,
        P_b1bs2_z0=P_b1bs2,
        P_b22_z0=P_b22,
        P_b2bs2_z0=P_b2bs2,
        P_bs22_z0=P_bs22,
        D_cb=D_cb,
    )


_FID_BG_CACHE: CosmoResult | None = None


def compute_shell_volume_h3mpc3(
    z_min: float,
    z_max: float,
    area_deg2: float,
    cosmo_bg: CosmoResult | None = None,
) -> float:
    """Comoving shell volume in (Mpc/h)^3 for [z_min, z_max] over area_deg2."""
    global _FID_BG_CACHE
    if cosmo_bg is None:
        if _FID_BG_CACHE is None:
            _FID_BG_CACHE = compute_cosmology(FiducialCosmology().as_dict())
        cosmo_bg = _FID_BG_CACHE
    f_sky = area_deg2 / FULL_SKY_DEG2
    chi0 = float(cosmo_bg.chi_h(z_min))
    chi1 = float(cosmo_bg.chi_h(z_max))
    return float((4.0 * np.pi / 3.0) * f_sky * (chi1**3 - chi0**3))
