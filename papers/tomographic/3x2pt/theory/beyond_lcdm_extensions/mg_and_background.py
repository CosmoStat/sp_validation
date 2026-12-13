"""Extended CAMB cosmology backend with:
- Exact derived CMB/BAO quantities (r_d, r_star, 100*theta_star, D_M(z_*), ln(10^10 A_s), S_8)
- Exact linear growth ODE solver for scale-independent modified gravity:
      mu(a)    = 1 + mu0    * Omega_DE(a) / Omega_DE,0
      Sigma(a) = 1 + Sigma0 * Omega_DE(a) / Omega_DE,0
  normalized to exact GR CAMB growth at mu0 = 0 so chi^2 = 0 at GR truth to machine precision.
- Parameterized by primordial ln(10^10 A_s) so Planck CMB priors and MG growth shifts from z=1100
  are exact, while derived S_8 is tracked for every cosmology.
"""

from __future__ import annotations

from dataclasses import dataclass

import camb
import numpy as np
from joint_3d_fullshape.config import C_KM_S, FiducialCosmology
from joint_3d_fullshape.cosmology_backend import (
    CosmoResult,
    _compute_1loop_bias_templates,
)
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator


@dataclass
class ExtendedCosmoResult:
    """CosmoResult augmented with derived CMB/BAO observables and (mu0, Sigma0) MG functions."""

    base: CosmoResult
    # Primordial & derived late-time amplitude
    ln10As: float
    sigma8_0: float
    S_8: float
    # CMB / BAO derived observables
    r_d_mpc: float
    r_star_mpc: float
    theta_star_100: float
    D_M_star_mpc: float
    z_star: float
    R_shift: float
    l_A: float
    omega_b_h2: float
    omega_c_h2: float
    # Modified gravity parameters & functions on base.z_grid
    mu0: float
    Sigma0: float
    mu_z: np.ndarray
    Sigma_z: np.ndarray
    R_D_z: np.ndarray  # D_MG(z) / D_GR(z), identically 1 when mu0 == 0
    R_f_z: np.ndarray  # f_MG(z) / f_GR(z), identically 1 when mu0 == 0

    def mu(self, z: np.ndarray | float) -> np.ndarray:
        return np.interp(z, self.base.z_grid, self.mu_z)

    def Sigma(self, z: np.ndarray | float) -> np.ndarray:
        return np.interp(z, self.base.z_grid, self.Sigma_z)

    def D_M_over_rd(self, z: float) -> float:
        return float(self.base.chi(z)) / self.r_d_mpc

    def D_H_over_rd(self, z: float) -> float:
        return (C_KM_S / float(self.base.H(z))) / self.r_d_mpc

    def D_V_over_rd(self, z: float) -> float:
        dm = float(self.base.chi(z))
        dh = C_KM_S / float(self.base.H(z))
        return float((z * dm**2 * dh) ** (1.0 / 3.0)) / self.r_d_mpc


def solve_mg_growth_ode(
    z_grid: np.ndarray,
    omega_m: float,
    w0: float,
    wa: float,
    mu0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve exact linear growth ODE in ln(a) from a_ini=1e-3 to a=1 for scale-independent mu(a).

    d^2 D / d(ln a)^2 + (2 + d ln H / d ln a) dD/d(ln a) - (3/2) Omega_m(a) mu(a) D = 0
    where mu(a) = 1 + mu0 * Omega_DE(a) / Omega_DE,0.

    Returns (D(z_grid), f(z_grid), mu(z_grid)) with D normalized to a_ini at a_ini=1e-3.
    """
    omega_de0 = 1.0 - omega_m

    def de_rho_ratio(a: float) -> float:
        return float(a ** (-3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * (1.0 - a)))

    def E2_and_dlnH(a: float) -> tuple[float, float, float, float]:
        # Flat w0-wa background (radiation negligible for ratio R_D, R_f at z <= 10)
        de_fac = de_rho_ratio(a)
        rho_m = omega_m * a ** (-3.0)
        rho_de = omega_de0 * de_fac
        e2 = rho_m + rho_de
        w_a = w0 + wa * (1.0 - a)
        # d(E^2)/d(ln a) = -3 rho_m - 3 (1 + w(a)) rho_de
        dlnH_dlna = -1.5 * (rho_m + (1.0 + w_a) * rho_de) / e2
        om_a = rho_m / e2
        ode_a = rho_de / e2
        return e2, dlnH_dlna, om_a, ode_a

    def rhs(lna: float, y: np.ndarray) -> list[float]:
        a = float(np.exp(lna))
        _, dlnH, om_a, ode_a = E2_and_dlnH(a)
        mu_a = 1.0 + mu0 * (ode_a / omega_de0)
        D, dD = float(y[0]), float(y[1])
        ddD = -(2.0 + dlnH) * dD + 1.5 * om_a * mu_a * D
        return [dD, ddD]

    a_ini = 1e-3
    lna_ini = np.log(a_ini)
    # Matter-dominated initial conditions: D = a, dD/d(ln a) = a
    y0 = [a_ini, a_ini]
    lna_eval = np.sort(np.log(1.0 / (1.0 + z_grid)))
    sol = solve_ivp(
        rhs,
        (lna_ini, 0.0),
        y0,
        t_eval=lna_eval,
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )
    if not sol.success:
        raise RuntimeError(f"MG growth ODE failed: {sol.message}")

    # Reverse back to ascending z_grid order
    D_z = sol.y[0][::-1]
    dD_dlna_z = sol.y[1][::-1]
    f_z = dD_dlna_z / D_z

    a_z = 1.0 / (1.0 + z_grid)
    mu_z = np.array(
        [1.0 + mu0 * (E2_and_dlnH(float(a))[3] / omega_de0) for a in a_z],
        dtype=float,
    )
    return D_z, f_z, mu_z


def compute_fiducial_ln10As(fid: FiducialCosmology | None = None) -> float:
    """Find exact ln(10^10 A_s) matching the Wave 1 FiducialCosmology S_8."""
    if fid is None:
        fid = FiducialCosmology()
    h = fid.h
    omega_m = fid.omega_m
    omega_b = fid.omega_b
    sum_mnu = fid.sum_mnu
    omnh2 = sum_mnu / 93.14
    ombh2 = omega_b * h**2
    omch2 = omega_m * h**2 - ombh2 - omnh2
    sigma8_target = fid.S_8 / np.sqrt(omega_m / 0.3)

    As_guess = 2.10e-9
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
    pars.set_dark_energy(w=fid.w0, wa=fid.wa, dark_energy_model="ppf")
    pars.InitPower.set_params(As=As_guess, ns=fid.n_s)
    pars.set_matter_power(redshifts=[0.0], kmax=2.0, nonlinear=False)
    res = camb.get_results(pars)
    s8_got = float(res.get_sigma8_0())
    As_exact = As_guess * (sigma8_target / s8_got) ** 2
    return float(np.log(1e10 * As_exact))


def compute_extended_cosmology(
    params: dict[str, float],
    z_max: float = 2.6,
    n_z: int = 36,
) -> ExtendedCosmoResult:
    """Compute exact CAMB cosmology parameterized by primordial ln10As plus (mu0, Sigma0).

    Required keys in `params`:
      omega_m, ln10As, h, n_s, omega_b, w0, wa, sum_mnu, log10_T_AGN
    Optional keys:
      mu0 (default 0.0), Sigma0 (default 0.0)
    """
    z_grid = np.linspace(0.0, z_max, n_z)
    h = float(params["h"])
    omega_m = float(params["omega_m"])
    omega_b = float(params["omega_b"])
    sum_mnu = max(float(params["sum_mnu"]), 0.0)
    w0 = float(params["w0"])
    wa = float(params["wa"])
    ln10As = float(params["ln10As"])
    As = float(np.exp(ln10As) * 1e-10)
    mu0 = float(params.get("mu0", 0.0))
    Sigma0 = float(params.get("Sigma0", 0.0))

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
    pars.set_dark_energy(w=w0, wa=wa, dark_energy_model="ppf")
    pars.InitPower.set_params(As=As, ns=float(params["n_s"]))
    pars.set_matter_power(redshifts=list(z_grid[::-1]), kmax=8.0, nonlinear=True)
    pars.NonLinear = camb.model.NonLinear_both
    pars.NonLinearModel.set_params(
        halofit_version="mead2020_feedback",
        HMCode_logT_AGN=float(params["log10_T_AGN"]),
    )
    res = camb.get_results(pars)

    # Derived CMB / BAO observables
    derived = res.get_derived_params()
    r_d = float(derived["rdrag"])
    r_star = float(derived["rstar"])
    theta_star_100 = float(derived["thetastar"])
    z_star = float(derived["zstar"])
    D_M_star = 100.0 * r_star / theta_star_100  # Mpc
    R_shift = float(np.sqrt(omega_m) * (100.0 * h / C_KM_S) * D_M_star)
    l_A = float(np.pi * D_M_star / r_star)

    # Power spectra on common k_h grid [h/Mpc]
    k_h, _, _ = res.get_matter_power_spectrum(
        minkh=1e-4, maxkh=6.0, npoints=180, var1="delta_nonu", var2="delta_nonu"
    )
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

    # GR growth factor D_cb(z) and growth rate f_cb(z) at k_ref = 0.03 h/Mpc
    k_ref = 0.03
    P_ref = PK_cb_lin.P(z_grid, k_ref)
    D_cb_gr = np.sqrt(P_ref / P_ref[0])
    dz = 1e-3
    f_cb_gr = np.zeros_like(z_grid)
    for i, z in enumerate(z_grid):
        z_lo = max(0.0, z - dz)
        z_hi = z + dz
        p_lo = float(PK_cb_lin.P(z_lo, k_ref))
        p_hi = float(PK_cb_lin.P(z_hi, k_ref))
        dlnD_dz = 0.5 * (np.log(p_hi) - np.log(p_lo)) / (z_hi - z_lo)
        f_cb_gr[i] = -(1.0 + z) * dlnD_dz

    # Modified gravity (mu0, Sigma0) scaling
    if abs(mu0) > 1e-12:
        D_gr_ode, f_gr_ode, _ = solve_mg_growth_ode(z_grid, omega_m, w0, wa, 0.0)
        D_mg_ode, f_mg_ode, mu_z = solve_mg_growth_ode(z_grid, omega_m, w0, wa, mu0)
        R_D_z = D_mg_ode / D_gr_ode
        R_f_z = f_mg_ode / f_gr_ode
    else:
        R_D_z = np.ones_like(z_grid)
        R_f_z = np.ones_like(z_grid)
        mu_z = np.ones_like(z_grid)

    if abs(Sigma0) > 1e-12:
        # Omega_DE(z) / Omega_DE,0 on z_grid
        omega_de0 = 1.0 - omega_m
        a_z = 1.0 / (1.0 + z_grid)
        E2_z = (H_kms_mpc / (100.0 * h)) ** 2
        ode_ratio = np.clip((1.0 - omega_m * (a_z**-3) / E2_z) / omega_de0, 0.0, 2.0)
        Sigma_z = 1.0 + Sigma0 * ode_ratio
    else:
        Sigma_z = np.ones_like(z_grid)

    # Apply exact MG growth scaling to P(k, z), f_cb(z), D_cb(z), and sigma8(0)
    R_D_sq = (R_D_z**2)[:, None]
    P_mm_nl_mg = P_mm_nl * R_D_sq
    P_cb_nl_mg = P_cb_nl * R_D_sq
    P_cb_lin_mg = P_cb_lin_grid * R_D_sq
    f_cb_mg = f_cb_gr * R_f_z
    # Note: 1-loop bias templates are evaluated at z=0 with P_cb_lin_mg[0] (already includes R_D(0)^2),
    # and scaled by D_cb_mg(z) / D_cb_mg(0) = D_cb_gr(z) * R_D_z / R_D_z[0]!
    D_cb_mg_norm = D_cb_gr * (R_D_z / R_D_z[0])

    sigma8_0 = float(res.get_sigma8_0()) * float(R_D_z[0])
    S_8 = sigma8_0 * float(np.sqrt(omega_m / 0.3))

    log_k = np.log(k_h)
    interp_mm = RegularGridInterpolator(
        (z_grid, log_k),
        np.log(np.clip(P_mm_nl_mg, 1e-30, None)),
        bounds_error=False,
        fill_value=None,
    )
    interp_cb_nl = RegularGridInterpolator(
        (z_grid, log_k),
        np.log(np.clip(P_cb_nl_mg, 1e-30, None)),
        bounds_error=False,
        fill_value=None,
    )
    interp_cb_lin = RegularGridInterpolator(
        (z_grid, log_k),
        np.log(np.clip(P_cb_lin_mg, 1e-30, None)),
        bounds_error=False,
        fill_value=None,
    )

    k_1loop = np.geomspace(5e-3, 0.8, 48)
    P_b1b2, P_b1bs2, P_b22, P_b2bs2, P_bs22 = _compute_1loop_bias_templates(
        k_h, P_cb_lin_mg[0], k_1loop
    )

    out_params = dict(params)
    out_params["S_8"] = S_8

    base = CosmoResult(
        params=out_params,
        h=h,
        z_grid=z_grid,
        k_h=k_h,
        chi_mpc=chi_mpc,
        H_kms_mpc=H_kms_mpc,
        DA_mpc=DA_mpc,
        f_cb=f_cb_mg,
        P_cb_lin=P_cb_lin_mg,
        P_cb_nl=P_cb_nl_mg,
        P_mm_nl=P_mm_nl_mg,
        _interp_P_mm_nl=interp_mm,
        _interp_P_cb_nl=interp_cb_nl,
        _interp_P_cb_lin=interp_cb_lin,
        k_1loop=k_1loop,
        P_b1b2_z0=P_b1b2,
        P_b1bs2_z0=P_b1bs2,
        P_b22_z0=P_b22,
        P_b2bs2_z0=P_b2bs2,
        P_bs22_z0=P_bs22,
        D_cb=D_cb_mg_norm,
    )
    return ExtendedCosmoResult(
        base=base,
        ln10As=ln10As,
        sigma8_0=sigma8_0,
        S_8=S_8,
        r_d_mpc=r_d,
        r_star_mpc=r_star,
        theta_star_100=theta_star_100,
        D_M_star_mpc=D_M_star,
        z_star=z_star,
        R_shift=R_shift,
        l_A=l_A,
        omega_b_h2=ombh2,
        omega_c_h2=omch2,
        mu0=mu0,
        Sigma0=Sigma0,
        mu_z=mu_z,
        Sigma_z=Sigma_z,
        R_D_z=R_D_z,
        R_f_z=R_f_z,
    )
