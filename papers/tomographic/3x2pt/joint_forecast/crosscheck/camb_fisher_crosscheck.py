"""Independent CAMB (HMCode-2020 + feedback) 3x2pt Fisher cross-check engine.

Uses CAMB 2.0.4 (installed in cosmicjellyfish's environment) with zero
dependency on cloelib, CosmoPower-JAX, or sp_validation. Reproduces the
UNIONS + DES Y6 + DECADE + LSx + MagLim-type 3x2pt forecasts and runs
reconciliation ablations (SSC, baryons, Gaussian vs flat-box priors,
non-Gaussian posterior check, step-size convergence).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import camb
import numpy as np
from scipy.interpolate import interp1d
from scipy.special import j1

from local_surveys import (
    JOINT_DIR,
    Z_GRID,
    LensSample,
    SourceSample,
    join_lenses,
    load_all_local,
    select_bins,
)

C_KM_S = 299792.458
C1_RHO_CRIT = 0.0134
IA_Z_PIVOT = 0.62
FULL_SKY_DEG2 = 41252.96124941928
ARCMIN2_PER_SR = (180.0 * 60.0 / np.pi) ** 2
LMAX = 2000

FIDUCIAL_COSMO: dict[str, float] = {
    "logA": 3.044,
    "omch2": 0.12057,
    "ombh2": 0.0219961,
    "h": 0.67,
    "n_s": 0.96,
    "HMCode_logT_AGN": 7.7,
    "m_nu": 0.06,
    "A_IA": 0.83,
    "eta_IA": 0.0,
}

COSMO_PRIOR_SIGMA: dict[str, float] = {
    "logA": (3.664 - 1.609) / np.sqrt(12.0),
    "omch2": (0.20 - 0.085) / np.sqrt(12.0),
    "ombh2": 0.00055,
    "h": (0.91 - 0.40) / np.sqrt(12.0),
    "n_s": 0.042,
    "HMCode_logT_AGN": (8.5 - 7.3) / np.sqrt(12.0),
    "A_IA": 0.78,
    "eta_IA": (5.0 - (-5.0)) / np.sqrt(12.0),
}

COSMO_BOX_BOUNDS: dict[str, tuple[float, float]] = {
    "logA": (1.609, 3.664),
    "omch2": (0.085, 0.20),
    "h": (0.40, 0.91),
    "HMCode_logT_AGN": (7.3, 8.5),
    "eta_IA": (-5.0, 5.0),
}

COSMO_BOLTZ_NAMES = ("logA", "omch2", "ombh2", "h", "n_s", "HMCode_logT_AGN")
COSMO_PARAM_NAMES = (*COSMO_BOLTZ_NAMES, "A_IA", "eta_IA")

# Central finite-difference steps for Boltzmann parameters
FD_STEPS_COSMO: dict[str, float] = {
    "logA": 0.01,
    "omch2": 0.001,
    "ombh2": 0.0002,
    "h": 0.005,
    "n_s": 0.005,
    "HMCode_logT_AGN": 0.05,
}


def make_bandpowers(
    ell_min: int = 10, ell_max: int = LMAX, n_bands: int = 40
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = np.linspace(np.sqrt(ell_min), np.sqrt(ell_max + 1), n_bands + 1) ** 2
    edges = np.round(edges).astype(int)
    edges[0] = ell_min
    edges[-1] = ell_max + 1

    ell = np.arange(ell_max + 1, dtype=float)
    W = np.zeros((n_bands, ell_max + 1), dtype=float)
    n_modes = np.zeros(n_bands, dtype=float)
    for b in range(n_bands):
        lo, hi = edges[b], edges[b + 1]
        if hi <= lo:
            hi = lo + 1
        w = 2.0 * ell[lo:hi] + 1.0
        n_modes[b] = float(np.sum(w))
        W[b, lo:hi] = w / n_modes[b]
    l_eff = W @ ell
    return W, l_eff, n_modes


@dataclass
class CambCosmoData:
    """Precomputed CAMB background and power spectrum tables on Z_GRID and ELL_NODES."""

    z: np.ndarray
    chi: np.ndarray          # Mpc
    hz_over_c: np.ndarray    # 1/Mpc
    dchi_dz: np.ndarray      # Mpc
    growth_d: np.ndarray     # normalized to D(0) = 1
    omega_m: float
    h: float
    sigma8: float
    S8: float
    ell_nodes: np.ndarray
    p_nl_ell: np.ndarray     # (n_z, n_ell_nodes) P_NL((ell+0.5)/chi, z) in Mpc^3
    p_lin_interp: object     # CAMB PKInterpolator (linear, Mpc^3, k in 1/Mpc)
    p_nl_interp: object      # CAMB PKInterpolator (nonlinear, Mpc^3, k in 1/Mpc)


ELL_NODES = np.unique(
    np.concatenate(
        [
            np.arange(10.0, 40.0, 2.0),
            np.geomspace(40.0, float(LMAX), 65),
        ]
    )
)


def compute_camb_cosmo(params: dict[str, float], *, halofit_version: str = "mead2020_feedback") -> CambCosmoData:
    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=100.0 * params["h"],
        ombh2=params["ombh2"],
        omch2=params["omch2"],
        mnu=params["m_nu"],
        omk=0.0,
        num_massive_neutrinos=1,
    )
    pars.InitPower.set_params(As=np.exp(params["logA"]) * 1e-10, ns=params["n_s"])
    pars.NonLinear = camb.model.NonLinear_both
    if halofit_version == "mead2020_feedback":
        pars.NonLinearModel.set_params(
            halofit_version="mead2020_feedback",
            HMCode_logT_AGN=params["HMCode_logT_AGN"],
        )
    else:
        pars.NonLinearModel.set_params(halofit_version=halofit_version)

    z_pk = np.linspace(0.0, 3.05, 62)
    pars.set_matter_power(redshifts=z_pk[::-1].tolist(), kmax=20.0, nonlinear=True)
    res = camb.get_results(pars)

    s8 = float(res.get_sigma8_0())
    om = float(res.get_Omega("cdm", 0) + res.get_Omega("baryon", 0) + res.get_Omega("nu", 0))
    S8 = s8 * np.sqrt(om / 0.3)

    p_nl_interp = res.get_matter_power_interpolator(
        nonlinear=True, hubble_units=False, k_hunit=False, extrap_kmax=100.0
    )
    p_lin_interp = res.get_matter_power_interpolator(
        nonlinear=False, hubble_units=False, k_hunit=False, extrap_kmax=100.0
    )

    z = Z_GRID
    chi = res.comoving_radial_distance(z)
    hz = res.hubble_parameter(z)  # km/s/Mpc
    hz_over_c = hz / C_KM_S
    dchi_dz = C_KM_S / hz

    # Linear growth factor D(z) normalized to D(0) = 1 at k = 1e-3 Mpc^-1
    p_ref_0 = float(p_lin_interp.P(0.0, 1e-3))
    p_ref_z = np.asarray(p_lin_interp.P(z, 1e-3, grid=False), dtype=float)
    growth_d = np.sqrt(np.maximum(p_ref_z / p_ref_0, 1e-12))

    # Evaluate P_NL((ell + 0.5) / chi(z), z) on (len(z), len(ELL_NODES))
    k_grid = (ELL_NODES[None, :] + 0.5) / np.maximum(chi[:, None], 1e-3)
    p_nl_ell = np.zeros((len(z), len(ELL_NODES)), dtype=float)
    for iz, zv in enumerate(z):
        kv = k_grid[iz]
        m = (kv >= 1e-4) & (kv <= 80.0)
        if np.any(m):
            p_nl_ell[iz, m] = p_nl_interp.P(float(zv), kv[m], grid=False)

    return CambCosmoData(
        z=z,
        chi=chi,
        hz_over_c=hz_over_c,
        dchi_dz=dchi_dz,
        growth_d=growth_d,
        omega_m=om,
        h=float(params["h"]),
        sigma8=s8,
        S8=S8,
        ell_nodes=ELL_NODES,
        p_nl_ell=p_nl_ell,
        p_lin_interp=p_lin_interp,
        p_nl_interp=p_nl_interp,
    )


def build_cosmo_cache(
    fid: dict[str, float] = FIDUCIAL_COSMO,
    step_scale: float = 1.0,
) -> tuple[CambCosmoData, dict[str, tuple[CambCosmoData, CambCosmoData, float]], dict[str, np.ndarray]]:
    """Precompute fiducial and +/- perturbed CAMB cosmologies and derived gradients."""
    t0 = time.time()
    fid_c = compute_camb_cosmo(fid)
    pert: dict[str, tuple[CambCosmoData, CambCosmoData, float]] = {}
    derived_jac = {k: np.zeros(len(COSMO_PARAM_NAMES), dtype=float) for k in ("S8", "Omega_m", "sigma8")}

    for idx, pname in enumerate(COSMO_BOLTZ_NAMES):
        h_step = FD_STEPS_COSMO[pname] * step_scale
        p_plus = dict(fid)
        p_minus = dict(fid)
        p_plus[pname] += h_step
        p_minus[pname] -= h_step
        c_plus = compute_camb_cosmo(p_plus)
        c_minus = compute_camb_cosmo(p_minus)
        pert[pname] = (c_plus, c_minus, h_step)
        derived_jac["S8"][idx] = (c_plus.S8 - c_minus.S8) / (2.0 * h_step)
        derived_jac["Omega_m"][idx] = (c_plus.omega_m - c_minus.omega_m) / (2.0 * h_step)
        derived_jac["sigma8"][idx] = (c_plus.sigma8 - c_minus.sigma8) / (2.0 * h_step)

    print(
        f"CAMB cache built ({1 + 2 * len(COSMO_BOLTZ_NAMES)} runs) in {time.time() - t0:.2f}s "
        f"| fiducial S8={fid_c.S8:.5f}, Om={fid_c.omega_m:.5f}, sigma8={fid_c.sigma8:.5f}",
        flush=True,
    )
    return fid_c, pert, derived_jac


def _transform_nz(z: np.ndarray, nz: np.ndarray, dz_shift: float, stretch: float) -> np.ndarray:
    if dz_shift == 0.0 and stretch == 1.0:
        return nz
    mean_z = float(np.trapezoid(z * nz, z) / np.trapezoid(nz, z))
    z_eval = mean_z + (z - mean_z - dz_shift) / stretch
    out = np.interp(z_eval, z, nz, left=0.0, right=0.0)
    out = np.clip(out, 0.0, None)
    norm = float(np.trapezoid(out, z))
    return out / norm if norm > 0 else out


def _lensing_kernel(cosmo: CambCosmoData, nz: np.ndarray) -> np.ndarray:
    """Lensing convergence kernel W_kappa(z) in 1/Mpc using O(N) backward trapezoid."""
    z = cosmo.z
    chi = cosmo.chi
    dz = np.diff(z)
    # I1(z) = int_z^inf n(z') dz', I2(z) = int_z^inf n(z') / chi(z') dz'
    n_over_chi = nz / np.maximum(chi, 1e-6)
    seg1 = 0.5 * (nz[:-1] + nz[1:]) * dz
    seg2 = 0.5 * (n_over_chi[:-1] + n_over_chi[1:]) * dz
    I1 = np.concatenate([np.cumsum(seg1[::-1])[::-1], [0.0]])
    I2 = np.concatenate([np.cumsum(seg2[::-1])[::-1], [0.0]])
    g_z = I1 - chi * I2
    pref = 1.5 * cosmo.omega_m * (100.0 * cosmo.h / C_KM_S) ** 2
    return pref * (1.0 + z) * chi * g_z


def _ia_kernel(cosmo: CambCosmoData, nz: np.ndarray, a_ia: float, eta_ia: float) -> np.ndarray:
    """NLA intrinsic alignment kernel W_IA(z) in 1/Mpc."""
    f_ia = -a_ia * C1_RHO_CRIT * cosmo.omega_m / cosmo.growth_d * (
        (1.0 + cosmo.z) / (1.0 + IA_Z_PIVOT)
    ) ** eta_ia
    return f_ia * nz * cosmo.hz_over_c


def _eval_bandpowers_for_cosmo(
    cosmo: CambCosmoData,
    W_bp: np.ndarray,
    all_pairs: list[tuple[str, str]],
    sources: SourceSample | None,
    lenses: LensSample | None,
    nuis: dict[str, float],
) -> np.ndarray:
    """Compute bandpower C_b for all_pairs: shape (n_pairs, n_bands)."""
    z = cosmo.z
    dz = np.gradient(z)
    # Integration weight: dz * (dchi/dz) / chi^2 = dz * dchi_dz / chi^2
    w_limber = dz * cosmo.dchi_dz / np.maximum(cosmo.chi, 1e-6) ** 2  # (n_z,)

    kernels: dict[str, np.ndarray] = {}
    if lenses is not None:
        for i in range(len(lenses.n_gal)):
            nz_i = _transform_nz(z, lenses.nz[i], nuis[f"delta_z_G_{i}"], nuis[f"stretch_G_{i}"])
            w_g = nuis[f"bias_{i}"] * nz_i * cosmo.hz_over_c
            w_m = (5.0 * nuis[f"mag_slope_{i}"] - 2.0) * _lensing_kernel(cosmo, nz_i)
            kernels[f"G{i}"] = w_g + w_m

    if sources is not None:
        a_ia = nuis["A_IA"]
        eta_ia = nuis["eta_IA"]
        for i in range(len(sources.n_eff)):
            nz_i = _transform_nz(z, sources.nz[i], nuis[f"delta_z_L_{i}"], 1.0)
            w_k = _lensing_kernel(cosmo, nz_i)
            w_ia = _ia_kernel(cosmo, nz_i, a_ia, eta_ia)
            kernels[f"L{i}"] = (1.0 + nuis[f"m_{i}"]) * (w_k + w_ia)

    # Compute C_ell on ELL_NODES: (n_pairs, n_nodes)
    n_pairs = len(all_pairs)
    cl_nodes = np.empty((n_pairs, len(cosmo.ell_nodes)), dtype=float)
    # Weighted P_NL: (n_z, n_nodes)
    wp = w_limber[:, None] * cosmo.p_nl_ell
    for p_idx, (ta, tb) in enumerate(all_pairs):
        cl_nodes[p_idx] = (kernels[ta] * kernels[tb]) @ wp

    # Interpolate from ELL_NODES onto integer ell = 0..LMAX and apply W_bp
    ell_int = np.arange(LMAX + 1, dtype=float)
    cl_int = np.zeros((n_pairs, LMAX + 1), dtype=float)
    m_int = ell_int >= cosmo.ell_nodes[0]
    interp_fn = interp1d(
        np.log(cosmo.ell_nodes), cl_nodes, kind="cubic", axis=1, fill_value="extrapolate"
    )
    cl_int[:, m_int] = interp_fn(np.log(ell_int[m_int]))
    return cl_int @ W_bp.T


def _compute_ssc_camb(
    area_deg2: float,
    cosmo: CambCosmoData,
    sources: SourceSample | None,
    lenses: LensSample | None,
    row_meta: list[tuple[str, str, int]],
    l_eff: np.ndarray,
) -> np.ndarray:
    """Independent Takada & Hu (2013) Limber SSC using CAMB P_lin and P_nl."""
    n_data = len(row_meta)
    if n_data == 0 or area_deg2 <= 0:
        return np.zeros((n_data, n_data), dtype=float)

    omega_s = area_deg2 * (np.pi / 180.0) ** 2
    theta_s = np.sqrt(omega_s / np.pi)

    z_int = np.linspace(0.02, 2.5, 60)
    dz = np.gradient(z_int)
    chi = np.interp(z_int, cosmo.z, cosmo.chi)
    dchi_dz = np.interp(z_int, cosmo.z, cosmo.dchi_dz)

    # sigma_b^2(z) using true CAMB linear P(k, z)
    k_sb = np.geomspace(1e-4, 0.2, 200)
    lnk_sb = np.log(k_sb)
    sigma_b2 = np.zeros(len(z_int), dtype=float)
    for iz, zv in enumerate(z_int):
        p_lin_k = cosmo.p_lin_interp.P(float(zv), k_sb, grid=False)
        x = k_sb * chi[iz] * theta_s
        w_disk = np.where(x > 1e-5, 2.0 * j1(x) / np.where(x > 1e-5, x, 1.0), 1.0)
        sigma_b2[iz] = np.trapezoid(k_sb**2 * p_lin_k * w_disk**2 / (2.0 * np.pi), lnk_sb)

    # Radial kernels on z_int
    kernels: dict[str, np.ndarray] = {}
    bias_map: dict[str, float] = {}
    if lenses is not None:
        for i in range(len(lenses.n_gal)):
            nz_on = np.interp(z_int, cosmo.z, lenses.nz[i], left=0.0, right=0.0)
            kernels[f"G{i}"] = float(lenses.bias[i]) * nz_on / dchi_dz
            bias_map[f"G{i}"] = float(lenses.bias[i])
    if sources is not None:
        for i in range(len(sources.n_eff)):
            wk_full = _lensing_kernel(cosmo, sources.nz[i])
            kernels[f"L{i}"] = np.interp(z_int, cosmo.z, wk_full, left=0.0, right=0.0)

    # Precompute P_nl and R_1 = 47/21 - 1/3 d ln P / d ln k on (z_int, k_grid)
    k_tab = np.geomspace(1e-4, 30.0, 200)
    lnk_tab = np.log(k_tab)
    p_zint = np.zeros((len(z_int), len(k_tab)), dtype=float)
    r1_zint = np.zeros((len(z_int), len(k_tab)), dtype=float)
    for iz, zv in enumerate(z_int):
        pv = np.maximum(cosmo.p_nl_interp.P(float(zv), k_tab, grid=False), 1e-30)
        p_zint[iz] = pv
        r1_zint[iz] = (47.0 / 21.0) - (1.0 / 3.0) * np.gradient(np.log(pv), lnk_tab)

    resp = np.zeros((n_data, len(z_int)), dtype=float)
    for r_idx, (ta, tb, b_idx) in enumerate(row_meta):
        k_val = (l_eff[b_idx] + 0.5) / np.maximum(chi, 1.0)
        lnk_val = np.log(k_val)
        wa, wb = kernels[ta], kernels[tb]
        n_g_fac = sum(bias_map[t] for t in (ta, tb) if t[0] == "G")
        for iz in range(len(z_int)):
            if wa[iz] == 0.0 or wb[iz] == 0.0:
                continue
            pv = np.interp(lnk_val[iz], lnk_tab, p_zint[iz], left=0.0, right=0.0)
            r1v = np.interp(lnk_val[iz], lnk_tab, r1_zint[iz], left=2.0, right=2.0) - n_g_fac
            resp[r_idx, iz] = (wa[iz] * wb[iz] / chi[iz] ** 2) * r1v * pv

    w_z = dz * dchi_dz * sigma_b2
    cov_ssc = (resp * w_z[None, :]) @ resp.T
    return 0.5 * (cov_ssc + cov_ssc.T)


@dataclass
class RegionSpec:
    name: str
    area_deg2: float
    sources: SourceSample | None = None
    lenses: LensSample | None = None
    source_prefix: str = ""
    lens_prefix: str = ""
    ia_prefix: str = ""
    shear_ell_range: tuple[float, float] = (20.0, 2000.0)
    lens_ell_min: float = 20.0
    lens_k_max_gg: float = 0.20
    lens_k_max_gl: float = 0.15
    include_ssc: bool = True


@dataclass
class RegionFisher:
    name: str
    area_deg2: float
    param_names: list[str]
    param_priors: dict[str, float]
    n_data: int
    cl_fid: np.ndarray
    cov_g: np.ndarray
    cov_ssc: np.ndarray
    jacobian: np.ndarray
    fisher: np.ndarray
    fisher_g_only: np.ndarray
    pair_meta: list[tuple[str, str, int]]
    derived_fid: dict[str, float]
    derived_jac: dict[str, np.ndarray]


def compute_region_fisher_camb(
    spec: RegionSpec,
    W_bp: np.ndarray,
    l_eff: np.ndarray,
    n_modes_fullsky: np.ndarray,
    fid_c: CambCosmoData,
    pert_c: dict[str, tuple[CambCosmoData, CambCosmoData, float]],
    derived_jac: dict[str, np.ndarray],
) -> RegionFisher:
    n_bands = W_bp.shape[0]
    f_sky = spec.area_deg2 / FULL_SKY_DEG2

    local_fixed: dict[str, float] = dict(FIDUCIAL_COSMO)
    local_to_global: dict[str, str] = {p: p for p in COSMO_BOLTZ_NAMES}
    global_priors: dict[str, float] = {}

    ia_pre = f"{spec.ia_prefix}__" if spec.ia_prefix else ""
    local_to_global["A_IA"] = f"{ia_pre}A_IA"
    local_to_global["eta_IA"] = f"{ia_pre}eta_IA"
    if spec.ia_prefix:
        global_priors[f"{ia_pre}A_IA"] = COSMO_PRIOR_SIGMA["A_IA"]
        global_priors[f"{ia_pre}eta_IA"] = COSMO_PRIOR_SIGMA["eta_IA"]

    tracer_info: dict[str, dict] = {}
    n_lens = 0
    n_src = 0
    if spec.lenses is not None:
        L = spec.lenses
        n_lens = len(L.n_gal)
        chi_lens = np.interp(L.mean_z, fid_c.z, fid_c.chi)
        for i in range(n_lens):
            tname = f"G{i}"
            tracer_info[tname] = {
                "kind": "G",
                "mean_z": float(L.mean_z[i]),
                "chi": float(chi_lens[i]),
                "bias": float(L.bias[i]),
                "noise": 1.0 / (float(L.n_gal[i]) * ARCMIN2_PER_SR),
            }
            local_fixed[f"bias_{i}"] = float(L.bias[i])
            local_fixed[f"delta_z_G_{i}"] = 0.0
            local_fixed[f"stretch_G_{i}"] = 1.0
            local_fixed[f"mag_slope_{i}"] = float(L.s_mag[i])
            lp = f"{spec.lens_prefix}__" if spec.lens_prefix else ""
            for p, sig in (
                ("bias", (3.0 - 0.5) / np.sqrt(12.0)),
                ("delta_z_G", float(L.sigma_dz[i])),
                ("stretch_G", float(L.sigma_width[i])),
                ("mag_slope", float(L.sigma_s_mag[i])),
            ):
                local_to_global[f"{p}_{i}"] = f"{lp}{p}_{L.labels[i]}"
                global_priors[f"{lp}{p}_{L.labels[i]}"] = sig

    if spec.sources is not None:
        S = spec.sources
        n_src = len(S.n_eff)
        for i in range(n_src):
            tname = f"L{i}"
            tracer_info[tname] = {
                "kind": "L",
                "mean_z": float(S.mean_z[i]),
                "noise": float(S.sigma_e[i]) ** 2 / (float(S.n_eff[i]) * ARCMIN2_PER_SR),
            }
            local_fixed[f"delta_z_L_{i}"] = 0.0
            local_fixed[f"m_{i}"] = 0.0
            sp = f"{spec.source_prefix}__" if spec.source_prefix else ""
            local_to_global[f"delta_z_L_{i}"] = f"{sp}delta_z_L_{i}"
            local_to_global[f"m_{i}"] = f"{sp}m_{i}"
            global_priors[f"{sp}delta_z_L_{i}"] = float(S.sigma_dz[i])
            global_priors[f"{sp}m_{i}"] = float(S.sigma_m[i])

    all_tracers = [f"G{i}" for i in range(n_lens)] + [f"L{i}" for i in range(n_src)]
    all_pairs: list[tuple[str, str]] = [
        (all_tracers[a], all_tracers[b])
        for a in range(len(all_tracers))
        for b in range(a, len(all_tracers))
    ]

    h = fid_c.h
    active_rows: list[tuple[int, str, str, int]] = []
    for p_idx, (ta, tb) in enumerate(all_pairs):
        ka, kb = ta[0], tb[0]
        if ka == "G" and kb == "G":
            if ta != tb:
                continue
            lmax_cut = spec.lens_k_max_gg * h * tracer_info[ta]["chi"]
            for b in range(n_bands):
                if spec.lens_ell_min <= l_eff[b] <= lmax_cut:
                    active_rows.append((p_idx, ta, tb, b))
        elif ka == "G" and kb == "L":
            if tracer_info[ta]["mean_z"] >= tracer_info[tb]["mean_z"] - 0.05:
                continue
            lmax_cut = spec.lens_k_max_gl * h * tracer_info[ta]["chi"]
            for b in range(n_bands):
                if spec.lens_ell_min <= l_eff[b] <= lmax_cut:
                    active_rows.append((p_idx, ta, tb, b))
        elif ka == "L" and kb == "L":
            lo, hi = spec.shear_ell_range
            for b in range(n_bands):
                if lo <= l_eff[b] <= hi:
                    active_rows.append((p_idx, ta, tb, b))

    row_p = np.array([r[0] for r in active_rows], dtype=int)
    row_b = np.array([r[3] for r in active_rows], dtype=int)
    n_data = len(active_rows)

    bp_all_fid = _eval_bandpowers_for_cosmo(fid_c, W_bp, all_pairs, spec.sources, spec.lenses, local_fixed)
    cl_fid = bp_all_fid[row_p, row_b]

    varied_local: list[str] = list(COSMO_BOLTZ_NAMES)
    if n_src > 0:
        varied_local += ["A_IA", "eta_IA"]
    for i in range(n_lens):
        varied_local += [f"bias_{i}", f"delta_z_G_{i}", f"stretch_G_{i}", f"mag_slope_{i}"]
    for i in range(n_src):
        varied_local += [f"delta_z_L_{i}", f"m_{i}"]

    jac_active = np.zeros((n_data, len(varied_local)), dtype=float)
    for col, pname in enumerate(varied_local):
        if pname in pert_c:
            c_plus, c_minus, h_step = pert_c[pname]
            bp_p = _eval_bandpowers_for_cosmo(c_plus, W_bp, all_pairs, spec.sources, spec.lenses, local_fixed)
            bp_m = _eval_bandpowers_for_cosmo(c_minus, W_bp, all_pairs, spec.sources, spec.lenses, local_fixed)
            jac_active[:, col] = (bp_p[row_p, row_b] - bp_m[row_p, row_b]) / (2.0 * h_step)
        else:
            step = 0.003 if pname.startswith(("delta_z_", "stretch_")) else 0.01
            nu_p = dict(local_fixed)
            nu_m = dict(local_fixed)
            nu_p[pname] += step
            nu_m[pname] -= step
            bp_p = _eval_bandpowers_for_cosmo(fid_c, W_bp, all_pairs, spec.sources, spec.lenses, nu_p)
            bp_m = _eval_bandpowers_for_cosmo(fid_c, W_bp, all_pairs, spec.sources, spec.lenses, nu_m)
            jac_active[:, col] = (bp_p[row_p, row_b] - bp_m[row_p, row_b]) / (2.0 * step)

    # Gaussian covariance
    pair_lookup: dict[tuple[str, str], np.ndarray] = {}
    for p_idx, (ta, tb) in enumerate(all_pairs):
        c_ab = bp_all_fid[p_idx].copy()
        if ta == tb:
            c_ab = c_ab + tracer_info[ta]["noise"]
        elif ta[0] == tb[0] == "G" and spec.lenses is not None and spec.lenses.n_shared is not None:
            i, j = int(ta[1:]), int(tb[1:])
            L = spec.lenses
            c_ab = c_ab + L.n_shared[i, j] / (L.n_gal[i] * L.n_gal[j] * ARCMIN2_PER_SR)
        pair_lookup[(ta, tb)] = c_ab
        pair_lookup[(tb, ta)] = c_ab

    cov_g = np.zeros((n_data, n_data), dtype=float)
    rows_by_band: dict[int, list[int]] = {}
    for idx, (_, _, _, b) in enumerate(active_rows):
        rows_by_band.setdefault(b, []).append(idx)

    for b, r_indices in rows_by_band.items():
        n_m = f_sky * n_modes_fullsky[b]
        for i_loc in range(len(r_indices)):
            ri = r_indices[i_loc]
            _, ta, tb, _ = active_rows[ri]
            for j_loc in range(i_loc, len(r_indices)):
                rj = r_indices[j_loc]
                _, tc, td, _ = active_rows[rj]
                val = (
                    pair_lookup[(ta, tc)][b] * pair_lookup[(tb, td)][b]
                    + pair_lookup[(ta, td)][b] * pair_lookup[(tb, tc)][b]
                ) / n_m
                cov_g[ri, rj] = val
                cov_g[rj, ri] = val

    row_meta = [(r[1], r[2], r[3]) for r in active_rows]
    cov_ssc = (
        _compute_ssc_camb(spec.area_deg2, fid_c, spec.sources, spec.lenses, row_meta, l_eff)
        if spec.include_ssc
        else np.zeros_like(cov_g)
    )

    x_names: list[str] = []
    if n_lens and n_src:
        lp = f"{spec.lens_prefix}__" if spec.lens_prefix else ""
        x_cols = np.zeros((n_data, n_lens))
        for r_idx, (_, ta, tb, _) in enumerate(active_rows):
            if ta[0] == "G" and tb[0] == "L":
                x_cols[r_idx, int(ta[1:])] = cl_fid[r_idx]
        used = [i for i in range(n_lens) if np.any(x_cols[:, i])]
        x_names = [f"{lp}Xlens_{spec.lenses.labels[i]}" for i in used]
        jac_active = np.column_stack([jac_active, x_cols[:, used]])

    def _fisher_from_cov(cov):
        L_c = np.linalg.cholesky(cov)
        wJ = np.linalg.solve(L_c, jac_active)
        F = wJ.T @ wJ
        return 0.5 * (F + F.T)

    fisher_tot = _fisher_from_cov(cov_g + cov_ssc)
    fisher_g = _fisher_from_cov(cov_g)

    global_names = [local_to_global[k] for k in varied_local] + x_names
    return RegionFisher(
        name=spec.name,
        area_deg2=spec.area_deg2,
        param_names=global_names,
        param_priors=global_priors,
        n_data=n_data,
        cl_fid=cl_fid,
        cov_g=cov_g,
        cov_ssc=cov_ssc,
        jacobian=jac_active,
        fisher=fisher_tot,
        fisher_g_only=fisher_g,
        pair_meta=row_meta,
        derived_fid={"S8": fid_c.S8, "Omega_m": fid_c.omega_m, "sigma8": fid_c.sigma8},
        derived_jac=derived_jac,
    )


def combine_regions(
    regions: Sequence[RegionFisher],
    *,
    use_ssc: bool = True,
    fix_prefixes: Sequence[str] = (),
    fix_params: Sequence[str] = (),
    extra_priors: dict[str, float] | None = None,
    free_x: Sequence[str] = (),
) -> dict:
    all_params: list[str] = []
    seen = set()
    for p in COSMO_PARAM_NAMES:
        if any(p in r.param_names for r in regions):
            all_params.append(p)
            seen.add(p)
    for r in regions:
        for p in r.param_names:
            if p not in seen:
                all_params.append(p)
                seen.add(p)

    n_p = len(all_params)
    p_idx = {p: i for i, p in enumerate(all_params)}
    F_tot = np.zeros((n_p, n_p), dtype=float)
    priors: dict[str, float] = {}

    for p in COSMO_PARAM_NAMES:
        if p in p_idx:
            priors[p] = COSMO_PRIOR_SIGMA[p]
    for r in regions:
        for k, v in r.param_priors.items():
            priors[k] = v
        idx = [p_idx[p] for p in r.param_names]
        F_mat = r.fisher if use_ssc else r.fisher_g_only
        F_tot[np.ix_(idx, idx)] += F_mat

    if extra_priors:
        priors.update(extra_priors)

    for p, sig in priors.items():
        if p in p_idx and sig is not None and np.isfinite(sig) and sig > 0:
            i = p_idx[p]
            F_tot[i, i] += 1.0 / (sig**2)

    keep_mask = np.ones(n_p, dtype=bool)
    for i, p in enumerate(all_params):
        if p in fix_params or ("__Xlens_" in p and not p.split("__Xlens_")[1].startswith(tuple(free_x))):
            keep_mask[i] = False
        else:
            for pre in fix_prefixes:
                if pre in p:
                    keep_mask[i] = False
                    break

    kept_params = [p for p, k in zip(all_params, keep_mask) if k]
    F_sub = F_tot[np.ix_(keep_mask, keep_mask)]
    cov_p = np.linalg.inv(F_sub)
    cov_p = 0.5 * (cov_p + cov_p.T)
    kept_idx = {p: i for i, p in enumerate(kept_params)}

    ref = regions[0]
    grads: dict[str, np.ndarray] = {}
    for dname in ("S8", "Omega_m", "sigma8"):
        g_sub = np.zeros(len(kept_params), dtype=float)
        for c_idx, cname in enumerate(COSMO_PARAM_NAMES):
            if cname in kept_idx:
                g_sub[kept_idx[cname]] = ref.derived_jac[dname][c_idx]
        grads[dname] = g_sub

    G = np.vstack([grads["S8"], grads["Omega_m"], grads["sigma8"]])
    cov_der = G @ cov_p @ G.T
    sig_s8 = float(np.sqrt(cov_der[0, 0]))
    sig_om = float(np.sqrt(cov_der[1, 1]))
    sig_sig8 = float(np.sqrt(cov_der[2, 2]))
    cov_s8_om = cov_der[:2, :2]
    fom_s8_om = float(1.0 / np.sqrt(np.linalg.det(cov_s8_om)))

    return {
        "n_data": int(sum(r.n_data for r in regions)),
        "n_params_free": len(kept_params),
        "S8_fid": ref.derived_fid["S8"],
        "Omega_m_fid": ref.derived_fid["Omega_m"],
        "sigma8_fid": ref.derived_fid["sigma8"],
        "sigma_S8": sig_s8,
        "sigma_Omega_m": sig_om,
        "sigma_sigma8": sig_sig8,
        "corr_S8_Omega_m": float(cov_s8_om[0, 1] / (sig_s8 * sig_om)),
        "FoM_S8_Omega_m": fom_s8_om,
        "param_sigmas": {p: float(np.sqrt(cov_p[i, i])) for i, p in enumerate(kept_params)},
        "kept_params": kept_params,
        "cov_params": cov_p,
        "F_sub": F_sub,
    }


def run_all_crosschecks() -> dict:
    S = load_all_local(match_unions_mean_z=True)
    OV = S["overlaps"]
    BP = make_bandpowers()
    fid_c, pert_c, djac = build_cosmo_cache()

    AREA = {
        "u_in": OV["unions_x_lsx"]["area_deg2"],
        "u_out": OV["unions_only_no_lsx"]["area_deg2"],
        "des": OV["des_y6_x_lsx"]["area_deg2"],
        "dn": OV["decade_ngc_full"]["area_deg2"],
        "ds": OV["decade_sgc_full"]["area_deg2"],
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
    M6 = ("M1", "M2", "M3", "M4", "M5", "M6")
    NOB2 = ("M1", "M3", "M4", "M5", "M6")
    OUTER = {"shear": "shear", "lsx": "shear", "ml": "ml", "ml6": "ml6", "lsx_mlhi": "mlhi", "lsx_ml6": "ml6"}

    def make_lenses(piece: str, opt: str):
        lsx, ml = S[PIECE[piece][1]], S[PIECE[piece][2]]
        sh = S["shared"][PIECE[piece][3]]
        return {
            "shear": lambda: None,
            "lsx": lambda: lsx,
            "ml": lambda: select_bins(ml, NOB2 if piece == "des" else M6),
            "ml6": lambda: select_bins(ml, M6),
            "mlhi": lambda: select_bins(ml, MHI),
            "lsx_mlhi": lambda: join_lenses(lsx, select_bins(ml, MHI), sh),
            "lsx_ml6": lambda: join_lenses(lsx, ml, sh),
        }[opt]()

    reg_cache: dict[tuple, RegionFisher] = {}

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
                *BP,
                fid_c,
                pert_c,
                djac,
            )
        return reg_cache[key]

    unions = lambda opt, **k: [region("u_in", opt, **k), region("u_out", OUTER[opt], **k)]
    des = lambda opt, **k: [region("des", opt, **k)]
    decade = lambda opt, indep=False, **k: [
        region(f"dn{'_ind' if indep else ''}", opt, **k),
        region(f"ds{'_ind' if indep else ''}", opt, **k),
    ]
    everything = lambda u, d, c, **k: unions(u, **k) + des(d, **k) + decade(c, indep=True, **k)

    orig = json.loads((JOINT_DIR / "results" / "lcdm_forecasts.json").read_text())

    cases = [
        ("bench_unions_lsx_first", unions("lsx", ell=(300.0, 1600.0)), orig["combos"]["bench_unions_lsx_first"], {}),
        ("unions_shear", unions("shear"), orig["combos"]["unions_shear"], {}),
        ("unions_lsx", unions("lsx"), orig["combos"]["unions_lsx"], {}),
        ("des_shear", des("shear"), orig["combos"]["des_shear"], {}),
        ("des_3x2", des("ml"), orig["combos"]["des_3x2"], {}),
        ("des_lsx", des("lsx_mlhi"), orig["combos"]["des_lsx"], {}),
        ("decade_shear", decade("shear"), orig["combos"]["decade_shear"], {}),
        ("decade_lsx", decade("lsx"), orig["combos"]["decade_lsx"], {}),
        ("all_shear", everything("shear", "shear", "shear"), orig["combos"]["all_shear"], {}),
        ("all_lsx", everything("lsx", "lsx", "lsx"), orig["lens_samples"]["all"]["lsx"]["X=1"], {}),
        ("full_3x2", everything("lsx", "lsx_mlhi", "lsx"), orig["combos"]["full_3x2"], {}),
        ("all_lsx_mlhi", everything("lsx_mlhi", "lsx_mlhi", "lsx_mlhi"), orig["lens_samples"]["all"]["lsx_mlhi"]["X=1"], {}),
        ("all_lsx_mlhi_Xfree", everything("lsx_mlhi", "lsx_mlhi", "lsx_mlhi"), orig["lens_samples"]["all"]["lsx_mlhi"]["X free on all lenses"], {"free_x": ("L", "M")}),
    ]

    print("\n=== INDEPENDENT CAMB (mead2020_feedback) vs ORIGINAL CLOE-JAX ===")
    print(f"{'Case':24s} | {'CLOE s(S8)':>10s} {'CAMB s(S8)':>10s} {'diff':>7s} | {'CLOE FoM':>8s} {'CAMB FoM':>8s} {'diff':>7s} | {'n_data':>6s}")
    print("-" * 102)
    results = {"cases": {}, "ablations": {}, "step_convergence": {}}
    for name, regs, ref, kw in cases:
        res = combine_regions(regs, **kw)
        ds8 = 100.0 * (res["sigma_S8"] - ref["sigma_S8"]) / ref["sigma_S8"]
        dfom = 100.0 * (res["FoM_S8_Omega_m"] - ref["FoM_S8_Omega_m"]) / ref["FoM_S8_Omega_m"]
        print(
            f"{name:24s} | {ref['sigma_S8']:10.5f} {res['sigma_S8']:10.5f} {ds8:+6.2f}% | "
            f"{ref['FoM_S8_Omega_m']:8.0f} {res['FoM_S8_Omega_m']:8.0f} {dfom:+6.2f}% | {res['n_data']:6d}"
        )
        results["cases"][name] = {
            "cloe_sigma_S8": ref["sigma_S8"],
            "camb_sigma_S8": round(res["sigma_S8"], 5),
            "diff_S8_pct": round(ds8, 2),
            "cloe_sigma_Om": ref["sigma_Omega_m"],
            "camb_sigma_Om": round(res["sigma_Omega_m"], 5),
            "diff_Om_pct": round(100.0 * (res["sigma_Omega_m"] - ref["sigma_Omega_m"]) / ref["sigma_Omega_m"], 2),
            "cloe_FoM": ref["FoM_S8_Omega_m"],
            "camb_FoM": round(res["FoM_S8_Omega_m"], 1),
            "diff_FoM_pct": round(dfom, 2),
            "n_data": res["n_data"],
            "n_params_free": res["n_params_free"],
        }

    # Ablation & reconciliation ladder on all_lsx_mlhi
    best_regs = everything("lsx_mlhi", "lsx_mlhi", "lsx_mlhi")
    base = combine_regions(best_regs)
    print("\n=== RECONCILIATION ABLATION LADDER (all_lsx_mlhi) ===")
    abl_specs = [
        ("baseline_ssc", dict(use_ssc=True)),
        ("gaussian_no_ssc", dict(use_ssc=False)),
        ("fix_baryons", dict(use_ssc=True, fix_params=["HMCode_logT_AGN"])),
        ("fix_baryons_no_ssc", dict(use_ssc=False, fix_params=["HMCode_logT_AGN"])),
        ("fix_all_sys_ssc", dict(use_ssc=True, fix_params=["HMCode_logT_AGN", "A_IA", "eta_IA"], fix_prefixes=["delta_z_L_", "__m_", "bias_", "delta_z_G_", "stretch_G_", "mag_slope_"])),
        ("fix_all_sys_no_ssc", dict(use_ssc=False, fix_params=["HMCode_logT_AGN", "A_IA", "eta_IA"], fix_prefixes=["delta_z_L_", "__m_", "bias_", "delta_z_G_", "stretch_G_", "mag_slope_"])),
        ("shear_lmax_1000", None),
        ("baryon_prior_wide_7to8p8", dict(use_ssc=True, extra_priors={"HMCode_logT_AGN": (8.8 - 7.0) / np.sqrt(12.0)})),
        ("baryon_prior_uninformative", dict(use_ssc=True, extra_priors={"HMCode_logT_AGN": 100.0})),
    ]
    for aname, akw in abl_specs:
        if aname == "shear_lmax_1000":
            r = combine_regions(everything("lsx_mlhi", "lsx_mlhi", "lsx_mlhi", ell=(20.0, 1000.0)))
        else:
            r = combine_regions(best_regs, **akw)
        ds8 = 100.0 * (r["sigma_S8"] - base["sigma_S8"]) / base["sigma_S8"]
        print(
            f"  {aname:28s}: s(S8)={r['sigma_S8']:.5f} ({ds8:+6.2f}%), "
            f"s(Om)={r['sigma_Omega_m']:.5f}, FoM={r['FoM_S8_Omega_m']:8.1f}"
        )
        results["ablations"][aname] = {
            "sigma_S8": round(r["sigma_S8"], 5),
            "diff_from_base_S8_pct": round(ds8, 2),
            "sigma_Omega_m": round(r["sigma_Omega_m"], 5),
            "FoM_S8_Omega_m": round(r["FoM_S8_Omega_m"], 1),
        }

    # Check step-size convergence (halving FD steps)
    print("\n=== FINITE-DIFFERENCE STEP CONVERGENCE CHECK (0.5x steps) ===")
    fid_c2, pert_c2, djac2 = build_cosmo_cache(step_scale=0.5)
    r_half = compute_region_fisher_camb(
        RegionSpec(
            name="des__lsx_mlhi_half",
            area_deg2=AREA["des"],
            sources=S["des_sources"],
            lenses=make_lenses("des", "lsx_mlhi"),
            source_prefix="des",
            lens_prefix="des_lens",
        ),
        *BP,
        fid_c2,
        pert_c2,
        djac2,
    )
    res_full_step = combine_regions(des("lsx_mlhi"))
    res_half_step = combine_regions([r_half])
    d_step_s8 = 100.0 * (res_half_step["sigma_S8"] - res_full_step["sigma_S8"]) / res_full_step["sigma_S8"]
    d_step_fom = 100.0 * (res_half_step["FoM_S8_Omega_m"] - res_full_step["FoM_S8_Omega_m"]) / res_full_step["FoM_S8_Omega_m"]
    print(f"  DES+LSx+MagLim: 1x step s(S8)={res_full_step['sigma_S8']:.5f}, 0.5x step s(S8)={res_half_step['sigma_S8']:.5f} ({d_step_s8:+.3f}%), FoM diff {d_step_fom:+.3f}%")
    results["step_convergence"] = {
        "des_lsx_1x_sigma_S8": round(res_full_step["sigma_S8"], 5),
        "des_lsx_0p5x_sigma_S8": round(res_half_step["sigma_S8"], 5),
        "diff_S8_pct": round(d_step_s8, 3),
        "diff_FoM_pct": round(d_step_fom, 3),
    }

    # Check UNIONS raw local n(z) vs stretched n(z)
    S_raw = load_all_local(match_unions_mean_z=False)
    r_u_raw = [
        compute_region_fisher_camb(
            RegionSpec("u_in_raw", AREA["u_in"], S_raw["unions"], S_raw["lsx"], "u", "u_lens"),
            *BP, fid_c, pert_c, djac,
        ),
        compute_region_fisher_camb(
            RegionSpec("u_out_raw", AREA["u_out"], S_raw["unions"], None, "u", "u_lens"),
            *BP, fid_c, pert_c, djac,
        ),
    ]
    res_u_raw = combine_regions(r_u_raw)
    res_u_adj = combine_regions(unions("lsx"))
    du_nz = 100.0 * (res_u_raw["sigma_S8"] - res_u_adj["sigma_S8"]) / res_u_adj["sigma_S8"]
    print(f"\n  UNIONS raw vs stretched n(z): raw s(S8)={res_u_raw['sigma_S8']:.5f}, adj s(S8)={res_u_adj['sigma_S8']:.5f} ({du_nz:+.2f}%)")
    results["unions_nz_sensitivity"] = {
        "raw_sigma_S8": round(res_u_raw["sigma_S8"], 5),
        "stretched_sigma_S8": round(res_u_adj["sigma_S8"], 5),
        "diff_pct": round(du_nz, 2),
    }

    out_path = Path(__file__).resolve().parent / "camb_crosscheck_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}")
    return results


if __name__ == "__main__":
    run_all_crosschecks()
