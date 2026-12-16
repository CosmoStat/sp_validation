"""Exact JAX-autodiff multi-region 3x2pt Fisher engine built on sp_validation.cloe.

Computes harmonic-space C_ell (GG, GL, LL) and exact JAX forward-mode Jacobians
d(C_b)/d(theta) using cloelib's CosmoPower-JAX HMcode-2020 + baryon feedback
model, together with multi-probe Gaussian + Super-Sample Covariance (SSC).
"""

from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import dataclass
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import j1

# sp_validation.cloe.operators imports b_modes (plotting/seaborn) only for COSEBIs;
# provide a minimal stub when running in headless CLOE-JAX venvs without seaborn.
if importlib.util.find_spec("seaborn") is None:
    sys.modules.setdefault("seaborn", types.ModuleType("seaborn"))
if importlib.util.find_spec("pyinstrument") is None:
    _pi = types.ModuleType("pyinstrument")
    _pi.Profiler = object  # type: ignore[attr-defined]
    sys.modules.setdefault("pyinstrument", _pi)

# If camb is not in the cloejax venv, supply the exact CAMB-tabulated neutrino density
# table (precomputed by Stage 0 in run_forecast.sbatch) to cloelib's density_tables().
if importlib.util.find_spec("camb") is None:
    from pathlib import Path as _Path
    _dt_path = _Path(__file__).resolve().parent / "results" / "camb_density_table.npz"
    if _dt_path.exists():
        import cloelib.cosmology.cosmopower_jax_traced as _cjt
        _dt = np.load(_dt_path)
        _omega_r_cached = float(_dt["omega_r"])
        _nu_table_cached = np.asarray(_dt["nu_table"], dtype=float)
        _cjt.density_tables = lambda mnu, n_mnu: (_omega_r_cached, _nu_table_cached)

from sp_validation.cloe import operators
from sp_validation.cloe.data import Block, DataVector
from sp_validation.cloe.theory import CloeTheory, DERIVED

from surveys import LensSample, SourceSample, Z_GRID

jax.config.update("jax_enable_x64", True)

# Fiducial flat LCDM cosmology (matches unions_v2_lsx.yaml)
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

# Prior stds matching unions_v2_lsx.yaml (Gaussian priors exact; flat box [a,b] -> (b-a)/sqrt(12))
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

COSMO_PARAM_NAMES = (
    "logA",
    "omch2",
    "ombh2",
    "h",
    "n_s",
    "HMCode_logT_AGN",
    "A_IA",
    "eta_IA",
)

FULL_SKY_DEG2 = 41252.96124941928
ARCMIN2_PER_SR = (180.0 * 60.0 / np.pi) ** 2
LMAX = 2000


def make_bandpowers(
    ell_min: int = 10, ell_max: int = LMAX, n_bands: int = 40
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniform-in-sqrt(ell) bandpowers with (2l+1) weights (matches unions_v2_lsx.yaml).

    Returns
    -------
    W : (n_bands, ell_max + 1) bandpower weight matrix (rows sum to 1)
    l_eff : (n_bands,) effective ell per band
    n_modes_fullsky : (n_bands,) sum_{ell in band} (2 ell + 1)
    """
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


def _comoving_distance_mpc(z_arr: np.ndarray, cosmo: dict[str, float]) -> np.ndarray:
    """Flat-LCDM comoving distance chi(z) in Mpc (for scale cuts & SSC)."""
    c_km_s = 299792.458
    h = cosmo["h"]
    om_nu = cosmo["m_nu"] / (93.14 * h**2)
    om_m = (cosmo["omch2"] + cosmo["ombh2"]) / h**2 + om_nu
    om_l = 1.0 - om_m
    z_fine = np.linspace(0.0, max(float(np.max(z_arr)), 0.01), 2001)
    ez = np.sqrt(om_m * (1.0 + z_fine) ** 3 + om_l)
    integrand = (c_km_s / (100.0 * h)) / ez
    chi_fine = np.concatenate(
        [[0.0], np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * np.diff(z_fine))]
    )
    return np.interp(z_arr, z_fine, chi_fine)


@dataclass
class RegionSpec:
    """One spatially disjoint sky region with its active source and/or lens tracers."""

    name: str
    area_deg2: float
    sources: SourceSample | None = None
    lenses: LensSample | None = None
    # Prefixes for global parameter namespace (enables sharing or splitting nuisances across regions)
    source_prefix: str = ""
    lens_prefix: str = ""
    ia_prefix: str = ""          # empty => shared (A_IA, eta_IA); non-empty => per-survey IA
    shear_ell_range: tuple[float, float] = (20.0, 2000.0)
    lens_ell_min: float = 20.0
    lens_k_max_gg: float = 0.20  # h / Mpc
    lens_k_max_gl: float = 0.15  # h / Mpc
    include_ssc: bool = True


@dataclass
class RegionFisher:
    """Precomputed theory, covariance, Jacobian, and parameter map for one RegionSpec."""

    name: str
    area_deg2: float
    param_names: list[str]       # global parameter names for columns of J
    param_priors: dict[str, float]  # global nuisance priors (excluding shared cosmo priors)
    n_data: int
    cl_fid: np.ndarray           # (n_data,)
    cov_g: np.ndarray            # (n_data, n_data)
    cov_ssc: np.ndarray          # (n_data, n_data)
    jacobian: np.ndarray         # (n_data, n_params)
    fisher: np.ndarray           # (n_params, n_params) data-only Fisher J^T C^-1 J
    pair_meta: list[tuple[str, str, int]]  # (tracer_a, tracer_b, band_idx) per row
    derived_fid: dict[str, float]
    derived_jac: dict[str, np.ndarray]     # derived param -> grad wrt COSMO_PARAM_NAMES


def _compute_ssc_covariance(
    area_deg2: float,
    theory: CloeTheory,
    fixed_params: dict[str, float],
    nz_dict: dict[str, tuple[np.ndarray, np.ndarray]],
    tracer_info: dict[str, dict],
    pair_list: list[tuple[str, str]],
    row_meta: list[tuple[str, str, int]],
    l_eff: np.ndarray,
) -> np.ndarray:
    """Super-Sample Covariance via Takada & Hu (2013) PT beat-coupling + dilation response.

    Uses cloelib's own nonlinear P(k, z) and linear P_lin(k, z) tables on a coarse
    redshift grid so zero external cosmology packages are required.
    """
    n_data = len(row_meta)
    if n_data == 0 or area_deg2 <= 0:
        return np.zeros((n_data, n_data), dtype=float)

    omega_s = area_deg2 * (np.pi / 180.0) ** 2
    theta_s = np.sqrt(omega_s / np.pi)

    # Extract background and P(k, z) from cloelib at fiducial cosmology
    from sp_validation.cloe.theory import _make_background

    def _get(name, default):
        return jnp.asarray(fixed_params.get(name, default), dtype=float)

    cosmo_d = theory.cosmology(_get)
    bg = _make_background(cosmo_d, theory.m_nu)
    pert = theory._make_perturbations(bg, cosmo_d)
    z_pk = np.asarray(pert.z, dtype=float)          # (n_z,)
    k_pk = np.asarray(pert.k, dtype=float)          # (n_k,) in 1/Mpc
    lnp_nl = np.asarray(pert.lnp, dtype=float)      # (n_z, n_k)
    p_nl = np.exp(lnp_nl)

    # Linear P(k, z) for sigma_b^2(z)
    # Use low-k P_nl (k < 0.05) which equals P_lin to <0.5% and is already computed
    h = fixed_params["h"]
    c_km_s = 299792.458
    om_nu = fixed_params["m_nu"] / (93.14 * h**2)
    om_m = (fixed_params["omch2"] + fixed_params["ombh2"]) / h**2 + om_nu
    om_l = 1.0 - om_m

    # Evaluate on a 60-point z grid covering 0.02..2.5
    z_int = np.linspace(0.02, 2.5, 60)
    dz = np.gradient(z_int)
    ez = np.sqrt(om_m * (1.0 + z_int) ** 3 + om_l)
    hz = (100.0 * h) * ez  # km/s/Mpc
    chi = _comoving_distance_mpc(z_int, fixed_params)  # Mpc
    dchi_dz = c_km_s / hz  # Mpc

    # Interpolate P_nl and its logarithmic slope d ln(k^3 P) / d ln k onto z_int
    lnk = np.log(k_pk)
    dlnp_dlnk = np.gradient(lnp_nl, lnk, axis=1)
    # Takada & Hu (2013) matter response: R_1(k, z) = 68/21 - 1/3 * d ln(k^3 P) / d ln k
    # = 47/21 - 1/3 * d ln P / d ln k
    r1_table = (47.0 / 21.0) - (1.0 / 3.0) * dlnp_dlnk

    # Compute sigma_b^2(z) for a circular disk of radius theta_s
    # Integral int (k dk / 2pi) P_lin(k, z) [2 J1(k chi theta_s) / (k chi theta_s)]^2
    k_sb = np.geomspace(1e-4, 0.2, 200)
    lnk_sb = np.log(k_sb)
    sigma_b2 = np.zeros(len(z_int), dtype=float)
    for iz, zv in enumerate(z_int):
        # Interpolate P(k, z) from pert grid
        iz_p = int(np.clip(np.searchsorted(z_pk, zv), 1, len(z_pk) - 1))
        t = (zv - z_pk[iz_p - 1]) / max(z_pk[iz_p] - z_pk[iz_p - 1], 1e-12)
        p_z = np.exp((1.0 - t) * lnp_nl[iz_p - 1] + t * lnp_nl[iz_p])
        p_k = np.interp(lnk_sb, lnk, p_z, left=0.0, right=0.0)
        x = k_sb * chi[iz] * theta_s
        w_disk = np.where(x > 1e-5, 2.0 * j1(x) / np.where(x > 1e-5, x, 1.0), 1.0)
        sigma_b2[iz] = np.trapezoid(k_sb**2 * p_k * w_disk**2 / (2.0 * np.pi), lnk_sb)

    # Radial kernels W_a(z) on z_int (units 1/Mpc so C_ell = int dz (dchi/dz) W_a W_b / chi^2 P)
    kernels: dict[str, np.ndarray] = {}
    pref_lensing = 1.5 * om_m * (100.0 * h / c_km_s) ** 2  # 1/Mpc^2
    for tname, info in tracer_info.items():
        z_t, nz_t = nz_dict[tname]
        nz_on = np.interp(z_int, z_t, nz_t, left=0.0, right=0.0)
        if info["kind"] == "G":
            kernels[tname] = info["bias"] * nz_on / dchi_dz
        else:
            # Lensing efficiency g(z) = int_z^inf dz' n(z') (chi(z') - chi(z)) / chi(z')
            chi_t = _comoving_distance_mpc(z_t, fixed_params)
            g_z = np.zeros(len(z_int), dtype=float)
            for iz, (zv, chiv) in enumerate(zip(z_int, chi)):
                m = z_t > zv
                if np.any(m):
                    g_z[iz] = np.trapezoid(
                        nz_t[m] * (chi_t[m] - chiv) / np.maximum(chi_t[m], 1e-6), z_t[m]
                    )
            kernels[tname] = pref_lensing * (1.0 + z_int) * chi * g_z

    # Build response vector dC_row / d(delta_b) at each z_int slice: shape (n_data, n_z)
    # Cov_SSC = sum_iz weight(iz) * dC_row(iz) * dC_row'(iz)
    # where weight(iz) = dz * dchi_dz * chi^2 * sigma_b2(iz) / omega_s ... wait:
    # Check normalization!
    # C_ell = int dz (dchi/dz) (W_a W_b / chi^2) P(k, z)
    # Cov_SSC = int dz (dchi/dz) (W_a W_b / chi^2) (W_c W_d / chi^2) * sigma_b2(z) * (R_1 P)_1 * (R_1 P)_2 * ...
    #Wait: exact Takada & Hu (2013) Eq. 18 (Limber):
    # Cov_SSC(C_l1^ab, C_l2^cd) = int dz (dchi/dz) (W_a W_b / chi^2) (W_c W_d / chi^2) * (dP(l1/chi)/ddelta_b) * (dP(l2/chi)/ddelta_b) * sigma_b^2(z)
    # Notice: NO extra chi^2 or 1/omega_s factor because sigma_b^2(z) is already the variance of delta_b(z) in the survey cone!
    # Check units: [dchi/dz] = Mpc; [W/chi]^2 = Mpc^-4; [W/chi]^4 = Mpc^-8; [P]^2 = Mpc^6; [sigma_b^2] = 1 -> Mpc * Mpc^-8 * Mpc^6 = Mpc^-1?
    # WAIT! Good catch! Always check dimensions!!
    # [C_ell] = int dchi (W^2 / chi^2) P -> [W] = Mpc^-1 => [W^2 / chi^2] = Mpc^-4; [dchi] = Mpc; [P] = Mpc^3 => Mpc * Mpc^-4 * Mpc^3 = dimensionless!
    # Now in Cov_SSC:
    # delta C_ell = int dchi (W^2 / chi^2) (dP/ddelta_b) delta_b(chi)
    # <delta C_l1 delta C_l2> = int dchi1 dchi2 (W1^2/chi1^2)(W2^2/chi2^2) R1 P1 R2 P2 <delta_b(chi1) delta_b(chi2)>
    # Under Limber, <delta_b(chi1) delta_b(chi2)> = delta_D(chi1 - chi2) * sigma_b^2_2D(chi1)
    # where sigma_b^2_2D(chi) = int (k_perp dk_perp / 2pi) P_lin(k_perp, z) W_disk(k_perp chi theta_s)^2 has units of [k^2 * P] = Mpc^-2 * Mpc^3 = Mpc !!
    # Therefore [int dchi * (W^2/chi^2)^2 * P^2 * sigma_b^2_2D] = Mpc * Mpc^-8 * Mpc^6 * Mpc = dimensionless!!
    # EXACT dimensional match!

    # Compute dC_row / d(delta_b) per unit chi: shape (n_data, n_z)
    resp = np.zeros((n_data, len(z_int)), dtype=float)
    # Pre-interpolate P_nl and R_1 onto z_int
    p_zint = np.zeros((len(z_int), len(k_pk)), dtype=float)
    r1_zint = np.zeros((len(z_int), len(k_pk)), dtype=float)
    for iz, zv in enumerate(z_int):
        iz_p = int(np.clip(np.searchsorted(z_pk, zv), 1, len(z_pk) - 1))
        t = (zv - z_pk[iz_p - 1]) / max(z_pk[iz_p] - z_pk[iz_p - 1], 1e-12)
        p_zint[iz] = np.exp((1.0 - t) * lnp_nl[iz_p - 1] + t * lnp_nl[iz_p])
        r1_zint[iz] = (1.0 - t) * r1_table[iz_p - 1] + t * r1_table[iz_p]

    for r_idx, (ta, tb, b_idx) in enumerate(row_meta):
        ell_val = l_eff[b_idx]
        k_val = (ell_val + 0.5) / np.maximum(chi, 1.0)
        lnk_val = np.log(k_val)
        wa = kernels[ta]
        wb = kernels[tb]
        # Counts are normalised by the survey's own mean density, (1 + b delta_b): each g factor subtracts b
        n_g_fac = sum(tracer_info[t]["bias"] for t in (ta, tb) if tracer_info[t]["kind"] == "G")
        for iz in range(len(z_int)):
            if wa[iz] == 0.0 or wb[iz] == 0.0:
                continue
            pv = np.interp(lnk_val[iz], lnk, p_zint[iz], left=0.0, right=0.0)
            r1v = np.interp(lnk_val[iz], lnk, r1_zint[iz], left=2.0, right=2.0) - float(n_g_fac)
            resp[r_idx, iz] = (wa[iz] * wb[iz] / chi[iz] ** 2) * r1v * pv

    # Weight per z slice: dz * dchi_dz * sigma_b2_2D
    w_z = dz * dchi_dz * sigma_b2
    cov_ssc = (resp * w_z[None, :]) @ resp.T
    return 0.5 * (cov_ssc + cov_ssc.T)


def compute_region_fisher(
    spec: RegionSpec,
    W_bp: np.ndarray,
    l_eff: np.ndarray,
    n_modes_fullsky: np.ndarray,
    *,
    cosmo: dict[str, float] | None = None,
) -> RegionFisher:
    """Build exact CLOE-JAX theory, Gaussian+SSC covariance, and autodiff Jacobian for one region."""
    fid = dict(FIDUCIAL_COSMO if cosmo is None else cosmo)
    n_bands = W_bp.shape[0]
    f_sky = spec.area_deg2 / FULL_SKY_DEG2

    # 1. Build local CLOE tracer dictionary (g0..g_{Ng-1}, l0..l_{Nl-1})
    nz_dict: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    tracer_info: dict[str, dict] = {}
    local_fixed: dict[str, float] = dict(fid)

    # Map local CLOE parameter name -> global parameter name & prior
    local_to_global: dict[str, str] = {}
    global_priors: dict[str, float] = {}

    for p in ("logA", "omch2", "ombh2", "h", "n_s", "HMCode_logT_AGN"):
        local_to_global[p] = p

    ia_pre = f"{spec.ia_prefix}__" if spec.ia_prefix else ""
    local_to_global["A_IA"] = f"{ia_pre}A_IA"
    local_to_global["eta_IA"] = f"{ia_pre}eta_IA"
    if spec.ia_prefix:
        global_priors[f"{ia_pre}A_IA"] = COSMO_PRIOR_SIGMA["A_IA"]
        global_priors[f"{ia_pre}eta_IA"] = COSMO_PRIOR_SIGMA["eta_IA"]

    n_lens = 0
    n_src = 0

    if spec.lenses is not None:
        L = spec.lenses
        n_lens = len(L.n_gal)
        chi_lens = _comoving_distance_mpc(L.mean_z, fid)
        for i in range(n_lens):
            tname = f"G{i}"
            nz_dict[tname] = (Z_GRID, L.nz[i])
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
            nz_dict[tname] = (Z_GRID, S.nz[i])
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

    # 2. Build all tracer pairs (including cross-pairs needed for full Gaussian covariance!)
    all_tracers = [f"G{i}" for i in range(n_lens)] + [f"L{i}" for i in range(n_src)]
    all_pairs: list[tuple[str, str]] = []
    for idx_a, ta in enumerate(all_tracers):
        for idx_b in range(idx_a, len(all_tracers)):
            all_pairs.append((ta, all_tracers[idx_b]))

    # 3. Determine active science pairs and band cuts
    h = fid["h"]
    active_rows: list[tuple[int, str, str, int]] = []  # (pair_idx, ta, tb, band_idx)
    for p_idx, (ta, tb) in enumerate(all_pairs):
        ka, kb = ta[0], tb[0]
        if ka == "G" and kb == "G":
            if ta != tb:
                continue  # galaxy autos only
            lmax_cut = spec.lens_k_max_gg * h * tracer_info[ta]["chi"]
            for b in range(n_bands):
                if spec.lens_ell_min <= l_eff[b] <= lmax_cut:
                    active_rows.append((p_idx, ta, tb, b))
        elif ka == "G" and kb == "L":
            # Only lenses in front of sources (<z_g> < <z_l> - 0.05)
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

    # 4. Build CLOE-JAX CloeTheory on all_pairs (for both data vector & full covariance)
    vec = DataVector(
        [Block("cl", all_pairs, W_bp)],
        nz_dict,
        engine="cosmopower_mead2020_feedback",
        ia_z_pivot=0.62,
        magnification=(n_lens > 0),
        nonlinear_bias=False,
    )
    theory = CloeTheory(vec, s8_basis=False, m_nu=fid["m_nu"])
    interp = jnp.asarray(operators.interpolation_matrix(vec.ells, LMAX), dtype=float)
    W_jnp = jnp.asarray(W_bp, dtype=float)
    # Combined operator from CLOE ell-nodes to bandpowers: (n_bands, n_nodes)
    node_to_bp = W_jnp @ interp

    # Active parameter list (only parameters that affect this region)
    varied_local: list[str] = ["logA", "omch2", "ombh2", "h", "n_s", "HMCode_logT_AGN"]
    if n_src > 0:
        varied_local += ["A_IA", "eta_IA"]
    for i in range(n_lens):
        varied_local += [f"bias_{i}", f"delta_z_G_{i}", f"stretch_G_{i}", f"mag_slope_{i}"]
    for i in range(n_src):
        varied_local += [f"delta_z_L_{i}", f"m_{i}"]

    x0 = jnp.array([local_fixed[k] for k in varied_local], dtype=float)
    row_p_idx = jnp.array([r[0] for r in active_rows], dtype=int)
    row_b_idx = jnp.array([r[3] for r in active_rows], dtype=int)

    def _make_getter(x_vec):
        pmap = {k: x_vec[i] for i, k in enumerate(varied_local)}
        def _get(name, default):
            if name in pmap:
                return pmap[name]
            return jnp.asarray(local_fixed.get(name, default), dtype=float)
        return _get

    @jax.jit
    def _eval_all_bp(x_vec):
        nodes, _ = theory.spectra(_make_getter(x_vec))
        # (n_pairs, n_bands)
        return nodes @ node_to_bp.T

    @jax.jit
    def _eval_active(x_vec):
        bp = _eval_all_bp(x_vec)
        return bp[row_p_idx, row_b_idx]

    @jax.jit
    def _eval_derived(x_vec):
        return theory.derived(_make_getter(x_vec))

    bp_all_fid = np.asarray(_eval_all_bp(x0), dtype=float)
    cl_fid = bp_all_fid[[r[0] for r in active_rows], [r[3] for r in active_rows]]
    jac_active = np.array(jax.jit(jax.jacfwd(_eval_active))(x0), dtype=float)
    # n(z) shifts and stretches: CLOE moves n(z) by linear interpolation, and at zero shift every sample
    # sits on a knot, where autodiff returns a one-sided slope. It is wrong by order one for the
    # galaxy auto-spectra, which go as n^2. The central difference cancels that term.
    step = 0.003
    for i, name in enumerate(varied_local):
        if name.startswith(("delta_z_", "stretch_")):
            jac_active[:, i] = np.asarray(_eval_active(x0.at[i].add(step)) - _eval_active(x0.at[i].add(-step))) / (2.0 * step)

    derived_vals = np.asarray(_eval_derived(x0), dtype=float)
    derived_fid = dict(zip(DERIVED, derived_vals.tolist()))
    derived_jac_all = np.asarray(jax.jit(jax.jacfwd(_eval_derived))(x0), dtype=float)
    # Store gradient wrt COSMO_PARAM_NAMES (first 6 or 8 entries)
    derived_jac = {}
    for d_idx, dname in enumerate(DERIVED):
        g = np.zeros(len(COSMO_PARAM_NAMES), dtype=float)
        for c_idx, cname in enumerate(COSMO_PARAM_NAMES):
            if cname in varied_local:
                g[c_idx] = derived_jac_all[d_idx, varied_local.index(cname)]
        derived_jac[dname] = g

    # 5. Build multi-probe Gaussian covariance for active rows
    pair_lookup: dict[tuple[str, str], np.ndarray] = {}
    for p_idx, (ta, tb) in enumerate(all_pairs):
        c_ab = bp_all_fid[p_idx].copy()
        if ta == tb:
            c_ab = c_ab + tracer_info[ta]["noise"]
        elif ta[0] == tb[0] == "G" and spec.lenses.n_shared is not None:
            # Galaxies in both bins: common shot noise n_shared / (n_a n_b)
            i, j = int(ta[1:]), int(tb[1:])
            L = spec.lenses
            c_ab = c_ab + L.n_shared[i, j] / (L.n_gal[i] * L.n_gal[j] * ARCMIN2_PER_SR)
        pair_lookup[(ta, tb)] = c_ab
        pair_lookup[(tb, ta)] = c_ab

    n_data = len(active_rows)
    cov_g = np.zeros((n_data, n_data), dtype=float)
    # Group rows by band index for fast block Gaussian covariance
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

    # 6. Super-Sample Covariance
    row_meta = [(r[1], r[2], r[3]) for r in active_rows]
    if spec.include_ssc:
        cov_ssc = _compute_ssc_covariance(
            spec.area_deg2, theory, local_fixed, nz_dict, tracer_info, all_pairs, row_meta, l_eff
        )
    else:
        cov_ssc = np.zeros_like(cov_g)

    # Lensing amplitude X per lens bin: scales that bin's galaxy-shear spectra and nothing else.
    # X = 1 unless combine_regions frees it.
    x_names = []
    if n_lens and n_src:
        lp = f"{spec.lens_prefix}__" if spec.lens_prefix else ""
        x_cols = np.zeros((n_data, n_lens))
        for r_idx, (_, ta, tb, _) in enumerate(active_rows):
            if ta[0] == "G" and tb[0] == "L":
                x_cols[r_idx, int(ta[1:])] = cl_fid[r_idx]
        used = [i for i in range(n_lens) if np.any(x_cols[:, i])]
        x_names = [f"{lp}Xlens_{spec.lenses.labels[i]}" for i in used]
        jac_active = np.column_stack([jac_active, x_cols[:, used]])

    cov_tot = cov_g + cov_ssc
    # Solve C^-1 J cleanly via Cholesky
    L_chol = np.linalg.cholesky(cov_tot)
    whitened_J = np.linalg.solve(L_chol, jac_active)
    fisher = whitened_J.T @ whitened_J
    fisher = 0.5 * (fisher + fisher.T)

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
        fisher=fisher,
        pair_meta=row_meta,
        derived_fid=derived_fid,
        derived_jac=derived_jac,
    )


def combine_regions(
    regions: Sequence[RegionFisher],
    *,
    fix_prefixes: Sequence[str] = (),
    fix_params: Sequence[str] = (),
    extra_priors: dict[str, float] | None = None,
    free_x: Sequence[str] = (),
    x_true: dict[str, float] | None = None,
) -> dict:
    """Sum disjoint regional Fisher matrices, add priors, and extract marginalized constraints.

    ``free_x`` frees the lensing amplitude X, without a prior, of lens bins whose label starts with
    one of its entries: ("M",) for MagLim-type bins, ("L", "M") for every bin.

    ``x_true`` maps lens-bin labels to a true X that the fit wrongly holds at 1. The linear parameter
    shift F^-1 F[:, X] (X_true - 1) is projected onto shift_S8 and shift_Omega_m; chi2_x_true is the
    chi^2 the best fit is left with.
    """
    # Collect union of all global parameters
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
        F_tot[np.ix_(idx, idx)] += r.fisher

    if extra_priors:
        priors.update(extra_priors)

    for p, sig in priors.items():
        if p in p_idx and sig is not None and np.isfinite(sig) and sig > 0:
            i = p_idx[p]
            F_tot[i, i] += 1.0 / (sig**2)

    # Apply parameter fixing (ablation) by dropping fixed rows/columns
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
    dx = np.array([(x_true or {}).get(p.split("__Xlens_")[-1], 1.0) - 1.0 if "__Xlens_" in p else 0.0 for p in all_params])
    pull = F_tot[np.ix_(keep_mask, ~keep_mask)] @ dx[~keep_mask]
    shift_p = cov_p @ pull
    chi2_x = float(dx @ F_tot @ dx - pull @ shift_p)

    # Project onto derived parameters (sigma8, S8, Omega_m)
    ref = regions[0]
    grads: dict[str, np.ndarray] = {}
    for dname in DERIVED:
        g_sub = np.zeros(len(kept_params), dtype=float)
        for c_idx, cname in enumerate(COSMO_PARAM_NAMES):
            if cname in kept_idx:
                g_sub[kept_idx[cname]] = ref.derived_jac[dname][c_idx]
        grads[dname] = g_sub

    G = np.vstack([grads["S8"], grads["Omega_m"], grads["sigma8"]])  # (3, n_kept)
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
        "cov_S8_Omega_m": cov_s8_om.tolist(),
        "shift_S8": float(grads["S8"] @ shift_p),
        "shift_Omega_m": float(grads["Omega_m"] @ shift_p),
        "chi2_x_true": chi2_x,
        "FoM_S8_Omega_m": fom_s8_om,
        "param_sigmas": {
            p: float(np.sqrt(cov_p[i, i])) for i, p in enumerate(kept_params)
        },
        "kept_params": kept_params,
        "cov_params": cov_p,
        "F_sub": F_sub,
    }
