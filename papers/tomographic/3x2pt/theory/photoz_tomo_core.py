"""Core 3x2pt CCL Fisher, covariance, and photo-z nuisance engine for UNIONS.

Provides:
- Real UNIONS v2.0.0 4-bin source n(z) and correlated mean-z prior covariance.
- Candidate lens tomographic binning designs:
    * LSx v0.92 only (4, 5, 6, 8 bins; 0.05 < z < 0.55)
    * frostz DeepOpt only (4, 6, 8 bins; 0.20 < z < 0.85)
    * Hybrid LSx + frostz DeepOpt (4, 6, 8 bins; 0.05 < z < 0.85)
    * Hybrid LSx + high-z precise frostz (8 bins: 5 LSx + 3 high-z sigma_NMAD=0.01)
- Exact CCL 3x2pt angular power spectra (gg, g-kappa, kappa-kappa) with NLA IA,
  magnification bias, and scale cuts.
- Full multi-probe Gaussian Knox covariance (including all gg, g-kappa, kappa-kappa
  cross-probe covariance blocks and cross-bin clustering).
- Four lens photo-z nuisance parameterizations:
    A. Shift only (dz_i)
    B. Shift + stretch (dz_i, s_i)
    C. Shift + stretch + outlier-wing fraction (dz_i, s_i, f_out_i)
    D. Orthonormal n(z) PCA eigenmodes (K = 1, 2, 3 modes per bin)
- Exact Fisher forecast, Fisher bias formalism, residual delta-chi2, and
  nonlinear MAP verification.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyccl as ccl
from scipy.interpolate import interp1d
from scipy.special import erf
from scipy.stats import skewnorm
from scipy.stats import t as student_t

# ---------------------------------------------------------------------------
# Fiducial cosmology & UNIONS v2.0.0 survey parameters
# (matches sp_validation/papers/tomographic/3x2pt/blinded_validation/analysis_cosmology.json)
# ---------------------------------------------------------------------------

FIDUCIAL_COSMO = {
    "Omega_m": 0.3153,
    "S_8": 0.8315235483585296,
    "Omega_b": 0.0493,
    "h": 0.6736,
    "n_s": 0.9649,
    "A_IA": 0.5,
    "eta_IA": 0.0,
}

UNIONS_AREA_DEG2 = 4582.408065107405
LSX_OVERLAP_AREA_DEG2 = 4099.0
ARCMIN2_PER_SR = (180.0 / np.pi * 60.0) ** 2
DEG2_FULL_SKY = 41252.96125

SOURCE_BINS_META = [
    {"bin": 1, "n_eff": 0.746761126, "sigma_e": 0.287839170, "m_sigma": 0.0031},
    {"bin": 2, "n_eff": 0.938432918, "sigma_e": 0.285931952, "m_sigma": 0.0028},
    {"bin": 3, "n_eff": 1.015497772, "sigma_e": 0.287442581, "m_sigma": 0.0026},
    {"bin": 4, "n_eff": 1.379770217, "sigma_e": 0.273553166, "m_sigma": 0.0024},
]

# Common fine z-grid for smooth n(z) transforms (edge-safe at z=0)
Z_GRID = np.linspace(0.001, 3.0, 1500)


def _find_inputs_dir() -> Path | None:
    """Locate the lens_lsx_v092 / nz_mean_errors inputs directory."""
    candidates = [
        Path(__file__).resolve().parents[1] / "inputs",
    ]
    for p in candidates:
        if (p / "nz_mean_errors.json").exists():
            return p
    return None


def load_unions_sources() -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Return (z_grid, [n_s1..n_s4], cov_dz_source) on Z_GRID.

    Uses real UNIONS v2.0.0 nz_sources.npz and nz_mean_errors.json when available.
    """
    inp = _find_inputs_dir()
    if inp is not None and (inp / "lens_lsx_v092/products/nz_sources.npz").exists():
        d = np.load(inp / "lens_lsx_v092/products/nz_sources.npz")
        z_raw = d["z"]
        n_raw = d["n"]
        nz_list = []
        for i in range(n_raw.shape[0]):
            fn = interp1d(
                z_raw, n_raw[i], kind="linear", bounds_error=False, fill_value=0.0
            )
            ni = np.clip(fn(Z_GRID), 0.0, None)
            ni /= np.trapezoid(ni, Z_GRID)
            nz_list.append(ni)
    else:
        # Smooth fallback matching UNIONS v2.0.0 source means [0.293, 0.456, 0.609, 0.916]
        params = [(0.29, 0.14), (0.45, 0.16), (0.61, 0.18), (0.92, 0.26)]
        nz_list = []
        for mu, sig in params:
            ni = np.exp(-0.5 * ((Z_GRID - mu) / sig) ** 2) * (Z_GRID / mu) ** 0.5
            ni /= np.trapezoid(ni, Z_GRID)
            nz_list.append(ni)

    if inp is not None and (inp / "nz_mean_errors.json").exists():
        with open(inp / "nz_mean_errors.json") as f:
            cov_dz = np.array(json.load(f)["cov"], dtype=float)
    else:
        sig = np.array([0.010, 0.0061, 0.0106, 0.0118])
        cov_dz = np.diag(sig**2)

    return Z_GRID.copy(), nz_list, cov_dz


def load_real_lsx_lenses() -> tuple[
    list[np.ndarray], list[np.ndarray], list[float], list[float]
]:
    """Load real LSx v0.92 5-bin n(z) (fit and raw photo-z), densities, and biases."""
    inp = _find_inputs_dir()
    if inp is None or not (inp / "lens_lsx_v092/lens_bins.json").exists():
        raise FileNotFoundError("Real LSx v0.92 lens inputs not found locally.")

    with open(inp / "lens_lsx_v092/lens_bins.json") as f:
        lb = json.load(f)

    nz_fit_list, nz_raw_list, n_dens, biases = [], [], [], []
    for i in range(1, 6):
        b = lb["bins"][f"L{i}"]
        n_dens.append(float(b["weighted_density_arcmin2"]))
        biases.append(float(b["bias"]["wtheta_linear"][0]))
        d = np.load(inp / f"lens_lsx_v092/products/nz_lens_L{i}.npz")
        zf = d["z_fine"]
        for arr, target in [
            (d["n_photoz_fit_fine"], nz_fit_list),
            (d["n_photoz_fine"], nz_raw_list),
        ]:
            fn = interp1d(zf, arr, kind="linear", bounds_error=False, fill_value=0.0)
            ni = np.clip(fn(Z_GRID), 0.0, None)
            ni /= np.trapezoid(ni, Z_GRID)
            target.append(ni)
    return nz_fit_list, nz_raw_list, n_dens, biases


# ---------------------------------------------------------------------------
# Realistic synthetic lens sample & tomographic bin builders
# ---------------------------------------------------------------------------


def _lsx_dndz(z: np.ndarray) -> np.ndarray:
    """Empirical LSx v0.92 parent dN/dz (z0=0.165, beta=1.5), normalized on [0.05, 0.55]."""
    raw = z**2 * np.exp(-((z / 0.165) ** 1.5))
    return raw


def _deepopt_dndz(z: np.ndarray) -> np.ndarray:
    """Empirical frostz DeepOpt parent dN/dz (0.20 < z < 0.85, peaking ~0.50)."""
    raw = z**2 * np.exp(-((z / 0.34) ** 1.8))
    return raw


def _photoz_bin_nz(
    z: np.ndarray,
    dndz_parent: np.ndarray,
    z_lo: float,
    z_hi: float,
    sigma_z0: float,
    f_out: float = 0.0,
    out_sigma: float = 0.25,
) -> tuple[np.ndarray, float]:
    """Compute true n(z) of a photo-z selected bin [z_lo, z_hi] with Gaussian core + outlier wing.

    Returns (normalized n(z), relative fraction of parent sample in bin).
    """
    sig = sigma_z0 * (1.0 + z)
    p_core = 0.5 * (
        erf((z_hi - z) / (np.sqrt(2.0) * sig)) - erf((z_lo - z) / (np.sqrt(2.0) * sig))
    )
    if f_out > 0.0:
        p_out = 0.5 * (
            erf((z_hi - z) / (np.sqrt(2.0) * out_sigma))
            - erf((z_lo - z) / (np.sqrt(2.0) * out_sigma))
        )
        p_sel = (1.0 - f_out) * p_core + f_out * p_out
    else:
        p_sel = p_core
    unnorm = np.clip(dndz_parent * p_sel, 0.0, None)
    norm = np.trapezoid(unnorm, z)
    if norm <= 0:
        raise ValueError(f"Empty bin [{z_lo}, {z_hi}]")
    return unnorm / norm, float(norm)


def _linear_bias_of_z(z_mean: float) -> float:
    """Smooth empirical linear bias calibrated to LSx (1.05..1.53) and DeepOpt (~1.2..1.9)."""
    return float(0.95 + 1.15 * z_mean)


@dataclass
class LensDesign:
    """Specification of a candidate lens tomographic binning design."""

    name: str
    sample_type: str
    n_bins: int
    edges: list[float]
    nz_list: list[np.ndarray]
    n_arcmin2: list[float]
    biases: list[float]
    alpha_mag: list[float]
    area_deg2: float
    sigma_z0: list[float]
    f_out: list[float]

    @property
    def z_means(self) -> list[float]:
        return [float(np.trapezoid(Z_GRID * n, Z_GRID)) for n in self.nz_list]

    @property
    def z_stds(self) -> list[float]:
        out = []
        for n, zm in zip(self.nz_list, self.z_means):
            out.append(float(np.sqrt(np.trapezoid((Z_GRID - zm) ** 2 * n, Z_GRID))))
        return out


def build_lsx_design(n_bins: int, use_real_5bin: bool = False) -> LensDesign:
    """Build LSx-only lens design over 0.05 < z < 0.55 (total n_bar = 0.5776 arcmin^-2)."""
    if use_real_5bin and n_bins == 5:
        nz_fit, _, n_dens, biases = load_real_lsx_lenses()
        return LensDesign(
            name="LSx-5bin-real",
            sample_type="LSx-only",
            n_bins=5,
            edges=[0.05, 0.15, 0.25, 0.35, 0.45, 0.55],
            nz_list=nz_fit,
            n_arcmin2=n_dens,
            biases=biases,
            alpha_mag=[0.4] * 5,
            area_deg2=LSX_OVERLAP_AREA_DEG2,
            sigma_z0=[0.012] * 5,
            f_out=[0.01] * 5,
        )

    edges = list(np.linspace(0.05, 0.55, n_bins + 1))
    parent = _lsx_dndz(Z_GRID)
    # Normalize parent integral over [0.05, 0.55] to total LSx density 0.5776 arcmin^-2
    mask_tot = (Z_GRID >= 0.05) & (Z_GRID <= 0.55)
    parent = parent / np.trapezoid(parent[mask_tot], Z_GRID[mask_tot]) * 0.5776

    nz_list, n_dens, biases = [], [], []
    for i in range(n_bins):
        ni, frac_n = _photoz_bin_nz(
            Z_GRID, parent, edges[i], edges[i + 1], sigma_z0=0.012, f_out=0.01
        )
        zm = float(np.trapezoid(Z_GRID * ni, Z_GRID))
        nz_list.append(ni)
        n_dens.append(frac_n)
        biases.append(_linear_bias_of_z(zm))

    return LensDesign(
        name=f"LSx-{n_bins}bin",
        sample_type="LSx-only",
        n_bins=n_bins,
        edges=edges,
        nz_list=nz_list,
        n_arcmin2=n_dens,
        biases=biases,
        alpha_mag=[0.4] * n_bins,
        area_deg2=LSX_OVERLAP_AREA_DEG2,
        sigma_z0=[0.012] * n_bins,
        f_out=[0.01] * n_bins,
    )


def build_deepopt_design(n_bins: int) -> LensDesign:
    """Build frostz DeepOpt lens design over 0.20 < z < 0.85 (total n_bar = 0.826 arcmin^-2)."""
    edges = list(np.linspace(0.20, 0.85, n_bins + 1))
    parent = _deepopt_dndz(Z_GRID)
    mask_tot = (Z_GRID >= 0.20) & (Z_GRID <= 0.85)
    parent = parent / np.trapezoid(parent[mask_tot], Z_GRID[mask_tot]) * 0.826

    nz_list, n_dens, biases = [], [], []
    for i in range(n_bins):
        ni, frac_n = _photoz_bin_nz(
            Z_GRID, parent, edges[i], edges[i + 1], sigma_z0=0.0217, f_out=0.018
        )
        zm = float(np.trapezoid(Z_GRID * ni, Z_GRID))
        nz_list.append(ni)
        n_dens.append(frac_n)
        biases.append(_linear_bias_of_z(zm))

    return LensDesign(
        name=f"DeepOpt-{n_bins}bin",
        sample_type="frostz-DeepOpt",
        n_bins=n_bins,
        edges=edges,
        nz_list=nz_list,
        n_arcmin2=n_dens,
        biases=biases,
        alpha_mag=[0.6] * n_bins,
        area_deg2=UNIONS_AREA_DEG2,
        sigma_z0=[0.0217] * n_bins,
        f_out=[0.018] * n_bins,
    )


def build_hybrid_lsx_deepopt_design(n_bins: int) -> LensDesign:
    """Non-overlapping hybrid: LSx (0.05-0.45, sigma_z=0.012) + frostz DeepOpt (0.45-0.85, sigma_z=0.0217)."""
    if n_bins == 4:
        lsx_edges = [0.05, 0.25, 0.45]
        do_edges = [0.45, 0.65, 0.85]
    elif n_bins == 6:
        lsx_edges = [0.05, 0.1833, 0.3167, 0.45]
        do_edges = [0.45, 0.5833, 0.7167, 0.85]
    elif n_bins == 8:
        lsx_edges = [0.05, 0.15, 0.25, 0.35, 0.45]
        do_edges = [0.45, 0.55, 0.65, 0.75, 0.85]
    else:
        raise ValueError(f"Unsupported hybrid n_bins={n_bins}")

    p_lsx = _lsx_dndz(Z_GRID)
    m_lsx = (Z_GRID >= 0.05) & (Z_GRID <= 0.55)
    p_lsx = p_lsx / np.trapezoid(p_lsx[m_lsx], Z_GRID[m_lsx]) * 0.5776

    p_do = _deepopt_dndz(Z_GRID)
    m_do = (Z_GRID >= 0.20) & (Z_GRID <= 0.85)
    p_do = p_do / np.trapezoid(p_do[m_do], Z_GRID[m_do]) * 0.826

    nz_list, n_dens, biases, alphas, sigs, fouts = [], [], [], [], [], []
    for i in range(len(lsx_edges) - 1):
        ni, fn = _photoz_bin_nz(
            Z_GRID, p_lsx, lsx_edges[i], lsx_edges[i + 1], sigma_z0=0.012, f_out=0.01
        )
        zm = float(np.trapezoid(Z_GRID * ni, Z_GRID))
        nz_list.append(ni)
        n_dens.append(fn)
        biases.append(_linear_bias_of_z(zm))
        alphas.append(0.4)
        sigs.append(0.012)
        fouts.append(0.01)

    for i in range(len(do_edges) - 1):
        ni, fn = _photoz_bin_nz(
            Z_GRID, p_do, do_edges[i], do_edges[i + 1], sigma_z0=0.0217, f_out=0.018
        )
        zm = float(np.trapezoid(Z_GRID * ni, Z_GRID))
        nz_list.append(ni)
        n_dens.append(fn)
        biases.append(_linear_bias_of_z(zm))
        alphas.append(0.6)
        sigs.append(0.0217)
        fouts.append(0.018)

    return LensDesign(
        name=f"LSx+DeepOpt-{n_bins}bin",
        sample_type="LSx+DeepOpt",
        n_bins=n_bins,
        edges=lsx_edges + do_edges[1:],
        nz_list=nz_list,
        n_arcmin2=n_dens,
        biases=biases,
        alpha_mag=alphas,
        area_deg2=UNIONS_AREA_DEG2,
        sigma_z0=sigs,
        f_out=fouts,
    )


def build_hybrid_lsx_highz_precise_design() -> LensDesign:
    """8-bin hybrid: 5 LSx (0.05-0.55, sigma=0.012) + 3 high-z precise frostz (0.55-0.85, sigma=0.010)."""
    lsx_edges = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55]
    hi_edges = [0.55, 0.65, 0.75, 0.85]

    p_lsx = _lsx_dndz(Z_GRID)
    m_lsx = (Z_GRID >= 0.05) & (Z_GRID <= 0.55)
    p_lsx = p_lsx / np.trapezoid(p_lsx[m_lsx], Z_GRID[m_lsx]) * 0.5776

    # High-z precise frostz subset: ~0.35 arcmin^-2 in 0.55-0.85 with sigma_NMAD = 0.010, f_out = 0.5%
    p_hi = _deepopt_dndz(Z_GRID)
    m_hi = (Z_GRID >= 0.55) & (Z_GRID <= 0.85)
    p_hi = p_hi / np.trapezoid(p_hi[m_hi], Z_GRID[m_hi]) * 0.35

    nz_list, n_dens, biases, alphas, sigs, fouts = [], [], [], [], [], []
    for i in range(len(lsx_edges) - 1):
        ni, fn = _photoz_bin_nz(
            Z_GRID, p_lsx, lsx_edges[i], lsx_edges[i + 1], sigma_z0=0.012, f_out=0.01
        )
        zm = float(np.trapezoid(Z_GRID * ni, Z_GRID))
        nz_list.append(ni)
        n_dens.append(fn)
        biases.append(_linear_bias_of_z(zm))
        alphas.append(0.4)
        sigs.append(0.012)
        fouts.append(0.01)

    for i in range(len(hi_edges) - 1):
        ni, fn = _photoz_bin_nz(
            Z_GRID, p_hi, hi_edges[i], hi_edges[i + 1], sigma_z0=0.010, f_out=0.005
        )
        zm = float(np.trapezoid(Z_GRID * ni, Z_GRID))
        nz_list.append(ni)
        n_dens.append(fn)
        biases.append(_linear_bias_of_z(zm))
        alphas.append(0.7)
        sigs.append(0.010)
        fouts.append(0.005)

    return LensDesign(
        name="LSx5+HighZPrecise3-8bin",
        sample_type="LSx+HighZPrecise",
        n_bins=8,
        edges=lsx_edges + hi_edges[1:],
        nz_list=nz_list,
        n_arcmin2=n_dens,
        biases=biases,
        alpha_mag=alphas,
        area_deg2=UNIONS_AREA_DEG2,
        sigma_z0=sigs,
        f_out=fouts,
    )


# ---------------------------------------------------------------------------
# n(z) transformations & realistic non-Gaussian perturbations
# ---------------------------------------------------------------------------


def transform_nz(
    z: np.ndarray,
    nz_base: np.ndarray,
    dz: float = 0.0,
    stretch: float = 1.0,
    f_out: float = 0.0,
    pca_modes: np.ndarray | None = None,
    pca_coeffs: np.ndarray | None = None,
    out_sigma: float = 0.25,
) -> np.ndarray:
    """Apply shift, stretch around mean, outlier wing, and/or PCA modes to n(z)."""
    z_mean = float(np.trapezoid(z * nz_base, z))
    stretch = max(float(stretch), 0.2)
    z_eval = z_mean + (z - z_mean - dz) / stretch
    n_mod = np.interp(z_eval, z, nz_base, left=0.0, right=0.0)
    norm = np.trapezoid(n_mod, z)
    if norm > 0:
        n_mod = n_mod / norm

    if f_out != 0.0:
        # Broad outlier wing centered near z_mean (clipped at z >= 0)
        wing = np.exp(-0.5 * ((z - z_mean) / out_sigma) ** 2) * (
            1.0 - np.exp(-((z / 0.03) ** 2))
        )
        wing /= np.trapezoid(wing, z)
        n_mod = np.clip((1.0 - f_out) * n_mod + f_out * wing, 0.0, None)
        n_mod /= np.trapezoid(n_mod, z)

    if pca_modes is not None and pca_coeffs is not None and len(pca_coeffs) > 0:
        delta = np.tensordot(pca_coeffs, pca_modes[: len(pca_coeffs)], axes=(0, 0))
        n_mod = np.clip(n_mod + delta, 0.0, None)
        norm = np.trapezoid(n_mod, z)
        if norm > 0:
            n_mod = n_mod / norm

    return n_mod


def perturb_nz_skew(
    z: np.ndarray, nz_base: np.ndarray, alpha_skew: float = 0.6
) -> np.ndarray:
    """Create a realistically skewed version of nz_base preserving mean and std approximately."""
    zm = float(np.trapezoid(z * nz_base, z))
    zs = float(np.sqrt(np.trapezoid((z - zm) ** 2 * nz_base, z)))
    # Build skew-normal modulation around zm
    skew_pdf = skewnorm.pdf(z, a=alpha_skew * 4.0, loc=zm, scale=zs)
    # Shift back to match original mean closely while keeping skewness
    zm_s = float(np.trapezoid(z * skew_pdf, z) / np.trapezoid(skew_pdf, z))
    zs_s = float(
        np.sqrt(np.trapezoid((z - zm_s) ** 2 * skew_pdf, z) / np.trapezoid(skew_pdf, z))
    )
    z_eval = zm_s + (z - zm) * (zs_s / zs)
    n_out = np.interp(z_eval, z, skew_pdf, left=0.0, right=0.0)
    # Blend 50/50 with base to preserve bin support while injecting genuine asymmetry
    n_blend = 0.35 * nz_base + 0.65 * (n_out / np.trapezoid(n_out, z))
    return n_blend / np.trapezoid(n_blend, z)


def perturb_nz_heavy_tail(
    z: np.ndarray, nz_base: np.ndarray, df: float = 3.5
) -> np.ndarray:
    """Inject heavy Student-t kurtosis wings matching LSx L3/L5 excess kurtosis (~1.0-1.5)."""
    zm = float(np.trapezoid(z * nz_base, z))
    zs = float(np.sqrt(np.trapezoid((z - zm) ** 2 * nz_base, z)))
    scale = zs * np.sqrt((df - 2.0) / df)
    t_pdf = student_t.pdf(z, df=df, loc=zm, scale=scale) * (
        1.0 - np.exp(-((z / 0.025) ** 2))
    )
    t_pdf /= np.trapezoid(t_pdf, z)
    n_blend = 0.30 * nz_base + 0.70 * t_pdf
    return n_blend / np.trapezoid(n_blend, z)


def perturb_nz_outliers(
    z: np.ndarray,
    nz_base: np.ndarray,
    f_out: float = 0.03,
    dz_out: float = 0.30,
    sig_out: float = 0.12,
) -> np.ndarray:
    """Inject catastrophic bimodal/asymmetric photo-z outlier wing."""
    zm = float(np.trapezoid(z * nz_base, z))
    # Asymmetric high-z + low-z outlier islands (photo-z confusion at Balmer/Lyman breaks)
    w_hi = np.exp(-0.5 * ((z - (zm + dz_out)) / sig_out) ** 2)
    w_lo = np.exp(-0.5 * ((z - max(0.08, zm - 0.7 * dz_out)) / sig_out) ** 2)
    wing = (0.7 * w_hi + 0.3 * w_lo) * (1.0 - np.exp(-((z / 0.03) ** 2)))
    wing /= np.trapezoid(wing, z)
    n_out = (1.0 - f_out) * nz_base + f_out * wing
    return n_out / np.trapezoid(n_out, z)


def build_pca_modes_for_bin(
    z: np.ndarray,
    nz_base: np.ndarray,
    n_modes: int = 3,
    n_ensemble: int = 400,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract orthonormal PCA eigenmodes and singular-value priors from a realistic n(z) ensemble.

    Ensemble draws combine realistic shift (0.008), stretch (8%), skewness, kurtosis,
    and outlier-wing (0-4%) realizations so the leading eigenmodes capture true n(z)
    shape uncertainty.
    """
    rng = np.random.default_rng(seed)
    draws = np.zeros((n_ensemble, len(z)))
    for k in range(n_ensemble):
        dz = rng.normal(0.0, 0.008)
        st = np.clip(rng.normal(1.0, 0.08), 0.75, 1.30)
        fo = np.clip(rng.normal(0.0, 0.015), -0.01, 0.04)
        ni = transform_nz(z, nz_base, dz=dz, stretch=st, f_out=max(0.0, fo))
        # Randomly mix mild skew or heavy-tail perturbation
        u = rng.uniform()
        if u < 0.35:
            ni = 0.75 * ni + 0.25 * perturb_nz_skew(
                z, ni, alpha_skew=rng.uniform(-0.7, 0.7)
            )
        elif u < 0.65:
            ni = 0.75 * ni + 0.25 * perturb_nz_heavy_tail(
                z, ni, df=rng.uniform(3.0, 6.0)
            )
        ni /= np.trapezoid(ni, z)
        draws[k] = ni - nz_base

    # SVD of centered realizations (weighted by dz_grid^0.5 for L2 orthonormality)
    dz_g = z[1] - z[0]
    u_mat, s_vals, vt = np.linalg.svd(draws * np.sqrt(dz_g), full_matrices=False)
    modes = vt[:n_modes] / np.sqrt(dz_g)
    # 1-sigma prior amplitude of each PCA mode from ensemble variance
    mode_sigmas = s_vals[:n_modes] / np.sqrt(n_ensemble)
    return modes, mode_sigmas


# ---------------------------------------------------------------------------
# CCL 3x2pt Data Vector & Full Multi-Probe Knox Covariance
# ---------------------------------------------------------------------------


@dataclass
class ThreeXTwoConfig:
    """Configuration for a 3x2pt harmonic-space Fisher / bias calculation."""

    lens_design: LensDesign
    z_grid: np.ndarray
    source_nz: list[np.ndarray]
    source_dz_cov: np.ndarray
    ell_edges: np.ndarray = field(
        default_factory=lambda: np.geomspace(20.0, 1600.0, 21)
    )
    kmax_gg: float = 0.20  # h/Mpc (linear-bias baseline ~8 Mpc/h)
    kmax_gk: float = 0.15  # h/Mpc (linear-bias baseline ~6 Mpc/h)
    ell_min_lens: float = 20.0
    ell_min_shear: float = 30.0
    ell_max_shear: float = 1600.0
    include_cross_gg: bool = True  # Cross-bin w(theta) / C_ell^{g_i g_j} (i != j)
    include_ggl: bool = True
    include_shear: bool = True
    lens_dz_prior: float = 0.008
    lens_stretch_prior: float = 0.10
    lens_fout_prior: float = 0.03
    lens_alpha_prior: float = 0.20
    free_source_dz4: bool = False  # Test UNIONS hazard H5
    photoz_model: str = (
        "shift"  # "shift", "shift_stretch", "shift_stretch_out", "pca1", "pca2", "pca3"
    )


def make_ccl_cosmo(params: dict[str, float]) -> ccl.Cosmology:
    """Construct a CCL Cosmology from (Omega_m, S_8, Omega_b, h, n_s)."""
    om = float(params["Omega_m"])
    s8 = float(params["S_8"])
    ob = float(params["Omega_b"])
    h = float(params["h"])
    ns = float(params["n_s"])
    sigma8 = s8 / np.sqrt(om / 0.3)
    return ccl.Cosmology(
        Omega_c=om - ob,
        Omega_b=ob,
        h=h,
        n_s=ns,
        sigma8=sigma8,
        matter_power_spectrum="halofit",
        transfer_function="eisenstein_hu",
    )


class ThreeXTwoModel:
    """Fast harmonic-space 3x2pt theory + exact multi-probe Knox covariance."""

    def __init__(self, cfg: ThreeXTwoConfig):
        self.cfg = cfg
        self.n_l = cfg.lens_design.n_bins
        self.n_s = len(cfg.source_nz)
        self.ell_edges = cfg.ell_edges
        self.ell_eff = 0.5 * (self.ell_edges[:-1] + self.ell_edges[1:])
        self.dell = np.diff(self.ell_edges)
        self.n_ell = len(self.ell_eff)

        # Build fiducial cosmology to determine comoving distances & scale cuts
        self.fid_cosmo = make_ccl_cosmo(FIDUCIAL_COSMO)
        h = FIDUCIAL_COSMO["h"]
        self.z_l_means = cfg.lens_design.z_means
        self.z_s_means = [
            float(np.trapezoid(cfg.z_grid * n, cfg.z_grid)) for n in cfg.source_nz
        ]
        self.chi_l = [
            ccl.comoving_radial_distance(self.fid_cosmo, 1.0 / (1.0 + zm)) * h
            for zm in self.z_l_means
        ]  # Mpc/h

        # Precompute PCA modes if requested
        self.pca_modes: list[np.ndarray] = []
        self.pca_sigmas: list[np.ndarray] = []
        if cfg.photoz_model.startswith("pca"):
            n_m = int(cfg.photoz_model[-1])
            for i in range(self.n_l):
                modes, sigs = build_pca_modes_for_bin(
                    cfg.z_grid, cfg.lens_design.nz_list[i], n_modes=n_m, seed=100 + i
                )
                self.pca_modes.append(modes)
                self.pca_sigmas.append(sigs)

        # Define active (probe, i, j, ell_idx) data vector layout
        self.pairs: list[tuple[str, int, int]] = []
        self.ell_masks: list[np.ndarray] = []

        # 1. Galaxy clustering (gg)
        for i in range(self.n_l):
            j_end = self.n_l if cfg.include_cross_gg else i + 1
            for j in range(i, j_end):
                # For cross-bins, only keep pairs within |i-j| <= 2 where overlap or magnification exists
                if j > i + 2:
                    continue
                lmax_ij = cfg.kmax_gg * min(self.chi_l[i], self.chi_l[j])
                mask = (self.ell_eff >= cfg.ell_min_lens) & (self.ell_eff <= lmax_ij)
                if np.any(mask):
                    self.pairs.append(("gg", i, j))
                    self.ell_masks.append(mask)

        # 2. Galaxy-galaxy lensing (gk)
        if cfg.include_ggl:
            for i in range(self.n_l):
                for j in range(self.n_s):
                    # Keep pairs where source is behind or overlapping lens (z_s_mean > z_l_mean - 0.05)
                    if self.z_s_means[j] <= self.z_l_means[i] - 0.05:
                        continue
                    lmax_ij = cfg.kmax_gk * self.chi_l[i]
                    mask = (self.ell_eff >= cfg.ell_min_lens) & (
                        self.ell_eff <= lmax_ij
                    )
                    if np.any(mask):
                        self.pairs.append(("gk", i, j))
                        self.ell_masks.append(mask)

        # 3. Cosmic shear (kk)
        if cfg.include_shear:
            for i in range(self.n_s):
                for j in range(i, self.n_s):
                    mask = (self.ell_eff >= cfg.ell_min_shear) & (
                        self.ell_eff <= cfg.ell_max_shear
                    )
                    if np.any(mask):
                        self.pairs.append(("kk", i, j))
                        self.ell_masks.append(mask)

        self.n_data = sum(int(np.sum(m)) for m in self.ell_masks)

        # Build parameter list, fiducial dict, and Gaussian prior precision matrix
        self.param_names, self.fid_params, self.prior_prec = self._build_params()

        # Precompute fiducial tracers, spectra & full multi-probe Knox covariance
        self._fid_lens_tracers, self._fid_src_tracers = self._build_tracers(
            self.fid_cosmo, self.fid_params
        )
        self._fid_cl_dict = self._compute_all_cls(self.fid_params)
        self._fid_dv = self._pack_data_vector(self._fid_cl_dict)
        self.cov = self._build_knox_covariance(self._fid_cl_dict)
        self.inv_cov = np.linalg.inv(self.cov)

    def _build_params(self) -> tuple[list[str], dict[str, float], np.ndarray]:
        cfg = self.cfg
        names = ["Omega_m", "S_8", "Omega_b", "h", "n_s", "A_IA", "eta_IA"]
        fid = dict(FIDUCIAL_COSMO)

        # Lens linear biases (flat / very wide prior)
        for i in range(self.n_l):
            names.append(f"b_{i}")
            fid[f"b_{i}"] = cfg.lens_design.biases[i]

        # Lens magnification slopes
        for i in range(self.n_l):
            names.append(f"alpha_{i}")
            fid[f"alpha_{i}"] = cfg.lens_design.alpha_mag[i]

        # Lens photo-z nuisance parameters depending on photoz_model
        pm = cfg.photoz_model
        if pm in ("shift", "shift_stretch", "shift_stretch_out"):
            for i in range(self.n_l):
                names.append(f"dz_l_{i}")
                fid[f"dz_l_{i}"] = 0.0
        if pm in ("shift_stretch", "shift_stretch_out"):
            for i in range(self.n_l):
                names.append(f"s_l_{i}")
                fid[f"s_l_{i}"] = 1.0
        if pm == "shift_stretch_out":
            for i in range(self.n_l):
                names.append(f"fout_l_{i}")
                fid[f"fout_l_{i}"] = 0.0
        if pm.startswith("pca"):
            n_m = int(pm[-1])
            for i in range(self.n_l):
                for m in range(n_m):
                    names.append(f"pca_l_{i}_{m}")
                    fid[f"pca_l_{i}_{m}"] = 0.0

        # Source photo-z shifts (always marginalized) and shear calibration m_i
        for j in range(self.n_s):
            names.append(f"dz_s_{j}")
            fid[f"dz_s_{j}"] = 0.0
        for j in range(self.n_s):
            names.append(f"m_s_{j}")
            fid[f"m_s_{j}"] = 0.0

        # Build prior precision matrix
        n_p = len(names)
        prec = np.zeros((n_p, n_p))
        idx = {k: i for i, k in enumerate(names)}

        # Cosmology priors (matching unions_v2_lsx.yaml / Planck BBN + ns; Omega_m, S_8, h flat)
        prec[idx["Omega_b"], idx["Omega_b"]] = 1.0 / (0.0012**2)
        prec[idx["h"], idx["h"]] = 1.0 / (0.08**2)
        prec[idx["n_s"], idx["n_s"]] = 1.0 / (0.042**2)
        # Mild wide prior on IA to keep Fisher well-conditioned
        prec[idx["A_IA"], idx["A_IA"]] = 1.0 / (2.0**2)
        prec[idx["eta_IA"], idx["eta_IA"]] = 1.0 / (3.0**2)

        for i in range(self.n_l):
            prec[idx[f"alpha_{i}"], idx[f"alpha_{i}"]] = 1.0 / (cfg.lens_alpha_prior**2)
            if f"dz_l_{i}" in idx:
                prec[idx[f"dz_l_{i}"], idx[f"dz_l_{i}"]] = 1.0 / (cfg.lens_dz_prior**2)
            if f"s_l_{i}" in idx:
                prec[idx[f"s_l_{i}"], idx[f"s_l_{i}"]] = 1.0 / (
                    cfg.lens_stretch_prior**2
                )
            if f"fout_l_{i}" in idx:
                prec[idx[f"fout_l_{i}"], idx[f"fout_l_{i}"]] = 1.0 / (
                    cfg.lens_fout_prior**2
                )
            if pm.startswith("pca"):
                n_m = int(pm[-1])
                for m in range(n_m):
                    sig_m = float(self.pca_sigmas[i][m])
                    prec[idx[f"pca_l_{i}_{m}"], idx[f"pca_l_{i}_{m}"]] = 1.0 / (
                        sig_m**2
                    )

        # Correlated source dz_s prior from UNIONS v2.0.0 nz_mean_errors.json
        src_cov = cfg.source_dz_cov.copy()
        if cfg.free_source_dz4:
            # UNIONS hazard H5: uninformative prior on bin 4
            src_cov[3, :] = 0.0
            src_cov[:, 3] = 0.0
            src_cov[3, 3] = 0.15**2
        src_prec = np.linalg.inv(src_cov)
        s_idx = [idx[f"dz_s_{j}"] for j in range(self.n_s)]
        for a in range(self.n_s):
            for b in range(self.n_s):
                prec[s_idx[a], s_idx[b]] = src_prec[a, b]

        for j in range(self.n_s):
            prec[idx[f"m_s_{j}"], idx[f"m_s_{j}"]] = 1.0 / (
                SOURCE_BINS_META[j]["m_sigma"] ** 2
            )

        return names, fid, prec

    def _build_lens_tracer(
        self,
        cosmo: ccl.Cosmology,
        params: dict[str, float],
        i: int,
        override_nz: np.ndarray | None = None,
    ) -> ccl.NumberCountsTracer:
        z = self.cfg.z_grid
        pm = self.cfg.photoz_model
        if override_nz is not None:
            n_i = override_nz
        else:
            dz_i = params.get(f"dz_l_{i}", 0.0)
            s_i = params.get(f"s_l_{i}", 1.0)
            fo_i = params.get(f"fout_l_{i}", 0.0)
            if pm.startswith("pca"):
                n_m = int(pm[-1])
                coeffs = np.array([params[f"pca_l_{i}_{m}"] for m in range(n_m)])
                n_i = transform_nz(
                    z,
                    self.cfg.lens_design.nz_list[i],
                    pca_modes=self.pca_modes[i],
                    pca_coeffs=coeffs,
                )
            else:
                n_i = transform_nz(
                    z, self.cfg.lens_design.nz_list[i], dz=dz_i, stretch=s_i, f_out=fo_i
                )
        b_i = np.full_like(z, params[f"b_{i}"])
        s_mag = np.full_like(z, params[f"alpha_{i}"])
        return ccl.NumberCountsTracer(
            cosmo, has_rsd=False, dndz=(z, n_i), bias=(z, b_i), mag_bias=(z, s_mag)
        )

    def _build_src_tracer(
        self, cosmo: ccl.Cosmology, params: dict[str, float], j: int
    ) -> ccl.WeakLensingTracer:
        z = self.cfg.z_grid
        ia_z = params["A_IA"] * ((1.0 + z) / 1.62) ** params["eta_IA"]
        n_j = transform_nz(z, self.cfg.source_nz[j], dz=params[f"dz_s_{j}"])
        return ccl.WeakLensingTracer(cosmo, dndz=(z, n_j), ia_bias=(z, ia_z))

    def _build_tracers(
        self,
        cosmo: ccl.Cosmology,
        params: dict[str, float],
        override_lens_nz: list[np.ndarray] | None = None,
    ) -> tuple[list[ccl.NumberCountsTracer], list[ccl.WeakLensingTracer]]:
        lens_tr = [
            self._build_lens_tracer(
                cosmo,
                params,
                i,
                override_nz=None if override_lens_nz is None else override_lens_nz[i],
            )
            for i in range(self.n_l)
        ]
        src_tr = [self._build_src_tracer(cosmo, params, j) for j in range(self.n_s)]
        return lens_tr, src_tr

    def _compute_all_cls(
        self,
        params: dict[str, float],
        override_lens_nz: list[np.ndarray] | None = None,
    ) -> dict[tuple[str, int, str, int], np.ndarray]:
        """Compute all field-pair C_ell(ell_eff) needed for data vector and Knox covariance."""
        cosmo_same = all(
            params[k] == self.fid_params[k]
            for k in ("Omega_m", "S_8", "Omega_b", "h", "n_s")
        )
        cosmo = self.fid_cosmo if cosmo_same else make_ccl_cosmo(params)
        lens_tracers, src_tracers = self._build_tracers(
            cosmo, params, override_lens_nz=override_lens_nz
        )

        cl_dict: dict[tuple[str, int, str, int], np.ndarray] = {}
        for i in range(self.n_l):
            for j in range(i, self.n_l):
                cl = ccl.angular_cl(
                    cosmo, lens_tracers[i], lens_tracers[j], self.ell_eff
                )
                cl_dict[("g", i, "g", j)] = cl
                cl_dict[("g", j, "g", i)] = cl

        for i in range(self.n_l):
            for j in range(self.n_s):
                m_fac = 1.0 + params[f"m_s_{j}"]
                cl = m_fac * ccl.angular_cl(
                    cosmo, lens_tracers[i], src_tracers[j], self.ell_eff
                )
                cl_dict[("g", i, "k", j)] = cl
                cl_dict[("k", j, "g", i)] = cl

        for i in range(self.n_s):
            for j in range(i, self.n_s):
                m_fac = (1.0 + params[f"m_s_{i}"]) * (1.0 + params[f"m_s_{j}"])
                cl = m_fac * ccl.angular_cl(
                    cosmo, src_tracers[i], src_tracers[j], self.ell_eff
                )
                cl_dict[("k", i, "k", j)] = cl
                cl_dict[("k", j, "k", i)] = cl

        return cl_dict

    def _pack_data_vector(
        self, cl_dict: dict[tuple[str, int, str, int], np.ndarray]
    ) -> np.ndarray:
        blocks = []
        for (probe, i, j), mask in zip(self.pairs, self.ell_masks):
            f1, f2 = probe[0], probe[1]
            blocks.append(cl_dict[(f1, i, f2, j)][mask])
        return np.concatenate(blocks)

    def data_vector(
        self,
        params: dict[str, float],
        override_lens_nz: list[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Assemble the masked 3x2pt data vector (fast path for single-bin nuisance updates)."""
        cosmo_same = all(
            params[k] == self.fid_params[k]
            for k in ("Omega_m", "S_8", "Omega_b", "h", "n_s")
        )
        if cosmo_same and override_lens_nz is None:
            # Fast path: reuse fiducial cosmology and unperturbed tracers
            ia_changed = (params["A_IA"] != self.fid_params["A_IA"]) or (
                params["eta_IA"] != self.fid_params["eta_IA"]
            )
            lens_tr = list(self._fid_lens_tracers)
            src_tr = list(self._fid_src_tracers)
            changed_l = set()
            changed_s = set()

            for i in range(self.n_l):
                l_keys = [
                    k
                    for k in (
                        f"b_{i}",
                        f"alpha_{i}",
                        f"dz_l_{i}",
                        f"s_l_{i}",
                        f"fout_l_{i}",
                    )
                    if k in params
                ]
                if self.cfg.photoz_model.startswith("pca"):
                    n_m = int(self.cfg.photoz_model[-1])
                    l_keys += [f"pca_l_{i}_{m}" for m in range(n_m)]
                if any(params[k] != self.fid_params[k] for k in l_keys):
                    lens_tr[i] = self._build_lens_tracer(self.fid_cosmo, params, i)
                    changed_l.add(i)

            for j in range(self.n_s):
                if ia_changed or params[f"dz_s_{j}"] != self.fid_params[f"dz_s_{j}"]:
                    src_tr[j] = self._build_src_tracer(self.fid_cosmo, params, j)
                    changed_s.add(j)

            blocks = []
            for (probe, i, j), mask in zip(self.pairs, self.ell_masks):
                if probe == "gg":
                    if i in changed_l or j in changed_l:
                        cl = ccl.angular_cl(
                            self.fid_cosmo, lens_tr[i], lens_tr[j], self.ell_eff
                        )
                    else:
                        cl = self._fid_cl_dict[("g", i, "g", j)]
                elif probe == "gk":
                    m_fac = 1.0 + params[f"m_s_{j}"]
                    if i in changed_l or j in changed_s:
                        cl = m_fac * ccl.angular_cl(
                            self.fid_cosmo, lens_tr[i], src_tr[j], self.ell_eff
                        )
                    else:
                        cl = m_fac * self._fid_cl_dict[("g", i, "k", j)]
                else:  # kk
                    m_fac = (1.0 + params[f"m_s_{i}"]) * (1.0 + params[f"m_s_{j}"])
                    if i in changed_s or j in changed_s:
                        cl = m_fac * ccl.angular_cl(
                            self.fid_cosmo, src_tr[i], src_tr[j], self.ell_eff
                        )
                    else:
                        cl = m_fac * self._fid_cl_dict[("k", i, "k", j)]
                blocks.append(cl[mask])
            return np.concatenate(blocks)

        cl_dict = self._compute_all_cls(params, override_lens_nz=override_lens_nz)
        return self._pack_data_vector(cl_dict)

    def _build_knox_covariance(
        self, cl_dict: dict[tuple[str, int, str, int], np.ndarray]
    ) -> np.ndarray:
        """Full multi-probe Gaussian Knox covariance with all cross-probe blocks."""
        # Add shot noise and shape noise to auto-spectra
        cl_tot = {k: v.copy() for k, v in cl_dict.items()}
        for i in range(self.n_l):
            n_sr = self.cfg.lens_design.n_arcmin2[i] * ARCMIN2_PER_SR
            cl_tot[("g", i, "g", i)] = cl_tot[("g", i, "g", i)] + 1.0 / n_sr
        for j in range(self.n_s):
            n_sr = SOURCE_BINS_META[j]["n_eff"] * ARCMIN2_PER_SR
            sig_e = SOURCE_BINS_META[j]["sigma_e"]
            cl_tot[("k", j, "k", j)] = cl_tot[("k", j, "k", j)] + (sig_e**2) / n_sr

        f_sky_lens = self.cfg.lens_design.area_deg2 / DEG2_FULL_SKY
        f_sky_src = UNIONS_AREA_DEG2 / DEG2_FULL_SKY

        # Map each data vector element to (probe, i, j, ell_idx)
        meta = []
        for (probe, i, j), mask in zip(self.pairs, self.ell_masks):
            for l_idx in np.where(mask)[0]:
                meta.append((probe[0], i, probe[1], j, int(l_idx)))

        n_d = len(meta)
        cov = np.zeros((n_d, n_d))

        # Group indices by ell_idx (Gaussian Knox is block-diagonal in ell)
        by_ell: dict[int, list[int]] = {}
        for d_idx, item in enumerate(meta):
            by_ell.setdefault(item[4], []).append(d_idx)

        for l_idx, idxs in by_ell.items():
            ell = self.ell_eff[l_idx]
            dl = self.dell[l_idx]
            for a_pos, da in enumerate(idxs):
                fa1, ia1, fa2, ia2, _ = meta[da]
                f_a = f_sky_src if (fa1 == "k" and fa2 == "k") else f_sky_lens
                for db in idxs[a_pos:]:
                    fb1, ib1, fb2, ib2, _ = meta[db]
                    f_b = f_sky_src if (fb1 == "k" and fb2 == "k") else f_sky_lens
                    # Exact overlap scaling f_ov / (f_A * f_B) guarantees positive-definiteness
                    f_ov = min(f_a, f_b)
                    inv_n_modes = (f_ov / (f_a * f_b)) / ((2.0 * ell + 1.0) * dl)
                    c1 = (
                        cl_tot[(fa1, ia1, fb1, ib1)][l_idx]
                        * cl_tot[(fa2, ia2, fb2, ib2)][l_idx]
                    )
                    c2 = (
                        cl_tot[(fa1, ia1, fb2, ib2)][l_idx]
                        * cl_tot[(fa2, ia2, fb1, ib1)][l_idx]
                    )
                    val = (c1 + c2) * inv_n_modes
                    cov[da, db] = val
                    cov[db, da] = val

        return cov

    def compute_jacobian(self) -> np.ndarray:
        """Compute central finite-difference Jacobian d(data_vector)/d(theta)."""
        n_p = len(self.param_names)
        jac = np.zeros((self.n_data, n_p))

        for k, name in enumerate(self.param_names):
            if name in ("Omega_m", "S_8", "h", "n_s"):
                step = 0.004
            elif name == "Omega_b":
                step = 0.0005
            elif name in ("A_IA", "eta_IA"):
                step = 0.05
            elif name.startswith("b_") or name.startswith("alpha_"):
                step = 0.02
            elif name.startswith("dz_"):
                step = 0.002
            elif name.startswith("s_l_"):
                step = 0.01
            elif name.startswith("fout_l_"):
                step = 0.005
            elif name.startswith("pca_l_"):
                # Step proportional to 10% of mode prior sigma
                parts = name.split("_")
                bi, mi = int(parts[2]), int(parts[3])
                step = 0.1 * float(self.pca_sigmas[bi][mi])
            elif name.startswith("m_s_"):
                step = 0.002
            else:
                step = 0.005

            if name.startswith("fout_l_") and self.fid_params[name] == 0.0:
                # One-sided derivative at boundary f_out=0 avoids negative-density clipping
                p_plus = dict(self.fid_params)
                p_plus[name] += step
                d_plus = self.data_vector(p_plus)
                d_fid = self.data_vector(self.fid_params)
                jac[:, k] = (d_plus - d_fid) / step
            else:
                p_plus = dict(self.fid_params)
                p_minus = dict(self.fid_params)
                p_plus[name] += step
                p_minus[name] -= step
                d_plus = self.data_vector(p_plus)
                d_minus = self.data_vector(p_minus)
                jac[:, k] = (d_plus - d_minus) / (2.0 * step)

        return jac

    def fisher_summary(self, jac: np.ndarray | None = None) -> dict:
        """Compute Fisher matrix, covariance, marginal uncertainties, and (Omega_m, S_8) FoM."""
        if jac is None:
            jac = self.compute_jacobian()
        f_data = jac.T @ self.inv_cov @ jac
        f_tot = f_data + self.prior_prec
        cov_p = np.linalg.inv(f_tot)
        idx = {k: i for i, k in enumerate(self.param_names)}

        sig = {k: float(np.sqrt(cov_p[i, i])) for k, i in idx.items()}
        sub = cov_p[np.ix_([idx["Omega_m"], idx["S_8"]], [idx["Omega_m"], idx["S_8"]])]
        fom = float(1.0 / np.sqrt(np.linalg.det(sub)))
        corr_om_s8 = float(sub[0, 1] / np.sqrt(sub[0, 0] * sub[1, 1]))

        return {
            "jac": jac,
            "fisher_data": f_data,
            "fisher": f_tot,
            "cov": cov_p,
            "sigma": sig,
            "fom_om_s8": fom,
            "corr_om_s8": corr_om_s8,
        }

    def fisher_bias(self, d_true: np.ndarray, fisher_res: dict) -> dict:
        """Compute exact Fisher parameter bias and residual chi2 for a perturbed data vector."""
        d_fid = self.data_vector(self.fid_params)
        delta_d = d_true - d_fid
        jac = fisher_res["jac"]
        cov_p = fisher_res["cov"]

        chi2_raw = float(delta_d @ self.inv_cov @ delta_d)
        delta_theta = cov_p @ (jac.T @ self.inv_cov @ delta_d)
        # Residual data difference after best-fit linear shift
        res_d = delta_d - jac @ delta_theta
        chi2_min = float(
            res_d @ self.inv_cov @ res_d + delta_theta @ self.prior_prec @ delta_theta
        )

        idx = {k: i for i, k in enumerate(self.param_names)}
        biases = {k: float(delta_theta[i]) for k, i in idx.items()}
        sigmas = fisher_res["sigma"]
        bias_in_sigma = {k: biases[k] / sigmas[k] for k in self.param_names}

        return {
            "chi2_raw": chi2_raw,
            "chi2_min": chi2_min,
            "bias": biases,
            "bias_sigma": bias_in_sigma,
            "delta_S8_sigma": bias_in_sigma["S_8"],
            "delta_Om_sigma": bias_in_sigma["Omega_m"],
        }

    def nonlinear_map_check(
        self, d_true: np.ndarray, fisher_res: dict, max_iter: int = 8, tol: float = 1e-4
    ) -> dict:
        """Verify Fisher bias via exact nonlinear MAP optimization (damped Gauss-Newton)."""
        jac = fisher_res["jac"]
        cov_p = fisher_res["cov"]
        jt_icov = jac.T @ self.inv_cov
        fid_vec = np.array([self.fid_params[k] for k in self.param_names])

        def eval_obj(dx: np.ndarray) -> tuple[float, np.ndarray]:
            p_dict = {k: float(v) for k, v in zip(self.param_names, fid_vec + dx)}
            d_mod = self.data_vector(p_dict)
            r = d_true - d_mod
            chi2 = float(r @ self.inv_cov @ r + dx @ self.prior_prec @ dx)
            return chi2, r

        # Start at linear Fisher bias prediction
        d_fid = self._fid_dv
        dx = cov_p @ (jt_icov @ (d_true - d_fid))
        chi2, r = eval_obj(dx)
        n_eval = 1
        converged = False

        for _ in range(max_iter):
            # Quasi-Newton / Gauss-Newton step using Fisher curvature
            grad = jt_icov @ r - self.prior_prec @ dx
            step = cov_p @ grad
            if (
                float(
                    np.max(
                        np.abs(
                            step
                            / np.array(
                                [fisher_res["sigma"][k] for k in self.param_names]
                            )
                        )
                    )
                )
                < tol
            ):
                converged = True
                break
            # Backtracking line search to guarantee monotone decrease in exact nonlinear chi2
            alpha = 1.0
            improved = False
            for _ls in range(5):
                dx_try = dx + alpha * step
                chi2_try, r_try = eval_obj(dx_try)
                n_eval += 1
                if chi2_try < chi2:
                    dx, chi2, r = dx_try, chi2_try, r_try
                    improved = True
                    break
                alpha *= 0.5
            if not improved:
                converged = True
                break

        idx = {k: i for i, k in enumerate(self.param_names)}
        return {
            "success": converged,
            "chi2_min_map": float(chi2),
            "delta_S8_sigma_map": float(dx[idx["S_8"]] / fisher_res["sigma"]["S_8"]),
            "delta_Om_sigma_map": float(
                dx[idx["Omega_m"]] / fisher_res["sigma"]["Omega_m"]
            ),
            "nfev": int(n_eval),
        }
