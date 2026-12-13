"""Configuration, survey specifications, and priors for UNIONS 3x2pt + Cluster (N + WL + w_cg) forecasts.

Grounded in:
- UNIONS v2.0.0 source bins & correlated dz covariance:
    unions_3x2pt/inputs/lens_lsx_v092/products/nz_sources.npz
    unions_3x2pt/inputs/nz_mean_errors.json
- LSx v0.92 + frostz DeepOpt lens bins (Wave 1 baseline: 6-bin hybrid 0.05 < z < 0.85,
    plus 5-bin LSx-only 0.05 < z < 0.55 comparison).
- Cluster scaling relation & WL radial range:
    capish/config/capish_flagship.ini (power-law richness-mass relation, Tinker08/10)
    Euclid DR1 KP4 cluster clustering (r_p > 5 Mpc scale cut, selection bias b_sel).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import numpy as np
from scipy.integrate import trapezoid

FULL_SKY_DEG2 = 41252.96124941928
ARCMIN2_PER_DEG2 = 3600.0
ARCMIN2_PER_SR = (180.0 * 60.0 / np.pi) ** 2
DEG2_PER_SR = (180.0 / np.pi) ** 2
C_KM_S = 299792.458

DEFAULT_UNIONS_INPUTS = Path("/Users/midna/Documents/work/unions_3x2pt/inputs")


@dataclass(frozen=True)
class FiducialCosmology:
    """UNIONS River-4 / Planck 2018 fiducial cosmology."""

    omega_m: float = 0.3153
    S_8: float = 0.8315235483585296
    h: float = 0.6736
    n_s: float = 0.9649
    omega_b: float = 0.0493
    w0: float = -1.0
    log10_T_AGN: float = 7.8

    @property
    def sigma8(self) -> float:
        return self.S_8 / np.sqrt(self.omega_m / 0.3)

    def as_dict(self) -> dict[str, float]:
        return {
            "omega_m": self.omega_m,
            "S_8": self.S_8,
            "h": self.h,
            "n_s": self.n_s,
            "omega_b": self.omega_b,
            "w0": self.w0,
            "log10_T_AGN": self.log10_T_AGN,
        }


@dataclass(frozen=True)
class ClusterScalingParams:
    """Richness-mass relation and optical selection / WL calibration parameters.

    Follows capish_flagship.ini power-law convention in natural log:
        <ln lambda | M, z> = ln_lambda0 + alpha_M * ln(M / M_piv) + gamma_z * ln((1+z)/(1+z_piv))
    where capish beta_lambda = 1.72 in log10(M) corresponds to alpha_M = 1.72 / ln(10) = 0.747.
    Total scatter in ln(lambda): sigma^2 = sigma_int^2 + 1 / exp(<ln lambda | M, z>).

    Optical selection / projection bias (Sunayama+2020, To+2021, Euclid KP4):
        b_c^obs(lambda, z) = b_sel0 * (lambda / lambda_piv)^alpha_sel * ((1+z)/(1+z_piv))^beta_sel * b_c^halo
        DeltaSigma^obs(R)  = A_WL * DeltaSigma_1h(R) + b_sel * DeltaSigma_2h(R)
    """

    ln_lambda0: float = 3.50       # lambda ~ 33.1 at M_piv = 3e14 M_sun
    alpha_M: float = 0.75          # M ~ lambda^1.33 (matches capish 1.72 / ln(10) = 0.747)
    gamma_z: float = 0.0           # redshift evolution of richness-mass
    sigma_int: float = 0.25        # intrinsic log-normal scatter in ln(lambda)
    b_sel0: float = 1.0            # large-scale optical selection / projection bias amplitude
    alpha_sel: float = 0.0         # richness slope of selection bias
    beta_sel: float = 0.0          # redshift evolution slope of selection bias
    dz_c: float = 0.0              # cluster photo-z shift nuisance
    A_WL: float = 1.0              # 1-halo cluster WL mass calibration / triaxiality / projection factor
    M_piv: float = 3.0e14          # M_sun (log10 M_piv = 14.48, matching capish 14.5)
    z_piv: float = 0.5
    lambda_piv: float = 35.0

    def as_dict(self) -> dict[str, float]:
        return {
            "ln_lambda0": self.ln_lambda0,
            "alpha_M": self.alpha_M,
            "gamma_z": self.gamma_z,
            "sigma_int": self.sigma_int,
            "b_sel0": self.b_sel0,
            "alpha_sel": self.alpha_sel,
            "beta_sel": self.beta_sel,
            "dz_c": self.dz_c,
            "A_WL": self.A_WL,
        }


@dataclass
class SourceBin:
    """One UNIONS v2.0.0 weak-lensing source tomographic bin."""

    name: str
    z: np.ndarray
    nz: np.ndarray
    n_eff: float          # arcmin^-2
    sigma_e: float        # per-component ellipticity dispersion
    m_prior_sigma: float
    dz_prior_sigma: float

    @property
    def n_sr(self) -> float:
        return self.n_eff * ARCMIN2_PER_SR

    @property
    def z_mean(self) -> float:
        return float(trapezoid(self.z * self.nz, self.z) / trapezoid(self.nz, self.z))


@dataclass
class LensBin:
    """One lens galaxy tomographic bin (LSx or frostz DeepOpt)."""

    name: str
    sample: str
    z_min: float
    z_max: float
    z: np.ndarray
    nz: np.ndarray
    n_arcmin2: float
    b1: float
    dz_prior_sigma: float = 0.008
    mag_slope: float = 0.4

    @property
    def n_sr(self) -> float:
        return self.n_arcmin2 * ARCMIN2_PER_SR

    @property
    def z_mean(self) -> float:
        return float(trapezoid(self.z * self.nz, self.z) / trapezoid(self.nz, self.z))


@dataclass(frozen=True)
class ClusterSurveySpec:
    """Specification of cluster catalogue, binning, and scale cuts."""

    name: str
    z_edges: tuple[float, ...]
    lambda_edges: tuple[float, ...]
    area_deg2: float = 4099.28437790503   # UNIONS x LSx/frostz overlap
    r_p_min_wcg_mpc: float = 5.0          # KP4 finder-exclusion scale cut (r_p > 5 Mpc)
    ell_min_wcg: int = 20
    R_wl_edges_mpc: tuple[float, ...] = (1.0, 1.4, 2.0, 2.8, 3.8, 5.0)  # capish 1-5 Mpc 1-halo WL
    wl_int_scatter_frac: float = 0.20     # per-cluster intrinsic triaxiality/concentration scatter
    cluster_z_scatter: float = 0.015      # sigma_z / (1+z) for cluster photo-z kernel

    @property
    def n_z(self) -> int:
        return len(self.z_edges) - 1

    @property
    def n_lam(self) -> int:
        return len(self.lambda_edges) - 1

    @property
    def area_sr(self) -> float:
        return self.area_deg2 / DEG2_PER_SR

    @property
    def f_sky(self) -> float:
        return self.area_deg2 / FULL_SKY_DEG2

    @property
    def R_wl_centers_mpc(self) -> np.ndarray:
        edges = np.asarray(self.R_wl_edges_mpc, dtype=float)
        return np.sqrt(edges[:-1] * edges[1:])


def _tophat_convolved_nz(z_grid: np.ndarray, z_min: float, z_max: float, sigma_z0: float) -> np.ndarray:
    """Smooth photo-z bin n(z) from convolving a top-hat [z_min, z_max] with Gaussian sigma_z0*(1+z)."""
    from scipy.special import erf

    z_mid = 0.5 * (z_min + z_max)
    sig = sigma_z0 * (1.0 + z_mid)
    # Underlying dN/dz ~ z^2 exp(-(z/z0)^1.5)
    dndz = (z_grid**2) * np.exp(-((z_grid / 0.35) ** 1.5))
    sel = 0.5 * (erf((z_max - z_grid) / (np.sqrt(2.0) * sig)) - erf((z_min - z_grid) / (np.sqrt(2.0) * sig)))
    nz = np.maximum(dndz * sel, 0.0)
    norm = trapezoid(nz, z_grid)
    return nz / norm if norm > 0 else nz


def load_unions_source_bins(inputs_dir: Path = DEFAULT_UNIONS_INPUTS) -> tuple[list[SourceBin], np.ndarray]:
    """Load UNIONS v2.0.0 4-bin source n(z) and correlated dz prior covariance."""
    meta = [
        ("S1", 0.2926, 0.11, 0.746761126, 0.287839170, 0.0031, 0.0100),
        ("S2", 0.4564, 0.13, 0.938432918, 0.285931952, 0.0028, 0.0061),
        ("S3", 0.6089, 0.15, 1.015497772, 0.287442581, 0.0026, 0.0106),
        ("S4", 0.9155, 0.22, 1.379770217, 0.273553166, 0.0024, 0.0118),
    ]
    nz_path = inputs_dir / "lens_lsx_v092" / "products" / "nz_sources.npz"
    err_path = inputs_dir / "nz_mean_errors.json"

    if err_path.exists():
        err_data = json.loads(err_path.read_text())
        dz_cov = np.asarray(err_data["cov"], dtype=float)
        dz_sig = np.asarray(err_data["sigma"], dtype=float)
    else:
        dz_sig = np.array([m[6] for m in meta], dtype=float)
        dz_cov = np.diag(dz_sig**2)

    bins: list[SourceBin] = []
    if nz_path.exists():
        d = np.load(nz_path)
        z_raw = np.asarray(d["z"], dtype=float)
        n_raw = np.asarray(d["n"], dtype=float)
        # Interpolate onto a clean fine grid z in [0, 3.0]
        z_grid = np.linspace(0.0, 3.0, 301)
        for i, (name, _zm, _zw, neff, sige, m_sig, _dzs) in enumerate(meta):
            nz = np.interp(z_grid, z_raw, n_raw[i], left=0.0, right=0.0)
            nz = np.maximum(nz, 0.0)
            nz /= trapezoid(nz, z_grid)
            bins.append(SourceBin(name, z_grid, nz, neff, sige, m_sig, float(dz_sig[i])))
    else:
        z_grid = np.linspace(0.0, 3.0, 301)
        for i, (name, zm, zw, neff, sige, m_sig, _dzs) in enumerate(meta):
            nz = np.exp(-0.5 * ((z_grid - zm) / zw) ** 2) * (z_grid > 0.01)
            nz /= trapezoid(nz, z_grid)
            bins.append(SourceBin(name, z_grid, nz, neff, sige, m_sig, float(dz_sig[i])))
    return bins, dz_cov


def load_lens_bins(
    config_name: str = "lsx_frostz_6bin",
    inputs_dir: Path = DEFAULT_UNIONS_INPUTS,
) -> list[LensBin]:
    """Load UNIONS lens galaxy bins.

    Supported configurations:
    - 'lsx_frostz_6bin': Wave 1 recommended baseline (3 LSx bins 0.05-0.45 + 3 frostz DeepOpt bins 0.45-0.85)
    - 'lsx_5bin':        Real LSx v0.92 5-bin sample (0.05-0.55)
    """
    z_grid = np.linspace(0.005, 1.5, 300)

    if config_name == "lsx_5bin":
        lsx_meta = [
            ("L1", 0.05, 0.15, 0.0808, 1.053, 0.012, "nz_lens_L1.npz"),
            ("L2", 0.15, 0.25, 0.1549, 1.187, 0.012, "nz_lens_L2.npz"),
            ("L3", 0.25, 0.35, 0.1584, 1.367, 0.012, "nz_lens_L3.npz"),
            ("L4", 0.35, 0.45, 0.1213, 1.351, 0.012, "nz_lens_L4.npz"),
            ("L5", 0.45, 0.55, 0.0622, 1.532, 0.012, "nz_lens_L5.npz"),
        ]
        bins: list[LensBin] = []
        prod_dir = inputs_dir / "lens_lsx_v092" / "products"
        for name, zlo, zhi, n_arc, b1, sig, fname in lsx_meta:
            fpath = prod_dir / fname
            if fpath.exists():
                d = np.load(fpath)
                zf = np.asarray(d["z_fine"], dtype=float)
                nf = np.maximum(np.asarray(d["n_photoz_fit_fine"], dtype=float), 0.0)
                nz = np.interp(z_grid, zf, nf, left=0.0, right=0.0)
                nz /= trapezoid(nz, z_grid)
            else:
                nz = _tophat_convolved_nz(z_grid, zlo, zhi, sig)
            bins.append(LensBin(name, "lsx", zlo, zhi, z_grid, nz, n_arc, b1))
        return bins

    if config_name == "lsx_frostz_6bin":
        # 3 LSx bins (0.05-0.45) + 3 frostz DeepOpt bins (0.45-0.85), dz = 0.133
        specs = [
            ("L1_lsx", "lsx", 0.05, 0.183, 0.125, 1.10, 0.012),
            ("L2_lsx", "lsx", 0.183, 0.317, 0.205, 1.28, 0.012),
            ("L3_lsx", "lsx", 0.317, 0.450, 0.185, 1.36, 0.012),
            ("L4_frostz", "frostz", 0.450, 0.583, 0.350, 1.55, 0.020),
            ("L5_frostz", "frostz", 0.583, 0.717, 0.320, 1.70, 0.022),
            ("L6_frostz", "frostz", 0.717, 0.850, 0.240, 1.85, 0.025),
        ]
        bins = []
        for name, sample, zlo, zhi, n_arc, b1, sig in specs:
            nz = _tophat_convolved_nz(z_grid, zlo, zhi, sig)
            bins.append(LensBin(name, sample, zlo, zhi, z_grid, nz, n_arc, b1))
        return bins

    raise ValueError(f"Unknown lens config: {config_name}")


def default_cluster_surveys() -> dict[str, ClusterSurveySpec]:
    """Standard UNIONS-overlap cluster catalogue configurations."""
    return {
        "amico_unions": ClusterSurveySpec(
            name="AMICO (UNIONS x LSx/frostz, lambda>=20, z=0.2-0.85)",
            z_edges=(0.20, 0.35, 0.50, 0.65, 0.85),
            lambda_edges=(20.0, 30.0, 45.0, 70.0, 200.0),
            area_deg2=4099.28437790503,
            r_p_min_wcg_mpc=5.0,
            R_wl_edges_mpc=(1.0, 1.4, 2.0, 2.8, 3.8, 5.0),
        ),
        "amico_lowlam": ClusterSurveySpec(
            name="AMICO extended (lambda>=10, z=0.2-0.85)",
            z_edges=(0.20, 0.35, 0.50, 0.65, 0.85),
            lambda_edges=(10.0, 20.0, 30.0, 45.0, 70.0, 200.0),
            area_deg2=4099.28437790503,
            r_p_min_wcg_mpc=5.0,
            R_wl_edges_mpc=(1.0, 1.4, 2.0, 2.8, 3.8, 5.0),
        ),
        "redmapper_unions": ClusterSurveySpec(
            name="redMaPPer (UNIONS x LSx/frostz, lambda>=20, z=0.2-0.65)",
            z_edges=(0.20, 0.35, 0.50, 0.65),
            lambda_edges=(20.0, 30.0, 45.0, 70.0, 200.0),
            area_deg2=4099.28437790503,
            r_p_min_wcg_mpc=5.0,
            R_wl_edges_mpc=(1.0, 1.4, 2.0, 2.8, 3.8, 5.0),
        ),
    }
