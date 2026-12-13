"""Configuration, survey specifications, and priors for UNIONS 2D 3x2pt + 3D full-shape forecasts.

Grounded in:
- UNIONS v2.0.0 source bins: papers/tomographic/3x2pt/blinded_validation/analysis_cosmology.json
- LSx v0.92 lens bins:       papers/tomographic/3x2pt/inputs/lens_lsx_v092/lens_bins.json
- Scale cuts & priors:       papers/tomographic/3x2pt/config/unions_v2_lsx.yaml
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import trapezoid

FULL_SKY_DEG2 = 41252.96124941928
ARCMIN2_PER_DEG2 = 3600.0
ARCMIN2_PER_SR = (180.0 * 60.0 / np.pi) ** 2
C_KM_S = 299792.458


@dataclass(frozen=True)
class FiducialCosmology:
    """UNIONS River-4 / Planck 2018 fiducial cosmology."""

    omega_m: float = 0.3153
    S_8: float = 0.8315235483585296
    h: float = 0.6736
    n_s: float = 0.9649
    omega_b: float = 0.0493
    w0: float = -1.0
    wa: float = 0.0
    sum_mnu: float = 0.06  # eV
    log10_T_AGN: float = 7.8

    def as_dict(self) -> dict[str, float]:
        return {
            "omega_m": self.omega_m,
            "S_8": self.S_8,
            "h": self.h,
            "n_s": self.n_s,
            "omega_b": self.omega_b,
            "w0": self.w0,
            "wa": self.wa,
            "sum_mnu": self.sum_mnu,
            "log10_T_AGN": self.log10_T_AGN,
        }


@dataclass
class LensBin:
    """One lens galaxy redshift bin shared between 2D 3x2pt and 3D full-shape."""

    name: str
    sample: str  # "lsx" or "highz"
    z_min: float
    z_max: float
    n_arcmin2: float  # projected surface density [arcmin^-2]
    b1: float
    sigma_nmad: float  # sigma_z / (1 + z)
    f_out: float  # catastrophic outlier fraction
    area_deg2: float = 4099.28437790503
    mag_slope: float = 0.4  # magnification slope s = d log10 N / dm
    b2: float | None = None  # defaults to Lazeyras+2016 coevolution
    bs2: float | None = None  # defaults to -4/7 (b1 - 1)

    def __post_init__(self) -> None:
        if self.b2 is None:
            # Lazeyras et al. (2016) local-in-matter-density halo relation
            self.b2 = 0.412 - 2.143 * self.b1 + 0.929 * self.b1**2 + 0.008 * self.b1**3
        if self.bs2 is None:
            # Local Lagrangian coevolution
            self.bs2 = -(4.0 / 7.0) * (self.b1 - 1.0)

    @property
    def z_mid(self) -> float:
        return 0.5 * (self.z_min + self.z_max)

    @property
    def n_sr(self) -> float:
        return self.n_arcmin2 * ARCMIN2_PER_SR


@dataclass(frozen=True)
class SourceBin:
    """One UNIONS v2.0.0 weak-lensing source tomographic bin."""

    name: str
    z_mean: float
    z_width: float  # Gaussian-like spread for smooth analytic n(z)
    n_eff: float  # arcmin^-2
    sigma_e: float  # per-component ellipticity dispersion
    m_prior_sigma: float
    dz_prior_sigma: float

    @property
    def n_sr(self) -> float:
        return self.n_eff * ARCMIN2_PER_SR


def default_unions_source_bins() -> list[SourceBin]:
    """Exact UNIONS v2.0.0 4 tomographic source bins (analysis_cosmology.json)."""
    return [
        SourceBin(
            "S1",
            z_mean=0.2832,
            z_width=0.11,
            n_eff=0.746761126,
            sigma_e=0.287839170,
            m_prior_sigma=0.0031,
            dz_prior_sigma=0.015,
        ),
        SourceBin(
            "S2",
            z_mean=0.4508,
            z_width=0.13,
            n_eff=0.938432918,
            sigma_e=0.285931952,
            m_prior_sigma=0.0028,
            dz_prior_sigma=0.015,
        ),
        SourceBin(
            "S3",
            z_mean=0.6180,
            z_width=0.15,
            n_eff=1.015497772,
            sigma_e=0.287442581,
            m_prior_sigma=0.0026,
            dz_prior_sigma=0.015,
        ),
        SourceBin(
            "S4",
            z_mean=0.9228,
            z_width=0.22,
            n_eff=1.379770217,
            sigma_e=0.273553166,
            m_prior_sigma=0.0024,
            dz_prior_sigma=0.018,
        ),
    ]


def default_lsx_lens_bins() -> list[LensBin]:
    """Exact LSx v0.92 5 lens bins from inputs/lens_lsx_v092/lens_bins.json."""
    area = 4099.28437790503
    return [
        LensBin(
            "L1",
            "lsx",
            0.05,
            0.15,
            n_arcmin2=0.0808,
            b1=1.053,
            sigma_nmad=0.0059,
            f_out=0.0009,
            area_deg2=area,
        ),
        LensBin(
            "L2",
            "lsx",
            0.15,
            0.25,
            n_arcmin2=0.1549,
            b1=1.187,
            sigma_nmad=0.0049,
            f_out=0.0004,
            area_deg2=area,
        ),
        LensBin(
            "L3",
            "lsx",
            0.25,
            0.35,
            n_arcmin2=0.1584,
            b1=1.367,
            sigma_nmad=0.0054,
            f_out=0.0008,
            area_deg2=area,
        ),
        LensBin(
            "L4",
            "lsx",
            0.35,
            0.45,
            n_arcmin2=0.1213,
            b1=1.351,
            sigma_nmad=0.0060,
            f_out=0.0024,
            area_deg2=area,
        ),
        LensBin(
            "L5",
            "lsx",
            0.45,
            0.55,
            n_arcmin2=0.0622,
            b1=1.532,
            sigma_nmad=0.0073,
            f_out=0.0063,
            area_deg2=area,
        ),
    ]


def make_highz_frostz_bins(
    sigma_nmad: float = 0.010,
    f_out: float = 0.020,
    n_bar_h3mpc3: float = 1.0e-3,
    z_edges: tuple[float, ...] = (0.55, 0.75, 0.95, 1.15),
    area_deg2: float = 4099.28437790503,
    cosmo_bg: object | None = None,
) -> list[LensBin]:
    """Construct high-z frostz lens bins with target comoving density n_bar [h^3 Mpc^-3].

    Linear bias scales smoothly with redshift as b1(z) = 1.45 + 0.75 * (z - 0.55),
    matching typical red/luminous high-z photo-z galaxy selections (LRG/bright-ELG mix).
    """
    from .cosmology_backend import compute_shell_volume_h3mpc3

    bins: list[LensBin] = []
    for i in range(len(z_edges) - 1):
        z0, z1 = float(z_edges[i]), float(z_edges[i + 1])
        zm = 0.5 * (z0 + z1)
        vol_h3 = compute_shell_volume_h3mpc3(z0, z1, area_deg2, cosmo_bg=cosmo_bg)
        n_gal = n_bar_h3mpc3 * vol_h3
        n_arcmin2 = n_gal / (area_deg2 * ARCMIN2_PER_DEG2)
        b1 = 1.45 + 0.75 * (zm - 0.55)
        bins.append(
            LensBin(
                name=f"H{i + 1}",
                sample="highz",
                z_min=z0,
                z_max=z1,
                n_arcmin2=float(n_arcmin2),
                b1=float(b1),
                sigma_nmad=float(sigma_nmad),
                f_out=float(f_out),
                area_deg2=float(area_deg2),
                mag_slope=0.6,
            )
        )
    return bins


def build_source_nz(z_grid: np.ndarray, sb: SourceBin) -> np.ndarray:
    """Smooth realistic UNIONS source n(z) with exact mean redshift sb.z_mean."""
    # Skewed Gamma-like distribution calibrated to hit sb.z_mean and sb.z_width
    k_shape = max((sb.z_mean / sb.z_width) ** 2, 2.5)
    theta_scale = sb.z_mean / k_shape
    nz = (z_grid / theta_scale) ** (k_shape - 1.0) * np.exp(-z_grid / theta_scale)
    nz = np.where(z_grid > 0.01, nz, 0.0)
    norm = trapezoid(nz, z_grid)
    return nz / norm


def build_lens_nz(z_grid: np.ndarray, lb: LensBin) -> np.ndarray:
    """True redshift distribution n(z) of a photo-z selected top-hat bin [z_min, z_max]
    convolved with a core Gaussian of width sigma_nmad*(1+z) plus f_out broad outlier wing.
    """
    from scipy.special import erf

    sig_z = lb.sigma_nmad * (1.0 + lb.z_mid)
    # Top-hat [z_min, z_max] convolved with Gaussian N(0, sig_z^2)
    core = 0.5 * (
        erf((lb.z_max - z_grid) / (np.sqrt(2.0) * sig_z))
        - erf((lb.z_min - z_grid) / (np.sqrt(2.0) * sig_z))
    )
    core = np.clip(core, 0.0, None)
    core_norm = trapezoid(core, z_grid)
    if core_norm > 0:
        core /= core_norm

    # Broad outlier component spanning [0.05, 1.5]
    sig_out = 0.25
    out = np.exp(-0.5 * ((z_grid - lb.z_mid) / sig_out) ** 2)
    out = np.where((z_grid > 0.02) & (z_grid < 2.5), out, 0.0)
    out_norm = trapezoid(out, z_grid)
    if out_norm > 0:
        out /= out_norm

    nz = (1.0 - lb.f_out) * core + lb.f_out * out
    nz /= trapezoid(nz, z_grid)
    return nz


@dataclass
class ForecastConfig:
    """Full configuration for a joint 2D 3x2pt + 3D full-shape forecast."""

    cosmo: FiducialCosmology = field(default_factory=FiducialCosmology)
    shear_area_deg2: float = 4582.408065107405
    overlap_area_deg2: float = 4099.28437790503

    # 2D 3x2pt harmonic binning & scale cuts (matching unions_v2_lsx.yaml 'mid')
    ell_min_shear: float = 100.0
    ell_max_shear: float = 1600.0
    ell_min_lens: float = 20.0
    k_max_2d_gg: float = 0.20  # h/Mpc
    k_max_2d_gl: float = 0.15  # h/Mpc
    n_ell_bins: int = 20

    # 3D full-shape k-binning & scale cuts
    k_min_3d: float = 0.02  # h/Mpc
    k_max_3d_p02: float = 0.20  # h/Mpc for P0 and P2
    k_max_3d_p4: float = 0.15  # h/Mpc for P4
    n_k_bins_3d: int = 18

    # Fiducial IA parameters
    A_IA: float = 0.5
    eta_IA: float = 0.0
    z_pivot_IA: float = 0.62

    # Nuisance priors (1-sigma Gaussian widths)
    prior_omega_b: float = 0.0012  # BBN prior on Omega_b (or ombh2~0.00055)
    prior_n_s: float = 0.042  # weak Planck-broad prior matching unions_v2_lsx.yaml
    prior_h: float = 0.15  # flat-equivalent [0.4, 0.91]
    prior_log10_T_AGN: float = 0.35  # flat-equivalent [7.3, 8.5]
    prior_A_IA: float = 1.5
    prior_eta_IA: float = 2.5
    prior_b1: float = 1.5
    prior_b2: float = 1.5
    prior_bs2: float = 1.0
    prior_c0: float = 20.0  # (Mpc/h)^2 EFT counterterm
    prior_c2: float = 20.0
    prior_c4: float = 20.0
    prior_p_shot_frac: float = 0.30  # 30% of 1/n_bar residual stochasticity
    prior_dz_lens: float = 0.008  # clustering-z calibrated mean shift
    prior_mag_slope: float = 0.20
    prior_dln_sigma_z: float = 0.08  # 8% calibration uncertainty on photo-z scatter
    prior_df_out: float = 0.005  # 0.5% absolute uncertainty on outlier fraction
    # Weak physical priors on extended dark energy / neutrino parameters
    prior_w0: float = 1.0
    prior_wa: float = 2.0
    prior_sum_mnu: float = 0.5  # eV
