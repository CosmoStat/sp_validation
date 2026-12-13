"""Survey specifications, tomographic n(z), footprints, and matched-galaxy noise
for the UNIONS x Euclid DR1 x SPHEREx LSx Northern-sky synergy forecast.

All local paths are resolved relative to the repository's `data/nz/` directory.
Survey parameters match UNIONS 3x2pt Theory Wave 1/2 and Euclid DR1 Photometric
Cosmology specifications (VMPZ R2 effective coverage, DR1 6-bin sources & lenses).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

ARCMIN2_PER_SR = (180.0 / math.pi * 60.0) ** 2
FULL_SKY_DEG2 = 41252.96124941928

DATA_NZ_DIR = Path(__file__).resolve().parents[1] / "data" / "nz"

# Fiducial cosmology matching UNIONS 3x2pt Wave 1/2 (flat LCDM / w0waCDM)
FID_COSMO: dict[str, float] = {
    "logA": 3.044,
    "omch2": 0.12057,
    "ombh2": 0.0219961,
    "h": 0.67,
    "n_s": 0.96,
    "m_nu": 0.06,
    "w0": -1.0,
    "wa": 0.0,
    "HMCode_logT_AGN": 7.70,
    "A_IA": 0.83,
    "eta_IA": 0.0,
    "z_piv_IA": 0.62,
}


@dataclass(frozen=True)
class TomoSample:
    """Tomographic galaxy sample (source shear or lens clustering)."""

    name: str
    kind: str  # "source" or "lens"
    z: np.ndarray
    nz: np.ndarray  # shape (n_bins, len(z)), each row integrates to 1
    n_eff_arcmin2: np.ndarray  # per bin
    mean_z: np.ndarray
    dz_sigma: np.ndarray
    # Source-only fields
    sigma_e: np.ndarray | None = None
    m_sigma: np.ndarray | None = None
    ell_max_shear: float = 1500.0
    # Lens-only fields
    bias: np.ndarray | None = None
    mag_alpha: np.ndarray | None = None  # magnification s_i (optional; 0.4 -> zero mag)
    k_max_hmpc: float = 0.15

    @property
    def n_bins(self) -> int:
        return int(self.nz.shape[0])


@dataclass(frozen=True)
class SkyPatch:
    """A disjoint sky patch with a specific set of active tracers.

    Disjoint patches guarantee zero double-counting of cosmic variance when
    summing Fisher matrices or log-likelihoods across the sky.
    """

    name: str
    area_deg2: float
    has_unions_shear: bool = False
    has_euclid_shear: bool = False
    has_lsx_lens: bool = False
    has_euclid_lens: bool = False

    @property
    def f_sky(self) -> float:
        return self.area_deg2 / FULL_SKY_DEG2


@dataclass
class FootprintGeometry:
    """Disjoint Northern-sky + Full Euclid DR1 patch partition."""

    unions_shear_deg2: float = 4582.0
    unions_lsx_deg2: float = 4099.0
    euclid_north_deg2: float = 356.0  # VMPZ R2 effective coverage in North (inside UNIONS n LSx)
    euclid_south_deg2: float = 1151.0  # VMPZ R2 effective coverage in South (outside UNIONS)
    euclid_south_lsx_frac: float = 0.912  # ~1,050 deg^2 of DR1 South overlaps LSx DR10 South

    def build_patches(self) -> dict[str, SkyPatch]:
        """Partition the sky into strictly disjoint patches."""
        if self.euclid_north_deg2 > self.unions_lsx_deg2:
            raise ValueError("Euclid North overlap cannot exceed UNIONS n LSx area.")
        a_triple = self.euclid_north_deg2
        a_unions_lsx_only = self.unions_lsx_deg2 - a_triple
        a_unions_shear_only = self.unions_shear_deg2 - self.unions_lsx_deg2
        a_euclid_s_lsx = self.euclid_south_deg2 * self.euclid_south_lsx_frac
        a_euclid_s_only = self.euclid_south_deg2 - a_euclid_s_lsx

        patches = {
            "triple_north": SkyPatch(
                name="triple_north",
                area_deg2=a_triple,
                has_unions_shear=True,
                has_euclid_shear=True,
                has_lsx_lens=True,
                has_euclid_lens=True,
            ),
            "unions_lsx_only": SkyPatch(
                name="unions_lsx_only",
                area_deg2=a_unions_lsx_only,
                has_unions_shear=True,
                has_euclid_shear=False,
                has_lsx_lens=True,
                has_euclid_lens=False,
            ),
            "unions_shear_only": SkyPatch(
                name="unions_shear_only",
                area_deg2=a_unions_shear_only,
                has_unions_shear=True,
                has_euclid_shear=False,
                has_lsx_lens=False,
                has_euclid_lens=False,
            ),
            "euclid_south_lsx": SkyPatch(
                name="euclid_south_lsx",
                area_deg2=a_euclid_s_lsx,
                has_unions_shear=False,
                has_euclid_shear=True,
                has_lsx_lens=True,
                has_euclid_lens=True,
            ),
            "euclid_south_only": SkyPatch(
                name="euclid_south_only",
                area_deg2=a_euclid_s_only,
                has_unions_shear=False,
                has_euclid_shear=True,
                has_lsx_lens=False,
                has_euclid_lens=True,
            ),
        }
        return patches


def _normalize_nz(z: np.ndarray, nz_rows: np.ndarray) -> np.ndarray:
    out = np.maximum(np.asarray(nz_rows, dtype=float), 0.0)
    for i in range(out.shape[0]):
        area = float(_trapz(out[i], z))
        if area <= 0.0:
            raise ValueError(f"Zero-area n(z) in bin {i}")
        out[i] /= area
    return out


def _smail_photoz_bins(
    z: np.ndarray,
    z0: float,
    alpha: float,
    beta: float,
    bin_edges: list[float],
    sigma_z0: float,
    f_out: float = 0.02,
    z_out_sigma: float = 0.4,
) -> np.ndarray:
    """Build realistic convolved tomographic n(z) bins from a parent Smail distribution."""
    from scipy.special import erf

    nz_parent = (z / z0) ** alpha * np.exp(-((z / z0) ** beta))
    nz_parent /= float(_trapz(nz_parent, z))

    bins = []
    sqrt2 = math.sqrt(2.0)
    for zlo, zhi in zip(bin_edges[:-1], bin_edges[1:]):
        sig = sigma_z0 * (1.0 + z)
        p_core = 0.5 * (erf((zhi - z) / (sqrt2 * sig)) - erf((zlo - z) / (sqrt2 * sig)))
        # Small smooth outlier tail
        z_mid = 0.5 * (zlo + zhi)
        p_out = np.exp(-0.5 * ((z - z_mid) / z_out_sigma) ** 2)
        p_out /= max(float(_trapz(p_out, z)), 1e-12)
        raw = (1.0 - f_out) * nz_parent * p_core + f_out * nz_parent * p_out * (zhi - zlo)
        raw = np.maximum(raw, 0.0)
        raw /= float(_trapz(raw, z))
        bins.append(raw)
    return np.asarray(bins, dtype=float)


def load_unions_sources() -> TomoSample:
    """Load UNIONS v2.0.0 4-bin tomographic sources from Wave 1 data/nz."""
    path = DATA_NZ_DIR / "source_unions_v2_4bin.json"
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    z = np.asarray(d["z"], dtype=float)
    n_tot = float(d["n_eff_total_arcmin2"])
    nz = np.asarray([b["nz"] for b in d["bins"]], dtype=float)
    nz = _normalize_nz(z, nz)
    n_eff = np.asarray([n_tot * float(b["frac"]) for b in d["bins"]], dtype=float)
    sigma_e = np.asarray([float(b["sigma_e"]) for b in d["bins"]], dtype=float)
    dz_sigma = np.asarray([float(b["mean_z_prior_sigma"]) for b in d["bins"]], dtype=float)
    mean_z = np.asarray([float(_trapz(z * nz[i], z)) for i in range(nz.shape[0])], dtype=float)
    return TomoSample(
        name="unions_src",
        kind="source",
        z=z,
        nz=nz,
        n_eff_arcmin2=n_eff,
        mean_z=mean_z,
        dz_sigma=dz_sigma,
        sigma_e=sigma_e,
        m_sigma=np.full(nz.shape[0], 0.010, dtype=float),
        ell_max_shear=1500.0,
    )


def load_lsx_lenses() -> TomoSample:
    """Load SPHEREx LSx v0.92 5-bin spectrophotometric lenses (sigma_NMAD ~ 0.007-0.008)."""
    path = DATA_NZ_DIR / "lens_lsx_v092_5bin.json"
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    z = np.asarray(d["z"], dtype=float)
    n_tot = float(d["n_eff_total_arcmin2"])
    nz = np.asarray([b["nz"] for b in d["bins"]], dtype=float)
    nz = _normalize_nz(z, nz)
    n_eff = np.asarray([n_tot * float(b["frac"]) for b in d["bins"]], dtype=float)
    bias = np.asarray([float(b["bias"]) for b in d["bins"]], dtype=float)
    # SPHEREx LSx spectrophotometric precision: sigma_NMAD ~ 0.007 -> mean-z calibration ~ 0.005
    dz_sigma = np.full(nz.shape[0], 0.005, dtype=float)
    mean_z = np.asarray([float(_trapz(z * nz[i], z)) for i in range(nz.shape[0])], dtype=float)
    return TomoSample(
        name="lsx_lens",
        kind="lens",
        z=z,
        nz=nz,
        n_eff_arcmin2=n_eff,
        mean_z=mean_z,
        dz_sigma=dz_sigma,
        bias=bias,
        k_max_hmpc=0.15,
    )


def build_euclid_dr1_sources(z: np.ndarray) -> TomoSample:
    """Construct realistic Euclid DR1 6-bin VIS+NISP tomographic source sample.

    Matches Euclid DR1 WL TOMBINZ properties (6 equipopulated bins spanning
    <z> ~ 0.45 to 1.73, total n_eff = 24.0 arcmin^-2, sigma_e = 0.26 per
    component, DR1 doc priors sigma(m) = 0.010, sigma(dz_s) = 0.014..0.028).
    """
    # Edges tuned so equipopulated Smail(z0=0.64, alpha=2.0, beta=1.5) gives <z> ~ 0.45..1.73
    edges = [0.20, 0.56, 0.74, 0.93, 1.16, 1.46, 2.50]
    nz = _smail_photoz_bins(
        z=z,
        z0=0.64,
        alpha=2.0,
        beta=1.5,
        bin_edges=edges,
        sigma_z0=0.05,
        f_out=0.02,
    )
    n_bins = nz.shape[0]
    n_eff = np.full(n_bins, 24.0 / n_bins, dtype=float)
    sigma_e = np.full(n_bins, 0.260, dtype=float)
    dz_sigma = np.array([0.014, 0.016, 0.018, 0.020, 0.023, 0.028], dtype=float)
    m_sigma = np.full(n_bins, 0.010, dtype=float)
    mean_z = np.asarray([float(_trapz(z * nz[i], z)) for i in range(n_bins)], dtype=float)
    return TomoSample(
        name="euclid_src",
        kind="source",
        z=z,
        nz=nz,
        n_eff_arcmin2=n_eff,
        mean_z=mean_z,
        dz_sigma=dz_sigma,
        sigma_e=sigma_e,
        m_sigma=m_sigma,
        ell_max_shear=2000.0,
    )


def build_euclid_dr1_lenses(z: np.ndarray) -> TomoSample:
    """Construct realistic Euclid DR1 6-bin photometric position sample.

    Matches Euclid DR1 v0.1 PHZ_MODE edges [0.20, 0.34, 0.49, 0.59, 0.71, 0.83, 1.00],
    total n_eff = 6.0 arcmin^-2 (~33M objects on ~1500 deg^2), fiducial biases
    b_1 = [1.13, 1.17, 1.32, 1.37, 1.50, 1.71], and DR1 doc priors
    sigma(dz_l) = [0.013, 0.014, 0.016, 0.017, 0.019, 0.023].
    """
    edges = [0.20, 0.34, 0.49, 0.59, 0.71, 0.83, 1.00]
    nz = _smail_photoz_bins(
        z=z,
        z0=0.55,
        alpha=1.8,
        beta=1.6,
        bin_edges=edges,
        sigma_z0=0.045,
        f_out=0.015,
    )
    n_bins = nz.shape[0]
    n_eff = np.full(n_bins, 6.0 / n_bins, dtype=float)
    bias = np.array([1.13, 1.17, 1.32, 1.37, 1.50, 1.71], dtype=float)
    dz_sigma = np.array([0.013, 0.014, 0.016, 0.017, 0.019, 0.023], dtype=float)
    mean_z = np.asarray([float(_trapz(z * nz[i], z)) for i in range(n_bins)], dtype=float)
    return TomoSample(
        name="euclid_lens",
        kind="lens",
        z=z,
        nz=nz,
        n_eff_arcmin2=n_eff,
        mean_z=mean_z,
        dz_sigma=dz_sigma,
        bias=bias,
        k_max_hmpc=0.15,
    )


def compute_shared_shear_noise_matrix(
    unions_src: TomoSample,
    euclid_src: TomoSample,
    rho_int: float = 0.85,
    f_match: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (n_U + n_E) x (n_U + n_E) shape-noise matrix (in sr) on the
    UNIONS n Euclid overlap patch, plus the matched galaxy density matrix n_shared (arcmin^-2).

    Because UNIONS (r <= 24.1, n_eff = 4.08 arcmin^-2) is predominantly a bright
    subset of Euclid VIS (I_E <= 24.5, n_eff = 24.0 arcmin^-2), matched galaxies
    share intrinsic ellipticities with correlation `rho_int`.

    Construction guarantees positive definiteness for any |rho_int| < 1 and
    0 <= f_match <= 1:
      n_shared[i, j] = f_match * int min(n_i^U(z), n_j^E(z)) dz  (capped per bin)
      N_UE[i, j] = rho_int * sigma_{e,i}^U * sigma_{e,j}^E * n_shared[i,j] / (n_i^U * n_j^E)
    """
    if not (0.0 <= abs(rho_int) < 1.0):
        raise ValueError("rho_int must satisfy |rho_int| < 1.")
    if not (0.0 <= f_match <= 1.0):
        raise ValueError("f_match must be in [0, 1].")

    z = unions_src.z
    nu = unions_src.n_bins
    ne = euclid_src.n_bins

    # Differential number densities n_i(z) in arcmin^-2 per dz
    nu_z = unions_src.nz * unions_src.n_eff_arcmin2[:, None]
    ne_z = euclid_src.nz * euclid_src.n_eff_arcmin2[:, None]

    # Distribute UNIONS galaxies across Euclid bins by local overlap fraction
    ne_tot_z = np.sum(ne_z, axis=0)
    n_shared = np.zeros((nu, ne), dtype=float)
    for i in range(nu):
        # At each z, at most min(nu_z[i], ne_tot_z) can be matched to Euclid
        avail = np.minimum(nu_z[i], ne_tot_z) * f_match
        frac_j = np.divide(
            ne_z,
            ne_tot_z[None, :],
            out=np.zeros_like(ne_z),
            where=ne_tot_z[None, :] > 1e-15,
        )
        for j in range(ne):
            n_shared[i, j] = float(_trapz(avail * frac_j[j], z))

    # Safety cap so row sums <= f_match * n_U and col sums <= f_match * n_E
    for i in range(nu):
        s = float(np.sum(n_shared[i]))
        if s > f_match * unions_src.n_eff_arcmin2[i] and s > 0:
            n_shared[i] *= (f_match * unions_src.n_eff_arcmin2[i]) / s
    for j in range(ne):
        s = float(np.sum(n_shared[:, j]))
        if s > f_match * euclid_src.n_eff_arcmin2[j] and s > 0:
            n_shared[:, j] *= (f_match * euclid_src.n_eff_arcmin2[j]) / s

    # Convert to per-steradian noise matrix
    assert unions_src.sigma_e is not None and euclid_src.sigma_e is not None
    n_u_sr = unions_src.n_eff_arcmin2 * ARCMIN2_PER_SR
    n_e_sr = euclid_src.n_eff_arcmin2 * ARCMIN2_PER_SR
    n_sh_sr = n_shared * ARCMIN2_PER_SR

    N = np.zeros((nu + ne, nu + ne), dtype=float)
    for i in range(nu):
        N[i, i] = (unions_src.sigma_e[i] ** 2) / n_u_sr[i]
    for j in range(ne):
        N[nu + j, nu + j] = (euclid_src.sigma_e[j] ** 2) / n_e_sr[j]
    for i in range(nu):
        for j in range(ne):
            cov_ij = (
                rho_int
                * unions_src.sigma_e[i]
                * euclid_src.sigma_e[j]
                * n_sh_sr[i, j]
                / (n_u_sr[i] * n_e_sr[j])
            )
            N[i, nu + j] = cov_ij
            N[nu + j, i] = cov_ij

    return N, n_shared
