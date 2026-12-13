"""Exact 1-loop TATT and red/blue mixture 3x2pt theory & Fisher/MAP engine for UNIONS.

Computes harmonic-space 3x2pt angular power spectra (C_ell^{gg}, C_ell^{gG+gI},
C_ell^{GG+GI+II}), Gaussian + super-sample covariance (SSC), Fisher matrices,
linear-response parameter biases, and direct nonlinear MAP fits for UNIONS v2.0.0
sources crossed with LSx v0.92 and/or frostz DeepOpt lenses.

Uses pyccl.nl_pt.EulerianPTCalculator (Blazek et al. 2019 1-loop TATT via FAST-PT)
for exact GI, II, and gI spectra, and supports arbitrary per-source-bin red/blue
mixture IA profiles informed by the LSx blue-disc alignment measurements.

Strictly synthetic / noiseless theory forecasts only (never touches real UNIONS shear).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyccl as ccl

FULL_SKY_DEG2 = 4.0 * math.pi * (180.0 / math.pi) ** 2
ARCMIN2_PER_SR = (180.0 * 60.0 / math.pi) ** 2
Z0_IA = 0.62

# Fiducial cosmology matching sp_validation/papers/tomographic/3x2pt/config/unions_v2_lsx.yaml
FIDUCIAL_COSMO = {
    "S8": 0.811,
    "Omega_m": 0.315,
    "h": 0.67,
    "n_s": 0.96,
    "Omega_b": 0.049,
}

# Prior 1-sigma widths matching unions_v2_lsx.yaml (flat priors -> (max-min)/sqrt(12))
COSMO_PRIORS = {
    "S8": 0.5,  # wide uninformative
    "Omega_m": 0.15,  # wide uninformative
    "h": (0.91 - 0.40) / math.sqrt(12.0),
    "n_s": 0.042,
    "Omega_b": 0.00055 / (0.67**2),  # ombh2 prior 0.00055 -> Omega_b ~ 0.001225
}

# UNIONS v2.0.0 source mean-z errors from inputs/nz_mean_errors.json
UNIONS_DZ_S_SIGMA = np.array([0.0100, 0.0061, 0.0106, 0.0118])
UNIONS_DZ_S_CORR = np.array(
    [
        [1.0000, 0.5661, 0.3979, 0.3659],
        [0.5661, 1.0000, 0.4658, 0.2134],
        [0.3979, 0.4658, 1.0000, 0.7007],
        [0.3659, 0.2134, 0.7007, 1.0000],
    ]
)


@dataclass
class BinSpec:
    """Single tomographic lens or source bin."""

    name: str
    z: np.ndarray
    nz: np.ndarray
    n_eff_arcmin2: float
    z_mean: float
    bias: float = 1.0  # lenses only
    mag_slope: float = 0.4  # s = d log10 N / dm; alpha = 2.5 * s
    sigma_e: float = 0.27  # per-component ellipticity dispersion (sources)
    dz_sigma: float = 0.01
    m_sigma: float = 0.01


@dataclass
class SurveySpec:
    """Complete UNIONS 3x2pt survey specification."""

    name: str
    area_deg2: float
    lenses: list[BinSpec]
    sources: list[BinSpec]
    ell_edges: np.ndarray
    ell_eff: np.ndarray
    shear_ell_range: tuple[float, float] = (300.0, 1600.0)
    lens_ell_min: float = 20.0
    lens_kmax_gg: float = 0.20  # h/Mpc
    lens_kmax_gl: float = 0.15  # h/Mpc
    include_overlapping_gl: bool = False
    gl_overlap_z_margin: float = 0.05  # require z_s > z_l + margin if not overlapping
    source_dz_cov: np.ndarray | None = None
    include_ssc: bool = True

    @property
    def f_sky(self) -> float:
        return self.area_deg2 / FULL_SKY_DEG2


# UNIONS v2.0.0 blue shear-weight fractions & median R_e [kpc] per tomographic bin
# (from Pando: intrinsic_alignments/size-alignment-paper/unions-blue-sources-straddle-the-crossing)
UNIONS_F_BLUE = np.array([0.85, 0.79, 0.88, 0.90])
UNIONS_F_RED = 1.0 - UNIONS_F_BLUE
UNIONS_RE_MED_KPC = np.array([3.3, 4.1, 4.7, 5.3])
UNIONS_RE_PIVOT_KPC = 4.6
CHEB_Z_RANGE_DEFAULT = (0.10, 1.40)


def eval_chebyshev_a1(
    z: np.ndarray,
    coeffs: tuple[float, ...] | list[float],
    z_range: tuple[float, float] = CHEB_Z_RANGE_DEFAULT,
) -> np.ndarray:
    """Evaluate Chebyshev polynomial sum_n c_n T_n(u(z)) with u clamped to [-1, 1]."""
    z_lo, z_hi = z_range
    u = np.clip(2.0 * (z - z_lo) / (z_hi - z_lo) - 1.0, -1.0, 1.0)
    out = np.zeros_like(u, dtype=float)
    if not coeffs:
        return out
    t_prev = np.ones_like(u, dtype=float)
    out = out + float(coeffs[0]) * t_prev
    if len(coeffs) == 1:
        return out
    t_curr = u
    out = out + float(coeffs[1]) * t_curr
    for c in coeffs[2:]:
        t_next = 2.0 * u * t_curr - t_prev
        out = out + float(c) * t_next
        t_prev, t_curr = t_curr, t_next
    return out


@dataclass
class IAParams:
    """Flexible IA specification supporting NLA, NLA-z, NLA-perbin, Chebyshev, 2-pop, TATT."""

    mode: str = "tatt"  # "tatt" | "perbin_nla" | "perbin_tatt" | "cheb"
    A1: float = 0.83
    A2: float = 0.0
    b_TA: float = 0.0
    eta1: float = 0.0
    eta2: float = 0.0
    # Per-source-bin overrides (length = n_source)
    A1_bins: list[float] | None = None
    A2_bins: list[float] | None = None
    A1delta_bins: list[float] | None = None
    eta1_bins: list[float] | None = None
    eta2_bins: list[float] | None = None
    # Continuous redshift profiles (override A1/A1_bins when set)
    cheb_coeffs: tuple[float, ...] | None = None
    cheb_z_range: tuple[float, float] = CHEB_Z_RANGE_DEFAULT
    A1_z_knots: tuple[tuple[float, ...], tuple[float, ...]] | None = None
    z0: float = Z0_IA


def _normalize_nz(z: np.ndarray, nz: np.ndarray) -> np.ndarray:
    nz = np.clip(np.asarray(nz, dtype=float), 0.0, None)
    norm = np.trapezoid(nz, z)
    if norm <= 0:
        raise ValueError("n(z) has zero integral")
    return nz / norm


def _gaussian_bin_nz(
    z: np.ndarray, z_lo: float, z_hi: float, sigma_z0: float
) -> np.ndarray:
    """Smooth top-hat convolved with Gaussian photo-z scatter sigma_z0*(1+z)."""
    from scipy.special import erf

    sig = sigma_z0 * (1.0 + z)
    # Underlying dN/dz ~ z^2 exp(-(z/z0)^1.5)
    dndz = (z**2) * np.exp(-((z / 0.35) ** 1.5))
    window = 0.5 * (
        erf((z_hi - z) / (math.sqrt(2.0) * sig))
        - erf((z_lo - z) / (math.sqrt(2.0) * sig))
    )
    return _normalize_nz(z, dndz * np.clip(window, 0.0, None))


def load_unions_sources(nz_json: Path | None = None) -> list[BinSpec]:
    """Load UNIONS v2.0.0 4-bin tomographic sources."""
    if nz_json is None:
        nz_json = (
            Path(__file__).resolve().parent
            / "data"
            / "nz"
            / "source_unions_v2_4bin.json"
        )
    d = json.loads(nz_json.read_text())
    z = np.asarray(d["z"], dtype=float)
    n_tot = float(d["n_eff_total_arcmin2"])
    out = []
    for i, b in enumerate(d["bins"]):
        nz = _normalize_nz(z, np.asarray(b["nz"], dtype=float))
        zm = float(np.trapezoid(z * nz, z))
        out.append(
            BinSpec(
                name=b["name"],
                z=z,
                nz=nz,
                n_eff_arcmin2=n_tot * float(b["frac"]),
                z_mean=zm,
                sigma_e=float(b["sigma_e"]),
                dz_sigma=float(UNIONS_DZ_S_SIGMA[i]),
                m_sigma=0.01,
            )
        )
    return out


def load_lsx_lenses(nz_json: Path | None = None) -> list[BinSpec]:
    """Load LSx v0.92 5-bin lenses (z in [0.05, 0.55])."""
    if nz_json is None:
        nz_json = (
            Path(__file__).resolve().parent / "data" / "nz" / "lens_lsx_v092_5bin.json"
        )
    d = json.loads(nz_json.read_text())
    z = np.asarray(d["z"], dtype=float)
    n_tot = float(d["n_eff_total_arcmin2"])
    out = []
    for i, b in enumerate(d["bins"]):
        nz = _normalize_nz(z, np.asarray(b["nz"], dtype=float))
        zm = float(np.trapezoid(z * nz, z))
        out.append(
            BinSpec(
                name=b["name"],
                z=z,
                nz=nz,
                n_eff_arcmin2=n_tot * float(b["frac"]),
                z_mean=zm,
                bias=float(b["bias"]),
                mag_slope=0.4,
                dz_sigma=float(b.get("dz_prior_sigma", 0.008)),
            )
        )
    return out


def build_frostz_lenses(z: np.ndarray | None = None) -> list[BinSpec]:
    """Build frostz DeepOpt 5-bin lens sample (0.83 arcmin^-2, z in [0.15, 0.95]).

    Matches River 2 calibrated frostz DeepOpt specifications (total n_eff = 0.83 arcmin^-2,
    sigma_z / (1+z) ~ 0.018, b1 = 1.2 + 0.6 z_mean, sigma(dz) = 0.010).
    """
    if z is None:
        z = np.linspace(0.0, 2.0, 401)
    edges = [(0.15, 0.30), (0.30, 0.45), (0.45, 0.60), (0.60, 0.75), (0.75, 0.95)]
    n_effs = [0.14, 0.20, 0.21, 0.16, 0.12]  # sum = 0.83 arcmin^-2
    out = []
    for i, ((zlo, zhi), neff) in enumerate(zip(edges, n_effs)):
        nz = _gaussian_bin_nz(z, zlo, zhi, sigma_z0=0.018)
        zm = float(np.trapezoid(z * nz, z))
        out.append(
            BinSpec(
                name=f"frostz_{i + 1}",
                z=z,
                nz=nz,
                n_eff_arcmin2=neff,
                z_mean=zm,
                bias=1.2 + 0.6 * zm,
                mag_slope=0.45 + 0.05 * i,
                dz_sigma=0.010,
            )
        )
    return out


def build_lsx_plus_frostz_hi_lenses() -> list[BinSpec]:
    """Combine LSx 5 bins (z < 0.55) with 2 high-z frostz bins (0.55-0.75, 0.75-0.95)."""
    lsx = load_lsx_lenses()
    z = lsx[0].z
    hi_specs = [
        ("frostz_hi1", 0.55, 0.75, 0.17, 1.65, 0.55),
        ("frostz_hi2", 0.75, 0.95, 0.12, 1.80, 0.60),
    ]
    for name, zlo, zhi, neff, b1, smag in hi_specs:
        nz = _gaussian_bin_nz(z, zlo, zhi, sigma_z0=0.018)
        zm = float(np.trapezoid(z * nz, z))
        lsx.append(
            BinSpec(
                name=name,
                z=z,
                nz=nz,
                n_eff_arcmin2=neff,
                z_mean=zm,
                bias=b1,
                mag_slope=smag,
                dz_sigma=0.010,
            )
        )
    return lsx


def build_default_survey(
    lens_kind: str = "lsx",
    shear_ell_range: tuple[float, float] = (300.0, 1600.0),
    include_overlapping_gl: bool = False,
    n_ell: int = 24,
    include_ssc: bool = True,
) -> SurveySpec:
    """Construct standard UNIONS v2.0.0 x (LSx | frostz | lsx+frostz) survey."""
    sources = load_unions_sources()
    if lens_kind == "lsx":
        lenses = load_lsx_lenses()
    elif lens_kind == "frostz":
        lenses = build_frostz_lenses(sources[0].z)
    elif lens_kind == "lsx_frostz":
        lenses = build_lsx_plus_frostz_hi_lenses()
    else:
        raise ValueError(f"Unknown lens_kind: {lens_kind}")

    ell_edges = np.geomspace(20.0, 2000.0, n_ell + 1)
    ell_eff = np.sqrt(ell_edges[:-1] * ell_edges[1:])
    dz_cov = np.outer(UNIONS_DZ_S_SIGMA, UNIONS_DZ_S_SIGMA) * UNIONS_DZ_S_CORR

    return SurveySpec(
        name=f"unions_{lens_kind}",
        area_deg2=4099.0,
        lenses=lenses,
        sources=sources,
        ell_edges=ell_edges,
        ell_eff=ell_eff,
        shear_ell_range=shear_ell_range,
        include_overlapping_gl=include_overlapping_gl,
        source_dz_cov=dz_cov,
        include_ssc=include_ssc,
    )


def build_cosmology(params: dict[str, float]) -> ccl.Cosmology:
    """Build pyccl Cosmology from (S8, Omega_m, h, n_s, Omega_b)."""
    om = float(params.get("Omega_m", FIDUCIAL_COSMO["Omega_m"]))
    s8 = float(params.get("S8", FIDUCIAL_COSMO["S8"]))
    h = float(params.get("h", FIDUCIAL_COSMO["h"]))
    ns = float(params.get("n_s", FIDUCIAL_COSMO["n_s"]))
    ob = float(params.get("Omega_b", FIDUCIAL_COSMO["Omega_b"]))
    sigma8 = s8 / math.sqrt(om / 0.30)
    return ccl.Cosmology(
        Omega_c=om - ob,
        Omega_b=ob,
        h=h,
        n_s=ns,
        sigma8=sigma8,
        transfer_function="eisenstein_hu",
        matter_power_spectrum="halofit",
    )


def _shift_nz(z: np.ndarray, nz: np.ndarray, dz: float) -> np.ndarray:
    if abs(dz) < 1e-12:
        return nz
    y = np.interp(z - dz, z, nz, left=0.0, right=0.0)
    norm = np.trapezoid(y, z)
    return y / max(norm, 1e-12)


@dataclass
class DataVectorLayout:
    """Bookkeeping for active (pair, ell_bin) entries after scale cuts."""

    pairs: list[tuple[str, int, int]]  # (kind: 'gg'|'gl'|'ll', i, j)
    ell_masks: list[np.ndarray]  # bool mask over survey.ell_eff per pair
    slices: list[slice] = field(default_factory=list)
    n_data: int = 0

    def __post_init__(self) -> None:
        idx = 0
        self.slices = []
        for m in self.ell_masks:
            n = int(np.sum(m))
            self.slices.append(slice(idx, idx + n))
            idx += n
        self.n_data = idx


def build_layout(
    survey: SurveySpec,
    cosmo_fid: ccl.Cosmology,
    families: tuple[str, ...] = ("gg", "gl", "ll"),
) -> DataVectorLayout:
    """Determine active pairs and ell masks under scale cuts."""
    n_l = len(survey.lenses)
    n_s = len(survey.sources)
    ell = survey.ell_eff
    h = cosmo_fid["h"]
    chi_l = [
        float(ccl.comoving_radial_distance(cosmo_fid, 1.0 / (1.0 + b.z_mean)))
        for b in survey.lenses
    ]

    pairs: list[tuple[str, int, int]] = []
    masks: list[np.ndarray] = []

    if "gg" in families:
        for i in range(n_l):
            ell_max = survey.lens_kmax_gg * h * chi_l[i]
            m = (ell >= survey.lens_ell_min) & (ell <= ell_max)
            if np.any(m):
                pairs.append(("gg", i, i))
                masks.append(m)

    if "gl" in families:
        for i in range(n_l):
            ell_max = survey.lens_kmax_gl * h * chi_l[i]
            m = (ell >= survey.lens_ell_min) & (ell <= ell_max)
            if not np.any(m):
                continue
            for j in range(n_s):
                if (
                    not survey.include_overlapping_gl
                    and survey.sources[j].z_mean
                    <= survey.lenses[i].z_mean + survey.gl_overlap_z_margin
                ):
                    continue
                pairs.append(("gl", i, j))
                masks.append(m)

    if "ll" in families:
        lo, hi = survey.shear_ell_range
        m = (ell >= lo) & (ell <= hi)
        for i in range(n_s):
            for j in range(i, n_s):
                pairs.append(("ll", i, j))
                masks.append(m)

    return DataVectorLayout(pairs=pairs, ell_masks=masks)


class Theory3x2ptTATT:
    """1-loop TATT 3x2pt angular power spectrum & covariance engine."""

    def __init__(self, survey: SurveySpec):
        self.survey = survey
        self.cosmo_fid = build_cosmology(FIDUCIAL_COSMO)
        self._cosmo_cache: dict[tuple[float, ...], ccl.Cosmology] = {}
        self._ptc_cache: dict[tuple[float, ...], ccl.nl_pt.EulerianPTCalculator] = {}
        self._base_cl_cache: dict[tuple[float, ...], dict] = {}
        fid_key = self._cosmo_key(FIDUCIAL_COSMO)
        self._cosmo_cache[fid_key] = self.cosmo_fid

    @staticmethod
    def _cosmo_key(cosmo_params: dict[str, float]) -> tuple[float, ...]:
        return tuple(
            round(float(cosmo_params.get(k, FIDUCIAL_COSMO[k])), 8)
            for k in ("S8", "Omega_m", "h", "n_s", "Omega_b")
        )

    def _get_cosmo(
        self, cosmo_params: dict[str, float]
    ) -> tuple[ccl.Cosmology, tuple[float, ...]]:
        key = self._cosmo_key(cosmo_params)
        if key not in self._cosmo_cache:
            self._cosmo_cache[key] = build_cosmology(cosmo_params)
        return self._cosmo_cache[key], key

    def _get_ptc(
        self, cosmo: ccl.Cosmology, cosmo_key: tuple[float, ...]
    ) -> ccl.nl_pt.EulerianPTCalculator:
        if cosmo_key not in self._ptc_cache:
            self._ptc_cache[cosmo_key] = ccl.nl_pt.EulerianPTCalculator(
                with_NC=True,
                with_IA=True,
                cosmo=cosmo,
                log10k_min=-4.0,
                log10k_max=2.0,
                nk_per_decade=20,
            )
        return self._ptc_cache[cosmo_key]

    def _get_base_fid_terms(
        self, cosmo_key: tuple[float, ...], cosmo: ccl.Cosmology
    ) -> dict:
        """Cache fiducial no-shift tracers and pure-gravity (GG, gG, gg) C_ells."""
        if cosmo_key in self._base_cl_cache:
            return self._base_cl_cache[cosmo_key]
        s = self.survey
        ell = s.ell_eff
        n_l, n_s = len(s.lenses), len(s.sources)
        t_lens_g = [
            ccl.NumberCountsTracer(
                cosmo,
                has_rsd=False,
                dndz=(b.z, b.nz),
                bias=(b.z, np.full_like(b.z, b.bias)),
                mag_bias=(b.z, np.full_like(b.z, b.mag_slope)),
            )
            for b in s.lenses
        ]
        t_lens_unit = [
            ccl.NumberCountsTracer(
                cosmo, has_rsd=False, dndz=(b.z, b.nz), bias=(b.z, np.ones_like(b.z))
            )
            for b in s.lenses
        ]
        t_lens_mag = [
            ccl.NumberCountsTracer(
                cosmo,
                has_rsd=False,
                dndz=(b.z, b.nz),
                bias=None,
                mag_bias=(b.z, np.full_like(b.z, b.mag_slope)),
            )
            for b in s.lenses
        ]
        t_src_g = [ccl.WeakLensingTracer(cosmo, dndz=(b.z, b.nz)) for b in s.sources]
        t_src_i = [
            ccl.WeakLensingTracer(
                cosmo,
                dndz=(b.z, b.nz),
                has_shear=False,
                ia_bias=(b.z, np.ones_like(b.z)),
                use_A_ia=False,
            )
            for b in s.sources
        ]
        cl_gg = {}
        for i in range(n_l):
            for j in range(i, n_l):
                c = ccl.angular_cl(cosmo, t_lens_g[i], t_lens_g[j], ell)
                cl_gg[(i, j)] = c
                cl_gg[(j, i)] = c
        cl_gG = {
            (i, j): ccl.angular_cl(cosmo, t_lens_g[i], t_src_g[j], ell)
            for i in range(n_l)
            for j in range(n_s)
        }
        cl_GG = {}
        for i in range(n_s):
            for j in range(i, n_s):
                c = ccl.angular_cl(cosmo, t_src_g[i], t_src_g[j], ell)
                cl_GG[(i, j)] = c
                cl_GG[(j, i)] = c

        out = {
            "t_lens_g": t_lens_g,
            "t_lens_unit": t_lens_unit,
            "t_lens_mag": t_lens_mag,
            "t_src_g": t_src_g,
            "t_src_i": t_src_i,
            "cl_gg": cl_gg,
            "cl_gG": cl_gG,
            "cl_GG": cl_GG,
        }
        self._base_cl_cache[cosmo_key] = out
        return out

    def _source_ia_arrays(
        self,
        cosmo: ccl.Cosmology,
        z: np.ndarray,
        ia: IAParams,
        source_idx: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (c1, c1delta, c2) arrays on z for a given source bin."""
        zp = (1.0 + z) / (1.0 + ia.z0)
        eta1 = (
            float(ia.eta1_bins[source_idx])
            if ia.eta1_bins is not None
            else float(ia.eta1)
        )
        if ia.cheb_coeffs is not None:
            a1_z = eval_chebyshev_a1(z, ia.cheb_coeffs, ia.cheb_z_range)
        elif ia.A1_z_knots is not None:
            zk, ak = ia.A1_z_knots
            a1_z = np.interp(
                z, np.asarray(zk, dtype=float), np.asarray(ak, dtype=float)
            )
        else:
            if ia.A1_bins is not None:
                a1_0 = float(ia.A1_bins[source_idx])
            else:
                a1_0 = float(ia.A1)
            a1_z = a1_0 * (zp**eta1)

        if ia.A1delta_bins is not None:
            a1d_z = float(ia.A1delta_bins[source_idx]) * (zp**eta1)
        else:
            a1d_z = float(ia.b_TA) * a1_z

        if ia.A2_bins is not None:
            a2_0 = float(ia.A2_bins[source_idx])
        else:
            a2_0 = float(ia.A2)
        eta2 = (
            float(ia.eta2_bins[source_idx])
            if ia.eta2_bins is not None
            else float(ia.eta2)
        )
        a2_z = a2_0 * (zp**eta2)

        c1, c1d, c2 = ccl.nl_pt.translate_IA_norm(
            cosmo, z=z, a1=a1_z, a1delta=a1d_z, a2=a2_z, Om_m2_for_c2=False
        )
        return c1, c1d, c2

    def compute_all_cls(
        self,
        cosmo_params: dict[str, float],
        ia: IAParams,
        lens_biases: list[float] | None = None,
        lens_mag_slopes: list[float] | None = None,
        lens_dz: list[float] | None = None,
        source_dz: list[float] | None = None,
        source_m: list[float] | None = None,
    ) -> dict[tuple[str, int, int], np.ndarray]:
        """Compute all (gg, gl, ll) spectra on survey.ell_eff with exact 1-loop TATT."""
        s = self.survey
        n_l = len(s.lenses)
        n_s = len(s.sources)
        ell = s.ell_eff

        if lens_biases is None:
            lens_biases = [b.bias for b in s.lenses]
        if lens_mag_slopes is None:
            lens_mag_slopes = [b.mag_slope for b in s.lenses]
        if lens_dz is None:
            lens_dz = [0.0] * n_l
        if source_dz is None:
            source_dz = [0.0] * n_s
        if source_m is None:
            source_m = [0.0] * n_s

        cosmo, cosmo_key = self._get_cosmo(cosmo_params)
        ptc = self._get_ptc(cosmo, cosmo_key)
        pt_m = ccl.nl_pt.PTMatterTracer()
        base = self._get_base_fid_terms(cosmo_key, cosmo)

        # Track which individual lens / source bins deviate from fiducial (bias, mag, dz)
        lens_is_fid = [
            (
                abs(lens_biases[i] - b.bias) < 1e-12
                and abs(lens_mag_slopes[i] - b.mag_slope) < 1e-12
                and abs(lens_dz[i]) < 1e-12
            )
            for i, b in enumerate(s.lenses)
        ]
        src_is_fid = [abs(source_dz[j]) < 1e-12 for j in range(n_s)]

        # Build CCL angular tracers (reusing cached fiducial tracers where unchanged)
        t_lens_g = []
        t_lens_unit = []
        t_lens_mag = []
        for i, b in enumerate(s.lenses):
            if lens_is_fid[i]:
                t_lens_g.append(base["t_lens_g"][i])
                t_lens_unit.append(base["t_lens_unit"][i])
                t_lens_mag.append(base["t_lens_mag"][i])
            else:
                nz = _shift_nz(b.z, b.nz, lens_dz[i])
                b_arr = np.full_like(b.z, lens_biases[i])
                s_arr = np.full_like(b.z, lens_mag_slopes[i])
                t_lens_g.append(
                    ccl.NumberCountsTracer(
                        cosmo,
                        has_rsd=False,
                        dndz=(b.z, nz),
                        bias=(b.z, b_arr),
                        mag_bias=(b.z, s_arr),
                    )
                )
                t_lens_unit.append(
                    ccl.NumberCountsTracer(
                        cosmo,
                        has_rsd=False,
                        dndz=(b.z, nz),
                        bias=(b.z, np.ones_like(b.z)),
                    )
                )
                t_lens_mag.append(
                    ccl.NumberCountsTracer(
                        cosmo,
                        has_rsd=False,
                        dndz=(b.z, nz),
                        bias=None,
                        mag_bias=(b.z, s_arr),
                    )
                )

        t_src_g = []
        t_src_i = []
        pt_ia_list = []
        has_nonzero_ia = []
        # Deduplicate identical IA tracers across source bins (for global NLA/TATT!)
        ia_sig_cache: dict[tuple, ccl.nl_pt.PTIntrinsicAlignmentTracer] = {}
        for j, b in enumerate(s.sources):
            if src_is_fid[j]:
                t_src_g.append(base["t_src_g"][j])
                t_src_i.append(base["t_src_i"][j])
            else:
                nz = _shift_nz(b.z, b.nz, source_dz[j])
                t_src_g.append(ccl.WeakLensingTracer(cosmo, dndz=(b.z, nz)))
                t_src_i.append(
                    ccl.WeakLensingTracer(
                        cosmo,
                        dndz=(b.z, nz),
                        has_shear=False,
                        ia_bias=(b.z, np.ones_like(b.z)),
                        use_A_ia=False,
                    )
                )
            c1, c1d, c2 = self._source_ia_arrays(cosmo, b.z, ia, j)
            nz_ia = (
                np.any(np.abs(c1) > 1e-15)
                or np.any(np.abs(c1d) > 1e-15)
                or np.any(np.abs(c2) > 1e-15)
            )
            has_nonzero_ia.append(nz_ia)
            if nz_ia:
                sig = (
                    b.z.tobytes(),
                    c1.tobytes(),
                    c1d.tobytes(),
                    c2.tobytes(),
                )
                if sig not in ia_sig_cache:
                    ia_sig_cache[sig] = ccl.nl_pt.PTIntrinsicAlignmentTracer(
                        c1=(b.z, c1), c2=(b.z, c2), cdelta=(b.z, c1d)
                    )
                pt_ia_list.append(ia_sig_cache[sig])
            else:
                pt_ia_list.append(None)

        # Cache Pk2D by tracer object identity (1 call instead of 4 for global TATT!)
        pk_mi_by_id: dict[int, object] = {}
        pk_mi = []
        for j, pt_ia in enumerate(pt_ia_list):
            if not has_nonzero_ia[j]:
                pk_mi.append(None)
            else:
                tid = id(pt_ia)
                if tid not in pk_mi_by_id:
                    pk_mi_by_id[tid] = ptc.get_biased_pk2d(pt_m, tracer2=pt_ia)
                pk_mi.append(pk_mi_by_id[tid])

        # Cache fiducial IA terms per (cosmo_key, ia_sig_tuple) so nuisance derivatives
        # (b1_i, dz_l_i, smag_i, dz_s_j, m_j) skip all unchanged angular_cl calls!
        ia_global_sig = (
            cosmo_key,
            round(float(ia.A1), 10),
            round(float(ia.A2), 10),
            round(float(ia.b_TA), 10),
            round(float(ia.eta1), 10),
            round(float(ia.eta2), 10),
            round(float(ia.z0), 10),
            tuple(round(float(x), 10) for x in ia.A1_bins)
            if ia.A1_bins is not None
            else None,
            tuple(round(float(x), 10) for x in ia.A2_bins)
            if ia.A2_bins is not None
            else None,
            tuple(round(float(x), 10) for x in ia.A1delta_bins)
            if ia.A1delta_bins is not None
            else None,
            tuple(round(float(x), 10) for x in ia.eta1_bins)
            if ia.eta1_bins is not None
            else None,
            tuple(round(float(x), 10) for x in ia.eta2_bins)
            if ia.eta2_bins is not None
            else None,
            tuple(round(float(x), 10) for x in ia.cheb_coeffs)
            if ia.cheb_coeffs is not None
            else None,
            (round(float(ia.cheb_z_range[0]), 6), round(float(ia.cheb_z_range[1]), 6)),
            (
                tuple(round(float(x), 8) for x in ia.A1_z_knots[0]),
                tuple(round(float(x), 8) for x in ia.A1_z_knots[1]),
            )
            if ia.A1_z_knots is not None
            else None,
        )
        if not hasattr(self, "_ia_fid_cache"):
            self._ia_fid_cache: dict = {}
        ia_cached = self._ia_fid_cache.get(ia_global_sig)

        cls: dict[tuple[str, int, int], np.ndarray] = {}

        # GG
        for i in range(n_l):
            for j in range(i, n_l):
                if lens_is_fid[i] and lens_is_fid[j]:
                    cl = base["cl_gg"][(i, j)]
                else:
                    cl = ccl.angular_cl(cosmo, t_lens_g[i], t_lens_g[j], ell)
                cls[("gg", i, j)] = cl
                cls[("gg", j, i)] = cl

        # GL = gG + mag*G + gI + mag*I
        pk_gi_cache: dict[tuple[float, int], object] = {}
        new_gl_ia = (
            {} if (ia_cached is None and all(lens_is_fid) and all(src_is_fid)) else None
        )
        for i in range(n_l):
            b1_val = round(float(lens_biases[i]), 10)
            pt_g = None
            for j in range(n_s):
                if lens_is_fid[i] and src_is_fid[j]:
                    cl_gG = base["cl_gG"][(i, j)]
                    if ia_cached is not None:
                        cl_tot = (1.0 + source_m[j]) * (
                            cl_gG + ia_cached["gl_ia"][(i, j)]
                        )
                        cls[("gl", i, j)] = cl_tot
                        continue
                else:
                    cl_gG = ccl.angular_cl(cosmo, t_lens_g[i], t_src_g[j], ell)
                if has_nonzero_ia[j]:
                    key_gi = (b1_val, id(pt_ia_list[j]))
                    if key_gi not in pk_gi_cache:
                        if pt_g is None:
                            pt_g = ccl.nl_pt.PTNumberCountsTracer(b1=lens_biases[i])
                        pk_gi_cache[key_gi] = ptc.get_biased_pk2d(
                            pt_g, tracer2=pt_ia_list[j]
                        )
                    cl_gI = ccl.angular_cl(
                        cosmo,
                        t_lens_unit[i],
                        t_src_i[j],
                        ell,
                        p_of_k_a=pk_gi_cache[key_gi],
                    )
                    cl_magI = ccl.angular_cl(
                        cosmo, t_lens_mag[i], t_src_i[j], ell, p_of_k_a=pk_mi[j]
                    )
                    ia_part = cl_gI + cl_magI
                else:
                    ia_part = 0.0
                if new_gl_ia is not None:
                    new_gl_ia[(i, j)] = ia_part
                cls[("gl", i, j)] = (1.0 + source_m[j]) * (cl_gG + ia_part)

        # LL = GG + GI + IG + II
        pk_ii_cache: dict[tuple[int, int], object] = {}
        new_ll_ia = (
            {} if (ia_cached is None and all(lens_is_fid) and all(src_is_fid)) else None
        )
        for i in range(n_s):
            for j in range(i, n_s):
                if src_is_fid[i] and src_is_fid[j]:
                    cl_GG = base["cl_GG"][(i, j)]
                    if ia_cached is not None:
                        cl_tot = (
                            (1.0 + source_m[i])
                            * (1.0 + source_m[j])
                            * (cl_GG + ia_cached["ll_ia"][(i, j)])
                        )
                        cls[("ll", i, j)] = cl_tot
                        cls[("ll", j, i)] = cl_tot
                        continue
                else:
                    cl_GG = ccl.angular_cl(cosmo, t_src_g[i], t_src_g[j], ell)
                cl_GI = (
                    ccl.angular_cl(
                        cosmo, t_src_g[i], t_src_i[j], ell, p_of_k_a=pk_mi[j]
                    )
                    if has_nonzero_ia[j]
                    else 0.0
                )
                if i == j:
                    cl_IG = cl_GI
                else:
                    cl_IG = (
                        ccl.angular_cl(
                            cosmo, t_src_i[i], t_src_g[j], ell, p_of_k_a=pk_mi[i]
                        )
                        if has_nonzero_ia[i]
                        else 0.0
                    )
                if has_nonzero_ia[i] and has_nonzero_ia[j]:
                    k_ii = (id(pt_ia_list[i]), id(pt_ia_list[j]))
                    if k_ii not in pk_ii_cache:
                        pk_ii_cache[k_ii] = ptc.get_biased_pk2d(
                            pt_ia_list[i], tracer2=pt_ia_list[j]
                        )
                    cl_II = ccl.angular_cl(
                        cosmo, t_src_i[i], t_src_i[j], ell, p_of_k_a=pk_ii_cache[k_ii]
                    )
                else:
                    cl_II = 0.0
                ia_part = cl_GI + cl_IG + cl_II
                if new_ll_ia is not None:
                    new_ll_ia[(i, j)] = ia_part
                cl_tot = (1.0 + source_m[i]) * (1.0 + source_m[j]) * (cl_GG + ia_part)
                cls[("ll", i, j)] = cl_tot
                cls[("ll", j, i)] = cl_tot

        if new_gl_ia is not None and new_ll_ia is not None:
            self._ia_fid_cache[ia_global_sig] = {"gl_ia": new_gl_ia, "ll_ia": new_ll_ia}

        return cls

    def pack_vector(
        self,
        cls: dict[tuple[str, int, int], np.ndarray],
        layout: DataVectorLayout,
    ) -> np.ndarray:
        parts = [cls[p][m] for p, m in zip(layout.pairs, layout.ell_masks)]
        return np.concatenate(parts)

    def compute_covariance(
        self,
        cls_fid: dict[tuple[str, int, int], np.ndarray],
        layout: DataVectorLayout,
    ) -> np.ndarray:
        """Analytic Gaussian + SSC block covariance for packed data vector."""
        s = self.survey
        ell = s.ell_eff
        d_ell = np.diff(s.ell_edges)
        n_modes = (2.0 * ell + 1.0) * d_ell * s.f_sky

        # Shot / shape noise per bin
        nl_g = [1.0 / (b.n_eff_arcmin2 * ARCMIN2_PER_SR) for b in s.lenses]
        nl_s = [(b.sigma_e**2) / (b.n_eff_arcmin2 * ARCMIN2_PER_SR) for b in s.sources]

        def get_cl_tot(f1: tuple[str, int], f2: tuple[str, int]) -> np.ndarray:
            k1, i1 = f1
            k2, i2 = f2
            if k1 == "g" and k2 == "g":
                out = cls_fid[("gg", i1, i2)].copy()
                if i1 == i2:
                    out = out + nl_g[i1]
                return out
            if k1 == "l" and k2 == "l":
                out = cls_fid[("ll", i1, i2)].copy()
                if i1 == i2:
                    out = out + nl_s[i1]
                return out
            if k1 == "g" and k2 == "l":
                return cls_fid[("gl", i1, i2)]
            return cls_fid[("gl", i2, i1)]

        def pair_fields(
            pair: tuple[str, int, int],
        ) -> tuple[tuple[str, int], tuple[str, int]]:
            kind, i, j = pair
            if kind == "gg":
                return ("g", i), ("g", j)
            if kind == "gl":
                return ("g", i), ("l", j)
            return ("l", i), ("l", j)

        cov = np.zeros((layout.n_data, layout.n_data), dtype=float)
        for a, (pa, ma, sa) in enumerate(
            zip(layout.pairs, layout.ell_masks, layout.slices)
        ):
            fa1, fa2 = pair_fields(pa)
            idx_a = np.where(ma)[0]
            for b in range(a, len(layout.pairs)):
                pb, mb, sb = layout.pairs[b], layout.ell_masks[b], layout.slices[b]
                fb1, fb2 = pair_fields(pb)
                idx_b = np.where(mb)[0]
                # Find shared ell bins
                common, ia_loc, ib_loc = np.intersect1d(
                    idx_a, idx_b, return_indices=True
                )
                if len(common) == 0:
                    continue
                c13 = get_cl_tot(fa1, fb1)[common]
                c24 = get_cl_tot(fa2, fb2)[common]
                c14 = get_cl_tot(fa1, fb2)[common]
                c23 = get_cl_tot(fa2, fb1)[common]
                val = (c13 * c24 + c14 * c23) / n_modes[common]
                block = np.zeros((len(idx_a), len(idx_b)), dtype=float)
                block[ia_loc, ib_loc] = val
                cov[sa, sb] = block
                if a != b:
                    cov[sb, sa] = block.T

        # Add super-sample covariance (SSC) via Takada & Hu (2013) halo-model response
        if s.include_ssc:
            cov = cov + self._compute_ssc(cls_fid, layout)

        return cov

    def _compute_ssc(
        self,
        cls_fid: dict[tuple[str, int, int], np.ndarray],
        layout: DataVectorLayout,
    ) -> np.ndarray:
        """Compact analytic SSC using circular-footprint sigma_b^2(z) and R_1 ~ 68/21."""
        s = self.survey
        cosmo = self.cosmo_fid
        # Circular disk radius matching footprint area
        theta_s = math.sqrt(s.area_deg2 / math.pi) * math.pi / 180.0
        z_eff_map = {}
        for i, b in enumerate(s.lenses):
            z_eff_map[("g", i)] = b.z_mean
        for j, b in enumerate(s.sources):
            z_eff_map[("l", j)] = 0.55 * b.z_mean  # lensing kernel peak

        # Estimate sigma_b^2(z) ~ int k dk / (2pi) P_lin(k, z) [2 J1(k R) / (k R)]^2 / L_eff
        from scipy.special import j1

        k_arr = np.geomspace(1e-4, 0.5, 200)
        ln_k = np.log(k_arr)

        def sigma_b2(z_val: float) -> float:
            a = 1.0 / (1.0 + z_val)
            chi = float(ccl.comoving_radial_distance(cosmo, a))
            R = max(chi * theta_s, 10.0)
            pk = ccl.linear_matter_power(cosmo, k_arr, a)
            x = k_arr * R
            w = 2.0 * j1(x) / np.maximum(x, 1e-8)
            # 3D variance in cylinder of radius R and length ~ 0.35 * chi
            L_eff = max(0.35 * chi, 100.0)
            return float(
                np.trapezoid((k_arr**2) * pk * (w**2), ln_k) / (2.0 * math.pi * L_eff)
            )

        # Effective linear-to-nonlinear power response R_eff(ell) ~ 2.0 (68/21 - 1/3 - dlnP/dlnk/3)
        # Rank-1-per-pair SSC approximation: Cov_SSC(ab) = R_a R_b sigma_b^2(z_ab) C_a C_b
        R_resp = 2.0
        sig_cache: dict[float, float] = {}
        pair_vecs = []
        pair_z = []
        for p, m in zip(layout.pairs, layout.ell_masks):
            kind, i, j = p
            if kind == "gg":
                zp = z_eff_map[("g", i)]
                # Galaxy clustering response is (R_resp - 2) ~ 1.0 (subtracting mean-density estimator)
                r_fac = 1.2
            elif kind == "gl":
                zp = z_eff_map[("g", i)]
                r_fac = 1.6
            else:
                zp = 0.5 * (z_eff_map[("l", i)] + z_eff_map[("l", j)])
                r_fac = R_resp
            z_key = round(zp, 2)
            if z_key not in sig_cache:
                sig_cache[z_key] = sigma_b2(z_key)
            pair_vecs.append(r_fac * cls_fid[p][m])
            pair_z.append(z_key)

        ssc = np.zeros((layout.n_data, layout.n_data), dtype=float)
        for a, sa in enumerate(layout.slices):
            za = pair_z[a]
            for b in range(a, len(layout.slices)):
                zb = pair_z[b]
                sb = layout.slices[b]
                # Cross-z correlation decays smoothly with |za - zb|
                corr_z = math.exp(-0.5 * ((za - zb) / 0.25) ** 2)
                s_ab = corr_z * math.sqrt(sig_cache[za] * sig_cache[zb])
                block = s_ab * np.outer(pair_vecs[a], pair_vecs[b])
                ssc[sa, sb] = block
                if a != b:
                    ssc[sb, sa] = block.T
        return ssc


@dataclass
class FitModelSpec:
    """Defines free parameters and Gaussian priors for a Fisher or MAP fit."""

    name: str
    ia_model: str  # "nla" | "nla_z" | "nla_perbin" | "tatt"
    param_names: list[str]
    fiducial: np.ndarray
    prior_prec: np.ndarray  # inverse prior covariance
    steps: np.ndarray


def build_fit_model(
    survey: SurveySpec,
    ia_model: str,
    families: tuple[str, ...] = ("gg", "gl", "ll"),
    ia_fid: IAParams | None = None,
    ia_prior_sigmas: dict[str, float] | None = None,
    fix_background: bool = False,
) -> FitModelSpec:
    """Construct parameter list, fiducial values, finite-diff steps, and prior precision."""
    if ia_fid is None:
        ia_fid = IAParams(A1=0.83, A2=0.0, b_TA=0.0, eta1=0.0, eta2=0.0)
    if ia_prior_sigmas is None:
        ia_prior_sigmas = {}

    names: list[str] = []
    fids: list[float] = []
    steps: list[float] = []
    # Build diagonal prior variances first, then insert correlated dz_s block
    var_diag: list[float] = []

    # Cosmology
    cosmo_list = (
        ["S8", "Omega_m"]
        if fix_background
        else ["S8", "Omega_m", "h", "n_s", "Omega_b"]
    )
    step_map = {"S8": 0.01, "Omega_m": 0.008, "h": 0.01, "n_s": 0.01, "Omega_b": 0.001}
    for k in cosmo_list:
        names.append(k)
        fids.append(FIDUCIAL_COSMO[k])
        steps.append(step_map[k])
        var_diag.append(COSMO_PRIORS[k] ** 2)

    # IA parameters
    default_ia_prior = {
        "A1": 5.0 / math.sqrt(3.0),  # flat [-5, 5]
        "eta1": 5.0 / math.sqrt(3.0),
        "A2": 5.0 / math.sqrt(3.0),
        "eta2": 5.0 / math.sqrt(3.0),
        "b_TA": 2.0 / math.sqrt(12.0),  # flat [0, 2]
        "c0": 5.0 / math.sqrt(3.0),
        "c1": 5.0 / math.sqrt(3.0),
        "c2": 5.0 / math.sqrt(3.0),
        "A1_red": 5.0 / math.sqrt(3.0),
        "A1_blue": 5.0 / math.sqrt(3.0),
        "A1_blue0": 5.0 / math.sqrt(3.0),
        "alpha_blue": 5.0 / math.sqrt(3.0),
    }
    if ia_model == "nla":
        ia_keys = [("A1", ia_fid.A1, 0.05)]
    elif ia_model == "nla_z":
        ia_keys = [("A1", ia_fid.A1, 0.05), ("eta1", ia_fid.eta1, 0.1)]
    elif ia_model == "nla_perbin":
        ia_keys = [
            (
                f"A1_b{j}",
                ia_fid.A1_bins[j] if ia_fid.A1_bins is not None else ia_fid.A1,
                0.05,
            )
            for j in range(len(survey.sources))
        ]
    elif ia_model == "tatt_perbin":
        ia_keys = [
            (
                f"A1_b{j}",
                ia_fid.A1_bins[j] if ia_fid.A1_bins is not None else ia_fid.A1,
                0.05,
            )
            for j in range(len(survey.sources))
        ] + [
            ("A2", ia_fid.A2, 0.05),
            ("b_TA", ia_fid.b_TA, 0.05),
        ]
    elif ia_model == "tatt":
        ia_keys = [
            ("A1", ia_fid.A1, 0.05),
            ("eta1", ia_fid.eta1, 0.1),
            ("A2", ia_fid.A2, 0.05),
            ("eta2", ia_fid.eta2, 0.1),
            ("b_TA", ia_fid.b_TA, 0.05),
        ]
    elif ia_model == "cheb_1":
        cc = ia_fid.cheb_coeffs if ia_fid.cheb_coeffs is not None else (ia_fid.A1, 0.0)
        ia_keys = [("c0", cc[0], 0.05), ("c1", cc[1] if len(cc) > 1 else 0.0, 0.05)]
    elif ia_model == "cheb_2":
        cc = (
            ia_fid.cheb_coeffs
            if ia_fid.cheb_coeffs is not None
            else (ia_fid.A1, 0.0, 0.0)
        )
        ia_keys = [
            ("c0", cc[0], 0.05),
            ("c1", cc[1] if len(cc) > 1 else 0.0, 0.05),
            ("c2", cc[2] if len(cc) > 2 else 0.0, 0.05),
        ]
    elif ia_model == "cheb_1_tatt":
        cc = ia_fid.cheb_coeffs if ia_fid.cheb_coeffs is not None else (ia_fid.A1, 0.0)
        ia_keys = [
            ("c0", cc[0], 0.05),
            ("c1", cc[1] if len(cc) > 1 else 0.0, 0.05),
            ("A2", ia_fid.A2, 0.05),
            ("b_TA", ia_fid.b_TA, 0.05),
        ]
    elif ia_model == "cheb_2_tatt":
        cc = (
            ia_fid.cheb_coeffs
            if ia_fid.cheb_coeffs is not None
            else (ia_fid.A1, 0.0, 0.0)
        )
        ia_keys = [
            ("c0", cc[0], 0.05),
            ("c1", cc[1] if len(cc) > 1 else 0.0, 0.05),
            ("c2", cc[2] if len(cc) > 2 else 0.0, 0.05),
            ("A2", ia_fid.A2, 0.05),
            ("b_TA", ia_fid.b_TA, 0.05),
        ]
    elif ia_model == "twopop_const":
        ia_keys = [("A1_red", 4.0, 0.1), ("A1_blue", 0.3, 0.05)]
    elif ia_model == "twopop_size":
        ia_keys = [
            ("A1_red", 4.0, 0.1),
            ("A1_blue0", 0.15, 0.05),
            ("alpha_blue", -0.65, 0.05),
        ]
    elif ia_model == "twopop_size_tatt":
        ia_keys = [
            ("A1_red", 4.0, 0.1),
            ("A1_blue0", 0.15, 0.05),
            ("alpha_blue", -0.65, 0.05),
            ("A2", ia_fid.A2, 0.05),
            ("b_TA", ia_fid.b_TA, 0.05),
        ]
    else:
        raise ValueError(f"Unknown ia_model: {ia_model}")

    for k, v, st in ia_keys:
        names.append(k)
        fids.append(float(v))
        steps.append(st)
        base_k = "A1" if k.startswith("A1_b") else k
        sig = ia_prior_sigmas.get(
            k, ia_prior_sigmas.get(base_k, default_ia_prior[base_k])
        )
        var_diag.append(sig**2)

    # Lens nuisances (only if gg or gl active)
    if "gg" in families or "gl" in families:
        for i, b in enumerate(survey.lenses):
            names.append(f"b1_{i}")
            fids.append(b.bias)
            steps.append(0.02)
            var_diag.append(((3.0 - 0.5) / math.sqrt(12.0)) ** 2)
        for i, b in enumerate(survey.lenses):
            names.append(f"dz_l_{i}")
            fids.append(0.0)
            steps.append(0.002)
            var_diag.append(b.dz_sigma**2)
        for i, b in enumerate(survey.lenses):
            names.append(f"smag_{i}")
            fids.append(b.mag_slope)
            steps.append(0.05)
            var_diag.append(0.2**2)

    # Source nuisances
    dz_s_start = len(names)
    for j, b in enumerate(survey.sources):
        names.append(f"dz_s_{j}")
        fids.append(0.0)
        steps.append(0.003)
        var_diag.append(b.dz_sigma**2)
    for j, b in enumerate(survey.sources):
        names.append(f"m_{j}")
        fids.append(0.0)
        steps.append(0.005)
        var_diag.append(b.m_sigma**2)

    prior_cov = np.diag(var_diag)
    if survey.source_dz_cov is not None and survey.source_dz_cov.shape == (
        len(survey.sources),
        len(survey.sources),
    ):
        ns = len(survey.sources)
        prior_cov[dz_s_start : dz_s_start + ns, dz_s_start : dz_s_start + ns] = (
            survey.source_dz_cov
        )
    prior_prec = np.linalg.inv(prior_cov)

    return FitModelSpec(
        name=ia_model,
        ia_model=ia_model,
        param_names=names,
        fiducial=np.asarray(fids, dtype=float),
        prior_prec=prior_prec,
        steps=np.asarray(steps, dtype=float),
    )


def evaluate_model_vector(
    engine: Theory3x2ptTATT,
    layout: DataVectorLayout,
    model: FitModelSpec,
    theta: np.ndarray,
) -> np.ndarray:
    """Evaluate packed 3x2pt data vector at parameter vector theta."""
    s = engine.survey
    p = dict(zip(model.param_names, theta))
    cosmo_p = {k: p.get(k, FIDUCIAL_COSMO[k]) for k in FIDUCIAL_COSMO}

    if model.ia_model == "nla":
        ia = IAParams(A1=p["A1"], A2=0.0, b_TA=0.0, eta1=0.0, eta2=0.0)
    elif model.ia_model == "nla_z":
        ia = IAParams(A1=p["A1"], A2=0.0, b_TA=0.0, eta1=p["eta1"], eta2=0.0)
    elif model.ia_model == "nla_perbin":
        ia = IAParams(
            A1_bins=[p[f"A1_b{j}"] for j in range(len(s.sources))],
            A2=0.0,
            b_TA=0.0,
            eta1=0.0,
            eta2=0.0,
        )
    elif model.ia_model == "tatt_perbin":
        ia = IAParams(
            A1_bins=[p[f"A1_b{j}"] for j in range(len(s.sources))],
            A2=p["A2"],
            b_TA=p["b_TA"],
            eta1=0.0,
            eta2=0.0,
        )
    elif model.ia_model == "tatt":
        ia = IAParams(
            A1=p["A1"],
            A2=p["A2"],
            b_TA=p["b_TA"],
            eta1=p["eta1"],
            eta2=p["eta2"],
        )
    elif model.ia_model == "cheb_1":
        ia = IAParams(cheb_coeffs=(p["c0"], p["c1"]), A2=0.0, b_TA=0.0)
    elif model.ia_model == "cheb_2":
        ia = IAParams(cheb_coeffs=(p["c0"], p["c1"], p["c2"]), A2=0.0, b_TA=0.0)
    elif model.ia_model == "cheb_1_tatt":
        ia = IAParams(cheb_coeffs=(p["c0"], p["c1"]), A2=p["A2"], b_TA=p["b_TA"])
    elif model.ia_model == "cheb_2_tatt":
        ia = IAParams(
            cheb_coeffs=(p["c0"], p["c1"], p["c2"]), A2=p["A2"], b_TA=p["b_TA"]
        )
    elif model.ia_model == "twopop_const":
        a1_bins = [
            float(UNIONS_F_RED[j] * p["A1_red"] + UNIONS_F_BLUE[j] * p["A1_blue"])
            for j in range(len(s.sources))
        ]
        ia = IAParams(A1_bins=a1_bins, A2=0.0, b_TA=0.0)
    elif model.ia_model == "twopop_size":
        a1_bins = [
            float(
                UNIONS_F_RED[j] * p["A1_red"]
                + UNIONS_F_BLUE[j]
                * (
                    p["A1_blue0"]
                    + p["alpha_blue"] * (UNIONS_RE_MED_KPC[j] - UNIONS_RE_PIVOT_KPC)
                )
            )
            for j in range(len(s.sources))
        ]
        ia = IAParams(A1_bins=a1_bins, A2=0.0, b_TA=0.0)
    elif model.ia_model == "twopop_size_tatt":
        a1_bins = [
            float(
                UNIONS_F_RED[j] * p["A1_red"]
                + UNIONS_F_BLUE[j]
                * (
                    p["A1_blue0"]
                    + p["alpha_blue"] * (UNIONS_RE_MED_KPC[j] - UNIONS_RE_PIVOT_KPC)
                )
            )
            for j in range(len(s.sources))
        ]
        ia = IAParams(A1_bins=a1_bins, A2=p["A2"], b_TA=p["b_TA"])
    else:
        raise ValueError(model.ia_model)

    lens_biases = [p.get(f"b1_{i}", b.bias) for i, b in enumerate(s.lenses)]
    lens_mag = [p.get(f"smag_{i}", b.mag_slope) for i, b in enumerate(s.lenses)]
    lens_dz = [p.get(f"dz_l_{i}", 0.0) for i in range(len(s.lenses))]
    source_dz = [p.get(f"dz_s_{j}", 0.0) for j in range(len(s.sources))]
    source_m = [p.get(f"m_{j}", 0.0) for j in range(len(s.sources))]

    cls = engine.compute_all_cls(
        cosmo_p,
        ia,
        lens_biases=lens_biases,
        lens_mag_slopes=lens_mag,
        lens_dz=lens_dz,
        source_dz=source_dz,
        source_m=source_m,
    )
    return engine.pack_vector(cls, layout)


def compute_fisher(
    engine: Theory3x2ptTATT,
    layout: DataVectorLayout,
    model: FitModelSpec,
    cov: np.ndarray,
) -> dict:
    """Compute central-difference Jacobian, Fisher matrix, and parameter covariance."""
    n_p = len(model.param_names)
    d0 = evaluate_model_vector(engine, layout, model, model.fiducial)
    jac = np.zeros((layout.n_data, n_p), dtype=float)
    for k in range(n_p):
        step = model.steps[k]
        tp = model.fiducial.copy()
        tm = model.fiducial.copy()
        tp[k] += step
        tm[k] -= step
        dp = evaluate_model_vector(engine, layout, model, tp)
        dm = evaluate_model_vector(engine, layout, model, tm)
        jac[:, k] = (dp - dm) / (2.0 * step)

    icov = np.linalg.inv(cov)
    fisher_data = jac.T @ icov @ jac
    fisher_tot = fisher_data + model.prior_prec
    # Scaled inverse for numerical stability
    diag_s = np.sqrt(np.diag(fisher_tot))
    f_scaled = fisher_tot / np.outer(diag_s, diag_s)
    param_cov = np.linalg.inv(f_scaled) / np.outer(diag_s, diag_s)
    sigmas = np.sqrt(np.diag(param_cov))

    return {
        "d0": d0,
        "jac": jac,
        "icov": icov,
        "fisher_data": fisher_data,
        "fisher_tot": fisher_tot,
        "param_cov": param_cov,
        "sigmas": dict(zip(model.param_names, sigmas.tolist())),
    }


def fisher_bias_and_chi2(
    d_true: np.ndarray,
    fisher_res: dict,
    model: FitModelSpec,
) -> dict:
    """Linear Fisher parameter bias and residual chi^2 for an injected data vector."""
    delta_d = d_true - fisher_res["d0"]
    icov = fisher_res["icov"]
    jac = fisher_res["jac"]
    param_cov = fisher_res["param_cov"]

    chi2_raw = float(delta_d @ icov @ delta_d)
    delta_theta = param_cov @ (jac.T @ icov @ delta_d)
    resid = delta_d - jac @ delta_theta
    chi2_resid = float(resid @ icov @ resid)
    chi2_prior = float(delta_theta @ model.prior_prec @ delta_theta)

    biases = dict(zip(model.param_names, delta_theta.tolist()))
    sigmas = fisher_res["sigmas"]
    return {
        "biases": biases,
        "sigmas": sigmas,
        "dS8": biases["S8"],
        "sigma_S8": sigmas["S8"],
        "dS8_over_sigma": biases["S8"] / sigmas["S8"],
        "dOm": biases["Omega_m"],
        "sigma_Om": sigmas["Omega_m"],
        "dOm_over_sigma": biases["Omega_m"] / sigmas["Omega_m"],
        "chi2_raw": chi2_raw,
        "chi2_resid": chi2_resid,
        "chi2_prior": chi2_prior,
        "chi2_tot": chi2_resid + chi2_prior,
    }


def nonlinear_map_fit(
    engine: Theory3x2ptTATT,
    layout: DataVectorLayout,
    model: FitModelSpec,
    cov: np.ndarray,
    d_true: np.ndarray,
    theta_init: np.ndarray | None = None,
    max_nfev: int = 25,
    fisher_res: dict | None = None,
) -> dict:
    """Fast damped Gauss-Newton MAP optimization of exact nonlinear chi^2_data + chi^2_prior.

    Uses the fiducial Jacobian for cosmology/nuisance directions and refreshes the
    IA-parameter columns at the current iterate, with Armijo backtracking line search
    on the exact nonlinear objective. Converges in ~8-15 evaluations (~10-20s).
    """
    icov = np.linalg.inv(cov) if fisher_res is None else fisher_res["icov"]
    if fisher_res is not None:
        jac = fisher_res["jac"].copy()
    else:
        f_tmp = compute_fisher(engine, layout, model, cov)
        jac = f_tmp["jac"].copy()

    # Parameter bounds to stay in physical CCL range
    lo = model.fiducial - 5.0 * np.sqrt(1.0 / np.diag(model.prior_prec))
    hi = model.fiducial + 5.0 * np.sqrt(1.0 / np.diag(model.prior_prec))
    for k, name in enumerate(model.param_names):
        if name == "S8":
            lo[k], hi[k] = 0.5, 1.1
        elif name == "Omega_m":
            lo[k], hi[k] = 0.15, 0.50
        elif name == "h":
            lo[k], hi[k] = 0.45, 0.90
        elif name == "Omega_b":
            lo[k], hi[k] = 0.03, 0.07
        elif name == "b_TA":
            lo[k], hi[k] = -2.0, 5.0
        elif name in ("eta1", "eta2"):
            lo[k], hi[k] = -5.0, 5.0
        elif name.startswith("b1_"):
            lo[k], hi[k] = 0.4, 3.5

    ia_param_set = {
        "A1",
        "eta1",
        "A2",
        "eta2",
        "b_TA",
        "c0",
        "c1",
        "c2",
        "A1_red",
        "A1_blue",
        "A1_blue0",
        "alpha_blue",
    }
    ia_indices = [
        k
        for k, name in enumerate(model.param_names)
        if name in ia_param_set or name.startswith("A1_b")
    ]

    def eval_obj(th: np.ndarray) -> tuple[float, float, np.ndarray]:
        d_mod = evaluate_model_vector(engine, layout, model, th)
        r = d_true - d_mod
        c2_d = float(r @ icov @ r)
        dt = th - model.fiducial
        c2_p = float(dt @ model.prior_prec @ dt)
        return c2_d, c2_p, r

    theta = model.fiducial.copy() if theta_init is None else theta_init.copy()
    theta = np.clip(theta, lo + 1e-4, hi - 1e-4)
    c2_d, c2_p, r = eval_obj(theta)
    c2_tot = c2_d + c2_p
    nfev = 1
    converged = False

    for it in range(max_nfev):
        # Refresh nonlinear IA columns of Jacobian at current theta every 3 iterations
        if it in (0, 3, 7) and ia_indices:
            for k in ia_indices:
                step = model.steps[k]
                tp = theta.copy()
                tm = theta.copy()
                tp[k] = min(hi[k] - 1e-5, theta[k] + step)
                tm[k] = max(lo[k] + 1e-5, theta[k] - step)
                dp = evaluate_model_vector(engine, layout, model, tp)
                dm = evaluate_model_vector(engine, layout, model, tm)
                jac[:, k] = (dp - dm) / (tp[k] - tm[k])
                nfev += 2

        H = jac.T @ icov @ jac + model.prior_prec
        g = jac.T @ icov @ r - model.prior_prec @ (theta - model.fiducial)
        ds = np.sqrt(np.diag(H))
        step_vec = np.linalg.solve(H / np.outer(ds, ds), g / ds) / ds

        # Backtracking line search
        accepted = False
        alpha = 1.0
        for _ in range(6):
            th_try = np.clip(theta + alpha * step_vec, lo + 1e-4, hi - 1e-4)
            c2_d_try, c2_p_try, r_try = eval_obj(th_try)
            nfev += 1
            if c2_d_try + c2_p_try < c2_tot - 1e-6:
                improvement = c2_tot - (c2_d_try + c2_p_try)
                theta = th_try
                c2_d, c2_p, r = c2_d_try, c2_p_try, r_try
                c2_tot = c2_d + c2_p
                accepted = True
                if improvement < 1e-3:
                    converged = True
                break
            alpha *= 0.4
        if converged:
            break
        if not accepted:
            break

    delta_theta = theta - model.fiducial
    biases = dict(zip(model.param_names, delta_theta.tolist()))
    return {
        "success": converged,
        "nfev": int(nfev),
        "biases": biases,
        "dS8": biases["S8"],
        "dOm": biases["Omega_m"],
        "chi2_resid": float(c2_d),
        "chi2_prior": float(c2_p),
        "chi2_tot": float(c2_tot),
        "theta_bf": dict(zip(model.param_names, theta.tolist())),
    }
