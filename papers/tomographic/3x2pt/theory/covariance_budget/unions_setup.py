"""Shared UNIONS v2 x LSx v0.92 survey specification and cosmology loader.

Matches `papers/tomographic/3x2pt/config/unions_v2_lsx.yaml` and the exported
UNIONS v2 source n(z) + LSx v0.92 lens n(z) distributions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyccl as ccl

# Default forecast n(z) data location (overridable via arguments)
DEFAULT_FORECASTS_NZ = Path(__file__).resolve().parents[1] / "data" / "nz"
DEFAULT_SOURCE_NZ = DEFAULT_FORECASTS_NZ / "source_unions_v2_4bin.json"
DEFAULT_LENS_NZ = DEFAULT_FORECASTS_NZ / "lens_lsx_v092_5bin.json"

FULL_SKY_DEG2 = 41252.96124941928
ARCMIN2_PER_SR = (180.0 * 60.0 / np.pi) ** 2

# Fiducial cosmology from config/unions_v2_lsx.yaml
FIDUCIAL_COSMO = {
    "logA": 3.044,
    "omch2": 0.12057,
    "ombh2": 0.0219961,
    "h": 0.67,
    "n_s": 0.96,
    "HMCode_logT_AGN": 7.7,
    "m_nu": 0.06,
    "A_IA": 0.83,
    "eta_IA": 0.0,
    "ia_z_pivot": 0.62,
}

# Survey footprint areas (deg^2)
AREA_SOURCE_DEG2 = 4800.0  # UNIONS v2 tomographic source footprint (~4,800-5,000 deg^2)
AREA_LENS_DEG2 = 4099.28  # LSx v0.92 x UNIONS v2 overlap (3633.0 + 464.6 + 1.7 deg^2)

# Active 3x2pt pairs from config/unions_v2_lsx.yaml
# 5 GG autos, 12 GL pairs (lens in front of source), 10 LL pairs = 27 active spectra
LENS_SOURCE_PAIRS = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 1),
    (1, 2),
    (1, 3),
    (2, 2),
    (2, 3),
    (3, 2),
    (3, 3),
    (4, 3),
]

SCALE_CUTS = {
    "first": {
        "shear": (300.0, 1600.0),
        "lens_ell_min": 20.0,
        "k_max_GG": 0.20,
        "k_max_GL": 0.15,
    },
    "mid": {
        "shear": (100.0, 1600.0),
        "lens_ell_min": 20.0,
        "k_max_GG": 0.20,
        "k_max_GL": 0.15,
    },
    "wide": {
        "shear": (20.0, 2000.0),
        "lens_ell_min": 20.0,
        "k_max_GG": 0.20,
        "k_max_GL": 0.15,
    },
}

# Prior widths from config/unions_v2_lsx.yaml (flat -> (max - min) / sqrt(12))
PRIOR_SIGMAS = {
    "logA": (3.664 - 1.609) / np.sqrt(12.0),
    "omch2": (0.2 - 0.085) / np.sqrt(12.0),
    "ombh2": 0.00055,
    "h": (0.91 - 0.4) / np.sqrt(12.0),
    "n_s": 0.042,
    "HMCode_logT_AGN": (8.5 - 7.3) / np.sqrt(12.0),
    "A_IA": 0.78,
    "eta_IA": (5.0 - (-5.0)) / np.sqrt(12.0),
    "bias": (3.0 - 0.5) / np.sqrt(12.0),
    "dz_G": 0.008,
    "dz_L": 0.024,
    "m": 0.01,
}


@dataclass
class SurveyData:
    z: np.ndarray
    nz_lens: list[np.ndarray]  # 5 unit-normalized lens n(z)
    nz_source: list[np.ndarray]  # 4 unit-normalized source n(z)
    n_eff_lens: np.ndarray  # arcmin^-2 per lens bin
    n_eff_source: np.ndarray  # arcmin^-2 per source bin
    sigma_e: np.ndarray  # per-component ellipticity dispersion per source bin
    bias_lens: np.ndarray  # linear galaxy bias per lens bin
    mean_z_lens: np.ndarray
    mean_z_source: np.ndarray
    area_lens_deg2: float = AREA_LENS_DEG2
    area_source_deg2: float = AREA_SOURCE_DEG2

    @property
    def n_lens(self) -> int:
        return len(self.nz_lens)

    @property
    def n_source(self) -> int:
        return len(self.nz_source)

    @property
    def f_sky_lens(self) -> float:
        return self.area_lens_deg2 / FULL_SKY_DEG2

    @property
    def f_sky_source(self) -> float:
        return self.area_source_deg2 / FULL_SKY_DEG2

    @property
    def pairs(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for i in range(self.n_lens):
            out.append((f"g{i}", f"g{i}"))
        for i, j in LENS_SOURCE_PAIRS:
            out.append((f"g{i}", f"l{j}"))
        for i in range(self.n_source):
            for j in range(i, self.n_source):
                out.append((f"l{i}", f"l{j}"))
        return out

    def pair_family(self, pair: tuple[str, str]) -> str:
        a, b = pair
        k = a[0] + b[0]
        return {"gg": "GG", "gl": "GL", "ll": "LL"}[k]

    def noise_power(self, field: str) -> float:
        """White shot/shape noise N_ell (steradians)."""
        idx = int(field[1:])
        if field[0] == "g":
            return 1.0 / (self.n_eff_lens[idx] * ARCMIN2_PER_SR)
        return (self.sigma_e[idx] ** 2) / (self.n_eff_source[idx] * ARCMIN2_PER_SR)

    def pair_fsky(self, pair: tuple[str, str]) -> float:
        fam = self.pair_family(pair)
        return self.f_sky_source if fam == "LL" else self.f_sky_lens


def load_survey(
    source_path: Path = DEFAULT_SOURCE_NZ,
    lens_path: Path = DEFAULT_LENS_NZ,
    area_source_deg2: float = AREA_SOURCE_DEG2,
    area_lens_deg2: float = AREA_LENS_DEG2,
) -> SurveyData:
    """Load UNIONS v2 source and LSx v0.92 lens redshift distributions."""
    src = json.loads(Path(source_path).read_text())
    lns = json.loads(Path(lens_path).read_text())

    z_s = np.asarray(src["z"], dtype=float)
    z_l = np.asarray(lns["z"], dtype=float)
    # Common z grid up to z=3.0
    z = z_s.copy()

    _trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    nz_source = []
    n_eff_source = []
    sigma_e = []
    mean_z_source = []
    n_tot_s = float(src["n_eff_total_arcmin2"])
    for b in src["bins"]:
        nz = np.asarray(b["nz"], dtype=float)
        nz = np.clip(nz, 0.0, None)
        nz /= _trapz(nz, z)
        nz_source.append(nz)
        n_eff_source.append(n_tot_s * float(b["frac"]))
        sigma_e.append(float(b["sigma_e"]))
        mean_z_source.append(float(_trapz(z * nz, z)))

    nz_lens = []
    n_eff_lens = []
    bias_lens = []
    mean_z_lens = []
    n_tot_l = float(lns["n_eff_total_arcmin2"])
    for b in lns["bins"]:
        nz_raw = np.asarray(b["nz"], dtype=float)
        nz = np.interp(z, z_l, nz_raw, left=0.0, right=0.0)
        nz = np.clip(nz, 0.0, None)
        nz /= _trapz(nz, z)
        nz_lens.append(nz)
        n_eff_lens.append(n_tot_l * float(b["frac"]))
        bias_lens.append(float(b["bias"]))
        mean_z_lens.append(float(_trapz(z * nz, z)))

    return SurveyData(
        z=z,
        nz_lens=nz_lens,
        nz_source=nz_source,
        n_eff_lens=np.asarray(n_eff_lens),
        n_eff_source=np.asarray(n_eff_source),
        sigma_e=np.asarray(sigma_e),
        bias_lens=np.asarray(bias_lens),
        mean_z_lens=np.asarray(mean_z_lens),
        mean_z_source=np.asarray(mean_z_source),
        area_lens_deg2=area_lens_deg2,
        area_source_deg2=area_source_deg2,
    )


def make_cosmo(
    params: dict | None = None, logT_AGN: float | None = None
) -> ccl.Cosmology:
    """Construct pyccl Cosmology with CAMB + HMCode2020_feedback."""
    p = dict(FIDUCIAL_COSMO)
    if params is not None:
        p.update(params)
    t_agn = p["HMCode_logT_AGN"] if logT_AGN is None else logT_AGN
    return ccl.Cosmology(
        Omega_c=p["omch2"] / p["h"] ** 2,
        Omega_b=p["ombh2"] / p["h"] ** 2,
        h=p["h"],
        n_s=p["n_s"],
        A_s=1e-10 * np.exp(p["logA"]),
        m_nu=p["m_nu"],
        mass_split="single",
        transfer_function="boltzmann_camb",
        matter_power_spectrum="camb",
        extra_parameters={
            "camb": {
                "halofit_version": "mead2020_feedback",
                "HMCode_logT_AGN": float(t_agn),
                "kmax": 10.0,
            }
        },
    )


def fast_angular_cl(
    cosmo: ccl.Cosmology,
    t1: ccl.Tracer,
    t2: ccl.Tracer,
    ell: np.ndarray,
    p_of_k_a=None,
    n_nodes: int = 80,
) -> np.ndarray:
    """Evaluate smooth Limber C_ell on log-spaced nodes and cubic-spline to integer ell."""
    from scipy.interpolate import CubicSpline

    lmax = float(ell[-1])
    nodes = np.unique(
        np.concatenate([np.arange(2.0, 25.0, 2.0), np.geomspace(25.0, lmax, n_nodes)])
    )
    cl_n = ccl.angular_cl(cosmo, t1, t2, nodes, p_of_k_a=p_of_k_a)
    sp = CubicSpline(np.log(nodes), cl_n)
    out = np.zeros_like(ell, dtype=float)
    valid = ell >= 2.0
    out[valid] = sp(np.log(ell[valid]))
    return out


def build_tracers(
    cosmo: ccl.Cosmology,
    survey: SurveyData,
    params: dict | None = None,
) -> dict[str, ccl.Tracer]:
    """Build pyccl NumberCountsTracer (lenses) and WeakLensingTracer (sources)."""
    p = dict(FIDUCIAL_COSMO)
    if params is not None:
        p.update(params)

    z = survey.z
    pivot = p["ia_z_pivot"]
    ia_amp = p["A_IA"] * ((1.0 + z) / (1.0 + pivot)) ** p["eta_IA"]

    tracers: dict[str, ccl.Tracer] = {}
    for i in range(survey.n_lens):
        dz = p.get(f"dz_G_{i}", 0.0)
        b_i = p.get(f"bias_{i}", survey.bias_lens[i])
        nz_shift = np.interp(z - dz, z, survey.nz_lens[i], left=0.0, right=0.0)
        tracers[f"g{i}"] = ccl.NumberCountsTracer(
            cosmo,
            has_rsd=False,
            dndz=(z, nz_shift),
            bias=(z, np.full_like(z, b_i)),
        )
    for j in range(survey.n_source):
        dz = p.get(f"dz_L_{j}", 0.0)
        nz_shift = np.interp(z - dz, z, survey.nz_source[j], left=0.0, right=0.0)
        tracers[f"l{j}"] = ccl.WeakLensingTracer(
            cosmo,
            dndz=(z, nz_shift),
            ia_bias=(z, ia_amp),
        )
    return tracers


def make_bandpowers(ell_min: int = 10, ell_max: int = 2000, n_bands: int = 40):
    """Uniform in sqrt(ell), (2l+1)-weighted bandpowers (matches unions_v2_lsx.yaml)."""
    edges = np.round(
        np.linspace(np.sqrt(ell_min), np.sqrt(ell_max), n_bands + 1) ** 2
    ).astype(int)
    edges[0] = ell_min
    edges[-1] = ell_max + 1
    ell = np.arange(ell_max + 1, dtype=float)
    B = np.zeros((n_bands, ell_max + 1), dtype=float)
    ell_eff = np.zeros(n_bands, dtype=float)
    d_ell = np.zeros(n_bands, dtype=float)
    for b in range(n_bands):
        lo, hi = edges[b], edges[b + 1]
        ls = ell[lo:hi]
        w = 2.0 * ls + 1.0
        B[b, lo:hi] = w / np.sum(w)
        ell_eff[b] = float(np.sum(w * ls) / np.sum(w))
        d_ell[b] = float(hi - lo)
    return edges, B, ell_eff, d_ell


def scale_cut_mask(
    survey: SurveyData,
    cosmo: ccl.Cosmology,
    ell_eff: np.ndarray,
    cut_name: str = "mid",
    families: tuple[str, ...] = ("GG", "GL", "LL"),
) -> np.ndarray:
    """Boolean mask of length (n_pairs * n_bands) for the active data vector."""
    cut = SCALE_CUTS[cut_name]
    h = cosmo["h"]
    chi_lens = np.array(
        [
            ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + zm))
            for zm in survey.mean_z_lens
        ]
    )  # Mpc
    mask_list = []
    for a, b in survey.pairs:
        fam = survey.pair_family((a, b))
        if fam not in families:
            mask_list.append(np.zeros(len(ell_eff), dtype=bool))
            continue
        if fam == "LL":
            lo, hi = cut["shear"]
            m = (ell_eff >= lo) & (ell_eff <= hi)
        elif fam == "GG":
            idx = int(a[1:])
            ell_max_i = cut["k_max_GG"] * h * chi_lens[idx]
            m = (ell_eff >= cut["lens_ell_min"]) & (ell_eff <= ell_max_i)
        else:  # GL
            idx = int(a[1:])
            ell_max_i = cut["k_max_GL"] * h * chi_lens[idx]
            m = (ell_eff >= cut["lens_ell_min"]) & (ell_eff <= ell_max_i)
        mask_list.append(m)
    return np.concatenate(mask_list)
