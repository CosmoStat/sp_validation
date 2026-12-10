"""Weak-lensing theory predictions and the analysis cosmology point.

``sp_validation`` owns all UNIONS analysis theory and cosmology calculations.
This module provides:

- :class:`AnalysisCosmology` and :func:`load_analysis_cosmology`: the single
  canonical cosmology point (``analysis_cosmology.json``, defaulting to Planck
  2018 with HMCode2020 ``logT_AGN = 7.8`` and zero IA) shared across
  covariances, mocks, and diagnostics. Kept strictly separate from the frozen
  blind reference in :func:`sp_validation.blinding.fiducial`.
- :func:`cosmology`: cached ``pyccl.Cosmology`` on the CAMB HMCode2020-feedback
  route used across UNIONS.
- :func:`xi_pm` and :func:`c_ell`: array-in weak-lensing theory predictions.
- :func:`shear`: SACC-level cosmic-shear prediction (``xi_plus``, ``xi_minus``,
  windowed ``cl_ee``, zeros for ``cl_bb`` / ``cl_eb``).

At import time this module uses only the Python standard library, so host
Snakemake processes can load ``analysis_cosmology.json`` without importing
``pyccl`` or ``camb``.
"""

from __future__ import annotations

import atexit
import dataclasses
import functools
import itertools
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# Planck 2018 Paper VI, Table 2 (TT,TE,EE+lowE+lensing+BAO)
PLANCK18: dict[str, float] = {
    "Omega_m": 0.30966,
    "Omega_b": 0.04897,
    "h": 0.6766,
    "n_s": 0.9665,
    "sigma_8": 0.8102,
    "m_nu": 0.06,
    "w0": -1.0,
    "wa": 0.0,
}

DEFAULT_LOGT_AGN = 7.8
DEFAULT_Z_PIVOT_IA = 0.62
DEFAULT_ANALYSIS_COSMOLOGY_PATH = (
    Path(__file__).parents[2] / "config" / "analysis_cosmology.json"
)
_SCHEMA_VERSION = 1
_VALID_KINDS = ("initial_reference", "blinded_bestfit")
_COSMOLOGY_KEYS = (
    "Omega_m",
    "Omega_b",
    "h",
    "n_s",
    "sigma_8",
    "m_nu",
    "w0",
    "wa",
    "logT_AGN",
)
_LEGACY_ALIASES = {"sig8": "sigma_8", "ns": "n_s", "mnu": "m_nu"}


@dataclasses.dataclass(frozen=True)
class AnalysisCosmology:
    """Single canonical cosmology + IA point with provenance."""

    Omega_m: float = PLANCK18["Omega_m"]
    Omega_b: float = PLANCK18["Omega_b"]
    h: float = PLANCK18["h"]
    n_s: float = PLANCK18["n_s"]
    sigma_8: float = PLANCK18["sigma_8"]
    m_nu: float = PLANCK18["m_nu"]
    w0: float = PLANCK18["w0"]
    wa: float = PLANCK18["wa"]
    logT_AGN: float = DEFAULT_LOGT_AGN
    A_IA: float = 0.0
    eta_IA: float = 0.0
    z_pivot_IA: float = DEFAULT_Z_PIVOT_IA
    kind: str = "initial_reference"
    blind: str | None = None
    iteration: int = 0
    converged: bool = False
    source: str = (
        "Planck 2018 Table 2 (TT,TE,EE+lowE+lensing+BAO); "
        f"HMCode2020 logT_AGN={DEFAULT_LOGT_AGN}"
    )
    source_sacc_sha256: str | None = None
    max_shift_sigma: float | None = None
    schema_version: int = _SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != _SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported analysis_cosmology schema_version: {self.schema_version}"
            )
        if self.kind not in _VALID_KINDS:
            raise ValueError(
                f"analysis_cosmology kind must be one of {_VALID_KINDS}, "
                f"got {self.kind!r}"
            )

    @property
    def S8(self) -> float:
        """Lensing amplitude parameter ``sigma_8 * sqrt(Omega_m / 0.3)``."""
        return float(self.sigma_8 * math.sqrt(self.Omega_m / 0.3))

    @classmethod
    def planck18(cls, **overrides: Any) -> AnalysisCosmology:
        """Initial UNIONS reference point (Planck 2018, ``logT_AGN = 7.8``, no IA)."""
        return cls(**overrides)

    def to_params(self) -> dict[str, float]:
        """Flat parameter dict for :func:`cosmology`, :func:`xi_pm`, :func:`c_ell`, :func:`shear`."""
        return {
            "S8": self.S8,
            "Omega_m": float(self.Omega_m),
            "Omega_b": float(self.Omega_b),
            "h": float(self.h),
            "n_s": float(self.n_s),
            "m_nu": float(self.m_nu),
            "w0": float(self.w0),
            "wa": float(self.wa),
            "logT_AGN": float(self.logT_AGN),
            "A_IA": float(self.A_IA),
            "eta_IA": float(self.eta_IA),
            "z_pivot_IA": float(self.z_pivot_IA),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the canonical ``analysis_cosmology.json`` structure."""
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "blind": self.blind,
            "iteration": self.iteration,
            "converged": self.converged,
            "source": self.source,
            "cosmology": {k: float(getattr(self, k)) for k in _COSMOLOGY_KEYS},
            "nuisance": {
                "A_IA": float(self.A_IA),
                "eta_IA": float(self.eta_IA),
                "z_pivot_IA": float(self.z_pivot_IA),
            },
        }
        if self.source_sacc_sha256 is not None:
            out["source_sacc_sha256"] = self.source_sacc_sha256
        if self.max_shift_sigma is not None:
            out["max_shift_sigma"] = float(self.max_shift_sigma)
        return out

    def save(self, path: str | Path) -> Path:
        """Write ``analysis_cosmology.json`` to ``path``."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return target

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AnalysisCosmology:
        """Parse a canonical ``analysis_cosmology.json`` mapping."""
        if "cosmology" not in data or not isinstance(data["cosmology"], Mapping):
            raise ValueError(
                "analysis_cosmology.json must contain a 'cosmology' object"
            )
        cosmo = dict(data["cosmology"])
        nuisance = dict(data.get("nuisance") or {})
        omega_m = float(cosmo["Omega_m"])
        sigma_8 = _resolve_sigma8(cosmo, omega_m)
        return cls(
            Omega_m=omega_m,
            Omega_b=float(cosmo["Omega_b"]),
            h=float(cosmo["h"]),
            n_s=float(cosmo["n_s"]),
            sigma_8=sigma_8,
            m_nu=float(cosmo.get("m_nu", PLANCK18["m_nu"])),
            w0=float(cosmo.get("w0", PLANCK18["w0"])),
            wa=float(cosmo.get("wa", PLANCK18["wa"])),
            logT_AGN=float(cosmo.get("logT_AGN", DEFAULT_LOGT_AGN)),
            A_IA=float(nuisance.get("A_IA", 0.0)),
            eta_IA=float(nuisance.get("eta_IA", 0.0)),
            z_pivot_IA=float(nuisance.get("z_pivot_IA", DEFAULT_Z_PIVOT_IA)),
            kind=str(data.get("kind", "initial_reference")),
            blind=data.get("blind"),
            iteration=int(data.get("iteration", 0)),
            converged=bool(data.get("converged", False)),
            source=str(data.get("source", "")),
            source_sacc_sha256=data.get("source_sacc_sha256"),
            max_shift_sigma=(
                None
                if data.get("max_shift_sigma") is None
                else float(data["max_shift_sigma"])
            ),
            schema_version=int(data.get("schema_version", _SCHEMA_VERSION)),
        )


def load_analysis_cosmology(path: str | Path | None = None) -> AnalysisCosmology:
    """Load ``analysis_cosmology.json``, defaulting to Planck 2018 (``logT_AGN=7.8``)."""
    if path is not None:
        return AnalysisCosmology.from_dict(json.loads(Path(path).read_text()))
    if DEFAULT_ANALYSIS_COSMOLOGY_PATH.exists():
        return AnalysisCosmology.from_dict(
            json.loads(DEFAULT_ANALYSIS_COSMOLOGY_PATH.read_text())
        )
    return AnalysisCosmology.planck18()


def _resolve_sigma8(params: Mapping[str, Any], omega_m: float) -> float:
    has_s8 = params.get("S8") is not None
    has_sigma8 = params.get("sigma_8") is not None
    if has_s8 and has_sigma8:
        s8 = float(params["S8"])
        sigma_8 = float(params["sigma_8"])
        expected_s8 = sigma_8 * math.sqrt(omega_m / 0.3)
        if abs(s8 - expected_s8) > 1e-6:
            raise ValueError(
                f"Inconsistent S8 ({s8}) and sigma_8 ({sigma_8}) for "
                f"Omega_m={omega_m} (expected S8={expected_s8:.6f})"
            )
        return sigma_8
    if has_s8:
        return float(params["S8"]) / math.sqrt(omega_m / 0.3)
    if has_sigma8:
        return float(params["sigma_8"])
    return PLANCK18["sigma_8"]


def normalize_params(
    params: AnalysisCosmology | Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Normalize cosmology inputs into the canonical flat parameter dictionary.

    Accepts ``None`` (loads :func:`load_analysis_cosmology`), an
    :class:`AnalysisCosmology`, a raw ``analysis_cosmology.json`` dict, or a
    flat parameter mapping (canonical keys or ``cosmo_val`` aliases ``sig8``,
    ``ns``, ``mnu``, and ``extra_params.camb.HMCode_logT_AGN``).
    """
    if params is None:
        return load_analysis_cosmology().to_params()
    if isinstance(params, AnalysisCosmology):
        return params.to_params()
    if not isinstance(params, Mapping):
        raise TypeError(
            "Expected plain cosmology parameters (dict or AnalysisCosmology), "
            f"got {type(params).__name__}"
        )
    if "cosmology" in params and isinstance(params["cosmology"], Mapping):
        return AnalysisCosmology.from_dict(params).to_params()

    flat: dict[str, Any] = {}
    for key, value in params.items():
        if value is None:
            continue
        canonical = _LEGACY_ALIASES.get(key, key)
        if canonical in flat and canonical != key:
            continue
        flat[canonical] = value

    if "logT_AGN" not in flat:
        camb_extra = (flat.get("extra_params") or {}).get("camb") or {}
        if "HMCode_logT_AGN" in camb_extra:
            flat["logT_AGN"] = camb_extra["HMCode_logT_AGN"]

    defaults = load_analysis_cosmology()
    omega_m = float(flat.get("Omega_m", defaults.Omega_m))
    has_s8 = "S8" in flat
    has_sigma8 = "sigma_8" in flat
    if has_s8 and not has_sigma8:
        s8 = float(flat["S8"])
    elif has_sigma8 and not has_s8:
        s8 = float(flat["sigma_8"]) * math.sqrt(omega_m / 0.3)
    elif has_s8 and has_sigma8:
        sigma_8 = _resolve_sigma8(flat, omega_m)
        s8 = sigma_8 * math.sqrt(omega_m / 0.3)
    else:
        s8 = defaults.sigma_8 * math.sqrt(omega_m / 0.3)

    return {
        "S8": s8,
        "Omega_m": omega_m,
        "Omega_b": float(flat.get("Omega_b", defaults.Omega_b)),
        "h": float(flat.get("h", defaults.h)),
        "n_s": float(flat.get("n_s", defaults.n_s)),
        "m_nu": float(flat.get("m_nu", defaults.m_nu)),
        "w0": float(flat.get("w0", defaults.w0)),
        "wa": float(flat.get("wa", defaults.wa)),
        "logT_AGN": float(flat.get("logT_AGN", defaults.logT_AGN)),
        "A_IA": float(flat.get("A_IA", defaults.A_IA)),
        "eta_IA": float(flat.get("eta_IA", defaults.eta_IA)),
        "z_pivot_IA": float(flat.get("z_pivot_IA", defaults.z_pivot_IA)),
    }


def onecovariance(
    params: AnalysisCosmology | Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """OneCovariance ``.ini`` values at ``params``, by section and key.

    The ``[cosmo]``, ``[IA]`` and ``[powspec evaluation]`` entries a
    OneCovariance run takes from the analysis cosmology; flat ΛCDM
    (``omega_de = 1 - Omega_m``) on HMCode2020 with feedback.
    """
    p = normalize_params(params)
    return {
        "cosmo": {
            "sigma8": p["S8"] / math.sqrt(p["Omega_m"] / 0.3),
            "h": p["h"],
            "omega_m": p["Omega_m"],
            "omega_b": p["Omega_b"],
            "omega_de": 1.0 - p["Omega_m"],
            "w0": p["w0"],
            "wa": p["wa"],
            "ns": p["n_s"],
            "m_nu": p["m_nu"],
        },
        "IA": {
            "A_IA": p["A_IA"],
            "eta_IA": p["eta_IA"],
            "z_pivot_IA": p["z_pivot_IA"],
        },
        "powspec evaluation": {
            "non_linear_model": "mead2020_feedback",
            "HMCode_logT_AGN": p["logT_AGN"],
        },
    }


# --------------------------------------------------------------------------- #
# Cosmology and weak-lensing predictions
# --------------------------------------------------------------------------- #
def _cosmology_tuple(
    params: AnalysisCosmology | Mapping[str, Any] | None,
) -> tuple[float, ...]:
    if isinstance(params, AnalysisCosmology):
        return (
            float(params.Omega_m),
            float(params.Omega_b),
            float(params.h),
            float(params.n_s),
            float(params.sigma_8),
            float(params.m_nu),
            float(params.w0),
            float(params.wa),
            float(params.logT_AGN),
        )
    p = normalize_params(params)
    omega_m = float(p["Omega_m"])
    if isinstance(params, Mapping) and "S8" not in params:
        raw_s8 = params.get("sigma_8", params.get("sig8"))
        sigma_8 = float(raw_s8) if raw_s8 is not None else _resolve_sigma8(p, omega_m)
    else:
        sigma_8 = _resolve_sigma8(p, omega_m)
    return (
        omega_m,
        float(p["Omega_b"]),
        float(p["h"]),
        float(p["n_s"]),
        sigma_8,
        float(p["m_nu"]),
        float(p["w0"]),
        float(p["wa"]),
        float(p["logT_AGN"]),
    )


def cosmology(params: AnalysisCosmology | Mapping[str, Any] | None = None):
    """Build (and cache) the ``pyccl.Cosmology`` at ``params``.

    Uses CAMB with HMCode2020 baryon feedback (``mead2020_feedback``), matching
    the UNIONS CosmoSIS inference setup, with ``Omega_c = Omega_m - Omega_b -
    Omega_nu`` computed from CAMB's neutrino density.
    """
    return _cosmology(_cosmology_tuple(params))


@functools.lru_cache(maxsize=8)
def _cosmology(point: tuple[float, ...]):
    import camb
    import pyccl as ccl

    omega_m, omega_b, h, n_s, sigma_8, m_nu, w0, wa, logt_agn = point
    if m_nu == 0.0:
        omega_nu = 0.0
    else:
        pars = camb.CAMBparams()
        pars.set_cosmology(mnu=m_nu, H0=h * 100.0)
        omega_nu = pars.omeganu

    cosmo = ccl.Cosmology(
        Omega_c=omega_m - omega_b - omega_nu,
        Omega_b=omega_b,
        h=h,
        sigma8=sigma_8,
        n_s=n_s,
        w0=w0,
        wa=wa,
        m_nu=m_nu,
        transfer_function="boltzmann_camb",
        matter_power_spectrum="camb",
        extra_parameters={
            "camb": {
                "halofit_version": "mead2020_feedback",
                "HMCode_logT_AGN": logt_agn,
            }
        },
    )
    # CCL's Hankel transform extrapolates C_ell to ELL_MAX_CORR; its default
    # (6e4) rings in xi_minus below a few arcmin.
    cosmo.cosmo.spline_params.ELL_MAX_CORR = 10_000_000
    cosmo.cosmo.spline_params.N_ELL_CORR = 5_000
    return cosmo


atexit.register(_cosmology.cache_clear)


@functools.cache
def _ell():
    """Multipoles for the xi_pm Hankel transform: every ell < 50, then 200 log-spaced to 6e4."""
    import numpy as np

    return np.unique(np.concatenate([np.arange(2, 50), np.geomspace(50, 6e4, 200)]))


def _ia_bias(params: Mapping[str, float], z):
    import numpy as np

    a_ia = float(params.get("A_IA", 0.0))
    if a_ia == 0.0:
        return None
    eta_ia = float(params.get("eta_IA", 0.0))
    if eta_ia == 0.0:
        return (z, np.full_like(z, a_ia))
    z_pivot = float(params.get("z_pivot_IA", DEFAULT_Z_PIVOT_IA))
    return (z, a_ia * ((1.0 + z) / (1.0 + z_pivot)) ** eta_ia)


def _lensing_tracer(cosmo, params: Mapping[str, float], z, nz):
    import numpy as np
    import pyccl as ccl

    z_arr = np.asarray(z, dtype=float)
    nz_arr = np.asarray(nz, dtype=float)
    return ccl.WeakLensingTracer(
        cosmo, dndz=(z_arr, nz_arr), ia_bias=_ia_bias(params, z_arr)
    )


def xi_pm(
    params: AnalysisCosmology | Mapping[str, Any] | None,
    z,
    nz,
    theta_arcmin,
    nz_b=None,
):
    """Weak-lensing real-space correlation functions ``(xi_plus, xi_minus)``.

    Parameters
    ----------
    params : AnalysisCosmology, mapping, or None
        Cosmology (and optional NLA IA) parameters; ``None`` loads
        :func:`load_analysis_cosmology`.
    z : array-like
        1D redshift grid.
    nz : array-like
        1D source redshift distribution on ``z``.
    theta_arcmin : array-like
        Angular separations in arcminutes.
    nz_b : array-like, optional
        Second bin's redshift distribution for cross-correlations; defaults to
        ``nz`` (auto-correlation).

    Returns
    -------
    xi_plus, xi_minus : numpy.ndarray
        Predictions evaluated at ``theta_arcmin``.
    """
    import numpy as np
    import pyccl as ccl

    p = normalize_params(params)
    cosmo = cosmology(params)
    ell = _ell()
    tracer_a = _lensing_tracer(cosmo, p, z, nz)
    tracer_b = tracer_a if nz_b is None else _lensing_tracer(cosmo, p, z, nz_b)
    cl = ccl.angular_cl(cosmo, tracer_a, tracer_b, ell)
    theta_deg = np.asarray(theta_arcmin, dtype=float) / 60.0
    xi_plus = ccl.correlation(cosmo, ell=ell, C_ell=cl, theta=theta_deg, type="GG+")
    xi_minus = ccl.correlation(cosmo, ell=ell, C_ell=cl, theta=theta_deg, type="GG-")
    return xi_plus, xi_minus


def c_ell(
    params: AnalysisCosmology | Mapping[str, Any] | None,
    z,
    nz,
    ell,
    backend: str = "ccl",
) -> dict[str, Any]:
    """Weak-lensing angular power spectra ``C_ell`` for one or more tomographic bins.

    Parameters
    ----------
    params : AnalysisCosmology, mapping, or None
        Plain cosmology parameters; ``None`` loads :func:`load_analysis_cosmology`.
    z : array-like
        1D redshift grid of shape ``(n_z,)``.
    nz : array-like
        Source redshift distributions of shape ``(n_z,)`` or ``(n_z, n_bins)``.
    ell : array-like
        Multipoles at which to evaluate ``C_ell``.
    backend : {"ccl", "camb"}, default="ccl"
        Theory engine. ``"ccl"`` uses :func:`cosmology` (Limber via pyccl with
        CAMB HMCode2020 and optional NLA IA). ``"camb"`` constructs CAMB
        directly from ``params`` (including ``m_nu`` and ``logT_AGN``) and
        projects via ``SplinedSourceWindow`` without bridging through pyccl.

    Returns
    -------
    dict[str, numpy.ndarray]
        Spectra keyed as ``"W{i}xW{j}"`` for ``1 <= i <= j <= n_bins``.
    """
    import numpy as np

    z_arr = np.asarray(z, dtype=float)
    nz_arr = np.asarray(nz, dtype=float)
    ell_arr = np.asarray(ell, dtype=float)
    if nz_arr.ndim == 1:
        nz_arr = nz_arr[:, np.newaxis]
    if nz_arr.shape[0] != len(z_arr):
        raise ValueError(
            f"nz first axis ({nz_arr.shape[0]}) must match z ({len(z_arr)})"
        )

    n_bins = nz_arr.shape[1]
    pairs = list(itertools.combinations_with_replacement(range(1, n_bins + 1), 2))
    p = normalize_params(params)

    if backend == "ccl":
        import pyccl as ccl

        cosmo = cosmology(params)
        tracers = {
            f"W{k}": _lensing_tracer(cosmo, p, z_arr, nz_arr[:, k - 1])
            for k in range(1, n_bins + 1)
        }
        return {
            f"W{i}xW{j}": ccl.angular_cl(
                cosmo, tracers[f"W{i}"], tracers[f"W{j}"], ell_arr
            )
            for i, j in pairs
        }

    if backend == "camb":
        if float(p.get("A_IA", 0.0)) != 0.0:
            raise ValueError(
                "CAMB lensing source windows do not support intrinsic alignments "
                "(A_IA != 0); use backend='ccl'"
            )
        return _c_ell_camb(params, z_arr, nz_arr, ell_arr, pairs)

    raise ValueError(f"Unknown backend: {backend!r}. Must be 'ccl' or 'camb'")


def _c_ell_camb(params, z_arr, nz_arr, ell_arr, pairs):
    import camb
    import numpy as np

    omega_m, omega_b, h, n_s, sigma_8, m_nu, w0, wa, logt_agn = _cosmology_tuple(params)
    h2 = h**2
    ombh2 = omega_b * h2
    nu_kwargs: dict[str, Any] = (
        {"mnu": 0.0, "num_massive_neutrinos": 0}
        if m_nu == 0.0
        else {"mnu": m_nu, "neutrino_hierarchy": "normal"}
    )
    de_kwargs: dict[str, Any] = (
        {"w": w0, "wa": wa, "dark_energy_model": "ppf"}
        if (w0 != -1.0 or wa != 0.0)
        else {"w": w0, "wa": wa}
    )

    if m_nu == 0.0:
        omega_nu = 0.0
    else:
        p0 = camb.CAMBparams()
        p0.set_cosmology(
            H0=100.0 * h,
            ombh2=ombh2,
            omch2=(omega_m - omega_b) * h2,
            **nu_kwargs,
        )
        omega_nu = p0.omeganu
    omch2 = (omega_m - omega_b - omega_nu) * h2

    # Scale A_s from linear sigma_8 at z=0 with the target cosmology (including m_nu).
    as_seed = 2.0e-9
    lin = camb.set_params(
        H0=100.0 * h,
        ombh2=ombh2,
        omch2=omch2,
        ns=n_s,
        As=as_seed,
        WantTransfer=True,
        NonLinear=camb.model.NonLinear_none,
        **nu_kwargs,
        **de_kwargs,
    )
    lin.set_matter_power(redshifts=[0.0], kmax=2.0)
    sigma8_seed = camb.get_results(lin).get_sigma8_0()
    as_target = as_seed * (sigma_8 / sigma8_seed) ** 2

    lmax = int(np.max(ell_arr))
    pars = camb.set_params(
        H0=100.0 * h,
        ombh2=ombh2,
        omch2=omch2,
        ns=n_s,
        As=as_target,
        WantTransfer=True,
        NonLinear=camb.model.NonLinear_both,
        halofit_version="mead2020_feedback",
        HMCode_logT_AGN=logt_agn,
        **nu_kwargs,
        **de_kwargs,
    )
    pars.set_for_lmax(lmax)
    pars.SourceWindows = [
        camb.sources.SplinedSourceWindow(z=z_arr, W=nz_arr[:, i], source_type="lensing")
        for i in range(nz_arr.shape[1])
    ]
    theory_cls = camb.get_results(pars).get_source_cls_dict(lmax=lmax, raw_cl=True)
    ell_camb = np.arange(len(theory_cls["W1xW1"]))
    return {
        f"W{i}xW{j}": np.interp(ell_arr, ell_camb, theory_cls[f"W{i}xW{j}"])
        for i, j in pairs
    }


def shear(params, s):
    """Cosmic-shear xi_pm and C_ell^EE from pyccl; zeros for C_ell^BB and C_ell^EB.

    xi_pm is evaluated at each row's stored theta (TreeCorr's ``meanr``) and
    C_ell^EE through each row's bandpower window. Any other data type raises.
    """
    import numpy as np

    from .sacc_io import CL_BB, CL_EB, CL_EE, XI_MINUS, XI_PLUS

    out = np.zeros(len(s.mean))
    groups: dict[tuple[Any, ...], list[int]] = {}
    for i, dp in enumerate(s.data):
        if dp.data_type in (XI_PLUS, XI_MINUS):
            key: tuple[Any, ...] = (_sacc_xi, dp.tracers)
        elif dp.data_type == CL_EE:
            key = (_sacc_cl, dp.tracers, id(dp.tags.get("window")))
        elif dp.data_type in (CL_BB, CL_EB):
            continue
        else:
            raise ValueError(
                f"theory.shear has no prediction for {dp.data_type}; pass your own theory"
            )
        groups.setdefault(key, []).append(i)
    # One call per tracer pair (and window), so xi_plus and xi_minus share their C_ell.
    for (function, *_), rows in groups.items():
        out[rows] = function(params, s, np.asarray(rows))
    return out


def _sacc_lensing(cosmo, params, s, name):
    tracer = s.tracers[name]
    if getattr(tracer, "nz", None) is None:
        raise ValueError(f"tracer {name} has no n(z)")
    return _lensing_tracer(cosmo, params, tracer.z, tracer.nz)


def _sacc_shear_cl(params, s, rows, ell):
    import pyccl as ccl

    p = normalize_params(params)
    cosmo = cosmology(params)
    a, b = (_sacc_lensing(cosmo, p, s, t) for t in s.data[rows[0]].tracers)
    return ccl.angular_cl(cosmo, a, b, ell)


def _sacc_xi(params, s, rows):
    import numpy as np
    import pyccl as ccl

    from .sacc_io import XI_PLUS

    ell = _ell()
    cosmo, cl = cosmology(params), _sacc_shear_cl(params, s, rows, ell)
    theta = np.array([s.data[i].tags["theta"] for i in rows]) / 60.0
    xip, xim = (
        ccl.correlation(cosmo, ell=ell, C_ell=cl, theta=theta, type=t)
        for t in ("GG+", "GG-")
    )
    plus = np.array([s.data[i].data_type == XI_PLUS for i in rows])
    return np.where(plus, xip, xim)


def _sacc_cl(params, s, rows):
    import numpy as np

    window = s.get_bandpower_windows(rows)
    cl = _sacc_shear_cl(params, s, rows, np.asarray(window.values, float))
    return np.asarray(window.weight).T @ cl
