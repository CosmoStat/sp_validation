"""The analysis cosmology: one parameter point, and its spelling for each engine.

``config/analysis_cosmology.yaml`` holds the point (cosmology, baryonic
feedback, intrinsic alignments); :func:`load` reads it, or a file of the same
keys. Every theory evaluation starts from the dict :func:`load` returns:
``sp_validation.blinding.cosmology`` builds the ``pyccl`` cosmology from it,
and :func:`onecovariance` and :func:`glass` translate it for OneCovariance and
the GLASS mocks.

The host Snakemake loads this module by path, so at import it needs only the
standard library; :func:`load` imports PyYAML, which comes with Snakemake.
"""

import math
from pathlib import Path

PATH = Path(__file__).parents[2] / "config" / "analysis_cosmology.yaml"
KEYS = (
    "Omega_m",
    "Omega_b",
    "h",
    "n_s",
    "sigma_8",
    "m_nu",
    "w0",
    "wa",
    "logT_AGN",
    "A_IA",
    "eta_IA",
    "z_pivot_IA",
)


def load(path=None):
    """The analysis cosmology at ``path`` (default :data:`PATH`), with ``S8``.

    ``S8 = sigma_8 √(Omega_m / 0.3)`` is derived, never stored.
    """
    import yaml

    raw = yaml.safe_load(Path(path or PATH).read_text())
    missing, extra = set(KEYS) - set(raw), set(raw) - set(KEYS)
    if missing or extra:
        raise ValueError(
            f"{path or PATH}: missing {sorted(missing)}, unknown {sorted(extra)}"
        )
    p = {k: float(raw[k]) for k in KEYS}
    p["S8"] = p["sigma_8"] * math.sqrt(p["Omega_m"] / 0.3)
    return p


def onecovariance(p):
    """OneCovariance ``.ini`` values of point ``p``, by section and key."""
    return {
        "cosmo": {
            "sigma8": p["sigma_8"],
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


def glass(p):
    """``GlassMockConfig`` fields of point ``p``."""
    return {
        "h": p["h"],
        "Om": p["Omega_m"],
        "Ob": p["Omega_b"],
        "ns": p["n_s"],
        "sigma8": p["sigma_8"],
        "mnu": p["m_nu"],
        "log_T_AGN": p["logT_AGN"],
        "ia_bias": p["A_IA"] or None,
    }
