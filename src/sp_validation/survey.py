"""Effective survey statistics (number density and per-component shape noise)."""

import numpy as np


def n_eff_density(w, area_deg2):
    """Effective galaxy number density per square arcminute.

    Uses the weighted definition ``n_eff = (Σw)² / (A · Σw²)`` where ``A`` is the
    survey area in square arcminutes (``area_deg2 · 3600``). Returns ``0.0`` when
    ``Σw² == 0`` to avoid division by zero.

    Parameters
    ----------
    w : array of float
        Per-galaxy weights.
    area_deg2 : float
        Survey area in square degrees.

    Returns
    -------
    float
        Effective number density in galaxies per square arcminute.
    """
    w = np.asarray(w, dtype=float)
    sum_w = float(np.sum(w))
    sum_w2 = float(np.sum(w**2))
    area_arcmin2 = area_deg2 * 3600.0
    return (sum_w**2) / (area_arcmin2 * sum_w2) if sum_w2 > 0 else 0.0


def ellipticity_dispersion(e1, e2, w):
    """Per-component weighted ellipticity dispersion.

    Computes ``sqrt(0.5 · (⟨e1²⟩ + ⟨e2²⟩))`` where each component average is
    weighted by ``w²``. This is the same per-component RMS convention as
    :func:`effective_survey_stats`.

    Parameters
    ----------
    e1, e2 : array of float
        Ellipticity components.
    w : array of float
        Per-galaxy weights.

    Returns
    -------
    float
        Per-component ellipticity dispersion.
    """
    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)
    w = np.asarray(w, dtype=float)
    return float(
        np.sqrt(
            0.5 * (np.average(e1**2, weights=w**2) + np.average(e2**2, weights=w**2))
        )
    )


def effective_survey_stats(e1, e2, w, area_deg2):
    """Effective survey statistics for a shear catalogue.

    Bundles the area-dependent number density and per-component shape noise:
    ``sigma_e = sqrt(Σ[w²(e1² + e2²)] / (2 Σw²))``.

    Parameters
    ----------
    e1, e2 : array of float
        Ellipticity components.
    w : array of float
        Per-galaxy weights.
    area_deg2 : float
        Survey area in square degrees.

    Returns
    -------
    dict
        Keys ``n_eff``, ``sigma_e``, ``sum_w``, ``sum_w2``.
    """
    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)
    w = np.asarray(w, dtype=float)

    sum_w = float(np.sum(w))
    sum_w2 = float(np.sum(w**2))
    sum_w2_e2 = float(np.sum((w**2) * (e1**2 + e2**2)))

    sigma_e = np.sqrt(sum_w2_e2 / (2 * sum_w2)) if sum_w2 > 0 else 0.0

    return {
        "n_eff": n_eff_density(w, area_deg2),
        "sigma_e": sigma_e,
        "sum_w": sum_w,
        "sum_w2": sum_w2,
    }
