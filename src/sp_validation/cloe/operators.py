"""Linear operators mapping angular power spectra C_ell to two-point observables.

Every UNIONS two-point statistic is a fixed linear map of the angular power
spectra evaluated on sparse multipole nodes:

    observable = operator @ C_ell(0..lmax) = (operator @ interp) @ C_ell(nodes)

This module is pure NumPy/SciPy (no JAX) so operators can be built and tested
without initializing XLA.
"""

from __future__ import annotations

import functools
from math import lgamma

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import jv as bessel

from .. import b_modes

ARCMIN = np.pi / 180.0 / 60.0
#: Default multipole ceiling for real-space xi_pm and COSEBIs operators.
DEFAULT_REALSPACE_LMAX = 25000
#: Default fine-grid resolution for the COSEBIs operator.
DEFAULT_COSEBIS_NFINE = 1000

#: Real-space statistic -> (m, m') of the Wigner d^l_{m m'}; shear is E-mode.
WIGNER = {"xip": (2, 2), "xim": (2, -2), "gammat": (2, 0), "w": (0, 0)}
#: Real-space statistic -> Bessel function order of the flat-sky transform.
HANKEL = {"xip": 0, "xim": 4, "gammat": 2, "w": 0}


def sparse_ells(
    lmax: int, *, dense_below: int = 50, per_decade: int = 40
) -> np.ndarray:
    """Evaluation multipoles: every ell in ``2..dense_below``, then log-spaced to ``lmax``."""
    if lmax <= dense_below:
        return np.arange(2, lmax + 1)
    ndec = np.log10(lmax / dense_below)
    tail = np.geomspace(dense_below, lmax, max(int(np.ceil(per_decade * ndec)), 2) + 1)
    return np.unique(
        np.concatenate([np.arange(2, dense_below + 1), np.round(tail).astype(int)])
    )


def interpolation_matrix(nodes: np.ndarray, lmax: int) -> np.ndarray:
    """Linear operator ``(lmax + 1, len(nodes))`` from C_ell at ``nodes`` to every ell.

    Cubic spline of ``ell (ell + 1) C_ell`` in ``ln ell``; the ell = 0, 1 rows are zero.
    """
    nodes = np.asarray(nodes)
    matrix = np.zeros((lmax + 1, len(nodes)))
    ells = np.arange(2, lmax + 1)
    spline = CubicSpline(np.log(nodes), np.diag(nodes * (nodes + 1.0)), axis=0)
    matrix[2:] = spline(np.log(ells)) / (ells * (ells + 1.0))[:, None]
    return matrix


def window_support(window: np.ndarray) -> int:
    """Number of multipoles ``ell = 0..n-1`` a bandpower window reaches."""
    columns = np.flatnonzero(np.any(window != 0, axis=0))
    return int(columns[-1]) + 1


def wigner_d(lmax: int, m: int, n: int, theta: np.ndarray) -> np.ndarray:
    """d^l_{m n}(theta) for l = 0..lmax (rows), m >= |n|, by three-term recursion."""
    theta = np.atleast_1d(np.asarray(theta, float))
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    out = np.zeros((lmax + 1, len(theta)))
    ln = 0.5 * (lgamma(2 * m + 1) - lgamma(m + n + 1) - lgamma(m - n + 1))
    out[m] = np.exp(ln) * c ** (m + n) * s ** (m - n)
    x = np.cos(theta)
    for ell in range(m, lmax):
        if ell == 0:
            out[1] = x * out[0]
            continue
        a = np.sqrt(((ell + 1.0) ** 2 - m * m) * ((ell + 1.0) ** 2 - n * n)) * ell
        b = (2 * ell + 1.0) * (ell * (ell + 1.0) * x - m * n)
        e = (ell + 1.0) * np.sqrt((ell * ell - m * m) * (ell * ell - n * n + 0.0))
        out[ell + 1] = (b * out[ell] - e * (out[ell - 1] if ell > m else 0.0)) / a
    return out


def _annulus_nodes(lmax: int, dtheta: float) -> int:
    """Gauss-Legendre node count resolving ``d^l_{m n}`` across width ``dtheta`` [rad]."""
    return max(48, int(np.ceil(0.6 * lmax * dtheta)) + 16)


def _angular_annuli(
    stat: str, lo: np.ndarray, hi: np.ndarray, lmax: int, nodes: int | None = None
) -> np.ndarray:
    """Full-sky area-averaged operator over annuli ``[lo[b], hi[b]]`` (radians)."""
    m, n = WIGNER[stat]
    lo = np.atleast_1d(np.asarray(lo, float))
    hi = np.atleast_1d(np.asarray(hi, float))
    ell = np.arange(lmax + 1)
    scale = (2 * ell + 1) / (4 * np.pi)
    if nodes is not None:
        x, w = np.polynomial.legendre.leggauss(int(nodes))
        t = 0.5 * (hi - lo)[:, None] * x + 0.5 * (hi + lo)[:, None]
        wt = w * np.sin(t)
        wt = wt / wt.sum(1, keepdims=True)
        d = wigner_d(lmax, m, n, t.ravel()).reshape(lmax + 1, *t.shape)
        return scale[None, :] * np.einsum("bq,lbq->bl", wt, d)
    counts = [_annulus_nodes(lmax, float(b - a)) for a, b in zip(lo, hi)]
    if len(set(counts)) == 1:
        return _angular_annuli(stat, lo, hi, lmax, nodes=counts[0])
    ts, wts = [], []
    for a, b, n_q in zip(lo, hi, counts):
        x, w = np.polynomial.legendre.leggauss(n_q)
        t = 0.5 * (b - a) * x + 0.5 * (b + a)
        wt = w * np.sin(t)
        ts.append(t)
        wts.append(wt / wt.sum())
    d = wigner_d(lmax, m, n, np.concatenate(ts))
    out = np.empty((len(lo), lmax + 1))
    pos = 0
    for i, wt in enumerate(wts):
        out[i] = d[:, pos : pos + len(wt)] @ wt
        pos += len(wt)
    return scale[None, :] * out


def angular(
    stat: str, theta_edges: np.ndarray, lmax: int, nodes: int | None = None
) -> np.ndarray:
    """Full-sky area-weighted averages of ``sum_l (2l+1)/(4pi) d^l C_l`` over annuli."""
    return _angular_annuli(stat, theta_edges[:-1], theta_edges[1:], lmax, nodes=nodes)


def points(stat: str, theta: np.ndarray, lmax: int) -> np.ndarray:
    """Full-sky transform evaluated at angles ``theta`` (radians)."""
    m, n = WIGNER[stat]
    ell = np.arange(lmax + 1)
    return ((2 * ell + 1) / (4 * np.pi))[None, :] * wigner_d(lmax, m, n, theta).T


def hankel(stat: str, theta: np.ndarray, lmax: int) -> np.ndarray:
    """Flat-sky Hankel transform at ``theta`` (radians): ``sum_l l/(2pi) J_n(l theta) C_l``."""
    ell = np.arange(lmax + 1)
    return ell / (2 * np.pi) * bessel(HANKEL[stat], np.outer(theta, ell))


def compose(
    operator: np.ndarray,
    theta_edges: np.ndarray,
    lmax: int,
    *,
    xi_operator: str = "angular",
) -> np.ndarray:
    """Compose a linear map on binned ``[xi+; xi-]`` with the ``C_ell -> xi+-`` map."""
    edges = np.asarray(theta_edges, float)
    n = len(edges) - 1
    if xi_operator == "angular":
        op_p = angular("xip", edges, lmax)
        op_m = angular("xim", edges, lmax)
    elif xi_operator == "points":
        theta = np.sqrt(edges[:-1] * edges[1:])
        op_p = points("xip", theta, lmax)
        op_m = points("xim", theta, lmax)
    elif xi_operator == "hankel":
        theta = np.sqrt(edges[:-1] * edges[1:])
        op_p = hankel("xip", theta, lmax)
        op_m = hankel("xim", theta, lmax)
    else:
        raise ValueError(f"unknown xi_operator {xi_operator!r}")
    return operator[:, :n] @ op_p + operator[:, n:] @ op_m


@functools.lru_cache(maxsize=16)
def cosebis(
    theta_min: float,
    theta_max: float,
    n_max: int,
    lmax: int = DEFAULT_REALSPACE_LMAX,
    *,
    n_fine: int = DEFAULT_COSEBIS_NFINE,
    xi_operator: str = "angular",
) -> np.ndarray:
    """Map from ``C_ell (0..lmax)`` to COSEBIs ``E_1..E_{n_max}`` on ``[theta_min, theta_max]`` (arcmin)."""
    edges_arcmin = np.geomspace(float(theta_min), float(theta_max), int(n_fine) + 1)
    edges_arcmin[0] = float(theta_min)
    edges_arcmin[-1] = float(theta_max)
    theta_arcmin = np.sqrt(edges_arcmin[:-1] * edges_arcmin[1:])
    op_xi = b_modes.cosebis_operator(
        theta_arcmin,
        edges_arcmin[:-1],
        edges_arcmin[1:],
        (float(theta_min), float(theta_max)),
        int(n_max),
    )[: int(n_max)]
    return compose(op_xi, edges_arcmin * ARCMIN, int(lmax), xi_operator=xi_operator)


@functools.lru_cache(maxsize=64)
def _xi_points_cached(
    stat: str,
    theta_arcmin: tuple[float, ...],
    rnom_arcmin: tuple[float, ...] | None,
    lmax: int,
    kind: str,
) -> np.ndarray:
    theta = np.asarray(theta_arcmin, float)
    if kind == "hankel":
        return hankel(stat, theta * ARCMIN, lmax)
    if kind == "points":
        return points(stat, theta * ARCMIN, lmax)
    if kind == "angular":
        if rnom_arcmin is None or len(rnom_arcmin) < 2:
            return points(stat, theta * ARCMIN, lmax)
        rnom = np.asarray(rnom_arcmin, float)
        rnom_sorted = np.unique(rnom)
        if len(rnom_sorted) < 2:
            return points(stat, theta * ARCMIN, lmax)
        step = float(np.min(np.diff(np.log(rnom_sorted))))
        half = 0.5 * step
        return _angular_annuli(
            stat,
            rnom * np.exp(-half) * ARCMIN,
            rnom * np.exp(half) * ARCMIN,
            lmax,
        )
    raise ValueError(f"unknown xi_operator {kind!r}")


def xi_points(stat: str, pts: list, lmax: int, kind: str) -> np.ndarray:
    """Real-space ``xi_pm`` operator for one SACC ``(data_type, pair)`` point list."""
    theta_arcmin = tuple(float(p.tags["theta"]) for p in pts)
    rnom_raw = [p.tags.get("theta_nom") for p in pts] if kind == "angular" else None
    rnom_arcmin = (
        None
        if rnom_raw is None or None in rnom_raw
        else tuple(float(x) for x in rnom_raw)
    )
    return _xi_points_cached(stat, theta_arcmin, rnom_arcmin, int(lmax), kind)
