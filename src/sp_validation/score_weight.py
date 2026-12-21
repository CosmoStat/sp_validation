"""Score shear estimator: the optimal radial weight of each galaxy's ellipticity.

For galaxies in a cell (a group, such as a tomographic bin, crossed with an
(S/N, size) cell of that group), every spin-2 shear estimator built from the
shape alone has the form ``psi(e) = e W(|e|)``. With ``W = sum_k a_k phi_k`` on
hat functions ``phi_k`` in ``|e|``, the response of ``sum psi`` to shear is
``R . a``, with ``R[k]`` the metacal response (shear plus selection) of
``e phi_k(|e|)`` summed over the cell, and its variance per component is
``a^T C a`` with ``C[k, l] = sum |e|^2 phi_k phi_l / 2``. The information
``(R . a)^2 / a^T C a`` is largest at ``a = C^-1 R``, where it is ``R . a``.
``W = 1`` is the standard estimator with each cell weighted by its inverse
variance, so the optimum is never below it. If shear only shifted the
distribution ``p(e)``, ``psi`` would be its score ``-grad ln p``; here the
response is measured, so measurement noise, the PSF and selection are in it.

Each galaxy gets ``e_score = psi / rho`` and ``w_score = rho``, with ``rho =
R . a / n`` the mean response of ``psi`` in its cell, so the weighted mean
``sum w e / sum w = sum psi / sum rho`` is an unbiased shear estimate:
``(e_score, w_score)`` are calibrated shapes and weights. A cell with fewer
than ``min_count`` galaxies gets ``a = 0`` and zero weight.

``W`` is constant below ``|e| = 0.03`` (the floor ``r0``, the first knot).
Too few galaxies sit there to fit it: a ``W`` fitted down to ``|e| = 0`` swings
with noise in the brightest cells, carries no cross-validated information,
and makes ``psi`` respond non-linearly to shears as small as the sky's.

Cells are each branch's own: the shear response is ``psi`` of the sheared
branches' shapes in the no-shear cell over the no-shear selection, and the
selection response is ``psi`` of the no-shear shapes in each sheared branch's
cell over that branch's selection. All sums are bincounts, so they add over
catalogue chunks::

    edges = quantile_edges(snr[0], size[0], group, sel[0], n_groups=5)
    sums = sum(accumulate(*branches(rows, cuts), group, edges) for rows, group in chunks)
    table = fit(sums)
    write_table(path, table)
    e_score, w_score = evaluate(table, e, snr, size, group)
"""

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from astropy.io import fits

from .response import BRANCHES, branch_columns, select

KNOTS = np.array(
    [
        0.03,
        0.05,
        0.075,
        0.1,
        0.13,
        0.17,
        0.22,
        0.28,
        0.35,
        0.43,
        0.52,
        0.62,
        0.75,
        1.0,
    ]
)
# Branch indices (+, -) of shear component i = 0, 1, in BRANCHES order.
PAIRS = ((1, 2), (3, 4))


def knots_from(r0=KNOTS[0]):
    """The hat knots with the first at ``r0``: ``W`` is constant below it."""
    return np.r_[r0, KNOTS[KNOTS > r0]]


def hat(r, knots):
    """Left knot ``j`` and weight ``t`` of ``r``: ``phi_j = 1 - t``, ``phi_{j+1} = t``.

    ``r`` is clipped to the knots, so below the first knot every ``phi`` keeps
    its value there and the last knot holds ``|e| >= knots[-1]``.
    """
    r = np.clip(r, knots[0], knots[-1] - 1e-9)
    j = np.searchsorted(knots, r, side="right") - 1
    return j, (r - knots[j]) / (knots[j + 1] - knots[j])


def _vec(cell, ncell, r, x, knots):
    """``sum x phi_k(r)`` per (cell, k)."""
    k = len(knots)
    j, t = hat(r, knots)
    idx = np.r_[cell * k + j, cell * k + j + 1]
    return np.bincount(idx, np.r_[x * (1 - t), x * t], ncell * k).reshape(ncell, k)


def _mat(cell, ncell, r, x, knots):
    """``sum x phi_k(r) phi_l(r)`` per (cell, k, l)."""
    k = len(knots)
    j, t = hat(r, knots)
    base = cell * k * k
    idx = np.r_[
        base + j * k + j,
        base + (j + 1) * (k + 1),
        base + j * k + j + 1,
        base + (j + 1) * k + j,
    ]
    val = np.r_[x * (1 - t) ** 2, x * t**2, x * t * (1 - t), x * t * (1 - t)]
    return np.bincount(idx, val, ncell * k * k).reshape(ncell, k, k)


def branches(rows, cuts):
    """Shapes ``g`` (5, 2, n), ``snr`` and ``size`` (5, n) and selection ``sel``
    (5, n) of the five metacal branches of catalogue ``rows``, each selected
    with ``cuts`` on its own columns (:func:`sp_validation.response.select`)."""
    columns = [branch_columns(rows, b) for b in BRANCHES]
    return (
        np.array([[c["g1"], c["g2"]] for c in columns], dtype=float),
        np.array([c["snr"] for c in columns]),
        np.array([c["size"] for c in columns]),
        np.array([select(c, cuts) for c in columns]),
    )


def quantile_edges(snr, size, group, sel, n_groups, shape=(8, 6)):
    """Interior (S/N, size) cell edges per group, at quantiles of the selected
    galaxies of each group: arrays (n_groups, shape[0] - 1), (n_groups,
    shape[1] - 1)."""

    def q(x, n):
        return np.quantile(x, np.linspace(0, 1, n + 1)[1:-1])

    keep = [sel & (group == g) for g in range(n_groups)]
    return (
        np.array([q(snr[k], shape[0]) for k in keep]),
        np.array([q(size[k], shape[1]) for k in keep]),
    )


def cells(edges, snr, size, group):
    """Flat cell index ``group * n_cells + cell`` of each galaxy; -1 where
    ``group`` is outside ``0 .. n_groups - 1``."""
    snr_edges, size_edges = edges
    n_size = size_edges.shape[1] + 1
    per_group = (snr_edges.shape[1] + 1) * n_size
    out = np.full(len(group), -1)
    for g in range(len(snr_edges)):
        m = group == g
        out[m] = (
            g * per_group
            + np.searchsorted(snr_edges[g], snr[m]) * n_size
            + np.searchsorted(size_edges[g], size[m])
        )
    return out


@dataclass(frozen=True)
class Sums:
    """Per-cell sums over one set of galaxies, cells flat (group-major).

    ``n`` (cells,): no-shear-selected galaxies; ``C`` (cells, K, K); ``R_shear``
    and ``R_selection`` (cells, K): the responses of ``e phi_k``, averaged over
    the two components. ``edges`` and ``knots`` are those of :func:`accumulate`.
    Sums of disjoint galaxies add with ``+``.
    """

    n: np.ndarray
    C: np.ndarray
    R_shear: np.ndarray
    R_selection: np.ndarray
    edges: tuple
    knots: np.ndarray

    def __add__(self, other):
        if isinstance(other, int) and other == 0:  # the start value of sum()
            return self
        return replace(
            self,
            n=self.n + other.n,
            C=self.C + other.C,
            R_shear=self.R_shear + other.R_shear,
            R_selection=self.R_selection + other.R_selection,
        )

    __radd__ = __add__


def accumulate(g, snr, size, sel, group, edges, r0=KNOTS[0], step=0.01):
    """Reduce galaxies to :class:`Sums`.

    ``g`` (5, 2, n), ``snr``, ``size`` and ``sel`` (5, n) are per branch in
    :data:`~sp_validation.response.BRANCHES` order (:func:`branches`);
    ``group`` (n,) indexes ``edges`` (:func:`quantile_edges`), galaxies outside
    it are left out; ``r0`` is the floor of ``W``; ``step`` the metacal shear
    step.
    """
    knots = knots_from(r0)
    ncell = len(edges[0]) * (edges[0].shape[1] + 1) * (edges[1].shape[1] + 1)
    cell = np.array([cells(edges, snr[b], size[b], group) for b in range(5)])
    keep = sel & (cell >= 0)
    ns = keep[0]
    c0 = cell[0][ns]
    e = g[0][:, ns]
    r = np.hypot(*e)
    r_all = np.hypot(*g[0])
    R_shear = np.zeros((ncell, len(knots)))
    R_selection = np.zeros((ncell, len(knots)))
    for i, pair in enumerate(PAIRS):
        for b, s in zip(pair, (1, -1), strict=True):
            x = g[b][:, ns]
            R_shear += s * _vec(c0, ncell, np.hypot(*x), x[i], knots)
            k = keep[b]
            R_selection += s * _vec(cell[b][k], ncell, r_all[k], g[0][i][k], knots)
    return Sums(
        np.bincount(c0, minlength=ncell).astype(float),
        _mat(c0, ncell, r, r**2 / 2, knots),
        R_shear / (4 * step),
        R_selection / (4 * step),
        tuple(edges),
        knots,
    )


class Table(NamedTuple):
    """Score-estimator coefficients per group and (S/N, size) cell.

    ``snr_edges`` (G, S - 1) and ``size_edges`` (G, Z - 1) are each group's
    interior cell edges; ``knots`` (K,) the hats in ``|e|``, the first being
    the floor ``r0``; ``a`` (G, S Z, K) the coefficients of ``W``; ``rho``
    (G, S Z) the mean response of ``psi`` and ``n`` (G, S Z) the number of
    no-shear-selected galaxies, per cell, size index fastest.
    """

    snr_edges: np.ndarray
    size_edges: np.ndarray
    knots: np.ndarray
    a: np.ndarray
    rho: np.ndarray
    n: np.ndarray

    def information(self):
        """Shear information per cell and component, ``R . a = n rho``."""
        return self.n * self.rho

    def weight(self, r, cell):
        """``W`` at ``|e| = r`` in flat cells ``cell``."""
        a = self.a.reshape(-1, len(self.knots))
        j, t = hat(r, self.knots)
        return a[cell, j] * (1 - t) + a[cell, j + 1] * t


def fit(sums, min_count=100, ridge=1e-9):
    """Optimal coefficients ``a = C^-1 R`` per cell of ``sums``.

    Hats no galaxy touches are left out of the solve; ``ridge`` times the
    largest diagonal of ``C`` is added to it. Cells under ``min_count`` get
    ``a = 0``.
    """
    R = sums.R_shear + sums.R_selection
    a = np.zeros_like(R)
    for c in np.flatnonzero(sums.n >= min_count):
        d = np.diag(sums.C[c])
        live = d > 0
        C = sums.C[c][np.ix_(live, live)] + ridge * d.max() * np.eye(live.sum())
        a[c, live] = np.linalg.solve(C, R[c, live])
    rho = np.divide(
        np.einsum("ck,ck->c", R, a), sums.n, out=np.zeros(len(R)), where=sums.n > 0
    )
    shape = (len(sums.edges[0]), -1)
    return Table(
        *sums.edges,
        sums.knots,
        a.reshape(*shape, len(sums.knots)),
        rho.reshape(shape),
        sums.n.reshape(shape),
    )


def evaluate(table, e, snr, size, group):
    """``e_score`` (2, n) and ``w_score`` (n,) of galaxies with no-shear shapes
    ``e`` (2, n), S/N, size and group; zero outside the table's groups and in
    cells without weight."""
    cell = cells(table[:2], snr, size, group)
    inside = cell >= 0
    cell = np.where(inside, cell, 0)
    rho = np.where(inside, table.rho.ravel()[cell], 0.0)
    psi = e * table.weight(np.hypot(*e), cell)
    return np.divide(psi, rho, out=np.zeros_like(psi), where=rho > 0), rho


def write_table(path, table):
    """Write ``table`` to a FITS file that :func:`read_table` reads."""
    header = fits.Header()
    header["WGHTSCH"] = "score"
    header["WSNRCOL"] = "FLUX/FLUX_ERR"
    header["WSIZDEF"] = "T/T_PSF_RECONV"
    header["R0"] = (float(table.knots[0]), "floor of W in |e|")
    fits.HDUList(
        [fits.PrimaryHDU(header=header)]
        + [
            fits.ImageHDU(np.asarray(v), name=k.upper())
            for k, v in table._asdict().items()
        ]
    ).writeto(path, overwrite=True)


def read_table(path):
    """Read a :class:`Table` written by :func:`write_table`."""
    with fits.open(path) as hdus:
        if hdus[0].header.get("WGHTSCH") != "score":
            raise ValueError(f"{path} is not a score-weight table")
        return Table(*(np.array(hdus[k.upper()].data) for k in Table._fields))
