"""Score shear estimator: the optimal radial weight of each galaxy's ellipticity.

For galaxies in a cell (a group, such as a tomographic bin, crossed with an
(S/N, size) cell of that group), every spin-2 shear estimator built from the
shape alone has the form ``psi(e) = e W(|e|)``. With ``W = sum_k a_k phi_k`` on
hat functions ``phi_k`` in ``|e|``, the response of ``sum psi`` to shear is
``R . a``, with ``R[k]`` the metacal response of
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

The response is measured in one of two ways (``estimator``, as in
:mod:`sp_validation.response`):

- ``total``, for catalogues that measure one list of objects on every branch:
  the shear response is ``psi`` of the sheared branches' shapes in the no-shear
  cell over the no-shear selection, and the selection response is ``psi`` of the
  no-shear shapes in each sheared branch's cell over that branch's selection;
- ``joint``, for catalogues detected on each metacal image: the difference
  between the sums of ``psi`` over each sheared branch's own rows, each row with
  its own shape, selection and cell. No object is followed across branches.

All sums are bincounts, so they add over catalogue chunks::

    edges = quantile_edges(snr[0], size[0], group, sel[0], n_groups=5)
    sums = sum(accumulate(*branches(rows, cuts), group, edges) for rows, group in chunks)
    table = fit(sums)
    write_table(path, table)
    e_score, w_score = evaluate(table, e, snr, size, group)

A table fitted on one catalogue can weight another, such as image simulations'
the sky's: ``weight_scheme: score`` in a ``metacal`` config block names it, and
:class:`sp_validation.response.Weighting` then averages ``e_score`` with
``w_score`` on every branch and measures the response of that mean on the
catalogue it weights. The table then sets the noise of the shear, not its scale.
"""

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from astropy.io import fits

from . import response
from .response import BRANCHES, SNR_COLUMNS, branch_columns, select
from .response import PAIRS as _RESPONSE_PAIRS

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
PAIRS = tuple((BRANCHES.index(p), BRANCHES.index(m)) for p, m in _RESPONSE_PAIRS)


def knots_from(r0=KNOTS[0]):
    """The hat knots with the first at ``r0``: ``W`` is constant below it."""
    return np.r_[r0, KNOTS[KNOTS > r0]]


def hat(r, knots):
    """Left knot ``j`` and weight ``t`` of ``r``: ``phi_j = 1 - t``, ``phi_{j+1} = t``.

    ``r`` is clipped to the knots, so below the first knot every ``phi`` keeps
    its value there and the last knot holds ``|e| >= knots[-1]``.
    """
    r = np.clip(r, knots[0], knots[-1] - 1e-9)
    j = np.clip(np.searchsorted(knots, r, side="right") - 1, 0, len(knots) - 2)
    return j, (r - knots[j]) / (knots[j + 1] - knots[j])


def _vec(cell, ncell, r, x, knots):
    """``sum x phi_k(r)`` per (cell, k)."""
    k = len(knots)
    j, t = hat(r, knots)
    base = cell * k + j
    n_flat = ncell * k
    out = np.bincount(base, weights=x * (1.0 - t), minlength=n_flat)
    out += np.bincount(base + 1, weights=x * t, minlength=n_flat)
    return out.reshape(ncell, k)


def _mat(cell, ncell, r, x, knots):
    """``sum x phi_k(r) phi_l(r)`` per (cell, k, l)."""
    k = len(knots)
    j, t = hat(r, knots)
    one_m_t = 1.0 - t
    base = cell * k + j
    n_flat = ncell * k
    diag = np.bincount(base, weights=x * (one_m_t * one_m_t), minlength=n_flat)
    diag += np.bincount(base + 1, weights=x * (t * t), minlength=n_flat)
    off = np.bincount(base, weights=x * (t * one_m_t), minlength=n_flat)
    c_mat = np.zeros((ncell, k, k), dtype=np.float64)
    idx_d = np.arange(k)
    c_mat[:, idx_d, idx_d] = diag.reshape(ncell, k)
    idx_o = np.arange(k - 1)
    off_2d = off.reshape(ncell, k)[:, :-1]
    c_mat[:, idx_o, idx_o + 1] = off_2d
    c_mat[:, idx_o + 1, idx_o] = off_2d
    return c_mat


def branches(rows, cuts):
    """Shapes ``g`` (5, 2, n), ``snr`` and ``size`` (5, n) and selection ``sel``
    (5, n) of the five metacal branches of catalogue ``rows``, each selected
    with ``cuts`` on its own columns (:func:`sp_validation.response.select`)."""
    columns = [branch_columns(rows, b, snr=cuts.snr) for b in BRANCHES]
    return (
        np.array([[c["g1"], c["g2"]] for c in columns]),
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
    ``group`` is outside ``0 .. n_groups - 1`` or ``snr``/``size`` is non-finite."""
    snr_edges, size_edges = edges
    n_size = size_edges.shape[1] + 1
    per_group = (snr_edges.shape[1] + 1) * n_size
    out = np.full(len(group), -1, dtype=np.intp)
    finite = np.isfinite(snr) & np.isfinite(size)
    for g in range(len(snr_edges)):
        m = finite & (group == g)
        if not np.any(m):
            continue
        out[m] = (
            g * per_group
            + np.searchsorted(snr_edges[g], snr[m]) * n_size
            + np.searchsorted(size_edges[g], size[m])
        )
    return out


@dataclass(frozen=True)
class Sums:
    """Per-cell sums over one set of galaxies, cells flat (group-major).

    ``n`` (cells,): no-shear-selected galaxies; ``C`` (cells, K, K); ``R``
    (cells, K): the response of ``e phi_k``, averaged over the two components.
    ``edges`` and ``knots`` are those of :func:`accumulate`.
    Sums of disjoint galaxies add with ``+``.
    """

    n: np.ndarray
    C: np.ndarray
    R: np.ndarray
    edges: tuple
    knots: np.ndarray

    def __add__(self, other):
        if isinstance(other, int) and other == 0:  # the start value of sum()
            return self
        if not (
            np.array_equal(self.knots, other.knots)
            and len(self.edges) == len(other.edges)
            and all(
                np.array_equal(a, b)
                for a, b in zip(self.edges, other.edges, strict=True)
            )
        ):
            raise ValueError("Sums differ in edges or knots")
        return replace(
            self,
            n=self.n + other.n,
            C=self.C + other.C,
            R=self.R + other.R,
        )

    __radd__ = __add__


def accumulate(
    g, snr, size, sel, group, edges, r0=KNOTS[0], step=0.01, estimator="total"
):
    """Reduce galaxies to :class:`Sums`.

    ``g`` (5, 2, n), ``snr``, ``size`` and ``sel`` (5, n) are per branch in
    :data:`~sp_validation.response.BRANCHES` order (:func:`branches`);
    ``group`` (n,) indexes ``edges`` (:func:`quantile_edges`), galaxies outside
    it are left out; ``r0`` is the floor of ``W``; ``step`` the metacal shear
    step; ``estimator`` how the response is measured, ``joint`` for catalogues
    detected on each metacal image.
    """
    response._check_estimator(estimator)
    knots = knots_from(r0)
    n_groups = len(edges[0])
    ncell = n_groups * (edges[0].shape[1] + 1) * (edges[1].shape[1] + 1)

    def rows(b, shapes):
        """Rows ``b`` selects and their cells there, with finite ``shapes``."""
        keep = sel[b] & (group >= 0) & (group < n_groups)
        idx = np.flatnonzero(keep & np.isfinite(shapes).all(axis=0))
        cell = cells(edges, snr[b][idx], size[b][idx], group[idx])
        return idx[cell >= 0], cell[cell >= 0]

    def psi(shapes, i, idx, cell):
        """``sum e_i phi_k(|e|)`` of ``shapes`` over rows ``idx``."""
        x = np.asarray(shapes[:, idx], dtype=np.float64)
        return _vec(cell, ncell, np.hypot(*x), x[i], knots)

    ns, c0 = rows(0, g[0])
    R = np.zeros((2, ncell, len(knots)))
    for i, pair in enumerate(PAIRS):
        for b, s in zip(pair, (1, -1), strict=True):
            if estimator == "joint":
                R[0] += s * psi(g[b], i, *rows(b, g[b]))
            else:
                R[0] += s * psi(g[b], i, ns, c0)
                R[1] += s * psi(g[0], i, *rows(b, g[0]))
    r = np.hypot(*np.asarray(g[0][:, ns], dtype=np.float64))
    return Sums(
        np.bincount(c0, minlength=ncell).astype(float),
        _mat(c0, ncell, r, r**2 / 2, knots),
        R[0] / (4 * step) + R[1] / (4 * step),
        tuple(edges),
        knots,
    )


class Table(NamedTuple):
    """Score-estimator coefficients per group and (S/N, size) cell.

    ``snr_edges`` (G, S - 1) and ``size_edges`` (G, Z - 1) are each group's
    interior cell edges; ``knots`` (K,) the hats in ``|e|``, the first being
    the floor ``r0``; ``a`` (G, S Z, K) the coefficients of ``W``; ``rho``
    (G, S Z) the mean response of ``psi`` and ``n`` (G, S Z) the number of
    no-shear-selected galaxies, per cell, size index fastest. ``snr`` names
    the S/N of the cells (:data:`~sp_validation.response.SNR_COLUMNS`).
    """

    snr_edges: np.ndarray
    size_edges: np.ndarray
    knots: np.ndarray
    a: np.ndarray
    rho: np.ndarray
    n: np.ndarray
    snr: str = SNR_COLUMNS[0]

    def information(self):
        """Shear information per cell and component, ``R . a = n rho``."""
        return self.n * self.rho

    def weight(self, r, cell):
        """``W`` at ``|e| = r`` in flat cells ``cell``."""
        a = self.a.reshape(-1, len(self.knots))
        j, t = hat(r, self.knots)
        return a[cell, j] * (1 - t) + a[cell, j + 1] * t


def fit(sums, min_count=100, ridge=1e-9, snr=SNR_COLUMNS[0], smooth=0.0):
    """Optimal coefficients ``a = C^-1 R`` per cell of ``sums``.

    Hats no galaxy touches are left out of the solve unless ``smooth`` reaches
    them; ``ridge`` times the largest diagonal of ``C`` is added to it. Cells under ``min_count`` get
    ``a = 0``. ``snr`` names the S/N the cells are in.

    ``smooth`` adds a penalty on the second difference of ``a`` along the knots,
    in units of the mean diagonal of ``C``. A table meant for another catalogue
    needs it: a cell's galaxies stop short of the largest ``|e|``, and a ``W``
    fitted on a handful there runs to values that one galaxy of the other
    catalogue can carry into the mean. ``W`` follows the data where galaxies are
    many and is a straight line where they are few, held at zero or above.
    """
    R = sums.R
    second = np.diff(np.eye(R.shape[1]), 2, axis=0)
    bend = smooth * second.T @ second
    a = np.zeros_like(R)
    for c in np.flatnonzero(sums.n >= min_count):
        d = np.diag(sums.C[c])
        live = (d > 0) | (smooth > 0)
        C = sums.C[c] + ridge * d.max() * np.eye(len(d)) + d.mean() * bend
        a[c, live] = np.linalg.solve(C[np.ix_(live, live)], R[c, live])
    if smooth:
        a = np.maximum(a, 0)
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
        snr,
    )


def evaluate(table, e, snr, size, group):
    """``e_score`` (2, n) and ``w_score`` (n,) of galaxies with no-shear shapes
    ``e`` (2, n), S/N, size and group; zero outside the table's groups and in
    cells without weight."""
    cell = cells(table[:2], snr, size, group)
    r = np.hypot(*e)
    inside = (cell >= 0) & np.isfinite(r)
    cell = np.where(inside, cell, 0)
    rho = np.where(inside, table.rho.ravel()[cell], 0.0)
    psi = np.where(inside, e, 0.0) * table.weight(
        np.where(inside, r, table.knots[0]), cell
    )
    return np.divide(psi, rho, out=np.zeros_like(psi), where=rho > 0), rho


def score_shapes(table, columns):
    """``e_score`` (2, n) of one branch's :func:`~sp_validation.response.branch_columns`
    under a table with one group; NaN where the shape is."""
    e = np.array([columns["g1"], columns["g2"]], dtype=np.float64)
    group = np.zeros(e.shape[1], dtype=np.intp)
    score, _ = evaluate(table, e, columns["snr"], columns["size"], group)
    return np.where(np.isfinite(e), score, np.nan)


def cell_weights(table, cuts):
    """``w_score`` of a table with one group, as a
    :class:`sp_validation.response.Table` between ``cuts``."""
    if len(table.rho) != 1:
        raise ValueError(
            f"one table weights a catalogue; this one has {len(table.rho)}"
        )

    def edges(low, interior, high):
        return np.r_[min(low, interior[0]), interior, max(high, interior[-1])]

    snr = edges(cuts.snr_min, table.snr_edges[0], cuts.snr_max)
    size = edges(cuts.size_min, table.size_edges[0], cuts.size_max)
    shape = len(snr) - 1, len(size) - 1
    return response.Table(
        snr,
        size,
        table.rho.reshape(shape),
        table.n.reshape(shape).astype(np.int64),
        0,
        "score",
        table.snr,
    )


def write_table(path, table):
    """Write ``table`` to a FITS file that :func:`read_table` reads."""
    header = fits.Header()
    header["WGHTSCH"] = "score_coefficients"
    header["WSNRCOL"] = table.snr
    header["WSIZDEF"] = "T/T_PSF_RECONV"
    header["R0"] = (float(table.knots[0]), "floor of W in |e|")
    fits.HDUList(
        [fits.PrimaryHDU(header=header)]
        + [
            fits.ImageHDU(np.asarray(v), name=k.upper())
            for k, v in table._asdict().items()
            if k != "snr"
        ]
    ).writeto(path, overwrite=True)


def read_table(path):
    """Read a :class:`Table` written by :func:`write_table`."""
    with fits.open(path) as hdus:
        if hdus[0].header.get("WGHTSCH") != "score_coefficients":
            raise ValueError(f"{path} is not a score-weight table")
        arrays = (np.array(hdus[k.upper()].data) for k in Table._fields[:-1])
        return Table(*arrays, hdus[0].header["WSNRCOL"])
