"""UNIONS data vectors on the CLOE JAX theory.

Every UNIONS two-point statistic is a fixed linear map of the angular power
spectra,

    model(statistic, pair, band) = operator(band, ell) @ C_ell(theta),

so one theory, :class:`Theory` (:class:`~.theory.jax_vector.JaxVector` on
cloelib's traced background, CosmoPower-JAX HMcode-2020 + feedback P(k), NLA and
Limber), serves them all, and each is differentiable. The operators are numpy arrays
computed once:

- harmonic bandpowers: a SACC's bandpower windows (:meth:`Vector.from_sacc`), e.g.
  a pseudo-C_ell coupling times binning;
- xi+, xi-, gamma_t, w(theta): :func:`angular` (full sky, Wigner d functions,
  bin-averaged), :func:`points` (full sky, at points) and :func:`hankel` (flat
  sky, at points, as CosmoSIS evaluates them);
- COSEBIs and pure E/B: :func:`compose` of sp_validation's own operators on binned
  xi+- (``b_modes.cosebis_operator``, ``pure_eb_operator``) with :func:`angular`.

Tracers: the theory names shear bins ``L<i>`` and galaxy (lens) bins ``G<i>``; in a
SACC they are ``source_<i>`` and ``lens_<i>`` (:mod:`sp_validation.sacc_io`).
"""

import functools
import re
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from cloelib.cosmology.cosmopower_jax_cosmology import CP_EMULATOR_BOUNDS
from cloelib.cosmology.cosmopower_jax_traced import density_tables, sigma8
from scipy.integrate import simpson
from scipy.special import jv as bessel

from .. import b_modes, sacc_io
from .theory.cloe import Grid, camb_background
from .theory.jax_vector import JaxVector
from .theory.vector import interpolation_matrix, sparse_ells

ARCMIN = np.pi / 180 / 60
#: SACC harmonic data type -> the theory's spectrum family.
FAMILY = {sacc_io.CL_GG: "GG", sacc_io.CL_GE: "GL", sacc_io.CL_EE: "LL"}
#: SACC real-space shear data type -> operator statistic key.
XI_STAT = {sacc_io.XI_PLUS: "xip", sacc_io.XI_MINUS: "xim"}
#: Default multipole ceiling for real-space xi_pm and COSEBIs operators.
DEFAULT_REALSPACE_LMAX = 25000
#: Default fine-grid resolution for the COSEBIs operator.
DEFAULT_COSEBIS_NFINE = 1000
#: SACC rho/tau data types used by the two-parameter (alpha, beta) PSF-leakage model.
PSF_RHO_TYPES = tuple(
    fmt.format(k=k) for k in (0, 1, 2) for fmt in (sacc_io.RHO_PLUS, sacc_io.RHO_MINUS)
)
PSF_TAU_TYPES = (
    sacc_io.TAU_PLUS.format(k=0),
    sacc_io.TAU_PLUS.format(k=2),
)
#: SACC data types with zero cosmological signal under pure-theory prediction.
ZERO_COSMO_TYPES = frozenset(
    (sacc_io.CL_BB, sacc_io.CL_EB, sacc_io.COSEBI_BB)
    + tuple(
        fmt.format(k=k)
        for k in range(6)
        for fmt in (sacc_io.RHO_PLUS, sacc_io.RHO_MINUS)
    )
    + tuple(
        fmt.format(k=k)
        for k in (0, 2, 5)
        for fmt in (sacc_io.TAU_PLUS, sacc_io.TAU_MINUS)
    )
)


def tracer(name):
    """The theory's label of a SACC tracer: ``source_2 -> L2``, ``lens_0 -> G0``."""
    kind, i = name.rsplit("_", 1)
    return {"source": "L", "lens": "G"}[kind] + i


# --------------------------------------------------------------------------- #
# operators: (n_band, lmax + 1) maps from C_ell at every multipole
# --------------------------------------------------------------------------- #
#: statistic -> (m, m') of the Wigner d^l_{m m'}; shear spectra are E modes.
WIGNER = {"xip": (2, 2), "xim": (2, -2), "gammat": (2, 0), "w": (0, 0)}
#: statistic -> order of the Bessel function of the flat-sky transform.
HANKEL = {"xip": 0, "xim": 4, "gammat": 2, "w": 0}


def wigner_d(lmax, m, n, theta):
    """d^l_{m n}(theta) for l = 0..lmax (rows), m >= |n|, by the three-term
    recursion in l from l = m."""
    from math import lgamma

    theta = np.atleast_1d(np.asarray(theta, float))
    c, s = np.cos(theta / 2), np.sin(theta / 2)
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


def _angular_annuli(stat, lo, hi, lmax, nodes=48):
    """Full-sky area-averaged operator over annuli ``[lo[b], hi[b]]`` (radians)."""
    m, n = WIGNER[stat]
    x, w = np.polynomial.legendre.leggauss(nodes)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    t = 0.5 * (hi - lo)[:, None] * x + 0.5 * (hi + lo)[:, None]
    wt = w * np.sin(t)
    wt = wt / wt.sum(1, keepdims=True)
    d = wigner_d(lmax, m, n, t.ravel()).reshape(lmax + 1, *t.shape)
    ell = np.arange(lmax + 1)
    return ((2 * ell + 1) / (4 * np.pi))[None, :] * np.einsum("bq,lbq->bl", wt, d)


def angular(stat, theta_edges, lmax, nodes=48):
    """Full-sky averages of sum_l (2l+1)/4pi d^l C_l over each annulus of
    ``theta_edges`` (radians), weighted by area."""
    return _angular_annuli(stat, theta_edges[:-1], theta_edges[1:], lmax, nodes=nodes)


def points(stat, theta, lmax):
    """Full-sky values at ``theta`` (radians)."""
    m, n = WIGNER[stat]
    ell = np.arange(lmax + 1)
    return ((2 * ell + 1) / (4 * np.pi))[None, :] * wigner_d(lmax, m, n, theta).T


def hankel(stat, theta, lmax):
    """Flat-sky values at ``theta`` (radians): sum_l l/2pi J_n(l theta) C_l."""
    ell = np.arange(lmax + 1)
    return ell / (2 * np.pi) * bessel(HANKEL[stat], np.outer(theta, ell))


def compose(operator, theta_edges, lmax, *, xi_operator="angular"):
    """A statistic linear in binned [xi+; xi-] (an (n, 2 n_theta) operator on the
    bins of ``theta_edges`` in radians) as a map from C_ell."""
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
def cosebis_ell_operator(
    theta_min,
    theta_max,
    n_max,
    lmax=DEFAULT_REALSPACE_LMAX,
    *,
    n_fine=DEFAULT_COSEBIS_NFINE,
    xi_operator="angular",
):
    """Map from C_ell (0..lmax) to COSEBIs E_1..E_{n_max} over ``[theta_min, theta_max]``
    (arcmin), composing ``b_modes.cosebis_operator`` with the xi_pm map."""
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


def _xi_sacc_operator(stat, pts, lmax, kind):
    """Real-space xi_pm operator for one SACC (dtype, pair) point list."""
    theta_arcmin = np.array([p.tags["theta"] for p in pts], float)
    if kind == "hankel":
        return hankel(stat, theta_arcmin * ARCMIN, lmax)
    if kind == "points":
        return points(stat, theta_arcmin * ARCMIN, lmax)
    if kind == "angular":
        rnom = [p.tags.get("theta_nom") for p in pts]
        if None in rnom or len(rnom) < 2:
            return points(stat, theta_arcmin * ARCMIN, lmax)
        rnom = np.asarray(rnom, float)
        step = np.min(np.diff(np.log(rnom)))
        half = 0.5 * step
        return _angular_annuli(
            stat, rnom * np.exp(-half) * ARCMIN, rnom * np.exp(half) * ARCMIN, lmax
        )
    raise ValueError(f"unknown xi_operator {kind!r}")


# --------------------------------------------------------------------------- #
# the data vector
# --------------------------------------------------------------------------- #
@dataclass
class Block:
    """One statistic: its tracer pairs (``("G0", "L2")``), its operator per pair
    (n_pair, n_band, lmax + 1) or one (n_band, lmax + 1) for all, and the bands
    kept (a mask (n_pair, n_band); default all)."""

    name: str
    pairs: list
    operator: np.ndarray
    keep: np.ndarray = None


@dataclass
class PsfModel:
    """Two-parameter (alpha, beta) PSF-leakage model for real-space xi_pm and tau.

    ``xi_sys = alpha_i alpha_j rho_0 + beta_i beta_j rho_1 + (alpha_i beta_j + alpha_j beta_i) rho_2``
    is added to the cosmological xi_pm after multiplicative shear bias, and optional
    ``tau_0+``, ``tau_2+`` points are appended to the data vector with
    ``tau_0+ = alpha_i rho_0+ + beta_i rho_2+``, ``tau_2+ = alpha_i rho_2+ + beta_i rho_1+``.
    """

    xi_indices: np.ndarray
    xi_bin_a: np.ndarray
    xi_bin_b: np.ndarray
    xi_rho0: np.ndarray
    xi_rho1: np.ndarray
    xi_rho2: np.ndarray
    tau_bin: np.ndarray
    tau_rho_alpha: np.ndarray
    tau_rho_beta: np.ndarray
    tau_labels: list


def _filter_grid(s, idx, grid):
    """Keep points in ``idx`` whose ``grid`` tag equals ``grid`` (or untagged)."""
    if grid is None:
        return np.asarray(idx, dtype=int)
    return np.array(
        [i for i in idx if s.data[i].tags.get("grid", grid) == grid], dtype=int
    )


def _read_rho_series(s, k, sign, grid):
    """Return ``(theta, values)`` for ``psf_rho{k}_xi_{plus|minus}``."""
    fmt = sacc_io.RHO_PLUS if sign == "plus" else sacc_io.RHO_MINUS
    dtype = fmt.format(k=k)
    idx = _filter_grid(
        s, s.indices(dtype, (sacc_io.PSF_TRACER, sacc_io.PSF_TRACER)), grid
    )
    if len(idx) == 0:
        raise ValueError(f"SACC is missing PSF template {dtype}")
    theta = np.array([s.data[i].tags["theta"] for i in idx], float)
    order = np.argsort(theta)
    return theta[order], s.mean[idx[order]]


def _extract_psf(s, xi_meta, wl_bins, grid):
    """Build a :class:`PsfModel` and tau SACC index array from SACC ``s``."""
    rho = {
        (k, sign): _read_rho_series(s, k, sign, grid)
        for k in (0, 1, 2)
        for sign in ("plus", "minus")
    }
    xi_indices, bin_a, bin_b, r0, r1, r2 = [], [], [], [], [], []
    for pos, (sign, a, b, th) in enumerate(xi_meta):
        xi_indices.append(pos)
        bin_a.append(a)
        bin_b.append(b)
        r0.append(np.interp(th, *rho[0, sign]))
        r1.append(np.interp(th, *rho[1, sign]))
        r2.append(np.interp(th, *rho[2, sign]))

    tau_idx, tau_bin, tau_a, tau_b, tau_labels = [], [], [], [], []
    tau_specs = [
        (sacc_io.TAU_PLUS.format(k=0), (0, "plus"), (2, "plus")),
        (sacc_io.TAU_PLUS.format(k=2), (2, "plus"), (1, "plus")),
    ]
    available = set(s.get_data_types())
    for dtype, ka, kb in tau_specs:
        if dtype not in available:
            continue
        for b in wl_bins:
            pair = (sacc_io.source_name(b), sacc_io.PSF_TRACER)
            idx = _filter_grid(s, s.indices(dtype, pair), grid)
            if len(idx) == 0:
                continue
            th = np.array([s.data[i].tags["theta"] for i in idx], float)
            tau_idx.append(idx)
            tau_bin.extend([b] * len(idx))
            tau_a.append(np.interp(th, *rho[ka]))
            tau_b.append(np.interp(th, *rho[kb]))
            tau_labels.extend((f"{dtype}:L{b}", k) for k in range(len(idx)))

    tau_indices = np.concatenate(tau_idx) if tau_idx else np.array([], dtype=int)
    model = PsfModel(
        xi_indices=np.asarray(xi_indices, dtype=int),
        xi_bin_a=np.asarray(bin_a, dtype=int),
        xi_bin_b=np.asarray(bin_b, dtype=int),
        xi_rho0=np.asarray(r0, float),
        xi_rho1=np.asarray(r1, float),
        xi_rho2=np.asarray(r2, float),
        tau_bin=np.asarray(tau_bin, dtype=int),
        tau_rho_alpha=np.concatenate(tau_a) if tau_a else np.array([], float),
        tau_rho_beta=np.concatenate(tau_b) if tau_b else np.array([], float),
        tau_labels=tau_labels,
    )
    return model, tau_indices


class Vector:
    """What :class:`Theory` reads: spectra, operators on the multipole nodes, n(z),
    data and covariance.

    ``nz``: {"L0": (z, n), ...}, every tracer on one uniform grid. ``data`` and
    ``cov`` are over the kept bands in block, pair, band order (:attr:`labels`),
    followed by any PSF tau points when ``psf`` is set; a None ``data`` is zeros
    until :meth:`Theory.fill`. Blocks may have different numbers of bands.
    """

    def __init__(
        self,
        blocks,
        nz,
        *,
        data=None,
        cov=None,
        psf=None,
        rows=None,
        ia_z_pivot=0.62,
        magnification=False,
        engine="cosmopower_mead2020_feedback",
    ):
        self.pairs = [p for b in blocks for p in b.pairs]
        self.keys = [f"{b.name}:{x}x{y}" for b in blocks for x, y in b.pairs]
        lmax = max(b.operator.shape[-1] for b in blocks) - 1
        self.ells = sparse_ells(lmax)
        interp = interpolation_matrix(self.ells, lmax)
        nband = max(b.operator.shape[-2] for b in blocks)
        ops, keep = [], []
        for b in blocks:
            op = b.operator
            if op.ndim == 2:
                op = np.broadcast_to(op, (len(b.pairs), *op.shape))
            k = np.ones(op.shape[:2], bool) if b.keep is None else np.asarray(b.keep)
            for o, kk in zip(op, k):
                full = np.zeros((nband, len(self.ells)))
                full[: o.shape[0]] = o @ interp[: o.shape[1]]
                ops.append(full)
                keep.append(np.r_[kk, np.zeros(nband - len(kk), bool)])
        self.operators = np.stack(ops)
        self.indices = np.flatnonzero(np.stack(keep).ravel())
        self.psf = psf
        self.rows = None if rows is None else np.asarray(rows, dtype=int)
        self.labels = [(self.keys[i // nband], int(i % nband)) for i in self.indices]
        if psf is not None:
            self.labels = self.labels + list(psf.tau_labels)
        n = len(self.indices) + (len(psf.tau_bin) if psf is not None else 0)
        self.data = np.zeros(n) if data is None else np.asarray(data, float)
        self.cov = np.eye(n) if cov is None else np.asarray(cov, float)
        s = np.sqrt(np.diag(self.cov))
        self.icov = np.linalg.inv(self.cov / np.outer(s, s)) / np.outer(s, s)
        seen = sorted(
            {t for p in self.pairs for t in p}, key=lambda t: (t[0] != "G", int(t[1:]))
        )
        self.gc_bins = [int(t[1:]) for t in seen if t[0] == "G"]
        self.wl_bins = [int(t[1:]) for t in seen if t[0] == "L"]
        self.nz = {}
        for t in seen:
            z, p = (np.asarray(v, float) for v in nz[t])
            self.nz[t] = (z, p / simpson(p, x=z))
        self.include_mag_bias = magnification and bool(self.gc_bins)
        self.ia_z_pivot = ia_z_pivot
        self.grid = Grid(max(z[-1] for z, _ in self.nz.values()), engine)

    @classmethod
    def from_sacc(
        cls,
        s,
        *,
        statistic=None,
        grid="reporting",
        xi_operator="hankel",
        xi_lmax=DEFAULT_REALSPACE_LMAX,
        cosebis_scale_cut=None,
        cosebis_n_fine=DEFAULT_COSEBIS_NFINE,
        cosebis_lmax=DEFAULT_REALSPACE_LMAX,
        psf=False,
        **kw,
    ):
        """Build a :class:`Vector` from SACC ``s`` for one cosmic-shear or 3x2pt
        statistic: harmonic E-mode spectra (``"cl"``), real-space ``xi_pm``
        (``"xi"``), or COSEBIs ``E_n`` (``"cosebis"``).

        When ``statistic`` is None and ``s`` holds exactly one of those three,
        it is picked automatically; a multi-statistic SACC must name one or pass
        through :func:`cut` first. With ``psf=True`` on ``"xi"``, the SACC's
        ``psf_rho{0,1,2}`` templates and ``galaxyPsf_tau{0,2}_xi_plus`` points
        enter the joint likelihood.
        """
        dtypes = set(s.get_data_types())
        present = []
        if dtypes & set(FAMILY):
            present.append("cl")
        if dtypes & set(XI_STAT):
            present.append("xi")
        if sacc_io.COSEBI_EE in dtypes:
            present.append("cosebis")
        if statistic is None:
            if len(present) == 1:
                statistic = present[0]
            else:
                raise ValueError(
                    f"SACC holds statistics {present}; pass statistic= or cut() first"
                )
        if psf and statistic != "xi":
            raise ValueError("psf=True is only supported for statistic='xi'")

        blocks, index, xi_meta = [], [], []
        if statistic == "cl":
            for dtype in [d for d in s.get_data_types() if d in FAMILY]:
                for pair in s.get_tracer_combinations(dtype):
                    idx = _filter_grid(s, s.indices(dtype, pair), grid)
                    if len(idx) == 0:
                        continue
                    window = s.get_bandpower_windows(idx)
                    op = np.zeros((len(idx), int(window.values.max()) + 1))
                    op[:, window.values.astype(int)] = window.weight.T
                    blocks.append(Block(dtype, [tuple(map(tracer, pair))], op[None]))
                    index.append(idx)
        elif statistic == "xi":
            for dtype in [d for d in s.get_data_types() if d in XI_STAT]:
                stat = XI_STAT[dtype]
                sign = "plus" if dtype == sacc_io.XI_PLUS else "minus"
                for pair in s.get_tracer_combinations(dtype):
                    idx = _filter_grid(s, s.indices(dtype, pair), grid)
                    if len(idx) == 0:
                        continue
                    pts = [s.data[i] for i in idx]
                    op = _xi_sacc_operator(stat, pts, xi_lmax, xi_operator)
                    tp = tuple(map(tracer, pair))
                    blocks.append(Block(dtype, [tp], op[None]))
                    index.append(idx)
                    a, b = int(tp[0][1:]), int(tp[1][1:])
                    for pt in pts:
                        xi_meta.append((sign, a, b, float(pt.tags["theta"])))
        elif statistic == "cosebis":
            cuts = sorted(
                {
                    (
                        float(s.data[i].tags["theta_min"]),
                        float(s.data[i].tags["theta_max"]),
                    )
                    for i in s.indices(sacc_io.COSEBI_EE)
                }
            )
            if cosebis_scale_cut is None:
                if len(cuts) != 1:
                    raise ValueError(
                        f"SACC holds COSEBIs scale cuts {cuts}; pass cosebis_scale_cut="
                    )
                scale_cut = cuts[0]
            else:
                scale_cut = (float(cosebis_scale_cut[0]), float(cosebis_scale_cut[1]))
            tags = {"theta_min": scale_cut[0], "theta_max": scale_cut[1]}
            for pair in s.get_tracer_combinations(sacc_io.COSEBI_EE):
                idx = np.asarray(s.indices(sacc_io.COSEBI_EE, pair, **tags), dtype=int)
                if len(idx) == 0:
                    continue
                modes = [int(s.data[i].tags["n"]) for i in idx]
                full_op = cosebis_ell_operator(
                    scale_cut[0],
                    scale_cut[1],
                    max(modes),
                    cosebis_lmax,
                    n_fine=cosebis_n_fine,
                    xi_operator=xi_operator,
                )
                op = full_op[[m - 1 for m in modes]]
                blocks.append(
                    Block(sacc_io.COSEBI_EE, [tuple(map(tracer, pair))], op[None])
                )
                index.append(idx)
        else:
            raise ValueError(f"unknown statistic {statistic!r}")

        if not index:
            raise ValueError(f"no points selected for statistic={statistic!r}")

        psf_model = None
        if psf:
            wl_bins = sorted(
                {
                    int(t[1:])
                    for b in blocks
                    for p in b.pairs
                    for t in p
                    if t.startswith("L")
                }
            )
            psf_model, tau_idx = _extract_psf(s, xi_meta, wl_bins, grid)
            if len(tau_idx):
                index.append(tau_idx)

        index = np.concatenate(index)
        nz = {
            tracer(n): (t.z, t.nz)
            for n, t in s.tracers.items()
            if getattr(t, "nz", None) is not None
        }
        cov = s.covariance.dense[np.ix_(index, index)]
        return cls(
            blocks, nz, data=s.mean[index], cov=cov, psf=psf_model, rows=index, **kw
        )


#: A per-bin parameter and the tracer it belongs to (``bias_2 -> G2``).
TRACER_PARAMETER = re.compile(
    r"(bias|mag_slope|m|delta_z_[GL]|stretch_[GL]|psf_alpha|psf_beta)_(\d+)"
)
PSF_SHARED_PARAMETERS = ("psf_alpha", "psf_beta")


def _is_psf_parameter(name):
    return name in PSF_SHARED_PARAMETERS or bool(
        re.fullmatch(r"psf_(alpha|beta)_(\d+)", name)
    )


def reads(vector, name):
    """Whether the theory of ``vector`` reads parameter ``name``: a per-bin
    parameter of a tracer it has (a magnification slope only with magnification),
    PSF leakage parameters when a PSF model is attached, IA with a shear bin,
    log T_AGN under the feedback engine, or anything else."""
    if name in PSF_SHARED_PARAMETERS:
        return getattr(vector, "psf", None) is not None
    match = TRACER_PARAMETER.fullmatch(name)
    if match:
        stem, i = match.groups()
        if stem in ("psf_alpha", "psf_beta"):
            return getattr(vector, "psf", None) is not None and int(i) in vector.wl_bins
        if stem == "mag_slope" and not vector.include_mag_bias:
            return False
        galaxy = stem in ("bias", "mag_slope", "delta_z_G", "stretch_G")
        return int(i) in (vector.gc_bins if galaxy else vector.wl_bins)
    if name == "HMCode_logT_AGN":
        return vector.grid.nonlinear_model == "mead2020_feedback"
    return name not in ("A_IA", "eta_IA") or bool(vector.wl_bins)


class Theory(JaxVector):
    """:class:`~.theory.jax_vector.JaxVector` on a :class:`Vector`, sampling either
    ln 10^10 A_s (``logA``) or S8 = sigma8 sqrt(Omega_m / 0.3), whichever ``names``
    or ``fixed`` holds, with optional two-parameter PSF leakage on ``xi_pm`` + ``tau``.

    In the S8 basis ln A_s follows from the sigma8 network, sigma8 being
    proportional to sqrt(A_s): cloelib's sigma8 at :attr:`REFERENCE_LOGA` and the
    point's other parameters fixes the scaling. That network is also the derived
    sigma8's, so the derived S8 is the sampled one to the network's departure from
    that proportionality (about 1e-5). The emulator is evaluated unclamped; in the
    S8 basis a point whose ln 10^10 A_s falls outside its training box is rejected
    (``enforce_box``, default on there; the status's ``in_box`` says which points).
    """

    #: ln 10^10 A_s at which the S8 basis evaluates the sigma8 network.
    REFERENCE_LOGA = 3.044

    def __init__(self, vector, names, *, fixed, enforce_box=None, **kw):
        self._psf = getattr(vector, "psf", None)
        s8_basis = "S8" in names or "S8" in fixed
        if s8_basis:
            self.COSMOLOGY = ("S8",) + JaxVector.COSMOLOGY[1:]
        # In the S8 basis (e.g. S8 in [0.1, 1.3]), low S8 / high omch2 maps to ln A_s
        # below the emulator's box (1.61), where its extrapolation is untrained; reject
        # such points by default.
        self._enforce_box = s8_basis if enforce_box is None else bool(enforce_box)
        super().__init__(vector, names, fixed=fixed, **kw)
        if self._psf is not None:
            self._bin_pos = {b: i for i, b in enumerate(self.wl_bins)}
            self._xi_idx = jnp.asarray(self._psf.xi_indices, dtype=int)
            self._xi_a = jnp.asarray(
                [self._bin_pos[b] for b in self._psf.xi_bin_a], dtype=int
            )
            self._xi_b = jnp.asarray(
                [self._bin_pos[b] for b in self._psf.xi_bin_b], dtype=int
            )
            self._xi_r0 = jnp.asarray(self._psf.xi_rho0, dtype=float)
            self._xi_r1 = jnp.asarray(self._psf.xi_rho1, dtype=float)
            self._xi_r2 = jnp.asarray(self._psf.xi_rho2, dtype=float)
            self._tau_b = jnp.asarray(
                [self._bin_pos[b] for b in self._psf.tau_bin], dtype=int
            )
            self._tau_ra = jnp.asarray(self._psf.tau_rho_alpha, dtype=float)
            self._tau_rb = jnp.asarray(self._psf.tau_rho_beta, dtype=float)

    def _check_parameters(self):
        all_names, all_fixed = list(self.names), dict(self.fixed)
        psf_names = [n for n in all_names if _is_psf_parameter(n)]
        psf_fixed = {n: v for n, v in all_fixed.items() if _is_psf_parameter(n)}
        if (psf_names or psf_fixed) and self._psf is None:
            raise ValueError(
                f"PSF parameters {sorted(set(psf_names) | set(psf_fixed))} supplied "
                "without a PSF model on the Vector"
            )
        allowed_psf = set(PSF_SHARED_PARAMETERS) | {
            f"psf_{k}_{i}" for k in ("alpha", "beta") for i in self.wl_bins
        }
        bad = sorted((set(psf_names) | set(psf_fixed)) - allowed_psf)
        if bad:
            raise ValueError(
                f"PSF parameters {bad} do not match shear bins {self.wl_bins}"
            )
        both = sorted(set(psf_names) & set(psf_fixed))
        if both:
            raise ValueError(f"{both} are both sampled and fixed")
        self.names = [n for n in all_names if not _is_psf_parameter(n)]
        self.fixed = {n: v for n, v in all_fixed.items() if not _is_psf_parameter(n)}
        try:
            super()._check_parameters()
        finally:
            self.names = all_names
            self.fixed = all_fixed

    def cosmology(self, theta):
        c = super().cosmology(theta)
        if self.COSMOLOGY[0] != "S8":
            return c
        ref = {**c, "logA": jnp.asarray(self.REFERENCE_LOGA)}
        background = self._make_background(ref)
        sigma = sigma8(
            background,
            ref["logT"] if self.feedback else None,
            self.nonlinear_model,
        )
        omega_m = background.Omega_m0
        target = self._get(theta, "S8", np.nan) / jnp.sqrt(omega_m / 0.3)
        return {**c, "logA": self.REFERENCE_LOGA + 2 * jnp.log(target / sigma)}

    def _psf_vectors(self, theta):
        shared_a = self._get(theta, "psf_alpha", 0.0)
        shared_b = self._get(theta, "psf_beta", 0.0)
        alpha = jnp.stack(
            [self._get(theta, f"psf_alpha_{b}", shared_a) for b in self.wl_bins]
        )
        beta = jnp.stack(
            [self._get(theta, f"psf_beta_{b}", shared_b) for b in self.wl_bins]
        )
        aa, ab = alpha[self._xi_a], alpha[self._xi_b]
        ba, bb = beta[self._xi_a], beta[self._xi_b]
        xi_sys = (
            aa * ab * self._xi_r0
            + ba * bb * self._xi_r1
            + (aa * bb + ab * ba) * self._xi_r2
        )
        tau = alpha[self._tau_b] * self._tau_ra + beta[self._tau_b] * self._tau_rb
        return xi_sys, tau

    def _model_with_status(self, theta):
        bands, status = self._bands_with_status(theta)
        vec = bands[self.selection]
        if self._psf is not None:
            xi_sys, tau = self._psf_vectors(theta)
            vec = vec.at[self._xi_idx].add(xi_sys)
            if len(self._psf.tau_bin):
                vec = jnp.concatenate([vec, tau])
        return vec, status

    def _chi2_with_status(self, theta):
        vec, status = self._model_with_status(theta)
        delta = vec - self.data
        chi2 = delta @ (self.icov @ delta)
        valid = (status["residual"] < 1e-9) & jnp.isfinite(chi2)
        if self._enforce_box:
            valid = valid & status["in_box"]
        return chi2, valid, status["in_box"]

    def model(self, theta):
        """The model of the kept bands (plus tau when PSF is active), in
        :attr:`Vector.labels` order."""
        return self._model_with_status(theta)[0]

    def fill(self, theta):
        """Set the data to the model at ``theta`` (a noiseless vector); returns it."""
        self.data = np.asarray(jax.jit(self.model)(jnp.asarray(theta, float)))
        self._jit_chi2 = jax.jit(self._chi2_with_status)
        return self.data


# --------------------------------------------------------------------------- #
# scale cuts
# --------------------------------------------------------------------------- #
def cut(
    s,
    *,
    statistic="cl",
    families=("GG", "GL", "LL"),
    shear=None,
    lens_ell_min=None,
    lens_k_max=None,
    lens_source_pairs=None,
    reference=None,
    theta=None,
    xi_plus=None,
    xi_minus=None,
    scale_cut=None,
    modes=None,
    grid="reporting",
    drop_bins=(),
    include_psf=False,
):
    """A copy of SACC ``s`` with the bands of a scale-cut configuration.

    Supports three statistics:

    - ``statistic="cl"`` (default): harmonic E-mode spectra (:data:`FAMILY`) of
      ``families``; in shear spectra the bands with ``shear[0] < ell < shear[1]``;
      in spectra with a lens leg, galaxy autos only, galaxy-shear pairs
      ``(lens, source)`` of ``lens_source_pairs`` only, and bands with
      ``lens_ell_min < ell < k_max h chi(<z>)``.
    - ``statistic="xi"``: real-space ``xi_plus`` / ``xi_minus`` on ``grid``
      within ``xi_plus=(lo, hi)`` and ``xi_minus=(lo, hi)`` (or shared
      ``theta=(lo, hi)``, inclusive). With ``include_psf=True``, retains
      ``psf_rho{0,1,2}`` and ``galaxyPsf_tau{0,2}_xi_plus`` on ``grid``.
    - ``statistic="cosebis"``: ``galaxy_shear_cosebi_ee`` for ``scale_cut=(tmin, tmax)``
      (optional when unique) and mode range ``modes=(n_min, n_max)`` (1-based inclusive).

    ``drop_bins`` removes any pair involving those 0-based source bin indices.
    """
    dropped = {sacc_io.source_name(int(b)) for b in drop_bins}
    keep = []
    if statistic == "cl":
        if lens_k_max:
            background = camb_background(reference)
            chi = {}
            for name, t in s.tracers.items():
                if name.startswith("lens_"):
                    zbar = np.trapezoid(t.z * t.nz, t.z) / np.trapezoid(t.nz, t.z)
                    chi[tracer(name)] = float(background.comoving_distance(zbar))
        pairs = {tuple(p) for p in lens_source_pairs or ()}
        for i, point in enumerate(s.data):
            family = FAMILY.get(point.data_type)
            if family not in families:
                continue
            if dropped & set(point.tracers):
                continue
            if grid is not None and point.tags.get("grid", grid) != grid:
                continue
            a, b = sorted(map(tracer, point.tracers))
            ell = point.get_tag("ell")
            if family == "LL":
                if shear is None:
                    keep.append(i)
                    continue
                lo, hi = shear
            elif family == "GG" and a != b:
                continue
            elif family == "GL" and (int(a[1:]), int(b[1:])) not in pairs:
                continue
            else:
                lo = lens_ell_min
                legs = [t for t in (a, b) if t[0] == "G"]
                hi = min(lens_k_max[family] * reference["h"] * chi[t] for t in legs)
            if lo < ell < hi:
                keep.append(i)
    elif statistic == "xi":
        bounds = {
            sacc_io.XI_PLUS: xi_plus if xi_plus is not None else theta,
            sacc_io.XI_MINUS: xi_minus if xi_minus is not None else theta,
        }
        for i, point in enumerate(s.data):
            if grid is not None and point.tags.get("grid", grid) != grid:
                continue
            dt = point.data_type
            if dt in bounds:
                if dropped & set(point.tracers):
                    continue
                bnds = bounds[dt]
                if bnds is None:
                    keep.append(i)
                else:
                    th = point.get_tag("theta")
                    if bnds[0] <= th <= bnds[1]:
                        keep.append(i)
            elif include_psf and dt in PSF_RHO_TYPES:
                keep.append(i)
            elif include_psf and dt in PSF_TAU_TYPES:
                if not (dropped & set(point.tracers)):
                    keep.append(i)
    elif statistic == "cosebis":
        target_cut = (
            (float(scale_cut[0]), float(scale_cut[1]))
            if scale_cut is not None
            else None
        )
        for i, point in enumerate(s.data):
            if point.data_type != sacc_io.COSEBI_EE:
                continue
            if dropped & set(point.tracers):
                continue
            if target_cut is not None:
                pt_cut = (
                    float(point.get_tag("theta_min")),
                    float(point.get_tag("theta_max")),
                )
                if pt_cut != target_cut:
                    continue
            if modes is not None:
                n = int(point.get_tag("n"))
                if not (modes[0] <= n <= modes[1]):
                    continue
            keep.append(i)
    else:
        raise ValueError(f"unknown statistic {statistic!r}")
    out = s.copy()
    out.keep_indices(np.array(keep, dtype=int))
    return out


# --------------------------------------------------------------------------- #
# pure-theory SACC prediction and box-boundary diagnostics
# --------------------------------------------------------------------------- #
def _nu_density_today(m_nu):
    """CAMB's present-day massive-neutrino physical density omega_nu(0) of one
    species of mass ``m_nu`` (cloelib's traced background's)."""
    return float(density_tables(float(m_nu), int(m_nu > 0))[1][-1])


def _normalize_params(params, vector):
    """Convert either CLOE native or UNIONS fiducial parameter dicts to ``Theory`` fixed args."""
    p = dict(params)
    if not np.isclose(float(p.get("w0", -1.0)), -1.0) or not np.isclose(
        float(p.get("wa", 0.0)), 0.0
    ):
        raise ValueError(
            "CLOE-JAX CosmoPower emulator supports flat LCDM only (w0=-1, wa=0)"
        )
    h = float(p["h"])
    m_nu = float(p.get("m_nu", 0.06))
    nu_today = _nu_density_today(m_nu)
    if "ombh2" in p and "omch2" in p:
        ombh2 = float(p["ombh2"])
        omch2 = float(p["omch2"])
        omega_m = (omch2 + ombh2 + nu_today) / h**2
    elif "Omega_c" in p and "Omega_b" in p:
        ombh2 = float(p["Omega_b"]) * h**2
        omch2 = float(p["Omega_c"]) * h**2
        omega_m = (omch2 + ombh2 + nu_today) / h**2
    elif "Omega_m" in p and "Omega_b" in p:
        omega_m = float(p["Omega_m"])
        ombh2 = float(p["Omega_b"]) * h**2
        omch2 = omega_m * h**2 - ombh2 - nu_today
    else:
        raise ValueError(
            "params must provide (omch2, ombh2), (Omega_c, Omega_b), or (Omega_m, Omega_b)"
        )

    out = {
        "omch2": omch2,
        "ombh2": ombh2,
        "h": h,
        "n_s": float(p["n_s"]),
        "m_nu": m_nu,
    }
    if "logA" in p:
        out["logA"] = float(p["logA"])
    elif "A_s" in p:
        out["logA"] = float(np.log(1e10 * float(p["A_s"])))
    elif "S8" in p:
        out["S8"] = float(p["S8"])
    elif "sigma_8" in p or "sigma8" in p:
        s8 = float(p.get("sigma_8", p.get("sigma8"))) * np.sqrt(omega_m / 0.3)
        out["S8"] = float(s8)
    else:
        raise ValueError("params must provide one of logA, A_s, S8, sigma_8, or sigma8")

    if vector.grid.nonlinear_model == "mead2020_feedback":
        if "HMCode_logT_AGN" in p:
            out["HMCode_logT_AGN"] = float(p["HMCode_logT_AGN"])
        elif "logT_AGN" in p:
            out["HMCode_logT_AGN"] = float(p["logT_AGN"])
        else:
            raise ValueError(
                "feedback engine requires HMCode_logT_AGN (or logT_AGN) in params"
            )

    skip = {
        "omch2",
        "ombh2",
        "Omega_c",
        "Omega_m",
        "Omega_b",
        "h",
        "n_s",
        "m_nu",
        "logA",
        "A_s",
        "S8",
        "sigma_8",
        "sigma8",
        "HMCode_logT_AGN",
        "logT_AGN",
        "w0",
        "wa",
    }
    for k, val in p.items():
        if k not in skip and reads(vector, k):
            out[k] = float(val)
    return out


def predict(
    params,
    s,
    *,
    engine="cosmopower_mead2020_feedback",
    ia_z_pivot=0.62,
    magnification=False,
    xi_operator="hankel",
    xi_lmax=DEFAULT_REALSPACE_LMAX,
    cosebis_n_fine=DEFAULT_COSEBIS_NFINE,
    cosebis_lmax=DEFAULT_REALSPACE_LMAX,
    enforce_box=True,
    correction_reference=None,
):
    """Pure CLOE-JAX theory prediction for every row of SACC ``s``.

    Returns a 1-D array shaped like ``s.mean`` in ``s.data`` order: predictions for
    harmonic E-mode spectra (:data:`FAMILY`), real-space ``xi_pm`` on every grid, and
    COSEBIs ``E_n`` for every scale cut; exact zeros for B-modes and PSF ``rho``/``tau``.
    Accepts either CLOE native keys (``omch2``, ``ombh2``, ``logA``/``S8``,
    ``HMCode_logT_AGN``) or UNIONS fiducial keys (``Omega_m``, ``Omega_b``,
    ``S8``/``sigma_8``, ``logT_AGN``). Raises ``ValueError`` on unsupported data types,
    non-LCDM ``w0``/``wa``, or cosmologies outside the emulator training box when
    ``enforce_box=True``.
    """
    out = np.zeros(len(s.mean), dtype=float)
    cl_groups, xi_groups, cos_groups = {}, {}, {}
    unique_pairs = {}
    lmax = 0

    for i, dp in enumerate(s.data):
        dt = dp.data_type
        if dt in ZERO_COSMO_TYPES:
            continue
        pair = tuple(map(tracer, dp.tracers))
        if dt in FAMILY:
            key = (dt, pair, id(dp.tags.get("window")))
            cl_groups.setdefault(key, []).append(i)
        elif dt in XI_STAT:
            key = (dt, pair, dp.tags.get("grid"))
            xi_groups.setdefault(key, []).append(i)
            lmax = max(lmax, int(xi_lmax))
        elif dt == sacc_io.COSEBI_EE:
            key = (pair, float(dp.tags["theta_min"]), float(dp.tags["theta_max"]))
            cos_groups.setdefault(key, []).append(i)
            lmax = max(lmax, int(cosebis_lmax))
        else:
            raise ValueError(f"cloe.predict has no theory for data type {dt!r}")
        unique_pairs.setdefault(pair, len(unique_pairs))

    if not unique_pairs:
        return out

    cl_windows = {}
    for key, rows in cl_groups.items():
        w = s.get_bandpower_windows(rows)
        cl_windows[key] = w
        lmax = max(lmax, int(w.values.max()))

    nz = {
        tracer(n): (t.z, t.nz)
        for n, t in s.tracers.items()
        if getattr(t, "nz", None) is not None
    }
    pairs_list = list(unique_pairs)
    vec = Vector(
        [Block("cl", pairs_list, np.ones((1, lmax + 1)))],
        nz,
        engine=engine,
        ia_z_pivot=ia_z_pivot,
        magnification=magnification,
    )
    fixed = _normalize_params(params, vec)
    kw = {"enforce_box": enforce_box}
    if correction_reference is not None:
        kw["correction_reference"] = correction_reference
    model = Theory(vec, [], fixed=fixed, **kw)
    nodes, status = jax.jit(model.spectra)(jnp.zeros(0))
    if enforce_box and not bool(status["in_box"]):
        raise ValueError(
            "cosmology is outside the CosmoPower-JAX emulator training box"
        )
    cl = np.asarray(nodes) @ interpolation_matrix(vec.ells, lmax).T

    for key, rows in cl_groups.items():
        _, pair, _ = key
        w = cl_windows[key]
        out[rows] = w.weight.T @ cl[unique_pairs[pair], w.values.astype(int)]

    for (dt, pair, _), rows in xi_groups.items():
        pts = [s.data[i] for i in rows]
        op = _xi_sacc_operator(XI_STAT[dt], pts, int(xi_lmax), xi_operator)
        out[rows] = op @ cl[unique_pairs[pair], : op.shape[1]]

    for (pair, tmin, tmax), rows in cos_groups.items():
        modes = [int(s.data[i].tags["n"]) for i in rows]
        full_op = cosebis_ell_operator(
            tmin,
            tmax,
            max(modes),
            int(cosebis_lmax),
            n_fine=cosebis_n_fine,
            xi_operator=xi_operator,
        )
        op = full_op[[m - 1 for m in modes]]
        out[rows] = op @ cl[unique_pairs[pair], : op.shape[1]]

    return out


def box_edge_fraction(model, samples, weights=None, margin=0.05):
    """Weighted fraction of posterior ``samples`` within ``margin`` of the
    CosmoPower-JAX ``ln 10^10 A_s`` training-box edges ``[1.61, 5.0]`` (or outside).

    ``samples`` is either a 2-D array ``(n_samples, len(model.names))`` in
    ``model.names`` order or a mapping ``{name: 1-D array}``. Nonzero values flag
    broad-``Omega_m`` / low-S/N chains that press against the emulator boundary.
    """
    if isinstance(samples, dict):
        theta = jnp.stack(
            [jnp.asarray(samples[n], float) for n in model.names], axis=-1
        )
    else:
        theta = jnp.asarray(samples, float)
    log_a = np.asarray(jax.jit(jax.vmap(lambda x: model.cosmology(x)["logA"]))(theta))
    lo, hi = CP_EMULATOR_BOUNDS["lnAs"]
    near = (log_a <= lo + float(margin)) | (log_a >= hi - float(margin))
    if weights is None:
        return float(np.mean(near))
    w = np.asarray(weights, float)
    return float(np.sum(w * near) / np.sum(w))
