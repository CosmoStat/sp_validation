"""Data vectors, SACC loading, scale cuts, and the two-point statistic registry.

Each supported statistic (``"cl"``, ``"xi"``, ``"cosebis"``) is registered in
:data:`STATISTICS` with three self-contained hooks: ``select_rows`` (scale
cuts), ``build_blocks`` (linear operators for :meth:`DataVector.from_sacc`),
and ``predict_sacc`` (projection from ``C_ell`` for :func:`~.theory.predict`).
Adding a new two-point statistic means registering one :class:`StatisticSpec`
here, without editing :mod:`.theory`, :mod:`.likelihood`, or :mod:`.probe`.

Pure NumPy/SciPy at import time (no JAX).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.integrate import simpson
from scipy.linalg import cho_factor, cho_solve

from .. import sacc_io
from . import operators
from .systematics import (
    PSF_RHO_TYPES,
    PSF_RHO_TYPES_2P,
    PSF_TAU_TYPES,
    PSF_TAU_TYPES_2P,
    PsfLeakage,
    _filter_grid,
)

#: SACC harmonic data type -> spectrum family.
FAMILY = {sacc_io.CL_GG: "GG", sacc_io.CL_GE: "GL", sacc_io.CL_EE: "LL"}
#: SACC real-space data type -> operator statistic key.
XI_STAT = {
    sacc_io.XI_PLUS: "xip",
    sacc_io.XI_MINUS: "xim",
    sacc_io.GAMMA_T: "gammat",
    sacc_io.W_THETA: "w",
}
#: SACC real-space data type -> spectrum family.
XI_FAMILY = {
    sacc_io.XI_PLUS: "LL",
    sacc_io.XI_MINUS: "LL",
    sacc_io.GAMMA_T: "GL",
    sacc_io.W_THETA: "GG",
}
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


def tracer_label(name: str) -> str:
    """Theory label of a SACC tracer: ``source_2 -> L2``, ``lens_0 -> G0``."""
    kind, i = name.rsplit("_", 1)
    return {"source": "L", "lens": "G"}[kind] + i


@dataclass
class Block:
    """One statistic block: tracer pairs, linear operator ``(n_pair, n_band, lmax+1)``
    or ``(n_band, lmax+1)``, and optional boolean keep mask."""

    name: str
    pairs: list
    operator: np.ndarray
    keep: np.ndarray | None = None


def camb_background(cosmology: dict[str, float]):
    """cloelib's CAMB background of a flat LCDM cosmology with one massive neutrino."""
    from cloelib.cosmology.camb_cosmology import CAMBBackground

    m_nu = float(cosmology["m_nu"])
    return CAMBBackground(
        H0=100 * cosmology["h"],
        Omega_b0=cosmology["Omega_b"],
        Omega_cdm0=cosmology["Omega_c"],
        Omega_k0=0.0,
        As=cosmology["A_s"],
        ns=cosmology["n_s"],
        mnu=m_nu,
        w0=-1.0,
        wa=0.0,
        gamma_MG=0.545,
        N_mnu=int(m_nu > 0),
    )


@dataclass(frozen=True)
class StatisticSpec:
    """Self-contained definition of one two-point statistic for :func:`cut`,
    :meth:`DataVector.from_sacc`, and :func:`~.theory.predict`."""

    name: str
    data_types: frozenset[str]
    select_rows: Callable
    build_blocks: Callable
    prepare_predict: Callable
    apply_predict: Callable


# --------------------------------------------------------------------------- #
# Registered statistics: cl, xi, cosebis
# --------------------------------------------------------------------------- #
def _lens_chi_bar(s, reference) -> dict[str, float]:
    """Comoving distance [Mpc] at the mean redshift of each lens tracer in ``s``."""
    background = camb_background(reference)
    chi = {}
    for name, t in s.tracers.items():
        if name.startswith("lens_"):
            zbar = np.trapezoid(t.z * t.nz, t.z) / np.trapezoid(t.nz, t.z)
            chi[tracer_label(name)] = float(background.comoving_distance(zbar))
    return chi


def _select_cl(
    s,
    *,
    dropped,
    grid="reporting",
    families=("GG", "GL", "LL"),
    shear=None,
    lens_ell_min=None,
    lens_k_max=None,
    lens_source_pairs=None,
    reference=None,
):
    chi = _lens_chi_bar(s, reference) if lens_k_max else {}
    pairs = {tuple(p) for p in lens_source_pairs or ()}
    keep = []
    for i, point in enumerate(s.data):
        family = FAMILY.get(point.data_type)
        if family not in families:
            continue
        if dropped & set(point.tracers):
            continue
        if grid is not None and point.tags.get("grid", grid) != grid:
            continue
        a, b = sorted(map(tracer_label, point.tracers))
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
    return keep


def _build_cl_blocks(s, *, grid="reporting", **_):
    blocks, index = [], []
    for dtype in [d for d in s.get_data_types() if d in FAMILY]:
        for pair in s.get_tracer_combinations(dtype):
            idx = _filter_grid(s, s.indices(dtype, pair), grid)
            if len(idx) == 0:
                continue
            window = s.get_bandpower_windows(idx)
            op = np.zeros((len(idx), int(window.values.max()) + 1))
            op[:, window.values.astype(int)] = window.weight.T
            blocks.append(Block(dtype, [tuple(map(tracer_label, pair))], op[None]))
            index.append(idx)
    return blocks, index, {}


def _prepare_cl_predict(s, rows, **_):
    groups = {}
    for i in rows:
        dp = s.data[i]
        pair = tuple(map(tracer_label, dp.tracers))
        key = (dp.data_type, pair, id(dp.tags.get("window")))
        groups.setdefault(key, []).append(i)
    windows = {}
    lmax = 0
    for key, idx in groups.items():
        w = s.get_bandpower_windows(idx)
        windows[key] = w
        lmax = max(lmax, int(w.values.max()))
    return lmax, (groups, windows)


def _apply_cl_predict(s, state, cl, pair_index, out, **_):
    groups, windows = state
    for key, idx in groups.items():
        dt, pair, _ = key
        w = windows[key]
        slot = pair_index.get((dt, pair), pair_index.get(pair))
        out[idx] = w.weight.T @ cl[slot, w.values.astype(int)]


def _select_xi(
    s,
    *,
    dropped,
    grid="reporting",
    families=("GG", "GL", "LL"),
    theta=None,
    xi_plus=None,
    xi_minus=None,
    gammat=None,
    w=None,
    lens_r_min=None,
    lens_source_pairs=None,
    lens_autos_only=False,
    reference=None,
    include_psf=False,
    psf_use_eta=True,
    psf_include_tau=True,
):
    bounds = {
        sacc_io.XI_PLUS: xi_plus if xi_plus is not None else theta,
        sacc_io.XI_MINUS: xi_minus if xi_minus is not None else theta,
        sacc_io.GAMMA_T: gammat if gammat is not None else theta,
        sacc_io.W_THETA: w if w is not None else theta,
    }
    chi = _lens_chi_bar(s, reference) if lens_r_min else {}
    if lens_r_min:
        invalid = set(lens_r_min) - {"GG", "GL"}
        if invalid:
            raise ValueError(
                f"lens_r_min only applies to GG/GL families, got {sorted(invalid)}"
            )
    pairs = (
        {tuple(p) for p in lens_source_pairs} if lens_source_pairs is not None else None
    )
    rho_types = PSF_RHO_TYPES if psf_use_eta else PSF_RHO_TYPES_2P
    tau_types = PSF_TAU_TYPES if psf_use_eta else PSF_TAU_TYPES_2P
    keep = []
    for i, point in enumerate(s.data):
        if grid is not None and point.tags.get("grid", grid) != grid:
            continue
        dt = point.data_type
        if dt in bounds:
            family = XI_FAMILY[dt]
            if family not in families:
                continue
            if dropped & set(point.tracers):
                continue
            a, b = sorted(map(tracer_label, point.tracers))
            if family == "GG" and lens_autos_only and a != b:
                continue
            if family == "GL" and pairs is not None:
                if (int(a[1:]), int(b[1:])) not in pairs:
                    continue
            th = float(point.get_tag("theta"))
            bnds = bounds[dt]
            if bnds is not None and not (bnds[0] <= th <= bnds[1]):
                continue
            if lens_r_min and family in lens_r_min:
                legs = [t for t in (a, b) if t[0] == "G"]
                r_min_mpc = float(lens_r_min[family]) / float(reference["h"])
                th_min = max(r_min_mpc / chi[t] / operators.ARCMIN for t in legs)
                if th < th_min:
                    continue
            keep.append(i)
        elif include_psf and "LL" in families and dt in rho_types:
            keep.append(i)
        elif include_psf and "LL" in families and psf_include_tau and dt in tau_types:
            if not (dropped & set(point.tracers)):
                keep.append(i)
    return keep


def _build_xi_blocks(
    s,
    *,
    grid="reporting",
    xi_operator="hankel",
    xi_lmax=operators.DEFAULT_REALSPACE_LMAX,
    **_,
):
    blocks, index, xi_meta = [], [], []
    offset = 0
    for dtype in [d for d in s.get_data_types() if d in XI_STAT]:
        stat = XI_STAT[dtype]
        is_shear_xi = dtype in (sacc_io.XI_PLUS, sacc_io.XI_MINUS)
        sign = "plus" if dtype == sacc_io.XI_PLUS else "minus"
        for pair in s.get_tracer_combinations(dtype):
            idx = _filter_grid(s, s.indices(dtype, pair), grid)
            if len(idx) == 0:
                continue
            pts = [s.data[i] for i in idx]
            op = operators.xi_points(stat, pts, xi_lmax, xi_operator)
            tp = tuple(map(tracer_label, pair))
            blocks.append(Block(dtype, [tp], op[None]))
            index.append(idx)
            if is_shear_xi:
                a, b = int(tp[0][1:]), int(tp[1][1:])
                for pos, pt in enumerate(pts):
                    xi_meta.append((offset + pos, sign, a, b, float(pt.tags["theta"])))
            offset += len(pts)
    return blocks, index, {"xi_meta": xi_meta}


def _prepare_xi_predict(s, rows, *, xi_lmax=operators.DEFAULT_REALSPACE_LMAX, **_):
    groups = {}
    for i in rows:
        dp = s.data[i]
        pair = tuple(map(tracer_label, dp.tracers))
        key = (dp.data_type, pair, dp.tags.get("grid"))
        groups.setdefault(key, []).append(i)
    return (int(xi_lmax) if groups else 0), groups


def _apply_xi_predict(
    s,
    groups,
    cl,
    pair_index,
    out,
    *,
    xi_operator="hankel",
    xi_lmax=operators.DEFAULT_REALSPACE_LMAX,
    **_,
):
    for (dt, pair, _), idx in groups.items():
        pts = [s.data[i] for i in idx]
        op = operators.xi_points(XI_STAT[dt], pts, int(xi_lmax), xi_operator)
        slot = pair_index.get((dt, pair), pair_index.get(pair))
        out[idx] = op @ cl[slot, : op.shape[1]]


def _select_cosebis(s, *, dropped, scale_cut=None, modes=None):
    target_cut = (
        (float(scale_cut[0]), float(scale_cut[1])) if scale_cut is not None else None
    )
    keep = []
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
    return keep


def _build_cosebis_blocks(
    s,
    *,
    cosebis_scale_cut=None,
    cosebis_n_fine=operators.DEFAULT_COSEBIS_NFINE,
    cosebis_lmax=operators.DEFAULT_REALSPACE_LMAX,
    xi_operator="hankel",
    **_,
):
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
    blocks, index = [], []
    for pair in s.get_tracer_combinations(sacc_io.COSEBI_EE):
        idx = np.asarray(s.indices(sacc_io.COSEBI_EE, pair, **tags), dtype=int)
        if len(idx) == 0:
            continue
        modes = [int(s.data[i].tags["n"]) for i in idx]
        full_op = operators.cosebis(
            scale_cut[0],
            scale_cut[1],
            max(modes),
            cosebis_lmax,
            n_fine=cosebis_n_fine,
            xi_operator=xi_operator,
        )
        op = full_op[[m - 1 for m in modes]]
        blocks.append(
            Block(sacc_io.COSEBI_EE, [tuple(map(tracer_label, pair))], op[None])
        )
        index.append(idx)
    return blocks, index, {}


def _prepare_cosebis_predict(
    s, rows, *, cosebis_lmax=operators.DEFAULT_REALSPACE_LMAX, **_
):
    groups = {}
    for i in rows:
        dp = s.data[i]
        pair = tuple(map(tracer_label, dp.tracers))
        key = (pair, float(dp.tags["theta_min"]), float(dp.tags["theta_max"]))
        groups.setdefault(key, []).append(i)
    return (int(cosebis_lmax) if groups else 0), groups


def _apply_cosebis_predict(
    s,
    groups,
    cl,
    pair_index,
    out,
    *,
    cosebis_n_fine=operators.DEFAULT_COSEBIS_NFINE,
    cosebis_lmax=operators.DEFAULT_REALSPACE_LMAX,
    xi_operator="hankel",
    **_,
):
    for (pair, tmin, tmax), idx in groups.items():
        modes = [int(s.data[i].tags["n"]) for i in idx]
        full_op = operators.cosebis(
            tmin,
            tmax,
            max(modes),
            int(cosebis_lmax),
            n_fine=cosebis_n_fine,
            xi_operator=xi_operator,
        )
        op = full_op[[m - 1 for m in modes]]
        slot = pair_index.get((sacc_io.COSEBI_EE, pair), pair_index.get(pair))
        out[idx] = op @ cl[slot, : op.shape[1]]


STATISTICS: dict[str, StatisticSpec] = {
    "cl": StatisticSpec(
        "cl",
        frozenset(FAMILY),
        _select_cl,
        _build_cl_blocks,
        _prepare_cl_predict,
        _apply_cl_predict,
    ),
    "xi": StatisticSpec(
        "xi",
        frozenset(XI_STAT),
        _select_xi,
        _build_xi_blocks,
        _prepare_xi_predict,
        _apply_xi_predict,
    ),
    "cosebis": StatisticSpec(
        "cosebis",
        frozenset({sacc_io.COSEBI_EE}),
        _select_cosebis,
        _build_cosebis_blocks,
        _prepare_cosebis_predict,
        _apply_cosebis_predict,
    ),
}


def detect_statistics(s) -> list[str]:
    """Registered statistic names present in SACC ``s``."""
    dtypes = set(s.get_data_types())
    return [name for name, spec in STATISTICS.items() if dtypes & spec.data_types]


def cut(
    s,
    *,
    statistic: str = "cl",
    drop_bins: tuple[int, ...] = (),
    **kwargs,
):
    """Return a copy of SACC ``s`` retaining only the bands passing ``statistic``'s cut."""
    if statistic not in STATISTICS:
        raise ValueError(f"unknown statistic {statistic!r}")
    dropped = {sacc_io.source_name(int(b)) for b in drop_bins}
    keep = STATISTICS[statistic].select_rows(s, dropped=dropped, **kwargs)
    out = s.copy()
    out.keep_indices(np.array(keep, dtype=int))
    return out


# --------------------------------------------------------------------------- #
# DataVector
# --------------------------------------------------------------------------- #
class DataVector:
    """Observable data vector, linear ``C_ell`` operators, ``n(z)``, covariance,
    and attached additive systematics.

    ``nz`` maps tracer labels (``"L0"``, ``"G0"``, ...) to ``(z, n(z))`` on one
    uniform redshift grid. ``data`` and ``cov`` follow block, pair, band order
    (:attr:`labels`), followed by any auxiliary points from :attr:`systematics`.
    """

    def __init__(
        self,
        blocks: list[Block],
        nz: dict[str, tuple[np.ndarray, np.ndarray]],
        *,
        data: np.ndarray | None = None,
        cov: np.ndarray | None = None,
        systematics: tuple = (),
        rows: np.ndarray | None = None,
        ia_z_pivot: float = 0.62,
        ia_model: str = "NLA",
        magnification: bool = False,
        nonlinear_bias: bool = False,
        nlbias_coevolution: bool = False,
        engine: str = "cosmopower_mead2020_feedback",
    ):
        self.pairs = [p for b in blocks for p in b.pairs]
        self.keys = [f"{b.name}:{x}x{y}" for b in blocks for x, y in b.pairs]
        lmax = max(b.operator.shape[-1] for b in blocks) - 1
        self.ells = operators.sparse_ells(lmax)
        interp = operators.interpolation_matrix(self.ells, lmax)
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
        self.systematics = tuple(systematics)
        self.rows = None if rows is None else np.asarray(rows, dtype=int)
        self.labels = [(self.keys[i // nband], int(i % nband)) for i in self.indices]
        for sys in self.systematics:
            self.labels = self.labels + list(sys.extra_labels)
        n = len(self.labels)
        self.data = np.zeros(n) if data is None else np.asarray(data, float)
        self.cov = np.eye(n) if cov is None else np.asarray(cov, float)
        if self.cov.shape != (n, n):
            raise ValueError(f"cov must have shape ({n}, {n}); got {self.cov.shape}")
        if not np.all(np.isfinite(self.cov)):
            raise ValueError("cov must be finite")
        self.cov = 0.5 * (self.cov + self.cov.T)
        diag = np.diag(self.cov)
        if not np.all(diag > 0):
            raise ValueError("cov diagonal must be strictly positive")
        s = np.sqrt(diag)
        corr = self.cov / np.outer(s, s)
        try:
            fac = cho_factor(corr)
        except np.linalg.LinAlgError as exc:
            raise ValueError("cov must be symmetric positive definite") from exc
        self.icov = cho_solve(fac, np.eye(n)) / np.outer(s, s)
        self.icov = 0.5 * (self.icov + self.icov.T)

        seen = sorted(
            {t for p in self.pairs for t in p}, key=lambda t: (t[0] != "G", int(t[1:]))
        )
        self.gc_bins = [int(t[1:]) for t in seen if t[0] == "G"]
        self.wl_bins = [int(t[1:]) for t in seen if t[0] == "L"]
        self.nz = {}
        for t in seen:
            z, p = (np.asarray(v, float) for v in nz[t])
            self.nz[t] = (z, p / simpson(p, x=z))
        self.include_mag_bias = bool(magnification and self.gc_bins)
        self.include_nl_bias = bool(nonlinear_bias and self.gc_bins)
        self.nlbias_coevolution = bool(nlbias_coevolution)
        if ia_model not in ("NLA", "TATT"):
            raise ValueError(f"unknown ia_model {ia_model!r}; choose 'NLA' or 'TATT'")
        self.ia_model = str(ia_model)
        self.ia_z_pivot = float(ia_z_pivot)
        self.engine = engine

    @property
    def psf(self) -> PsfLeakage | None:
        """Attached :class:`~.systematics.PsfLeakage`, or ``None``."""
        for sys in self.systematics:
            if isinstance(sys, PsfLeakage):
                return sys
        return None

    @classmethod
    def from_sacc(
        cls,
        s,
        *,
        statistic: str | None = None,
        grid: str | None = "reporting",
        xi_operator: str = "hankel",
        xi_lmax: int = operators.DEFAULT_REALSPACE_LMAX,
        cosebis_scale_cut: tuple[float, float] | None = None,
        cosebis_n_fine: int = operators.DEFAULT_COSEBIS_NFINE,
        cosebis_lmax: int = operators.DEFAULT_REALSPACE_LMAX,
        psf: bool = False,
        psf_use_eta: bool = True,
        psf_include_tau: bool = True,
        **kw,
    ) -> DataVector:
        """Build a :class:`DataVector` from SACC ``s`` for one registered statistic."""
        if statistic is None:
            present = detect_statistics(s)
            if len(present) == 1:
                statistic = present[0]
            else:
                raise ValueError(
                    f"SACC holds statistics {present}; pass statistic= or cut() first"
                )
        if statistic not in STATISTICS:
            raise ValueError(f"unknown statistic {statistic!r}")
        if psf and statistic != "xi":
            raise ValueError("psf=True is only supported for statistic='xi'")

        blocks, index, meta = STATISTICS[statistic].build_blocks(
            s,
            grid=grid,
            xi_operator=xi_operator,
            xi_lmax=xi_lmax,
            cosebis_scale_cut=cosebis_scale_cut,
            cosebis_n_fine=cosebis_n_fine,
            cosebis_lmax=cosebis_lmax,
        )
        if not index:
            raise ValueError(f"no points selected for statistic={statistic!r}")

        systematics = []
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
            psf_model, tau_idx = PsfLeakage.from_sacc(
                s,
                meta["xi_meta"],
                wl_bins,
                grid,
                use_eta=psf_use_eta,
                include_tau=psf_include_tau,
            )
            systematics.append(psf_model)
            if len(tau_idx):
                index.append(tau_idx)

        rows = np.concatenate(index)
        nz = {
            tracer_label(n): (t.z, t.nz)
            for n, t in s.tracers.items()
            if getattr(t, "nz", None) is not None
        }
        cov = s.covariance.dense[np.ix_(rows, rows)]
        return cls(
            blocks,
            nz,
            data=s.mean[rows],
            cov=cov,
            systematics=tuple(systematics),
            rows=rows,
            **kw,
        )
