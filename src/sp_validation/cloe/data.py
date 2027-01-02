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
    ClusteringSlope,
    NzModes,
    PsfLeakage,
    _filter_grid,
)

#: SACC harmonic data type -> spectrum family.
FAMILY = {sacc_io.CL_GG: "GG", sacc_io.CL_GE: "GL", sacc_io.CL_EE: "LL"}
#: Valid spectrum families.
VALID_FAMILIES = frozenset({"GG", "GL", "LL"})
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
    or ``(n_band, lmax+1)``, and optional boolean keep mask. ``bands`` names the
    bands whatever a cut dropped: nominal angles [arcmin], effective multipoles or
    mode numbers; without it they are numbered."""

    name: str
    pairs: list
    operator: np.ndarray
    keep: np.ndarray | None = None
    bands: list | None = None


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
def _lens_chi_bar(s, reference, quantile=None) -> dict[str, float]:
    """Comoving distance [Mpc] that turns a scale into an angle for each lens tracer
    in ``s``: at its mean redshift or, with ``quantile``, below which that share of
    its clustering kernel n(z)^2 H / chi^2 lies."""
    background = camb_background(reference)
    chi = {}
    for name, t in s.tracers.items():
        if name.startswith("lens_"):
            if quantile is None:
                zbar = np.trapezoid(t.z * t.nz, t.z) / np.trapezoid(t.nz, t.z)
                chi[tracer_label(name)] = float(background.comoving_distance(zbar))
                continue
            z = np.linspace(max(t.z[0], 1e-3), t.z[-1], 4000)
            x = np.asarray(background.comoving_distance(z), float)
            n = np.interp(z, t.z, t.nz) / np.gradient(x, z)
            share = np.cumsum((n / x) ** 2 * np.gradient(x))
            chi[tracer_label(name)] = float(np.interp(quantile, share / share[-1], x))
    return chi


def _validate_families(families) -> None:
    unknown = sorted(set(families) - VALID_FAMILIES)
    if unknown:
        raise ValueError(
            f"unknown families {unknown}; choose from {sorted(VALID_FAMILIES)}"
        )


def _validate_pair_bounds(limits, name: str, *, ordered: bool = True) -> None:
    """Reject reversed ('1-0') or malformed pair keys in a per-pair bounds dict."""
    if not isinstance(limits, dict):
        return
    for key in limits:
        parts = str(key).split("-")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            raise ValueError(
                f"{name} pair key {key!r} must have form 'i-j' with integer bin indices"
            )
        i, j = int(parts[0]), int(parts[1])
        if ordered and i > j:
            raise ValueError(
                f"{name} pair key {key!r} is reversed; use '{j}-{i}' (i <= j)"
            )


def _bounds(limits, a, b):
    """The range of the pair ``a``, ``b`` (tracer labels): ``limits`` itself, or its
    entry ``"i-j"`` when it gives one range per pair. None when it has none."""
    if isinstance(limits, dict):
        return limits.get(f"{a[1:]}-{b[1:]}")
    return limits


def _lens_limit(spec, a: str, b: str, tracer: str) -> float | None:
    """Per-bin lens scale limit for ``tracer`` in pair ``(a, b)``.

    ``spec`` may be a scalar applied to every lens bin, a 1-D sequence indexed by
    lens bin number, or a mapping keyed by pair ``"i-j"``, tracer label ``"G<i>"``,
    integer bin index, or string bin index. Returns ``None`` if absent.
    """
    if isinstance(spec, dict):
        idx = int(tracer[1:])
        for key in (f"{a[1:]}-{b[1:]}", tracer, idx, str(idx)):
            if key in spec:
                val = spec[key]
                return None if val is None else float(val)
        return None
    if isinstance(spec, (list, tuple)) or (
        isinstance(spec, np.ndarray) and spec.ndim > 0
    ):
        val = spec[int(tracer[1:])]
        return None if val is None else float(val)
    return None if spec is None else float(spec)


def _select_cl(
    s,
    *,
    dropped,
    grid="reporting",
    families=("GG", "GL", "LL"),
    shear=None,
    lens_ell_min=None,
    lens_k_max=None,
    lens_bins=None,
    lens_source_pairs=None,
    lens_crosses=(),
    lens_distance_quantile=None,
    reference=None,
):
    _validate_families(families)
    _validate_pair_bounds(shear, "shear")
    if lens_k_max:
        invalid = set(lens_k_max) - {"GG", "GL"}
        if invalid:
            raise ValueError(
                f"lens_k_max only applies to GG/GL families, got {sorted(invalid)}"
            )
    for pair in lens_crosses:
        if len(pair) != 2:
            raise ValueError(f"lens_crosses entry {pair!r} must have length 2")
        pa, pb = int(pair[0]), int(pair[1])
        if pa >= pb:
            raise ValueError(
                f"lens_crosses entry {pair!r} must have i < j (got {pa} >= {pb})"
            )
    chi = _lens_chi_bar(s, reference, lens_distance_quantile) if lens_k_max else {}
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
            bounds = _bounds(shear, a, b)
            if bounds is None:
                continue
            lo, hi = bounds
        elif family == "GG" and (
            (a != b and [int(a[1:]), int(b[1:])] not in list(map(list, lens_crosses)))
            or (
                lens_bins is not None
                and (int(a[1:]) not in lens_bins or int(b[1:]) not in lens_bins)
            )
        ):
            continue
        elif family == "GL" and (int(a[1:]), int(b[1:])) not in pairs:
            continue
        else:
            legs = [t for t in (a, b) if t[0] == "G"]
            k_vals = [_lens_limit(lens_k_max[family], a, b, t) for t in legs]
            if any(v is None for v in k_vals):
                continue
            if lens_ell_min is None:
                lo = 0.0
            else:
                lo_vals = [_lens_limit(lens_ell_min, a, b, t) for t in legs]
                if any(v is None for v in lo_vals):
                    continue
                lo = max(lo_vals)
            hi = min(kv * reference["h"] * chi[t] for kv, t in zip(k_vals, legs))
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
            bands = [float(s.data[i].tags["ell"]) for i in idx]
            blocks.append(
                Block(dtype, [tuple(map(tracer_label, pair))], op[None], bands=bands)
            )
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
    lens_distance_quantile=None,
    reference=None,
    include_psf=False,
    psf_use_eta=True,
    psf_include_tau=True,
):
    _validate_families(families)
    for _name, _lim, _ord in (
        ("theta", theta, False),
        ("xi_plus", xi_plus, True),
        ("xi_minus", xi_minus, True),
        ("gammat", gammat, False),
        ("w", w, True),
    ):
        _validate_pair_bounds(_lim, _name, ordered=_ord)
    bounds = {
        sacc_io.XI_PLUS: xi_plus if xi_plus is not None else theta,
        sacc_io.XI_MINUS: xi_minus if xi_minus is not None else theta,
        sacc_io.GAMMA_T: gammat if gammat is not None else theta,
        sacc_io.W_THETA: w if w is not None else theta,
    }
    chi = _lens_chi_bar(s, reference, lens_distance_quantile) if lens_r_min else {}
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
            # The nominal center where there is one, so a measured vector and a
            # predicted one keep the same bins.
            th = float(point.tags.get("theta_nom", point.tags["theta"]))
            bnds = _bounds(bounds[dt], a, b)
            if bnds is None and bounds[dt] is not None:
                continue
            if bnds is not None and not (bnds[0] <= th <= bnds[1]):
                continue
            if lens_r_min and family in lens_r_min:
                legs = [t for t in (a, b) if t[0] == "G"]
                r_vals = [_lens_limit(lens_r_min[family], a, b, t) for t in legs]
                if any(v is None for v in r_vals):
                    continue
                th_min = max(
                    (rv / float(reference["h"])) / chi[t] / operators.ARCMIN
                    for rv, t in zip(r_vals, legs)
                )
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
    xi_operator="angular",
    xi_lmax=operators.DEFAULT_REALSPACE_LMAX,
    **_,
):
    blocks, index, xi_meta, gammat_meta = [], [], [], []
    offset = 0
    for dtype in [d for d in s.get_data_types() if d in XI_STAT]:
        stat = XI_STAT[dtype]
        is_shear_xi = dtype in (sacc_io.XI_PLUS, sacc_io.XI_MINUS)
        is_gammat = dtype == sacc_io.GAMMA_T
        sign = "plus" if dtype == sacc_io.XI_PLUS else "minus"
        for pair in s.get_tracer_combinations(dtype):
            idx = _filter_grid(s, s.indices(dtype, pair), grid)
            if len(idx) == 0:
                continue
            pts = [s.data[i] for i in idx]
            op = operators.xi_points(stat, pts, xi_lmax, xi_operator)
            tp = tuple(map(tracer_label, pair))
            bands = [float(p.tags.get("theta_nom", p.tags["theta"])) for p in pts]
            blocks.append(Block(dtype, [tp], op[None], bands=bands))
            index.append(idx)
            if is_shear_xi:
                a, b = int(tp[0][1:]), int(tp[1][1:])
                for pos, pt in enumerate(pts):
                    xi_meta.append((offset + pos, sign, a, b, float(pt.tags["theta"])))
            elif is_gammat:
                g_tr, l_tr = (tp[0], tp[1]) if tp[0][0] == "G" else (tp[1], tp[0])
                gi, lj = int(g_tr[1:]), int(l_tr[1:])
                for pos, pt in enumerate(pts):
                    gammat_meta.append((offset + pos, gi, lj, float(pt.tags["theta"])))
            offset += len(pts)
    return blocks, index, {"xi_meta": xi_meta, "gammat_meta": gammat_meta}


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
    xi_operator="angular",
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
    xi_operator="angular",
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
            Block(
                sacc_io.COSEBI_EE,
                [tuple(map(tracer_label, pair))],
                op[None],
                bands=modes,
            )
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
    xi_operator="angular",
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
# Analytic real-space gamma_t point-mass marginalization (MacCrann et al. 2020)
# --------------------------------------------------------------------------- #
#: Valid modes for analytic real-space ``gamma_t(theta)`` point-mass marginalization.
POINT_MASS_MODES: tuple[str, ...] = ("geometric", "per_pair", "uniform_per_lens")

#: ``4 G (10^12 M_sun) / c^2`` in Mpc (CODATA/IAU 2015) — converts
#: ``beta_ij [Mpc^-1] * theta_rad^-2`` into tangential shear per ``10^12 M_sun``.
_FOUR_G_1E12MSUN_OVER_C2_MPC: float = 1.91416634e-7


def _comoving_distance_grid(
    z: np.ndarray, reference: dict[str, float] | None
) -> np.ndarray:
    """Comoving distance ``chi(z)`` [Mpc] using CAMB if ``reference`` is given, else flat LCDM."""
    z = np.asarray(z, dtype=float)
    if reference is not None:
        bg = camb_background(reference)
        return np.asarray(bg.comoving_distance(z), dtype=float)
    from scipy.integrate import cumulative_trapezoid

    om, h = 0.315, 0.67
    c_over_h0 = 299792.458 / (100.0 * h)
    z_fine = np.linspace(0.0, max(float(np.max(z)), 1e-3), 2048)
    ez = np.sqrt(om * (1.0 + z_fine) ** 3 + (1.0 - om))
    chi_fine = cumulative_trapezoid(c_over_h0 / ez, z_fine, initial=0.0)
    return np.interp(z, z_fine, chi_fine)


def point_mass_geometric_weights(
    nz: dict[str, tuple[np.ndarray, np.ndarray]],
    pairs: list[tuple[int, int]],
    reference: dict[str, float] | None = None,
) -> dict[tuple[int, int], float]:
    """MacCrann et al. (2020, Eq. 7) inverse-critical geometric factor
    ``beta_ij = <D_ls / (D_l D_s)>`` [Mpc^-1] for each ``(lens_bin, source_bin)`` pair."""
    weights: dict[tuple[int, int], float] = {}
    chi_cache: dict[bytes, np.ndarray] = {}

    def _chi(z_arr: np.ndarray) -> np.ndarray:
        key = np.asarray(z_arr, dtype=float).tobytes()
        if key not in chi_cache:
            chi_cache[key] = _comoving_distance_grid(z_arr, reference)
        return chi_cache[key]

    for gi, lj in sorted(set(pairs)):
        zl, nl = nz[f"G{gi}"]
        zs, ns = nz[f"L{lj}"]
        nl = nl / np.trapezoid(nl, zl)
        ns = ns / np.trapezoid(ns, zs)
        chi_l = _chi(zl)
        chi_s = _chi(zs)
        # Inner source integral: int_{z_l}^inf dz_s n_s(z_s) (chi_s - chi_l) / chi_s
        ratio = np.maximum(
            0.0, (chi_s[None, :] - chi_l[:, None]) / np.maximum(chi_s[None, :], 1e-12)
        )
        src_int = np.trapezoid(ratio * ns[None, :], zs, axis=1)
        geom = np.where(
            chi_l > 0.0, (1.0 + zl) * src_int / np.maximum(chi_l, 1e-12), 0.0
        )
        weights[(gi, lj)] = float(np.trapezoid(nl * geom, zl))
    return weights


def point_mass_templates(
    n_data: int,
    gammat_meta: list[tuple[int, int, int, float]]
    | tuple[tuple[int, int, int, float], ...],
    *,
    mode: str = "geometric",
    nz: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    reference: dict[str, float] | None = None,
) -> np.ndarray:
    """Build the ``(n_data, n_modes)`` real-space ``gamma_t`` point-mass template matrix ``U``.

    Modes (MacCrann et al. 2020, MNRAS 491, 5498):
    - ``"geometric"``: one template per lens bin ``i`` with
      ``U_{a,i} = (4 G 10^12 M_sun / c^2) * <D_ls/(D_l D_s)>_{ij} * theta_a^{-2}``.
    - ``"per_pair"``: one independent ``theta_a^{-2}`` [arcmin^-2] template per
      kept ``(lens_bin, source_bin)`` pair.
    - ``"uniform_per_lens"``: one unweighted ``theta_a^{-2}`` [arcmin^-2] template
      per lens bin ``i`` shared across source bins.
    """
    if mode not in POINT_MASS_MODES:
        raise ValueError(
            f"unknown point_mass mode {mode!r}; choose from {POINT_MASS_MODES}"
        )
    if not gammat_meta:
        return np.zeros((n_data, 0), dtype=float)

    if mode == "geometric":
        if nz is None:
            raise ValueError("nz is required for point_mass mode='geometric'")
        lenses = sorted({gi for _, gi, _, _ in gammat_meta})
        pairs = [(gi, lj) for _, gi, lj, _ in gammat_meta]
        beta = point_mass_geometric_weights(nz, pairs, reference=reference)
        col_of = {gi: k for k, gi in enumerate(lenses)}
        u = np.zeros((n_data, len(lenses)), dtype=float)
        for row, gi, lj, th_arcmin in gammat_meta:
            th_rad = th_arcmin * operators.ARCMIN
            u[row, col_of[gi]] = (
                _FOUR_G_1E12MSUN_OVER_C2_MPC * beta[(gi, lj)] / (th_rad**2)
            )
        return u

    if mode == "per_pair":
        pairs_sorted = sorted({(gi, lj) for _, gi, lj, _ in gammat_meta})
        col_of = {p: k for k, p in enumerate(pairs_sorted)}
        u = np.zeros((n_data, len(pairs_sorted)), dtype=float)
        for row, gi, lj, th_arcmin in gammat_meta:
            u[row, col_of[(gi, lj)]] = 1.0 / (th_arcmin**2)
        return u

    # mode == "uniform_per_lens"
    lenses = sorted({gi for _, gi, _, _ in gammat_meta})
    col_of = {gi: k for k, gi in enumerate(lenses)}
    u = np.zeros((n_data, len(lenses)), dtype=float)
    for row, gi, _, th_arcmin in gammat_meta:
        u[row, col_of[gi]] = 1.0 / (th_arcmin**2)
    return u


def white_templates(
    vector: DataVector,
    families: tuple[str, ...],
    reference: dict[str, float] | None = None,
) -> np.ndarray:
    """Constant spectra of a harmonic data vector, ``(n_data, n_modes)``.

    ``"GG"`` gives one constant per kept galaxy clustering spectrum (autos and
    cross-bin pairs): non-Poisson shot noise, 1-halo cross-power, and the white
    part of nonlinear bias. ``"GL"`` gives
    one per lens bin in its lensing spectra, scaled between source bins as a mass at
    the lens (:func:`point_mass_geometric_weights`): the harmonic form of the point
    mass in ``gamma_t``. ``"LL"`` gives one per source bin in its own shear spectrum:
    blended or repeated galaxies whose shapes are correlated. Each column peaks at one.
    """
    ell = np.asarray(vector.ells, float)
    spin2 = np.sqrt((ell + 2) * (ell + 1) * ell * (ell - 1)) / (ell + 0.5) ** 2
    pairs = [tuple(sorted(p)) for p in vector.pairs]
    lensing = [(int(a[1:]), int(b[1:])) for a, b in pairs if a[0] + b[0] == "GL"]
    beta = point_mass_geometric_weights(vector.nz, lensing, reference=reference)
    bands = vector.operators.shape[1]
    columns = []
    for family in families:
        if family == "GG":
            for p, (a, b) in enumerate(pairs):
                if a[0] + b[0] != "GG":
                    continue
                full = np.zeros(vector.operators.shape[:2])
                full[p] = vector.operators[p].sum(-1)
                kept = np.zeros(len(vector.labels))
                kept[: len(vector.indices)] = full.reshape(-1, bands).ravel()[
                    vector.indices
                ]
                if np.any(kept):
                    columns.append(kept / np.abs(kept).max())
            continue
        for i in vector.wl_bins if family == "LL" else vector.gc_bins:
            full = np.zeros(vector.operators.shape[:2])
            for p, (a, b) in enumerate(pairs):
                if a != f"{family[0]}{i}" or a[0] + b[0] != family:
                    continue
                if family == "GL":
                    full[p] = vector.operators[p] @ spin2 * beta[i, int(b[1:])]
                elif a == b:
                    full[p] = vector.operators[p].sum(-1)
            kept = np.zeros(len(vector.labels))
            kept[: len(vector.indices)] = full.reshape(-1, bands).ravel()[
                vector.indices
            ]
            if np.any(kept):
                columns.append(kept / np.abs(kept).max())
    return np.array(columns).reshape(-1, len(vector.labels)).T


def w_constants(vector: DataVector) -> np.ndarray:
    """One constant per lens bin in its own ``w(theta)``, ``(n_data, n_modes)``: what
    density fluctuations larger than the survey's angles add, from imaging trends the
    galaxy weights left in to the mean density being measured on the survey itself."""
    keys = [key for key, _ in vector.labels]
    own = [f"{sacc_io.W_THETA}:G{i}xG{i}" for i in vector.gc_bins]
    return np.array([[float(k == key) for key in own if key in keys] for k in keys])


def point_mass_icov(
    icov: np.ndarray,
    templates: np.ndarray,
    *,
    prior_sigma: float | np.ndarray | None = None,
) -> np.ndarray:
    """Analytic Woodbury precision update marginalizing linear point-mass modes ``U``:

        C_marg^{-1} = C^{-1} - C^{-1} U (Sigma_B^{-1} + U^T C^{-1} U)^{-1} U^T C^{-1}

    With ``prior_sigma=None`` (MacCrann et al. 2020 uninformative limit ``sigma_B -> inf``),
    every column of ``U`` lies exactly in the null space of ``C_marg^{-1}``.
    """
    icov = np.asarray(icov, dtype=float)
    u = np.asarray(templates, dtype=float)
    if u.ndim != 2 or u.shape[0] != icov.shape[0]:
        raise ValueError(
            f"templates must have shape ({icov.shape[0]}, n_modes); got {u.shape}"
        )
    n_modes = u.shape[1]
    if n_modes == 0:
        return 0.5 * (icov + icov.T)

    if prior_sigma is not None:
        sig_all = np.broadcast_to(np.asarray(prior_sigma, dtype=float), (n_modes,))
        if not np.all(np.isfinite(sig_all)) or np.any(sig_all <= 0.0):
            raise ValueError("prior_sigma must be strictly positive and finite")

    # Drop any identically zero columns (e.g., lens bin with zero geometric efficiency)
    cu = icov @ u
    diag_gram = np.einsum("ij,ij->j", u, cu)
    active = diag_gram > 0.0
    if not np.any(active):
        return 0.5 * (icov + icov.T)
    u = u[:, active]
    cu = cu[:, active]
    diag_gram = diag_gram[active]

    if prior_sigma is None:
        # Column-normalize in the C^{-1} inner product so U^T C^{-1} U has unit diagonal
        scale = np.sqrt(diag_gram)
        u_s = u / scale[None, :]
        cu_s = cu / scale[None, :]
        gram = u_s.T @ cu_s
        gram = 0.5 * (gram + gram.T)
        fac = cho_factor(gram)
        out = icov - cu_s @ cho_solve(fac, cu_s.T)
    else:
        sig = sig_all[active]
        gram = u.T @ cu + np.diag(sig**-2)
        gram = 0.5 * (gram + gram.T)
        d = np.sqrt(np.diag(gram))
        gram_s = gram / np.outer(d, d)
        cu_s = cu / d[None, :]
        fac = cho_factor(gram_s)
        out = icov - cu_s @ cho_solve(fac, cu_s.T)
    return 0.5 * (out + out.T)


# --------------------------------------------------------------------------- #
# DataVector
# --------------------------------------------------------------------------- #
class DataVector:
    """Observable data vector, linear ``C_ell`` operators, ``n(z)``, covariance,
    and attached additive systematics.

    ``nz`` maps tracer labels (``"L0"``, ``"G0"``, ...) to ``(z, n(z))`` on one
    uniform redshift grid. ``data`` and ``cov`` follow block, pair, band order
    (:attr:`labels`: the spectrum, and the band as :class:`Block` names it), followed by any auxiliary points from :attr:`systematics`.

    ``exact`` names the spectra (``"GG"``, ``"GL"``, ``"LL"``) projected without the
    Limber approximation up to ``exact_ell_max`` (:mod:`.exact`), and ``rsd`` adds
    redshift-space distortions to the galaxies there. ``n_massive_nu`` degenerate
    neutrinos share ``m_nu``. Galaxies trace the total matter or, with
    ``galaxies_trace="cb"``, the cold matter and baryons. ``nbody_power`` gives the
    dark matter the power of N-body emulators, with their difference as the parameter
    ``nbody_spread`` (:meth:`~.cosmology.Perturbations.with_nbody_power`).
    ``white_spectra`` (``"GG"``, ``"GL"``, ``"LL"``) marginalizes a
    constant per bin in the harmonic clustering, lensing and own shear spectra
    (:func:`white_templates`), and ``w_constant`` one per lens bin in ``w(theta)``
    (:func:`w_constants`). ``nz_modes`` (:class:`~.systematics.NzModes`) adds
    amplitudes of n(z) shapes to the parameters.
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
        gammat_meta: tuple = (),
        point_mass: bool | str = False,
        point_mass_sigma: float | np.ndarray | None = None,
        point_mass_reference: dict[str, float] | None = None,
        ia_z_pivot: float = 0.62,
        ia_model: str = "NLA",
        magnification: bool = False,
        nonlinear_bias: bool = False,
        nlbias_coevolution: bool = False,
        engine: str = "cosmopower_mead2020_feedback",
        exact: tuple[str, ...] = (),
        exact_ell_max: int = 200,
        rsd: bool = False,
        n_massive_nu: int = 1,
        nz_modes: NzModes | None = None,
        white_spectra: tuple[str, ...] = (),
        w_constant: bool = False,
        clustering_slope: bool = False,
        clustering_slope_power: float = 1.5,
        galaxies_trace: str = "matter",
        nbody_power: bool = False,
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
        bands = [b.bands for b in blocks for _ in b.pairs]
        self.labels = [
            (self.keys[p], int(k) if bands[p] is None else bands[p][k])
            for p, k in (divmod(int(i), nband) for i in self.indices)
        ]
        for sys in self.systematics:
            self.labels = self.labels + list(sys.extra_labels)
        n = len(self.labels)
        self.data = np.zeros(n) if data is None else np.asarray(data, float)
        if not np.all(np.isfinite(self.data)):
            raise ValueError("data must be finite")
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
        unknown = sorted(set(exact) - {"GG", "GL", "LL"})
        if unknown:
            raise ValueError(f"exact names spectra GG, GL, LL; got {unknown}")
        if rsd and "GG" not in exact:
            raise ValueError("rsd needs exact to hold 'GG'")
        families = {"".join(sorted(x[0] + y[0])) for x, y in self.pairs}
        self.exact = tuple(
            f for f in ("GG", "GL", "LL") if f in exact and f in families
        )
        self.exact_ell_max = int(exact_ell_max)
        self.rsd = bool(rsd and "GG" in self.exact)
        self.n_massive_nu = int(n_massive_nu)
        self.nz_modes = nz_modes
        if galaxies_trace not in ("matter", "cb"):
            raise ValueError(
                f"galaxies_trace is 'matter' or 'cb'; got {galaxies_trace!r}"
            )
        self.galaxies_trace = galaxies_trace
        self.nbody_power = bool(nbody_power)

        self.gammat_meta = tuple(gammat_meta)
        self.icov_raw = self.icov.copy()
        if point_mass is False or point_mass is None:
            self.point_mass_mode = None
            self.point_mass_templates = None
        else:
            pm_mode = "geometric" if point_mass is True else str(point_mass)
            u_pm = point_mass_templates(
                len(self.labels),
                self.gammat_meta,
                mode=pm_mode,
                nz=self.nz,
                reference=point_mass_reference,
            )
            self.point_mass_mode = pm_mode
            self.point_mass_templates = u_pm
            self.icov = point_mass_icov(
                self.icov_raw, u_pm, prior_sigma=point_mass_sigma
            )
        self.white_templates = None
        if white_spectra:
            if any(b.name in XI_STAT for b in blocks):
                raise ValueError("white_spectra applies to harmonic spectra")
            unknown = sorted(set(white_spectra) - {"GG", "GL", "LL"})
            if unknown:
                raise ValueError(f"white_spectra names GG, GL and LL; got {unknown}")
            self.white_templates = white_templates(
                self, tuple(white_spectra), point_mass_reference
            )
            self.icov = point_mass_icov(self.icov, self.white_templates)
        if w_constant:
            self.white_templates = w_constants(self)
            self.icov = point_mass_icov(self.icov, self.white_templates)
        self.clustering_slope = bool(clustering_slope)
        self.clustering_slope_power = float(clustering_slope_power)
        if self.clustering_slope:
            if any(b.name in XI_STAT for b in blocks):
                raise ValueError("clustering_slope applies to harmonic spectra")
            self.systematics = self.systematics + (
                ClusteringSlope.from_vector(self, power=self.clustering_slope_power),
            )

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
        xi_operator: str = "angular",
        xi_lmax: int = operators.DEFAULT_REALSPACE_LMAX,
        cosebis_scale_cut: tuple[float, float] | None = None,
        cosebis_n_fine: int = operators.DEFAULT_COSEBIS_NFINE,
        cosebis_lmax: int = operators.DEFAULT_REALSPACE_LMAX,
        psf: bool = False,
        psf_use_eta: bool = True,
        psf_include_tau: bool = True,
        point_mass: bool | str = False,
        point_mass_sigma: float | np.ndarray | None = None,
        point_mass_reference: dict[str, float] | None = None,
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
        if point_mass and statistic != "xi":
            raise ValueError("point_mass is only supported for statistic='xi'")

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
            gammat_meta=tuple(meta.get("gammat_meta", ())),
            point_mass=point_mass,
            point_mass_sigma=point_mass_sigma,
            point_mass_reference=point_mass_reference,
            **kw,
        )
