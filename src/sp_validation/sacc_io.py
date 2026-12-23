"""SACC_IO.

:Name: sacc_io.py

:Description: Read/write the standard SACC data-product layout for the
              weak-lensing validation package. One file describes each
              catalogue version:

              - ``{version}.sacc`` — NZ tracers, reporting-grid ξ±, pseudo-Cℓ
                (EE/BB/EB) with bandpower windows, COSEBIs, pure E/B, ρ/τ PSF
                diagnostics, and the fine ξ± integration input for
                COSEBIs / pure-EB (``grid='integration'`` tagged points). The
                covariance is assembled block-diagonally from the
                per-statistic covariances (zero cross-blocks, never
                materialized): the analysis blocks first, then a dense
                per-pair integration-ξ block (the analytic integration-binning
                covariance when it exists — it feeds derived-statistic error
                propagation — or the TreeCorr ``varxip``/``varxim`` diagonal as
                degraded fallback). ``assemble_covariance`` hands sacc a list
                of blocks, which stores a ``BlockDiagonalCovariance`` (one
                FITS table per block, Σ block² on disk rather than a dense
                N²) — cost scales with the integration grid's size, a
                parameter set by the caller, not baked into the layout.

              Insertion order is load-bearing. A Sacc is a flat list of data
              points in the order ``add_data_point`` was called, and row/column
              ``i`` of the covariance refers to the ``i``-th inserted point —
              there is no other linkage between a point and its covariance
              entry. SACC preserves that order bitwise through FITS save/load,
              so writers define the covariance layout by their insertion
              sequence. Writers below insert in the canonical order — ξ+ then
              ξ−, Cℓ (ee, bb, eb), COSEBIs (all Eₙ then all Bₙ), pure E/B
              (xip_E, xim_E, xip_B, xim_B, xip_amb, xim_amb — matching
              ``b_modes._EB_KEYS``), ρ, then τ — but readers never assume
              global order: they resolve indices through
              ``Sacc.indices(dtype, tracers, **tags)``.

              Tag filters are plain keyword arguments to ``indices`` /
              ``get_data_points`` / ``get_tag``; the ``tags={...}`` form
              silently selects nothing and must never be used.

              Tomographic ξ ordering: each ``add_xi`` call inserts one tracer
              pair as ``[xip; xim]``, so a multi-pair vector is *pair-major*
              — ``[pair_0 xip; pair_0 xim; pair_1 xip; …]`` — not type-major
              (``[all xip; all xim]``). A tomographic ξ covariance with
              cross-pair correlations is therefore supplied to
              ``assemble_covariance`` as ONE contiguous block spanning the
              consecutive ``add_xi`` calls, ordered pair-by-pair to match
              insertion. Writers must call ``add_xi`` in the same pair order
              the covariance was built in. Converters that need a type-major
              layout (e.g. the DES 2pt-FITS convention) permute explicitly via
              ``s.indices`` rather than assuming global order.

Optionality: a file's contents are flexible about which components of
              a statistic it actually has. ``add_pseudo_cl`` requires EE (the
              bandpower window's reference series) but BB and EB are optional
              — an analysis that never computed EB simply omits it.
              ``add_cosebis`` requires Eₙ but Bₙ is optional. ``add_pure_eb``
              requires xip_E/xim_E but the B and ambiguous-mode blocks are
              each optional, independently (B and amb are unrelated
              computations). Everything else a writer takes — θ/ℓ grids,
              tracer/bin identifiers, the value array for a component you ARE
              adding — is structurally necessary and has no default;
              supplying it partially would desynchronise the covariance
              layout, so it is refused rather than degraded. Readers mirror
              this split: a composite reader (``get_pseudo_cl``,
              ``get_cosebis``, ``get_pure_eb``) returns ``None`` (or omits the
              key) for a component the file doesn't carry, but a selection
              naming that component explicitly (``s.indices``, ``_mean``,
              ``extract``) still fails loud on no match — silence is reserved
              for "this file doesn't have that optional piece", never for
              "you asked for something specific and it isn't there".

              **Converters.** The tail of this module holds converters between
              the SACC layout above and external analysis-tool file formats —
              the CosmoSIS "2pt FITS" (``sacc_to_twopoint_fits``) and
              OneCovariance's redshift / covariance files (``write_nz``,
              ``nz_config_stanza``, ``read_nz``, ``covariance_blocks``). The
              2pt-FITS converter reproduces the historical hand-assembled product
              from the retired ``cosmosis_fitting.py`` HDU-for-HDU and
              byte-for-byte for one bin (verified against that writer), and
              permutes tomographic products to type-major, pair-ordered layout.
              The OneCovariance
              converters are coupled to SACC by file format only; OneCovariance
              itself is not a dependency.
"""

import functools
import os
import types
from pathlib import Path

import numpy as np
import sacc
from astropy.io import fits

from .statistics import cov_from_one_covariance

PSF_TRACER = "psf_stars"

# Standard SACC data-type strings.
XI_PLUS = "galaxy_shear_xi_plus"
XI_MINUS = "galaxy_shear_xi_minus"
CL_EE = "galaxy_shear_cl_ee"
CL_BB = "galaxy_shear_cl_bb"
CL_EB = "galaxy_shear_cl_eb"
# Galaxy-density (lens) spectra: lens auto/cross, and galaxy-shear (source, lens).
CL_GG = "galaxy_density_cl"
CL_GE = "galaxy_shearDensity_cl_e"
# Real-space galaxy-galaxy lensing (tangential shear) and galaxy angular clustering.
GAMMA_T = "galaxy_shearDensity_xi_t"
W_THETA = "galaxy_density_xi"
COSEBI_EE = "galaxy_shear_cosebi_ee"
COSEBI_BB = "galaxy_shear_cosebi_bb"

# Custom data-type strings (all parse under sacc.parse_data_type_name).
PURE_TYPES = {
    "xip_E": "galaxy_shear_xiPureE_plus",
    "xim_E": "galaxy_shear_xiPureE_minus",
    "xip_B": "galaxy_shear_xiPureB_plus",
    "xim_B": "galaxy_shear_xiPureB_minus",
    "xip_amb": "galaxy_shear_xiPureAmb_plus",
    "xim_amb": "galaxy_shear_xiPureAmb_minus",
}
# PURE_TYPES key order is the insertion order of the six pure-EB blocks —
# matches b_modes._EB_KEYS, whose order is the [xip_E; xim_E; xip_B; xim_B;
# xip_amb; xim_amb] block layout of the pure-EB covariance
# (b_modes.calculate_pure_eb_correlation).
PURE_KEYS = tuple(PURE_TYPES)

RHO_PLUS = "psf_rho{k}_xi_plus"
RHO_MINUS = "psf_rho{k}_xi_minus"
TAU_PLUS = "galaxyPsf_tau{k}_xi_plus"
TAU_MINUS = "galaxyPsf_tau{k}_xi_minus"


def source_name(i):
    """SACC tracer name for source redshift bin ``i`` (0-based).

    Kept as the single definition of the ``source_{i}`` naming contract —
    external consumers address tracers through it rather than the f-string.
    """
    return f"source_{i}"


def lens_name(i):
    """SACC tracer name for lens (galaxy-density) bin ``i`` (0-based)."""
    return f"lens_{i}"


def new_sacc(nz, metadata=None, lens_nz=()):
    """Create a Sacc with the survey's NZ (and PSF) tracers.

    Parameters
    ----------
    nz : dict or sequence
        Redshift distributions, one per source bin. Either a mapping
        ``{i: (z, nz)}`` keyed by 0-based bin index, or a sequence of
        ``(z, nz)`` array pairs (bin index = position). Tracers are named
        ``source_{i}``.
    metadata : dict, optional
        Key/value pairs stored on ``s.metadata``.
    lens_nz : dict or sequence, optional
        Lens-bin redshift distributions, in the layout of ``nz``. Tracers are
        named ``lens_{i}``.

    Returns
    -------
    sacc.Sacc
        Sacc holding the ``source_{i}`` NZ tracers and the ``psf_stars``
        Misc tracer (needed by ρ/τ diagnostics).
    """
    items = nz.items() if isinstance(nz, dict) else enumerate(nz)
    s = sacc.Sacc()
    for i, (z, nz_i) in items:
        s.add_tracer("NZ", source_name(i), np.asarray(z), np.asarray(nz_i))
    items = lens_nz.items() if isinstance(lens_nz, dict) else enumerate(lens_nz)
    for i, (z, nz_i) in items:
        s.add_tracer("NZ", lens_name(i), np.asarray(z), np.asarray(nz_i))
    # The PSF star sample sits alongside the source bins because a Sacc has a
    # single tracer namespace — every data point references tracers from one
    # flat list. This is bookkeeping, not physics: psf_stars is a Misc tracer
    # (no n(z)) that exists only so ρ/τ points have something to reference.
    s.add_tracer("Misc", PSF_TRACER)
    for key, value in (metadata or {}).items():
        s.metadata[key] = value
    return s


def _pair(bins):
    """Resolve a ``(i, j)`` bin pair to the ``(source_i, source_j)`` names.

    The pair is normalised to ``i <= j``: shear-shear statistics are symmetric
    in the tracer pair, and SACC stores each pair under one ordering, so
    ``(1, 0)`` must address the same points as ``(0, 1)``. Kept as a helper:
    every ``add_*``/``get_*`` function relies on this normalisation.
    """
    i, j = sorted(bins)
    return (source_name(i), source_name(j))


def _check_ascending(name, values):
    """Require ``values`` to be strictly ascending; else raise ValueError.

    Insertion order is the covariance (and bandpower-window) order, and readers
    return points in insertion order, so an out-of-order grid would silently
    desynchronise a data vector from its covariance. Enforce monotonicity at
    write time instead.
    """
    values = np.asarray(values)
    if not np.all(np.diff(values) > 0):
        raise ValueError(
            f"{name} must be strictly ascending (insertion order is the "
            f"covariance order); got {values.tolist()}"
        )


def _add_theta_series(s, dtype, tracers, theta, values, **tags):
    """Insert one theta-tagged series, one point per (theta, value) pair."""
    for th, value in zip(theta, values):
        s.add_data_point(dtype, tracers, float(value), theta=float(th), **tags)


def add_xi(
    s,
    bins,
    theta,
    xip,
    xim,
    *,
    grid,
    theta_nom=None,
    npairs=None,
    weight=None,
    var_noise=None,
):
    """Add a real-space shear 2PCF (ξ+ then ξ−) for one tracer pair.

    Parameters
    ----------
    s : sacc.Sacc
        Target, mutated in place.
    bins : tuple of int
        Source bin pair ``(i, j)``.
    theta : array_like
        Angular separations (arcmin) — TreeCorr ``meanr``.
    xip, xim : array_like
        ξ+ and ξ− at ``theta``.
    grid : {'reporting', 'integration'}
        Stored as the ``grid`` tag on every point. The reporting (analysis)
        ξ± and the fine COSEBIs/pure-EB integration input share the same
        data type and tracer pair, so this tag is the only thing that
        disambiguates them in the file.
    theta_nom : array_like, optional
        Nominal bin centres — TreeCorr ``rnom`` — stored as ``theta_nom``.
    npairs, weight : array_like, optional
        TreeCorr pair counts and weights, stored per point.
    var_noise : (array_like, array_like), optional
        TreeCorr's shape-noise variance of ξ+ and of ξ−, stored per point.
    """
    _check_ascending("theta", theta)
    tracers = _pair(bins)
    optional = {"theta_nom": theta_nom, "npairs": npairs, "weight": weight}
    extras = {key: arr for key, arr in optional.items() if arr is not None}
    for k, (dtype, xi) in enumerate(((XI_PLUS, xip), (XI_MINUS, xim))):
        if var_noise is not None:
            extras["var_noise"] = var_noise[k]
        for n, th in enumerate(theta):
            tags = {
                "theta": float(th),
                "grid": grid,
                **{key: float(arr[n]) for key, arr in extras.items()},
            }
            s.add_data_point(dtype, tracers, float(xi[n]), **tags)


def add_gammat(
    s,
    lens_bin,
    source_bin,
    theta,
    gammat,
    *,
    grid="reporting",
    theta_nom=None,
    npairs=None,
    weight=None,
    var_noise=None,
):
    """Add real-space galaxy-galaxy lensing (tangential shear ``gamma_t``) for one
    ``(lens_bin, source_bin)`` pair. Tracers are stored as ``(source_j, lens_i)``
    to match SACC's ``galaxy_shearDensity_xi_t`` convention."""
    _check_ascending("theta", theta)
    tracers = (source_name(int(source_bin)), lens_name(int(lens_bin)))
    optional = {
        "theta_nom": theta_nom,
        "npairs": npairs,
        "weight": weight,
        "var_noise": var_noise,
    }
    extras = {key: arr for key, arr in optional.items() if arr is not None}
    for n, th in enumerate(theta):
        tags = {
            "theta": float(th),
            "grid": grid,
            **{key: float(arr[n]) for key, arr in extras.items()},
        }
        s.add_data_point(GAMMA_T, tracers, float(gammat[n]), **tags)


def add_w(
    s,
    lens_bins,
    theta,
    w,
    *,
    grid="reporting",
    theta_nom=None,
    npairs=None,
    weight=None,
    var_noise=None,
):
    """Add real-space galaxy angular clustering ``w(theta)`` for lens bin pair ``(i, j)``."""
    _check_ascending("theta", theta)
    i, j = sorted(int(b) for b in lens_bins)
    tracers = (lens_name(i), lens_name(j))
    optional = {
        "theta_nom": theta_nom,
        "npairs": npairs,
        "weight": weight,
        "var_noise": var_noise,
    }
    extras = {key: arr for key, arr in optional.items() if arr is not None}
    for n, th in enumerate(theta):
        tags = {
            "theta": float(th),
            "grid": grid,
            **{key: float(arr[n]) for key, arr in extras.items()},
        }
        s.add_data_point(W_THETA, tracers, float(w[n]), **tags)


def add_pseudo_cl(
    s,
    bins,
    ell_eff,
    cl_ee,
    cl_bb=None,
    cl_eb=None,
    *,
    window_ells,
    window_weights,
    grid="reporting",
):
    """Add pseudo-Cℓ EE (required) plus whichever of BB/EB were computed.

    Parameters
    ----------
    s : sacc.Sacc
        Target, mutated in place.
    bins : tuple of int
        Source bin pair ``(i, j)``.
    ell_eff : array_like
        Effective multipole of each bandpower.
    cl_ee : array_like
        EE bandpowers at ``ell_eff``.
    cl_bb, cl_eb : array_like, optional
        BB and/or EB bandpowers at ``ell_eff``. Each defaults to ``None`` and
        is then simply not written — EB in particular is often not computed
        at all.
    window_ells : array_like
        Multipoles spanned by the bandpower window matrix (shape ``(nell,)``).
    window_weights : array_like
        Window matrix ``W`` of shape ``(nell, nbp)`` — one column per
        bandpower. One ``sacc.BandpowerWindow`` is built and shared across
        every component written.
    grid : str, optional
        Stored as the ``grid`` tag on every point (default ``'reporting'``),
        joining ``merge``'s ℓ-consistency group; variant ℓ binnings belong
        under different tag values.
    """
    tracers = _pair(bins)
    window = sacc.BandpowerWindow(np.asarray(window_ells), np.asarray(window_weights))
    components = [(CL_EE, cl_ee)]
    components += [
        (dtype, cl) for dtype, cl in ((CL_BB, cl_bb), (CL_EB, cl_eb)) if cl is not None
    ]
    for dtype, cl in components:
        _add_windowed(s, dtype, tracers, ell_eff, cl, window, grid)


def add_cl(s, data_type, tracers, ell_eff, cl, *, window_ells, window_weights):
    """Add one harmonic spectrum between any two tracers, with its window.

    The general form of :func:`add_pseudo_cl`, for spectra with a lens leg:
    ``data_type`` is :data:`CL_GG`, :data:`CL_GE` (tracers ``(source, lens)``)
    or :data:`CL_EE`, ``tracers`` two tracer names, and ``window_weights`` the
    ``(nell, nbp)`` window on ``window_ells``, one column per bandpower. Points
    carry ``grid='reporting'``.
    """
    window = sacc.BandpowerWindow(np.asarray(window_ells), np.asarray(window_weights))
    _add_windowed(s, data_type, tuple(tracers), ell_eff, cl, window, "reporting")


def _add_windowed(s, dtype, tracers, ell_eff, values, window, grid):
    """Insert one bandpower series sharing ``window``, column ``n`` for point ``n``.

    ``add_ell_cl`` accepts no extra tags, so its per-point insertion (ell + shared
    window + window_ind column index) is inlined here with the grid tag.
    """
    _check_ascending("ell_eff", ell_eff)
    for n, (ell, value) in enumerate(zip(ell_eff, values)):
        s.add_data_point(
            dtype,
            tracers,
            float(value),
            ell=float(ell),
            window=window,
            window_ind=n,
            grid=grid,
        )


def add_cosebis(s, bins, En, scale_cut, Bn=None):
    """Add COSEBIs Eₙ (required) and Bₙ (optional) for one scale cut.

    Parameters
    ----------
    s : sacc.Sacc
        Target, mutated in place.
    bins : tuple of int
        Source bin pair ``(i, j)``.
    En : array_like
        E-mode COSEBI amplitudes, one per logarithmic mode ``n`` (1-based).
    scale_cut : tuple of float
        ``(theta_min, theta_max)`` in arcmin, stored on every point as the
        ``theta_min``/``theta_max`` tags; multiple cuts coexist in one file,
        told apart by these tags.
    Bn : array_like, optional
        B-mode COSEBI amplitudes at the same ``n``. Defaults to ``None`` and
        is then simply not written. The ``[En; Bn]`` layout, when both are
        present, matches the COSEBI covariance.
    """
    tracers = _pair(bins)
    theta_min, theta_max = scale_cut
    components = [(COSEBI_EE, En)]
    if Bn is not None:
        components.append((COSEBI_BB, Bn))
    for dtype, modes in components:
        for n, value in enumerate(modes, start=1):
            s.add_data_point(
                dtype,
                tracers,
                float(value),
                n=n,
                theta_min=float(theta_min),
                theta_max=float(theta_max),
            )


def add_pure_eb(
    s,
    bins,
    theta,
    xip_E,
    xim_E,
    xip_B=None,
    xim_B=None,
    xip_amb=None,
    xim_amb=None,
    *,
    grid="reporting",
):
    """Add pure E-mode (required) plus whichever of B/ambiguous were computed.

    Blocks are inserted in ``PURE_KEYS`` order (xip_E, xim_E, xip_B, xim_B,
    xip_amb, xim_amb), matching ``b_modes._EB_KEYS`` and the pure-EB
    covariance layout — whichever subset is present.

    Parameters
    ----------
    s : sacc.Sacc
        Target, mutated in place.
    bins : tuple of int
        Source bin pair ``(i, j)``.
    theta : array_like
        Angular separations (arcmin), shared by every block written.
    xip_E, xim_E : array_like
        The pure E-mode correlation functions at ``theta``.
    xip_B, xim_B : array_like, optional
        The pure B-mode correlation functions. Both default to ``None``; the
        pair is written together or not at all — supply both or neither.
    xip_amb, xim_amb : array_like, optional
        The ambiguous-mode correlation functions. Both default to ``None``;
        same both-or-neither rule as B.
    grid : str, optional
        Stored as the ``grid`` tag on every point (default ``'reporting'``),
        joining ξ's theta-consistency group in ``merge``'s guard.
    """
    _check_ascending("theta", theta)
    tracers = _pair(bins)
    pairs = {
        "B": (xip_B, xim_B),
        "amb": (xip_amb, xim_amb),
    }
    for label, (p, m) in pairs.items():
        if (p is None) != (m is None):
            raise ValueError(
                f"add_pure_eb: xip_{label} and xim_{label} must both be "
                "given or both omitted"
            )
    values = {
        "xip_E": xip_E,
        "xim_E": xim_E,
        "xip_B": xip_B,
        "xim_B": xim_B,
        "xip_amb": xip_amb,
        "xim_amb": xim_amb,
    }
    for key in PURE_KEYS:
        arr = values[key]
        if arr is not None:
            _add_theta_series(s, PURE_TYPES[key], tracers, theta, arr, grid=grid)


def add_rho(s, k, theta, rho_p, rho_m, *, grid="reporting"):
    """Add a ρ_k PSF statistic (ρ+ then ρ−) on the ``psf_stars`` tracer.

    Parameters
    ----------
    s : sacc.Sacc
        Target, mutated in place.
    k : int
        ρ index (0…5).
    theta : array_like
        Angular separations (arcmin).
    rho_p, rho_m : array_like
        ρ_k+ and ρ_k− at ``theta``.
    grid : str, optional
        Stored as the ``grid`` tag on every point (default ``'reporting'``),
        joining ξ's theta-consistency group in ``merge``'s guard.
    """
    _check_ascending("theta", theta)
    tracers = (PSF_TRACER, PSF_TRACER)
    _add_theta_series(s, RHO_PLUS.format(k=k), tracers, theta, rho_p, grid=grid)
    _add_theta_series(s, RHO_MINUS.format(k=k), tracers, theta, rho_m, grid=grid)


def add_tau(s, bins, k, theta, tau_p, tau_m, *, grid="reporting"):
    """Add a τ_k PSF-leakage statistic (τ+ then τ−).

    Parameters
    ----------
    s : sacc.Sacc
        Target, mutated in place.
    bins : tuple of int
        Source bin ``i`` and PSF; the τ tracers are ``(source_i, psf_stars)``.
        Only ``bins[0]`` is used.
    k : int
        τ index (0, 2 or 5).
    theta : array_like
        Angular separations (arcmin).
    tau_p, tau_m : array_like
        τ_k+ and τ_k− at ``theta``.
    grid : str, optional
        Stored as the ``grid`` tag on every point (default ``'reporting'``),
        joining ξ's theta-consistency group in ``merge``'s guard.
    """
    _check_ascending("theta", theta)
    tracers = (source_name(bins[0]), PSF_TRACER)
    _add_theta_series(s, TAU_PLUS.format(k=k), tracers, theta, tau_p, grid=grid)
    _add_theta_series(s, TAU_MINUS.format(k=k), tracers, theta, tau_m, grid=grid)


def assemble_covariance(s, blocks):
    """Assemble a ``BlockDiagonalCovariance`` from per-statistic blocks.

    Each block is validated against the current insertion order: its indices
    must be contiguous and ascending, the blocks must tile ``0…len(s.mean)``
    exactly (no gap, no overlap), and each block must be square with a size
    matching its index span. Any violation raises ``ValueError`` naming the
    mismatch. Cross-blocks are zero and implicit — never materialized —
    because the blocks are passed to ``add_covariance`` as a list, which
    ``sacc.BaseCovariance.make`` turns into a ``BlockDiagonalCovariance``
    (one FITS table per block, Σ block² on disk rather than a dense N² file).

    Parameters
    ----------
    s : sacc.Sacc
        Target, mutated in place via ``add_covariance``.
    blocks : sequence
        Ordered ``(selector, cov)`` pairs (or a mapping of the same). Each
        ``selector`` is either an index array, or a ``(data_type, tracers)``
        / ``(data_type, tracers, tags)`` tuple resolved through
        ``s.indices``; ``cov`` is the block's dense covariance.

    Returns
    -------
    sacc.Sacc
        ``s``, with the assembled ``BlockDiagonalCovariance`` attached.
    """
    items = blocks.items() if isinstance(blocks, dict) else blocks
    ntot = len(s.mean)
    ordered_blocks = []
    cursor = 0
    for selector, cov in items:
        idx = _resolve_indices(s, selector)
        cov = np.asarray(cov)
        if not np.array_equal(idx, np.arange(idx[0], idx[0] + len(idx))):
            raise ValueError(
                f"covariance block {selector!r} resolves to non-contiguous "
                f"or non-ascending indices {idx.tolist()}"
            )
        if idx[0] != cursor:
            raise ValueError(
                f"covariance block {selector!r} starts at index {idx[0]} but "
                f"the previous blocks cover through {cursor} — blocks must tile "
                "the data vector with no gap or overlap"
            )
        if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
            raise ValueError(
                f"covariance block {selector!r} must be square; got shape {cov.shape}"
            )
        if cov.shape[0] != len(idx):
            raise ValueError(
                f"covariance block {selector!r} has size {cov.shape[0]} but "
                f"spans {len(idx)} data points"
            )
        ordered_blocks.append(cov)
        cursor = idx[-1] + 1
    if cursor != ntot:
        raise ValueError(
            f"covariance blocks cover {cursor} of {ntot} data points — the "
            "blocks must tile the whole data vector"
        )
    s.add_covariance(ordered_blocks)
    return s


def _resolve_indices(s, selector):
    """Resolve a covariance-block selector to a sorted index array."""
    if isinstance(selector, (np.ndarray, list, tuple, range)) and not (
        len(selector) in (2, 3) and isinstance(selector[0], str)
    ):
        return np.asarray(selector, dtype=int)
    data_type, tracers = selector[0], selector[1]
    tags = selector[2] if len(selector) == 3 else {}
    return _indices(s, data_type, tuple(tracers), **tags)


def add_diagonal_covariance(s, variances):
    """Attach a ``DiagonalCovariance`` from a 1-D variance array.

    The 1-D array is passed straight to ``add_covariance`` (never
    ``np.diag``), which is what makes SACC store a ``DiagonalCovariance``.

    Parameters
    ----------
    s : sacc.Sacc
        Target, mutated in place.
    variances : array_like
        Per-point variances, ``len == len(s.mean)``.

    Returns
    -------
    sacc.Sacc
        ``s``, with the ``DiagonalCovariance`` attached.
    """
    s.add_covariance(np.asarray(variances))
    return s


def get_nz(s, i):
    """Return ``(z, nz)`` for source bin ``i``."""
    tracer = s.tracers[source_name(i)]
    return tracer.z, tracer.nz


def _get_pm(s, dtype_p, dtype_m, tracers, **tags):
    """Return ``(theta, plus, minus)`` for a +/− data-type pair."""
    return (
        _tag(s, dtype_p, tracers, "theta", **tags),
        _mean(s, dtype_p, tracers, **tags),
        _mean(s, dtype_m, tracers, **tags),
    )


def get_xi(s, bins, *, grid):
    """Return ``(theta, xip, xim)`` for one tracer pair and grid."""
    return _get_pm(s, XI_PLUS, XI_MINUS, _pair(bins), grid=grid)


def get_gammat(s, lens_bin, source_bin, *, grid="reporting"):
    """Return ``(theta, gammat)`` for one ``(lens_bin, source_bin)`` pair and grid."""
    tracers = (source_name(int(source_bin)), lens_name(int(lens_bin)))
    return (
        _tag(s, GAMMA_T, tracers, "theta", grid=grid),
        _mean(s, GAMMA_T, tracers, grid=grid),
    )


def get_w(s, lens_bins, *, grid="reporting"):
    """Return ``(theta, w)`` for one lens bin pair and grid."""
    i, j = sorted(int(b) for b in lens_bins)
    tracers = (lens_name(i), lens_name(j))
    return (
        _tag(s, W_THETA, tracers, "theta", grid=grid),
        _mean(s, W_THETA, tracers, grid=grid),
    )


class _XiView(types.SimpleNamespace):
    """What :func:`xi_correlation` returns; ``cov`` is sliced out when first read."""

    @functools.cached_property
    def cov(self):
        return (
            None if self._covariance is None else self._covariance.get_block(self._rows)
        )


def xi_correlation(s, bins=(0, 0), grid=None):
    """One ξ± series of ``s``, shaped like the TreeCorr ``GGCorrelation`` it came from.

    Carries ``meanr``, ``rnom``, ``xip``, ``xim``, ``varxip``, ``varxim``,
    ``cov``, ``npairs``, ``weight``, ``left_edges``, ``right_edges`` and
    ``npatch1``, so code written against a measurement reads a part unchanged.
    ``grid`` may be left out when the pair's ξ± lies on one grid. The edges are
    the log-binning edges about the nominal centres (``theta_nom``), and ``cov``
    is the series' block of the part's covariance.
    """
    tracers = _pair(bins)
    if grid is None:
        grids = {s.data[i].tags.get("grid") for i in _indices(s, XI_PLUS, tracers)}
        if len(grids) > 1:
            raise ValueError(
                f"ξ± of {tracers} lies on grids {sorted(grids)}; pass grid="
            )
        (grid,) = grids
    tags = {} if grid is None else {"grid": grid}
    plus, minus = (_indices(s, t, tracers, **tags) for t in (XI_PLUS, XI_MINUS))
    rows = np.concatenate([plus, minus])

    def tag(name):
        values = [s.data[i].tags.get(name) for i in plus]
        return None if None in values else np.array(values, float)

    covariance = s.covariance
    if covariance is None:
        variances = np.full(len(rows), np.nan)
    elif isinstance(covariance, sacc.covariance.DiagonalCovariance):
        variances = np.asarray(covariance.diag)[rows]
    else:
        variances = np.diagonal(covariance.dense)[rows]
    rnom = tag("theta_nom")
    edges = (None, None)
    if rnom is not None and len(rnom) > 1:
        half_bin = np.log(rnom[-1] / rnom[0]) / (len(rnom) - 1) / 2
        edges = (rnom * np.exp(-half_bin), rnom * np.exp(half_bin))
    return _XiView(
        meanr=tag("theta"),
        rnom=rnom,
        xip=s.mean[plus],
        xim=s.mean[minus],
        varxip=variances[: len(plus)],
        varxim=variances[len(plus) :],
        npairs=tag("npairs"),
        weight=tag("weight"),
        left_edges=edges[0],
        right_edges=edges[1],
        npatch1=int(s.metadata.get("npatch", 1)),
        _covariance=covariance,
        _rows=rows,
    )


def get_pseudo_cl(s, bins):
    """Return ``(ell_eff, cl_ee, cl_bb, cl_eb, window)`` for one tracer pair.

    ``cl_bb``/``cl_eb`` come back ``None`` if the file doesn't carry that
    component (``add_pseudo_cl`` makes both optional). ``window`` is the
    shared ``sacc.BandpowerWindow`` recovered via ``get_bandpower_windows``;
    its columns are in the same insertion order as the returned
    ``ell_eff``/``cl`` arrays, so window column ``j`` corresponds to
    ``ell_eff[j]``.
    """
    tracers = _pair(bins)
    window = s.get_bandpower_windows(s.indices(CL_EE, tracers))
    return (
        _tag(s, CL_EE, tracers, "ell"),
        _mean(s, CL_EE, tracers),
        _mean_optional(s, CL_BB, tracers),
        _mean_optional(s, CL_EB, tracers),
        window,
    )


def get_cosebis(s, bins, scale_cut=None):
    """Return ``(n, En, Bn)`` for one tracer pair.

    ``Bn`` comes back ``None`` if the file doesn't carry it (``add_cosebis``
    makes it optional).

    Parameters
    ----------
    scale_cut : tuple of float, optional
        ``(theta_min, theta_max)`` to select when several cuts share the file.
    """
    tracers = _pair(bins)
    if scale_cut is None:
        cuts = {
            (s.data[i].tags["theta_min"], s.data[i].tags["theta_max"])
            for i in _indices(s, COSEBI_EE, tracers)
        }
        if len(cuts) > 1:
            raise ValueError(
                f"several COSEBIs scale cuts share the file ({sorted(cuts)}) "
                "— pass scale_cut=(theta_min, theta_max) to pick one"
            )
    tags = dict(zip(("theta_min", "theta_max"), map(float, scale_cut or ())))
    modes = _tag(s, COSEBI_EE, tracers, "n", **tags)
    return (
        modes.astype(int),
        _mean(s, COSEBI_EE, tracers, **tags),
        _mean_optional(s, COSEBI_BB, tracers, **tags),
    )


def get_pure_eb(s, bins):
    """Return ``(theta, {key: array})`` for whichever pure-EB blocks exist.

    xip_E/xim_E are always present (``add_pure_eb`` requires them); the dict
    holds whichever of the B and ambiguous-mode keys (out of ``PURE_KEYS``:
    xip_E, xim_E, xip_B, xim_B, xip_amb, xim_amb) the file actually carries —
    a key absent from the file is simply absent from the dict, not mapped to
    ``None``.
    """
    tracers = _pair(bins)
    theta = _tag(s, PURE_TYPES["xip_E"], tracers, "theta")
    arrays = {}
    for key in PURE_KEYS:
        values = _mean_optional(s, PURE_TYPES[key], tracers)
        if values is not None:
            arrays[key] = values
    return theta, arrays


def get_rho(s, k):
    """Return ``(theta, rho_p, rho_m)`` for ρ index ``k``."""
    tracers = (PSF_TRACER, PSF_TRACER)
    return _get_pm(s, RHO_PLUS.format(k=k), RHO_MINUS.format(k=k), tracers)


def get_tau(s, bins, k):
    """Return ``(theta, tau_p, tau_m)`` for τ index ``k`` and source bin."""
    tracers = (source_name(bins[0]), PSF_TRACER)
    return _get_pm(s, TAU_PLUS.format(k=k), TAU_MINUS.format(k=k), tracers)


def _indices(s, data_type, tracers, **tag_filters):
    """``Sacc.indices`` that fails loud instead of selecting nothing.

    ``Sacc.indices`` returns an *empty array* (warning only) when a selection
    matches no point — e.g. a typo'd tag value, or a float tag filter that is
    not bitwise-identical to the stored one. Every reader here funnels through
    this guard so an unmatched selection raises instead of propagating empty
    arrays downstream.
    """
    idx = np.asarray(s.indices(data_type, tracers, **tag_filters), dtype=int)
    if len(idx) == 0:
        raise ValueError(
            f"selection matched no points: ({data_type}, {tracers}, "
            f"{tag_filters}) — note float tags match by exact equality"
        )
    return idx


def _mean(s, data_type, tracers, **tag_filters):
    """Mean values for a selection, in ``s.indices`` (insertion) order.

    Never re-sort: insertion order is the covariance and bandpower-window
    order, so returning in ``s.indices`` order keeps every reader aligned with
    the covariance for any file (and ascending for canonically-written files,
    which the writers enforce).
    """
    return s.mean[_indices(s, data_type, tracers, **tag_filters)]


def _tag(s, data_type, tracers, tag, **tag_filters):
    """Values of ``tag`` for a selection, in insertion order."""
    idx = _indices(s, data_type, tracers, **tag_filters)
    return np.array([s.data[i].tags[tag] for i in idx])


def _mean_optional(s, data_type, tracers, **tag_filters):
    """Mean values for a selection, or ``None`` if the file has none.

    Used by composite readers (``get_pseudo_cl``, ``get_cosebis``,
    ``get_pure_eb``) for the components a writer made optional (BB/EB,
    COSEBI Bₙ, pure B/ambiguous): absence is a legitimate "this file doesn't
    have that piece", not a typo to fail loud on — unlike ``_mean``/
    ``_indices``, used for selections that name a component explicitly.
    """
    idx = np.asarray(s.indices(data_type, tracers, **tag_filters), dtype=int)
    return s.mean[idx] if len(idx) else None


def extract(s, data_type=None, tracers=None, **tag_filters):
    """Extract a sub-Sacc (points + aligned covariance sub-block).

    A copy is made and everything *not* matching the selection is removed, so
    the covariance sub-block comes out correctly aligned and the original is
    untouched.

    Parameters
    ----------
    s : sacc.Sacc
        Source, left unmodified.
    data_type : str, optional
        Data type to keep.
    tracers : tuple, optional
        Tracer pair to keep, as SACC tracer **names** (e.g.
        ``("source_0", "source_0")`` or ``("source_0", "psf_stars")``) — *not*
        integer bin indices. This differs deliberately from the ``add_*`` /
        ``get_*`` interface, whose ``bins`` argument takes integer pairs:
        ``extract`` is the generic selection escape hatch, mirroring
        ``Sacc.keep_selection`` and addressing non-source tracers uniformly.
    **tag_filters
        Tag filters (plain kwargs, e.g. ``grid='integration'``).

    Returns
    -------
    sacc.Sacc
        New Sacc holding only the selected points.
    """
    sub = s.copy()
    tracer_filter = {"tracers": tuple(tracers)} if tracers is not None else {}
    sub.keep_selection(data_type, **tracer_filter, **tag_filters)
    if len(sub.mean) == 0:
        raise ValueError(
            f"extract selected no points: ({data_type}, {tracers}, {tag_filters})"
        )
    return sub


def validate_compatible_saccs(saccs, ignore_metadata_keys=()):
    """Validate metadata and shared tracers across Sacc parts.

    Returns ``(metadata, tracers, same_tracers)`` where ``metadata`` and
    ``tracers`` are the validated unions across all inputs and ``same_tracers``
    lists tracer names appearing in more than one input. Raises ``ValueError``
    if any non-ignored metadata key or shared tracer differs across inputs.
    For keys in ``ignore_metadata_keys``, the first part's value is kept.
    """
    saccs = list(saccs)
    ignored = set(ignore_metadata_keys)
    metadata = {}
    for s in saccs:
        for key, value in s.metadata.items():
            if key in metadata:
                if key in ignored:
                    continue
                if metadata[key] != value:
                    raise ValueError(
                        f"conflicting metadata across merge inputs: {key!r} is "
                        f"{metadata[key]!r} in one input and {value!r} in another"
                    )
            metadata[key] = value
    tracers = {}
    seen, shared = set(), set()  # tracers appearing in more than one input
    for s in saccs:
        shared |= seen & set(s.tracers)
        seen |= set(s.tracers)
        for name, tracer in s.tracers.items():
            tracers.setdefault(name, tracer)
    same_tracers = sorted(shared)
    # The library keeps the FIRST input's tracer on a name clash with no
    # equality check — verify shared tracers really are the same object.
    for name in same_tracers:
        first, *rest = [s.tracers[name] for s in saccs if name in s.tracers]
        for other in rest:
            if type(other) is not type(first) or not all(
                np.array_equal(getattr(first, a, None), getattr(other, a, None))
                for a in ("z", "nz")
            ):
                raise ValueError(
                    f"shared tracer {name!r} differs across merge inputs — "
                    "the merged file would silently keep the first"
                )
    return metadata, tracers, same_tracers


def merge(saccs):
    """Merge several per-statistic Sacc objects into one file's worth.

    A thin wrapper around ``sacc.concatenate_data_sets``: data points
    concatenate in input order, tracers shared by several inputs (the
    ``source_i`` NZ tracers, ``psf_stars``) are stored once, and the
    covariance combines block-diagonally in the same order — the library
    requires either **all** inputs to carry a covariance or **none**, and
    raises otherwise (cross-statistic covariance assembly beyond
    block-diagonal is out of scope here; see ``assemble_covariance``).

    Metadata must be consistent: keys present in several inputs must carry
    equal values, and the union lands on the result. This deliberately replaces
    the library's clash behaviour, which mangles clashing keys by appending
    labels.

    Grid consistency follows tagging semantics: the ``grid`` tag declares
    which binning a set of points lives on, so all same-length theta (or
    ell) arrays under one tag value must be bitwise identical — sacc itself
    never validates angles across data types/tracers, and a grid that
    differs only at floating-point level chokes CosmoSIS downstream instead
    of failing loud here. Different lengths within a tag group pass
    (scale-cut subsets are legitimate); grids under different tag values
    are unconstrained (``reporting`` vs ``integration`` differ by design);
    θ and ℓ are separate domains, each checked against itself only. ℓ
    series sharing a bitwise-equal grid must also share the bandpower
    window (series without windows skip that check).

    Parameters
    ----------
    saccs : sequence of sacc.Sacc
        The per-statistic data sets, in the insertion order the merged file
        should have. Inputs are left unmodified.

    Returns
    -------
    sacc.Sacc
        The merged data set.

    Raises
    ------
    ValueError
        If metadata conflicts, a shared tracer differs across inputs, two
        same-length theta or ell arrays under the same ``grid`` tag value
        are not bitwise identical, or two ℓ series sharing a grid carry
        different bandpower windows.
    """
    saccs = list(saccs)
    metadata, _, same_tracers = validate_compatible_saccs(saccs)
    # Strip metadata before concatenating (the library "resolves" clashing
    # keys by renaming them), then restore the validated union.
    stripped = [s.copy() for s in saccs]
    for s in stripped:
        s.metadata.clear()
    merged = sacc.concatenate_data_sets(*stripped, same_tracers=same_tracers)
    for key, value in metadata.items():
        merged.metadata[key] = value
    _check_grid_consistency(merged, "theta")
    _check_grid_consistency(merged, "ell")
    return merged


def _grid_groups(s, angle):
    """Nested map ``grid-tag-value -> (data_type, tracers) -> point indices``.

    One entry per ``(data_type, tracers)`` series carrying an ``angle``
    (``'theta'`` or ``'ell'``) tag, in each series' own insertion order
    (never re-sorted), nested under the ``grid`` tag value it lives on
    (``None`` for untagged series) — the shape ``merge``'s consistency
    guard checks within each tag value. Indices (not angle values) are
    kept so the ℓ check can also recover each series' bandpower window.
    """
    groups = {}
    for i, point in enumerate(s.data):
        if angle in point.tags:
            groups.setdefault(point.tags.get("grid"), {}).setdefault(
                (point.data_type, point.tracers), []
            ).append(i)
    return groups


def _check_grid_consistency(s, angle):
    """Raise unless same-length ``angle`` arrays under one ``grid`` tag match.

    Consistency follows tagging semantics: the ``grid`` tag declares which
    binning a series lives on, so all same-length theta (or ell) arrays
    sharing a tag value must be bitwise identical — sacc never validates
    angles across data types/tracers, and a grid diverging at
    floating-point level chokes CosmoSIS downstream instead of failing
    loud here. Different lengths within a tag value pass (scale-cut
    subsets are legitimate); series under different tag values are
    unconstrained (``reporting`` vs ``integration`` differ by design).
    θ and ℓ are separate domains, each checked against itself only. For
    ℓ, two series on a bitwise-equal grid must also share the bandpower
    window (equal window ells and weight matrix); series without windows
    (foreign files) skip the window check.
    """
    for tag, by_series in _grid_groups(s, angle).items():
        series = [
            (key, np.array([s.data[i].tags[angle] for i in idx]), idx)
            for key, idx in by_series.items()
        ]
        for i, (key_a, arr_a, idx_a) in enumerate(series):
            for key_b, arr_b, idx_b in series[i + 1 :]:
                if len(arr_a) != len(arr_b):
                    continue
                if not np.array_equal(arr_a, arr_b):
                    max_diff = np.max(np.abs(arr_a - arr_b))
                    raise ValueError(
                        f"{angle} grids under the same grid tag ({tag!r}) "
                        f"differ; harmonize upstream — groups {key_a!r} and "
                        f"{key_b!r} (max abs diff {max_diff:.3e})"
                    )
                if angle != "ell" or any(
                    "window" not in s.data[idx[0]].tags for idx in (idx_a, idx_b)
                ):
                    continue
                win_a, win_b = map(s.get_bandpower_windows, (idx_a, idx_b))
                if not (
                    np.array_equal(win_a.values, win_b.values)
                    and np.array_equal(win_a.weight, win_b.weight)
                ):
                    raise ValueError(
                        f"bandpower windows differ between series sharing an "
                        f"ell grid under grid tag {tag!r}; harmonize upstream "
                        f"— groups {key_a!r} and {key_b!r}"
                    )


# --------------------------------------------------------------------------- #
# Saving: a birth is concealed under its catalogue's blind, a derivation
# inherits its inputs' stamp
# --------------------------------------------------------------------------- #
STAMP_KEY = "blind"
#: Beside the stamp of a blinded part: the hash of the record it was concealed with.
RECORD_KEY = "blind_record"


def stamp(s):
    """The blind ``s`` was saved under, its ``blind`` metadata."""
    if STAMP_KEY not in s.metadata:
        raise ValueError(
            "this SACC carries no blind stamp, so nothing says whether it is "
            "concealed; write it with sacc_io.save"
        )
    return s.metadata[STAMP_KEY]


def expect(part, blind):
    """Refuse a part from a different blind before consuming its signal. ``blind``
    is a :class:`sp_validation.blinding.Blind`, a name or a record's path; with the
    record at hand, a part concealed with another record of that name is refused too."""
    from .blinding import Blind, name_of

    if isinstance(blind, str):
        path = Path(blind) if blind.endswith(".blind.json") else None
        blind = Blind(name_of(blind), path)
    if stamp(part) != blind.name:
        raise ValueError(
            f"part is stamped {stamp(part)}, but the catalogue is declared under "
            f"{blind.name}"
        )
    record = part.metadata.get(RECORD_KEY)
    if record and blind.path and record != blind.digest():
        raise ValueError(f"part was concealed with another record named {blind.name}")


def seal(s, blind, theory=None):
    """What :func:`save` writes for a birth, kept in memory: a copy of ``s``
    concealed under ``blind`` with ``theory`` and stamped with its name."""
    if STAMP_KEY in s.metadata:
        raise ValueError(
            "this SACC already carries a blind stamp, so it is not a birth; "
            "save it with derived_from=[its input parts]"
        )
    if blind.name == "none":
        out = s.copy()
    else:
        from .blinding import conceal

        out = conceal(s, blind, theory)
    out.metadata[STAMP_KEY] = blind.name
    if blind.path is not None:
        out.metadata[RECORD_KEY] = blind.digest()
    return out


def derived_stamp(parts):
    """The metadata a derivation inherits, for SACC and NPZ alike: its parts' common
    stamp and, where they carry one, the hash of their blind's record."""
    stamps = {stamp(p) for p in parts}
    records = {p.metadata[RECORD_KEY] for p in parts if RECORD_KEY in p.metadata}
    if len(stamps) != 1 or len(records) > 1:
        raise ValueError(f"input parts carry different blinds: {sorted(stamps)}")
    return {STAMP_KEY: stamps.pop(), **{RECORD_KEY: r for r in records}}


def save_npz(arrays, path, *, derived_from):
    """Save a cosmological array cache with the same inheritance as SACC."""
    np.savez(path, **{**arrays, **derived_stamp(derived_from)})


def load_npz(path, *, blind):
    """Check explicit provenance before reading any cached signal arrays."""
    from types import SimpleNamespace

    with np.load(path, allow_pickle=False) as data:
        if STAMP_KEY not in data:
            raise ValueError("cosmological NPZ is missing its blind stamp")
        keys = [k for k in (STAMP_KEY, RECORD_KEY) if k in data]
        expect(SimpleNamespace(metadata={k: str(data[k].item()) for k in keys}), blind)
        return {k: data[k] for k in data.files if k not in keys}


def save(s, path, *, blind=None, theory=None, derived_from=None):
    """Write ``s`` to ``path`` (FITS) and return what was written.

    - ``save(s, path, blind=b)``: a birth. ``b`` is a
      :class:`sp_validation.blinding.Blind`; unless it is ``none``, every row
      of ``s`` is shifted by t(hidden) − t(fiducial), t being ``theory``
      (:mod:`sp_validation.blinding` describes a theory and has the default). The
      output is stamped with ``b``'s name and its record's hash.
    - ``save(s, path, derived_from=parts)``: a derivation (COSEBIs, pure-E/B,
      an assembly); the parts must share one :func:`stamp`, which ``s`` takes,
      unshifted. With ``blind=b`` too, that stamp must be ``b``'s name.

    A measurement computes its signal and saves (or seals) it in the same
    function, returning the sealed part, so on a blinded catalogue its raw
    signal never leaves that function.
    """
    if derived_from is not None:
        out = s.copy()
        out.metadata.update(derived_stamp(derived_from))
        if blind is not None:
            expect(out, blind)
    elif blind is not None:
        out = seal(s, blind, theory)
    else:
        raise ValueError("save needs blind= (a birth) or derived_from= (a derivation)")
    out.save_fits(str(path), overwrite=True)
    return out


def load(path, blind=None):
    """Load a SACC, checking its stamp against ``blind`` when supplied."""
    part = sacc.Sacc.load_fits(str(path))
    if blind is not None:
        expect(part, blind)
    return part


# =============================================================================
# CosmoSIS 2pt-FITS
# =============================================================================

# The QUANT1/QUANT2 header pair CosmoSIS stamps on each 2pt table, keyed by the
# extension name — copied from cosmosis_fitting.py so the headers match card
# for card.
_QUANT = {
    "XI_PLUS": ("G+R", "G+R"),
    "XI_MINUS": ("G-R", "G-R"),
    "CELL_EE": ("GEF", "GEF"),
    "CELL_BB": ("GBF", "GBF"),
    "TAU_0_PLUS": ("G+R", "P+R"),
    "TAU_2_PLUS": ("G+R", "SR+R"),
}


def _twopoint_hdu(
    name, values, ang, *, ang_unit=None, bin1=None, bin2=None, angbin=None
):
    """Build one 2pt BinTableHDU (BIN1/BIN2/ANGBIN/VALUE/ANG).

    Reproduces ``cosmosis_fitting.py._create_2pt_hdu`` /``cl_to_fits`` exactly:
    same column order and formats, the ``2PTDATA`` marker, the QUANT pair for
    ``name``, and NZ_SOURCE kernels. ``ang_unit`` stamps ``TUNIT`` on the ANG
    column ("arcmin" for real-space ξ/τ; unset for Cℓ, whose ANG is ℓ).
    """
    nbins = len(values)
    if angbin is None:
        angbin = np.arange(1, nbins + 1)
    columns = [
        fits.Column(
            name="BIN1", format="K", array=np.ones(nbins) if bin1 is None else bin1
        ),
        fits.Column(
            name="BIN2", format="K", array=np.ones(nbins) if bin2 is None else bin2
        ),
        fits.Column(name="ANGBIN", format="K", array=angbin),
        fits.Column(name="VALUE", format="D", array=values),
        fits.Column(name="ANG", format="D", unit=ang_unit, array=ang),
    ]
    hdu = fits.BinTableHDU.from_columns(fits.ColDefs(columns), name=name)
    quant1, quant2 = _QUANT[name]
    for key, value in {
        "2PTDATA": "T",
        "QUANT1": quant1,
        "QUANT2": quant2,
        "KERNEL_1": "NZ_SOURCE",
        "KERNEL_2": "NZ_SOURCE",
        "WINDOWS": "SAMPLE",
    }.items():
        hdu.header[key] = value
    return hdu


def _nz_hdu(s, n_bins):
    """Build the NZDATA HDU from the SACC ``source_i`` NZ tracers.

    Reproduces ``cosmosis_fitting.py.nz_to_fits``: Z_MID from the tracer ``z``
    grid (assumed uniform), Z_LOW/Z_HIGH as ± half a step, one ``BIN{i+1}``
    column per source bin, and the NZDATA/NBIN/NZ header cards. All source bins
    are required to share the ``z`` grid — the single ``Z_MID`` axis of the
    DES NZDATA table.
    """
    z_mid, nz0 = get_nz(s, 0)
    z_mid = np.asarray(z_mid, dtype=float)
    step = z_mid[1] - z_mid[0]
    z_low = z_mid - step / 2
    z_high = z_mid + step / 2

    columns = [
        fits.Column(name="Z_LOW", format="D", array=z_low),
        fits.Column(name="Z_MID", format="D", array=z_mid),
        fits.Column(name="Z_HIGH", format="D", array=z_high),
    ]
    for i in range(n_bins):
        z_i, nz_i = get_nz(s, i)
        if not np.array_equal(np.asarray(z_i, dtype=float), z_mid):
            raise ValueError(
                f"source bin {i} n(z) grid differs from source bin 0; the DES "
                "NZDATA table requires one shared Z_MID axis"
            )
        columns.append(fits.Column(name=f"BIN{i + 1}", format="D", array=nz_i))

    hdu = fits.BinTableHDU.from_columns(fits.ColDefs(columns), name="NZDATA")
    for key, value in {
        "NZDATA": "T  ",
        "EXTNAME": "NZ_SOURCE",
        "NBIN": n_bins,
        "NZ": len(z_low),
    }.items():
        hdu.header[key] = value
    return hdu


def _cov_hdu(matrix, block_names, block_starts, extname="COVMAT", name_in_ctor=False):
    """Build a covariance ImageHDU with ``NAME_i``/``STRT_i`` block headers.

    Reproduces the two covariance builders in ``cosmosis_fitting.py`` card for
    card. The blocked ξ/τ ``covdat_to_fits`` builds ``ImageHDU(cov)`` unnamed
    and stamps ``COVDATA`` then ``EXTNAME`` from a dict; the ``cov_cl_to_fits``
    CELL covariance builds ``ImageHDU(cov, name="COVMAT_CELL")`` (so the EXTNAME
    card is created early, with astropy's standard comment) before re-stamping.
    ``name_in_ctor`` selects the second form so the card order matches exactly.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"covariance must be square; got shape {matrix.shape}")
    hdu = fits.ImageHDU(matrix, name=extname) if name_in_ctor else fits.ImageHDU(matrix)
    hdu.header["COVDATA"] = "True"
    hdu.header["EXTNAME"] = extname
    for i, (name, start) in enumerate(zip(block_names, block_starts)):
        hdu.header[f"NAME_{i}"] = name
        hdu.header[f"STRT_{i}"] = int(start)
    return hdu


def _twopoint_series(s, name, dtype, pairs, *, angle, ang_unit=None):
    """One type-major table and its SACC indices, in numeric bin-pair order."""
    indices, bin1, bin2, angbin = [], [], [], []
    for i, j in pairs:
        idx = _indices(s, dtype, _pair((i, j)), grid="reporting")
        indices.extend(idx)
        bin1.extend([i + 1] * len(idx))
        bin2.extend([j + 1] * len(idx))
        angbin.extend(range(1, len(idx) + 1))
    indices = np.asarray(indices, dtype=int)
    hdu = _twopoint_hdu(
        name,
        s.mean[indices],
        [s.data[k].tags[angle] for k in indices],
        ang_unit=ang_unit,
        bin1=bin1,
        bin2=bin2,
        angbin=angbin,
    )
    return hdu, indices


def _source_pairs(s, n_bins):
    """Require the complete upper triangle of reporting ξ source pairs."""
    indices = s.indices(XI_PLUS, grid="reporting")
    if len(indices) == 0:
        raise ValueError(f"SACC has no reporting {XI_PLUS} — nothing to convert")
    pairs = [(i, j) for i in range(n_bins) for j in range(i, n_bins)]
    actual = {s.data[k].tracers for k in indices}
    if actual != {_pair(p) for p in pairs}:
        raise ValueError(f"n_bins={n_bins} does not match reporting ξ pairs {actual}")
    return pairs


def sacc_to_twopoint_fits(
    s,
    path,
    *,
    rho_stats_hdu=None,
    tau_stats_hdu=None,
    n_bins=1,
):
    """Convert an analysis SACC to a CosmoSIS 2pt-FITS file.

    The assembled ``HDUList`` matches the legacy ``cosmosis_fitting.py`` product
    for the configuration the SACC describes: PRIMARY, NZ_SOURCE, COVMAT, then
    (if present) COVMAT_CELL, XI_PLUS, XI_MINUS, (if present) CELL_EE / CELL_BB,
    and (if the rho/tau sidecars are supplied) TAU_0_PLUS, TAU_2_PLUS,
    RHO_STATS. The data vector and its covariance are laid out type-major
    (all ξ+, then all ξ−, then the τ blocks), which is the DES ``twopoint``
    convention CosmoSIS reads.

    Parameters
    ----------
    s : sacc.Sacc
        Analysis SACC (reporting ξ±, optional pseudo-Cℓ, covariance, and — for the
        ρ/τ product — the τ data points; see ``rho_stats_hdu``).
    path : str
        Output FITS path (overwritten).
    rho_stats_hdu, tau_stats_hdu : astropy.io.fits.BinTableHDU, optional
        The rho-stats / tau-stats sidecar HDUs, copied verbatim as today's
        assembly does. Required together to write the ρ/τ product; the SACC
        alone cannot rebuild the ``varrho_*`` columns Sacha's fork reads. When
        omitted, a pure ξ (± Cℓ) product is written.
    n_bins : int, optional
        Number of source bins (default 1). Emits the complete upper triangle
        in numeric pair order within each type, with 1-indexed BIN1/BIN2 and
        one NZ column per bin. The legacy ρ/τ sidecars support one bin only.

    Returns
    -------
    astropy.io.fits.HDUList
        The assembled list, also written to ``path``.

    Raises
    ------
    ValueError
        If reporting ξ pairs do not match ``n_bins``, or if the legacy ρ/τ
        sidecars are supplied incompletely or for multiple source bins.
    """
    if (rho_stats_hdu is None) != (tau_stats_hdu is None):
        raise ValueError(
            "rho_stats_hdu and tau_stats_hdu must be supplied together "
            "(the ρ/τ product needs both, or neither for a pure-ξ product)"
        )
    pairs = _source_pairs(s, n_bins)
    use_rho_tau = rho_stats_hdu is not None
    if use_rho_tau and n_bins != 1:
        raise ValueError("the legacy ρ/τ sidecars support one source bin only")

    nz_hdu = _nz_hdu(s, n_bins)
    xip_hdu, idx_p = _twopoint_series(
        s, "XI_PLUS", XI_PLUS, pairs, angle="theta", ang_unit="arcmin"
    )
    xim_hdu, idx_m = _twopoint_series(
        s, "XI_MINUS", XI_MINUS, pairs, angle="theta", ang_unit="arcmin"
    )
    theta = xip_hdu.data["ANG"]
    cell_hdu, cov_cell_hdu = _build_cell(s, pairs)
    cov_hdu = _build_covmat(s, idx_p, idx_m, use_rho_tau=use_rho_tau)

    tau_hdus, rho_hdu = _build_rho_tau(rho_stats_hdu, tau_stats_hdu, theta, use_rho_tau)

    # HDU order mirrors cosmosis_fitting.py's __main__: PRIMARY, NZ, COVMAT,
    # COVMAT_CELL, XI±, CELL_EE, then the τ/ρ tables.
    hdu_list = [fits.PrimaryHDU(), nz_hdu, cov_hdu]
    if cov_cell_hdu is not None:
        hdu_list.append(cov_cell_hdu)
    hdu_list.extend([xip_hdu, xim_hdu])
    if cell_hdu is not None:
        hdu_list.append(cell_hdu)
    if use_rho_tau:
        hdu_list.extend([*tau_hdus, rho_hdu])

    hdul = fits.HDUList(hdu_list)
    hdul.writeto(path, overwrite=True)
    return hdul


def _build_cell(s, pairs):
    """Build the CELL_EE 2pt HDU plus the COVMAT_CELL HDU from the SACC pseudo-Cℓ.

    Returns ``(None, None)`` when the SACC has no pseudo-Cℓ. Only CELL_EE is
    emitted — the harmonic ``2pt_like`` fits ``data_sets=CELL_EE``, and today's
    assembly appends CELL_EE alone (it builds a CELL_BB HDU but discards it).
    The SACC still carries EE/BB/EB with bandpower windows for the B-mode
    null-test path; this converter surfaces only the block CosmoSIS reads. The
    CELL covariance (the EE bandpower covariance) lives in its own COVMAT_CELL
    ImageHDU, matching today's product.
    """
    if CL_EE not in s.get_data_types():
        return None, None

    cell_hdu, cell_idx = _twopoint_series(s, "CELL_EE", CL_EE, pairs, angle="ell")
    cov_cell = s.covariance.get_block(cell_idx)
    cov_cell_hdu = _cov_hdu(
        cov_cell, ["CELL_EE"], [0], extname="COVMAT_CELL", name_in_ctor=True
    )
    return cell_hdu, cov_cell_hdu


def _build_covmat(s, idx_p, idx_m, *, use_rho_tau):
    """Assemble the blocked COVMAT (ξ± type-major, then the τ blocks).

    The ξ covariance is pulled from the SACC as the contiguous ξ+/ξ− block for
    the pair and permuted from pair-major (SACC) to type-major (2pt-FITS). Under
    ``use_rho_tau`` the τ_0/τ_2 covariance blocks are appended block-diagonally
    with zero ξ↔τ cross-blocks, exactly as ``covdat_to_fits`` builds them.
    """
    n_theta = len(idx_p)
    xi_idx = np.concatenate([idx_p, idx_m])  # type-major permutation
    xi_cov = s.covariance.get_block(xi_idx)

    names = ["XI_PLUS", "XI_MINUS"]
    starts = [0, n_theta]
    matrix = xi_cov

    if use_rho_tau:
        # The τ covariance couples τ_0+ and τ_2+ (today's assembly truncates the
        # 3-statistic CosmoCov τ covariance to its first 2 blocks and lays it in
        # as ONE contiguous [τ_0+; τ_2+] block — cross-correlation kept). In the
        # SACC those two selections are not adjacent (τ_0− sits between them), so
        # gather both index sets and extract the joint sub-block, ξ↔τ zero.
        tau_pair = (source_name(0), PSF_TRACER)
        idx_tau0 = _indices(s, TAU_PLUS.format(k=0), tau_pair, grid="reporting")
        idx_tau2 = _indices(s, TAU_PLUS.format(k=2), tau_pair, grid="reporting")
        tau_idx = np.concatenate([idx_tau0, idx_tau2])
        tau_cov = s.covariance.get_block(tau_idx)
        matrix = _block_diag(matrix, tau_cov)
        names += ["TAU_0_PLUS", "TAU_2_PLUS"]
        starts += [2 * n_theta, 2 * n_theta + len(idx_tau0)]

    return _cov_hdu(matrix, names, starts)


def _block_diag(*blocks):
    """Stack square blocks block-diagonally with zero cross-blocks."""
    sizes = [b.shape[0] for b in blocks]
    n = sum(sizes)
    out = np.zeros((n, n))
    start = 0
    for b in blocks:
        out[start : start + b.shape[0], start : start + b.shape[0]] = b
        start += b.shape[0]
    return out


def _build_rho_tau(rho_stats_hdu, tau_stats_hdu, theta, use_rho_tau):
    """Build the TAU_{0,2}_PLUS 2pt HDUs and the verbatim RHO_STATS HDU.

    Mirrors ``tau_to_fits`` / ``rho_to_fits``: τ_0/τ_2 read their ``tau_k_p``
    columns onto the shared ξ θ grid (consistency step); RHO_STATS is copied
    verbatim from the sidecar with its θ column forced onto the ξ grid. The
    ``varrho_*`` columns ride along in the copy — they are why the sidecar is
    required (the SACC cannot supply them).
    """
    if not use_rho_tau:
        return (), None

    tau = tau_stats_hdu.data
    tau0_hdu = _twopoint_hdu("TAU_0_PLUS", tau["tau_0_p"], theta, ang_unit="arcmin")
    tau2_hdu = _twopoint_hdu("TAU_2_PLUS", tau["tau_2_p"], theta, ang_unit="arcmin")

    rho_hdu = rho_stats_hdu.copy()
    rho_hdu.name = "RHO_STATS"
    rho_hdu.data = rho_hdu.data.copy()
    rho_hdu.data["theta"] = theta
    return (tau0_hdu, tau2_hdu), rho_hdu


# =============================================================================
# OneCovariance
# =============================================================================


def nz_table(s, n_bins):
    """Stack the SACC ``source_i`` NZ tracers into a OneCovariance n(z) table.

    Parameters
    ----------
    s : sacc.Sacc
        SACC holding ``source_0 … source_{n_bins-1}`` NZ tracers.
    n_bins : int
        Number of tomographic source bins to write.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_z, n_bins + 1)``: column 0 the shared redshift
        grid, columns ``1 … n_bins`` the per-bin ``n(z)``. This is the
        OneCovariance combined-file layout (``redshift  n_1(z) … n_N(z)``).

    Raises
    ------
    ValueError
        If any source bin is missing, or if the bins do not share one z grid
        (OneCovariance's combined file has a single redshift column, so the
        grids must agree bin-for-bin).
    """
    z0, nz0 = get_nz(s, 0)
    z0 = np.asarray(z0, dtype=float)
    columns = [z0]
    for i in range(n_bins):
        if source_name(i) not in s.tracers:
            raise ValueError(
                f"SACC has no NZ tracer {source_name(i)!r}; cannot write "
                f"a {n_bins}-bin OneCovariance n(z) file"
            )
        z_i, nz_i = get_nz(s, i)
        if not np.array_equal(np.asarray(z_i, dtype=float), z0):
            raise ValueError(
                f"source bin {i} n(z) grid differs from source bin 0; the "
                "OneCovariance combined n(z) file has one shared redshift column"
            )
        columns.append(np.asarray(nz_i, dtype=float))
    return np.column_stack(columns)


def write_nz(s, path, n_bins, *, dir_key="zlens_directory", header=True):
    """Write the OneCovariance combined n(z) input file from a SACC.

    OneCovariance reads the source redshift distribution as a plain
    whitespace-delimited text file whose column 0 is the shared redshift grid
    and whose remaining columns are the per-bin ``n(z)`` (``redshift  n_1(z)
    … n_N(z)``) — no ``z_low``/``z_high`` edges. This writes that file from the
    SACC ``source_i`` NZ tracers and returns the ``[redshift]`` config stanza
    that points OneCovariance at it.

    Parameters
    ----------
    s : sacc.Sacc
        Analysis SACC with the ``source_i`` NZ tracers.
    path : str or pathlib.Path
        Output text-file path (overwritten). Its directory + basename become
        the ``[redshift]`` directory/file config values.
    n_bins : int
        Number of tomographic source bins to write.
    dir_key : str, optional
        Config key for the redshift directory. Default ``"zlens_directory"``
        (upstream canonical). Pass ``"z_directory"`` for the UNIONS template
        driven by ``pseudo_cl.py._modify_onecov_config``.
    header : bool, optional
        If ``True`` (default) prepend a ``# redshift  n_1(z) …`` comment header
        naming the columns; OneCovariance's ``genfromtxt``-style reader ignores
        it. Set ``False`` for a bare numeric file.

    Returns
    -------
    dict
        The ``[redshift]`` config stanza (see :func:`nz_config_stanza`), naming
        the file just written.
    """
    table = nz_table(s, n_bins)
    head = ""
    if header:
        cols = " ".join(f"n_{i + 1}(z)" for i in range(n_bins))
        head = f"redshift {cols}"
    np.savetxt(str(path), table, header=head)
    return nz_config_stanza(
        os.path.dirname(os.path.abspath(str(path))),
        os.path.basename(str(path)),
        dir_key=dir_key,
    )


def nz_config_stanza(
    directory, filename, *, dir_key="zlens_directory", value_loc="mid"
):
    """Build the OneCovariance ``[redshift]`` config stanza for an n(z) file.

    Parameters
    ----------
    directory : str
        Directory holding the n(z) file (OneCovariance ``*_directory`` value).
    filename : str
        n(z) file basename (OneCovariance ``zlens_file`` value).
    dir_key : str, optional
        Directory config key — ``"zlens_directory"`` (upstream) or
        ``"z_directory"`` (UNIONS template). Default ``"zlens_directory"``.
    value_loc : str, optional
        ``value_loc_in_lensbin`` — where in each histogram bin the tabulated
        ``n(z)`` value sits (``mid``/``left``/``right``). Default ``"mid"``,
        matching the bin-centred grids the SACC stores.

    Returns
    -------
    dict
        The ``[redshift]`` key/value pairs: ``{dir_key: directory, "zlens_file":
        filename, "value_loc_in_lensbin": value_loc}``. Assign these under
        ``config["redshift"]`` of a OneCovariance ``configparser`` config.
    """
    if value_loc not in ("mid", "left", "right"):
        raise ValueError(
            f"value_loc_in_lensbin must be 'mid', 'left' or 'right'; got {value_loc!r}"
        )
    return {
        dir_key: directory,
        "zlens_file": filename,
        "value_loc_in_lensbin": value_loc,
    }


def read_nz(path):
    """Read a OneCovariance combined n(z) file back to ``(z, nz_columns)``.

    Inverse of :func:`write_nz` (the numeric round-trip; the config stanza is
    not stored in the file). Comment/header lines are skipped.

    Parameters
    ----------
    path : str or pathlib.Path
        n(z) text file (column 0 = z, columns 1… = per-bin n(z)).

    Returns
    -------
    tuple
        ``(z, nz)`` where ``z`` is the shared redshift grid (shape ``(n_z,)``)
        and ``nz`` is the per-bin distributions (shape ``(n_z, n_bins)``).
    """
    table = np.atleast_2d(np.genfromtxt(str(path)))
    return table[:, 0], table[:, 1:]


def read_onecov_matrix(path):
    """Read a OneCovariance ``style = matrix`` covariance (the workflow's ``.dat``).

    OneCovariance writes the dense matrix with ``np.savetxt`` under a ``#``
    header; for real-space ξ± its rows are type-major (all ξ+, then all ξ−),
    which :func:`sp_validation.cosmo_val.sacc_writers.onecov_xi_covariance`
    reorders to a part's insertion order.

    Parameters
    ----------
    path : str or pathlib.Path
        The matrix file.

    Returns
    -------
    numpy.ndarray
        The square, symmetric covariance matrix.
    """
    cov = np.atleast_2d(np.loadtxt(str(path)))
    if cov.shape[0] != cov.shape[1]:
        raise ValueError(f"{path}: covariance is not square, shape {cov.shape}")
    if not np.allclose(cov, cov.T, rtol=1e-6, atol=0):
        raise ValueError(f"{path}: covariance is not symmetric")
    return cov


def covariance_blocks(cov_list, selectors, *, gaussian=True):
    """Reshape a OneCovariance ``covariance_list`` table into SACC cov blocks.

    OneCovariance emits a flat ``covariance_list_*.dat`` table with one row per
    ``(i, j)`` element pair (row-major, ``k = i·n + j``); the covariance value
    lives in column 10 (Gaussian) or column 9 (Gaussian+non-Gaussian). This
    reshapes the flat table into dense square block(s) — reusing
    :func:`sp_validation.statistics.cov_from_one_covariance` for the per-block
    reshape — and pairs each with its SACC selector, ready for
    :func:`sp_validation.assemble_covariance`.

    Single-statistic case: pass the whole table and one selector; you get one
    ``(selector, dense)`` block. Multi-statistic case (tomography-ready): pass a
    sequence of ``(selector, sub_table)`` pairs — each ``sub_table`` a
    contiguous slice of the flat output for one statistic / bin-pair — and each
    is reshaped and re-paired with its selector in order. The API is thus shaped
    to extend to multi-probe blocking without over-fitting the single-bin case.

    Parameters
    ----------
    cov_list : numpy.ndarray or sequence
        Either the flat OneCovariance table (2-D array, one row per pair) for a
        single block, or — for the multi-block form — a sequence of
        ``(selector, sub_table)`` pairs. In the multi-block form ``selectors``
        must be ``None`` (the selectors travel with the sub-tables).
    selectors : selector or None
        For the single-block form, the SACC selector for the whole table (a
        ``(data_type, tracers[, tags])`` tuple or an index array, as
        :func:`assemble_covariance` accepts). Must be ``None`` for the
        multi-block form.
    gaussian : bool, optional
        Select the Gaussian-only column (``True``, default) or the
        Gaussian+non-Gaussian column (``False``); passed straight through to
        ``cov_from_one_covariance``.

    Returns
    -------
    list
        Ordered ``(selector, dense_cov)`` pairs, directly consumable by
        ``assemble_covariance(s, blocks)``.
    """
    if selectors is None:
        # Multi-block form: cov_list is a sequence of (selector, sub_table).
        return [
            (selector, cov_from_one_covariance(np.asarray(sub), gaussian=gaussian))
            for selector, sub in cov_list
        ]
    # Single-block form: one flat table, one selector.
    return [
        (selectors, cov_from_one_covariance(np.asarray(cov_list), gaussian=gaussian))
    ]
