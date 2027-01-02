"""The 3x2pt pseudo-C_ell of catalogues: lens positions and source shears.

One estimator for the data and for every catalogue mock
(:mod:`sp_validation.mocks.threextwopt`). Each tracer of a
:class:`~sp_validation.cloe.survey.Survey` is a NaMaster catalogue field, so no
pixel window enters: a source bin is an ``NmtFieldCatalog`` of its galaxies'
calibrated shears (spin 2), weighted, its mask the galaxies themselves; a lens
bin is an ``NmtFieldCatalogClustering`` of its positions inside the lens
mask map against that map, weighted, and with ``lenses.region_weights`` in the recipe each
weight divided by its imaging region's density over the bin's mean
(:func:`region_weights`).

Catalogue shears are in the data's convention, TreeCorr's (g1 = e1, g2 = e2) and
that of an image with west along x: e1 > 0 along RA and e2 > 0 along RA = -Dec,
so the shear is tangential around mass at position angle phi, from +RA towards
+Dec, when (e1, e2) = -|gamma| (cos 2phi, -sin 2phi). The HEALPix shear is
``(Q, U) = (-e1, e2)`` (:func:`healpix_shear`). The ``[e1, -e2]`` map of
cosmo_val is minus this, which shear autos cannot see and a lens-shear spectrum
can.

The bandpowers are those of :mod:`sp_validation.cloe.covariance`: the coupled
pseudo-spectrum, E modes, over the normalisation of the two masks, binned
(:attr:`Survey.binning`), less the noise bias on autos. The normalisation is
the mean of the masks' product, from their harmonic coefficients with the
mask shot noise of a source bin's auto removed; the noise bias, which NaMaster
removes from a catalogue field's auto, is ``Nf``: for shears sum (w e)^2 / 4 pi
from the shapes themselves, so it holds the shear variance at the galaxies as
well as the intrinsic scatter, and the window removes the matching mask shot
noise. Close neighbors have aligned shapes (blends, pieces of one galaxy), which
adds white power to E and B; :func:`close_pairs` measures it from the pairs within
``close_pair_arcsec`` and :func:`bands` takes it out. The window of each
spectrum, :func:`windows`, is binning x NaMaster's coupling of its two masks
over their normalisation; it depends on positions, weights and the lens mask
only.

    python -m sp_validation.measure_3x2pt RECIPE --sources S --lenses L \
        --lens-mask M --blind none [--covariance C --ssc X] --out vector.sacc

Catalogues are npz files of arrays: sources ``ra, dec, e1, e2, w, bin, blind``
(bin 0..n_source-1, shears calibrated), lenses ``ra, dec, w, bin``. The lens mask is
a HEALPix coverage map; its resolution sets ``lmax_mask`` for every field.

Every source catalogue carries ``blind``: the name of the blind its signal is
measured under, ``none`` for mocks and public data. Measuring takes that name
(``--blind``) and stops when it is not the catalogue's or the catalogue has
none (:func:`expect_blind`), so real galaxies declared to a blind cannot be
measured without it. :func:`fields` and :func:`measure_real` return raw signal, so
they take only catalogues declared ``none``. :func:`write_vector`, which the command line calls, adds
the blind's shift (:func:`sp_validation.blinding.conceal`) before it writes.
``--nulls`` saves beside it, unblinded, the statistics of the same measurement
that hold no signal (:func:`nulls_harmonic`, :func:`nulls_real`), which
:mod:`sp_validation.null_tests_3x2pt` ranks among mocks.

``--unblind SEALED`` unblinds: the same catalogues under the same ``--blind`` are
measured again and saved without its shift, once that shift is seen to give back
``SEALED``, the vector the blinded analysis used (:func:`expect_sealed`).
"""

import argparse
import warnings
from collections.abc import Mapping
from pathlib import Path

import numpy as np

#: The estimator's choices; a recipe's ``measurement`` block overrides them.
#: ``bin_slop`` is TreeCorr's tolerance for shear and lensing, ``bin_slop_w``
#: for pair counts, ``bin_slop_rg`` for shear around randoms, and ``angle_slop``,
#: ``angle_slop_ng`` and ``angle_slop_rg`` for the shear projection direction in
#: shear-shear, lens-shear and random-shear pairs. ``close_pair_arcsec`` is the
#: separation under which pairs of sources are left out of the harmonic shear
#: spectra; 0 keeps them all. ``integral_constraint`` gives w(theta) back what
#: measuring its mean density on the survey takes out.
MEASUREMENT = dict(
    bin_slop=0.005,
    bin_slop_w=0.0,
    bin_slop_rg=0.01,
    angle_slop=0.01,
    angle_slop_ng=0.02,
    angle_slop_rg=0.03,
    boost=True,
    subtract_mean_shear=True,
    close_pair_arcsec=5.0,
    integral_constraint=True,
)


def settings(survey, **override):
    """:data:`MEASUREMENT` with the recipe's ``measurement`` block and the
    ``override`` values that are not None on top."""
    recipe = survey.recipe.get("measurement", {})
    override = {k: v for k, v in override.items() if v is not None}
    unknown = (set(recipe) | set(override)) - set(MEASUREMENT)
    if unknown:
        raise ValueError(f"unknown measurement settings {sorted(unknown)}")
    return {**MEASUREMENT, **recipe, **override}


def healpix_shear(e1, e2):
    """HEALPix (Q, U) of catalogue shears (e1 along RA, e2 along RA = -Dec)."""
    return -e1, e2


def _spin(field):
    return 2 if field[0] == "l" else 0


def load(path):
    """A catalogue npz as a dict of arrays."""
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def source_bin(survey, sources, i):
    """``ra, dec, w, e1, e2`` of source bin ``i``, each shear component less its
    weighted mean over the bin (the additive bias, which has no cosmological
    signal over a wide survey) unless ``subtract_mean_shear`` is off."""
    rows = sources["bin"] == i
    if not np.any(rows):
        raise ValueError(
            f"source bin {i} is empty (expected 0-based bin indices 0..{survey.n_source - 1})"
        )
    ra, dec, w, e1, e2 = (sources[k][rows] for k in ("ra", "dec", "w", "e1", "e2"))
    for col_name, arr in (("ra", ra), ("dec", dec), ("w", w), ("e1", e1), ("e2", e2)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                f"source bin {i} contains non-finite values in {col_name!r}"
            )
    if settings(survey)["subtract_mean_shear"]:
        w = np.asarray(w, np.float64)
        e1, e2 = (e - np.average(e, weights=w) for e in (e1, e2))
    return ra, dec, w, e1, e2


def inside(lens_mask, ra, dec):
    """Whether each position falls in a covered pixel of the lens mask."""
    import healpy as hp

    if lens_mask is None:
        return np.ones(len(ra), dtype=bool)
    nside = hp.npix2nside(len(lens_mask))
    return lens_mask[hp.ang2pix(nside, ra, dec, lonlat=True)] > 0


def lens_bin(survey, lenses, i, lens_mask, covered=None):
    """``ra, dec, w`` of the lenses of bin ``i`` inside the lens mask, weighted
    by :func:`region_weights` when the recipe asks for them. The harmonic and
    the real-space vector are both measured from this selection."""
    if covered is None:
        covered = inside(lens_mask, lenses["ra"], lenses["dec"])
    rows = (lenses["bin"] == i) & covered
    if not np.any(rows):
        raise ValueError(
            f"lens bin {i} has 0 galaxies inside the lens mask "
            f"(expected 0-based bin indices 0..{survey.n_lens - 1})"
        )
    ra, dec, w = lenses["ra"][rows], lenses["dec"][rows], lenses["w"][rows]
    if survey["lenses"].get("region_weights"):
        if lens_mask is None:
            warnings.warn(
                "lens_bin: region_weights is enabled but lens_mask is None; "
                "skipping region weights",
                UserWarning,
                stacklevel=2,
            )
        else:
            w = w * region_weights(survey, ra, dec, w, lens_mask)
    return ra, dec, w


def expect_blind(sources, blind):
    """Stop unless ``sources`` declares the blind named ``blind``."""
    declared = str(sources["blind"]) if "blind" in sources else None
    if declared != blind:
        raise ValueError(
            f"the source catalogue declares blind {declared!r}, not {blind!r}; its "
            "`blind` entry names the blind it must be measured under"
        )


def raw(sources, blind):
    """``sources``, declared to the blind named ``blind``, relabeled ``none`` so that
    :func:`fields` and :func:`measure_real` take them: only for a function that
    conceals the signal, or takes it out, before it returns."""
    expect_blind(sources, blind)
    return dict(sources, blind="none")


def expect_sealed(s, sealed, blind, tolerance=1e-3):
    """Stop unless ``blind``'s shift takes the measured ``s`` to ``sealed``, every point
    within ``tolerance`` of its error: the catalogues, masks, n(z) and settings are then
    those of the blinded analysis, and the shift is the one it was hidden by."""
    from sp_validation import blinding, sacc_io

    if blind.name == blinding.NONE.name:
        raise ValueError("nothing to unblind: the blind is none")
    sacc_io.expect(sealed, blind)
    again = blinding.conceal(s, blind)
    rows = [[(p.data_type, p.tracers) for p in x.data] for x in (again, sealed)]
    if rows[0] != rows[1]:
        raise ValueError(
            "the vector measured again has other rows than the blinded one"
        )
    error = np.sqrt(np.diag(sealed.covariance.dense))
    off = np.abs(again.mean - sealed.mean) / error
    # a point that is not finite is no match
    if not np.all(off < tolerance):
        raise ValueError(
            f"{np.sum(~(off < tolerance))} of {len(off)} points measured again miss the "
            f"blinded vector by up to {np.max(off):.2g} of their error: not unblinded"
        )


def resolve_lens_masks(survey, lens_mask):
    """Return ``None`` when ``lens_mask`` is a single array, or ``{field: mask}``
    for every lens field of ``survey`` when ``lens_mask`` is a mapping (falling
    back to ``"g"`` if present, else raising ``KeyError``). Coarser masks are
    upgraded to the finest ``nside`` so every field's mask alms match."""
    if not isinstance(lens_mask, Mapping):
        return None
    out = {}
    for f in survey.fields:
        if f[0] != "g":
            continue
        if f in lens_mask:
            out[f] = np.asarray(lens_mask[f], dtype=float)
        elif "g" in lens_mask:
            out[f] = np.asarray(lens_mask["g"], dtype=float)
        else:
            raise KeyError(
                f"lens_mask mapping is missing {f!r} (and has no 'g' fallback)"
            )
    lengths = {len(m) for m in out.values()}
    if len(lengths) > 1:
        import healpy as hp

        nside_hi = hp.npix2nside(max(lengths))
        out = {
            f: hp.ud_grade(m, nside_hi) if len(m) < max(lengths) else m
            for f, m in out.items()
        }
    return out


def fields(survey, sources, lenses, lens_mask):
    """{field: NaMaster catalogue field} of every tracer of ``survey``, from
    sources declared ``none``. ``lens_mask`` may be one HEALPix map shared by
    every lens bin or a ``{field: mask}`` mapping per lens bin."""
    expect_blind(sources, "none")
    import healpy as hp
    import pymaster as nmt

    lmax = survey["lmax"]
    per_bin = resolve_lens_masks(survey, lens_mask)
    if per_bin is None:
        lmax_mask = 3 * hp.npix2nside(len(lens_mask)) - 1
        covered = inside(lens_mask, lenses["ra"], lenses["dec"])
    else:
        lmax_mask = max(3 * hp.npix2nside(len(m)) - 1 for m in per_bin.values())
        covered = None
    out = {}
    for f in survey.fields:
        i = int(f[1:])
        if f[0] == "g":
            mask_f = lens_mask if per_bin is None else per_bin[f]
            ra, dec, w = lens_bin(survey, lenses, i, mask_f, covered)
            out[f] = nmt.NmtFieldCatalogClustering(
                [ra, dec],
                w,
                None,
                None,
                lmax,
                mask=mask_f,
                lonlat=True,
            )
        else:
            out[f] = source_field(survey, sources, i, lmax_mask)
    return out


def source_field(survey, sources, i, lmax_mask):
    """The NaMaster catalogue field of source bin ``i``."""
    import pymaster as nmt

    ra, dec, w, e1, e2 = source_bin(survey, sources, i)
    return nmt.NmtFieldCatalog(
        [ra, dec],
        w,
        healpix_shear(e1, e2),
        survey["lmax"],
        lmax_mask=lmax_mask,
        spin=2,
        lonlat=True,
    )


def region_densities(survey, ra, dec, w, lens_mask):
    """(region of each lens, weighted density of each imaging region over the
    mean): sum w over the lens mask's area in each region of
    :attr:`Survey.lens_regions`. Regions absent from ``lens_mask`` receive
    relative density 1.0."""
    import healpy as hp

    regions = survey.lens_regions
    k, nside = hp.npix2nside(len(regions)), hp.npix2nside(len(lens_mask))
    inside = np.flatnonzero(lens_mask > 0)
    parent = hp.nest2ring(k, hp.ring2nest(nside, inside) // (nside // k) ** 2)
    n = max(int(regions.max()) + 1, 0)
    parent_reg = regions[parent]
    ok_p = parent_reg >= 0
    area = np.bincount(parent_reg[ok_p], lens_mask[inside][ok_p], minlength=n)
    gal = regions[hp.ang2pix(k, ra, dec, lonlat=True)]
    ok_g = gal >= 0
    sw = np.bincount(gal[ok_g], w[ok_g], minlength=n)
    density = np.ones(n, dtype=float)
    total_area = float(area.sum())
    total_w = float(sw.sum())
    if total_area > 0 and total_w > 0:
        mean = total_w / total_area
        present = area > 0
        density[present] = (sw[present] / area[present]) / mean
    return gal, density


def region_weights(survey, ra, dec, w, lens_mask):
    """Per lens, the inverse of its region's weighted density over the mean
    (:func:`region_densities`): weights that take a density step between
    imaging regions out of the lens field, estimated from the lenses
    themselves. Lenses outside any assigned region (``region < 0``) or in an
    empty region receive weight 1.0."""
    gal, density = region_densities(survey, ra, dec, w, lens_mask)
    out = np.ones(len(gal), dtype=float)
    ok = (gal >= 0) & (gal < len(density))
    if np.any(ok):
        d = density[gal[ok]]
        valid = np.isfinite(d) & (d > 0)
        out[ok] = np.where(valid, 1.0 / np.where(valid, d, 1.0), 1.0)
    return out


def integral_constraint(survey, lens_mask, cl, nside=512):
    """What w(theta) of each lens bin loses at every angle because its mean density
    is measured on the survey itself: the variance of that mean,
    ``sum_l (2l + 1) C_l M_l / A^2`` with ``M`` the lens mask's spectrum, ``A`` its
    area and ``cl`` the ``(n_pair, n_ell)`` spectra expected. :func:`region_weights`
    set the mean of each imaging region apart, and the loss is then the mean over
    the regions, by area, of the variance of each."""
    import healpy as hp

    m = np.maximum(hp.ud_grade(np.asarray(lens_mask, float), nside), 0)
    parts = [m]
    if survey["lenses"].get("region_weights"):
        regions = survey.lens_regions
        k = hp.npix2nside(len(regions))
        ra, dec = hp.pix2ang(nside, np.arange(len(m)), lonlat=True)
        r = regions[hp.ang2pix(k, ra, dec, lonlat=True)]
        parts = [m * (r == i) for i in range(int(regions.max()) + 1)]
    # the variance comes from modes as large as a region: l below a few hundred
    lmax = min(2 * nside, np.shape(cl)[1] - 1)
    ell, pix = np.arange(lmax + 1), hp.nside2pixarea(nside)
    rows = [k for k, (a, b) in enumerate(survey.pairs) if a == b and a[0] == "g"]
    lost = np.zeros(len(rows))
    for part in parts:
        if (area := part.sum() * pix) > 0:
            power = hp.anafast(part, lmax=lmax, iter=1)
            lost += np.asarray(cl)[rows, : lmax + 1] @ ((2 * ell + 1) * power) / area
    return lost / (m.sum() * pix)


def _mask_key(survey, field):
    """Fields that share a mask share its couplings: the lens bins all use one."""
    return "g" if field[0] == "g" else field


def norms(survey, nmt_fields):
    """{(a, b): <W_a W_b>} of every pair, from the masks' harmonic coefficients,
    the mask shot noise removed where a field meets itself."""
    import healpy as hp

    alms = {f: x.get_mask_alms() for f, x in nmt_fields.items()}
    out = {}
    for a, b in survey.pairs:
        cl = hp.alm2cl(alms[a], alms[b])
        if a == b:
            cl = cl - nmt_fields[a].Nw
        ell = np.arange(len(cl))
        out[a, b] = float(np.sum((2 * ell + 1) * cl) / (4 * np.pi))
    return out


def _lens_mask_groups(survey, nmt_fields):
    """Map each field to a cache key for :func:`windows`: lens fields with
    identical mask alms share one key so their coupling matrices are computed
    once, while lens bins with distinct masks get separate keys."""
    lens_keys = {}
    seen = []
    for f in survey.fields:
        if f[0] != "g":
            continue
        alm = nmt_fields[f].get_mask_alms()
        for key, ref in seen:
            if alm.shape == ref.shape and np.array_equal(alm, ref):
                lens_keys[f] = key
                break
        else:
            key = f"g#{len(seen)}"
            seen.append((key, alm))
            lens_keys[f] = key
    return lens_keys


def windows(survey, nmt_fields, *, cl_ee=None):
    """``(op, norm, leak)``: op (n_pair, n_band, lmax + 1) the bandpower window
    of each spectrum, norm (n_pair,) its mask normalisation, and leak (n_pair,
    n_band) the BB that the masks make of E over the EE they leave, zero for
    pairs with lenses.

    When ``cl_ee`` is given (a ``(n_pair, >=lmax+1)`` array aligned with
    ``survey.pairs`` or a ``{(a, b): 1d_array}`` mapping), each shear pair uses
    its own E-mode spectrum for the E->B leakage ratio; otherwise falls back to
    ``(ell + 30)^-1.2``.
    """
    import pymaster as nmt

    from sp_validation.pseudo_cl import _eb_leakage_shape

    lmax, B = survey["lmax"], survey.binning
    bins = nmt.NmtBin.from_lmax_linear(lmax, lmax // 4)
    norm = norms(survey, nmt_fields)
    lens_keys = _lens_mask_groups(survey, nmt_fields)
    done = {}
    op, leak = [], []
    cl_by_pair = (
        dict(cl_ee)
        if isinstance(cl_ee, dict)
        else (
            {p: cl_ee[k] for k, p in enumerate(survey.pairs)}
            if cl_ee is not None
            else {}
        )
    )
    for a, b in survey.pairs:
        key = (lens_keys.get(a, a), lens_keys.get(b, b), a == b)
        if key not in done:
            w = nmt.NmtWorkspace.from_fields(nmt_fields[a], nmt_fields[b], bins)
            m = w.get_coupling_matrix()
            n = m.shape[0] // (lmax + 1)
            kept = B @ m[0::n, 0::n]
            leaked_mat = B @ m[3::n, 0::n] if a[0] == b[0] == "l" else None
            done[key] = kept, leaked_mat
        kept, leaked_mat = done[key]
        op.append(kept / norm[a, b])
        if leaked_mat is None:
            leak.append(np.zeros(len(B), dtype=np.float64))
        else:
            shape = _eb_leakage_shape(lmax, cl_by_pair.get((a, b)))
            leak.append((leaked_mat @ shape) / (kept @ shape))
    return np.array(op), np.array([norm[p] for p in survey.pairs]), np.array(leak)


def close_pairs(survey, sources):
    """{(a, b): coupled power} that pairs of sources closer than
    ``close_pair_arcsec`` give the E and the B spectrum of every source pair.

    A pair so close adds ``w w e.e / 4 pi`` to an auto at every multipole, as each
    galaxy with itself adds ``w^2 e^2 / 8 pi``, the noise bias. In DES Y6 the excess
    over lensing is 0.19 to 0.26% of the noise bias in the autos within 5 arcsec and
    grows by at most 0.07% beyond; the lensing signal taken out with it is 0.02% or
    less, so the theory needs no matching term."""
    from sp_validation.pseudo_cl import close_pair_white_noise

    radius = settings(survey)["close_pair_arcsec"]
    if not radius:
        return {}
    fields = [f for f in survey.fields if f[0] == "l"]
    bins = [source_bin(survey, sources, int(f[1:])) for f in fields]
    power = close_pair_white_noise(bins, radius_arcsec=radius)
    index = {f: k for k, f in enumerate(fields)}
    return {
        (a, b): float(power[index[a], index[b]])
        for a, b in survey.pairs
        if a in index and b in index
    }


def bands(survey, nmt_fields, norm, close=None):
    """(n_pair, n_band) coupled bandpowers of the fields, less the noise bias and
    the power ``close`` of close pairs (:func:`close_pairs`)."""
    import pymaster as nmt

    close = close or {}
    B = survey.binning
    out = []
    for (a, b), n in zip(survey.pairs, norm):
        # NaMaster removes the noise bias Nf of a catalogue field's auto
        cl = nmt.compute_coupled_cell(nmt_fields[a], nmt_fields[b])[0]
        out.append(B @ (cl - close.get((a, b), 0)) / n)
    return np.array(out)


def nulls_harmonic(survey, nmt_fields, norm, leak, close=None):
    """The spectra in which lensing has no signal: ``BB`` and ``EB`` of every
    source pair (with ``BE`` where the bins differ) and ``gB``, lens density
    with source B modes. Each is (n_row, n_band), coupled and normalised as
    :func:`bands`. ``BB`` is less ``leak`` (:func:`windows`) times the measured
    EE, which takes out what the masks leak from E and with it the amplitude of
    the signal, so that it can be read while the vector is blinded. ``close``
    (:func:`close_pairs`) is taken out of EE and BB."""
    import pymaster as nmt

    close = close or {}
    B, out = survey.binning, {}
    for (a, b), n, r in zip(survey.pairs, norm, leak):
        if b[0] != "l":
            continue
        cl = nmt.compute_coupled_cell(nmt_fields[a], nmt_fields[b]) @ B.T / n
        if a[0] == "g":
            out.setdefault("gB", []).append(cl[1])
        else:
            cl[[0, 3]] -= close.get((a, b), 0) * B.sum(1) / n
            out.setdefault("EB", []).append(cl[1])
            if a != b:
                out["EB"].append(cl[2])
            out.setdefault("BB", []).append(cl[3] - r * cl[0])
    return {k: np.array(v) for k, v in out.items()}


#: What :func:`measure_real` returns that holds no signal, by null-test name, and
#: the boost, which is no null but is read beside them.
REAL_NULLS = dict(
    xi_imaginary="xi_im",
    cross_shear="gammax",
    shear_around_randoms="gammat_random",
    cross_shear_around_randoms="gammax_random",
    boost="boost",
)


def nulls_real(measured):
    """The :data:`REAL_NULLS` of :func:`measure_real`'s output."""
    return {k: measured[v] for k, v in REAL_NULLS.items()}


def _column(table, field, x):
    """The column of lens bin ``field`` in the text ``table``, interpolated at ``x``."""
    t = np.loadtxt(table)
    return np.interp(x, t[:, 0], t[:, 1 + int(field[1:])])


def write_vector(
    survey,
    sources,
    lenses,
    lens_mask,
    out,
    *,
    blind,
    space="harmonic",
    covariance=None,
    ssc=None,
    origin="",
    nulls=None,
    unblind=None,
    null_cut="first",
    spectra=None,
    **real,
):
    """Measure the catalogues in ``space`` and save the vector at ``out``,
    concealed under ``blind`` (a :class:`sp_validation.blinding.Blind`), with
    the covariance (npz ``gauss``, plus every term in ``ssc``) when given. ``real``
    goes to :func:`measure_real`. The recipe's ``lenses.w_correction`` and
    ``lenses.cl_correction`` are added to the clustering autos before the vector is
    concealed; so is :func:`integral_constraint`, to w(theta), when the expected
    ``spectra`` (npz ``cl``) are given. ``nulls`` is where the statistics without signal go, if anywhere:
    :func:`nulls_harmonic`, or :func:`nulls_real` and, where there is a covariance
    to cut with, the ratios of gamma_t between source bins on the scales the
    recipe's cut ``null_cut`` discards
    (:func:`sp_validation.null_tests_3x2pt.shear_ratios`). Those are taken before
    the blind, which would move them: they hold distances, not S8.
    Returns the SACC as written: the measured signal of a
    blinded catalogue stays inside this function, unless ``unblind``, the vector this
    concealed before, is given: then the vector is saved without the shift, if
    :func:`expect_sealed` passes."""
    from sp_validation import blinding, sacc_io
    from sp_validation.cloe.covariance import total

    sources = raw(sources, blind.name)
    cov = None
    if covariance:
        if not ssc and survey.terms:
            warnings.warn(
                f"write_vector: --ssc not given; covariance is Gaussian only "
                f"(omitting {list(survey.terms)})",
                UserWarning,
                stacklevel=2,
            )
        cov = total(covariance, ssc)
    meta = dict(origin=origin, estimator="sp_validation.measure_3x2pt")
    lens = survey["lenses"]
    if space == "real":
        m = measure_real(survey, sources, lenses, lens_mask=lens_mask, **real)
        if settings(survey)["integral_constraint"]:
            if spectra:
                lost = integral_constraint(survey, lens_mask, load(spectra)["cl"])
                for k, (_, stat, a, _) in enumerate(survey.real_blocks):
                    if stat == "w":
                        m["values"][k] += lost[int(a[1:])]
            else:
                warnings.warn(
                    "write_vector: integral_constraint is enabled but --spectra "
                    "was not given; skipping integral constraint",
                    UserWarning,
                    stacklevel=2,
                )
        if "w_correction" in lens:
            for k, (_, stat, a, _) in enumerate(survey.real_blocks):
                if stat == "w":
                    m["values"][k] += _column(lens["w_correction"], a, m["theta_nom"])
        s = survey.sacc_real(
            m["values"],
            m["theta"],
            cov=cov,
            metadata=dict(meta, space="real"),
            theta_nom=m["theta_nom"],
            npairs=m["npairs"],
            weight=m["weight"],
            var_noise=m["var_noise"],
        )
        empty = nulls_real(m)
        if nulls and cov is not None:
            from sp_validation.null_tests_3x2pt import ratio_rows, shear_ratios

            if rows := ratio_rows(survey, s, null_cut):
                empty["shear_ratios"] = shear_ratios(s, rows)
    else:
        f = fields(survey, sources, lenses, lens_mask)
        cl_ee = load(spectra)["cl"] if spectra else None
        op, norm, leak = windows(survey, f, cl_ee=cl_ee)
        close = close_pairs(survey, sources)
        x = bands(survey, f, norm, close)
        if "cl_correction" in lens:
            ell = np.arange(survey["lmax"] + 1)
            for k, (a, b) in enumerate(survey.pairs):
                if a == b and a[0] == "g":
                    x[k] += op[k] @ _column(lens["cl_correction"], a, ell)
        s = survey.sacc(x, op, cov, dict(meta, bandpowers="coupled"))
        empty = nulls_harmonic(survey, f, norm, leak, close) if nulls else {}
    if unblind is not None:
        expect_sealed(s, sacc_io.load(unblind), blind)
        s.metadata["unblinded_from"] = blind.name
        blind = blinding.NONE
    if nulls:
        np.savez(nulls, **empty)
    return sacc_io.save(s, out, blind=blind)


# ---- real-space 3x2pt (TreeCorr) ------------------------------------------ #
def _binning(survey, num_threads, **slop):
    edges = survey.theta_edges
    kw = dict(
        min_sep=float(edges[0]),
        max_sep=float(edges[-1]),
        nbins=len(edges) - 1,
        sep_units="arcmin",
        **slop,
    )
    return kw if num_threads is None else dict(kw, num_threads=int(num_threads))


def _positions(ra, dec, w=None, **kw):
    import treecorr

    return treecorr.Catalog(ra=ra, dec=dec, w=w, ra_units="deg", dec_units="deg", **kw)


def prepare_real_randoms(
    survey,
    randoms,
    *,
    lens_mask=None,
    lens_bins=None,
    bin_slop=None,
    num_threads=None,
    max_randoms=None,
    count=True,
    patches=None,
):
    """``(catalogues, RR)``: a TreeCorr random catalogue and its pair counts per
    lens bin, reused across mock seeds. Randoms with a ``bin`` column are each
    bin's own; without one every bin shares one catalogue and one ``RR``.
    ``lens_bins`` limits the work to those bins, and without ``count`` the
    pairs, which only w(theta) needs, are left out. ``patches`` are the
    TreeCorr centers of a jackknife's.

    ``bin_slop`` defaults to the recipe's ``bin_slop_w``: Landy-Szalay
    ``(DD - 2DR + RR) / RR`` cancels O(1) pair counts to leave O(1e-3)
    clustering, so a tolerance large enough to bin D and R pairs differently
    biases it."""
    import treecorr

    slop = settings(survey, bin_slop_w=bin_slop)["bin_slop_w"]
    keep = inside(lens_mask, randoms["ra"], randoms["dec"])

    def one(rows):
        if max_randoms is not None and len(rows) > int(max_randoms):
            rows = rows[np.linspace(0, len(rows) - 1, int(max_randoms), dtype=int)]
        w = randoms["w"][rows] if "w" in randoms else None
        cat = _positions(
            randoms["ra"][rows], randoms["dec"][rows], w, patch_centers=patches
        )
        if not count:
            return cat, None
        rr = treecorr.NNCorrelation(**_binning(survey, num_threads, bin_slop=slop))
        rr.process(cat)
        return cat, rr

    bins = range(survey.n_lens) if lens_bins is None else lens_bins
    if "bin" in randoms:
        made = {i: one(np.flatnonzero(keep & (randoms["bin"] == i))) for i in bins}
    else:
        made = dict.fromkeys(bins, one(np.flatnonzero(keep)))
    return {i: c for i, (c, _) in made.items()}, {i: r for i, (_, r) in made.items()}


def _real_slops(
    survey, *, bin_slop_gg=None, bin_slop_ng=None, bin_slop_nn=None, bin_slop_rg=None
):
    """Resolved TreeCorr tolerances ``(cfg, gg, ng, rg, nn)`` for :func:`measure_real`.

    ``NG`` and ``RG`` use their relaxed defaults unless the recipe or caller
    sets them explicitly, and never run tighter than ``bin_slop`` / ``angle_slop``
    when a recipe asks for a coarser tolerance (e.g. null-test skies).
    """
    cfg = settings(
        survey, bin_slop=bin_slop_gg, bin_slop_w=bin_slop_nn, bin_slop_rg=bin_slop_rg
    )
    recipe_m = survey.recipe.get("measurement", {})
    slop_gg = float(cfg["bin_slop"])
    angle_gg = float(cfg["angle_slop"])
    slop_ng = slop_gg if bin_slop_ng is None else float(bin_slop_ng)
    angle_ng = (
        float(cfg["angle_slop_ng"])
        if "angle_slop_ng" in recipe_m
        else max(angle_gg, float(cfg["angle_slop_ng"]))
    )
    slop_rg = (
        float(cfg["bin_slop_rg"])
        if (
            bin_slop_rg is not None
            or (
                "bin_slop_rg" in recipe_m
                and bin_slop_gg is None
                and bin_slop_ng is None
            )
        )
        else max(slop_ng, float(cfg["bin_slop_rg"]))
    )
    angle_rg = (
        float(cfg["angle_slop_rg"])
        if "angle_slop_rg" in recipe_m
        else max(angle_ng, float(cfg["angle_slop_rg"]))
    )
    return (
        cfg,
        dict(bin_slop=slop_gg, angle_slop=angle_gg),
        dict(bin_slop=slop_ng, angle_slop=angle_ng),
        dict(bin_slop=slop_rg, angle_slop=angle_rg),
        dict(bin_slop=float(cfg["bin_slop_w"])),
    )


def measure_real(
    survey,
    sources,
    lenses,
    randoms=None,
    lens_mask=None,
    *,
    bin_slop_gg=None,
    bin_slop_ng=None,
    bin_slop_nn=None,
    bin_slop_rg=None,
    num_threads=None,
    rand_cat=None,
    rr_cache=None,
    max_randoms=None,
    blocks=None,
    jackknife=0,
):
    """Real-space 3x2pt (``xi_+, xi_-, gamma_t, w(theta)``) of catalogues with
    TreeCorr, in :attr:`Survey.real_blocks` order, from sources declared
    ``none``. The choices are the recipe's :func:`settings`; the ``bin_slop``
    arguments override its tolerances.

    Shears follow TreeCorr's sign (``g1 = e1, g2 = e2`` gives positive
    tangential shear around overdensities). Sources and lenses are those of the
    harmonic fields (:func:`source_bin`, :func:`lens_bin`), and the randoms are
    cut to the same lens mask.

    ``gamma_t`` is ``B gamma_t(lenses) - gamma_t(randoms)``, with the boost
    ``B``, the weighted source pairs around lenses over those around randoms,
    each per unit lens weight. Sources physically tied to a lens carry none of
    its shear and dilute the mean around it by ``1/B``; the product is the shear
    summed over lens-source pairs over the number of random-source pairs. The
    pseudo-spectrum, which divides by the lens mask and not by pairs, is
    undiluted as it stands. ``boost: false`` leaves ``B`` out.

    ``jackknife`` divides the sky into that many patches and adds ``jackknife``,
    the covariance of the measured rows, in their order, from leaving out each in
    turn. It knows nothing of theory, masks or noise models, which makes it the
    check on them; modes larger than a patch are missing from it. Pairs across
    two patches are weighted to count once (Mohammad & Percival 2022): dropped
    with each, they inflate the variance by up to 1.6 where the angle nears a
    patch's size.

    ``blocks`` measures only those rows of :attr:`Survey.real_blocks`; the
    others are NaN.

    Returns a dict of ``values``, ``theta`` (TreeCorr ``meanr``), ``npairs``,
    ``weight``, ``var_noise`` (each ``(n_block, n_theta)``), ``theta_nom``,
    ``xi_im`` (the imaginary parts of ``xi_+`` and ``xi_-``, in the rows of those), and
    per lens-source pair, in the order of the ``gamma_t`` blocks, ``gammax``
    (the cross shear, treated as ``gamma_t``), ``boost``, and ``gammat_random``
    and ``gammax_random``, the shears around randoms.
    """
    import treecorr

    expect_blind(sources, "none")
    cfg, gg_slop, ng_slop, rg_slop, nn_slop = _real_slops(
        survey,
        bin_slop_gg=bin_slop_gg,
        bin_slop_ng=bin_slop_ng,
        bin_slop_nn=bin_slop_nn,
        bin_slop_rg=bin_slop_rg,
    )
    kw_gg = _binning(survey, num_threads, **gg_slop)
    kw_ng = _binning(survey, num_threads, **ng_slop)
    kw_rg = _binning(survey, num_threads, **rg_slop)
    kw_nn = _binning(survey, num_threads, **nn_slop)

    todo = list(survey.real_blocks)
    chosen = range(len(todo)) if blocks is None else sorted(blocks)
    stat = {k: [r for r in chosen if todo[r][1] == k] for k in ("xip", "gammat", "w")}
    # xi_- comes with xi_+, the row before it
    stat["xip"] = sorted(
        {r - (todo[r][1] == "xim") for r in chosen if todo[r][1][:2] == "xi"}
    )
    index = {r: (int(todo[r][2][1:]), int(todo[r][3][1:])) for r in range(len(todo))}

    patches = None
    if jackknife:
        one = sources if len(sources["ra"]) else lenses
        thin = np.linspace(
            0, len(one["ra"]) - 1, min(len(one["ra"]), 200_000), dtype=int
        )
        patches = _positions(
            one["ra"][thin], one["dec"][thin], npatch=int(jackknife),
            rng=np.random.default_rng(0),
        ).patch_centers  # fmt: skip
        rand_cat = rr_cache = None

    used_lenses = sorted({index[r][0] for r in stat["gammat"] + stat["w"]})
    own_rand = False
    if used_lenses and (rand_cat is None or rr_cache is None):
        if randoms is None:
            raise ValueError("measure_real requires randoms or (rand_cat, rr_cache)")
        own_rand = True
        rand_cat, rr_cache = prepare_real_randoms(
            survey,
            randoms,
            lens_mask=lens_mask,
            lens_bins=used_lenses,
            bin_slop=bin_slop_nn,
            num_threads=num_threads,
            max_randoms=max_randoms,
            count=bool(stat["w"]),
            patches=patches,
        )

    src = {}
    for i in sorted(
        {i for r in stat["xip"] for i in index[r]}
        | {index[r][1] for r in stat["gammat"]}
    ):
        ra, dec, w, g1, g2 = source_bin(survey, sources, i)
        src[i] = treecorr.Catalog(
            ra=ra, dec=dec, g1=g1, g2=g2, w=w, ra_units="deg", dec_units="deg",
            patch_centers=patches,
        )  # fmt: skip
    covered = inside(lens_mask, lenses["ra"], lenses["dec"]) if used_lenses else None
    lens = {
        i: _positions(
            *lens_bin(survey, lenses, i, lens_mask, covered), patch_centers=patches
        )
        for i in used_lenses
    }

    rnom = survey.theta_nom
    rows = ("values", "theta", "npairs", "weight", "var_noise")
    pairs = ("gammax", "boost", "gammat_random", "gammax_random")
    out = {k: np.full((len(todo), len(rnom)), np.nan) for k in rows}
    out.update(
        {
            k: np.full((survey.n_lens * survey.n_source, len(rnom)), np.nan)
            for k in pairs
        }
    )
    n_shear = survey.n_source * (survey.n_source + 1)
    out["xi_im"] = np.full((n_shear, len(rnom)), np.nan)
    out["theta_nom"] = rnom

    # Stage-scoped tree caching: keep TreeCorr Fields hot within each probe stage
    # instead of rebuilding on every pair, then clear caches between stages to bound RAM.
    if used_lenses and not own_rand and not jackknife and stat["w"] and stat["gammat"]:
        for c in {id(c): c for c in rand_cat.values()}.values():
            c.resize_cache(2)

    def put(r, corr, value, variance):
        out["values"][r] = value
        out["theta"][r] = np.where(corr.npairs > 0, corr.meanr, rnom)
        out["npairs"][r] = corr.npairs
        out["weight"][r] = corr.weight
        out["var_noise"][r] = variance

    # 1. w(theta) first while rand_cat's kw_nn NField from RR is already hot.
    w_held = []
    for r in stat["w"]:
        i = index[r][0]
        dd, dr = (treecorr.NNCorrelation(**kw_nn) for _ in range(2))
        dd.process(lens[i], low_mem=False)
        dr.process(lens[i], rand_cat[i], low_mem=False)
        put(r, dd, *dd.calculateXi(rr=rr_cache[i], dr=dr))
        if jackknife:
            w_held.append(([dd], lambda dd: dd.xi))
        else:
            lens[i].clear_cache()
    if own_rand and not jackknife and stat["w"] and stat["gammat"]:
        for c in {id(c): c for c in rand_cat.values()}.values():
            c.clear_cache()

    # 2. Shear-shear: each source GField is built once and stays hot for NG.
    gg_held = []
    for r in stat["xip"]:
        i, j = index[r]
        gg = treecorr.GGCorrelation(**kw_gg)
        gg.process(src[i], None if i == j else src[j], low_mem=False)
        put(r, gg, gg.xip, gg.varxip)
        put(r + 1, gg, gg.xim, gg.varxim)
        out["xi_im"][r], out["xi_im"][r + 1] = gg.xip_im, gg.xim_im
        if jackknife:
            gg_held.append(([gg], lambda gg: np.r_[gg.xip, gg.xim]))

    # 3. Lens-source NG (reusing source GFields from GG when tolerances share b1),
    # then random-source RG grouped by random catalogue so its NField is built once.
    ng_map = {}
    for r in stat["gammat"]:
        i, j = index[r]
        ng = treecorr.NGCorrelation(**kw_ng)
        ng.process(lens[i], src[j], low_mem=False)
        ng_map[r] = ng
    if not jackknife:
        for c in lens.values():
            c.clear_cache()
        if stat["gammat"] and rg_slop != ng_slop:
            for c in src.values():
                c.clear_cache()

    around = {}  # shear around each random catalogue, shared by lens bins that share it
    rg_order = []
    for r in stat["gammat"]:
        i, j = index[r]
        key = id(rand_cat[i]), j
        if key not in around:
            around[key] = None
            rg_order.append((id(rand_cat[i]), rand_cat[i], j))
    unique_rands = list(dict.fromkeys(k for k, _, _ in rg_order))
    for rcid in unique_rands:
        rcat_cur = None
        for k, rcat, j in rg_order:
            if k != rcid:
                continue
            rcat_cur = rcat
            rg = treecorr.NGCorrelation(**kw_rg)
            rg.process(rcat, src[j], low_mem=False, corr_only=not jackknife)
            around[(k, j)] = rg
            if not jackknife and len(unique_rands) == 1:
                src[j].clear_cache()
        if own_rand and not jackknife and rcat_cur is not None:
            rcat_cur.clear_cache()

    gt_held = []
    for r in stat["gammat"]:
        i, j = index[r]
        ng = ng_map[r]
        rg = around[id(rand_cat[i]), j]

        def boosted(ng, rg, per_lens=rand_cat[i].sumw / lens[i].sumw):
            return np.divide(
                ng.weight * per_lens,
                rg.weight,
                out=np.ones(len(rnom)),
                where=rg.weight > 0,
            )

        def lensing(ng, rg, boosted=boosted):
            return (boosted(ng, rg) if cfg["boost"] else 1.0) * ng.xi - rg.xi

        boost = boosted(ng, rg)
        b = boost if cfg["boost"] else 1.0
        if jackknife:
            gt_held.append(([ng, rg], lensing))
        # TreeCorr's varxi knows the sources' weights but takes each lens for one
        lens_noise, random_noise = (
            np.sum(c.w**2) / c.sumw for c in (lens[i], rand_cat[i])
        )
        noise = b**2 * lens_noise * ng.varxi + random_noise * rg.varxi
        put(r, ng, lensing(ng, rg), noise)
        p = i * survey.n_source + j
        out["gammax"][p] = b * ng.xi_im - rg.xi_im
        out["boost"][p] = boost
        out["gammat_random"][p], out["gammax_random"][p] = rg.xi, rg.xi_im

    if not jackknife:
        for c in src.values():
            c.clear_cache()
        for c in lens.values():
            c.clear_cache()
        if own_rand and used_lenses:
            for c in {id(c): c for c in rand_cat.values()}.values():
                c.clear_cache()

    if jackknife:
        held = gg_held + gt_held + w_held

        def vector(corrs):
            corrs = iter(corrs)
            return np.concatenate([f(*(next(corrs) for _ in c)) for c, f in held])

        out["jackknife"] = treecorr.estimate_multi_cov(
            sum((c for c, _ in held), []),
            "jackknife",
            func=vector,
            cross_patch_weight="match",
        )
    return out


def main(argv=None):
    import healpy as hp

    from sp_validation import blinding, fetch
    from sp_validation.cloe.survey import Survey

    ap = argparse.ArgumentParser(prog="python -m sp_validation.measure_3x2pt")
    ap.add_argument("recipe")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--space", choices=("harmonic", "real"), default="harmonic")
    for name in ("nz", "survey", "sources", "lenses", "lens_mask", "randoms"):
        ap.add_argument(
            f"--{name.replace('_', '-')}",
            dest=name,
            required=name in ("sources", "lenses", "lens_mask"),
        )
    ap.add_argument("--model", help="a variation in the recipe's `models`")
    ap.add_argument("--nulls", help="where the statistics without signal go")
    ap.add_argument("--null-cut", default="first", help="the shear ratios' cut")
    ap.add_argument("--covariance", help="the forecast's covariance npz")
    ap.add_argument("--ssc", help="the super-sample covariance npz")
    ap.add_argument("--spectra", help="those expected, for w's integral constraint")
    ap.add_argument("--bin-slop", type=float, help="over the recipe's, xi and gamma_t")
    ap.add_argument("--bin-slop-nn", type=float, help="over the recipe's, w(theta)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--max-randoms", type=int, default=None)
    ap.add_argument("--origin", default="catalogues")
    ap.add_argument(
        "--blind",
        required=True,
        help="none, a blind's name in the registry, a record's path or its fetch "
        "manifest",
    )
    ap.add_argument(
        "--unblind",
        metavar="SEALED",
        help="save the vector without the blind's shift, if the shift gives SEALED back",
    )
    a = ap.parse_args(argv)
    survey = Survey.load(a.recipe, a.model, nz=a.nz, survey=a.survey)
    lens_mask = hp.read_map(a.lens_mask, dtype=np.float64)
    real = {}
    if a.space == "real":
        if not a.randoms:
            raise SystemExit("--randoms is required for --space real")
        real = dict(
            randoms=load(a.randoms),
            bin_slop_gg=a.bin_slop,
            bin_slop_ng=a.bin_slop,
            bin_slop_rg=a.bin_slop,
            bin_slop_nn=a.bin_slop_nn,
            num_threads=a.threads,
            max_randoms=a.max_randoms,
        )
    write_vector(
        survey,
        load(a.sources),
        load(a.lenses),
        lens_mask,
        a.out,
        blind=blinding.named(fetch.product(a.blind)),
        space=a.space,
        covariance=a.covariance,
        ssc=a.ssc,
        origin=a.origin,
        nulls=a.nulls,
        unblind=a.unblind,
        null_cut=a.null_cut,
        spectra=a.spectra,
        **real,
    )


if __name__ == "__main__":
    main()
