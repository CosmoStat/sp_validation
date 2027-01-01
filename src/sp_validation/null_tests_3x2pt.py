"""Null tests of a 3x2pt measurement, with p-values from drawn skies.

    python -m sp_validation.null_tests_3x2pt catalogue RECIPE --sources S --lenses L \\
        --lens-mask M [--stars STARS] [--maps NAME=MAP ...] \\
        [--properties P] [--blind B] --out nulls.npz
    python -m sp_validation.null_tests_3x2pt jackknife RECIPE --sources S --lenses L \\
        --lens-mask M --randoms R [--patches 100] [--blind B] --out jackknife.npz
    python -m sp_validation.null_tests_3x2pt score --skies DIR ... \\
        [--reference DIR ...] --out nulls.json

A null test here is an array that should hold nothing but noise and the known
effects of masks, one row per tracer or pair. ``score`` never compares it with
zero or with a formula: a sky is ranked among mocks of the same geometry,
measured by the same code, so mask leakage, correlated points and few-mode bands
are in the reference already.

The tests, by where they are measured:

- with the data vector (:func:`sp_validation.measure_3x2pt.write_vector`,
  ``--nulls``): BB, less what the masks leak from E, EB and density-B spectra;
  the cross shear around lenses; both shears around randoms; the imaginary parts
  of xi; and the ratios of gamma_t between source bins behind one lens bin
  (:func:`shear_ratios`), on the scales the cut discards. The ratio is set by
  distances, not by the lens's mass, so its reference is the mocks' ratio at
  their n(z), not zero; a failure points to the n(z), the shear bias or
  alignments;
- ``catalogue``, from the catalogues and what is known of the images: the density
  of each lens bin (:func:`density_against_map`) and the mean shear of each
  source bin (:func:`shear_against_map`) in ten equal parts of the sky ordered
  by a survey property; and with a star catalogue (:func:`star_tests`) the shear
  around stars, the shears correlated with the PSF and with the star-minus-PSF
  residual, and both of those around lenses; and with a table of the sources'
  properties (:func:`split_tests`) the lensing and the shear correlations of the
  half with the lower value less those of the other. Splits by signal to noise,
  magnitude and size are measured but not ranked (:data:`DIAGNOSTICS`).

What is saved holds no amplitude of the signal, so it can be read while the
vector is blinded.

``jackknife`` saves the covariance of the real-space vector from the catalogues
alone (:func:`sp_validation.measure_3x2pt.measure_real`), to hold against the
modelled one; the vector itself is not saved.

A star catalogue is an npz of ``ra, dec, e1, e2, de1, de2`` and optionally
``w``: the PSF model's ellipticity at each star and the star's less the
model's, in the shears' convention. A survey property is a HEALPix map (RING),
UNSEEN or NaN where unknown. A table of properties is an npz of columns in the
sources' row order, so it serves the mocks sheared on the same galaxies too: one
per split, ``cell`` (each source's color cell, by which the halves are matched
in redshift) and, where the halves respond differently to shear,
``<property>_calibration``, the factor their shears take in that split: their
bin's response over their matched half's (:func:`halves_response`). A mock's
galaxies respond with 1, so its catalogue names the shear it was given, ``g1, g2``,
and the factor takes only the rest, the shape noise.

A run's directory holds ``<sky>/{harmonic,real,catalogue}/nulls.npz``; ``score``
reads those that every sky has.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from sp_validation import blinding
from sp_validation import measure_3x2pt as m3
from sp_validation.cloe.survey import Survey

#: Tests whose names start so are read beside the null tests, but not expected to
#: vanish. In a color cell the brighter half shows more lensing: a galaxy stretched
#: along its own axis by the shear loses light from the aperture its tile magnitudes
#: come from, slides to a fainter cell and is bright there, while the halves' response
#: keeps every galaxy in its cell. Coarser groups leave the brighter half at lower
#: redshift. Halves in size differ by intrinsic alignment, which small galaxies of one
#: color show more of than large ones, and the mocks give all alike.
DIAGNOSTICS = ("boost", "split_by_snr_", "split_by_r_mag_", "split_by_size_ratio_")
#: Source splits withheld while blinded because they lack a full cell-fading
#: calibration and would otherwise retain ~10% of the unblinded lensing signal.
UNBLINDED_SPLITS = ("snr", "r_mag")
#: Fewest reference skies a p-value is quoted from.
MIN_SKIES = 10
#: Annuli (arcmin) in which the halves of a split are compared.
SPLIT_ANNULI = ((8, 20), (20, 50), (50, 120))


# ---- tests on the catalogues ------------------------------------------------- #
def _values(prop, ra, dec):
    import healpy as hp

    v = prop[hp.ang2pix(hp.npix2nside(len(prop)), ra, dec, lonlat=True)]
    return np.where(v == hp.UNSEEN, np.nan, v)


def _parts(v, weight, n):
    """The ``n - 1`` values that divide ``v`` into parts of equal ``weight``."""
    ok = np.isfinite(v)
    order = np.argsort(v[ok])
    cdf = np.cumsum(weight[ok][order])
    at = np.searchsorted(cdf, cdf[-1] * np.arange(1, n) / n)
    return v[ok][order][at]


def density_against_map(survey, lenses, lens_mask, prop, n=10):
    """(n_lens, n) weighted density of each lens bin, over its mean, in ``n``
    equal areas of the lens mask ordered by the map ``prop``."""
    import healpy as hp

    # areas on the finer of the two grids, so every pixel of the map counts
    nside = hp.npix2nside(max(len(lens_mask), len(prop)))
    area = hp.ud_grade(lens_mask, nside)
    pix = np.flatnonzero(area > 0)
    area = area[pix]
    v = _values(prop, *hp.pix2ang(nside, pix, lonlat=True))
    edges = _parts(v, area, n)
    ok = np.isfinite(v)
    area = np.bincount(np.searchsorted(edges, v[ok]), area[ok], minlength=n)
    out = []
    for i in range(survey.n_lens):
        ra, dec, w = m3.lens_bin(survey, lenses, i, lens_mask)
        x = _values(prop, ra, dec)
        ok = np.isfinite(x)
        count = np.bincount(np.searchsorted(edges, x[ok]), w[ok], minlength=n)
        out.append(count / area * area.sum() / count.sum())
    return np.array(out)


def shear_against_map(survey, sources, prop, n=10):
    """(2 n_source, n) weighted mean e1 and e2 of each source bin in ``n`` parts
    of equal weight ordered by the map ``prop``."""
    out = []
    for i in range(survey.n_source):
        ra, dec, w, e1, e2 = m3.source_bin(survey, sources, i)
        x = _values(prop, ra, dec)
        ok = np.isfinite(x)
        part = np.searchsorted(_parts(x, w, n), x[ok])
        norm = np.bincount(part, w[ok], minlength=n)
        out += [np.bincount(part, w[ok] * e[ok], minlength=n) / norm for e in (e1, e2)]
    return np.array(out)


def star_tests(survey, sources, lenses, lens_mask, stars, num_threads=None):
    """The correlations of stars with sources and with lenses, each
    ``(n_row, n_theta)``. The shear around stars counts each star once: weights
    that match the stars to the galaxies' sky follow the galaxies' density, whose
    lensing would appear in it."""
    import treecorr

    cfg = m3.settings(survey)
    kw = m3._binning(
        survey, num_threads, bin_slop=cfg["bin_slop"], angle_slop=cfg["angle_slop"]
    )
    unit = dict(ra_units="deg", dec_units="deg")
    at = dict(ra=stars["ra"], dec=stars["dec"], **unit)
    position = treecorr.Catalog(**at)
    at["w"] = stars.get("w")
    shape = {
        "psf": treecorr.Catalog(g1=stars["e1"], g2=stars["e2"], **at),
        "psf_residual": treecorr.Catalog(g1=stars["de1"], g2=stars["de2"], **at),
    }
    out = {}

    def add(name, *rows):
        out.setdefault(name, []).extend(rows)

    for i in range(survey.n_source):
        ra, dec, w, g1, g2 = m3.source_bin(survey, sources, i)
        src = treecorr.Catalog(ra=ra, dec=dec, w=w, g1=g1, g2=g2, **unit)
        ng = treecorr.NGCorrelation(**kw)
        ng.process(position, src)
        add("shear_around_stars", ng.xi, ng.xi_im)
        for name, cat in shape.items():
            gg = treecorr.GGCorrelation(**kw)
            gg.process(cat, src)
            add(f"shear_x_{name}", gg.xip, gg.xim)
    for i in range(survey.n_lens):
        lens = m3._positions(*m3.lens_bin(survey, lenses, i, lens_mask))
        for name, cat in shape.items():
            ng = treecorr.NGCorrelation(**kw)
            ng.process(lens, cat)
            add(f"density_x_{name}", ng.xi, ng.xi_im)
    return {k: np.array(v) for k, v in out.items()}


def medians(prop, w, bins):
    """{bin: threshold of ``prop``}: the upper half lies strictly above it.

    For continuous properties this is the weighted median. When a bin is
    top-heavy or binary (e.g. a 67/33 sky flag such as ``z_depth`` where the
    weighted median equals the maximum value), the threshold is placed halfway
    between the maximum and the next smaller value so neither side is empty."""
    out = {}
    for i in np.unique(bins):
        rows = np.flatnonzero((bins == i) & np.isfinite(prop))
        if len(rows):
            vals = prop[rows]
            edge = _parts(vals, w[rows], 2)[0]
            lo, hi = float(np.min(vals)), float(np.max(vals))
            if edge >= hi and lo < hi:
                below = vals[vals < hi]
                edge = 0.5 * (float(np.max(below)) + hi)
            out[int(i)] = edge
    return out


def sides(prop, bins, edges):
    """0 below and 1 above the :func:`medians` ``edges``, -1 where unknown."""
    half = np.full(len(prop), -1, np.int8)
    for i, edge in edges.items():
        rows = np.flatnonzero((bins == i) & np.isfinite(prop))
        half[rows] = prop[rows] > edge
    return half


def halves(prop, w, bins, cell=None):
    """``(half, factor)`` per source: 0 below and 1 above the weighted median of
    ``prop`` in its tomographic bin (-1 where unknown), and the factor on its
    weight that gives both halves of a bin the same weight in every ``cell``.

    Sources of one color cell share a redshift distribution, so the matched
    halves have one n(z) and see one signal, whatever the cosmology."""
    half = sides(prop, bins, medians(prop, w, bins))
    if cell is None:
        return half, np.ones(len(prop))
    group = _group(bins, cell)
    return half, _apply(_matching(half, w, group), half, group)


def _group(bins, cell):
    return np.asarray(bins, np.int64) * 1_000_000 + cell


def _matching(half, w, group):
    """The factor of each (half, group): the share of the group's weight that the
    other half holds."""
    weight = np.array([np.bincount(group, w * (half == s)) for s in (0, 1)])
    both = np.maximum(weight.sum(0), np.finfo(float).tiny)
    return weight[::-1] / both


def _apply(table, half, group):
    inside = (half >= 0) & (group < table.shape[1])
    return np.where(inside, table[half, np.where(inside, group, 0)], 0)


def halves_response(rows, prop, sources, column, step=0.01, labels=None):
    """The metacal response of the :func:`halves` of the ``sources`` split by their
    ``column``, matched in color cell.

    ``rows`` are the galaxies that any metacal image selects, the sources among
    them, with their ``bin`` and ``cell``: ``g1``, ``g2`` (raw shapes) and ``w``
    (zero where not selected), each (5, n) in the order of
    :data:`sp_validation.response.BRANCHES`. ``prop`` is the property they are
    split by, (5, n) if shearing an image changes it, else (n,).

    A sheared image's galaxies fall on a side by the property measured in that
    image, at the medians and with the matching factors of the sources, which are
    means over the sky and so do not follow a local shear. The response is that
    of the weighted mean, the mean of each galaxy's own plus the part from
    selection and weights, as the release's bins have.

    Returns sums that :func:`mean_response` reads: arrays (2 halves, n_label,
    ...), over the ``labels`` (integers per row) if given."""
    bins, w = sources["bin"], np.asarray(sources["w"], float)
    edges = medians(column, w, bins)
    table = _matching(sides(column, bins, edges), w, _group(bins, sources["cell"]))
    group = _group(rows["bin"], rows["cell"])
    label = np.zeros(len(group), np.int64) if labels is None else labels
    n = label.max() + 1
    out = dict(
        weight=np.zeros((2, n, 5)), e=np.zeros((2, n, 5, 2)), rg=np.zeros((2, n, 2))
    )
    pairs = ((1, 2), (3, 4))
    for b in range(5):
        use = np.flatnonzero(rows["w"][b] > 0)
        half = sides(
            (prop[b] if prop.ndim == 2 else prop)[use], rows["bin"][use], edges
        )
        weight = rows["w"][b][use] * _apply(table, half, group[use])
        known = half >= 0
        use, weight = use[known], weight[known]
        at = half[known].astype(np.int64) * n + label[use]

        def total(x):
            return np.bincount(at, weight * x, minlength=2 * n).reshape(2, n)

        out["weight"][..., b] = total(1.0)
        for i, g in enumerate(("g1", "g2")):
            out["e"][..., b, i] = total(rows[g][0][use])
            if b == 0:
                plus, minus = (rows[g][k][use].astype(float) for k in pairs[i])
                out["rg"][..., i] = total((plus - minus) / (2 * step))
    out["step"] = step
    return out


def mean_response(sums, keep=slice(None)):
    """(2 halves, 2): the diagonal response ``(R_11, R_22)`` of the labels ``keep``
    of :func:`halves_response` together."""
    weight, e, rg = (sums[k][:, keep].sum(1) for k in ("weight", "e", "rg"))
    mean = e / weight[..., None]
    selection = np.stack(
        [mean[:, 1, 0] - mean[:, 2, 0], mean[:, 3, 1] - mean[:, 4, 1]], 1
    ) / (2 * sums["step"])
    return rg / weight[:, :1] + selection


def _annulus(order, lo, hi, lmax):
    """The multipoles of the mean over an annulus from ``lo`` to ``hi`` arcmin of a
    field turned by ``order`` angles, blurred by 3 / ``lmax`` to end at ``lmax``."""
    from scipy.special import jv

    theta = np.radians(np.linspace(lo, hi, 1000) / 60)
    ell = np.arange(lmax + 1) + 0.5
    mean = np.array([np.trapezoid(theta * jv(order, x * theta), theta) for x in ell])
    return mean / np.trapezoid(theta, theta) * np.exp(-((3 * ell / lmax) ** 2) / 2)


def _shear_maps(pix, n_pix, label, n, w, e1, e2):
    """(n, 3, n_pix): of the galaxies of each ``label``, the HEALPix shear Q and U
    less their means, times the weight, and the weight, summed in pixels."""
    at = label * n_pix + pix
    out = np.empty((n, 3, n_pix))
    for k, x in enumerate((*m3.healpix_shear(e1, e2), 1.0)):
        out[:, k] = np.bincount(at, w * x, minlength=n * n_pix).reshape(n, n_pix)
    weight = out[:, 2]
    mean = out[:, :2].sum(2) / np.maximum(weight.sum(1), np.finfo(float).tiny)[:, None]
    out[:, :2] -= mean[..., None] * weight[:, None]
    return out


def split_tests(
    survey, sources, lenses, lens_mask, properties, blind="none", annuli=SPLIT_ANNULI, nside=2048
):  # fmt: skip
    """{test: (n_row, n_annulus)}: for each column of ``properties``, the lower less
    the upper of its :func:`halves` in every source bin, of their tangential shear
    around the lenses of each bin (``lensing``, a row per lens bin and source bin)
    and of their ``xi_+`` and ``xi_-`` with all the galaxies of each source bin
    (``shear``, a row per source bin, other bin and sign), from sources declared to
    ``blind``.

    Each is the sum over a half's galaxies of their shapes times a pattern on the
    sky: the lenses' density contrast, or the other bin's shear, averaged over an
    annulus around the galaxy. The patterns do not depend on the split, so a split
    costs one sum over pixels.

    Only differences leave, and between halves matched in redshift, which hold no
    signal: without the column ``cell`` they are refused, and so is a blinded
    catalogue's property without ``<name>_calibration``, the shear factors of its
    halves."""
    import healpy as hp

    m3.expect_blind(sources, blind)
    if "cell" not in properties:
        raise ValueError("source splits need `cell`, the sources' color cells")
    names = [
        n
        for n in properties
        if n != "cell"
        and not n.endswith("_calibration")
        and not (blind != "none" and n in UNBLINDED_SPLITS)
    ]
    for name in names:
        if blind != "none" and f"{name}_calibration" not in properties:
            raise ValueError(f"a blinded split by {name} needs {name}_calibration")

    lmax, n_all = int(2.44 * nside), hp.nside2npix(nside)
    turned = {k: [_annulus(k, *a, lmax) for a in annuli] for k in (0, 2, 4)}
    pix = hp.ang2pix(nside, sources["ra"], sources["dec"], lonlat=True)
    seen = np.zeros(n_all, bool)
    seen[pix] = True
    covered = np.flatnonzero(seen)
    n_pix = len(covered)
    pix = (np.cumsum(seen) - 1)[pix]
    w, bins = np.asarray(sources["w"], float), np.asarray(sources["bin"], np.int64)

    def whole(x):
        out = np.zeros(n_all)
        out[covered] = x
        return out

    def pattern(e, b):
        """The (Q, U) of the harmonic coefficients ``e``, ``b`` in the covered pixels."""
        return np.concatenate(
            [x[covered] for x in hp.alm2map_spin([e, b], nside, 2, lmax)]
        )

    def near_maps(x):
        """(n_annulus, n_pix): the annulus-convolved weight map ``x`` on covered pixels."""
        alm = hp.map2alm(x, lmax, iter=0)
        return np.array(
            [hp.alm2map(hp.almxfl(alm, k), nside, lmax=lmax)[covered] for k in turned[0]]
        )

    # (n_lens, n_annulus, 2 n_pix) and (n_source, 2 signs, n_annulus, 2 n_pix)
    around, along, src_near = [], [], []
    full = _shear_maps(
        pix, n_pix, bins, survey.n_source, w, sources["e1"], sources["e2"]
    )
    mask = hp.ud_grade(np.maximum(lens_mask, 0), nside)
    mask_near = near_maps(mask)
    for i in range(survey.n_lens):
        ra, dec, weight = m3.lens_bin(survey, lenses, i, lens_mask)
        n = np.bincount(hp.ang2pix(nside, ra, dec, lonlat=True), weight, n_all)
        contrast = hp.map2alm(n * mask.sum() / n.sum() - mask, lmax, iter=0)
        around.append(
            [pattern(hp.almxfl(contrast, k), 0 * contrast) for k in turned[2]]
        )
    for q, u, weight in full:
        e, b = hp.map2alm_spin([whole(q), whole(u)], 2, lmax)
        src_near.append(near_maps(whole(weight)))
        along.append(
            [
                [
                    pattern(hp.almxfl(e, k), turn * hp.almxfl(b, k))
                    for k in turned[order]
                ]
                for order, turn in ((0, 1), (4, -1))
            ]
        )
    around, along = np.array(around, np.float32), np.array(along, np.float32)
    src_near = np.array(src_near)

    out = {}
    for name in names:
        half, factor = halves(properties[name], w, bins, properties["cell"])
        scale = properties.get(f"{name}_calibration", np.ones(len(w)))
        # a mock's shear is added to shapes that respond to it with 1: the factor
        # belongs to their noise alone
        e = [
            scale * (sources[f"e{i}"] - g) + g
            for i, g in ((i, sources.get(f"g{i}", 0.0)) for i in (1, 2))
        ]
        rows = (half >= 0) & (factor > 0)
        shear = _shear_maps(
            pix[rows], n_pix, 2 * bins[rows] + half[rows], 2 * survey.n_source,
            (w * factor)[rows], *(x[rows] for x in e),
        )  # fmt: skip
        # normalize each half by its own annulus pair weight, not its 1-point weight,
        # so spatially varying splits (depth, epochs, PSF) do not leak signal
        qu = shear[:, :2].reshape(len(shear), -1).astype(np.float32)
        hw = shear[:, 2]
        lens_pair = np.einsum("hp,ap->ha", hw, mask_near)
        lensing_h = np.einsum("hp,iap->iha", qu, around) / lens_pair[None, :, :]
        lensing = lensing_h[:, ::2] - lensing_h[:, 1::2]
        src_pair = np.einsum("hp,jap->hja", hw, src_near)
        cosmic_h = np.einsum("hp,jsap->hjsa", qu, along) / src_pair[:, :, None, :]
        cosmic = cosmic_h[::2] - cosmic_h[1::2]
        out[f"split_by_{name}_lensing"] = lensing.reshape(-1, len(annuli))
        out[f"split_by_{name}_shear"] = cosmic.reshape(-1, len(annuli))
    return out


def catalogue(
    survey,
    sources,
    lenses,
    lens_mask,
    stars=None,
    maps=None,
    properties=None,
    num_threads=None,
    blind="none",
):
    """Every test that the ``stars``, the property ``maps`` ({name: map}) and the
    sources' ``properties`` ({name: column}) allow, from sources declared to
    ``blind``."""
    m3.expect_blind(sources, blind)
    out = {}
    if properties:
        out.update(split_tests(survey, sources, lenses, lens_mask, properties, blind))
    for name, prop in (maps or {}).items():
        out[f"density_against_{name}"] = density_against_map(
            survey, lenses, lens_mask, prop
        )
        out[f"shear_against_{name}"] = shear_against_map(survey, sources, prop)
    if stars is not None:
        out.update(star_tests(survey, sources, lenses, lens_mask, stars, num_threads))
    return out


# ---- shear ratios, from the vector ------------------------------------------- #
def ratio_rows(survey, s, cut):
    """{lens bin: {source bin: rows of SACC ``s``}}: the gamma_t points below
    the ones the cut ``cut`` keeps, for the pairs it keeps."""
    from sp_validation.recovery_3x2pt import rows_kept

    kept = np.zeros(len(s.mean), bool)
    kept[rows_kept(survey, s, cut, "real")] = True
    n, out = len(survey.theta_nom), {}
    for k, (_, stat, a, b) in enumerate(survey.real_blocks):
        rows = np.arange(k * n, (k + 1) * n)
        if stat == "gammat" and kept[rows].any():
            below = rows[: np.argmax(kept[rows])]
            if len(below):
                out.setdefault(int(a[1:]), {})[int(b[1:])] = below
    return {i: v for i, v in out.items() if len(v) > 1}


def shear_ratios(s, rows):
    """(n_ratio, 1): for each lens bin of :func:`ratio_rows`, the amplitude of
    gamma_t about a 1/theta profile in each source bin over that in the last."""
    out = []
    for pairs in rows.values():
        amplitude = []
        for r in pairs.values():
            theta, var = (
                np.array([s.data[k].tags[t] for k in r]) for t in ("theta", "var_noise")
            )
            ok = var > 0
            weight = 1 / (theta[ok] ** 2 * var[ok])
            amplitude.append(
                np.sum(weight * theta[ok] * s.mean[r][ok]) / weight.sum()
            )
        last = amplitude[-1] or np.nan  # no ratio to a source bin without lensing
        out += [[x / last] for x in amplitude[:-1]]
    return np.array(out)


# ---- auto-spectra B-mode statistic ------------------------------------------- #
def auto_bmode_statistic(
    bb,
    cov,
    *,
    pairs=None,
    ell=None,
    gamma=0.8,
    ell_pivot=1000.0,
    mocks=None,
):
    """1-dof matched-filter B-mode amplitude on the tomographic auto-spectra
    alone (statistic only, no pass rule).

    ``bb`` has shape ``(n_row, n_band)``: either every shear pair when ``pairs``
    (sequence of ``(a, b)`` labels; rows with ``a == b`` are kept) is given, or
    already the auto-spectra alone when ``pairs is None``. ``cov`` is either the
    full ``(n_row * n_band, n_row * n_band)`` covariance or the per-point
    variance array of shape ``bb.shape`` (or flattened). When ``ell`` is given
    and ``gamma != 0``, the template is ``(ell / ell_pivot) ** (-gamma)``;
    otherwise it is flat across bands.

    Returns ``{"value", "sigma", "z", "pte", "n_auto", "n_band"}`` and, when
    ``mocks`` of shape ``(n_mock, n_row, n_band)`` is given, ``"mocks"`` with
    the ensemble distribution under the same weights.
    """
    from scipy import stats

    bb = np.asarray(bb, dtype=float)
    if bb.ndim != 2:
        raise ValueError(f"bb must be 2D (n_row, n_band), got shape {bb.shape}")
    n_row, n_band = bb.shape
    if pairs is not None:
        if len(pairs) != n_row:
            raise ValueError(
                f"len(pairs)={len(pairs)} does not match bb.shape[0]={n_row}"
            )
        keep = [k for k, (a, b) in enumerate(pairs) if a == b]
        if not keep:
            raise ValueError("pairs contains no auto-spectra (a == b)")
    else:
        keep = list(range(n_row))
    n_auto = len(keep)
    data = bb[keep].ravel()

    cov_arr = np.asarray(cov, dtype=float)
    n_all = n_row * n_band
    n_sel = n_auto * n_band
    idx = np.concatenate([np.arange(k * n_band, (k + 1) * n_band) for k in keep])
    if cov_arr.shape == (n_all, n_all):
        cov_sel = cov_arr[np.ix_(idx, idx)]
        var = None
    elif cov_arr.shape == bb.shape and cov_arr.shape == (n_sel, n_sel):
        raise ValueError(
            f"ambiguous cov shape {cov_arr.shape} matches both bb.shape and "
            "(n_sel, n_sel); pass 1D variances or the full (n_all, n_all) covariance"
        )
    elif cov_arr.shape == bb.shape:
        var = cov_arr[keep].ravel()
        cov_sel = None
    elif cov_arr.shape == (n_all,):
        var = cov_arr[idx]
        cov_sel = None
    elif cov_arr.shape == (n_sel, n_sel):
        cov_sel = cov_arr
        var = None
    else:
        raise ValueError(
            f"cov shape {cov_arr.shape} is incompatible with bb shape {bb.shape}"
        )

    if ell is not None and gamma:
        ell_arr = np.asarray(ell, dtype=float)
        if ell_arr.shape != (n_band,):
            raise ValueError(
                f"ell shape {ell_arr.shape} does not match n_band={n_band}"
            )
        band_t = (ell_arr / float(ell_pivot)) ** (-float(gamma))
    else:
        band_t = np.ones(n_band, dtype=float)
    template = np.tile(band_t, n_auto)

    if cov_sel is None:
        if not np.all((var > 0) & np.isfinite(var)):
            raise ValueError("variances for auto-spectra must be finite and positive")
        w = template / var
    else:
        w = np.linalg.solve(cov_sel, template)
    norm = float(template @ w)
    if not (norm > 0 and np.isfinite(norm)):
        raise ValueError("auto-spectra Fisher weight must be positive and finite")
    sigma = norm**-0.5
    weights = w / norm
    value = float(weights @ data)
    z = value / sigma
    out = {
        "value": value,
        "sigma": float(sigma),
        "z": float(z),
        "pte": float(2 * stats.norm.sf(abs(z))),
        "n_auto": n_auto,
        "n_band": n_band,
    }
    if mocks is not None:
        m = np.asarray(mocks, dtype=float)
        if m.ndim != 3 or m.shape[1:] != bb.shape:
            raise ValueError(
                f"mocks must have shape (n_mock, {n_row}, {n_band}), got {m.shape}"
            )
        drawn = m[:, keep, :].reshape(len(m), n_sel) @ weights
        out["mocks"] = {
            "n": len(drawn),
            "mean": float(drawn.mean()),
            "scatter": float(drawn.std(ddof=1)),
            "at_or_above": int((drawn >= value).sum()),
        }
    return out


# ---- ranks among mocks ------------------------------------------------------- #
def statistics(x):
    """``(chi2, mean)``, each (n_sky, n_row + 1), of the skies ``x`` (n_sky,
    n_row, n_point), every sky standardised by the mean and scatter of the
    others: per row, then over all rows, the sum of the squares and the size of
    the mean, which finds an offset too small to raise any one point."""
    m = len(x)
    x = x - x.mean(0)
    mean = -x / (m - 1)
    var = ((x**2).sum(0) - x**2 - (m - 1) * mean**2) / (m - 2)
    live = np.isfinite(var).all(0) & (var > 0).all(0)
    z = np.where(live, (x - mean) / np.sqrt(np.where(live, var, 1)), 0)
    z = [*np.moveaxis(z, 1, 0), z.reshape(m, -1)]
    if not live.any():
        raise ValueError("no point scatters among the skies, so none can be ranked")
    return (
        np.stack([(r**2).sum(1) for r in z], 1),
        np.stack([np.abs(r.sum(1)) for r in z], 1),
    )


def ranks(t):
    """Along the skies, the fraction with a statistic at least as large."""
    order = np.sort(t, axis=0)
    below = np.array(
        [np.searchsorted(o, v) for o, v in zip(order.T, t.T, strict=True)]
    ).T
    return 1 - below / len(t)


def score(tests):
    """The p-values of the skies ``tests`` ({name: (n_sky, n_row, n_point)})
    among one another: ``{name: {"chi2", "mean"}}`` of (n_sky, n_row + 1), the
    last column over all rows; ``all`` (n_sky,), the rank of the product of those
    last columns, which finds a little wrong in many tests; and ``worst``
    (n_sky,), the rank of the largest of the tests' statistics, each standardized
    over the skies, which finds one test that fails among many that pass. Both
    allow for the number of tests and their correlations. The skies are exchangeable where the null holds, so each
    p-value is uniform to the resolution of their number."""
    p, largest = {}, []
    for name, x in tests.items():
        chi2, mean = statistics(x)
        p[name] = dict(chi2=ranks(chi2), mean=ranks(mean))
        largest += [chi2[:, -1], mean[:, -1]]
    product = sum(np.log(q[:, -1]) for v in p.values() for q in v.values())
    largest = np.array(largest)
    spread = largest.std(1, keepdims=True)
    largest = (largest - largest.mean(1, keepdims=True)) / np.where(spread, spread, 1)
    return p, ranks(-product[:, None])[:, 0], ranks(largest.max(0)[:, None])[:, 0]


def read(skies):
    """({test: (n_sky, n_row, n_point)}, {diagnostic: the same}) of the
    directories ``skies``."""
    tests, rest = {}, {}
    for sky in map(Path, skies):
        for f in sorted(sky.glob("*/nulls.npz")):
            for name, x in m3.load(f).items():
                into = rest if name.startswith(DIAGNOSTICS) else tests
                into.setdefault(f"{f.parent.name}/{name}", []).append(x)
    return tuple(
        {k: np.array(v) for k, v in d.items() if len(v) == len(skies)}
        for d in (tests, rest)
    )


def report(skies, reference=()):
    """The table of ``skies``: {sky: {"all": p, "worst": p, "tests": {name: {"p_chi2",
    "p_mean", "rows_chi2", "rows_mean"}}}}, ranked among themselves or, each on
    its own, with the ``reference`` skies."""
    mine, beside = read(skies)
    if reference:
        theirs, _ = read(reference)
        missing = set(mine) - set(theirs)
        if missing:
            raise ValueError(f"the reference skies lack {sorted(missing)}")
        pools = [
            {k: np.concatenate([mine[k][[i]], theirs[k]]) for k in mine}
            for i in range(len(skies))
        ]
        where = [(i, 0) for i in range(len(skies))]
    else:
        pools, where = [mine], [(0, i) for i in range(len(skies))]
    n = len(reference) or len(skies)
    if n < MIN_SKIES:
        return dict(n_reference=n, skies={}, note=f"fewer than {MIN_SKIES} skies")
    scored = [score(pool) for pool in pools]
    out = {}
    for i, (pool, k) in enumerate(where):
        p, total, worst = scored[pool]
        out[Path(skies[i]).name] = dict(
            all=float(total[k]),
            worst=float(worst[k]),
            tests={
                name: {
                    "p_chi2": float(v["chi2"][k, -1]),
                    "p_mean": float(v["mean"][k, -1]),
                    "rows_chi2": v["chi2"][k, :-1].tolist(),
                    "rows_mean": v["mean"][k, :-1].tolist(),
                }
                for name, v in p.items()
            },
            **{name: v[i].tolist() for name, v in beside.items()},
        )
    return dict(n_reference=n, skies=out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m sp_validation.null_tests_3x2pt")
    ap.add_argument("step", choices=("catalogue", "jackknife", "score"))
    ap.add_argument("recipe", nargs="?", help="of the survey; not for score")
    ap.add_argument("--out", type=Path, required=True)
    for name in (
        "nz",
        "survey",
        "sources",
        "lenses",
        "lens-mask",
        "stars",
        "properties",
        "randoms",
    ):
        ap.add_argument(f"--{name}")
    ap.add_argument("--model", help="a variation in the recipe's `models`")
    ap.add_argument("--maps", nargs="*", default=[], help="NAME=HEALPIX_MAP")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--skies", nargs="+", help="score: the skies' directories")
    ap.add_argument("--reference", nargs="*", default=[], help="score: the mocks'")
    ap.add_argument("--blind", default="none", help="that the sources declare")
    ap.add_argument("--patches", type=int, default=100)
    a = ap.parse_args(argv)
    if a.step == "score":
        a.out.write_text(json.dumps(report(a.skies, a.reference), indent=1))
        return
    survey = Survey.load(a.recipe, a.model, nz=a.nz, survey=a.survey)
    sources, blind = m3.load(a.sources), blinding.name_of(a.blind)
    if a.step == "catalogue":
        import healpy as hp

        maps = dict(item.split("=", 1) for item in a.maps)
        result = catalogue(
            survey,
            sources,
            m3.load(a.lenses),
            hp.read_map(a.lens_mask, dtype=np.float64),
            m3.load(a.stars) if a.stars else None,
            {k: hp.read_map(v, dtype=np.float64) for k, v in maps.items()},
            m3.load(a.properties) if a.properties else None,
            a.threads,
            blind,
        )
        np.savez(a.out, **result)
    else:
        import healpy as hp

        measured = m3.measure_real(
            survey,
            m3.raw(sources, blind),
            m3.load(a.lenses),
            m3.load(a.randoms),
            hp.read_map(a.lens_mask, dtype=np.float64),
            num_threads=a.threads,
            jackknife=a.patches,
        )
        np.savez(a.out, covariance=measured["jackknife"], theta=measured["theta"])


if __name__ == "__main__":
    main()
