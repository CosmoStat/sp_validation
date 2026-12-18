"""The 3x2pt pseudo-C_ell of catalogues: lens positions and source shears.

One estimator for the data and for every catalogue mock
(:mod:`sp_validation.mocks.glass_3x2pt`). Each tracer of a
:class:`~sp_validation.cloe.survey.Survey` is a NaMaster catalogue field, so no
pixel window enters: a source bin is an ``NmtFieldCatalog`` of its galaxies'
calibrated shears (spin 2), weighted, its mask the galaxies themselves; a lens
bin is an ``NmtFieldCatalogClustering`` of its positions inside the lens
mask map against that map, weighted, and with ``lenses.region_weights`` in the recipe each
weight divided by its imaging region's density over the bin's mean
(:func:`region_weights`).

Catalogue shears are in the data's convention, e1 > 0 along RA and e2 > 0
along RA = Dec, in which TreeCorr (g1 = e1, g2 = e2) finds positive tangential
shear around lenses: the HEALPix shear is ``(Q, U) = (-e1, e2)``
(:func:`healpix_shear`). The ``[e1, -e2]`` map of cosmo_val is minus this,
which shear autos cannot see and a lens-shear spectrum can.

The bandpowers are those of :mod:`sp_validation.cloe.covariance`: the coupled
pseudo-spectrum, E modes, over the normalisation of the two masks, binned
(:attr:`Survey.binning`), less the noise bias on autos. The normalisation is
the mean of the masks' product, from their harmonic coefficients with the
mask shot noise of a source bin's auto removed; the noise bias, which NaMaster
removes from a catalogue field's auto, is ``Nf``: for shears sum (w e)^2 / 4 pi
from the shapes themselves, so it holds the shear variance at the galaxies as
well as the intrinsic scatter, and the window removes the matching mask shot
noise. The window of each
spectrum, :func:`windows`, is binning x NaMaster's coupling of its two masks
over their normalisation; it depends on positions, weights and the lens mask
only.

    python -m sp_validation.measure_3x2pt RECIPE --sources S --lenses L \
        --lens-mask M [--covariance C --ssc X] --out vector.sacc

Catalogues are npz files of arrays: sources ``ra, dec, e1, e2, w, bin`` (bin
0..n_source-1, shears calibrated), lenses ``ra, dec, w, bin``. The lens mask is
a HEALPix coverage map; its resolution sets ``lmax_mask`` for every field.
The command line writes unblinded vectors and so measures mocks only: a vector
of the real catalogues must leave through the blinding path
(:mod:`sp_validation.blinding`), whose blinds do not yet shift lens spectra.
"""

import argparse
from pathlib import Path

import numpy as np


def healpix_shear(e1, e2):
    """HEALPix (Q, U) of catalogue shears (e1 along RA, e2 along RA = Dec)."""
    return -e1, e2


def _spin(field):
    return 2 if field[0] == "l" else 0


def load(path):
    """A catalogue npz as a dict of arrays."""
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def fields(survey, sources, lenses, lens_mask):
    """{field: NaMaster catalogue field} of every tracer of ``survey``."""
    import healpy as hp
    import pymaster as nmt

    lmax = survey["lmax"]
    nside = hp.npix2nside(len(lens_mask))
    lmax_mask = 3 * nside - 1
    covered = lens_mask[hp.ang2pix(nside, lenses["ra"], lenses["dec"], lonlat=True)] > 0
    out = {}
    for f in survey.fields:
        i = int(f[1:])
        if f[0] == "g":
            rows = (lenses["bin"] == i) & covered
            ra, dec, w = lenses["ra"][rows], lenses["dec"][rows], lenses["w"][rows]
            if survey["lenses"].get("region_weights"):
                w = w * region_weights(survey, ra, dec, w, lens_mask)
            out[f] = nmt.NmtFieldCatalogClustering(
                [ra, dec],
                w,
                None,
                None,
                lmax,
                mask=lens_mask,
                lonlat=True,
            )
        else:
            out[f] = source_field(survey, sources, i, lmax_mask)
    return out


def source_field(survey, sources, i, lmax_mask):
    """The NaMaster catalogue field of source bin ``i``."""
    import pymaster as nmt

    rows = sources["bin"] == i
    return nmt.NmtFieldCatalog(
        [sources["ra"][rows], sources["dec"][rows]],
        sources["w"][rows],
        healpix_shear(sources["e1"][rows], sources["e2"][rows]),
        survey["lmax"],
        lmax_mask=lmax_mask,
        spin=2,
        lonlat=True,
    )


def region_densities(survey, ra, dec, w, lens_mask):
    """(region of each lens, weighted density of each imaging region over the
    mean): sum w over the lens mask's area in each region of
    :attr:`Survey.lens_regions`."""
    import healpy as hp

    regions = survey.lens_regions
    k, nside = hp.npix2nside(len(regions)), hp.npix2nside(len(lens_mask))
    inside = np.flatnonzero(lens_mask > 0)
    parent = hp.nest2ring(k, hp.ring2nest(nside, inside) // (nside // k) ** 2)
    n = int(regions.max()) + 1
    area = np.bincount(regions[parent], lens_mask[inside], minlength=n)
    gal = regions[hp.ang2pix(k, ra, dec, lonlat=True)]
    sw = np.bincount(gal, w, minlength=n)
    return gal, (sw / area) / (sw.sum() / area.sum())


def region_weights(survey, ra, dec, w, lens_mask):
    """Per lens, the inverse of its region's weighted density over the mean
    (:func:`region_densities`): weights that take a density step between
    imaging regions out of the lens field, estimated from the lenses
    themselves."""
    gal, density = region_densities(survey, ra, dec, w, lens_mask)
    return 1 / density[gal]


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


def windows(survey, nmt_fields):
    """``(op, norm)``: op (n_pair, n_band, lmax + 1) the bandpower window of
    each spectrum, norm (n_pair,) its mask normalisation."""
    import pymaster as nmt

    lmax, B = survey["lmax"], survey.binning
    bins = nmt.NmtBin.from_lmax_linear(lmax, lmax // 4)
    norm = norms(survey, nmt_fields)
    done = {}
    op = []
    for a, b in survey.pairs:
        # lens bins share one mask: their couplings with a given field are equal
        key = (_mask_key(survey, a), _mask_key(survey, b), a == b)
        if key not in done:
            w = nmt.NmtWorkspace.from_fields(nmt_fields[a], nmt_fields[b], bins)
            m = w.get_coupling_matrix()
            n = m.shape[0] // (lmax + 1)
            done[key] = m[0::n, 0::n]
        op.append(B @ done[key] / norm[a, b])
    return np.array(op), np.array([norm[p] for p in survey.pairs])


def bands(survey, nmt_fields, norm):
    """(n_pair, n_band) coupled bandpowers of the fields, noise bias removed."""
    import pymaster as nmt

    B = survey.binning
    out = []
    for (a, b), n in zip(survey.pairs, norm):
        # NaMaster removes the noise bias Nf of a catalogue field's auto
        cl = nmt.compute_coupled_cell(nmt_fields[a], nmt_fields[b])[0]
        out.append(B @ cl / n)
    return np.array(out)


def write_sacc(survey, nmt_fields, out, covariance=None, ssc=None, origin=""):
    """Measure ``nmt_fields`` and save their bands, windows and (when given)
    the forecast's covariance (``covariance`` npz ``gauss``, plus ``ssc`` npz
    ``ssc``) as an unblinded SACC at ``out``."""
    from sp_validation import blinding, sacc_io

    op, norm = windows(survey, nmt_fields)
    x = bands(survey, nmt_fields, norm)
    cov = None
    if covariance:
        cov = np.load(covariance)["gauss"]
        if ssc:
            cov = cov + np.load(ssc)["ssc"]
    meta = dict(origin=origin, bandpowers="coupled", estimator=__name__)
    sacc_io.save(survey.sacc(x, op, cov, meta), out, blind=blinding.NONE)


def main(argv=None):
    import healpy as hp

    from sp_validation.cloe.survey import Survey

    ap = argparse.ArgumentParser(prog="python -m sp_validation.measure_3x2pt")
    ap.add_argument("recipe")
    ap.add_argument("--out", type=Path, required=True)
    for name in ("nz", "survey", "sources", "lenses", "lens_mask"):
        ap.add_argument(
            f"--{name.replace('_', '-')}",
            dest=name,
            required=name in ("sources", "lenses", "lens_mask"),
        )
    ap.add_argument("--covariance", help="the forecast's covariance npz")
    ap.add_argument("--ssc", help="the super-sample covariance npz")
    ap.add_argument("--origin", default="catalogues")
    a = ap.parse_args(argv)
    survey = Survey.load(a.recipe, nz=a.nz, survey=a.survey)
    lens_mask = hp.read_map(a.lens_mask, dtype=np.float64)
    f = fields(survey, load(a.sources), load(a.lenses), lens_mask)
    write_sacc(survey, f, a.out, a.covariance, a.ssc, a.origin)


if __name__ == "__main__":
    main()
