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


def _bin_indices(bin_ids, n_bins, valid=None):
    """Single-pass O(N) bucket of row indices for bins ``0..n_bins-1``."""
    b = np.asarray(bin_ids)
    in_range = (b >= 0) & (b < n_bins)
    if valid is not None:
        in_range = in_range & valid
    idx = np.flatnonzero(in_range)
    if idx.size == 0:
        return [np.empty(0, dtype=np.intp) for _ in range(n_bins)]
    b_keep = b[idx].astype(np.intp, copy=False)
    order = np.argsort(b_keep, kind="stable")
    idx_sorted = idx[order]
    counts = np.bincount(b_keep, minlength=n_bins)
    splits = np.cumsum(counts[:-1])
    return list(np.split(idx_sorted, splits))


def fields(survey, sources, lenses, lens_mask):
    """{field: NaMaster catalogue field} of every tracer of ``survey``."""
    import healpy as hp
    import pymaster as nmt

    lmax = survey["lmax"]
    nside = hp.npix2nside(len(lens_mask))
    lmax_mask = 3 * nside - 1
    covered = lens_mask[hp.ang2pix(nside, lenses["ra"], lenses["dec"], lonlat=True)] > 0
    use_rw = bool(survey["lenses"].get("region_weights"))
    area_cache = _region_area(survey, lens_mask) if use_rw else None
    lens_rows = _bin_indices(lenses["bin"], survey.n_lens, valid=covered)
    src_rows = _bin_indices(sources["bin"], survey.n_source)
    out = {}
    for f in survey.fields:
        i = int(f[1:])
        if f[0] == "g":
            rows = lens_rows[i]
            ra, dec, w = lenses["ra"][rows], lenses["dec"][rows], lenses["w"][rows]
            if use_rw:
                w = w * region_weights(survey, ra, dec, w, lens_mask, _area=area_cache)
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
            out[f] = source_field(survey, sources, i, lmax_mask, _rows=src_rows[i])
    return out


def source_field(survey, sources, i, lmax_mask, *, _rows=None):
    """The NaMaster catalogue field of source bin ``i``."""
    import pymaster as nmt

    rows = (sources["bin"] == i) if _rows is None else _rows
    return nmt.NmtFieldCatalog(
        [sources["ra"][rows], sources["dec"][rows]],
        sources["w"][rows],
        healpix_shear(sources["e1"][rows], sources["e2"][rows]),
        survey["lmax"],
        lmax_mask=lmax_mask,
        spin=2,
        lonlat=True,
    )


def _region_area(survey, lens_mask):
    """Precompute ``(regions, k, n_regions, area)`` for ``lens_mask`` once."""
    import healpy as hp

    regions = survey.lens_regions
    k, nside = hp.npix2nside(len(regions)), hp.npix2nside(len(lens_mask))
    inside = np.flatnonzero(lens_mask > 0)
    parent = hp.nest2ring(k, hp.ring2nest(nside, inside) // (nside // k) ** 2)
    n = int(regions.max()) + 1
    area = np.bincount(regions[parent], lens_mask[inside], minlength=n)
    return regions, k, n, area


def region_densities(survey, ra, dec, w, lens_mask, *, _area=None):
    """(region of each lens, weighted density of each imaging region over the
    mean): sum w over the lens mask's area in each region of
    :attr:`Survey.lens_regions`."""
    import healpy as hp

    regions, k, n, area = _region_area(survey, lens_mask) if _area is None else _area
    gal = regions[hp.ang2pix(k, ra, dec, lonlat=True)]
    sw = np.bincount(gal, w, minlength=n)
    return gal, (sw / area) / (sw.sum() / area.sum())


def region_weights(survey, ra, dec, w, lens_mask, *, _area=None):
    """Per lens, the inverse of its region's weighted density over the mean
    (:func:`region_densities`): weights that take a density step between
    imaging regions out of the lens field, estimated from the lenses
    themselves."""
    gal, density = region_densities(survey, ra, dec, w, lens_mask, _area=_area)
    return 1 / density[gal]


def _mask_key(survey, field):
    """Fields that share a mask share its couplings: the lens bins all use one."""
    return "g" if field[0] == "g" else field


def _pair_mask_key(survey, nmt_fields, a, b):
    """Canonical coupling cache key for field pair ``(a, b)``."""
    nw = float(getattr(nmt_fields[a], "Nw", 0.0)) if a == b else 0.0
    return (_mask_key(survey, a), _mask_key(survey, b), nw)


def _mask_cls_and_norms(survey, nmt_fields):
    """Compute unique mask cross-spectra (shot-noise subtracted on autos) and
    pair normalisations ``<W_a W_b>`` in one pass."""
    import healpy as hp

    alms = {}
    for f, x in nmt_fields.items():
        mk = _mask_key(survey, f)
        if mk not in alms:
            alms[mk] = x.get_mask_alms()
    cl_by_key = {}
    norm = {}
    for a, b in survey.pairs:
        ma, mb, nw = _pair_mask_key(survey, nmt_fields, a, b)
        key = (ma, mb, nw)
        cl = cl_by_key.get(key)
        if cl is None:
            cl = hp.alm2cl(alms[ma], alms[mb])
            if nw:
                cl = cl - nw
            cl_by_key[key] = cl
        ell = np.arange(len(cl))
        norm[a, b] = float(np.sum((2 * ell + 1) * cl) / (4 * np.pi))
    return cl_by_key, norm


def norms(survey, nmt_fields):
    """{(a, b): <W_a W_b>} of every pair, from the masks' harmonic coefficients,
    the mask shot noise removed where a field meets itself."""
    _, norm = _mask_cls_and_norms(survey, nmt_fields)
    return norm


def windows(survey, nmt_fields):
    """``(op, norm)``: op (n_pair, n_band, lmax + 1) the bandpower window of
    each spectrum, norm (n_pair,) its mask normalisation.

    Uses a single-band ``NmtBin`` workspace per unique mask pair so NaMaster
    computes the exact ``(lmax + 1)`` mode-coupling matrix without inverting a
    ``(4 * lmax) x (4 * lmax)`` binned matrix, immediately bins ``B @ M_ee``,
    and releases the workspace to keep peak memory small.
    """
    import pymaster as nmt

    lmax, B = survey["lmax"], survey.binning
    norm = norms(survey, nmt_fields)
    # Two-band binning skips the O((4*lmax)^3) workspace inversion while
    # producing the identical unbinned coupling matrix.
    bins = nmt.NmtBin.from_lmax_linear(lmax, max(1, (lmax - 1) // 2))
    done = {}
    op = []
    for a, b in survey.pairs:
        key = _pair_mask_key(survey, nmt_fields, a, b)
        bm = done.get(key)
        if bm is None:
            wsp = nmt.NmtWorkspace.from_fields(nmt_fields[a], nmt_fields[b], bins)
            m = wsp.get_coupling_matrix()
            n_cl = m.shape[0] // (lmax + 1)
            m_ee = m.reshape(lmax + 1, n_cl, lmax + 1, n_cl)[:, 0, :, 0]
            bm = B @ m_ee
            del wsp, m, m_ee
            done[key] = bm
        op.append(bm / norm[a, b])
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


# ---- real-space 3x2pt (TreeCorr) ------------------------------------------ #
def prepare_real_randoms(
    survey,
    randoms,
    *,
    bin_slop=0.0,
    num_threads=None,
    max_randoms=None,
):
    """Build a TreeCorr random catalogue and precompute its ``RR`` pair counts
    once, to be reused across all lens bins and mock seeds.

    Defaults to ``bin_slop=0.0`` (exact bin assignment): Landy-Szalay
    ``(DD - 2DR + RR) / RR`` subtracts O(1) pair counts to isolate O(1e-3)
    clustering, so nonzero tree slop induces an O((bin_slop * bin_size)^2)
    partition mismatch between D and R trees."""
    import treecorr

    ra, dec = randoms["ra"], randoms["dec"]
    w = randoms.get("w")
    if max_randoms is not None and len(ra) > int(max_randoms):
        idx = np.linspace(0, len(ra) - 1, int(max_randoms), dtype=np.int64)
        ra, dec = ra[idx], dec[idx]
        w = None if w is None else w[idx]
    rcat = treecorr.Catalog(ra=ra, dec=dec, w=w, ra_units="deg", dec_units="deg")
    edges = survey.theta_edges
    kw = dict(
        min_sep=float(edges[0]),
        max_sep=float(edges[-1]),
        nbins=len(edges) - 1,
        sep_units="arcmin",
        bin_slop=float(bin_slop),
    )
    if num_threads is not None:
        kw["num_threads"] = int(num_threads)
    rr = treecorr.NNCorrelation(**kw)
    rr.process(rcat)
    return rcat, rr


def measure_real(
    survey,
    sources,
    lenses,
    randoms=None,
    lens_mask=None,
    *,
    bin_slop_gg=0.1,
    bin_slop_ng=0.1,
    bin_slop_nn=0.0,
    num_threads=None,
    rand_cat=None,
    rr_cache=None,
    max_randoms=None,
    subtract_randoms=True,
):
    """Measure real-space 3x2pt (``xi_+, xi_-, gamma_t, w(theta)``) on catalogues
    with TreeCorr in :attr:`Survey.real_blocks` order.

    Shear sign matches :mod:`sp_validation.cosmo_val.real_space` (``g1 = e1,
    g2 = e2`` gives positive tangential shear around overdensities). Lens
    galaxies are filtered to ``lens_mask > 0`` when ``lens_mask`` is supplied,
    and multiplied by :func:`region_weights` when ``lenses.region_weights`` is
    enabled in the recipe.

    Returns a dict with ``values``, ``theta`` (TreeCorr ``meanr``),
    ``theta_nom``, ``npairs``, ``weight``, ``var_noise`` (all shape
    ``(n_block, n_theta)`` except ``theta_nom``), and ``gammax``
    ``(n_lens * n_source, n_theta)``.
    """
    import healpy as hp
    import treecorr

    edges = survey.theta_edges
    rnom = survey.theta_nom
    n_th = len(rnom)
    base_kw = dict(
        min_sep=float(edges[0]),
        max_sep=float(edges[-1]),
        nbins=n_th,
        sep_units="arcmin",
    )
    if num_threads is not None:
        base_kw["num_threads"] = int(num_threads)
    kw_gg = dict(base_kw, bin_slop=float(bin_slop_gg))
    kw_ng = dict(base_kw, bin_slop=float(bin_slop_ng))
    kw_nn = dict(base_kw, bin_slop=float(bin_slop_nn))

    if rand_cat is None or rr_cache is None:
        if randoms is None:
            raise ValueError("measure_real requires randoms or (rand_cat, rr_cache)")
        rand_cat, rr_cache = prepare_real_randoms(
            survey,
            randoms,
            bin_slop=bin_slop_nn,
            num_threads=num_threads,
            max_randoms=max_randoms,
        )

    # Source catalogues (one per tomographic bin, single-pass bucketed)
    src_rows = _bin_indices(sources["bin"], survey.n_source)
    src_cats = [
        treecorr.Catalog(
            ra=sources["ra"][rows],
            dec=sources["dec"][rows],
            g1=sources["e1"][rows],
            g2=sources["e2"][rows],
            w=sources["w"][rows],
            ra_units="deg",
            dec_units="deg",
        )
        for rows in src_rows
    ]

    # Lens catalogues (masked and region-weighted identically to harmonic fields)
    if lens_mask is not None:
        nside = hp.npix2nside(len(lens_mask))
        covered = (
            lens_mask[hp.ang2pix(nside, lenses["ra"], lenses["dec"], lonlat=True)] > 0
        )
    else:
        covered = np.ones(len(lenses["ra"]), dtype=bool)
    use_rw = bool(survey["lenses"].get("region_weights") and lens_mask is not None)
    area_cache = _region_area(survey, lens_mask) if use_rw else None
    lens_rows = _bin_indices(lenses["bin"], survey.n_lens, valid=covered)
    lens_cats = []
    for rows in lens_rows:
        ra, dec, w = lenses["ra"][rows], lenses["dec"][rows], lenses["w"][rows]
        if use_rw:
            w = w * region_weights(survey, ra, dec, w, lens_mask, _area=area_cache)
        lens_cats.append(
            treecorr.Catalog(ra=ra, dec=dec, w=w, ra_units="deg", dec_units="deg")
        )

    n_blk = len(survey.real_blocks)
    values = np.zeros((n_blk, n_th), dtype=float)
    theta = np.zeros((n_blk, n_th), dtype=float)
    npairs = np.zeros((n_blk, n_th), dtype=float)
    weight = np.zeros((n_blk, n_th), dtype=float)
    var_noise = np.zeros((n_blk, n_th), dtype=float)
    gammax = np.zeros((survey.n_lens * survey.n_source, n_th), dtype=float)

    # 1. Cosmic shear xi+, xi- (pair-major)
    idx = 0
    for i in range(survey.n_source):
        for j in range(i, survey.n_source):
            gg = treecorr.GGCorrelation(**kw_gg)
            if i == j:
                gg.process(src_cats[i])
            else:
                gg.process(src_cats[i], src_cats[j])
            mr = np.where(gg.npairs > 0, gg.meanr, rnom)
            for off, xi, var in ((0, gg.xip, gg.varxip), (1, gg.xim, gg.varxim)):
                values[idx + off] = xi
                theta[idx + off] = mr
                npairs[idx + off] = gg.npairs
                weight[idx + off] = gg.weight
                var_noise[idx + off] = var
            idx += 2

    # 2. Galaxy-galaxy lensing gamma_t (with optional random subtraction NG - RG)
    rg_list = []
    if subtract_randoms:
        for j in range(survey.n_source):
            rg = treecorr.NGCorrelation(**kw_ng)
            rg.process(rand_cat, src_cats[j])
            rg_list.append(rg)

    gx_idx = 0
    for i in range(survey.n_lens):
        for j in range(survey.n_source):
            ng = treecorr.NGCorrelation(**kw_ng)
            ng.process(lens_cats[i], src_cats[j])
            mr = np.where(ng.npairs > 0, ng.meanr, rnom)
            if subtract_randoms:
                values[idx] = ng.xi - rg_list[j].xi
                gammax[gx_idx] = ng.xi_im - rg_list[j].xi_im
                var_noise[idx] = ng.varxi + rg_list[j].varxi
            else:
                values[idx] = ng.xi
                gammax[gx_idx] = ng.xi_im
                var_noise[idx] = ng.varxi
            theta[idx] = mr
            npairs[idx] = ng.npairs
            weight[idx] = ng.weight
            idx += 1
            gx_idx += 1

    # 3. Galaxy angular clustering w(theta) via Landy-Szalay (DD - 2DR + RR) / RR
    for i in range(survey.n_lens):
        dd = treecorr.NNCorrelation(**kw_nn)
        dr = treecorr.NNCorrelation(**kw_nn)
        dd.process(lens_cats[i])
        dr.process(lens_cats[i], rand_cat)
        xi_w, var_w = dd.calculateXi(rr=rr_cache, dr=dr)
        mr = np.where(dd.npairs > 0, dd.meanr, rnom)
        values[idx] = xi_w
        theta[idx] = mr
        npairs[idx] = dd.npairs
        weight[idx] = dd.weight
        var_noise[idx] = var_w
        idx += 1

    return dict(
        values=values,
        theta=theta,
        theta_nom=rnom,
        npairs=npairs,
        weight=weight,
        var_noise=var_noise,
        gammax=gammax,
    )


def write_real_sacc(survey, meas, out, covariance=None, ssc=None, origin=""):
    """Save a real-space 3x2pt measurement dict (from :func:`measure_real`) and
    optional covariance (``gauss`` + ``ssc``) as an unblinded SACC at ``out``."""
    from sp_validation import blinding, sacc_io

    cov = None
    if covariance:
        cov = np.load(covariance)["gauss"]
        if ssc:
            cov = cov + np.load(ssc)["ssc"]
    meta = dict(origin=origin, space="real", estimator=__name__)
    s = survey.sacc_real(
        meas["values"],
        meas["theta"],
        cov=cov,
        metadata=meta,
        theta_nom=meas["theta_nom"],
        npairs=meas["npairs"],
        weight=meas["weight"],
    )
    sacc_io.save(s, out, blind=blinding.NONE)


def main(argv=None):
    import healpy as hp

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
    ap.add_argument("--covariance", help="the forecast's covariance npz")
    ap.add_argument("--ssc", help="the super-sample covariance npz")
    ap.add_argument("--bin-slop", type=float, default=0.1)
    ap.add_argument("--bin-slop-nn", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--max-randoms", type=int, default=None)
    ap.add_argument("--origin", default="catalogues")
    a = ap.parse_args(argv)
    survey = Survey.load(a.recipe, nz=a.nz, survey=a.survey)
    lens_mask = hp.read_map(a.lens_mask, dtype=np.float32)
    if a.space == "real":
        if not a.randoms:
            raise SystemExit("--randoms is required for --space real")
        meas = measure_real(
            survey,
            load(a.sources),
            load(a.lenses),
            load(a.randoms),
            lens_mask,
            bin_slop_gg=a.bin_slop,
            bin_slop_ng=a.bin_slop,
            bin_slop_nn=a.bin_slop_nn,
            num_threads=a.threads,
            max_randoms=a.max_randoms,
        )
        write_real_sacc(survey, meas, a.out, a.covariance, a.ssc, a.origin)
    else:
        f = fields(survey, load(a.sources), load(a.lenses), lens_mask)
        write_sacc(survey, f, a.out, a.covariance, a.ssc, a.origin)


if __name__ == "__main__":
    main()
