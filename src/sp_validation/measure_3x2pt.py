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
        --lens-mask M --blind none [--covariance C --ssc X] --out vector.sacc

Catalogues are npz files of arrays: sources ``ra, dec, e1, e2, w, bin, blind``
(bin 0..n_source-1, shears calibrated), lenses ``ra, dec, w, bin``. The lens mask is
a HEALPix coverage map; its resolution sets ``lmax_mask`` for every field.

Every source catalogue carries ``blind``: the name of the blind its signal is
measured under, ``none`` for mocks and public data. Measuring takes that name
(``--blind``) and stops when it is not the catalogue's or the catalogue has
none (:func:`expect_blind`), so real galaxies declared to a blind cannot be
measured without it. :func:`write_vector`, which the command line calls, adds
the blind's shift (:func:`sp_validation.blinding.conceal`) before it writes.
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


def expect_blind(sources, blind):
    """Stop unless ``sources`` declares the blind named ``blind``."""
    declared = str(sources["blind"]) if "blind" in sources else None
    if declared != blind:
        raise ValueError(
            f"the source catalogue declares blind {declared!r}, not {blind!r}; its "
            "`blind` entry names the blind it must be measured under"
        )


def named_blind(name):
    """The blind ``name``: ``none``, a record's path, or a name in the
    registry (``paths.blinds`` of the catalogue config)."""
    from sp_validation import blinding
    from sp_validation.data_roots import load_yaml

    if name.endswith(".blind.json"):
        blind = blinding.Blind(blinding.name_of(name), Path(name))
    else:
        blind = blinding.open_blind(name, load_yaml(blinding.REPO_CAT_CONFIG))
    if blind.path is not None and "schema" not in blind.record():
        raise blinding.BlindingError(
            f"blind {blind.name} shifts cosmic shear only; a 3x2pt vector needs one "
            "whose record holds a posterior draw (python -m sp_validation.blinding init)"
        )
    return blind


def fields(survey, sources, lenses, lens_mask, blind="none"):
    """{field: NaMaster catalogue field} of every tracer of ``survey``, from
    sources declared to ``blind``."""
    expect_blind(sources, blind)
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
    **real,
):
    """Measure the catalogues in ``space`` and save the vector at ``out``,
    concealed under ``blind`` (a :class:`sp_validation.blinding.Blind`), with
    the covariance (npz ``gauss``, plus ``ssc``) when given. ``real`` goes to
    :func:`measure_real`. The recipe's ``lenses.w_correction`` and
    ``lenses.cl_correction`` are added to the clustering. Returns the SACC as written: the measured signal of a
    blinded catalogue stays inside this function."""
    from sp_validation import sacc_io
    from sp_validation.cloe.covariance import total

    cov = None
    if covariance:
        cov = total(covariance, ssc)
    meta = dict(origin=origin, estimator=__name__)
    lens = survey["lenses"]
    if space == "real":
        m = measure_real(
            survey, sources, lenses, lens_mask=lens_mask, blind=blind.name, **real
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
    else:
        f = fields(survey, sources, lenses, lens_mask, blind.name)
        op, norm = windows(survey, f)
        x = bands(survey, f, norm)
        if "cl_correction" in lens:
            ell = np.arange(survey["lmax"] + 1)
            for k, (a, b) in enumerate(survey.pairs):
                if a == b and a[0] == "g":
                    x[k] += op[k] @ _column(lens["cl_correction"], a, ell)
        s = survey.sacc(x, op, cov, dict(meta, bandpowers="coupled"))
    return sacc_io.save(s, out, blind=blind)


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
    blind="none",
):
    """Measure real-space 3x2pt (``xi_+, xi_-, gamma_t, w(theta)``) on catalogues
    with TreeCorr in :attr:`Survey.real_blocks` order, from sources declared to
    ``blind``.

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

    expect_blind(sources, blind)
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

    # Source catalogues (one per tomographic bin)
    src_cats = []
    for i in range(survey.n_source):
        rows = sources["bin"] == i
        src_cats.append(
            treecorr.Catalog(
                ra=sources["ra"][rows],
                dec=sources["dec"][rows],
                g1=sources["e1"][rows],
                g2=sources["e2"][rows],
                w=sources["w"][rows],
                ra_units="deg",
                dec_units="deg",
            )
        )

    # Lens catalogues (masked and region-weighted identically to harmonic fields)
    if lens_mask is not None:
        nside = hp.npix2nside(len(lens_mask))
        covered = (
            lens_mask[hp.ang2pix(nside, lenses["ra"], lenses["dec"], lonlat=True)] > 0
        )
    else:
        covered = np.ones(len(lenses["ra"]), dtype=bool)
    use_rw = bool(survey["lenses"].get("region_weights") and lens_mask is not None)
    lens_cats = []
    for i in range(survey.n_lens):
        rows = (lenses["bin"] == i) & covered
        ra, dec, w = lenses["ra"][rows], lenses["dec"][rows], lenses["w"][rows]
        if use_rw:
            w = w * region_weights(survey, ra, dec, w, lens_mask)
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
    ap.add_argument(
        "--blind",
        required=True,
        help="none, a blind's name in the registry, or a record's path",
    )
    a = ap.parse_args(argv)
    survey = Survey.load(a.recipe, nz=a.nz, survey=a.survey)
    lens_mask = hp.read_map(a.lens_mask, dtype=np.float64)
    real = {}
    if a.space == "real":
        if not a.randoms:
            raise SystemExit("--randoms is required for --space real")
        real = dict(
            randoms=load(a.randoms),
            bin_slop_gg=a.bin_slop,
            bin_slop_ng=a.bin_slop,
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
        blind=named_blind(a.blind),
        space=a.space,
        covariance=a.covariance,
        ssc=a.ssc,
        origin=a.origin,
        **real,
    )


if __name__ == "__main__":
    main()
