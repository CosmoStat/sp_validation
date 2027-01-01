"""Narcissus 3x2pt mocks of a :class:`sp_validation.cloe.survey.Survey`: one sky
per seed, sampled as maps or as catalogues.

A sky is correlated lognormal total-matter (``delta_tot``) shells from
``narcissus``, combined linearly into every field: the lens density contrast of
each lens bin (linear bias times the shells it spans, plus magnification by the
shells in front) and the convergence of each source bin (lensing through the
shells in front via 16-node Born quadrature, plus NLA). :func:`sky` streams the
shells on an oversampled Gauss-Legendre grid (``gl_oversample=1.5``) directly
into each field's harmonic coefficients to the survey's ``lmax`` with exact
single-pass SHT analysis, so fields carry zero pixel window and support both
CPU (``ducc0``) and GPU (zero-dependency NVRTC CUDA) via ``device="auto"``.

Steps, each reading the survey recipe and the products named::

    python -m sp_validation.mocks.threextwopt shells RECIPE --out shells.npz
    python -m sp_validation.mocks.threextwopt gls RECIPE --shells shells.npz \
        --covariance COVARIANCE --out gls.npz
    python -m sp_validation.mocks.threextwopt mock RECIPE --shells shells.npz \
        --gls gls.npz --masks MASKS --covariance COVARIANCE --seeds 10 --out mocks.npz
    python -m sp_validation.mocks.threextwopt sources RECIPE [--catalogue CAL] \
        --out sources.npz
    python -m sp_validation.mocks.threextwopt lens-mask RECIPE --out lens_mask.fits
    python -m sp_validation.mocks.threextwopt randoms RECIPE --out randoms.npz
    python -m sp_validation.mocks.threextwopt vector RECIPE --shells shells.npz \
        --gls gls.npz --sources sources.npz --lens-mask lens_mask.fits --seed S \
        [--covariance COVARIANCE --ssc SSC] --out mock_S.sacc
    python -m sp_validation.mocks.threextwopt ensemble RECIPE --shells shells.npz \
        --gls gls.npz --sources sources.npz --lens-mask lens_mask.fits \
        --seeds 1:100 --workers 8 --out ensemble.npz
    python -m sp_validation.mocks.threextwopt catalogues RECIPE --shells shells.npz \
        --gls gls.npz --sources sources.npz --seed S --out sources_S.npz \
        --lenses-out lenses_S.npz

``sources`` takes the galaxies whose shapes the mocks rotate from a release's
calibrated catalogue or, without ``--catalogue``, draws them from the survey's
own numbers (:func:`drawn_galaxies`): each bin's ``n_eff`` uniform over the
source footprint with Gaussian shapes of its ``sigma_e``. Drawn galaxies have
no depth variation and unit weights.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from .lightcone import (
    MockConfig,
    born_matrix,
    build_camb_params,
    build_shells,
    clip_gaussian_spectra,
    default_threads,
    matter_shell_cls,
    realised_spectra,
    shell_weights,
    solve_gaussian_spectra,
    stream_projected_alms,
)

#: Triangular-window nodes of the shells: 0.01 wide to z = 0.75, 0.05 to 2.1.
ZNODES = np.r_[np.arange(0.0, 0.75, 0.01), np.arange(0.75, 2.10001, 0.05)]


def shell_nodes(survey):
    """The shells' redshift nodes: the recipe's ``mock.znodes``, or :data:`ZNODES`,
    continued in steps of 0.1 to ``mock.z_max`` where the recipe gives it."""
    mock = survey.recipe.get("mock", {})
    more = np.arange(ZNODES[-1] + 0.1, mock.get("z_max", 0) + 0.01, 0.1)
    return np.asarray(mock.get("znodes", np.r_[ZNODES, more]), float)


def fine_redshifts(top):
    """The redshifts up to ``top`` on which n(z) are regridded (Akima) and partitioned
    into shells, about 8e-4 apart."""
    return np.linspace(0.002, top, max(2500, round(2500 * top / ZNODES[-1])))


def config(survey, seed=0, nside=None, *, device="auto"):
    """Mock configuration for a survey: input cosmology by ``As``, shells
    between :func:`shell_nodes`, exact ``delta_tot`` Limber spectra to ``lmax``."""
    import camb

    c = survey["cosmology"]
    h = c["h"]
    neutrinos = camb.set_params(
        H0=100 * h, ombh2=c["ombh2"], omch2=c["omch2"], mnu=c["m_nu"]
    ).omeganu
    return MockConfig(
        nside=nside or survey["nside"],
        harmonic_lmax=survey["lmax"],
        seed=seed,
        znodes=tuple(shell_nodes(survey)),
        h=h,
        Om=(c["omch2"] + c["ombh2"]) / h**2 + neutrinos,
        Ob=c["ombh2"] / h**2,
        ns=c["n_s"],
        As=1e-10 * np.exp(c["logA"]),
        mnu=c["m_nu"],
        log_T_AGN=c["HMCode_logT_AGN"],
        kmax=50.0,
        target="delta_tot",
        grid="gl",
        gl_oversample=1.5,
        device=device,
        limber=True,
    )


def spin_factor(lmax):
    """sqrt[(l+2)(l-1) / (l(l+1))]: shear E from convergence."""
    ell = np.arange(lmax + 1.0)
    return np.sqrt(
        np.clip((ell + 2) * (ell - 1), 0, None) / np.clip(ell * (ell + 1), 1, None)
    )


def mixing(survey, params, windows, *, quadrature: bool = True):
    """``(n_field, n_shell)`` linear projection from matter shells to survey fields.

    Lens rows carry ``b * X + (5s - 2) * (X @ W)`` (linear bias + magnification);
    source rows carry ``(1 + m) * (X @ W + X * F_NLA)`` where ``W`` is the
    ``narcissus`` Born matrix and ``X`` is the ``n(z)`` shell partition shifted
    by each bin's ``delta_z`` via ``NzShiftModel``.
    """
    import camb
    from scipy.interpolate import Akima1DInterpolator

    zeff = np.array([float(w.zeff) for w in windows], dtype=np.float64)
    top = shell_nodes(survey)[-1]
    lin = camb.get_matter_power_interpolator(
        params,
        nonlinear=False,
        hubble_units=False,
        k_hunit=False,
        zmax=max(3, top),
        kmax=10,
    )

    def growth(z):
        p = lin.P(np.atleast_1d(z), [1e-4]).ravel()
        return np.sqrt(p / lin.P([0.0], [1e-4]).ravel())

    from sp_validation.cloe.systematics import NzShiftModel
    from sp_validation.cloe.theory import C1_RHO_CRIT

    truth = survey.truth
    shifts = NzShiftModel(
        survey.fields, {f: (survey.z, n) for f, n in survey.nz.items()}, survey.z
    )

    def shifted(f):
        dz = truth[f"delta_z_{survey.label(f)[0]}_{f[1:]}"]
        if dz == 0:
            return survey.nz[f]
        i = survey.fields.index(f)
        return np.asarray(shifts.shift_one(shifts.nz[i], shifts.nz_mean[i], dz, 1.0)[0])

    c, pivot = survey["cosmology"], survey["probe"]["ia_z_pivot"]
    nla = -c["A_IA"] * C1_RHO_CRIT * float(params.omegam) / growth(zeff)
    nla = nla * ((1 + zeff) / (1 + pivot)) ** c["eta_IA"]
    lensing = born_matrix(params, windows, quadrature=quadrature)
    z_fine = fine_redshifts(top)
    out = np.zeros((len(survey.fields), len(windows)), dtype=np.float64)
    for a, f in enumerate(survey.fields):
        nz = shifted(f)
        if np.any(nz[survey.z > top] > 0):
            raise ValueError(f"n(z) of {f} reaches above the top shell, z = {top}")
        n = np.nan_to_num(Akima1DInterpolator(survey.z, nz)(z_fine))
        n[(z_fine < survey.z[0]) | (z_fine > survey.z[-1])] = 0
        x = shell_weights(z_fine, n / np.trapezoid(n, z_fine), windows)
        x = x / x.sum()
        if f[0] == "g":
            out[a] = truth[f"bias_{f[1:]}"] * x
            out[a] = out[a] + (5 * truth[f"mag_slope_{f[1:]}"] - 2) * (x @ lensing)
        else:
            out[a] = (1 + truth[f"m_{f[1:]}"]) * (x @ lensing + x * nla)
    return out, zeff


def shell_spectra(cfg, params, windows, zeff=None):
    """Exact total-matter ``(S, S, lmax + 1)`` CAMB shell spectra via ``narcissus``."""
    del zeff
    return matter_shell_cls(cfg, params, windows, limber=cfg.limber, target=cfg.target)


def field_spectra(survey, cls, mix):
    """``(n_field, n_field, lmax + 1)`` field spectra from symmetric ``(S, S, nl)`` shell spectra."""
    lmax = survey["lmax"]
    shell = np.asarray(cls, dtype=np.float64)[:, :, : lmax + 1]
    out = np.einsum("as,stl,bt->abl", mix, shell, mix, optimize=True)
    spin = np.array(
        [spin_factor(lmax) if f[0] == "l" else np.ones(lmax + 1) for f in survey.fields]
    )
    return out * spin[:, None] * spin[None]


def clip_ratio(survey, gls, mix, seeds=range(8), **sky_kw):
    """``{"g<i>_g<i>": (lmax + 1,)}``: the spectrum of each lens bin's galaxy density on
    a full sky, clipped at zero as :func:`lenses` draws from it and over its mean, over
    that of the field itself; the mean over ``seeds``. The nearest bin's ratio scatters
    by 0.3% between skies, the others' by 0.1%."""
    import healpy as hp

    nside, lmax = survey["mock"]["nside"], survey["lmax"]
    out = {f"{f}_{f}": [] for f in survey.fields if f[0] == "g"}
    for seed in seeds:
        for alm, f in zip(sky(survey, gls, mix, seed, **sky_kw), survey.fields):
            if f[0] == "g":
                mu = 1 + hp.alm2map(alm, nside, lmax=lmax)
                clipped = np.clip(mu, 0, None)
                whole, cut = (
                    hp.anafast(m, lmax=lmax, iter=0, use_pixel_weights=False)
                    for m in (mu, clipped / clipped.mean())
                )
                out[f"{f}_{f}"].append(cut / whole)
    return {k: np.mean(v, axis=0) for k, v in out.items()}


def bands(survey, cl, op):
    """Bands of field spectra ``cl`` ``(n_field, n_field, lmax + 1)`` through ``op``."""
    index = {f: i for i, f in enumerate(survey.fields)}
    return np.array([o @ cl[index[a], index[b]] for o, (a, b) in zip(op, survey.pairs)])


def gaussian_spectra(cls, processes=1, *, device="auto"):
    """Solve lognormal Gaussian spectra via ``narcissus``, clip negative eigenvalues per ell,
    and return ``(gls, realised)`` as symmetric ``(S, S, nl)`` arrays."""
    cls_arr = np.asarray(cls, dtype=np.float64)
    gls = solve_gaussian_spectra(cls_arr, ncorr=None, workers=processes, device=device)
    gls = clip_gaussian_spectra(gls, rtol=1e-12, workers=processes, device=device)
    realised = realised_spectra(gls, ncorr=None, workers=processes, device=device)
    return gls, realised


def sky(
    survey,
    gls,
    mix,
    seed,
    *,
    grid: str = "gl",
    gl_oversample: float = 1.5,
    ncorr: int | None = None,
    dtype=np.float64,
    nthreads: int | None = None,
    device: str = "auto",
):
    """``(n_field, n_alm)`` harmonic coefficients of every field of ``seed`` to ``lmax``.

    Streams correlated lognormal matter shells on an oversampled Gauss-Legendre
    grid (``gl_oversample=1.5`` default) directly into all survey fields and
    runs exact single-pass analysis, with zero pixel window.
    """
    return stream_projected_alms(
        gls,
        mix,
        seed=seed,
        lmax=survey["lmax"],
        nside=survey["mock"]["nside"],
        ncorr=ncorr,
        grid=grid,
        gl_oversample=gl_oversample,
        dtype=dtype,
        nthreads=default_threads() if nthreads is None else nthreads,
        device=device,
    )


# ---- maps ---------------------------------------------------------------------- #
def map_mock(survey, alms, masks, transform, noise, seed):
    """The bands ``(n_pair, n_band)`` of one sky sampled on the coverage maps, with
    and without noise."""
    import healpy as hp
    import pymaster as nmt

    from .painted import shear_alm

    rng = np.random.default_rng([seed, 4])
    nside, lmax = survey["nside"], survey["lmax"]
    pix = hp.nside2pixarea(nside)
    maps = {}
    for alm, f in zip(alms, survey.fields):
        w = masks[f[0]]
        inside = w > 0
        if f[0] == "g":
            nbar = survey.density(f) * pix
            mu = np.clip(1 + hp.alm2map(alm, nside, lmax=lmax), 0, None)
            count = rng.poisson(nbar * w * mu)
            noisy = np.zeros_like(w)
            noisy[inside] = count[inside] / (nbar * w[inside]) - 1
            maps[f] = dict(noisy=[noisy], signal=[np.where(inside, mu - 1, 0.0)])
        else:
            e = shear_alm(alm)
            q, u = hp.alm2map_spin([e, 0 * e], nside, 2, lmax)
            sd = np.zeros_like(w)
            sd[inside] = np.sqrt(
                survey.variance(f) / (survey.density(f) * pix * w[inside])
            )
            noisy = [x + sd * rng.standard_normal(len(w)) for x in (q, u)]
            maps[f] = dict(noisy=noisy, signal=[q, u])
    means = {(x, y): float(np.mean(masks[x] * masks[y])) for x in masks for y in masks}
    lm = min(2 * lmax, 3 * nside - 1)
    B = survey.binning
    out = {}
    for kind in ("noisy", "signal"):
        nmt_fields = {
            f: nmt.NmtField(
                masks[f[0]],
                maps[f][kind],
                spin=2 if f[0] == "l" else 0,
                lmax=lmax,
                lmax_mask=lm,
            )
            for f in survey.fields
        }
        x = []
        for a, b in survey.pairs:
            cl = nmt.compute_coupled_cell(nmt_fields[a], nmt_fields[b])[0]
            bias = noise[a] if (a == b and kind == "noisy") else 0.0
            x.append(B @ cl[: lmax + 1] / means[a[0], b[0]] - bias)
        out[kind] = np.einsum("pab,pb->pa", transform, np.array(x))
    return out["noisy"], out["signal"]


def as_sacc(forecast, bands, origin):
    """The forecast's SACC holding mock ``bands`` ``(n_pair, n_band)``."""
    from sp_validation import sacc_io

    s = forecast.copy()
    for point, value in zip(s.data, np.ravel(bands)):
        point.value = float(value)
    s.metadata["origin"] = origin
    s.metadata.pop(sacc_io.STAMP_KEY, None)
    return s


def as_sacc_real(forecast, values, origin, theta=None):
    """The real-space forecast SACC holding mock ``values`` ``(n_block, n_theta)``."""
    from sp_validation import sacc_io

    s = forecast.copy()
    flat_v = np.ravel(values)
    flat_th = None if theta is None else np.ravel(theta)
    for idx, point in enumerate(s.data):
        point.value = float(flat_v[idx])
        if flat_th is not None:
            point.tags["theta"] = float(flat_th[idx])
    s.metadata["origin"] = origin
    s.metadata.pop(sacc_io.STAMP_KEY, None)
    return s


# ---- catalogues ---------------------------------------------------------------- #
def uniform_points(footprint, n, rng, depth=6):
    """``(ra, dec)`` of ``n`` points with density proportional to a RING coverage map."""
    import healpy as hp

    nside = hp.npix2nside(len(footprint))
    inside = np.flatnonzero(footprint > 0)
    p = footprint[inside].astype(np.float64)
    parent = hp.ring2nest(nside, rng.choice(inside, n, p=p / p.sum()))
    sub = parent.astype(np.int64) * 4**depth + rng.integers(0, 4**depth, n)
    return hp.pix2ang(nside * 2**depth, sub, nest=True, lonlat=True)


def lenses(survey, alms, footprint, seed):
    """One seed's lens catalogue drawn by exact off-grid Poisson thinning."""
    import healpy as hp

    from .painted import evaluate_alm

    rng = np.random.default_rng([seed, 1])
    area = np.sum(footprint) * hp.nside2pixarea(hp.npix2nside(len(footprint)))
    regions = survey["lenses"].get("regions")
    out = dict(ra=[], dec=[], bin=[])
    over = []
    for alm, f in zip(alms, survey.fields):
        if f[0] != "g":
            continue
        step = np.ones(1) if regions is None else np.asarray(regions[int(f[1:])])
        top = (
            1.2
            * step.max()
            * (1 + hp.alm2map(alm, survey["mock"]["nside"], lmax=survey["lmax"]).max())
        )
        n = rng.poisson(top * survey.density(f) * area)
        ra, dec = uniform_points(footprint, n, rng)
        mu = 1 + evaluate_alm(alm[None], ra, dec, nthreads=_threads())[0]
        if regions is not None:
            mu = mu * step[_region(survey, ra, dec)]
        keep = rng.uniform(0, top, n) < mu
        over.append(int(np.sum(mu > top)))
        out["ra"].append(ra[keep])
        out["dec"].append(dec[keep])
        out["bin"].append(np.full(keep.sum(), int(f[1:]), np.int8))
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["w"] = np.ones(len(out["ra"]), np.float32)
    return out, np.array(over)


def _region(survey, ra, dec):
    import healpy as hp

    regions = survey.lens_regions
    return regions[hp.ang2pix(hp.npix2nside(len(regions)), ra, dec, lonlat=True)]


def randoms(survey, footprint, seed=0):
    """Points following the lens coverage, ``mock.randoms_per_lens`` times lens count."""
    rng = np.random.default_rng([seed, 2])
    n = int(survey["mock"]["randoms_per_lens"] * survey["lenses"]["count"])
    ra, dec = uniform_points(footprint, n, rng)
    return dict(ra=ra, dec=dec, w=np.ones(n, np.float32))


def source_galaxies(path, n_source):
    """The release's tomographic sample calibrated per bin with its own response.
    These are real shapes: they declare no blind, so
    :mod:`sp_validation.measure_3x2pt` refuses them until :func:`sources` has
    rotated them."""
    from sp_validation import io, response

    weight = io.weight_column(path)
    record = io.read_record(path)
    cells_rec = record["bins"]["records"]["1"].get("cells") or record.get("cells")
    by_cells = cells_rec is not None
    by_shares = by_cells and "g_share_edges" in cells_rec
    columns = ["RA", "Dec", "e1", "e2", weight, "TOM_BIN_ID"]
    rows = io.read_catalogue(
        path,
        columns=columns
        + ["T_PSF_FIT"] * by_cells
        + ["G_SHARE", "Z_FITTED"] * by_shares,
    )
    tom = np.asarray(rows["TOM_BIN_ID"])
    keep = (tom >= 1) & (tom <= n_source)
    rows, tom = rows[keep], tom[keep]
    e = np.array([rows["e1"], rows["e2"]], float)
    w = np.asarray(rows[weight], float)
    for b in range(1, n_source + 1):
        m = tom == b
        psf_area = np.asarray(rows["T_PSF_FIT"])[m] if by_cells else None
        g_share = np.asarray(rows["G_SHARE"])[m] if by_shares else None
        z_fitted = np.asarray(rows["Z_FITTED"])[m] if by_shares else None
        rb = response.sample_response(
            record, "TOM_BIN_ID", b, psf_area, g_share, z_fitted
        )
        applied = (
            response.sample_response(record, None, None, psf_area, g_share, z_fitted)
            if "cells" in record
            else np.array(record["R"])
        )
        e[:, m] = response.calibrated_shear(e[:, m], w[m], rb, applied)
    return dict(
        ra=np.asarray(rows["RA"], float),
        dec=np.asarray(rows["Dec"], float),
        e1=e[0].astype(np.float32),
        e2=e[1].astype(np.float32),
        w=w.astype(np.float32),
        bin=(tom - 1).astype(np.int8),
    )


def drawn_galaxies(survey, footprint, seed=0):
    """Source galaxies from the survey's numbers alone, laid out as
    :func:`source_galaxies`: each bin's effective density uniform over the source
    ``footprint``, unit weights, Gaussian shapes of its ``sigma_e``."""
    import healpy as hp

    rng = np.random.default_rng([seed, 6])
    area = np.sum(footprint) * hp.nside2pixarea(hp.npix2nside(len(footprint)))
    out = {k: [] for k in ("ra", "dec", "e1", "e2", "w", "bin")}
    for i in range(survey.n_source):
        n = rng.poisson(survey.density(f"l{i}") * area)
        ra, dec = uniform_points(footprint, n, rng)
        e = survey.sigma_e[i] * rng.standard_normal((2, n), dtype=np.float32)
        columns = (ra, dec, *e, np.ones(n, np.float32), np.full(n, i, np.int8))
        for k, x in zip(out, columns):
            out[k].append(x)
    return {k: np.concatenate(v) for k, v in out.items()}


def sources(survey, alms, galaxies, seed, block=8_000_000):
    """One seed's source catalogue painted with exact off-grid shear, declared
    ``blind: none``: each galaxy's own shape is turned by a random angle.
    ``g1, g2`` are the shear each was given."""
    from .painted import evaluate_alm, paint_shear, shear_alm

    rng = np.random.default_rng([seed, 3])
    e1 = np.empty(len(galaxies["ra"]), np.float32)
    e2, true1, true2 = (np.empty_like(e1) for _ in range(3))
    index = {f: i for i, f in enumerate(survey.fields)}
    for i in range(survey.n_source):
        rows = np.flatnonzero(galaxies["bin"] == i)
        e = shear_alm(alms[index[f"l{i}"]])
        eb = np.stack([e, np.zeros_like(e)])
        for start in range(0, len(rows), block):
            r = rows[start : start + block]
            g1, g2 = evaluate_alm(
                eb, galaxies["ra"][r], galaxies["dec"][r], nthreads=_threads()
            )
            p = paint_shear(
                galaxies["e1"][r],
                galaxies["e2"][r],
                (np.zeros(len(r)), g1, g2),
                rng,
            )
            e1[r], e2[r] = p["e1"], p["e2"]
            true1[r], true2[r] = p["g1_true"], p["g2_true"]
    out = {k: galaxies[k] for k in ("ra", "dec", "w", "bin")}
    return dict(out, e1=e1, e2=e2, g1=true1, g2=true2, blind="none")


def declare(sources, blind):
    """A drawn sky's ``sources`` declared to ``blind`` (a name or a record's path),
    to rehearse a blinded measurement."""
    from sp_validation.blinding import name_of

    return dict(sources, blind=name_of(blind))


def _threads():
    return default_threads()


def manifest(survey, recipe, seeds, **extra):
    """What made an ensemble: commit, recipe, seeds."""
    import json
    import subprocess

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return json.dumps(
        dict(
            commit=commit,
            recipe=str(recipe),
            survey=survey.recipe,
            seeds=[int(s) for s in seeds],
            engine="narcissus",
            **extra,
        ),
        default=str,
    )


def _seeds(text):
    lo, _, hi = text.partition(":")
    return np.arange(int(lo), int(hi or lo) + 1)


def catalogues(survey, gls, mix, galaxies, footprint, seed, **sky_kwargs):
    """One seed's sky sampled as catalogues: ``(sources, lenses, over)``."""
    alms = sky(survey, gls, mix, seed, **sky_kwargs)
    lens, over = lenses(survey, alms, footprint, seed)
    return sources(survey, alms, galaxies, seed), lens, over


def ensemble(survey, gls, mix, galaxies, lens_mask, seeds, **sky_kwargs):
    """The harmonic catalogue mocks of ``seeds``, measured in memory."""
    from sp_validation import measure_3x2pt as m3

    footprint = survey.lens_footprint()
    cl, wall, over = [], [], []
    for s in seeds:
        start = time.time()
        src, lens, n_over = catalogues(
            survey, gls, mix, galaxies, footprint, int(s), **sky_kwargs
        )
        f = m3.fields(survey, src, lens, lens_mask)
        close = m3.close_pairs(survey, src)
        del src, lens
        norm = m3.norms(survey, f)
        cl.append(m3.bands(survey, f, [norm[p] for p in survey.pairs], close))
        wall.append(time.time() - start)
        over.append(n_over)
        print(f"seed {s}: {wall[-1]:.0f} s", flush=True)
    return np.array(cl), np.array(wall), np.array(over)


def ensemble_real(
    survey,
    gls,
    mix,
    galaxies,
    lens_mask,
    randoms_dict,
    seeds,
    *,
    bin_slop=None,
    bin_slop_nn=None,
    num_threads=None,
    max_randoms=None,
    **sky_kwargs,
):
    """The real-space catalogue mocks of ``seeds``, measured with TreeCorr."""
    from sp_validation import measure_3x2pt as m3

    footprint = survey.lens_footprint()
    rand_cat, rr_cache = m3.prepare_real_randoms(
        survey,
        randoms_dict,
        bin_slop=bin_slop_nn,
        num_threads=num_threads,
        max_randoms=max_randoms,
    )
    vals, thetas, vnoise, gxs, wall, over = [], [], [], [], [], []
    for s in seeds:
        start = time.time()
        src, lens, n_over = catalogues(
            survey, gls, mix, galaxies, footprint, int(s), **sky_kwargs
        )
        meas = m3.measure_real(
            survey,
            src,
            lens,
            lens_mask=lens_mask,
            bin_slop_gg=bin_slop,
            bin_slop_ng=bin_slop,
            bin_slop_nn=bin_slop_nn,
            num_threads=num_threads,
            rand_cat=rand_cat,
            rr_cache=rr_cache,
        )
        del src, lens
        vals.append(meas["values"])
        thetas.append(meas["theta"])
        vnoise.append(meas["var_noise"])
        gxs.append(meas["gammax"])
        wall.append(time.time() - start)
        over.append(n_over)
        print(f"real seed {s}: {wall[-1]:.0f} s", flush=True)
    return dict(
        values=np.array(vals),
        theta=np.array(thetas),
        theta_nom=survey.theta_nom,
        var_noise=np.array(vnoise),
        gammax=np.array(gxs),
        wall=np.array(wall),
        over=np.array(over),
    )


def _parallel_ensemble(argv, seeds, workers, out, keys=("seeds", "cl", "wall", "over")):
    """Run ``ensemble`` on ``workers`` slices of ``seeds`` as separate processes."""
    import os
    import subprocess
    import sys
    import tempfile

    from sp_validation import measure_3x2pt as m3

    threads = max(1, len(os.sched_getaffinity(0)) // workers)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    with tempfile.TemporaryDirectory(dir=Path(out).parent) as tmp:
        parts, procs = [], []
        for k, chunk in enumerate(np.array_split(seeds, workers)):
            if len(chunk) == 0:
                continue
            part = Path(tmp) / f"part{k}.npz"
            cmd = [sys.executable, "-m", "sp_validation.mocks.threextwopt", *argv]
            cmd += ["--workers", "1"]
            cmd += ["--seeds", f"{chunk[0]}:{chunk[-1]}", "--out", str(part)]
            procs.append(subprocess.Popen(cmd, env=env))
            parts.append(part)
        if any(p.wait() for p in procs):
            raise RuntimeError("an ensemble worker failed")
        loaded = [m3.load(p) for p in parts]
        merged = {k: np.concatenate([d[k] for d in loaded]) for k in keys}
        if "theta_nom" in loaded[0]:
            merged["theta_nom"] = loaded[0]["theta_nom"]
        return merged


def main(argv=None):
    import sys

    from sp_validation.cloe.survey import Survey

    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="python -m sp_validation.mocks.threextwopt")
    ap.add_argument(
        "step",
        choices=(
            "shells",
            "gls",
            "clip",
            "mock",
            "sources",
            "lens-mask",
            "randoms",
            "catalogues",
            "vector",
            "vector-real",
            "ensemble",
            "ensemble-real",
        ),
    )
    ap.add_argument("recipe")
    ap.add_argument("--out", type=Path, required=True)
    for name in (
        "nz",
        "survey",
        "footprint",
        "shells",
        "gls",
        "masks",
        "covariance",
        "ssc",
        "catalogue",
        "sources",
        "lens_mask",
        "randoms",
        "lenses_out",
    ):
        ap.add_argument(f"--{name.replace('_', '-')}", dest=name)
    ap.add_argument("--model", help="a variation in the recipe's `models`")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--processes", type=int, default=96)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "gpu"))
    ap.add_argument("--bin-slop", type=float)
    ap.add_argument("--bin-slop-nn", type=float)
    ap.add_argument("--max-randoms", type=int, default=None)
    ap.add_argument(
        "--blind", default="none", help="catalogues: the throwaway blind they declare"
    )
    a = ap.parse_args(argv)
    survey = Survey.load(
        a.recipe, a.model, nz=a.nz, survey=a.survey, footprint=a.footprint
    )
    if a.step == "shells":
        cfg = config(survey, device=a.device)
        params = build_camb_params(cfg)
        windows = build_shells(cfg)
        mix, zeff = mixing(survey, params, windows)
        cls = shell_spectra(cfg, params, windows, zeff)
        np.savez(a.out, cls=cls, mixing=mix, zeff=zeff)
        return
    if a.step == "gls":
        d = np.load(a.shells)
        gls, realised = gaussian_spectra(d["cls"], a.processes, device=a.device)
        cl = field_spectra(survey, realised, d["mixing"])
        op = np.load(a.covariance)["op"]
        np.savez(a.out, gls=gls, field_cl=cl, expectation=bands(survey, cl, op))
        return
    if a.step == "sources" and not a.catalogue:
        import healpy as hp

        footprint = hp.read_map(survey["sources"]["footprint"], dtype=np.float32)
        np.savez(a.out, **drawn_galaxies(survey, footprint))
        return
    if a.step == "sources":
        from sp_validation import bundle

        with bundle.reading(a.catalogue) as d:
            path = d / "catalogs" / "calibrated" if (d / "catalogs").is_dir() else d
            np.savez(a.out, **source_galaxies(path, survey.n_source))
        return
    if a.step == "lens-mask":
        import healpy as hp

        mask = hp.ud_grade(survey.lens_footprint(), survey["mock"]["nside"])
        hp.write_map(a.out, mask.astype(float), dtype=np.float64, overwrite=True)
        return
    if a.step == "randoms":
        np.savez(a.out, **randoms(survey, survey.lens_footprint()))
        return
    gls, mix = np.load(a.gls)["gls"], np.load(a.shells)["mixing"]
    sky_kw = dict(device=a.device)
    if a.step == "clip":
        np.savez(a.out, **clip_ratio(survey, gls, mix, **sky_kw))
        return
    if a.step == "mock":
        masks = dict(np.load(a.masks))
        cov = np.load(a.covariance)
        noise = dict(zip(survey.fields, cov["noise"]))
        seeds = np.arange(1, int(a.seeds) + 1)
        start = time.time()
        out = [
            map_mock(
                survey,
                sky(survey, gls, mix, int(s), **sky_kw),
                masks,
                cov["transform"],
                noise,
                int(s),
            )
            for s in seeds
        ]
        np.savez(
            a.out,
            seeds=seeds,
            cl=np.array([noisy for noisy, _ in out]),
            cl_signal=np.array([signal for _, signal in out]),
            wall=time.time() - start,
        )
        return
    import healpy as hp

    from sp_validation import measure_3x2pt as m3

    galaxies = m3.load(a.sources)
    if a.step == "catalogues":
        src, lens, over = catalogues(
            survey, gls, mix, galaxies, survey.lens_footprint(), a.seed, **sky_kw
        )
        np.savez(a.lenses_out, **lens, over=over)
        np.savez(a.out, **declare(src, a.blind))
        return
    lens_mask = hp.read_map(a.lens_mask, dtype=np.float64)
    if a.step in ("vector", "vector-real"):
        from sp_validation import blinding

        src, lens, _ = catalogues(
            survey, gls, mix, galaxies, survey.lens_footprint(), a.seed, **sky_kw
        )
        real = {}
        if a.step == "vector-real":
            real = dict(
                randoms=m3.load(a.randoms),
                bin_slop_gg=a.bin_slop,
                bin_slop_ng=a.bin_slop,
                bin_slop_nn=a.bin_slop_nn,
                num_threads=_threads(),
                max_randoms=a.max_randoms,
            )
        m3.write_vector(
            survey,
            src,
            lens,
            lens_mask,
            a.out,
            blind=blinding.NONE,
            space="real" if real else "harmonic",
            covariance=a.covariance,
            ssc=a.ssc,
            origin=f"Narcissus 3x2pt catalogue mock, seed {a.seed}",
            **real,
        )
        return
    seeds = _seeds(a.seeds)
    if a.step == "ensemble-real":
        if a.workers > 1:
            out = _parallel_ensemble(
                argv,
                seeds,
                a.workers,
                a.out,
                keys=(
                    "seeds",
                    "values",
                    "theta",
                    "var_noise",
                    "gammax",
                    "wall",
                    "over",
                ),
            )
        else:
            out = ensemble_real(
                survey,
                gls,
                mix,
                galaxies,
                lens_mask,
                m3.load(a.randoms),
                seeds,
                bin_slop=a.bin_slop,
                bin_slop_nn=a.bin_slop_nn,
                num_threads=_threads(),
                max_randoms=a.max_randoms,
                **sky_kw,
            )
            out = dict(seeds=seeds, **out)
        np.savez(a.out, **out, manifest=manifest(survey, a.recipe, out["seeds"]))
        return
    if a.workers > 1:
        out = _parallel_ensemble(argv, seeds, a.workers, a.out)
    else:
        cl, wall, over = ensemble(
            survey, gls, mix, galaxies, lens_mask, seeds, **sky_kw
        )
        out = dict(seeds=seeds, cl=cl, wall=wall, over=over)
    np.savez(a.out, **out, manifest=manifest(survey, a.recipe, out["seeds"]))


if __name__ == "__main__":
    main()
