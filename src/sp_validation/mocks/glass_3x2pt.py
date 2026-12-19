"""GLASS 3x2pt mocks of a :class:`sp_validation.cloe.survey.Survey`: one sky per
seed, sampled as maps or as catalogues.

A sky is lognormal matter shells, every pair of shells correlated, combined
linearly into every field: the lens density contrast of each lens bin (linear
bias times the shells it spans, plus magnification by the shells in front) and
the convergence of each source bin (lensing through the shells in front, plus
NLA). :func:`sky` keeps each field as its harmonic coefficients to the survey's
``lmax``, so a field can be read anywhere on the sphere without a pixel window.

The sky is sampled in one of two ways.

- **Maps** (:func:`map_mock`), the forecast's mock: lens counts Poisson in
  pixels of the coverage maps, mean ``n b (1 + delta)`` clipped at zero; source
  shear on pixels with Gaussian shape noise; measured with the forecast's
  estimator (:mod:`sp_validation.cloe.covariance`). Cheap, and its windows and
  noise are the forecast's own.
- **Catalogues** (:func:`lenses`, :func:`sources`), the digital twin: sources
  are the real galaxies of the release (positions, weights, bins and the
  modulus of each calibrated shape, turned to a random angle) with the sky's
  shear composed onto them; lenses are a Poisson process of intensity
  ``n (1 + delta)`` clipped at zero times the lens coverage
  (:meth:`~sp_validation.cloe.survey.Survey.lens_footprint`) and times the
  sample's density step between imaging regions (``lenses.regions``), drawn
  by thinning; randoms follow the coverage. They are
  measured by the data's estimator (:mod:`sp_validation.measure_3x2pt`).
  Sources sit at real positions, so they do not cluster with the lenses: the
  catalogues carry no boost factor and no source magnification.

Three things the model of a mock must match (pando
``unions/first-3x2pt-chain-run-the/glass-lens-clustering-offsets``), each at the
percent level:

- CAMB's number-count shells are cold matter (CDM + baryons) while the theory's
  spectra are total matter: the shell spectra are rescaled by sqrt[r(k_i) r(k_j)],
  r = P_mm / P_cb at k = (l + 1/2) / chi(z_eff);
- the theory regrids n(z) with an Akima spline, so the mock does too;
- for thin overlapping shells the lognormal Gaussian-space spectra are not
  positive definite at some ell; their negative eigenvalues are clipped, and the
  mock's expectation is the spectra the clipped fields realise.

The cosmology, shells, shell spectra and lognormal generation are the GLASS
core of :mod:`sp_validation.mocks.glass`, configured by :func:`config`: the
survey's input cosmology by its ``As``, shells 0.01 wide in z (narrow lens bins
need them), Limber shell spectra, and every pair of shells correlated.

Lens fields are clipped where ``1 + delta`` is negative, so a lens spectrum
of the catalogues falls below the field spectrum the sky realises by up to 2%
at l = 2000 (the most biased bins); the expectation of the catalogue mocks is
the field spectra less that.

Steps, each reading the survey recipe and the products named (``COVARIANCE``
is the forecast's windows and noise, ``papers/tomographic/3x2pt/forecast.py``)::

    python -m sp_validation.mocks.glass_3x2pt shells RECIPE --out shells.npz
    python -m sp_validation.mocks.glass_3x2pt gls RECIPE --shells shells.npz \
        --covariance COVARIANCE --out gls.npz
    python -m sp_validation.mocks.glass_3x2pt mock RECIPE --shells shells.npz \
        --gls gls.npz --masks MASKS --covariance COVARIANCE --seeds 10 --out mocks.npz
    python -m sp_validation.mocks.glass_3x2pt sources RECIPE --catalogue CAL \
        --out sources.npz
    python -m sp_validation.mocks.glass_3x2pt lens-mask RECIPE --out lens_mask.fits
    python -m sp_validation.mocks.glass_3x2pt randoms RECIPE --out randoms.npz
    python -m sp_validation.mocks.glass_3x2pt vector RECIPE --shells shells.npz \
        --gls gls.npz --sources sources.npz --lens-mask lens_mask.fits --seed S \
        [--covariance COVARIANCE --ssc SSC] --out mock_S.sacc
    python -m sp_validation.mocks.glass_3x2pt ensemble RECIPE --shells shells.npz \
        --gls gls.npz --sources sources.npz --lens-mask lens_mask.fits \
        --seeds 1:100 --workers 8 --out ensemble.npz
    python -m sp_validation.mocks.glass_3x2pt catalogues RECIPE --shells shells.npz \
        --gls gls.npz --sources sources.npz --seed S --out sources_S.npz \
        --lenses-out lenses_S.npz

``mock`` writes the map mocks' bands of seeds 1 to ``--seeds`` with and without
noise, ``cl`` and ``cl_signal`` (n_seed, n_pair, n_band); :func:`as_sacc` puts
one seed's bands into the forecast's SACC. ``sources`` takes the real galaxies
from the calibrated catalogue (``CAL``, the release's tomographic sample, a
directory or its tar), each bin calibrated with its own response.
``lens-mask`` writes the lens coverage at ``mock.nside``, the mask the
estimator reads, and ``randoms`` ten points per lens following it. ``vector``
makes one seed's catalogues and writes their measured SACC, with windows and, when given, the forecast's
covariance; ``ensemble`` measures the catalogues of a range of seeds in memory
and writes their bands (``cl``, n_seed x n_pair x n_band) with the commit and
configuration that made them, ``--workers`` processes sharing the CPUs;
``catalogues`` writes one seed's source and lens catalogues in the
estimator's format. ``--nz``, ``--survey`` and ``--footprint`` name the
sources' n(z), survey statistics and footprint in place of the recipe's paths.
"""

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from .glass import (
    Cosmology_from_camb,
    GlassMockConfig,
    build_camb_params,
    build_shells,
    generate_matter,
    matter_shell_cls,
)

#: Triangular-window nodes of the shells: 0.01 wide to z = 0.75, 0.05 to 2.1.
ZNODES = np.r_[np.arange(0.0, 0.75, 0.01), np.arange(0.75, 2.10001, 0.05)]
#: Redshifts on which n(z) are regridded (Akima) and partitioned into shells.
Z_FINE = np.linspace(0.002, 2.1, 2500)


def config(survey, seed=0, nside=None):
    """The GLASS core's configuration of a survey's mock: its input cosmology
    with ``As`` as given, shells between :data:`ZNODES`, Limber spectra to the
    survey's ``lmax``, drawn at ``nside`` (the survey's by default)."""
    import camb

    c = survey["cosmology"]
    h = c["h"]
    neutrinos = camb.set_params(
        H0=100 * h, ombh2=c["ombh2"], omch2=c["omch2"], mnu=c["m_nu"]
    ).omeganu
    return GlassMockConfig(
        nside=nside or survey["nside"],
        harmonic_lmax=survey["lmax"],
        seed=seed,
        znodes=tuple(ZNODES),
        h=h,
        Om=(c["omch2"] + c["ombh2"]) / h**2 + neutrinos,
        Ob=c["ombh2"] / h**2,
        ns=c["n_s"],
        As=1e-10 * np.exp(c["logA"]),
        mnu=c["m_nu"],
        log_T_AGN=c["HMCode_logT_AGN"],
        kmax=50.0,
        limber=True,
    )


def spin_factor(lmax):
    """sqrt[(l+2)(l-1) / (l(l+1))]: shear E from convergence."""
    ell = np.arange(lmax + 1.0)
    return np.sqrt(
        np.clip((ell + 2) * (ell - 1), 0, None) / np.clip(ell * (ell + 1), 1, None)
    )


def mixing(survey, params, windows):
    """(n_field, n_shell): each field as a combination of the shell density
    contrasts: lens density b X + (5s - 2) X W (linear bias and magnification),
    source convergence X W + X F(z) (X the n(z) partition into shells, W GLASS's
    multi-plane lensing matrix, F the NLA factor with its (1 + z) power about the
    probe's pivot), times 1 + m. Each n(z) is shifted by its ``delta_z`` as the
    theory shifts it. The shells must reach the top of every n(z)."""
    import camb
    import glass
    from scipy.interpolate import Akima1DInterpolator

    cosmo = Cosmology_from_camb(params)
    zeff = np.array([w.zeff for w in windows])
    lin = camb.get_matter_power_interpolator(
        params, nonlinear=False, hubble_units=False, k_hunit=False, zmax=3, kmax=10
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
    nla = -c["A_IA"] * C1_RHO_CRIT * float(cosmo.Omega_m0) / growth(zeff)
    nla = nla * ((1 + zeff) / (1 + pivot)) ** c["eta_IA"]
    lensing = np.asarray(glass.multi_plane_matrix(windows, cosmo))
    out = np.zeros((len(survey.fields), len(windows)))
    for a, f in enumerate(survey.fields):
        nz = shifted(f)
        if np.any(nz[survey.z > ZNODES[-1]] > 0):
            raise ValueError(
                f"n(z) of {f} reaches above the top shell, z = {ZNODES[-1]}"
            )
        n = np.nan_to_num(Akima1DInterpolator(survey.z, nz)(Z_FINE))
        n[(Z_FINE < survey.z[0]) | (Z_FINE > survey.z[-1])] = 0
        x = np.asarray(glass.partition(Z_FINE, n / np.trapezoid(n, Z_FINE), windows))
        x = x / x.sum()
        if f[0] == "g":
            out[a] = truth[f"bias_{f[1:]}"] * x
            out[a] = out[a] + (5 * truth[f"mag_slope_{f[1:]}"] - 2) * (x @ lensing)
        else:
            out[a] = (1 + truth[f"m_{f[1:]}"]) * (x @ lensing + x * nla)
    return out, zeff


def shell_spectra(cfg, params, windows, zeff):
    """CAMB's shell spectra (GLASS order), rescaled from cold to total matter."""
    import camb

    lmax = cfg.lmax
    cls = np.array(matter_shell_cls(cfg, params, windows, limber=cfg.limber))
    kw = dict(nonlinear=True, hubble_units=False, k_hunit=False, zmax=3, kmax=50)
    kw["extrap_kmax"] = 1e4
    tot = camb.get_matter_power_interpolator(
        params, var1="delta_tot", var2="delta_tot", **kw
    )
    cold = camb.get_matter_power_interpolator(
        params, var1="delta_nonu", var2="delta_nonu", **kw
    )
    chi = camb.get_background(params).comoving_radial_distance(zeff)
    r = np.ones((lmax + 1, len(windows)))
    for s in range(len(windows)):
        k = (np.arange(1, lmax + 1) + 0.5) / chi[s]
        r[1:, s] = (tot.P([zeff[s]], k) / cold.P([zeff[s]], k)).ravel()
    r[0] = r[1]
    k = 0
    for i in range(len(windows)):
        for j in range(i, -1, -1):
            cls[k] = cls[k] * np.sqrt(r[:, i] * r[:, j])
            k += 1
    return cls


def field_spectra(survey, cls, mix):
    """(n_field, n_field, lmax + 1) spectra of the fields from shell spectra
    ``cls`` (GLASS order), shear legs with their spin factor."""
    import glass

    lmax, n = survey["lmax"], mix.shape[1]
    shell = np.zeros((lmax + 1, n, n))
    for k, (i, j, _) in enumerate(glass.fields.enumerate_spectra(list(cls))):
        shell[:, i, j] = shell[:, j, i] = cls[k][: lmax + 1]
    out = np.einsum("as,lst,bt->abl", mix, shell, mix, optimize=True)
    spin = np.array(
        [spin_factor(lmax) if f[0] == "l" else np.ones(lmax + 1) for f in survey.fields]
    )
    return out * spin[:, None] * spin[None]


def bands(survey, cl, op):
    """Bands of field spectra ``cl`` (n_field, n_field, lmax + 1) through ``op``."""
    index = {f: i for i, f in enumerate(survey.fields)}
    return np.array([o @ cl[index[a], index[b]] for o, (a, b) in zip(op, survey.pairs)])


# ---- the Gaussian-space spectra of the lognormal shells -------------------- #
_cls = None


def _solve(k):
    import glass

    t = glass.grf.Lognormal(1.0)
    cl = _cls[k]
    gl, _, info = glass.grf.solve(
        cl, t, t, pad=2 * len(cl), monopole=0.0 if cl[0] == 0 else None
    )
    return gl


def _realise(gl):
    import glass
    from transformcl import cltocorr, corrtocl

    t = glass.grf.Lognormal(1.0)
    corr = glass.grf.corr(t, t, cltocorr(np.pad(gl, (0, 2 * len(gl)))))
    return corrtocl(corr)[: len(gl)]


def gaussian_spectra(cls, processes):
    """The lognormal shells' Gaussian spectra, negative eigenvalues clipped per
    ell where they are not positive definite, and the spectra they realise."""
    import glass

    global _cls
    _cls = cls
    with mp.get_context("fork").Pool(processes) as pool:
        gls = np.array(pool.map(_solve, range(len(cls)), chunksize=8))
    n = glass.fields.nfields_from_nspectra(len(cls))

    def valid(spectra):
        try:
            for _ in glass.fields.iternorm(
                glass.fields.cls2cov(list(spectra), spectra.shape[1], n, n - 1)
            ):
                pass
            return True
        except ValueError:
            return False

    if not valid(gls):
        for rtol in (None, 1e-12, 1e-10, 1e-8, 1e-6):
            candidate = np.array(
                glass.regularized_spectra(list(gls), method="clip", rtol=rtol)
            )
            if valid(candidate):
                gls = candidate
                break
        else:
            raise ValueError("regularized Gaussian spectra are not positive definite")
    with mp.get_context("fork").Pool(processes) as pool:
        realised = np.array(pool.map(_realise, list(gls), chunksize=8))
    return gls, realised


# ---- one sky --------------------------------------------------------------- #
def sky(survey, gls, mix, seed):
    """(n_field, n_alm) harmonic coefficients of every field of seed ``seed``
    to the survey's ``lmax``: the lens density contrasts and the source
    convergences. The shells are drawn on HEALPix at ``mock.nside``, which must
    resolve ``lmax``."""
    import healpy as hp

    cfg = config(survey, seed, survey["mock"]["nside"])
    rng = np.random.default_rng(seed)
    fields = np.zeros((len(mix), hp.nside2npix(cfg.nside)))
    matter = generate_matter(cfg, build_shells(cfg), list(gls), ncorr=None, rng=rng)
    for s, delta in enumerate(matter):
        for a in np.flatnonzero(mix[:, s]):
            fields[a] += mix[a, s] * delta
    return np.array([hp.map2alm(f, lmax=survey["lmax"], iter=3) for f in fields])


# ---- maps ---------------------------------------------------------------------- #
def map_mock(survey, alms, masks, transform, noise, seed):
    """The bands (n_pair, n_band) of one sky sampled on the coverage maps, with
    and without noise; ``transform`` (n_pair, n_band, n_band) takes the coupled
    bandpowers to the forecast's (:func:`sp_validation.cloe.covariance.decoupling`)."""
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
    """The forecast's SACC (pairs in survey order, bands in order) holding the
    mock ``bands`` (n_pair, n_band): covariance, windows and n(z) unchanged."""
    from sp_validation import sacc_io

    s = forecast.copy()
    for point, value in zip(s.data, np.ravel(bands)):
        point.value = float(value)
    s.metadata["origin"] = origin
    s.metadata.pop(sacc_io.STAMP_KEY, None)
    return s


def as_sacc_real(forecast, values, origin, theta=None):
    """The real-space forecast SACC holding mock ``values`` ``(n_block, n_theta)``,
    optionally updating each point's ``theta`` tag to the measured ``meanr``."""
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
class _UniformSampler:
    """Reusable inverse-CDF sampler over a HEALPix (RING) coverage map."""

    def __init__(self, footprint):
        import healpy as hp

        self.nside = hp.npix2nside(len(footprint))
        inside = np.flatnonzero(footprint > 0)
        self.inside_nest = hp.ring2nest(self.nside, inside).astype(np.int64)
        cdf = np.cumsum(footprint[inside], dtype=np.float64)
        cdf /= cdf[-1]
        cdf[-1] = 1.0
        self.cdf = cdf

    def sample(self, n, rng, depth=6):
        import healpy as hp

        pick = np.searchsorted(self.cdf, rng.random(n), side="right")
        np.minimum(pick, len(self.inside_nest) - 1, out=pick)
        sub = self.inside_nest[pick] * 4**depth + rng.integers(0, 4**depth, n)
        return hp.pix2ang(self.nside * 2**depth, sub, nest=True, lonlat=True)


def uniform_points(footprint, n, rng, depth=6):
    """``(ra, dec)`` of ``n`` points of density proportional to a HEALPix (RING)
    coverage map: a pixel drawn with probability proportional to its coverage,
    then one of its 4^depth sub-pixels."""
    return _UniformSampler(footprint).sample(n, rng, depth=depth)


def lenses(survey, alms, footprint, seed):
    """One seed's lens catalogue: in each bin a Poisson process of intensity
    ``n (1 + delta)`` clipped at zero times the coverage ``footprint``, and
    times the bin's density in each imaging region over its mean where the
    recipe gives ``lenses.regions``; drawn by thinning candidates at ``c n``
    times the coverage, with ``c`` above the intensity's maximum. Also
    returns, per bin, the candidates where the intensity exceeded ``c``."""
    import healpy as hp

    from .painted import evaluate_alm

    rng = np.random.default_rng([seed, 1])
    area = float(np.sum(footprint, dtype=np.float64)) * hp.nside2pixarea(
        hp.npix2nside(len(footprint))
    )
    sampler = _UniformSampler(footprint)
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
        ra, dec = sampler.sample(n, rng)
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
    """Points following the lens coverage, ``mock.randoms_per_lens`` times the
    lens count."""
    rng = np.random.default_rng([seed, 2])
    n = int(survey["mock"]["randoms_per_lens"] * survey["lenses"]["count"])
    ra, dec = uniform_points(footprint, n, rng)
    return dict(ra=ra, dec=dec, w=np.ones(n, np.float32))


def source_galaxies(path, n_source):
    """The release's tomographic sample (``catalogs/calibrated``):
    ``ra, dec, e1, e2, w, bin`` of every galaxy in a bin, ``bin`` from 0 and
    each bin's shapes calibrated with its own response (cosmo_val's).

    Streams partitions with bounded concurrency directly into preallocated
    output arrays so peak RSS stays close to the final output while keeping
    parallel I/O throughput.
    """
    import os
    from concurrent.futures import ThreadPoolExecutor

    from sp_validation import io, response

    cols = ["RA", "Dec", "e1", "e2", "w_des", "TOM_BIN_ID"]
    record = io.read_record(path)
    r_global = np.asarray(record["R"], dtype=np.float64)
    r_bins = [
        response.sample_response(record, "TOM_BIN_ID", b)
        for b in range(1, n_source + 1)
    ]

    with io.Catalogue(path) as cat:
        views = list(cat.chunks.values())
        tom_all = cat.whole.read(["TOM_BIN_ID"])["TOM_BIN_ID"]
        keep_all = (tom_all >= 1) & (tom_all <= n_source)
        del tom_all

        offsets = []
        pos = 0
        row_start = 0
        for view in views:
            row_end = row_start + len(view)
            k = int(np.count_nonzero(keep_all[row_start:row_end]))
            offsets.append((view, pos, k))
            pos += k
            row_start = row_end
        del keep_all
        n_keep = pos

        ra = np.empty(n_keep, dtype=np.float64)
        dec = np.empty(n_keep, dtype=np.float64)
        e1 = np.empty(n_keep, dtype=np.float32)
        e2 = np.empty(n_keep, dtype=np.float32)
        w = np.empty(n_keep, dtype=np.float32)
        bins = np.empty(n_keep, dtype=np.int8)

        def _process_chunk(task):
            view, start, k = task
            if k == 0:
                return None
            chunk = view.read(cols)
            tom = np.asarray(chunk["TOM_BIN_ID"])
            keep = (tom >= 1) & (tom <= n_source)
            tom_k = tom[keep]
            end = start + k
            ra[start:end] = chunk["RA"][keep]
            dec[start:end] = chunk["Dec"][keep]
            w_k = np.asarray(chunk["w_des"][keep], dtype=np.float64)
            e1_k = np.asarray(chunk["e1"][keep], dtype=np.float64)
            e2_k = np.asarray(chunk["e2"][keep], dtype=np.float64)
            g1_k = np.empty(k, dtype=np.float64)
            g2_k = np.empty(k, dtype=np.float64)
            sw = np.zeros(n_source, dtype=np.float64)
            swg = np.zeros((n_source, 2), dtype=np.float64)
            for b in range(1, n_source + 1):
                m = tom_k == b
                if not np.any(m):
                    continue
                g = response.recalibrate(
                    np.vstack((e1_k[m], e2_k[m])), r_bins[b - 1], r_global
                )
                g1_k[m] = g[0]
                g2_k[m] = g[1]
                wb = w_k[m]
                sw[b - 1] = float(np.sum(wb, dtype=np.float64))
                swg[b - 1] = np.sum(g * wb, axis=1, dtype=np.float64)
            e1[start:end] = g1_k.astype(np.float32)
            e2[start:end] = g2_k.astype(np.float32)
            w[start:end] = w_k.astype(np.float32)
            bins[start:end] = (tom_k - 1).astype(np.int8)
            return sw, swg

        sum_w = np.zeros(n_source, dtype=np.float64)
        sum_wg = np.zeros((n_source, 2), dtype=np.float64)
        active = [t for t in offsets if t[2] > 0]
        if len(active) > 1 and cat.whole.concurrent:
            n_threads = min(8, len(os.sched_getaffinity(0)))
            with ThreadPoolExecutor(n_threads) as pool:
                for res in pool.map(_process_chunk, active):
                    if res is not None:
                        sum_w += res[0]
                        sum_wg += res[1]
        else:
            for task in active:
                res = _process_chunk(task)
                if res is not None:
                    sum_w += res[0]
                    sum_wg += res[1]

    for b in range(n_source):
        if sum_w[b] > 0.0:
            c = sum_wg[b] / sum_w[b]
            m = bins == b
            e1[m] -= np.float32(c[0])
            e2[m] -= np.float32(c[1])

    return dict(ra=ra, dec=dec, e1=e1, e2=e2, w=w, bin=bins)


def sources(survey, alms, galaxies, seed, block=8_000_000):
    """One seed's source catalogue: ``galaxies`` (:func:`source_galaxies`)
    with each shape turned to a random angle and the sky's shear of its bin
    composed onto it (:func:`sp_validation.mocks.painted.paint_shear`), in the
    data's convention: HEALPix (Q, U) is (-e1, e2)
    (:func:`sp_validation.measure_3x2pt.healpix_shear`)."""
    from .painted import evaluate_alm, paint_shear, shear_alm

    rng = np.random.default_rng([seed, 3])
    e1 = np.empty(len(galaxies["ra"]), np.float32)
    e2 = np.empty_like(e1)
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
    out = {k: galaxies[k] for k in ("ra", "dec", "w", "bin")}
    return dict(out, e1=e1, e2=e2)


def _threads():
    from .painted import default_threads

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
            **extra,
        ),
        default=str,
    )


def _seeds(text):
    lo, _, hi = text.partition(":")
    return np.arange(int(lo), int(hi or lo) + 1)


def catalogues(survey, gls, mix, galaxies, footprint, seed):
    """One seed's sky sampled as catalogues: ``(sources, lenses, over)``."""
    alms = sky(survey, gls, mix, seed)
    lens, over = lenses(survey, alms, footprint, seed)
    return sources(survey, alms, galaxies, seed), lens, over


def ensemble(survey, gls, mix, galaxies, lens_mask, seeds):
    """The catalogue mocks of ``seeds``, measured: bands (n_seed, n_pair,
    n_band), wall time a seed, and the lens candidates over the thinning bound."""
    from sp_validation import measure_3x2pt as m3

    footprint = survey.lens_footprint()
    cl, wall, over = [], [], []
    norm_vec = None
    for s in seeds:
        start = time.time()
        src, lens, n_over = catalogues(survey, gls, mix, galaxies, footprint, int(s))
        f = m3.fields(survey, src, lens, lens_mask)
        del src, lens
        if norm_vec is None:
            norm = m3.norms(survey, f)
            norm_vec = [norm[p] for p in survey.pairs]
        cl.append(m3.bands(survey, f, norm_vec))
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
    bin_slop=0.1,
    bin_slop_nn=0.0,
    num_threads=None,
    max_randoms=None,
):
    """The real-space catalogue mocks of ``seeds``, measured with TreeCorr on the
    exact same skies as :func:`ensemble`: ``values``, ``theta``, ``var_noise``,
    ``gammax``, ``wall``, ``over``."""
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
        src, lens, n_over = catalogues(survey, gls, mix, galaxies, footprint, int(s))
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
    """Run ``ensemble`` on ``workers`` slices of ``seeds`` as separate
    processes, each with its share of the CPUs, and merge their bands."""
    import os
    import subprocess
    import sys
    import tempfile

    threads = max(1, len(os.sched_getaffinity(0)) // workers)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    with tempfile.TemporaryDirectory(dir=Path(out).parent) as tmp:
        parts, procs = [], []
        for k, chunk in enumerate(np.array_split(seeds, workers)):
            if len(chunk) == 0:
                continue
            part = Path(tmp) / f"part{k}.npz"
            cmd = [sys.executable, "-m", "sp_validation.mocks.glass_3x2pt", *argv]
            cmd += ["--workers", "1"]
            cmd += ["--seeds", f"{chunk[0]}:{chunk[-1]}", "--out", str(part)]
            procs.append(subprocess.Popen(cmd, env=env))
            parts.append(part)
        if any(p.wait() for p in procs):
            raise RuntimeError("an ensemble worker failed")
        loaded = [np.load(p) for p in parts]
        merged = {k: np.concatenate([d[k] for d in loaded]) for k in keys}
        if "theta_nom" in loaded[0]:
            merged["theta_nom"] = loaded[0]["theta_nom"]
        return merged


def main(argv=None):
    import sys

    from sp_validation.cloe.survey import Survey

    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="python -m sp_validation.mocks.glass_3x2pt")
    ap.add_argument(
        "step",
        choices=(
            "shells",
            "gls",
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
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--processes", type=int, default=96)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--bin-slop", type=float, default=0.1)
    ap.add_argument("--max-randoms", type=int, default=None)
    a = ap.parse_args(argv)
    survey = Survey.load(a.recipe, nz=a.nz, survey=a.survey, footprint=a.footprint)
    if a.step == "shells":
        cfg = config(survey)
        params = build_camb_params(cfg)
        windows = build_shells(cfg)
        mix, zeff = mixing(survey, params, windows)
        cls = shell_spectra(cfg, params, windows, zeff)
        np.savez(a.out, cls=cls, mixing=mix, zeff=zeff)
        return
    if a.step == "gls":
        d = np.load(a.shells)
        gls, realised = gaussian_spectra(d["cls"], a.processes)
        cl = field_spectra(survey, realised, d["mixing"])
        op = np.load(a.covariance)["op"]
        np.savez(a.out, gls=gls, field_cl=cl, expectation=bands(survey, cl, op))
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
    if a.step == "mock":
        masks = dict(np.load(a.masks))
        cov = np.load(a.covariance)
        noise = dict(zip(survey.fields, cov["noise"]))
        seeds = np.arange(1, int(a.seeds) + 1)
        start = time.time()
        out = [
            map_mock(
                survey,
                sky(survey, gls, mix, int(s)),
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
            survey, gls, mix, galaxies, survey.lens_footprint(), a.seed
        )
        np.savez(a.lenses_out, **lens, over=over)
        np.savez(a.out, **src)
        return
    lens_mask = hp.read_map(a.lens_mask, dtype=np.float64)
    if a.step == "vector":
        src, lens, _ = catalogues(
            survey, gls, mix, galaxies, survey.lens_footprint(), a.seed
        )
        m3.write_sacc(
            survey,
            m3.fields(survey, src, lens, lens_mask),
            a.out,
            covariance=a.covariance,
            ssc=a.ssc,
            origin=f"GLASS 3x2pt catalogue mock, seed {a.seed}",
        )
        return
    if a.step == "vector-real":
        src, lens, _ = catalogues(
            survey, gls, mix, galaxies, survey.lens_footprint(), a.seed
        )
        meas = m3.measure_real(
            survey,
            src,
            lens,
            m3.load(a.randoms),
            lens_mask,
            bin_slop_gg=a.bin_slop,
            bin_slop_ng=a.bin_slop,
            bin_slop_nn=a.bin_slop,
            num_threads=_threads(),
            max_randoms=a.max_randoms,
        )
        m3.write_real_sacc(
            survey,
            meas,
            a.out,
            covariance=a.covariance,
            ssc=a.ssc,
            origin=f"GLASS 3x2pt real-space catalogue mock, seed {a.seed}",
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
                num_threads=_threads(),
                max_randoms=a.max_randoms,
            )
            out = dict(seeds=seeds, **out)
        np.savez(a.out, **out, manifest=manifest(survey, a.recipe, out["seeds"]))
        return
    if a.workers > 1:
        out = _parallel_ensemble(argv, seeds, a.workers, a.out)
    else:
        cl, wall, over = ensemble(survey, gls, mix, galaxies, lens_mask, seeds)
        out = dict(seeds=seeds, cl=cl, wall=wall, over=over)
    np.savez(a.out, **out, manifest=manifest(survey, a.recipe, out["seeds"]))


if __name__ == "__main__":
    main()
