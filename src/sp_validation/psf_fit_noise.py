"""Shear correlations that the noise of the PSF fits makes, predicted from the PSF stars.

ShapePipe fits a PSF model to the stars of each CCD of each exposure. The fit's
error is shared by all galaxies on the CCD, so pairs of galaxies measured on one
exposure correlate, equally in E and B. This module computes that correlation
from each exposure's stars: their positions, S/N and weights in the fit. Nothing
is fitted to galaxies.

The PSF model's ellipticity at x is ``a(x)·s``: ``s`` the stars' ellipticities,
``a(x) = ψ(x) M H`` with ψ the six Legendre modes of the fit, H its least squares
and M the regulariser's linear map over the exposure's CCDs (:func:`focal_plane_map`).
Its error is ``a(x)·s - t(x)``, t the true PSF, and ``s`` at each star is t plus

- ``white``, the pixel noise of the sky, and ``shot``, that of the star's photons,
  from the star's S/N;
- ``floor``, an error of its own that does not depend on S/N.

The field t has covariance C(r) = Σ A exp(-r/θ), plus six modes of each CCD's own
(:data:`TRUTH`, fitted to pairs of reserve stars on 40 patches of v2.1.0). It is
the fourth part, ``field``.

A galaxy turns the PSF's error into a shear error that depends on its size and on
the part: pixel noise in the PSF's wings moves a large galaxy and not the PSF's
ellipticity. ``KERNEL`` holds the covariance of the errors of two galaxies of
sizes s and s' (T_galaxy/T_PSF) per unit variance of PSF ellipticity, from noise-free
galaxies put through ShapePipe's metacalibration and Gaussian fit.

:func:`exposure_pairs` sums the predicted product of shear errors over a random
sample of one exposure's galaxies; :func:`template` adds the exposures and divides
by the catalogue's pair weight. The result is ξ₊; ξ₋ is zero.
"""

from pathlib import Path

import numpy as np

PARTS = ("white", "shot", "floor", "field")
KERNEL = Path(__file__).with_name("psf_fit_noise_kernel.npz")
PIXEL = 0.187 / 60  # arcmin

# Variances per ellipticity component: a star's floor, the field's A (θ in
# arcmin), and a CCD's own modes 1, u, v, u², uv, v².
TRUTH = {
    "floor": 1.411e-5,
    "field": {0.5: 3.01e-6, 16.0: 3.846e-5},
    "modes": (0.0, 0.0, 1.484e-6, 0.0, 4.04e-7, 2.05e-7),
}
# HSM ellipticity error of a star times its S/N, for sky and for photon noise.
STAR_NOISE = (1.07, 0.72)

# MegaCam's focal plane in detector pixels, as ShapePipe's psfex_reg has it.
HALF = np.array([1024.0, 2306.0])
CENTRE = np.array([1024.5, 2306.5])


def _ccd_centre(ccd):
    x_gap, y_gap = 2048 + 70.0, 4612 + 425.0
    if ccd < 36:
        return (ccd % 9 - 4) * x_gap, (1 - ccd // 9) * y_gap
    return (-5 if ccd in (36, 38) else 5) * x_gap, (0 if ccd < 38 else -1) * y_gap


CCD_CENTRES = np.array([_ccd_centre(c) for c in range(40)])


def focal_plane(ccd, x, y):
    """``(u, v)`` in [-1, 1] on the CCD, in the focal plane's orientation, and the
    focal-plane position in arcmin, of detector pixels ``x, y``."""
    ccd = np.asarray(ccd, int)
    flip = np.where((ccd < 18) | (ccd == 36) | (ccd == 37), -1.0, 1.0)
    uv = flip[:, None] * (np.column_stack((x, y)) - CENTRE) / HALF
    return uv, (CCD_CENTRES[ccd] + uv * HALF) * PIXEL


def legendre(uv):
    """The six orthonormal Legendre modes of degree <= 2 at ``uv``."""
    u, v = uv.T
    s3, s5 = np.sqrt(3), np.sqrt(5) / 2
    return np.column_stack(
        (
            np.ones_like(u),
            s3 * u,
            s3 * v,
            s5 * (3 * u**2 - 1),
            3 * u * v,
            s5 * (3 * v**2 - 1),
        )
    )


def focal_plane_map(stars, fp_degree=6, lambda_lin=40.0, lambda_quad=120.0):
    """ShapePipe's ``fp_global`` regulariser as a matrix: the models' modes from the
    raw fits' modes, over all CCDs. ``stars`` is a list of ``(ccd, ψ)``, one per
    CCD. Needs ShapePipe, whose own functions it applies to unit vectors."""
    from shapepipe.modules.psfex_reg_package import psfex_reg as reg

    n = len(stars)
    raw = {c: np.eye(6 * n)[6 * i : 6 * i + 6, None] for i, (c, _) in enumerate(stars)}
    prior = reg.fit_global_focal_plane_prior(
        raw, {c: len(psi) for c, psi in stars}, fp_degree=fp_degree
    )
    return np.concatenate(
        [
            reg.gram_ridge_regularize(
                raw[c], psi.T @ psi, prior[c], lambda_quad, lambda_lin
            )[:, 0]
            for c, psi in stars
        ]
    )


def sky_share(mag, snr):
    """Share of each star's 1/SNR² that is sky, from the relation of S/N and
    magnitude of one exposure's stars, 1/SNR² = a/F + b/F²."""
    flux = 10 ** (-0.4 * (np.asarray(mag) - 20))
    design = np.column_stack((1 / flux, 1 / flux**2)) * np.asarray(snr)[:, None] ** 2
    use = np.ones(len(flux), bool)
    for _ in range(5):
        a, b = np.linalg.lstsq(design[use], np.ones(use.sum()), rcond=None)[0]
        if b < 0:
            a, b = 1 / design[use, 0].mean(), 0.0
        elif a < 0:
            a, b = 0.0, 1 / design[use, 1].mean()
        use = np.abs(design @ (a, b) - 1) < 0.5
    return design[:, 1] * b / (design @ (a, b))


def _distance(a, b):
    return np.sqrt(np.maximum(((a[:, None] - b[None]) ** 2).sum(-1), 0))


def _field(r, truth):
    return sum(a * np.exp(-r / t) for t, a in truth["field"].items())


class Exposure:
    """The PSF fits of one exposure: ``stars`` holds arrays ``ccd, x, y, snr, sky``
    of the stars of the fit (``sky`` from :func:`sky_share`). ``model_map`` takes
    the list of ``(ccd, ψ)`` and returns M; None is PSFEx's fits as they are."""

    def __init__(self, stars, model_map=focal_plane_map, truth=TRUTH):
        self.truth = truth
        ccd = np.asarray(stars["ccd"], int)
        self.ccds = np.unique(ccd)
        uv, self.position = focal_plane(ccd, stars["x"], stars["y"])
        psi, snr, sky = legendre(uv), np.asarray(stars["snr"]), np.asarray(stars["sky"])
        n = 6 * len(self.ccds)
        fit, modes = np.zeros((n, len(ccd))), []
        # PSFEx's weight of a star, at a pixel of its core
        weight = snr**2 / (1 + (0.01 * 0.36 * snr) ** 2)
        for i, c in enumerate(self.ccds):
            m = np.flatnonzero(ccd == c)
            wpsi = (psi[m] * weight[m, None]).T
            fit[6 * i : 6 * i + 6, m] = np.linalg.solve(wpsi @ psi[m], wpsi)
            modes.append((int(c), psi[m]))
        regulariser = np.eye(n) if model_map is None else model_map(modes)
        self.from_stars = regulariser @ fit
        self.from_modes = regulariser - np.eye(n)
        self.variance = (
            STAR_NOISE[0] ** 2 * sky / snr**2,
            STAR_NOISE[1] ** 2 * (1 - sky) / snr**2,
            np.full(len(snr), truth["floor"]),
        )

    def _modes_at(self, ccd, x, y):
        uv, position = focal_plane(ccd, x, y)
        out = np.zeros((len(uv), 6 * len(self.ccds)))
        column = 6 * np.searchsorted(self.ccds, ccd)[:, None] + np.arange(6)
        np.put_along_axis(out, column, legendre(uv), 1)
        return out, position

    def covariance(self, ccd, x, y):
        """``(4, n, n)``: covariance per component of the PSF ellipticity's error
        at n places on the exposure's CCDs, by part, and their distances."""
        psi, position = self._modes_at(ccd, x, y)
        a = psi @ self.from_stars
        out = [(a * v) @ a.T for v in self.variance]
        cross = a @ _field(_distance(self.position, position), self.truth)
        r = _distance(position, position)
        b = psi @ self.from_modes
        out.append(
            a @ _field(_distance(self.position, self.position), self.truth) @ a.T
            - cross
            - cross.T
            + _field(r, self.truth)
            + (b * np.tile(self.truth["modes"], len(self.ccds))) @ b.T
        )
        return np.array(out), r

    def draw(self, ccd, x, y, rng, size=1):
        """``size`` realisations of the same error, ``(4, size, n, 2)``."""
        psi, position = self._modes_at(ccd, x, y)
        a, b = psi @ self.from_stars, psi @ self.from_modes
        (n, nstar), nmode = a.shape, b.shape[1]

        def normal(k):
            return rng.normal(size=(k, 2 * size))

        out = [a @ (np.sqrt(v)[:, None] * normal(nstar)) for v in self.variance]
        places = np.vstack((self.position, position))
        cov = _field(_distance(places, places), self.truth)
        root = np.linalg.cholesky(cov + 1e-6 * cov[0, 0] * np.eye(len(cov)))
        t = root @ normal(len(cov))
        own = np.sqrt(np.tile(self.truth["modes"], len(self.ccds)))[:, None]
        out.append(a @ t[:nstar] - t[nstar:] + b @ (own * normal(nmode)))
        return np.moveaxis(np.reshape(out, (4, n, size, 2)), 2, 1)


class Kernel:
    """Covariance of two galaxies' shear errors per unit variance of PSF
    ellipticity, by part and size."""

    def __init__(self, path=KERNEL):
        with np.load(path) as z:
            self.log_size, self.table = z["log_size"], z["kernel"]

    def index(self, size):
        step = self.log_size[1] - self.log_size[0]
        i = np.rint((np.log(np.maximum(size, 1e-3)) - self.log_size[0]) / step)
        return np.clip(i, 0, len(self.log_size) - 1).astype(int)

    def __call__(self, part, i, j):
        return self.table[min(PARTS.index(part), 2)][np.ix_(i, j)]


def exposure_pairs(exposure, galaxies, edges, nbins, kernel, rng, sample=2000):
    """Sums over pairs of one exposure's galaxies, estimated from ``sample`` of them.

    ``galaxies`` holds arrays ``ccd, x, y`` (detector pixels), ``w`` (the fit's
    weight in its galaxy's shape), ``size`` (T_galaxy/T_PSF) and ``bin`` (0 to
    ``nbins`` - 1); those on CCDs without a fit or with a negative bin are left out. Returns ``(2, nbins,
    nbins, theta, 5)``: pairs on one CCD and across CCDs; bin a <= bin b; the pair
    weight and the summed ``w w' ⟨γ·γ'⟩`` of each part.
    """
    ntheta = len(edges) - 1
    out = np.zeros((2, nbins, nbins, ntheta, 5))
    keep = np.isin(galaxies["ccd"], exposure.ccds) & (galaxies["bin"] >= 0)
    keep = np.flatnonzero(keep)
    if len(keep) < 2:
        return out
    pick = rng.permutation(keep)[:sample]
    g = {k: np.asarray(v)[pick] for k, v in galaxies.items()}
    n = len(pick)
    cov, r = exposure.covariance(g["ccd"], g["x"], g["y"])
    i, j = np.triu_indices(n, 1)
    t = np.searchsorted(edges, r[i, j], side="right") - 1
    m = (t >= 0) & (t < ntheta)
    i, j, t = i[m], j[m], t[m]
    a, b = np.sort((g["bin"][i], g["bin"][j]), axis=0)
    cell = ((g["ccd"][i] != g["ccd"][j]) * nbins + a) * nbins + b
    cell = cell * ntheta + t
    w = g["w"][i] * g["w"][j] * len(keep) * (len(keep) - 1) / (n * (n - 1))
    size = kernel.index(g["size"])
    values = [w]
    for part, c in zip(PARTS, cov):
        values.append(2 * w * (c * kernel(part, size, size))[i, j])
    flat = [np.bincount(cell, v, 2 * nbins**2 * ntheta) for v in values]
    return np.stack(flat, -1).reshape(out.shape)


def template(sums, total_weight):
    """ξ₊ that the PSF fits' noise adds, ``(2, nbins, nbins, theta, 4)`` (one CCD,
    across CCDs; by part), from the exposures' added :func:`exposure_pairs` and the
    catalogue's pair weight ``(nbins, nbins, theta)`` of the coadded shapes, each
    pair counted once. ξ₋ of the template is zero."""
    return np.divide(
        sums[..., 1:],
        total_weight[None, ..., None],
        out=np.zeros_like(sums[..., 1:]),
        where=total_weight[None, ..., None] > 0,
    )
