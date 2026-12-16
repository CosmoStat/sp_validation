"""Shear correlations that the noise of the PSF fits makes, predicted from the PSF stars.

ShapePipe fits a PSF model to the stars of each CCD of each exposure. The fit's
error is shared by all galaxies on the CCD, so pairs of galaxies measured on one
exposure correlate, equally in E and B. This module computes that correlation
from each exposure's stars: their positions, S/N and weights in the fit. Nothing
is fitted to galaxies.

The PSF model at x is a weighted sum of the stars' stamps, ``a(x)·stamps``, and
under ShapePipe's ``joint_stars`` a shift of its ellipticity too, ``b(x)·s`` with
``s`` the stars' ellipticities. Both weights follow from the stars' positions and
S/N (:data:`MODELS`). ``s`` at each star is the true PSF t plus

- ``white``, the pixel noise of the sky, and ``shot``, that of the star's photons,
  from the star's S/N;
- ``floor``, an error of its own that does not depend on S/N;

and the model's error at x is ``(a(x) + b(x))·s - t(x)``. The field t has
covariance C(r) = Σ A exp(-r/θ), plus six modes of each CCD's own (:data:`TRUTH`,
fitted to pairs of reserve stars on 40 patches of v2.1.0). What the model misses
of t is the fourth part, ``field``.

A galaxy turns the PSF's error into a shear error that depends on its size and on
the part: pixel noise in the PSF's wings moves a large galaxy and not the PSF's
ellipticity. ``KERNEL`` holds, for maps of each kind added to the PSF, the errors
of galaxies of every size T_galaxy/T_PSF, and of a star's own ellipticity, per unit
rms of the latter. They come from noise-free galaxies put through ShapePipe's
metacalibration and Gaussian fit.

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


def _unit_modes(stars):
    """Each CCD's six modes as unit vectors of all CCDs' modes."""
    n = 6 * len(stars)
    return {ccd: np.eye(n)[6 * i : 6 * i + 6] for i, (ccd, *_) in enumerate(stars)}


def fp_global(stars, fp_degree=6, lambda_lin=40.0, lambda_quad=120.0):
    """ShapePipe's ``fp_global`` regulariser as a matrix: the models' modes from the
    raw fits' modes, over all CCDs. ``stars`` lists ``(ccd, ψ, S/N)``, one per CCD."""
    from shapepipe.modules.psfex_reg_package import psfex_reg as reg

    raw = {ccd: modes[:, None] for ccd, modes in _unit_modes(stars).items()}
    prior = reg.fit_global_focal_plane_prior(
        raw, {ccd: len(snr) for ccd, _, snr in stars}, fp_degree=fp_degree
    )
    return np.concatenate(
        [
            reg.gram_ridge_regularize(
                raw[ccd], psi.T @ psi, prior[ccd], lambda_quad, lambda_lin
            )[:, 0]
            for ccd, psi, _ in stars
        ]
    )


def joint(stars):
    """The same for ShapePipe's ``joint`` estimate of all CCDs."""
    from shapepipe.modules.psfex_reg_package import psfex_reg as reg

    stamp = np.array([[1.0, -1.0], [-1.0, 1.0]])  # has an ellipticity's symmetry
    raw = {c: m[..., None, None] * stamp for c, m in _unit_modes(stars).items()}
    models = reg.fit_exposure_jointly(raw, {ccd: (p, s) for ccd, p, s in stars})
    return np.concatenate([models[ccd][..., 0, 0] for ccd, *_ in stars])


# ShapePipe's ``psfex_reg_prior``: the map of the raw fits' modes. ``joint_stars``
# is the joint estimate and the interpolation of the stars on top of it.
MODELS = {
    "raw": lambda stars: np.eye(6 * len(stars)),
    "fp_global": fp_global,
    "joint": joint,
    "joint_stars": joint,
}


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


class Kernel:
    """Shear errors of galaxies, by size, from a map added to the PSF, as a root of
    their covariance: ``root[part]`` is ``(size, rank)``, its last row the
    ellipticity of the map itself, of unit variance."""

    def __init__(self, path=KERNEL):
        with np.load(path) as z:
            self.log_size, root = z["log_size"], z["root"].astype(float)
        self.root = [r[:, r.any(0)] for r in root]

    def index(self, size):
        step = self.log_size[1] - self.log_size[0]
        i = np.rint((np.log(np.maximum(size, 1e-3)) - self.log_size[0]) / step)
        return np.clip(i, 0, len(self.log_size) - 1).astype(int)


def _distance(a, b):
    return np.sqrt(np.maximum(((a[:, None] - b[None]) ** 2).sum(-1), 0))


class Exposure:
    """The PSF models of one exposure.

    ``stars`` holds arrays ``ccd, x, y, snr, sky`` (``sky`` from :func:`sky_share`)
    and optionally ``fit``, False for reserve stars, which only ``joint_stars``
    uses. ``model`` is a key of :data:`MODELS`."""

    def __init__(self, stars, model="fp_global", truth=TRUTH, kernel=None):
        self.truth, self.model, self.kernel = truth, model, kernel or Kernel()
        self.ccd, self.snr = np.asarray(stars["ccd"], int), np.asarray(stars["snr"])
        self.uv, self.position = focal_plane(self.ccd, stars["x"], stars["y"])
        fit, sky = stars.get("fit", np.ones(len(self.ccd), bool)), stars["sky"]
        self.ccds = np.unique(self.ccd[fit])
        psi, raw, modes = (
            legendre(self.uv),
            np.zeros((6 * len(self.ccds), len(fit))),
            [],
        )
        # PSFEx's weight of a star, at a pixel of its core
        weight = self.snr**2 / (1 + (0.01 * 0.36 * self.snr) ** 2)
        for i, c in enumerate(self.ccds):
            m = np.flatnonzero(fit & (self.ccd == c))
            wpsi = (psi[m] * weight[m, None]).T
            raw[6 * i : 6 * i + 6, m] = np.linalg.solve(wpsi @ psi[m], wpsi)
            modes.append((int(c), psi[m], self.snr[m]))
        self.from_stars = MODELS[model](modes) @ raw
        self.rms = np.sqrt(
            (
                STAR_NOISE[0] ** 2 * sky / self.snr**2,
                STAR_NOISE[1] ** 2 * (1 - sky) / self.snr**2,
                np.full(len(fit), truth["floor"]),
            )
        )

    def _modes_at(self, ccd, uv):
        """Each place's six modes in its CCD's columns, zero on a CCD without a fit."""
        same = np.asarray(ccd)[:, None] == self.ccds
        return (same[..., None] * legendre(uv)[:, None]).reshape(len(uv), -1)

    def _interpolation(self, ccd, uv):
        """Weights of the stars' ellipticities in ShapePipe's ``star_field``: the
        stars less the exposure's mean PSF, interpolated, plus that mean."""
        from shapepipe.modules.psfex_reg_package import psfex_reg as reg
        from shapepipe.modules.psfex_reg_package import star_field

        centre = np.array([reg.ccd_center_fp(c) for c in range(40)])

        def points(ccd, uv):
            xy = centre[ccd] + uv * (reg.LX, reg.LY)
            return {
                "ccd": ccd,
                "xy": xy * star_field.ARCMIN,
                "modes": legendre(uv),
                "poly": reg.focal_plane_poly(*xy.T) * reg.JOINT_FP_RMS,
            }

        (weights,) = star_field.interpolate(
            points(self.ccd, self.uv),
            np.eye(len(self.ccd)),
            self.snr,
            [points(ccd, uv)],
            star_field.SCALES["shape"],
        )
        mean = self.from_stars[::6].mean(0)
        return weights + (1 - weights.sum(1))[:, None] * mean

    def maps(self, ccd, x, y, size=None):
        """The shear errors, per component, of galaxies of ``size`` (T_galaxy/T_PSF)
        on the exposure's CCDs as linear maps; without ``size``, the PSF's own
        ellipticity error.

        Returns ``noise, field, modes, response``: for each of white, shot and
        floor a ``(galaxy, k)`` map of k unit normals; the maps of t at the stars
        and of the CCDs' own modes; and the response to t at the galaxy."""
        ccd = np.asarray(ccd, int)
        uv, _ = focal_plane(ccd, x, y)
        psi = self._modes_at(ccd, uv)
        stamps = psi @ self.from_stars
        shift = np.zeros_like(stamps)
        if self.model == "joint_stars":
            shift = self._interpolation(ccd, uv) - stamps
        star = np.full(len(ccd), -1)
        index = star if size is None else self.kernel.index(size)
        response = self.kernel.root[2][index]
        noise = []
        for root, rms in zip(self.kernel.root, self.rms):
            terms = zip(root[index].T, root[-1])
            noise.append(
                np.hstack(
                    [
                        (stamps * g[:, None] + shift * response * s) * rms
                        for g, s in terms
                    ]
                )
            )
        field = response * (stamps + shift)
        modes = field @ self._modes_at(self.ccd, self.uv) - response * psi
        return noise, field, modes, response[:, 0]

    def field_covariance(self, a, b):
        """C(r) between two sets of positions."""
        r = _distance(a, b)
        return sum(v * np.exp(-r / t) for t, v in self.truth["field"].items())

    def covariance(self, ccd, x, y, size=None):
        """``(4, n, n)``: covariance per component of the errors of :meth:`maps`, by
        part, and the places' distances."""
        noise, field, modes, response = self.maps(ccd, x, y, size)
        _, position = focal_plane(ccd, x, y)
        cross = field @ self.field_covariance(self.position, position) * response
        out = [m @ m.T for m in noise]
        out.append(
            field @ self.field_covariance(self.position, self.position) @ field.T
            - cross
            - cross.T
            + np.outer(response, response) * self.field_covariance(position, position)
            + (modes * np.tile(self.truth["modes"], len(self.ccds))) @ modes.T
        )
        return np.array(out), _distance(position, position)

    def draw(self, ccd, x, y, rng, size=None, n=1):
        """``n`` realisations of the same errors, ``(4, n, galaxy, 2)``."""
        noise, field, modes, response = self.maps(ccd, x, y, size)
        places = np.vstack((self.position, focal_plane(ccd, x, y)[1]))
        cov = self.field_covariance(places, places)
        cov[np.diag_indices(len(cov))] *= 1 + 1e-6
        t = np.linalg.cholesky(cov) @ rng.normal(size=(len(cov), 2 * n))
        own = np.sqrt(np.tile(self.truth["modes"], len(self.ccds)))[:, None]
        nstar = len(self.position)
        out = [m @ rng.normal(size=(m.shape[1], 2 * n)) for m in noise]
        out.append(
            field @ t[:nstar]
            - response[:, None] * t[nstar:]
            + modes @ (own * rng.normal(size=(len(own), 2 * n)))
        )
        return np.moveaxis(np.reshape(out, (4, -1, n, 2)), 2, 1)


def exposure_pairs(exposure, galaxies, edges, nbins, rng, sample=2000):
    """Sums over pairs of one exposure's galaxies, estimated from ``sample`` of them.

    ``galaxies`` holds arrays ``ccd, x, y`` (detector pixels), ``w`` (the fit's
    weight in its galaxy's shape), ``size`` (T_galaxy/T_PSF) and ``bin`` (0 to
    ``nbins`` - 1); those on CCDs without a fit or with a negative bin are left
    out. Returns ``(2, nbins, nbins, theta, 5)``: pairs on one CCD and across CCDs;
    bin a <= bin b; the pair weight and the summed ``w w' ⟨γ·γ'⟩`` of each part.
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
    cov, r = exposure.covariance(g["ccd"], g["x"], g["y"], g["size"])
    i, j = np.triu_indices(n, 1)
    t = np.searchsorted(edges, r[i, j], side="right") - 1
    m = (t >= 0) & (t < ntheta)
    i, j, t = i[m], j[m], t[m]
    a, b = np.sort((g["bin"][i], g["bin"][j]), axis=0)
    cell = ((g["ccd"][i] != g["ccd"][j]) * nbins + a) * nbins + b
    cell = cell * ntheta + t
    w = g["w"][i] * g["w"][j] * len(keep) * (len(keep) - 1) / (n * (n - 1))
    values = [w, *(2 * w * c[i, j] for c in cov)]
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
