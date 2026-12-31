"""Covariance of a :class:`~.survey.Survey`'s 3x2pt vector, in harmonic and in
real space: Gaussian, super-sample and connected non-Gaussian terms.

Every estimator here is a linear map of coupled pseudo-spectra of the
mask-weighted fields. A bandpower is the mean of the pseudo-spectrum over the
band over the estimator's normalisation (<W_a W_b> for maps), less the noise
bias on autos; it is not decoupled, so its expectation is the true C_ell through
the window :func:`operators`, B @ M_ab / <W_a W_b>, with M_ab the EE coupling
matrix of the two masks. (:func:`decoupling` maps coupled bandpowers to decoupled
ones.) A pair-count correlation function is the Legendre transform of the
pseudo-spectrum over that of the masks: the sum over pairs of the weighted
fields over the sum over pairs of the weights. The two spaces therefore share
one Gaussian covariance, :func:`_wick`, and differ in the rows applied to the
pseudo-spectra.

Gaussian term. In the improved narrow-kernel approximation (iNKA, Garcia-Garcia
et al. 2019) the pseudo-spectra of ab and cd have covariance T(ac, bd) +
T(ad, bc), with

    T(ac, bd)_ll' = sum over legs (P, u) of ac and (Q, v) of bd of
                    Xi(P, Q)_ll' (u_l v_l' + v_l u_l') / 2.

A leg of a two-point function is a window and a spectrum: the signal on the
product of the two masks with its coupled spectrum over the mask mean; on an
auto also the noise, white, on its variance map (Nicola et al. 2021). Xi is the
coupling matrix of the two windows over 2l' + 1, and is never built. With omega
the correlation function of the windows (:class:`Geometry`),

    Xi_ll' = 1/2 int dx omega(x) d^l_st(x) d^l'_st(x),

so the covariance of two rows r, r' is a one-dimensional integral over the
transforms of r u and r' v. In real space the noise-noise part is the pair count
in each bin, exactly diagonal, and is written down as such (or taken from the
measurement's own pairs).

Non-Gaussian terms, :func:`non_gaussian`: Limber integrals of the halo model's
super-sample response (linear lens bias, with the counter-term of densities
measured against the survey's own mean) and of its matter trispectrum, with
every kernel of a tracer, magnification and alignments among them.
"""

import itertools
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

import ducc0
import numpy as np
from threadpoolctl import threadpool_limits

from . import operators as ops

#: Supported non-Gaussian covariance terms in :func:`non_gaussian`.
NON_GAUSSIAN_TERMS = ("ssc", "cng")


def _spin(field):
    return 2 if field[0] == "l" else 0


def _kernels(s, t):
    """The Wigner indices (m, n) whose d^l_mn products average to the parity-even
    coupling of a spin-``s`` with a spin-``t`` leg."""
    return [(2, 2), (2, -2)] if s == t == 2 else [(max(s, t), min(s, t))]


class Geometry:
    """Correlation functions of mask products, at the quadrature nodes that make
    every coupling to ``lmax`` exact.

    ``masks``: {key: map}. A window is a tuple of keys, the product of their
    maps (``("g", "l")``); ``spectra``: {(key, key): cross-spectrum of two masks},
    in sorted order, used in place of the maps' own: those of masks that are
    galaxies (:func:`catalogue_masks`), with every scale of their clustering."""

    def __init__(self, masks, lmax, spectra=None):
        self.masks, self.lmax, self.spectra = masks, lmax, spectra or {}
        nside = int(np.sqrt(len(next(iter(masks.values()))) / 12))
        known = [3 * nside - 1, *(len(c) - 1 for c in self.spectra.values())]
        self.lmax_mask = min(2 * lmax, max(known))
        self.lmax_map = min(self.lmax_mask, 3 * nside - 1)
        n = (2 * lmax + self.lmax_mask) // 2 + 1
        self.theta = ducc0.misc.GL_thetas(n)
        self.weights = ducc0.misc.GL_weights(n, 1) / (2 * np.pi)
        self._alm, self._xi, self._d = {}, {}, {}
        self._legendre = None

    def spectrum(self, p, q):
        """The cross-spectrum of windows ``p`` and ``q``."""
        import healpy as hp

        p, q = tuple(sorted(p)), tuple(sorted(q))
        out = np.zeros(self.lmax_mask + 1)
        if (key := tuple(sorted(p + q))) in self.spectra and len(p) == len(q) == 1:
            cl = self.spectra[key][: len(out)]
            out[: len(cl)] = cl
            return out
        for w in (p, q):
            if w not in self._alm:
                m = np.prod([self.masks[k] for k in w], axis=0)
                self._alm[w] = hp.map2alm(m, lmax=self.lmax_map, iter=3)
        out[: self.lmax_map + 1] = hp.alm2cl(self._alm[p], self._alm[q])
        return out

    def xi(self, p, q):
        """The correlation function of windows ``p`` and ``q`` at the nodes: the
        sky average of the product of their maps a distance theta apart."""
        key = tuple(sorted((tuple(sorted(p)), tuple(sorted(q)))))
        if key not in self._xi:
            if self._legendre is None:
                self._legendre = _wigner_d(self.lmax_mask, 0, 0, self.theta)
            power = (2 * np.arange(self.lmax_mask + 1) + 1) * self.spectrum(p, q)
            self._xi[key] = power @ self._legendre / (4 * np.pi)
        return self._xi[key]

    def annuli(self, p, q, edges):
        """:meth:`xi` averaged over the annuli between ``edges`` (radians)."""
        return self._annuli(tuple(edges)) @ self.spectrum(p, q)

    def _annuli(self, edges):
        key = ("annuli", edges)
        if key not in self._d:
            self._d[key] = _angular("w", edges, self.lmax_mask)
        return self._d[key]

    def d(self, m, n):
        """d^l_mn at the nodes, (lmax + 1, n_node)."""
        if (m, n) not in self._d:
            self._d[m, n] = _wigner_d(self.lmax, m, n, self.theta)
        return self._d[m, n]

    def couple(self, rows, p, q, kernels):
        """``rows`` (n, lmax + 1) @ M: the rows seen through the coupling matrix
        of windows ``p``, ``q``, averaged over the Wigner ``kernels``."""
        weight = self.weights * self.xi(p, q)
        out = 0.0
        for k in kernels:
            out = out + ((rows @ self.d(*k)) * weight) @ self.d(*k).T
        ell = np.arange(self.lmax + 1)
        return 0.5 * out / len(kernels) * (2 * ell + 1)


def _wigner_d(lmax, m, n, theta):
    """:func:`operators.wigner_d`, the angles shared among threads."""
    workers = len(os.sched_getaffinity(0))
    with ThreadPoolExecutor(workers) as pool:
        chunks = np.array_split(theta, workers)
        parts = pool.map(lambda t: ops.wigner_d(lmax, m, n, t), chunks)
        return np.concatenate(list(parts), axis=1)


def _angular(stat, edges, lmax):
    """:func:`operators.angular`, each annulus with the quadrature its width needs
    at multipole ``lmax``, shared among threads."""

    def annulus(i):
        lo, hi = edges[i], edges[i + 1]
        nodes = max(48, int(np.ceil(0.6 * lmax * (hi - lo))) + 16)
        return ops.angular(stat, np.array([lo, hi]), lmax, nodes)

    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        return np.concatenate(list(pool.map(annulus, range(len(edges) - 1))))


def _key(masks, field):
    """The mask of ``field``: its own (``l0``) where ``masks`` holds one, else
    that of its kind (``l``)."""
    return field if field in masks else field[0]


def mask_means(masks):
    """<W_x W_y> for every pair of mask keys."""
    return {(x, y): float(np.mean(masks[x] * masks[y])) for x in masks for y in masks}


def noise(survey, masks):
    """Noise bias of each field's estimator: the white-noise power on the
    weighted sky, <W>/<W^2> / density (times sigma_e^2 for shear)."""
    means = mask_means(masks)
    out = {}
    for f in survey.fields:
        w = _key(masks, f)
        ratio = float(np.mean(masks[w])) / means[w, w]
        out[f] = ratio * survey.variance(f) / survey.density(f)
    return out


def operators(survey, masks, geometry, norm=None):
    """(n_pair, n_band, lmax + 1): the bandpower window of each spectrum, over
    ``norm`` (:func:`gaussian`'s; the mask means by default)."""
    means = mask_means(masks)
    out = []
    for a, b in survey.pairs:
        ka, kb = _key(masks, a), _key(masks, b)
        m = geometry.couple(survey.binning, (ka,), (kb,), _kernels(_spin(a), _spin(b)))
        out.append(m / (norm[a, b] if norm else means[ka, kb]))
    return np.array(out)


def decoupling(survey, op):
    """(n_pair, n_band, n_band): for each spectrum the inverse of its window
    acting on band-wise constant spectra, ``op @ P`` with P spreading a band's
    value over its multipoles. Applied to the coupled bandpowers, their windows
    and their covariance (:func:`transform`), it gives decoupled bandpowers
    (NaMaster's, for E modes alone): the same information, since the map is
    invertible, with windows that peak in their own band."""
    e, nb = survey.edges, len(survey.binning)
    spread = np.zeros((survey["lmax"] + 1, nb))
    for i in range(nb):
        spread[e[i] : e[i + 1], i] = 1.0
    return np.linalg.inv(op @ spread)


def transform(t, cov):
    """Covariance ``cov`` (pair-major) of bands mapped pair by pair by ``t``."""
    n, nb, _ = t.shape
    out = np.einsum("pab,pbqd,qcd->paqc", t, cov.reshape(n, nb, n, nb), t)
    return out.reshape(n * nb, n * nb)


def _legs(survey, masks, cl, geometry, noise_bias, randoms=None):
    """{(a, c): [(window, {part: spectrum}, is noise)]} of the pairs of fields.

    The parts are the spectrum as the statistics see it. Holes in the masks turn
    E modes into B modes: a pair of shears has the coupled power ``+`` = EE + BB,
    through one of the two Wigner kernels, and the difference EE - BB through the
    other. The kernel of a contraction loses the same share of power again, so a
    leg holds the geometric mean of ``+`` and EE in ``band``, for bandpowers and
    gamma_t, and in ``x``, between xi_+ and xi_-. The ``-`` leg of xi_+ or xi_-
    with itself holds the whole power, its kernel alone taking the loss. A
    lens-shear pair is its own coupled spectrum in ``band`` and the uncoupled-spin
    one in ``+``, for gamma_t.
    ``x`` matters most in the combination of xi_+ and xi_- at large angles that E
    modes nearly cancel in. Over 4000 Gaussian skies on DES Y6's masks at its noise,
    beyond 40 arcmin, its variance is 0.99 +- 0.02 of the predicted one; it would be
    1.20 with ``+`` for ``x`` and 0.87 with the geometric mean of ``+`` and EE - BB.
    White noise has E and B alike: N in ``band``, 2N in ``+`` and nothing in ``-``
    and ``x``.

    The noise of a field is white on its variance map ``v`` + field where
    ``masks`` holds one (the white power per unit area at each point), else on
    its mask: a coverage map thins the objects, so their noise power follows the
    mask itself, not its square. ``randoms`` ({pair of lens bins: white power},
    :func:`random_power`) adds the noise of the random points."""
    means = mask_means(masks)
    mk = {f: _key(masks, f) for f in survey.fields}
    n = geometry.lmax + 1
    modes = 2 * np.arange(n) + 1.0
    legs = {}
    for i, (a, c) in enumerate(survey.pairs):
        window = (mk[a], mk[c])

        def coupled(kernels):
            row = cl[i][None, :n] * modes
            out = geometry.couple(row, window[:1], window[1:], kernels)
            return out[0] / modes / means[window]

        spins = _spin(a), _spin(c)
        if spins == (2, 2):
            whole, flip = coupled([(2, 2)]), coupled([(2, -2)])
            held = np.sign(whole) * np.sqrt(np.maximum(whole * (whole + flip) / 2, 0))
            signal = {"+": whole, "-": whole, "band": held, "x": held}
        else:
            signal = {"band": coupled(_kernels(*spins)), "+": coupled([(0, 0)])}
        legs[a, c] = [(window, signal, False)]
        if a == c:
            if "v" + a in masks:
                window, power = ("v" + a,), 1.0
            else:
                window = (mk[a],)
                power = noise_bias[a] * means[mk[a], mk[a]] / np.mean(masks[mk[a]])
            white = np.full(n, power)
            parts = {"band": white, "+": 2 * white, "-": 0 * white, "x": 0 * white}
            legs[a, a].append((window, parts, True))
        if randoms and (a, c) in randoms:
            white = np.full(n, randoms[a, c])
            if mk[a] == mk[c] or np.array_equal(masks[mk[a]], masks[mk[c]]):
                win = (mk[a],)
            else:
                key = f"_overlap_{mk[a]}_{mk[c]}"
                if key not in geometry.masks:
                    geometry.masks[key] = np.sqrt(
                        np.maximum(masks[mk[a]] * masks[mk[c]], 0.0)
                    )
                win = (key,)
            legs[a, c].append((win, {"band": white}, True))
    return legs


def _contractions(st1, st2, one, two):
    """The Wick contractions of the pairs ``one`` and ``two`` seen by statistics
    ``st1`` and ``st2``: ``(leg, leg, [(Wigner kernel, part, part, weight)])``.

    The product of xi's of four shears averages the product gamma gamma* gamma
    gamma* over the two ways to conjugate the second pair. Each way pairs shears
    with conjugates (``+``) or with each other (``-``) in both legs or, between
    xi_+ and xi_-, in one of them (``x``)."""
    (a, b), (c, d) = one, two
    for p, q in (((a, c), (b, d)), ((a, d), (b, c))):
        p, q = tuple(sorted(p)), tuple(sorted(q))
        shear = [_spin(x) == _spin(y) == 2 for x, y in (p, q)]
        kernels = _kernels(*(2 if x else 0 for x in shear))
        if all(shear) and st1 in ("xip", "xim"):
            same, flip = kernels if st1 == "xip" else kernels[::-1]
            if st1 == st2:
                terms = [(same, "+", "+", 0.5), (flip, "-", "-", 0.5)]
            else:
                terms = [(k, *x, 0.25) for k in kernels for x in ("+x", "x+")]
        else:
            parts = [
                "+" if st1 != "band" and _spin(x) != _spin(y) else "band"
                for x, y in (p, q)
            ]
            terms = [(k, *parts, 1 / len(kernels)) for k in kernels]
        yield p, q, terms


def _wick(geometry, legs, blocks, rows, norm, noise_noise=True):
    """The Gaussian covariance over ``blocks`` of ``(row key, a, b)``: of
    ``rows[row key]`` (n, lmax + 1) of the pseudo-spectrum of ab, over
    ``norm[block]`` (a number, or one for each row). Without ``noise_noise``,
    less the product of the two noise legs."""
    n = len(next(iter(rows.values())))

    # the transforms of every row times every leg's spectrum, a product a kernel
    need = {}
    for i, (st1, *one) in enumerate(blocks):
        for st2, *two in blocks[i:]:
            for p, q, terms in _contractions(st1, st2, one, two):
                for k, x, y, _ in terms:
                    for st in (st1, st2):
                        need.setdefault(k, set()).update({(st, p, x), (st, q, y)})
                for wx, _, _ in legs[p]:
                    for wy, _, _ in legs[q]:
                        geometry.xi(wx, wy)
    transforms = {}
    for k, keys in need.items():
        keys = [(*key, x) for key in sorted(keys) for x in range(len(legs[key[1]]))]
        stack = [rows[st] * legs[leg][x][1][part] for st, leg, part, x in keys]
        stack = (np.concatenate(stack) @ geometry.d(*k)).reshape(len(keys), n, -1)
        transforms.update({(*key, k): t for key, t in zip(keys, stack)})

    def block(one, two):
        total = np.zeros((n, n))
        st1, st2 = one[0], two[0]
        for p, q, terms in _contractions(st1, st2, one[1:], two[1:]):
            for x, (wx, _, nx) in enumerate(legs[p]):
                for y, (wy, _, ny) in enumerate(legs[q]):
                    if nx and ny and not noise_noise:
                        continue
                    omega = geometry.weights * geometry.xi(wx, wy)
                    for k, u, v, weight in terms:
                        if (nx and u in "-x") or (ny and v in "-x"):
                            continue
                        left = transforms[st1, p, u, x, k] * omega
                        right = transforms[st1, q, v, y, k] * omega
                        pair = left @ transforms[st2, q, v, y, k].T
                        pair += right @ transforms[st2, p, u, x, k].T
                        total += weight / 4 * pair
        left, right = (np.broadcast_to(norm[x], n) for x in (one, two))
        return total / left[:, None] / right

    out = np.zeros((len(blocks), n, len(blocks), n))
    pairs = [(i, j) for i in range(len(blocks)) for j in range(i, len(blocks))]
    workers = len(os.sched_getaffinity(0))
    with threadpool_limits(1), ThreadPoolExecutor(workers) as pool:
        done = pool.map(lambda ij: block(blocks[ij[0]], blocks[ij[1]]), pairs)
        for (i, j), m in zip(pairs, done):
            out[i, :, j, :] = m
            out[j, :, i, :] = m.T
    return out.reshape(len(blocks) * n, len(blocks) * n)


def gaussian(survey, masks, cl, geometry, noise_bias=None, norm=None):
    """The Gaussian covariance of the bands, (n_pair n_band)^2 in pair-major
    order. ``cl``: (n_pair, lmax + 1) true spectra in :attr:`Survey.pairs` order;
    ``noise_bias``: {field: noise bias}, :func:`noise` by default; ``norm``:
    {pair: the estimator's normalisation}, the mask means by default."""
    means = mask_means(masks)
    legs = _legs(survey, masks, cl, geometry, noise_bias or noise(survey, masks))
    blocks = [("band", a, b) for a, b in survey.pairs]
    norms = {
        (k, a, b): norm[a, b] if norm else means[_key(masks, a), _key(masks, b)]
        for k, a, b in blocks
    }
    return _wick(geometry, legs, blocks, {"band": survey.binning}, norms)


def _resolve_lens_masks(survey, lens_mask):
    """Return ``None`` when ``lens_mask`` is a single array, or ``{field: mask}``
    for every lens field of ``survey`` when ``lens_mask`` is a mapping (falling
    back to ``"g"`` if present, else raising ``KeyError``). If per-bin masks
    have different HEALPix ``nside``, coarser maps are upgraded to the finest
    ``nside`` so mask alms share one ``lmax_mask``."""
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


def catalogue_masks(survey, sources, lens_mask, nside=None, coarse=256):
    """The masks, noise and normalisation of the catalogue estimator
    (:mod:`sp_validation.measure_3x2pt`) at ``nside`` (the recipe's by
    default): ``(masks, noise, norm, spectra)`` for :class:`Geometry` and
    :func:`gaussian`.

    ``lens_mask`` is either one HEALPix coverage map shared by every lens bin
    (stored under ``"g"``) or a ``{field: mask}`` mapping giving each lens bin
    (``"g0"``, ``"g1"``, …) its own footprint.

    ``masks``: ``g`` (or per-bin ``g<i>``) the lens coverage; ``l<i>`` source
    bin i's weighted density, the source footprint's coverage times its galaxies'
    sum of w per nside-``coarse`` pixel over the covered area there; ``vl<i>``
    its noise-variance map, sum w^2 (e1^2 + e2^2) / 2 per area. The maps serve in
    products, where the galaxies' shot noise would not average out.
    ``spectra``: the cross-spectra of every two of these masks from the
    positions themselves, less the power of each galaxy with itself. They hold
    the galaxies' clustering, a fifth of <W^2> of the UNIONS bins, as the
    estimator's windows, normalisation and pair counts do.
    ``norm``: that normalisation of each pair (:func:`measure_3x2pt.norms`);
    ``noise``: each field's noise bias, a source bin's its mean noise variance
    over its normalisation.
    ``sources``: the catalogue mocks' galaxies (``ra, dec, e1, e2, w, bin``)."""
    import healpy as hp
    import pymaster as nmt

    from sp_validation import measure_3x2pt

    masks = survey.masks(nside)
    nside = hp.npix2nside(len(masks["l"]))
    footprint = masks.pop("l")
    coarse = min(coarse, nside)
    parent = hp.nest2ring(
        coarse, hp.ring2nest(nside, np.arange(len(footprint))) // (nside // coarse) ** 2
    )
    area = np.bincount(parent, footprint, minlength=12 * coarse**2)
    area = area * hp.nside2pixarea(nside)
    per_bin = _resolve_lens_masks(survey, lens_mask)
    if per_bin is None:
        lmax_mask = 3 * hp.npix2nside(len(lens_mask)) - 1
        lens = nmt.NmtField(lens_mask, None, spin=0, lmax=survey["lmax"])
        fields = {f: lens for f in survey.fields if f[0] == "g"}
        points = {"g": lens}
    else:
        masks.pop("g", None)
        lmax_mask = max(3 * hp.npix2nside(len(m)) - 1 for m in per_bin.values())
        fields, points = {}, {}
        for f, m in per_bin.items():
            masks[f] = hp.ud_grade(m, nside) if len(m) != len(footprint) else m
            lens_f = nmt.NmtField(m, None, spin=0, lmax=survey["lmax"])
            fields[f] = lens_f
            points[f] = lens_f
    for i in range(survey.n_source):
        rows = sources["bin"] == i
        ra, dec = sources["ra"][rows], sources["dec"][rows]
        w = sources["w"][rows].astype(float)
        pix = hp.ang2pix(coarse, ra, dec, lonlat=True)
        density = np.bincount(pix, w, minlength=len(area)) / np.where(area > 0, area, 1)
        masks[f"l{i}"] = footprint * density[parent]
        e2 = sources["e1"][rows].astype(float) ** 2 + sources["e2"][rows] ** 2
        v = w**2 * e2 / 2
        pix = hp.ang2pix(nside, ra, dec, lonlat=True)
        masks[f"vl{i}"] = np.bincount(pix, v, minlength=len(footprint))
        masks[f"vl{i}"] /= hp.nside2pixarea(nside)
        fields[f"l{i}"] = measure_3x2pt.source_field(survey, sources, i, lmax_mask)
        points[f"l{i}"] = fields[f"l{i}"]
        points[f"vl{i}"] = nmt.NmtFieldCatalog(
            [ra, dec], v, None, survey["lmax"], lmax_mask=lmax_mask, spin=2, lonlat=True
        )
    alms = {k: x.get_mask_alms() for k, x in points.items()}
    spectra = {}
    for x, y in itertools.combinations_with_replacement(sorted(points), 2):
        own = points[x].Nw if x == y else 0.0
        spectra[x, y] = hp.alm2cl(alms[x], alms[y]) - own
    norm = measure_3x2pt.norms(survey, fields)
    bias = noise(survey, {k: m for k, m in masks.items() if k[0] != "v"})
    for i in range(survey.n_source):
        f = f"l{i}"
        bias[f] = float(np.mean(masks["v" + f]) / norm[f, f])
    return masks, bias, norm, spectra


# ---- real space ------------------------------------------------------------- #
def real_space_operators(survey, lmax=None):
    """Annulus-averaged full-sky Wigner operators ``{stat: (n_theta, lmax + 1)}``
    for ``xip``, ``xim``, ``gammat``, and ``w`` on :attr:`Survey.theta_edges`."""
    lmax = int(survey["lmax"] if lmax is None else lmax)
    edges = survey.theta_edges * ops.ARCMIN
    return {st: _angular(st, edges, lmax) for st in ("xip", "xim", "gammat", "w")}


def pair_noise(survey, masks, geometry, noise_bias=None):
    """Shot and shape noise of each block and angular bin of
    :attr:`Survey.real_blocks`, from the pair counts the masks hold: the pairs of
    noise variance over the square of the pairs of weight."""
    noise_bias = noise_bias or noise(survey, masks)
    edges = survey.theta_edges * ops.ARCMIN
    area = 2.0 * np.pi * -np.diff(np.cos(edges))

    def variance(f):
        if "v" + f in masks:
            return ("v" + f,), 1.0
        k = _key(masks, f)
        return (k,), noise_bias[f] * np.mean(masks[k] ** 2) / np.mean(masks[k])

    out = []
    for _, st, a, b in survey.real_blocks:
        (va, na), (vb, nb) = variance(a), variance(b)
        pairs = geometry.annuli((_key(masks, a),), (_key(masks, b),), edges)
        noisy = na * nb * geometry.annuli(va, vb, edges)
        # both components enter xi_+-; an auto counts each pair twice
        factor = (2.0 if st in ("xip", "xim") else 1.0) * (2.0 if a == b else 1.0)
        out.append(factor * noisy / pairs**2 / (4 * np.pi * area))
    return np.array(out)


def random_power(survey, randoms, lens_mask):
    """{(lens bin, lens bin): white power} of the random points the real-space
    estimator subtracts (:func:`measure_3x2pt.prepare_real_randoms`): those inside
    ``lens_mask`` (either a single HEALPix map or a ``{field: mask}`` mapping per
    lens bin), each bin's own where they have a ``bin`` column, else one set
    whose noise all the bins share."""
    from sp_validation.measure_3x2pt import inside

    w = np.asarray(randoms.get("w", np.ones(len(randoms["ra"]))), float)

    def power(rows, area, label="randoms"):
        if not np.any(rows):
            raise ValueError(f"no randoms fall inside lens mask for {label}")
        sw = float(np.sum(w[rows]))
        if not (sw > 0 and np.isfinite(sw)):
            raise ValueError(f"random weights for {label} must be finite with positive sum")
        return float(area * np.sum(w[rows] ** 2) / sw**2)

    bins = [f for f in survey.fields if f[0] == "g"]
    per_bin = _resolve_lens_masks(survey, lens_mask)
    if per_bin is None:
        keep = inside(lens_mask, randoms["ra"], randoms["dec"])
        area = 4 * np.pi * np.mean(lens_mask)
        if "bin" in randoms:
            return {
                (f, f): power(keep & (randoms["bin"] == int(f[1:])), area, label=f)
                for f in bins
            }
        pairs = itertools.combinations_with_replacement(bins, 2)
        return dict.fromkeys(pairs, power(keep, area))

    keeps = {f: inside(per_bin[f], randoms["ra"], randoms["dec"]) for f in bins}
    areas = {f: 4 * np.pi * float(np.mean(per_bin[f])) for f in bins}
    if "bin" in randoms:
        return {
            (f, f): power(keeps[f] & (randoms["bin"] == int(f[1:])), areas[f], label=f)
            for f in bins
        }

    out = {}
    sums = {}
    for f in bins:
        out[f, f] = power(keeps[f], areas[f], label=f)
        sums[f] = float(np.sum(w[keeps[f]]))
    for a, c in itertools.combinations(bins, 2):
        keep_ac = keeps[a] & keeps[c]
        ma, mc = per_bin[a], per_bin[c]
        # Degree-1 geometric-mean overlap mask sqrt(W_a W_c): reduces identically
        # to W when W_a == W_c (even for fractional masks) and to W_a * W_c for
        # binary masks, keeping random_pair_noise symmetric and PSD.
        overlap = ma if np.array_equal(ma, mc) else np.sqrt(np.maximum(ma * mc, 0.0))
        area_ac = 4 * np.pi * float(np.mean(overlap))
        if not np.any(keep_ac) or area_ac <= 0:
            out[a, c] = 0.0
        else:
            out[a, c] = float(
                (areas[a] * areas[c] / area_ac)
                * np.sum(w[keep_ac] ** 2)
                / (sums[a] * sums[c])
            )
    return out


def random_pair_noise(survey, masks, geometry, noise_bias, randoms):
    """What the random points (``randoms``, :func:`random_power`) add to
    :func:`pair_noise`: more noise in each bin, and noise common to the lens
    bins in w and, behind one source bin, in gamma_t."""
    edges = survey.theta_edges * ops.ARCMIN
    area = 4 * np.pi * 2 * np.pi * -np.diff(np.cos(edges))
    blocks, n = survey.real_blocks, len(edges) - 1
    out = np.zeros((len(blocks), n, len(blocks), n))
    temp_keys = []
    try:
        for i, (_, st, a, b) in enumerate(blocks):
            for j, (_, st2, c, d) in enumerate(blocks):
                if st != st2 or st not in ("gammat", "w") or (st == "gammat" and b != d):
                    continue
                power = randoms.get((min(a, c), max(a, c)), 0.0)
                if power == 0.0:
                    continue
                ga, gc = _key(masks, a), _key(masks, c)
                if ga == gc or np.array_equal(masks[ga], masks[gc]):
                    g_leg = (ga,)
                else:
                    k_ov = f"_overlap_{min(ga, gc)}_{max(ga, gc)}"
                    if k_ov not in geometry.masks:
                        geometry.masks[k_ov] = np.sqrt(
                            np.maximum(masks[ga] * masks[gc], 0.0)
                        )
                        temp_keys.append(k_ov)
                    g_leg = (k_ov,)
                lens = noise_bias[a] * np.mean(masks[ga] ** 2) / np.mean(masks[ga])
                lens = lens if a == c else 0.0
                if st == "w":
                    partner, power = g_leg, 2 * ((lens + power) ** 2 - lens**2)
                else:
                    k = _key(masks, b)
                    source = noise_bias[b] * np.mean(masks[k] ** 2) / np.mean(masks[k])
                    own = "v" + b in masks
                    partner = ("v" + b,) if own else (k,)
                    power = (1.0 if own else source) * power
                noisy = power * geometry.annuli(g_leg, partner, edges)
                for x, y in ((a, b), (c, d)):
                    keys = (_key(masks, x),), (_key(masks, y),)
                    noisy = noisy / geometry.annuli(*keys, edges)
                out[i, :, j, :] = np.diag(noisy / area)
    finally:
        for k_ov in temp_keys:
            geometry.masks.pop(k_ov, None)
            if hasattr(geometry, "_alm"):
                geometry._alm.pop((k_ov,), None)
            if hasattr(geometry, "_xi"):
                for xk in [k for k in geometry._xi if (k_ov,) in k]:
                    geometry._xi.pop(xk, None)
    return out.reshape(len(blocks) * n, -1)


def real_space_gaussian(
    survey,
    masks,
    cl,
    geometry,
    *,
    noise_bias=None,
    pair_variances=None,
    real_ops=None,
    randoms=None,
):
    """The Gaussian covariance of the pair-count correlation functions, in
    :attr:`Survey.real_blocks` order, to the ``geometry``'s ``lmax``.

    ``pair_variances`` (n_block, n_theta), the measurement's own shot and shape
    noise, replaces :func:`pair_noise`, which w multiplies by 1 + w(theta), the excess
    of pairs clustering makes, and holds the random points' share of each
    row's. ``cl``, ``noise_bias`` as in :func:`gaussian`. ``randoms``
    (:func:`random_power`) adds the noise of the random points."""
    lmax = geometry.lmax
    if cl.shape[1] < lmax + 1:
        raise ValueError(f"spectra end at {cl.shape[1] - 1}, below lmax {lmax}")
    noise_bias = noise_bias or noise(survey, masks)
    real_ops = real_ops or real_space_operators(survey, lmax=lmax)
    edges = survey.theta_edges * ops.ARCMIN
    blocks = [(st, a, b) for _, st, a, b in survey.real_blocks]
    pairs = {
        (st, a, b): geometry.annuli((_key(masks, a),), (_key(masks, b),), edges)
        for st, a, b in blocks
    }
    legs = _legs(survey, masks, cl, geometry, noise_bias, randoms)
    cov = _wick(geometry, legs, blocks, real_ops, pairs, noise_noise=False)
    measured = pair_variances is not None
    if measured:
        pair_variances = np.asarray(pair_variances, float)
        if not np.all(np.isfinite(pair_variances)):
            raise ValueError("pair_variances must be finite")
    else:
        pair_variances = pair_noise(survey, masks, geometry, noise_bias)
        rows = {pair: k for k, pair in enumerate(survey.pairs)}
        for i, (st, a, b) in enumerate(blocks):
            if st == "w":  # clustered lenses make 1 + w times the random pairs
                pair_variances[i] *= 1 + real_ops["w"] @ cl[rows[a, b], : lmax + 1]
    cov += np.diag(np.asarray(pair_variances, float).ravel())
    if randoms:
        extra = random_pair_noise(survey, masks, geometry, noise_bias, randoms)
        cov += extra - np.diag(np.diag(extra)) if measured else extra
    return 0.5 * (cov + cov.T)


def weights_term(survey, space, transform=None):
    """{``weights``: covariance} of the choice of clustering weights, or {} where
    the recipe names none.

    ``covariance.weights`` is an npz of the change of each lens bin's clustering
    between two weightings, ``harmonic`` (n_lens, n_band) and ``real`` (n_lens,
    n_theta). As in DES Y6 (arXiv:2601.14484), the change is a systematic of unit
    amplitude, one per lens bin and independent between bins: the term adds
    ``delta delta^T`` to the bin's auto block. ``transform`` (:func:`decoupling`)
    takes the measured, coupled bands to those of the matrix."""
    path = survey.recipe.get("covariance", {}).get("weights")
    if not path:
        return {}
    if space == "real":
        blocks = [(a, b) for _, _, a, b in survey.real_blocks]
        auto = [st == "w" for _, st, _, _ in survey.real_blocks]
    else:
        blocks = survey.pairs
        auto = [a == b and a[0] == "g" for a, b in blocks]
    delta = np.load(path)[space]
    n = delta.shape[1]
    out = np.zeros((len(blocks) * n,) * 2)
    for i in np.flatnonzero(auto):
        d = delta[int(blocks[i][0][1:])]
        d = d if transform is None else transform[i] @ d
        out[i * n : (i + 1) * n, i * n : (i + 1) * n] = np.outer(d, d)
    return {"weights": out}


def total(gaussian, terms=None):
    """The covariance in the file ``gaussian`` plus the ``ssc``, ``cng`` and
    ``weights`` terms in the file ``terms``, which may also hold its ``lmax_cov``."""
    cov = np.load(gaussian)["gauss"]
    if terms:
        extra = dict(np.load(terms))
        extra.pop("lmax_cov", None)
        for name, term in extra.items():
            if name not in ("ssc", "cng", "weights") or term.shape != cov.shape:
                raise ValueError(
                    f"{terms}: {name} {term.shape} is no term of a {cov.shape} covariance"
                )
            cov = cov + term
    return cov


# ---- non-Gaussian terms --------------------------------------------------- #
def _cosmology(survey):
    import pyccl as ccl

    c = survey["cosmology"]
    return ccl.Cosmology(
        Omega_c=c["omch2"] / c["h"] ** 2,
        Omega_b=c["ombh2"] / c["h"] ** 2,
        h=c["h"],
        n_s=c["n_s"],
        A_s=1e-10 * np.exp(c["logA"]),
        m_nu=c["m_nu"],
        mass_split="equal" if survey["probe"].get("n_massive_nu", 1) == 3 else "single",
        transfer_function="boltzmann_camb",
        matter_power_spectrum="camb",
        extra_parameters=dict(
            camb=dict(
                halofit_version="mead2020_feedback",
                HMCode_logT_AGN=c["HMCode_logT_AGN"],
                kmax=50,
            )
        ),
    )


def _tracer_kernels(survey, cosmo, a, ell):
    """{field: [(kernel on (ell, a), response bias, is a density)]}: a lens
    bin's density and, where its slope is not 0.4, its magnification; a source
    bin's lensing with its alignment. Everything but the lens density follows
    matter with bias one."""
    import pyccl as ccl

    chi = cosmo.comoving_radial_distance(a)
    c, pivot, z = survey["cosmology"], survey["probe"]["ia_z_pivot"], survey.z
    magnify = survey["probe"].get("magnification", False)

    def kernel(tracer):
        out = 0.0
        for w, f, der, t in zip(
            tracer.get_kernel(chi),
            tracer.get_f_ell(ell),
            tracer.get_bessel_derivative(),
            tracer.get_transfer(np.zeros(1), a),
        ):
            # a -1 derivative is j_l / x^2, and x = l + 1/2 in Limber
            out = out + np.outer(f * (ell + 0.5) ** (2.0 * min(der, 0)), w * t[0])
        return out

    truth, one, out = survey.truth, np.ones_like(z), {}
    for f, nz in survey.nz.items():
        i = f[1:]
        if f[0] == "g":
            kw = dict(has_rsd=False, dndz=(z, nz))
            t = ccl.NumberCountsTracer(cosmo, bias=(z, one), **kw)
            out[f] = [(kernel(t), truth[f"bias_{i}"], True)]
            slope = truth[f"mag_slope_{i}"]
            if magnify and slope != 0.4:
                t = ccl.NumberCountsTracer(cosmo, mag_bias=(z, slope * one), **kw)
                out[f].append((kernel(t), 1.0, False))
        else:
            amp = truth.get(f"A_IA_{i}", truth.get("A_IA", c.get("A_IA", 0.0)))
            eta = truth.get("eta_IA", c.get("eta_IA", 0.0))
            ia = amp * ((1 + z) / (1 + pivot)) ** eta
            t = ccl.WeakLensingTracer(cosmo, dndz=(z, nz), ia_bias=(z, ia))
            out[f] = [(kernel(t), 1.0, False)]
    return out


def _halo_model(cosmo):
    """The halo model of the non-Gaussian terms: Tinker haloes with NFW profiles."""
    import pyccl as ccl

    md = ccl.halos.MassDef200m
    hmc = ccl.halos.HMCalculator(
        mass_function=ccl.halos.MassFuncTinker08(mass_def=md),
        halo_bias=ccl.halos.HaloBiasTinker10(mass_def=md),
        mass_def=md,
    )
    prof = ccl.halos.HaloProfileNFW(
        mass_def=md,
        concentration=ccl.halos.ConcentrationDuffy08(mass_def=md),
        fourier_analytic=True,
    )
    return hmc, prof


def _responses(cosmo, a_arr, k):
    """On (a, k): the response of the matter power spectrum to a long mode,
    (47/21 - dlnP/dlnk / 3) P_L + I_1^2, and the power P_L + I_0^2 that the
    counter-term of a density multiplies."""
    import pyccl as ccl

    hmc, prof = _halo_model(cosmo)
    pl, p2 = cosmo.get_linear_power(), ccl.halos.Profile2pt()
    r0, phm = np.zeros((2, len(a_arr), len(k)))
    for i, a in enumerate(a_arr):
        norm = prof.get_normalization(cosmo, a, hmc=hmc) ** 2
        pk = pl(k, a)
        i1 = hmc.I_1_2(cosmo, k, a, prof, prof2=prof, prof_2pt=p2)
        i0 = hmc.I_0_2(cosmo, k, a, prof, prof2=prof, prof_2pt=p2)
        r0[i] = (47 / 21 - pl(k, a, derivative=True) / 3) * pk + i1 / norm
        phm[i] = pk + i0 / norm
    return r0, phm


def non_gaussian(survey, masks, blocks, rows, terms=("ssc", "cng")):
    """{term: covariance} of ``rows`` (n_block, n, lmax + 1) of the true spectra
    of ``blocks`` of ``(a, b)``: ``ssc`` the super-sample term, on the variance of
    the background across the mask of each pair; ``cng`` the connected term of
    the halo-model matter trispectrum (one to four haloes), with linear lens
    bias."""
    unknown = sorted(set(terms) - set(NON_GAUSSIAN_TERMS))
    if unknown:
        raise ValueError(
            f"unknown non-Gaussian covariance terms {unknown}; "
            f"choose from {NON_GAUSSIAN_TERMS}"
        )
    import healpy as hp
    import pyccl as ccl

    cosmo = _cosmology(survey)
    a_nodes = np.linspace(1 / (1 + 4.0), 1.0, 48)
    lk = np.linspace(np.log(1e-4), np.log(1e2), 400)
    # an n(z) grid may start at z = 0, where the Limber integrand has no value
    first = max(survey.z[0], (survey.z[1] - survey.z[0]) / 2)
    z = np.linspace(first, min(survey.z[-1], 4.0), 400)
    chi = cosmo.comoving_radial_distance(1 / (1 + z))
    a = 1 / (1 + z)
    dchi = np.gradient(chi)
    dchi[[0, -1]] /= 2

    lmax = rows.shape[-1] - 1
    ell = np.geomspace(2, lmax, 80)
    project = rows @ ops.interpolation_matrix(ell, lmax)
    kernels = _tracer_kernels(survey, cosmo, a, ell)
    lnk = np.clip(np.log((ell[:, None] + 0.5) / chi), lk[0], lk[-1])
    shape = len(blocks) * rows.shape[1]
    out = {}

    def at_limber(table):
        from scipy.interpolate import RectBivariateSpline

        return RectBivariateSpline(a_nodes, lk, table).ev(a[None, :], lnk)

    if "ssc" in terms:
        r0, phm = map(at_limber, _responses(cosmo, a_nodes, np.exp(lk)))
        signal = []
        for (f, g), p in zip(blocks, project):
            total = 0.0
            for kf, bf, df in kernels[f]:
                for kg, bg, dg in kernels[g]:
                    total = total + kf * kg * bf * bg * (r0 - (df * bf + dg * bg) * phm)
            signal.append(p @ total / chi**2)
        # background variance across the masks of each pair of pairs
        window = [tuple(sorted(_key(masks, f) for f in pair)) for pair in blocks]
        nside = hp.npix2nside(len(next(iter(masks.values()))))
        alm = {
            w: hp.map2alm(m / np.sum(m) * len(m) / (4 * np.pi), iter=0)
            for w in set(window)
            for m in [masks[w[0]] * masks[w[1]]]
        }
        modes = np.arange(3 * nside)
        pl = cosmo.get_linear_power()
        power = np.array([pl((modes + 0.5) / x, y) / x**2 for x, y in zip(chi, a)])
        variance = {}
        for u in alm:
            for v in alm:
                if (v, u) not in variance:
                    wl = (2 * modes + 1) * hp.alm2cl(alm[u], alm[v])
                    variance[u, v] = power @ wl
        ssc = np.zeros((len(blocks), rows.shape[1]) * 2)
        for i, u in enumerate(window):
            for j, v in enumerate(window):
                s2 = variance[(u, v) if (u, v) in variance else (v, u)]
                ssc[i, :, j, :] = (signal[i] * dchi * s2) @ signal[j].T
        out["ssc"] = ssc.reshape(shape, shape)

    if "cng" in terms:
        hmc, prof = _halo_model(cosmo)
        a_t = np.linspace(a_nodes[0], 1.0, 24)
        lk_t = np.linspace(np.log(1e-3), lk[-1], 72)
        tk = ccl.halos.halomod_Tk3D_cNG(
            cosmo, hmc, prof, lk_arr=lk_t, a_arr=a_t, use_log=False
        )
        keys = [tuple(_key(masks, f) for f in pair) for pair in blocks]
        means = {p: np.mean(masks[p[0]] * masks[p[1]]) for p in set(keys)}
        area = {}
        for u in means:
            for v in means:
                four = np.mean(masks[u[0]] * masks[u[1]] * masks[v[0]] * masks[v[1]])
                area[u, v] = four / (means[u] * means[v]) / (4 * np.pi)
        overlap = np.array([[area[u, v] for v in keys] for u in keys])
        cng = np.zeros((shape, shape))
        reach = np.array(
            [
                p[..., None]
                * sum(
                    kf * kg * bf * bg
                    for kf, bf, _ in kernels[f]
                    for kg, bg, _ in kernels[g]
                )
                for (f, g), p in zip(blocks, project)
            ]
        ).reshape(shape, len(ell), len(chi))
        for i in range(len(chi)):
            k = (ell + 0.5) / chi[i]
            seen = (k > 1e-3) & (k < 1e2)
            t = tk(k[seen], a[i])
            r = reach[:, seen, i]
            cng += dchi[i] / chi[i] ** 6 * (r @ t @ r.T)
        n = rows.shape[1]
        out["cng"] = cng * np.repeat(np.repeat(overlap, n, 0), n, 1)
    return {k: 0.5 * (v + v.T) for k, v in out.items()}


def bandpower_non_gaussian(survey, masks, op, terms=("ssc", "cng")):
    """:func:`non_gaussian` of the bands (layout of :func:`gaussian`); ``op``
    from :func:`operators`."""
    return non_gaussian(survey, masks, survey.pairs, op, terms)


def real_space_non_gaussian(survey, masks, real_ops, terms=("ssc", "cng")):
    """:func:`non_gaussian` of the correlation functions, in
    :attr:`Survey.real_blocks` order; ``real_ops`` from
    :func:`real_space_operators`."""
    blocks = [(a, b) for _, _, a, b in survey.real_blocks]
    rows = np.array([real_ops[st] for _, st, _, _ in survey.real_blocks])
    return non_gaussian(survey, masks, blocks, rows, terms)
