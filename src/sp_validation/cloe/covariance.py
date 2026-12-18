"""Coupled pseudo-C_ell bandpowers of a :class:`~.survey.Survey` and their
covariance: Gaussian (improved narrow-kernel approximation, iNKA) plus
super-sample.

The estimator is the coupled pseudo-spectrum of the mask-weighted fields, E modes
only, divided by the mean of the product of the two masks and binned
(:attr:`Survey.binning`), less the noise bias on autos. Its expectation is a fixed
linear map of the true C_ell, :func:`operators`, B @ M_ab / <W_a W_b>, with M_ab
NaMaster's EE coupling matrix of the two masks; that map is the bandpower window
the data vector carries. No coupling matrix is inverted, so every one of the
45 spectra of a 3x2pt vector, with spins 0 and 2 mixed, has its window and
covariance in closed form from the mask couplings. :func:`decoupling` is the
band-space map from these to decoupled bandpowers, for a data vector in that
form.

Gaussian covariance (iNKA, Garcia-Garcia et al. 2019): for bands of spectra ab and
cd, with N_ab the estimator's normalisation (<W_a W_b> for a map estimator),

    Cov = [T(ac, bd) + T(ad, bc)] / (N_ab N_cd),
    T(ac, bd) = 1/2 B [sum_legs Xi(P, Q) * (u v^T + v u^T)] B^T,

summed over the legs (P, u) of the two-point function ac and (Q, v) of bd. The
signal leg of ac has window P = W_a W_c and u its coupled spectrum over the
mask mean; noise on an auto is a leg of its own whose window is the
noise-variance map, unit spectrum (Nicola et al. 2021), or, without such a
map, rides on the signal's as the noise bias. Xi is the coupling matrix of the
two windows over (2l+1) (EE for two shear legs, spin-0 otherwise). White shape
noise needs no E-B term: its pseudo-E covariance is the ++ coupling of its
window.

Super-sample covariance: pyccl's ``angular_cl_cov_SSC`` with a halo-model
response (``halomod_Tk3D_SSC_linear_bias``, linear lens bias and the number-counts
counter-term) and sigma_B^2 of the window products of each pair, on log-spaced
multipole nodes, interpolated in ln ell and projected with :func:`operators`.
"""

import multiprocessing as mp
import os
from pathlib import Path

import numpy as np


def _spin(field):
    return 2 if field[0] == "l" else 0


class Couplings:
    """EE coupling matrices of mask products, from the masks' cross-spectra,
    cached as npz in ``cache``.

    ``masks``: {key: map}. A window is a tuple of keys, the product of their
    maps (``("g", "l")``); ``shot``: {key: white power} of maps that are sums
    over galaxies, removed from a window's spectrum with itself so the coupling
    holds distinct galaxies only."""

    def __init__(self, masks, lmax, cache, shot=None):
        self.masks, self.lmax, self.shot = masks, lmax, shot or {}
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        nside = int(np.sqrt(len(next(iter(masks.values()))) / 12))
        self.lmax_mask = min(2 * lmax, 3 * nside - 1)
        self._alms = {}

    def alm(self, window):
        import healpy as hp

        if window not in self._alms:
            m = np.prod([self.masks[w] for w in window], axis=0)
            self._alms[window] = hp.map2alm(m, lmax=self.lmax_mask, iter=3)
        return self._alms[window]

    def __call__(self, wa, wb, sa, sb):
        """The EE <- EE coupling of windows ``wa``, ``wb`` at spins ``sa``, ``sb``."""
        import healpy as hp
        import pymaster as nmt

        wa, wb = tuple(sorted(wa)), tuple(sorted(wb))
        if (wb, sb) < (wa, sa):
            wa, wb, sa, sb = wb, wa, sb, sa
        path = self.cache / f"{'.'.join(wa)}_{'.'.join(wb)}_{sa}{sb}.npz"
        if not path.exists():
            cl = hp.alm2cl(self.alm(wa), self.alm(wb))
            if wa == wb and len(wa) == 1:
                cl = cl - self.shot.get(wa[0], 0.0)
            m = nmt.get_general_coupling_matrix(cl, sa, sb, sa, sb, parity="even")
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, ee=m[: self.lmax + 1, : self.lmax + 1].astype(np.float32))
            os.replace(tmp, path)
        return np.load(path)["ee"]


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


def operators(survey, masks, couplings, norm=None):
    """(n_pair, n_band, lmax + 1): the bandpower window of each spectrum, over
    ``norm`` (:func:`gaussian`'s; the mask means by default)."""
    means = mask_means(masks)
    B = survey.binning
    out = []
    for a, b in survey.pairs:
        ka, kb = _key(masks, a), _key(masks, b)
        m = couplings((ka,), (kb,), _spin(a), _spin(b))
        out.append(B @ m / (norm[a, b] if norm else means[ka, kb]))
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


def gaussian(survey, masks, cl, couplings, processes=48, noise_bias=None, norm=None):
    """The Gaussian (iNKA) covariance of the bands, (n_pair n_band)^2 in pair-major
    order. ``cl``: (n_pair, lmax + 1) true spectra in :attr:`Survey.pairs` order;
    ``noise_bias``: {field: noise bias}, :func:`noise` by default; ``norm``:
    {pair: the estimator's normalisation}, the mask means by default.

    Each two-point function of the fields is a sum of legs, a window and a
    spectrum: the signal on the product of the two masks, and on an auto the
    noise. A field with a noise-variance map in ``masks`` (``v`` + field, the
    white power per unit area at each point) has its noise leg on that map
    with unit spectrum; otherwise the noise bias rides on the squared mask."""
    pairs, B = survey.pairs, survey.binning
    edges, lmax = survey.edges, survey["lmax"]
    means, nb = mask_means(masks), noise_bias or noise(survey, masks)
    mk = {f: _key(masks, f) for f in survey.fields}
    norm = norm or {(a, b): means[mk[a], mk[b]] for a, b in pairs}
    ell = np.arange(lmax + 1)
    index = {p: i for i, p in enumerate(pairs)}
    lo, hi = int(edges[0]), int(edges[-1])

    def spectrum(a, b):
        return cl[index[(a, b)] if (a, b) in index else index[(b, a)]]

    def kind(a, c):
        return 2 if _spin(a) == 2 and _spin(c) == 2 else 0

    # legs of each two-point function: (window, kind, spectrum), the signal's
    # coupled spectrum over its mask mean
    legs = {}
    for a in survey.fields:
        for c in survey.fields:
            m = couplings((mk[a],), (mk[c],), _spin(a), _spin(c))
            u = m @ spectrum(a, c) / means[mk[a], mk[c]]
            window = tuple(sorted((mk[a], mk[c])))
            legs[a, c] = [(window, u)]
            if a == c and "v" + a in masks:
                legs[a, c].append((("v" + a,), np.ones(lmax + 1)))
            elif a == c:
                legs[a, c] = [(window, u + nb[a])]
            legs[a, c] = [(w, kind(a, c), x[lo:hi]) for w, x in legs[a, c]]

    def key(x, y):
        return (x, y) if x <= y else (y, x)

    need = set()
    for i, (a, b) in enumerate(pairs):
        for c, d in pairs[i:]:
            for p, q in ((a, c), (b, d)), ((a, d), (b, c)):
                for x in legs[p]:
                    for y in legs[q]:
                        need.add(key(x[:2], y[:2]))
    starts = np.array(edges[:-1]) - lo
    w = np.concatenate([B[i, edges[i] : edges[i + 1]] for i in range(len(B))])
    xi = {}
    for (p, s), (q, t) in sorted(need):
        ee = couplings(p, q, s, t) / (2 * ell + 1)
        xi[(p, s), (q, t)] = np.asarray(ee[lo:hi, lo:hi], float) * w[:, None] * w

    def rebin(m):
        return np.add.reduceat(np.add.reduceat(m, starts, 0), starts, 1)

    def term(a, c, b, d):
        out = 0.0
        for x in legs[a, c]:
            for y in legs[b, d]:
                u, v = x[2], y[2]
                out = out + xi[key(x[:2], y[:2])] * (u[:, None] * v + v[:, None] * u)
        return 0.5 * rebin(out)

    def row(i):
        a, b = pairs[i]
        return [
            (term(a, c, b, d) + term(a, d, b, c)) / (norm[a, b] * norm[c, d])
            for c, d in pairs[i:]
        ]

    n, k = len(pairs), len(B)
    cov = np.zeros((n, k, n, k))
    global _row
    _row = row
    with mp.get_context("fork").Pool(processes) as pool:
        for i, blocks in enumerate(pool.imap(_call_row, range(n))):
            for j, m in enumerate(blocks):
                cov[i, :, i + j, :] = m
                cov[i + j, :, i, :] = m.T
    return cov.reshape(n * k, n * k)


_row = None


def _call_row(i):
    return _row(i)


def catalogue_masks(survey, sources, lens_mask, nside=None, coarse=256):
    """The masks, noise and normalisation of the catalogue estimator
    (:mod:`sp_validation.measure_3x2pt`) at ``nside`` (the recipe's by
    default): ``(masks, noise, norm, shot)`` for :class:`Couplings` and
    :func:`gaussian`.

    ``masks``: ``g`` the lens coverage; ``l<i>`` source bin i's weighted
    density, the source footprint's coverage times its galaxies' sum of w per
    nside-``coarse`` pixel over the covered area there, which keeps the
    galaxies' shot noise out of the mask; ``vl<i>`` its noise-variance map,
    sum w^2 (e1^2 + e2^2) / 2 per area, whose own shot noise ``shot`` holds.
    ``norm``: the estimator's normalisation of each pair
    (:func:`measure_3x2pt.norms` on the catalogue fields and ``lens_mask``);
    ``noise``: each field's noise bias, a source bin's its mean noise variance
    over its normalisation.
    ``sources``: the catalogue mocks' galaxies (``ra, dec, e1, e2, w, bin``)."""
    import healpy as hp
    import pymaster as nmt

    from sp_validation import measure_3x2pt

    masks = survey.masks(nside)
    nside = hp.npix2nside(len(masks["l"]))
    footprint = masks.pop("l")
    parent = hp.nest2ring(
        coarse, hp.ring2nest(nside, np.arange(len(footprint))) // (nside // coarse) ** 2
    )
    area = np.bincount(parent, footprint, minlength=12 * coarse**2)
    area = area * hp.nside2pixarea(nside)
    shot = {}
    for i in range(survey.n_source):
        rows = sources["bin"] == i
        ra, dec = sources["ra"][rows], sources["dec"][rows]
        w = sources["w"][rows].astype(float)
        pix = hp.ang2pix(coarse, ra, dec, lonlat=True)
        density = np.bincount(pix, w, minlength=len(area)) / np.where(area > 0, area, 1)
        masks[f"l{i}"] = footprint * density[parent]
        v = w**2 * (sources["e1"][rows].astype(float) ** 2 + sources["e2"][rows] ** 2) / 2
        pix = hp.ang2pix(nside, ra, dec, lonlat=True)
        masks[f"vl{i}"] = np.bincount(pix, v, minlength=len(footprint))
        masks[f"vl{i}"] /= hp.nside2pixarea(nside)
        shot[f"vl{i}"] = float(np.sum(v**2) / (4 * np.pi))

    lmax_mask = 3 * hp.npix2nside(len(lens_mask)) - 1
    lens = nmt.NmtField(lens_mask, None, spin=0, lmax=survey["lmax"])
    fields = {f: lens for f in survey.fields if f[0] == "g"}
    for i in range(survey.n_source):
        fields[f"l{i}"] = measure_3x2pt.source_field(survey, sources, i, lmax_mask)
    norm = measure_3x2pt.norms(survey, fields)
    bias = noise(survey, {k: m for k, m in masks.items() if k[0] != "v"})
    for i in range(survey.n_source):
        f = f"l{i}"
        bias[f] = float(np.mean(masks["v" + f]) / norm[f, f])
    return masks, bias, norm, shot


def super_sample(survey, masks, op, processes=24):
    """The super-sample covariance of the bands (layout of :func:`gaussian`);
    ``op`` from :func:`operators`.

    Lens magnification is not in this term: a counts tracer here carries its bias
    in the halo-model response, which a magnification kernel (bias one, matter
    response) cannot share, so it would need each spectrum split into its density
    and magnification parts. It vanishes for slopes s = 0.4 (5s - 2 = 0)."""
    import healpy as hp
    import pyccl as ccl
    from scipy.interpolate import CubicSpline

    c = survey["cosmology"]
    cosmo = ccl.Cosmology(
        Omega_c=c["omch2"] / c["h"] ** 2,
        Omega_b=c["ombh2"] / c["h"] ** 2,
        h=c["h"],
        n_s=c["n_s"],
        A_s=1e-10 * np.exp(c["logA"]),
        m_nu=c["m_nu"],
        mass_split="single",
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
    # tracers: unit bias (bias is in the response) and NLA (pyccl's sign);
    # magnification is left out (see super_sample)
    pivot, eta = survey["probe"]["ia_z_pivot"], c["eta_IA"]
    tracers, bias = {}, {}
    for f in survey.fields:
        nz, z = survey.nz[f], survey.z
        if f[0] == "g":
            tracers[f] = ccl.NumberCountsTracer(
                cosmo, has_rsd=False, dndz=(z, nz), bias=(z, np.ones_like(z))
            )
            bias[f] = survey["lenses"]["bias"][int(f[1:])]
        else:
            ia = (z, c["A_IA"] * ((1 + z) / (1 + pivot)) ** eta)
            tracers[f] = ccl.WeakLensingTracer(cosmo, dndz=(z, nz), ia_bias=ia)
            bias[f] = 1.0

    # response pieces on an (a, k) grid: R0 = (47/21 - dlnP/dlnk / 3) P_L + I_1^2,
    # P_hm = P_L + I_0^2 (pyccl's halomod_Tk3D_SSC_linear_bias, term by term)
    a_arr = np.linspace(1 / (1 + 4.0), 1.0, 48)
    lk = np.linspace(np.log(1e-4), np.log(1e2), 160)
    k = np.exp(lk)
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
    pl, p2 = cosmo.get_linear_power(), ccl.halos.Profile2pt()
    r0, phm = np.zeros((len(a_arr), len(k))), np.zeros((len(a_arr), len(k)))
    for i, a in enumerate(a_arr):
        norm = prof.get_normalization(cosmo, a, hmc=hmc) ** 2
        pk = pl(k, a)
        i1 = hmc.I_1_2(cosmo, k, a, prof, prof2=prof, prof_2pt=p2)
        i0 = hmc.I_0_2(cosmo, k, a, prof, prof2=prof, prof_2pt=p2)
        r0[i] = (47 / 21 - pl(k, a, derivative=True) / 3) * pk + i1 / norm
        phm[i] = pk + i0 / norm

    def response(a, b):
        counter = (a[0] == "g") * bias[a] + (b[0] == "g") * bias[b]
        return bias[a] * bias[b] * (r0 - counter * phm)

    # sigma_B^2 of each pair's window, the product of its two masks
    nside = survey["nside"]
    products = ("gg", "gl", "ll")
    alm = {w: hp.map2alm(masks[w[0]] * masks[w[1]], iter=0) for w in products}
    area = {w: 4 * np.pi * np.mean(masks[w[0]] * masks[w[1]]) for w in products}
    a_s2 = np.linspace(1 / (1 + 4.5), 1.0, 96)
    sigma2 = {}
    for u in products:
        for v in products:
            wl = (2 * np.arange(3 * nside) + 1) * hp.alm2cl(alm[u], alm[v])
            wl = wl / (area[u] * area[v])
            sigma2[u, v] = (a_s2, ccl.sigma2_B_from_mask(cosmo, a_s2, mask_wl=wl))

    # multipole nodes, and the spline of l(l+1) l'(l'+1) Cov in ln l to every ell
    lmax = survey["lmax"]
    nodes = np.geomspace(2, lmax, 36)
    ell = np.arange(lmax + 1.0)
    interp = np.zeros((lmax + 1, len(nodes)))
    for n in range(len(nodes)):
        spline = CubicSpline(np.log(nodes), np.eye(len(nodes))[n])
        interp[2:, n] = (
            spline(np.log(ell[2:]))
            * nodes[n]
            * (nodes[n] + 1)
            / (ell[2:] * (ell[2:] + 1))
        )
    opi = np.einsum("ibl,ln->ibn", op, interp)
    pairs = survey.pairs

    def window(a, b):
        return "".join(sorted((a[0], b[0])))

    def block(ij):
        i, j = ij
        (a, b), (c, d) = pairs[i], pairs[j]
        tk = ccl.Tk3D(
            a_arr=a_arr,
            lk_arr=lk,
            pk1_arr=response(a, b),
            pk2_arr=response(c, d),
            is_logt=False,
        )
        cov = ccl.angular_cl_cov_SSC(
            cosmo,
            tracers[a],
            tracers[b],
            tracer3=tracers[c],
            tracer4=tracers[d],
            ell=nodes,
            t_of_kk_a=tk,
            sigma2_B=sigma2[window(a, b), window(c, d)],
        ).T
        return i, j, opi[i] @ cov @ opi[j].T

    n, nb = len(pairs), op.shape[1]
    out = np.zeros((n, nb, n, nb))
    global _block
    _block = block
    todo = [(i, j) for i in range(n) for j in range(i, n)]
    with mp.get_context("fork").Pool(processes) as pool:
        for i, j, m in pool.imap_unordered(_call_block, todo, chunksize=4):
            out[i, :, j, :] = m
            out[j, :, i, :] = m.T
    out = out.reshape(n * nb, n * nb)
    return 0.5 * (out + out.T)


_block = None


def _call_block(ij):
    return _block(ij)
