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
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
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

    starts = np.array(edges[:-1]) - lo
    w = np.concatenate([B[i, edges[i] : edges[i + 1]] for i in range(len(B))])
    inv_2l1 = 1.0 / (2 * ell[lo:hi] + 1)
    n, k = len(pairs), len(B)

    # Group all pair-block contributions by unique coupling matrix key so each
    # (n_ell x n_ell) Xi matrix is loaded once, factored over the legs that
    # touch it via O(n_ell^2) column reductions, and immediately freed.
    by_xi = {}
    for i, (a, b) in enumerate(pairs):
        for j, (c, d) in enumerate(pairs[i:]):
            scale = 0.5 / (norm[a, b] * norm[c, d])
            for p, q in ((a, c), (b, d)), ((a, d), (b, c)):
                for ix, x in enumerate(legs[p]):
                    for iy, y in enumerate(legs[q]):
                        xk = key(x[:2], y[:2])
                        by_xi.setdefault(xk, []).append((i, i + j, p, ix, q, iy, scale))

    lock = threading.Lock()
    items = sorted(by_xi.items())

    def _accumulate_one_xi(ee, entries, local_cov):
        xi_mat = (
            np.asarray(ee[lo:hi, lo:hi], dtype=float)
            * (inv_2l1 * w)[None, :]
            * w[:, None]
        )
        t_cache = {}

        def get_t(tag, vec):
            res = t_cache.get(tag)
            if res is None:
                res = np.add.reduceat(xi_mat * vec[None, :], starts, axis=1)
                t_cache[tag] = res
            return res

        for i, j, lp, ix, lq, iy, scale in entries:
            u = legs[lp][ix][2]
            v = legs[lq][iy][2]
            tv = get_t((lq, iy), v)
            tu = get_t((lp, ix), u)
            blk = scale * (
                np.add.reduceat(u[:, None] * tv, starts, axis=0)
                + np.add.reduceat(v[:, None] * tu, starts, axis=0)
            )
            local_cov[i, :, j, :] += blk

    def _accumulate_xi(chunk_items):
        local_cov = np.zeros((n, k, n, k))
        for ((p_win, s), (q_win, t)), entries in chunk_items:
            with lock:
                ee = couplings(p_win, q_win, s, t)
            _accumulate_one_xi(ee, entries, local_cov)
        return local_cov

    n_workers = min(max(1, int(processes)), 4, len(items)) if items else 1
    if n_workers > 1:
        buckets = [items[idx::n_workers] for idx in range(n_workers)]
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            partials = list(pool.map(_accumulate_xi, buckets))
        cov = sum(partials)
    else:
        cov = _accumulate_xi(items)

    # Mirror strict upper triangle to lower triangle
    for i in range(n):
        for j in range(i + 1, n):
            cov[j, :, i, :] = cov[i, :, j, :].T
    return cov.reshape(n * k, n * k)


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
    pixarea = hp.nside2pixarea(nside)
    ratio = (nside // coarse) ** 2
    fp_nest = hp.reorder(footprint, r2n=True)
    area_nest = np.add.reduceat(fp_nest, np.arange(0, len(fp_nest), ratio)) * pixarea
    safe_area = np.where(area_nest > 0, area_nest, 1.0)
    src_rows = measure_3x2pt._bin_indices(sources["bin"], survey.n_source)
    shot = {}
    for i, rows in enumerate(src_rows):
        ra, dec = sources["ra"][rows], sources["dec"][rows]
        w = sources["w"][rows].astype(float)
        # Single NESTED ang2pix gives both nside and coarse parent pixels
        pix_nest = hp.ang2pix(nside, ra, dec, nest=True, lonlat=True)
        coarse_nest = pix_nest // ratio
        density_nest = np.bincount(coarse_nest, w, minlength=len(area_nest)) / safe_area
        masks[f"l{i}"] = hp.reorder(fp_nest * np.repeat(density_nest, ratio), n2r=True)
        e1 = sources["e1"][rows].astype(float)
        e2 = sources["e2"][rows].astype(float)
        v = 0.5 * (w**2) * (e1**2 + e2**2)
        vl_nest = np.bincount(pix_nest, v, minlength=len(footprint)) / pixarea
        masks[f"vl{i}"] = hp.reorder(vl_nest, n2r=True)
        shot[f"vl{i}"] = float(np.sum(v**2) / (4 * np.pi))

    lmax_mask = 3 * hp.npix2nside(len(lens_mask)) - 1
    lens = nmt.NmtField(lens_mask, None, spin=0, lmax=survey["lmax"])
    fields = {f: lens for f in survey.fields if f[0] == "g"}
    for i, rows in enumerate(src_rows):
        fields[f"l{i}"] = measure_3x2pt.source_field(
            survey, sources, i, lmax_mask, _rows=rows
        )
    norm = measure_3x2pt.norms(survey, fields)
    bias = noise(survey, {k: m for k, m in masks.items() if k[0] != "v"})
    for i in range(survey.n_source):
        f = f"l{i}"
        bias[f] = float(np.mean(masks["v" + f]) / norm[f, f])
    return masks, bias, norm, shot


def _ssc_setup(survey, masks):
    """Shared pyccl cosmology, tracers, halo-model SSC response, and mask sigma_B^2."""
    import healpy as hp
    import pyccl as ccl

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
    w_g = masks["g"]
    w_l = masks["l"] if "l" in masks else masks["l0"]
    m_kind = {"g": w_g, "l": w_l}
    nside = hp.npix2nside(len(w_g))
    products = ("gg", "gl", "ll")
    alm = {w: hp.map2alm(m_kind[w[0]] * m_kind[w[1]], iter=0) for w in products}
    area = {w: 4 * np.pi * np.mean(m_kind[w[0]] * m_kind[w[1]]) for w in products}
    a_s2 = np.linspace(1 / (1 + 4.5), 1.0, 96)
    sigma2 = {}
    for u in products:
        for v in products:
            wl = (2 * np.arange(3 * nside) + 1) * hp.alm2cl(alm[u], alm[v])
            wl = wl / (area[u] * area[v])
            sigma2[u, v] = (a_s2, ccl.sigma2_B_from_mask(cosmo, a_s2, mask_wl=wl))

    return cosmo, tracers, a_arr, lk, response, sigma2


def super_sample(survey, masks, op, processes=24):
    """The super-sample covariance of the bands (layout of :func:`gaussian`);
    ``op`` from :func:`operators`.

    Lens magnification is not in this term: a counts tracer here carries its bias
    in the halo-model response, which a magnification kernel (bias one, matter
    response) cannot share, so it would need each spectrum split into its density
    and magnification parts. It vanishes for slopes s = 0.4 (5s - 2 = 0)."""
    import pyccl as ccl
    from scipy.interpolate import CubicSpline

    cosmo, tracers, a_arr, lk, response, sigma2 = _ssc_setup(survey, masks)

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
    if processes > 1 and "jax" not in sys.modules:
        with mp.get_context("fork").Pool(processes) as pool:
            results = list(pool.imap_unordered(_call_block, todo, chunksize=4))
    else:
        results = [block(ij) for ij in todo]
    for i, j, m in results:
        out[i, :, j, :] = m
        out[j, :, i, :] = m.T
    out = out.reshape(n * nb, n * nb)
    return 0.5 * (out + out.T)


_block = None


def _call_block(ij):
    return _block(ij)


# ---- real-space 3x2pt covariance ------------------------------------------ #
def real_space_operators(survey, lmax=None, nodes=None):
    """Annulus-averaged full-sky Wigner operators ``{stat: (n_theta, lmax + 1)}``
    for ``xip``, ``xim``, ``gammat``, and ``w`` on :attr:`Survey.theta_edges`.

    When ``nodes`` is omitted, the Gauss-Legendre order scales with
    ``lmax * max(diff(edges_rad))`` so high-multipole Wigner oscillations in
    wide outer annuli never alias.
    """
    from . import operators as ops

    lmax = int(survey["lmax"] if lmax is None else lmax)
    edges_rad = survey.theta_edges * ops.ARCMIN
    if nodes is None:
        max_dth = float(np.max(np.diff(edges_rad)))
        nodes = max(48, int(np.ceil(0.6 * lmax * max_dth)) + 16)
    return {
        stat: ops.angular(stat, edges_rad, lmax, nodes=nodes)
        for stat in ("xip", "xim", "gammat", "w")
    }


def real_space_gaussian(
    survey,
    masks,
    cl,
    *,
    lmax_cov=None,
    noise_bias=None,
    pair_variances=None,
    real_ops=None,
):
    """Full correlated real-space 3x2pt Gaussian covariance in :attr:`Survey.real_blocks`
    order (shape ``(n_block * n_theta, n_block * n_theta)``).

    Projects the harmonic Gaussian mode covariance (signal and mixed signal-noise)
    through the annulus-averaged Wigner operators using the mask effective sky
    fractions ``<W_a W_b> <W_c W_d> / <W_a W_b W_c W_d>``. Supports both binary
    coverage maps (``{"g", "l"}``) and per-bin catalogue masks
    (``{"g", "l0", ..., "vl0", ...}`` from :func:`catalogue_masks`), where the
    mixed signal-noise leg uses each field's noise-variance map ``v<field>`` when
    present.

    Pure shape/shot noise is strictly diagonal in angular bin and vanishes
    identically for ``xi+ x xi-``; when ``pair_variances`` ``(n_block, n_theta)``
    (measured TreeCorr shot/shape noise variance) is provided, that exact
    catalogue pair-count diagonal is used, otherwise the exact closed-form
    annulus limit ``c * N_a N_b * inv_fsky / (4 pi Delta_Omega_b)`` is used so
    small angular bins never suffer finite-``lmax`` white-noise truncation.
    """
    from . import operators as ops

    lmax = int(cl.shape[1] - 1 if lmax_cov is None else lmax_cov)
    if cl.shape[1] < lmax + 1:
        raise ValueError(f"cl lmax ({cl.shape[1] - 1}) < lmax_cov ({lmax})")
    ops_map = real_ops or real_space_operators(survey, lmax=lmax)
    blocks = survey.real_blocks
    n_blk = len(blocks)
    n_th = len(survey.theta_nom)

    pair_idx = {p: k for k, p in enumerate(survey.pairs)}

    def get_cl(a, b):
        return cl[pair_idx[(a, b)] if (a, b) in pair_idx else pair_idx[(b, a)]][
            : lmax + 1
        ]

    mk = {f: _key(masks, f) for f in survey.fields}
    base_masks = {k: m for k, m in masks.items() if not k.startswith("v")}
    nb = noise_bias or noise(survey, base_masks)

    # Precompute <W_a W_b> and 4-point mask overlaps; for a noise leg on field a
    # with a noise-variance map v<a>, its normalized window is V_a / <V_a>.
    w_norm_mean = {k: float(np.mean(masks[k])) for k in masks}
    m2 = {}

    def mean2(ka, kb):
        key = (ka, kb) if ka <= kb else (kb, ka)
        if key not in m2:
            m2[key] = float(np.mean(masks[ka] * masks[kb]))
        return m2[key]

    m4 = {}

    def inv_fsky(ka, kb, kc, kd, kp1, kq1, kp2, kq2, v1=None, v2=None):
        """Effective 1/f_sky for Cov(ab, cd) contraction (p1 q1)(p2 q2) with
        at most one noise-variance map ``v1`` (replacing p1 q1) or ``v2`` (p2 q2)."""
        denom = mean2(ka, kb) * mean2(kc, kd)
        if v1 is None and v2 is None:
            key = tuple(sorted((ka, kb, kc, kd)))
            if key not in m4:
                m4[key] = float(np.mean(masks[ka] * masks[kb] * masks[kc] * masks[kd]))
            return m4[key] / denom
        if v1 is not None:
            key = ("v1", v1, tuple(sorted((kp2, kq2))))
            if key not in m4:
                m4[key] = float(np.mean(masks[v1] * masks[kp2] * masks[kq2]))
            scale = mean2(kp1, kq1) / w_norm_mean[v1]
            return m4[key] * scale / denom
        key = ("v1", v2, tuple(sorted((kp1, kq1))))
        if key not in m4:
            m4[key] = float(np.mean(masks[v2] * masks[kp1] * masks[kq1]))
        scale = mean2(kp2, kq2) / w_norm_mean[v2]
        return m4[key] * scale / denom

    def v_key(field):
        vk = "v" + field
        return vk if vk in masks else None

    ell = np.arange(lmax + 1, dtype=float)
    inv_2l1 = np.zeros_like(ell)
    inv_2l1[2:] = 1.0 / (2.0 * ell[2:] + 1.0)

    cov_sv_mix = np.zeros((n_blk, n_th, n_blk, n_th), dtype=float)

    for i in range(n_blk):
        _, st1, a, b = blocks[i]
        t1 = ops_map[st1]
        ka, kb = mk[a], mk[b]
        for j in range(i, n_blk):
            _, st2, c, d = blocks[j]
            t2 = ops_map[st2]
            kc, kd = mk[c], mk[d]

            # Two Wick contractions: (ac)(bd) + (ad)(bc)
            sv_mix_ell = np.zeros(lmax + 1, dtype=float)

            for p1, q1, p2, q2, kp1, kq1, kp2, kq2 in (
                (a, c, b, d, ka, kc, kb, kd),
                (a, d, b, c, ka, kd, kb, kc),
            ):
                s1 = get_cl(p1, q1)
                s2 = get_cl(p2, q2)
                # Signal x signal
                sv_mix_ell += s1 * s2 * inv_fsky(ka, kb, kc, kd, kp1, kq1, kp2, kq2)
                # Mixed signal x noise
                if p1 == q1:
                    sv_mix_ell += (
                        nb[p1]
                        * s2
                        * inv_fsky(ka, kb, kc, kd, kp1, kq1, kp2, kq2, v1=v_key(p1))
                    )
                if p2 == q2:
                    sv_mix_ell += (
                        s1
                        * nb[p2]
                        * inv_fsky(ka, kb, kc, kd, kp1, kq1, kp2, kq2, v2=v_key(p2))
                    )

            blk_sv = (t1 * (sv_mix_ell * inv_2l1)[None, :]) @ t2.T
            cov_sv_mix[i, :, j, :] = blk_sv
            cov_sv_mix[j, :, i, :] = blk_sv.T

    cov_noise = np.zeros((n_blk, n_th, n_blk, n_th), dtype=float)
    if pair_variances is not None:
        pv = np.asarray(pair_variances, float)
        if pv.shape != (n_blk, n_th):
            raise ValueError(
                f"pair_variances must have shape {(n_blk, n_th)}, got {pv.shape}"
            )
        for i in range(n_blk):
            cov_noise[i, np.arange(n_th), i, np.arange(n_th)] = pv[i]
    else:
        edges_rad = survey.theta_edges * ops.ARCMIN
        d_omega = 2.0 * np.pi * (np.cos(edges_rad[:-1]) - np.cos(edges_rad[1:]))
        for i, (_, st, a, b) in enumerate(blocks):
            ka, kb = mk[a], mk[b]
            bb_factor = 2.0 if st in ("xip", "xim") else 1.0
            sym_factor = 2.0 if a == b else 1.0
            fsky_inv = inv_fsky(ka, kb, ka, kb, ka, ka, kb, kb)
            diag_n = (bb_factor * sym_factor * nb[a] * nb[b] * fsky_inv) / (
                4.0 * np.pi * d_omega
            )
            cov_noise[i, np.arange(n_th), i, np.arange(n_th)] = diag_n

    cov = (cov_sv_mix + cov_noise).reshape(n_blk * n_th, n_blk * n_th)
    return 0.5 * (cov + cov.T)


def real_space_ssc(survey, masks, *, lmax_cov=None, processes=24, real_ops=None):
    """Super-sample covariance of the real-space 3x2pt vector in
    :attr:`Survey.real_blocks` order, projecting ``pyccl``'s halo-model SSC
    through the annulus-averaged Wigner operators."""
    import pyccl as ccl
    from scipy.interpolate import CubicSpline

    lmax = int(survey["lmax"] if lmax_cov is None else lmax_cov)
    ops_map = real_ops or real_space_operators(survey, lmax=lmax)
    cosmo, tracers, a_arr, lk, response, sigma2 = _ssc_setup(survey, masks)

    nodes = np.geomspace(2, lmax, 40)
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
    proj = {st: op @ interp for st, op in ops_map.items()}
    blocks = survey.real_blocks
    unique_pairs = sorted({(a, b) for _, _, a, b in blocks})
    pair_to_idx = {p: i for i, p in enumerate(unique_pairs)}

    def window(a, b):
        return "".join(sorted((a[0], b[0])))

    def ssc_pair(ij):
        i, j = ij
        (a, b), (c, d) = unique_pairs[i], unique_pairs[j]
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
        return i, j, cov

    global _block
    _block = ssc_pair
    todo = [
        (i, j) for i in range(len(unique_pairs)) for j in range(i, len(unique_pairs))
    ]
    pair_cov = {}
    if processes > 1 and "jax" not in sys.modules:
        with mp.get_context("fork").Pool(processes) as pool:
            results = list(pool.imap_unordered(_call_block, todo, chunksize=4))
    else:
        results = [ssc_pair(ij) for ij in todo]
    for i, j, m in results:
        pair_cov[i, j] = m
        pair_cov[j, i] = m.T

    n_blk = len(blocks)
    n_th = len(survey.theta_nom)
    out = np.zeros((n_blk, n_th, n_blk, n_th), dtype=float)
    for i in range(n_blk):
        _, st1, a, b = blocks[i]
        pi = pair_to_idx[(a, b)]
        for j in range(i, n_blk):
            _, st2, c, d = blocks[j]
            pj = pair_to_idx[(c, d)]
            m = proj[st1] @ pair_cov[pi, pj] @ proj[st2].T
            out[i, :, j, :] = m
            out[j, :, i, :] = m.T
    out = out.reshape(n_blk * n_th, n_blk * n_th)
    return 0.5 * (out + out.T)
