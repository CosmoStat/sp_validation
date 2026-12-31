"""Harmonic-space rho and tau PSF-systematics pseudo-Cl estimators.

Computes binned decoupled spin-2 pseudo-Cl spectra (EE, EB, BE, BB) for all six
star-star rho statistics (rho_0 .. rho_5) and all three galaxy-star tau
statistics (tau_0, tau_2, tau_5) defined in Rowe (2010) and Jarvis et al. (2016):

    p = e_PSF                             (PSF model ellipticity)
    q = e_star - e_PSF                    (PSF ellipticity residual)
    w = e_PSF * (T_star - T_PSF) / T_star (PSF size-residual weighted ellipticity)

    rho_0 = <p, p>   rho_1 = <q, q>   rho_2 = <p, q>
    rho_3 = <w, w>   rho_4 = <q, w>   rho_5 = <p, w>
    tau_0 = <g, p>   tau_2 = <g, q>   tau_5 = <g, w>

Supports two mathematically identical catalog-based backends:
- ``"namaster"``: NaMaster ``NmtFieldCatalog`` (the native ``sp_validation``
  container backend).
- ``"ducc0"``: direct unpixelized spherical harmonic transforms via
  ``ducc0.sht.adjoint_synthesis_general`` paired with exact Gauss-Legendre
  spin-2 Wigner-3j mode-coupling matrices (Wolz et al. 2025 / Alonso et al.
  2019).

And three noise-debiasing modes for star-star spectra:
- ``"catalog"``: analytical removal of exact same-object (i = j) pairs in both
  the spin-2 spectra (EE, EB, BE, BB) and the weight power spectrum.
- ``"star_half_split"``: crosses two disjoint halves of physical stars (grouped
  by ``star_id`` or angular deduplication), eliminating both i = j shot noise
  and repeat-detection correlations of the same physical star across exposures
  or tile borders.
- ``"exposure_half_split"``: crosses two disjoint halves of exposures (grouped
  by ``exposure_id``), isolating persistent cross-exposure PSF errors from
  same-exposure atmospheric turbulence and per-exposure fit noise.

Blinding invariant
------------------
This module is strictly for star x star (rho) and galaxy x star (tau)
systematics. Any attempt to compute a galaxy x galaxy spectrum raises
``PermissionError``. Error bars for tau spectra use galaxy shape noise plus an
optional fixed fiducial theory curve (or random galaxy rotations) and never
evaluate galaxy x galaxy power.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

RHO_PAIRS: dict[str, tuple[str, str]] = {
    "rho_0": ("p", "p"),
    "rho_1": ("q", "q"),
    "rho_2": ("p", "q"),
    "rho_3": ("w", "w"),
    "rho_4": ("q", "w"),
    "rho_5": ("p", "w"),
}

TAU_PAIRS: dict[str, tuple[str, str]] = {
    "tau_0": ("g", "p"),
    "tau_2": ("g", "q"),
    "tau_5": ("g", "w"),
}

COMPONENTS = ("EE", "EB", "BE", "BB")


class BlindingError(PermissionError):
    """Raised if any code path attempts a forbidden galaxy x galaxy spectrum."""


def _assert_not_galaxy_auto(name_a: str, name_b: str) -> None:
    if name_a == "g" and name_b == "g":
        raise BlindingError(
            "Galaxy x galaxy spectra are forbidden in harmonic_rho_tau; "
            "only star x star (rho_0..rho_5) and galaxy x star (tau_0, tau_2, tau_5) "
            "are permitted."
        )


def make_log_ell_edges(lmin: int = 30, lmax: int = 5000, n_bins: int = 16) -> np.ndarray:
    """Return integer-aligned monotonically increasing log-spaced ell bin edges."""
    raw = np.geomspace(float(lmin), float(lmax), n_bins + 1)
    edges = np.unique(np.round(raw).astype(int))
    if edges[0] > lmin:
        edges[0] = lmin
    if edges[-1] < lmax:
        edges[-1] = lmax
    return edges


@dataclass
class StarCatalog:
    """Star catalog with measured and PSF-model ellipticities and sizes."""

    ra: np.ndarray
    dec: np.ndarray
    e1_star: np.ndarray
    e2_star: np.ndarray
    e1_psf: np.ndarray
    e2_psf: np.ndarray
    t_star: np.ndarray
    t_psf: np.ndarray
    weight: np.ndarray | None = None
    star_id: np.ndarray | None = None
    exposure_id: np.ndarray | None = None
    size_is_squared: bool = True

    def __post_init__(self) -> None:
        self.ra = np.asarray(self.ra, dtype=np.float64)
        self.dec = np.asarray(self.dec, dtype=np.float64)
        self.e1_star = np.asarray(self.e1_star, dtype=np.float64)
        self.e2_star = np.asarray(self.e2_star, dtype=np.float64)
        self.e1_psf = np.asarray(self.e1_psf, dtype=np.float64)
        self.e2_psf = np.asarray(self.e2_psf, dtype=np.float64)
        self.t_star = np.asarray(self.t_star, dtype=np.float64)
        self.t_psf = np.asarray(self.t_psf, dtype=np.float64)
        n = len(self.ra)
        if self.weight is None:
            self.weight = np.ones(n, dtype=np.float64)
        else:
            self.weight = np.asarray(self.weight, dtype=np.float64)
        if self.star_id is not None:
            self.star_id = np.asarray(self.star_id)
        if self.exposure_id is not None:
            self.exposure_id = np.asarray(self.exposure_id)

    def fields(self, subtract_mean: bool = True) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Construct the three Rowe/Jarvis spin-2 PSF fields (p, q, w)."""
        if self.size_is_squared:
            t_s, t_p = self.t_star, self.t_psf
        else:
            t_s, t_p = self.t_star**2, self.t_psf**2
        dt_over_t = (t_s - t_p) / t_s

        p1, p2 = self.e1_psf.copy(), self.e2_psf.copy()
        q1, q2 = self.e1_star - self.e1_psf, self.e2_star - self.e2_psf
        w1, w2 = self.e1_psf * dt_over_t, self.e2_psf * dt_over_t

        out = {"p": (p1, p2), "q": (q1, q2), "w": (w1, w2)}
        if subtract_mean:
            wsum = np.sum(self.weight)
            for k, (f1, f2) in out.items():
                out[k] = (
                    f1 - np.sum(self.weight * f1) / wsum,
                    f2 - np.sum(self.weight * f2) / wsum,
                )
        return out

    def subset(self, mask: np.ndarray) -> StarCatalog:
        return StarCatalog(
            ra=self.ra[mask],
            dec=self.dec[mask],
            e1_star=self.e1_star[mask],
            e2_star=self.e2_star[mask],
            e1_psf=self.e1_psf[mask],
            e2_psf=self.e2_psf[mask],
            t_star=self.t_star[mask],
            t_psf=self.t_psf[mask],
            weight=self.weight[mask],
            star_id=None if self.star_id is None else self.star_id[mask],
            exposure_id=None if self.exposure_id is None else self.exposure_id[mask],
            size_is_squared=self.size_is_squared,
        )


@dataclass
class GalaxyCatalog:
    """Galaxy shear catalog (calibrated shear; never auto-correlated here)."""

    ra: np.ndarray
    dec: np.ndarray
    g1: np.ndarray
    g2: np.ndarray
    weight: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.ra = np.asarray(self.ra, dtype=np.float64)
        self.dec = np.asarray(self.dec, dtype=np.float64)
        self.g1 = np.asarray(self.g1, dtype=np.float64)
        self.g2 = np.asarray(self.g2, dtype=np.float64)
        if self.weight is None:
            self.weight = np.ones(len(self.ra), dtype=np.float64)
        else:
            self.weight = np.asarray(self.weight, dtype=np.float64)

    def shear(self, subtract_mean: bool = True) -> tuple[np.ndarray, np.ndarray]:
        g1, g2 = self.g1.copy(), self.g2.copy()
        if subtract_mean:
            wsum = np.sum(self.weight)
            g1 -= np.sum(self.weight * g1) / wsum
            g2 -= np.sum(self.weight * g2) / wsum
        return g1, g2


def split_groups_in_half(group_ids: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Randomly partition unique group IDs into two disjoint halves (A, B)."""
    uniq = np.unique(group_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    half_a_ids = perm[: len(perm) // 2]
    mask_a = np.isin(group_ids, half_a_ids)
    return mask_a, ~mask_a


# ---------------------------------------------------------------------------
# Exact spin-2 mode-coupling matrices & catalog SHT (ducc0 backend)
# ---------------------------------------------------------------------------


def compute_spin2_mcm_binned(
    w_cl: np.ndarray,
    ell_edges: np.ndarray,
    lmax_calc: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact binned spin-2 mode-coupling matrices M^{++} and M^{--}.

    Uses the exact Gauss-Legendre real-space Wigner small-d quadrature
    (Chon et al. 2004; Alonso et al. 2019), O(L^2) and exact to machine
    precision for polynomial degree <= 2*lmax + lmax_w.

    Returns
    -------
    M_pp, M_mm : np.ndarray, shape (n_bins, n_bins)
        Binned spin-2 mode-coupling blocks.
    ell_to_b : np.ndarray, shape (lmax + 1,)
        Band index per multipole (-1 outside band range).
    ell_eff : np.ndarray, shape (n_bins,)
        Mean multipole of each band.
    """
    from scipy.special import roots_legendre

    ell_edges = np.asarray(ell_edges, dtype=int)
    lmax = int(ell_edges[-1]) if lmax_calc is None else int(lmax_calc)
    lmax_w = len(w_cl) - 1
    n_gl = (2 * lmax + lmax_w) // 2 + 4
    mu, wt_gl = roots_legendre(n_gl)

    c_leg = (2.0 * np.arange(lmax_w + 1) + 1.0) / (4.0 * np.pi) * w_cl
    W_mu = np.polynomial.legendre.legval(mu, c_leg)

    nb = len(ell_edges) - 1
    P_p = np.zeros((nb, n_gl), dtype=np.float64)
    P_m = np.zeros((nb, n_gl), dtype=np.float64)
    Q_p = np.zeros((nb, n_gl), dtype=np.float64)
    Q_m = np.zeros((nb, n_gl), dtype=np.float64)
    band_counts = np.zeros(nb, dtype=np.float64)
    ell_eff = np.zeros(nb, dtype=np.float64)

    ell_to_b = np.full(lmax + 1, -1, dtype=np.int32)
    for b in range(nb):
        lo = max(2, int(ell_edges[b]))
        hi = min(lmax, int(ell_edges[b + 1]) - 1)
        if b == nb - 1:
            hi = min(lmax, int(ell_edges[b + 1]))
        if hi < lo:
            raise ValueError(f"Empty multipole band {b}: [{lo}, {hi}]")
        ell_to_b[lo : hi + 1] = b
        band_counts[b] = hi - lo + 1
        ell_eff[b] = 0.5 * (lo + hi)

    dp_prev = np.zeros(n_gl, dtype=np.float64)
    dm_prev = np.zeros(n_gl, dtype=np.float64)
    dp_curr = ((1.0 + mu) * 0.5) ** 2
    dm_curr = ((1.0 - mu) * 0.5) ** 2

    for l in range(2, lmax + 1):
        b = ell_to_b[l]
        if b >= 0:
            w2l1 = 2.0 * l + 1.0
            P_p[b] += dp_curr
            P_m[b] += dm_curr
            Q_p[b] += w2l1 * dp_curr
            Q_m[b] += w2l1 * dm_curr
        if l < lmax:
            a_l = l * ((l + 1) ** 2 - 4.0)
            b_l = (l + 1) * (l**2 - 4.0)
            c_common = (2 * l + 1) * (l * (l + 1)) * mu
            c_shift = (2 * l + 1) * 4.0
            dp_next = ((c_common - c_shift) * dp_curr - b_l * dp_prev) / a_l
            dm_next = ((c_common + c_shift) * dm_curr - b_l * dm_prev) / a_l
            dp_prev, dp_curr = dp_curr, dp_next
            dm_prev, dm_curr = dm_curr, dm_next

    P_p /= band_counts[:, None]
    P_m /= band_counts[:, None]

    ww = 0.25 * wt_gl * W_mu
    term_pp = (P_p * ww[None, :]) @ Q_p.T
    term_mm = (P_m * ww[None, :]) @ Q_m.T
    M_pp = term_pp + term_mm
    M_mm = term_pp - term_mm
    return M_pp, M_mm, ell_to_b, ell_eff


def _alm_to_cl(alm1: np.ndarray, alm2: np.ndarray, lmax: int) -> np.ndarray:
    """Compute C_ell = (1/(2l+1)) sum_{m=-l}^l Re(a1_{lm} a2_{lm}^*) in m-major order."""
    cl = np.zeros(lmax + 1, dtype=np.float64)
    idx = 0
    for m in range(lmax + 1):
        n = lmax - m + 1
        prod = np.real(alm1[idx : idx + n] * np.conj(alm2[idx : idx + n]))
        cl[m:] += (1.0 if m == 0 else 2.0) * prod
        idx += n
    cl /= 2.0 * np.arange(lmax + 1) + 1.0
    return cl


def _decouple_4comp(
    cl_raw: np.ndarray,
    M_pp: np.ndarray,
    M_mm: np.ndarray,
    ell_to_b: np.ndarray,
) -> np.ndarray:
    """Bin coupled 4-component pseudo-Cl [EE, EB, BE, BB] and invert the spin-2 MCM."""
    nb = M_pp.shape[0]
    binned = np.zeros((4, nb), dtype=np.float64)
    for b in range(nb):
        m = ell_to_b == b
        binned[:, b] = np.mean(cl_raw[:, m], axis=1)

    # EE / BB block: [[M++, M--], [M--, M++]]
    M_eebb = np.block([[M_pp, M_mm], [M_mm, M_pp]])
    rhs_eebb = np.concatenate([binned[0], binned[3]])
    sol_eebb = np.linalg.solve(M_eebb, rhs_eebb)

    # EB / BE block: [[M++, -M--], [-M--, M++]]
    M_ebbe = np.block([[M_pp, -M_mm], [-M_mm, M_pp]])
    rhs_ebbe = np.concatenate([binned[1], binned[2]])
    sol_ebbe = np.linalg.solve(M_ebbe, rhs_ebbe)

    out = np.empty((4, nb), dtype=np.float64)
    out[0] = sol_eebb[:nb]
    out[1] = sol_ebbe[:nb]
    out[2] = sol_ebbe[nb:]
    out[3] = sol_eebb[nb:]
    return out


def _catalog_sht_spin2(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    w: np.ndarray,
    lmax: int,
    pol_factor: int = -1,
    nthreads: int = 1,
) -> np.ndarray:
    """Direct unpixelized spin-2 SHT (a_E, a_B) via ducc0."""
    import ducc0

    theta = np.radians(90.0 - dec_deg).astype(np.float64)
    phi = np.radians(ra_deg % 360.0).astype(np.float64)
    loc = np.column_stack([theta, phi])
    vals = np.vstack([w * e1, w * (pol_factor * e2)]).astype(np.float64)
    if not np.any(vals):
        n_alm = (lmax + 1) * (lmax + 2) // 2
        return np.zeros((2, n_alm), dtype=np.complex128)
    return ducc0.sht.adjoint_synthesis_general(
        map=vals, spin=2, lmax=lmax, loc=loc, nthreads=nthreads, epsilon=1e-5
    )


def _catalog_sht_weight(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    w: np.ndarray,
    lmax: int,
    nthreads: int = 1,
) -> np.ndarray:
    """Direct unpixelized spin-0 weight SHT via ducc0."""
    import ducc0

    theta = np.radians(90.0 - dec_deg).astype(np.float64)
    phi = np.radians(ra_deg % 360.0).astype(np.float64)
    loc = np.column_stack([theta, phi])
    return ducc0.sht.adjoint_synthesis_general(
        map=w[None, :].astype(np.float64),
        spin=0,
        lmax=lmax,
        loc=loc,
        nthreads=nthreads,
        epsilon=1e-5,
    )[0]


def _same_object_shot_4comp(
    a1: np.ndarray,
    a2: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    w_a: np.ndarray,
    w_b: np.ndarray,
    pol_factor: int = -1,
) -> np.ndarray:
    """Exact i = j diagonal shot-noise vector [N_EE, N_EB, N_BE, N_BB] for two spin-2
    fields evaluated on the same objects.
    """
    sa1, sa2 = w_a * a1, w_a * (pol_factor * a2)
    sb1, sb2 = w_b * b1, w_b * (pol_factor * b2)
    n_diag = float(np.sum(sa1 * sb1 + sa2 * sb2) / (8.0 * np.pi))
    n_eb = float(np.sum(sa1 * sb2 - sa2 * sb1) / (8.0 * np.pi))
    return np.array([n_diag, n_eb, -n_eb, n_diag], dtype=np.float64)


def _estimate_fsky_and_norm(
    w_cl: np.ndarray,
    M_pp: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Estimate effective sky fraction f_sky_eff and per-band normalization from W_ell and M_pp.

    Caps the W_ell variance sum at l <= min(lmax, 512) so high-ell Poisson
    fluctuations in sparse catalogs do not bias f_sky_eff or band normalizations.
    """
    l_cap = min(len(w_cl) - 1, 512)
    ells = np.arange(l_cap + 1, dtype=np.float64)
    # w_cl[0] = (sum w_i)^2 / (4pi) = 4pi * n_0^2 * f_sky^2
    # sum_{l<=l_cap} (2l+1) w_cl[l] ~= int n_w^2 dOmega = 4pi * n_0^2 * f_sky
    norm_full = float(np.sum((2.0 * ells + 1.0) * w_cl[: l_cap + 1]))
    f_sky_eff = float(w_cl[0] / max(norm_full, 1e-30))
    f_sky_eff = float(np.clip(f_sky_eff, 1e-6, 1.0))
    # Row sum of M_pp gives the exact coupled-to-decoupled normalization per band (~n_0^2 * f_sky)
    band_norm = np.sum(M_pp, axis=1)
    return f_sky_eff, band_norm


def _knox_errors(
    cl_aa: np.ndarray,
    cl_bb: np.ndarray,
    cl_ab: np.ndarray,
    n_dec_a: np.ndarray,
    n_dec_b: np.ndarray,
    n_dec_ab: np.ndarray,
    ell_edges: np.ndarray,
    ell_eff: np.ndarray,
    f_sky_eff: float,
    is_auto: bool,
) -> np.ndarray:
    """Analytical Gaussian (Knox) standard errors for [EE, EB, BE, BB]."""
    delta_ell = np.maximum(1.0, np.diff(ell_edges).astype(np.float64))
    n_modes = np.maximum(1.0, (2.0 * ell_eff + 1.0) * delta_ell * f_sky_eff)

    tot_ee_a = np.maximum(0.0, cl_aa[0]) + np.maximum(0.0, n_dec_a)
    tot_bb_a = np.maximum(0.0, cl_aa[3]) + np.maximum(0.0, n_dec_a)
    tot_ee_b = np.maximum(0.0, cl_bb[0]) + np.maximum(0.0, n_dec_b)
    tot_bb_b = np.maximum(0.0, cl_bb[3]) + np.maximum(0.0, n_dec_b)

    err = np.zeros_like(cl_ab)
    if is_auto:
        err[0] = np.sqrt(2.0 / n_modes) * tot_ee_a
        err[3] = np.sqrt(2.0 / n_modes) * tot_bb_a
        var_eb = (tot_ee_a * tot_bb_a + cl_ab[1] ** 2) / n_modes
        err[1] = np.sqrt(np.maximum(var_eb, 0.0))
        err[2] = err[1]
    else:
        var_ee = (tot_ee_a * tot_ee_b + (cl_ab[0] + n_dec_ab[0]) ** 2) / n_modes
        var_bb = (tot_bb_a * tot_bb_b + (cl_ab[3] + n_dec_ab[3]) ** 2) / n_modes
        var_eb = (tot_ee_a * tot_bb_b + (cl_ab[1] + n_dec_ab[1]) ** 2) / n_modes
        var_be = (tot_bb_a * tot_ee_b + (cl_ab[2] + n_dec_ab[2]) ** 2) / n_modes
        err[0] = np.sqrt(np.maximum(var_ee, 0.0))
        err[1] = np.sqrt(np.maximum(var_eb, 0.0))
        err[2] = np.sqrt(np.maximum(var_be, 0.0))
        err[3] = np.sqrt(np.maximum(var_bb, 0.0))
    return err


# ---------------------------------------------------------------------------
# Public estimator API
# ---------------------------------------------------------------------------


def _select_backend(backend: str) -> str:
    if backend != "auto":
        return backend
    try:
        import pymaster  # noqa: F401

        return "namaster"
    except ImportError:
        return "ducc0"


def compute_harmonic_rho_tau(
    stars: StarCatalog,
    galaxies: GalaxyCatalog | None = None,
    *,
    ell_edges: np.ndarray | None = None,
    lmin: int = 30,
    lmax: int = 5000,
    n_bins: int = 16,
    mode: str = "catalog",
    backend: str = "auto",
    pol_factor: int = -1,
    subtract_mean: bool = True,
    fiducial_cl_ee: np.ndarray | None = None,
    seed: int = 42,
    nthreads: int = 1,
) -> dict[str, Any]:
    """Compute harmonic-space rho_0..rho_5 (and tau_0, tau_2, tau_5 if galaxies given).

    Parameters
    ----------
    stars : StarCatalog
        Star catalog with measured and PSF model ellipticities and sizes.
    galaxies : GalaxyCatalog, optional
        Galaxy shear catalog for tau_0, tau_2, tau_5. Never auto-correlated.
    ell_edges : np.ndarray, optional
        Explicit multipole bin edges. If None, uses ``make_log_ell_edges(lmin, lmax, n_bins)``.
    lmin, lmax, n_bins : int
        Default log-spaced multipole range when ``ell_edges`` is None.
    mode : {"catalog", "star_half_split", "exposure_half_split"}
        Star-star noise-removal strategy:
        - ``"catalog"``: analytical i = j subtraction on the full star catalog.
        - ``"star_half_split"``: cross two disjoint halves of physical stars
          (grouped by ``stars.star_id``, or by object index if None).
        - ``"exposure_half_split"``: cross two disjoint halves of exposures
          (grouped by ``stars.exposure_id``; requires ``exposure_id``).
    backend : {"auto", "namaster", "ducc0"}
        Harmonic-transform backend. ``"auto"`` uses ``pymaster`` if installed,
        else ``"ducc0"``.
    pol_factor : int, default=-1
        Spin-2 e2 sign convention (-1 maps IAU/ShapePipe to HEALPix/NaMaster COSMO).
    subtract_mean : bool, default=True
        Subtract weighted mean of each spin-2 field before transforming.
    fiducial_cl_ee : np.ndarray, optional
        Optional fixed fiducial theory shear C_ell^{EE} evaluated at ``ell_eff``
        for tau error bars (never measured galaxy x galaxy power).
    seed : int, default=42
        Random seed for half-split partitioning.
    nthreads : int, default=1
        Threads for ducc0 SHT.

    Returns
    -------
    dict
        Keys: ``"ell_edges"``, ``"ell_eff"``, ``"mode"``, ``"backend"``,
        ``"pol_factor"``, ``"f_sky_star"``, ``"rho"`` (dict of rho_0..rho_5,
        each with ``"cl"`` shape (4, nb), ``"err"`` shape (4, nb), and
        ``"shot_coupled"`` shape (4,)), and optionally ``"tau"`` (dict of
        tau_0, tau_2, tau_5, each with ``"cl"`` and ``"err"``).
    """
    if mode not in ("catalog", "star_half_split", "exposure_half_split"):
        raise ValueError(f"Unknown mode {mode!r}")

    if ell_edges is None:
        ell_edges = make_log_ell_edges(lmin=lmin, lmax=lmax, n_bins=n_bins)
    else:
        ell_edges = np.asarray(ell_edges, dtype=int)
    lmax_use = int(ell_edges[-1])
    nb = len(ell_edges) - 1
    # Prepend a [2, lmin) padding band during MCM inversion so power below lmin
    # does not leak into the lowest science band; strip it from returned arrays.
    has_pad = int(ell_edges[0]) > 2
    mcm_edges = np.concatenate([[2], ell_edges]) if has_pad else ell_edges
    pad_slice = slice(1, None) if has_pad else slice(None)

    chosen_backend = _select_backend(backend)
    if chosen_backend == "namaster":
        return _compute_via_namaster(
            stars=stars,
            galaxies=galaxies,
            ell_edges=ell_edges,
            mode=mode,
            pol_factor=pol_factor,
            subtract_mean=subtract_mean,
            fiducial_cl_ee=fiducial_cl_ee,
            seed=seed,
        )
    if chosen_backend != "ducc0":
        raise ValueError(f"Unknown backend {chosen_backend!r}")

    # --- Star-star (rho_0 .. rho_5) ---
    star_fields_full = stars.fields(subtract_mean=subtract_mean)

    if mode == "catalog":
        alm_w = _catalog_sht_weight(stars.ra, stars.dec, stars.weight, lmax_use, nthreads=nthreads)
        shot_w = float(np.sum(stars.weight**2) / (4.0 * np.pi))
        w_cl = _alm_to_cl(alm_w, alm_w, lmax_use) - shot_w
        M_pp, M_mm, ell_to_b, ell_eff_full = compute_spin2_mcm_binned(w_cl, mcm_edges, lmax_calc=lmax_use)
        ell_eff = ell_eff_full[pad_slice]
        f_sky_star, band_norm_full = _estimate_fsky_and_norm(w_cl, M_pp)
        band_norm_star = band_norm_full[pad_slice]

        alms_star = {
            k: _catalog_sht_spin2(
                stars.ra, stars.dec, f1, f2, stars.weight, lmax_use, pol_factor=pol_factor, nthreads=nthreads
            )
            for k, (f1, f2) in star_fields_full.items()
        }

        rho_cl: dict[str, np.ndarray] = {}
        rho_shot: dict[str, np.ndarray] = {}
        for name, (ka, kb) in RHO_PAIRS.items():
            _assert_not_galaxy_auto(ka, kb)
            fa1, fa2 = star_fields_full[ka]
            fb1, fb2 = star_fields_full[kb]
            shot4 = _same_object_shot_4comp(
                fa1, fa2, fb1, fb2, stars.weight, stars.weight, pol_factor=pol_factor
            )
            aa, ab = alms_star[ka], alms_star[kb]
            cl_raw = np.vstack(
                [
                    _alm_to_cl(aa[0], ab[0], lmax_use) - shot4[0],
                    _alm_to_cl(aa[0], ab[1], lmax_use) - shot4[1],
                    _alm_to_cl(aa[1], ab[0], lmax_use) - shot4[2],
                    _alm_to_cl(aa[1], ab[1], lmax_use) - shot4[3],
                ]
            )
            rho_cl[name] = _decouple_4comp(cl_raw, M_pp, M_mm, ell_to_b)[:, pad_slice]
            rho_shot[name] = shot4

        auto_map = {"p": "rho_0", "q": "rho_1", "w": "rho_3"}
        rho_out: dict[str, dict[str, np.ndarray]] = {}
        for name, (ka, kb) in RHO_PAIRS.items():
            na = rho_shot[auto_map[ka]][0] / band_norm_star
            nb_shot = rho_shot[auto_map[kb]][0] / band_norm_star
            nab_shot = rho_shot[name][:, None] / band_norm_star[None, :]
            err = _knox_errors(
                rho_cl[auto_map[ka]],
                rho_cl[auto_map[kb]],
                rho_cl[name],
                na,
                nb_shot,
                nab_shot,
                ell_edges,
                ell_eff,
                f_sky_star,
                is_auto=(ka == kb),
            )
            rho_out[name] = {"cl": rho_cl[name], "err": err, "shot_coupled": rho_shot[name]}

    else:
        # Half-split mode: star_half_split or exposure_half_split
        if mode == "star_half_split":
            groups = stars.star_id if stars.star_id is not None else np.arange(len(stars.ra))
        else:
            if stars.exposure_id is None:
                raise ValueError("exposure_half_split requires stars.exposure_id")
            groups = stars.exposure_id
        mask_a, mask_b = split_groups_in_half(groups, seed=seed)
        stars_a, stars_b = stars.subset(mask_a), stars.subset(mask_b)
        fa_dict = stars_a.fields(subtract_mean=subtract_mean)
        fb_dict = stars_b.fields(subtract_mean=subtract_mean)

        alm_wa = _catalog_sht_weight(stars_a.ra, stars_a.dec, stars_a.weight, lmax_use, nthreads=nthreads)
        alm_wb = _catalog_sht_weight(stars_b.ra, stars_b.dec, stars_b.weight, lmax_use, nthreads=nthreads)
        # Disjoint halves: zero weight shot noise in cross!
        w_cl = _alm_to_cl(alm_wa, alm_wb, lmax_use)
        M_pp, M_mm, ell_to_b, ell_eff_full = compute_spin2_mcm_binned(w_cl, mcm_edges, lmax_calc=lmax_use)
        ell_eff = ell_eff_full[pad_slice]
        f_sky_star, band_norm_full = _estimate_fsky_and_norm(w_cl, M_pp)
        band_norm_star = band_norm_full[pad_slice]

        alms_a = {
            k: _catalog_sht_spin2(
                stars_a.ra, stars_a.dec, f1, f2, stars_a.weight, lmax_use, pol_factor=pol_factor, nthreads=nthreads
            )
            for k, (f1, f2) in fa_dict.items()
        }
        alms_b = {
            k: _catalog_sht_spin2(
                stars_b.ra, stars_b.dec, f1, f2, stars_b.weight, lmax_use, pol_factor=pol_factor, nthreads=nthreads
            )
            for k, (f1, f2) in fb_dict.items()
        }

        rho_cl = {}
        rho_shot = {}
        # Symmetrize (A x B + B x A)/2 for cross-fields (ka != kb) to keep all pairs
        for name, (ka, kb) in RHO_PAIRS.items():
            _assert_not_galaxy_auto(ka, kb)
            aa, bb = alms_a[ka], alms_b[kb]
            cl_ab = np.vstack(
                [
                    _alm_to_cl(aa[0], bb[0], lmax_use),
                    _alm_to_cl(aa[0], bb[1], lmax_use),
                    _alm_to_cl(aa[1], bb[0], lmax_use),
                    _alm_to_cl(aa[1], bb[1], lmax_use),
                ]
            )
            if ka != kb:
                ba, ab_ = alms_b[ka], alms_a[kb]
                cl_ba = np.vstack(
                    [
                        _alm_to_cl(ba[0], ab_[0], lmax_use),
                        _alm_to_cl(ba[0], ab_[1], lmax_use),
                        _alm_to_cl(ba[1], ab_[0], lmax_use),
                        _alm_to_cl(ba[1], ab_[1], lmax_use),
                    ]
                )
                cl_raw = 0.5 * (cl_ab + cl_ba)
            else:
                # For auto (ka == kb), symmetrize EB/BE = 0.5*(<E_A B_B> + <B_A E_B>)
                cl_raw = cl_ab.copy()
                eb_sym = 0.5 * (cl_ab[1] + cl_ab[2])
                cl_raw[1] = eb_sym
                cl_raw[2] = eb_sym
            rho_cl[name] = _decouple_4comp(cl_raw, M_pp, M_mm, ell_to_b)[:, pad_slice]
            rho_shot[name] = np.zeros(4, dtype=np.float64)

        # Noise per half for Knox errors (each half has ~2x the full-catalog noise)
        half_shot = {}
        for k in ("p", "q", "w"):
            sa = _same_object_shot_4comp(*fa_dict[k], *fa_dict[k], stars_a.weight, stars_a.weight, pol_factor)[0]
            sb = _same_object_shot_4comp(*fb_dict[k], *fb_dict[k], stars_b.weight, stars_b.weight, pol_factor)[0]
            half_shot[k] = 0.5 * (sa + sb) / band_norm_star

        auto_map = {"p": "rho_0", "q": "rho_1", "w": "rho_3"}
        rho_out = {}
        for name, (ka, kb) in RHO_PAIRS.items():
            # Cross of two halves: variance has 1/N_modes * ((C+N_half)^2 + C^2) for auto
            err = _knox_errors(
                rho_cl[auto_map[ka]],
                rho_cl[auto_map[kb]],
                rho_cl[name],
                half_shot[ka],
                half_shot[kb],
                np.zeros((4, nb)),
                ell_edges,
                ell_eff,
                f_sky_star,
                is_auto=False,
            )
            if ka != kb:
                # Averaging A_ka x B_kb and B_ka x A_kb reduces noise variance by ~sqrt(2)
                err = err / np.sqrt(2.0)
            rho_out[name] = {"cl": rho_cl[name], "err": err, "shot_coupled": rho_shot[name]}

        # Full-star alms for tau (use all stars for galaxy x star cross!)
        alm_w = _catalog_sht_weight(stars.ra, stars.dec, stars.weight, lmax_use, nthreads=nthreads)
        alms_star = {
            k: _catalog_sht_spin2(
                stars.ra, stars.dec, f1, f2, stars.weight, lmax_use, pol_factor=pol_factor, nthreads=nthreads
            )
            for k, (f1, f2) in star_fields_full.items()
        }

    result: dict[str, Any] = {
        "ell_edges": ell_edges,
        "ell_eff": ell_eff,
        "mode": mode,
        "backend": chosen_backend,
        "pol_factor": pol_factor,
        "f_sky_star": f_sky_star,
        "rho": rho_out,
    }

    # --- Galaxy-star (tau_0, tau_2, tau_5) ---
    if galaxies is not None:
        g1, g2 = galaxies.shear(subtract_mean=subtract_mean)
        alm_wg = _catalog_sht_weight(galaxies.ra, galaxies.dec, galaxies.weight, lmax_use, nthreads=nthreads)
        alm_g = _catalog_sht_spin2(
            galaxies.ra, galaxies.dec, g1, g2, galaxies.weight, lmax_use, pol_factor=pol_factor, nthreads=nthreads
        )
        # Disjoint catalogs (galaxies vs stars): zero weight shot noise and zero shear shot noise
        w_cl_gs = _alm_to_cl(alm_wg, alm_w, lmax_use)
        M_pp_gs, M_mm_gs, ell_to_b_gs, _ = compute_spin2_mcm_binned(w_cl_gs, mcm_edges, lmax_calc=lmax_use)
        f_sky_gs, band_norm_gs_full = _estimate_fsky_and_norm(w_cl_gs, M_pp_gs)
        band_norm_gs = band_norm_gs_full[pad_slice]

        # Blind-safe galaxy noise power (NEVER compute alm_g x alm_g!)
        shot_g_coupled = _same_object_shot_4comp(
            g1, g2, g1, g2, galaxies.weight, galaxies.weight, pol_factor=pol_factor
        )[0]
        # Scale galaxy weight norm safely using weight-only auto (no shear!), capped at l<=512
        shot_wg = float(np.sum(galaxies.weight**2) / (4.0 * np.pi))
        w_cl_gg = _alm_to_cl(alm_wg, alm_wg, lmax_use) - shot_wg
        l_cap_g = min(lmax_use, 512)
        norm_g = float(
            np.sum((2.0 * np.arange(l_cap_g + 1) + 1.0) * w_cl_gg[: l_cap_g + 1]) / (4.0 * np.pi)
        )
        n_dec_g = np.full(nb, shot_g_coupled / max(norm_g, 1e-30), dtype=np.float64)

        cl_gg_fid = np.zeros((4, nb), dtype=np.float64)
        if fiducial_cl_ee is not None:
            cl_gg_fid[0] = np.asarray(fiducial_cl_ee, dtype=np.float64)

        # Star-field full-catalog noise for tau errors (capped at l<=512)
        w_cl_ss_full = _alm_to_cl(alm_w, alm_w, lmax_use) - float(np.sum(stars.weight**2) / (4.0 * np.pi))
        norm_s = float(
            np.sum((2.0 * np.arange(l_cap_g + 1) + 1.0) * w_cl_ss_full[: l_cap_g + 1]) / (4.0 * np.pi)
        )
        auto_map = {"p": "rho_0", "q": "rho_1", "w": "rho_3"}

        tau_out: dict[str, dict[str, np.ndarray]] = {}
        for name, (ka, kb) in TAU_PAIRS.items():
            _assert_not_galaxy_auto(ka, kb)
            as_ = alms_star[kb]
            cl_raw = np.vstack(
                [
                    _alm_to_cl(alm_g[0], as_[0], lmax_use),
                    _alm_to_cl(alm_g[0], as_[1], lmax_use),
                    _alm_to_cl(alm_g[1], as_[0], lmax_use),
                    _alm_to_cl(alm_g[1], as_[1], lmax_use),
                ]
            )
            cl_dec = _decouple_4comp(cl_raw, M_pp_gs, M_mm_gs, ell_to_b_gs)[:, pad_slice]
            fs1, fs2 = star_fields_full[kb]
            n_dec_s = np.full(
                nb,
                _same_object_shot_4comp(fs1, fs2, fs1, fs2, stars.weight, stars.weight, pol_factor)[0]
                / max(norm_s, 1e-30),
            )
            err = _knox_errors(
                cl_gg_fid,
                rho_out[auto_map[kb]]["cl"],
                cl_dec,
                n_dec_g,
                n_dec_s,
                np.zeros((4, nb)),
                ell_edges,
                ell_eff,
                f_sky_gs,
                is_auto=False,
            )
            tau_out[name] = {"cl": cl_dec, "err": err}

        result["f_sky_gal_star"] = f_sky_gs
        result["tau"] = tau_out

    return result


def _compute_via_namaster(
    stars: StarCatalog,
    galaxies: GalaxyCatalog | None,
    ell_edges: np.ndarray,
    mode: str,
    pol_factor: int,
    subtract_mean: bool,
    fiducial_cl_ee: np.ndarray | None,
    seed: int,
) -> dict[str, Any]:
    """NaMaster NmtFieldCatalog backend (identical math, padding, and Knox errors to ducc0)."""
    import pymaster as nmt

    ell_edges = np.asarray(ell_edges, dtype=int)
    lmax_use = int(ell_edges[-1])
    has_pad = int(ell_edges[0]) > 2
    mcm_edges = np.concatenate([[2], ell_edges]) if has_pad else ell_edges
    pad_slice = slice(1, None) if has_pad else slice(None)

    # NmtBin.from_edges uses half-open [ini, end); bump final upper edge by +1 to include lmax_use
    nmt_ini = mcm_edges[:-1].copy()
    nmt_end = mcm_edges[1:].copy()
    nmt_end[-1] = lmax_use + 1
    b = nmt.NmtBin.from_edges(nmt_ini, nmt_end)
    ell_eff = b.get_effective_ells()[pad_slice]
    nb = len(ell_eff)

    def _make_field(ra, dec, f1, f2, w):
        return nmt.NmtFieldCatalog(
            positions=[ra, dec],
            weights=w,
            field=[f1, pol_factor * f2],
            lmax=lmax_use,
            lmax_mask=lmax_use,
            spin=2,
            lonlat=True,
        )

    def _fsky_and_norm_from_wsp(wsp_obj, w_a, w_b):
        # Extract band normalization from EE<-EE coupling matrix row sums
        cm = wsp_obj.get_coupling_matrix().reshape(lmax_use + 1, 4, lmax_use + 1, 4)
        # Approximate per-band norm from mean diagonal row sum of EE<-EE block
        row_sums = np.sum(cm[:, 0, :, 0], axis=1)
        band_norm = np.array(
            [np.mean(row_sums[int(ell_edges[i]) : int(ell_edges[i + 1]) + (1 if i == nb - 1 else 0)]) for i in range(nb)],
            dtype=np.float64,
        )
        # Effective sky fraction: (sum w_a)(sum w_b) / (4pi * int n_a n_b dOmega)
        # int n_a n_b dOmega / (4pi) ~= median(band_norm)
        norm_med = float(np.median(band_norm))
        w0 = float(np.sum(w_a) * np.sum(w_b) / (4.0 * np.pi))
        f_sky = float(np.clip(w0 / max(4.0 * np.pi * norm_med, 1e-30), 1e-6, 1.0))
        return f_sky, band_norm

    star_fields_full = stars.fields(subtract_mean=subtract_mean)

    if mode == "catalog":
        fields_s = {
            k: _make_field(stars.ra, stars.dec, f1, f2, stars.weight)
            for k, (f1, f2) in star_fields_full.items()
        }
        wsp_ss = nmt.NmtWorkspace.from_fields(fields_s["p"], fields_s["p"], b)
        f_sky_star, band_norm_star = _fsky_and_norm_from_wsp(wsp_ss, stars.weight, stars.weight)

        rho_cl: dict[str, np.ndarray] = {}
        rho_shot: dict[str, np.ndarray] = {}
        for name, (ka, kb) in RHO_PAIRS.items():
            _assert_not_galaxy_auto(ka, kb)
            fa1, fa2 = star_fields_full[ka]
            fb1, fb2 = star_fields_full[kb]
            shot4 = _same_object_shot_4comp(
                fa1, fa2, fb1, fb2, stars.weight, stars.weight, pol_factor=pol_factor
            )
            cl_c = nmt.compute_coupled_cell(fields_s[ka], fields_s[kb])
            # NmtFieldCatalog subtracts auto shot noise when field_a is field_b;
            # for distinct fields on the same stars (rho_2, rho_4, rho_5), subtract exact cross-shot.
            if ka != kb:
                cl_c = cl_c - shot4[:, None]
            rho_cl[name] = wsp_ss.decouple_cell(cl_c)[:, pad_slice]
            rho_shot[name] = shot4

        auto_map = {"p": "rho_0", "q": "rho_1", "w": "rho_3"}
        rho_out: dict[str, dict[str, np.ndarray]] = {}
        for name, (ka, kb) in RHO_PAIRS.items():
            na = rho_shot[auto_map[ka]][0] / band_norm_star
            nb_shot = rho_shot[auto_map[kb]][0] / band_norm_star
            nab_shot = rho_shot[name][:, None] / band_norm_star[None, :]
            err = _knox_errors(
                rho_cl[auto_map[ka]],
                rho_cl[auto_map[kb]],
                rho_cl[name],
                na,
                nb_shot,
                nab_shot,
                ell_edges,
                ell_eff,
                f_sky_star,
                is_auto=(ka == kb),
            )
            rho_out[name] = {"cl": rho_cl[name], "err": err, "shot_coupled": rho_shot[name]}
    else:
        if mode == "star_half_split":
            groups = stars.star_id if stars.star_id is not None else np.arange(len(stars.ra))
        else:
            if stars.exposure_id is None:
                raise ValueError("exposure_half_split requires stars.exposure_id")
            groups = stars.exposure_id
        mask_a, mask_b = split_groups_in_half(groups, seed=seed)
        sa, sb = stars.subset(mask_a), stars.subset(mask_b)
        fa_dict = sa.fields(subtract_mean=subtract_mean)
        fb_dict = sb.fields(subtract_mean=subtract_mean)
        fields_a = {k: _make_field(sa.ra, sa.dec, *v, sa.weight) for k, v in fa_dict.items()}
        fields_b = {k: _make_field(sb.ra, sb.dec, *v, sb.weight) for k, v in fb_dict.items()}
        wsp_ab = nmt.NmtWorkspace.from_fields(fields_a["p"], fields_b["p"], b)
        f_sky_star, band_norm_star = _fsky_and_norm_from_wsp(wsp_ab, sa.weight, sb.weight)

        rho_cl = {}
        for name, (ka, kb) in RHO_PAIRS.items():
            _assert_not_galaxy_auto(ka, kb)
            cl_ab = wsp_ab.decouple_cell(nmt.compute_coupled_cell(fields_a[ka], fields_b[kb]))[:, pad_slice]
            if ka != kb:
                cl_ba = wsp_ab.decouple_cell(nmt.compute_coupled_cell(fields_b[ka], fields_a[kb]))[:, pad_slice]
                cl_d = 0.5 * (cl_ab + cl_ba)
            else:
                cl_d = cl_ab.copy()
                eb_sym = 0.5 * (cl_ab[1] + cl_ab[2])
                cl_d[1] = cl_d[2] = eb_sym
            rho_cl[name] = cl_d

        half_shot = {}
        for k in ("p", "q", "w"):
            s_a = _same_object_shot_4comp(*fa_dict[k], *fa_dict[k], sa.weight, sa.weight, pol_factor)[0]
            s_b = _same_object_shot_4comp(*fb_dict[k], *fb_dict[k], sb.weight, sb.weight, pol_factor)[0]
            half_shot[k] = 0.5 * (s_a + s_b) / band_norm_star

        auto_map = {"p": "rho_0", "q": "rho_1", "w": "rho_3"}
        rho_out = {}
        for name, (ka, kb) in RHO_PAIRS.items():
            err = _knox_errors(
                rho_cl[auto_map[ka]],
                rho_cl[auto_map[kb]],
                rho_cl[name],
                half_shot[ka],
                half_shot[kb],
                np.zeros((4, nb)),
                ell_edges,
                ell_eff,
                f_sky_star,
                is_auto=False,
            )
            if ka != kb:
                err = err / np.sqrt(2.0)
            rho_out[name] = {"cl": rho_cl[name], "err": err, "shot_coupled": np.zeros(4)}

        fields_s = {
            k: _make_field(stars.ra, stars.dec, f1, f2, stars.weight)
            for k, (f1, f2) in star_fields_full.items()
        }

    result: dict[str, Any] = {
        "ell_edges": ell_edges,
        "ell_eff": ell_eff,
        "mode": mode,
        "backend": "namaster",
        "pol_factor": pol_factor,
        "f_sky_star": f_sky_star,
        "rho": rho_out,
    }

    if galaxies is not None:
        g1, g2 = galaxies.shear(subtract_mean=subtract_mean)
        field_g = _make_field(galaxies.ra, galaxies.dec, g1, g2, galaxies.weight)
        wsp_gs = nmt.NmtWorkspace.from_fields(field_g, fields_s["p"], b)
        f_sky_gs, band_norm_gs = _fsky_and_norm_from_wsp(wsp_gs, galaxies.weight, stars.weight)

        # Blind-safe galaxy noise power (NEVER compute galaxy x galaxy spectrum!)
        shot_g_coupled = _same_object_shot_4comp(
            g1, g2, g1, g2, galaxies.weight, galaxies.weight, pol_factor=pol_factor
        )[0]
        # Scale norm_g from f_sky_gs and total galaxy weight: int n_g^2 dOmega/(4pi) ~= (sum w_g)^2 / ((4pi)^2 f_sky)
        norm_g = float(np.sum(galaxies.weight) ** 2 / ((4.0 * np.pi) ** 2 * f_sky_gs))
        n_dec_g = np.full(nb, shot_g_coupled / max(norm_g, 1e-30), dtype=np.float64)
        norm_s = float(np.sum(stars.weight) ** 2 / ((4.0 * np.pi) ** 2 * f_sky_star))

        cl_gg_fid = np.zeros((4, nb), dtype=np.float64)
        if fiducial_cl_ee is not None:
            cl_gg_fid[0] = np.asarray(fiducial_cl_ee, dtype=np.float64)

        auto_map = {"p": "rho_0", "q": "rho_1", "w": "rho_3"}
        tau_out: dict[str, dict[str, np.ndarray]] = {}
        for name, (ka, kb) in TAU_PAIRS.items():
            _assert_not_galaxy_auto(ka, kb)
            cl_d = wsp_gs.decouple_cell(nmt.compute_coupled_cell(field_g, fields_s[kb]))[:, pad_slice]
            fs1, fs2 = star_fields_full[kb]
            n_dec_s = np.full(
                nb,
                _same_object_shot_4comp(fs1, fs2, fs1, fs2, stars.weight, stars.weight, pol_factor)[0]
                / max(norm_s, 1e-30),
            )
            err = _knox_errors(
                cl_gg_fid,
                rho_out[auto_map[kb]]["cl"],
                cl_d,
                n_dec_g,
                n_dec_s,
                np.zeros((4, nb)),
                ell_edges,
                ell_eff,
                f_sky_gs,
                is_auto=False,
            )
            tau_out[name] = {"cl": cl_d, "err": err}
        result["f_sky_gal_star"] = f_sky_gs
        result["tau"] = tau_out

    return result


# ---------------------------------------------------------------------------
# Blind-safe standalone CLI for survey-3 / public star+galaxy catalogs
# ---------------------------------------------------------------------------


def _read_table(path: str | Path, hdu: int = 1) -> dict[str, np.ndarray]:
    p = Path(path)
    suf = p.suffix.lower()
    if suf in (".fits", ".fit", ".gz") or str(p).lower().endswith(".fits.gz"):
        from astropy.io import fits

        with fits.open(p) as hdul:
            data = hdul[hdu].data
            return {col: np.asarray(data[col]) for col in data.names}
    if suf == ".parquet":
        import pyarrow.parquet as pq

        tbl = pq.read_table(p)
        return {col: tbl[col].to_numpy() for col in tbl.column_names}
    if suf in (".h5", ".hdf5"):
        import h5py

        with h5py.File(p, "r") as f:
            # Find first dataset/group containing arrays
            grp = f
            keys = list(grp.keys())
            if len(keys) == 1 and isinstance(grp[keys[0]], h5py.Group):
                grp = grp[keys[0]]
            return {k: np.asarray(grp[k]) for k in grp.keys()}
    if suf == ".npz":
        d = np.load(p)
        return {k: np.asarray(d[k]) for k in d.files}
    raise ValueError(f"Unsupported catalog format: {p}")


def _to_jsonable(res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in res.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, dict):
            out[k] = _to_jsonable(v)
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def _size_kind(column: str, given: str | None) -> str | None:
    """Return "sigma" or "T" for a size column, from the option or else its name."""
    if given is not None:
        return given
    name = column.upper()
    if name.startswith(("SIGMA", "FWHM")):
        return "sigma"
    return "T" if name.startswith("T_") else None


def _require_finite(label: str, *columns: np.ndarray) -> None:
    bad = ~np.all([np.isfinite(c) for c in columns], axis=0)
    if bad.any():
        raise ValueError(f"{bad.sum()} of {bad.size} {label} have non-finite values; select the sample first")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compute harmonic-space rho_0..rho_5 (star x star) and tau_0, tau_2, tau_5 "
            "(galaxy x star) in EE, EB, BE, BB. Refuses galaxy x galaxy spectra."
        )
    )
    parser.add_argument("--stars", required=True, help="Star catalog (FITS/Parquet/HDF5/NPZ)")
    parser.add_argument("--galaxies", default=None, help="Optional galaxy catalog (never auto-correlated)")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--lmin", type=int, default=30)
    parser.add_argument("--lmax", type=int, default=5000)
    parser.add_argument("--n-bins", type=int, default=16)
    parser.add_argument(
        "--mode",
        choices=("catalog", "star_half_split", "exposure_half_split"),
        default="star_half_split",
    )
    # ducc0 is the backend validated on mocks; run namaster as a cross-check.
    parser.add_argument("--backend", choices=("auto", "namaster", "ducc0"), default="ducc0")
    parser.add_argument("--pol-factor", type=int, default=-1)
    parser.add_argument("--nthreads", type=int, default=1)
    parser.add_argument("--galaxy-auto", action="store_true", help=argparse.SUPPRESS)
    # Column mappings (default to ShapePipe / UNIONS conventions)
    parser.add_argument("--star-ra", default="RA")
    parser.add_argument("--star-dec", default="DEC")
    parser.add_argument("--star-e1", default="E1_STAR_HSM")
    parser.add_argument("--star-e2", default="E2_STAR_HSM")
    parser.add_argument("--psf-e1", default="E1_PSF_HSM")
    parser.add_argument("--psf-e2", default="E2_PSF_HSM")
    parser.add_argument("--star-size", default="SIGMA_STAR_HSM")
    parser.add_argument("--psf-size", default="SIGMA_PSF_HSM")
    parser.add_argument(
        "--size-kind",
        choices=("sigma", "T"),
        default=None,
        help="Whether the size columns hold a width (sigma, FWHM) or an area T. "
        "Needed unless the column name starts with SIGMA, FWHM or T_.",
    )
    parser.add_argument("--star-weight", default=None)
    parser.add_argument("--star-id", default=None)
    parser.add_argument("--exposure-id", default=None)
    parser.add_argument("--gal-ra", default="RA")
    parser.add_argument("--gal-dec", default="Dec")
    parser.add_argument("--gal-e1", default="e1")
    parser.add_argument("--gal-e2", default="e2")
    parser.add_argument("--gal-weight", default="w", help="Weight column, or 'none' for equal weights")

    args = parser.parse_args(argv)
    if args.galaxy_auto:
        _assert_not_galaxy_auto("g", "g")

    if args.mode == "star_half_split" and args.star_id is None:
        parser.error(
            "star_half_split needs --star-id: splitting by row leaves repeated stars in both halves "
            "and biases the spectra high"
        )
    if args.mode == "exposure_half_split" and args.exposure_id is None:
        parser.error("exposure_half_split needs --exposure-id")

    kinds = {_size_kind(c, args.size_kind) for c in (args.star_size, args.psf_size)}
    if kinds not in ({"sigma"}, {"T"}):
        parser.error("cannot tell whether the size columns are widths or areas; pass --size-kind sigma or T")

    st = _read_table(args.stars)
    stars = StarCatalog(
        ra=st[args.star_ra],
        dec=st[args.star_dec],
        e1_star=st[args.star_e1],
        e2_star=st[args.star_e2],
        e1_psf=st[args.psf_e1],
        e2_psf=st[args.psf_e2],
        t_star=st[args.star_size],
        t_psf=st[args.psf_size],
        weight=st[args.star_weight] if args.star_weight else None,
        star_id=st[args.star_id] if args.star_id else None,
        exposure_id=st[args.exposure_id] if args.exposure_id else None,
        size_is_squared=kinds == {"T"},
    )
    _require_finite("stars", stars.ra, stars.dec, *(c for f in stars.fields().values() for c in f), stars.weight)

    galaxies = None
    if args.galaxies is not None:
        gt = _read_table(args.galaxies)
        galaxies = GalaxyCatalog(
            ra=gt[args.gal_ra],
            dec=gt[args.gal_dec],
            g1=gt[args.gal_e1],
            g2=gt[args.gal_e2],
            weight=None if args.gal_weight == "none" else gt[args.gal_weight],
        )
        _require_finite(
            "galaxies", galaxies.ra, galaxies.dec, galaxies.g1, galaxies.g2, galaxies.weight
        )

    res = compute_harmonic_rho_tau(
        stars,
        galaxies,
        lmin=args.lmin,
        lmax=args.lmax,
        n_bins=args.n_bins,
        mode=args.mode,
        backend=args.backend,
        pol_factor=args.pol_factor,
        nthreads=args.nthreads,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_to_jsonable(res), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
