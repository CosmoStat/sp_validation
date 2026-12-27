"""Physical systematic perturbation builders for the 3x2pt desk calculator.

Provides exact data-vector perturbation helpers for:
- Real-space PSF leakage ``(alpha, beta[, eta])`` via the ``rho_{0..5}`` model
  matching :class:`sp_validation.cloe.systematics.PsfLeakage`.
- Leading-order 3-point reduced-shear, source-magnification, and foreground
  co-magnification bispectrum shifts ``Delta C_ell^{LL, GL}`` using the
  Scoccimarro & Couchman (2001, MNRAS 325, 1312, Eqs. 9-12) ``F_2^eff`` fitting
  formula (adapted from Calum Murray, ``calumhrmurray/pando-theory``).
- Circumgalactic-medium (CGM) dust 2-point lens attenuation (``GG``, ``GL``) and
  3-point source attenuation + photo-z reddening (``GL``, ``LL``) calibrated to
  Ménard et al. (2010) with SMC/MW extinction curves (adapted from Calum Murray,
  ``calumhrmurray/pando-theory``).
- Reference LSx v0.92 lens magnification slopes, UNIONS source magnification
  responses, and Lazeyras+16 quadratic bias relation ``b_2(b_1)``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sp_validation import sacc_io
from sp_validation.cloe.systematics import PsfLeakage, _read_rho_series

# Measured LSx v0.92 lens magnification slopes and uncertainties
LSX_MAG_SLOPES: tuple[float, ...] = (
    0.30651689,
    0.29761659,
    0.39326796,
    0.56439033,
    0.80461868,
)
LSX_MAG_ERRORS: tuple[float, ...] = (0.0247, 0.0211, 0.0240, 0.0361, 0.0612)

# Measured UNIONS v2.0.0 weighted source count magnification response c_w = d ln N / d kappa
UNIONS_SRC_C_W: tuple[float, ...] = (-1.3304334, -0.8144180, -0.7700918, -0.6657998)

# Blended and unblended UNIONS tomographic source magnification responses c_S = delta n / (n kappa)
# (Calum Murray, calumhrmurray/pando-theory:feat/theory-chromatic-dust-los-magnification)
SOURCE_C_S_MDET: tuple[float, ...] = (-0.430, -0.485, -0.138, 0.628)
SOURCE_C_S_SP_STD: tuple[float, ...] = (-0.408, -0.452, -0.111, 0.538)
SOURCE_C_S_UNBLENDED: tuple[float, ...] = (0.30, 0.64, 1.00, 1.46)
SOURCE_ALPHA_BY_BIN: tuple[float, ...] = (1.05, 1.20, 1.35, 1.55)
UNIONS_BANDS_UM: tuple[float, ...] = (0.375, 0.487, 0.625, 0.770, 0.890)

_LN10_OVER_2P5 = float(np.log(10.0) / 2.5)
_MAG_PER_TAU = float(2.5 / np.log(10.0))


def lazeyras_b2(b1: float) -> float:
    """Lazeyras et al. (2016) quadratic galaxy bias relation ``b_2(b_1)``."""
    return 0.412 - 2.143 * b1 + 0.929 * b1**2 + 0.008 * b1**3


def psf_leakage_delta_d(
    kept_sacc: Any,
    *,
    rows: np.ndarray,
    alpha: float | list[float],
    beta: float | list[float],
    eta: float | list[float] | None = None,
    rho_templates: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] | None = None,
    psf_sacc: Any | None = None,
    grid: str | None = "reporting",
) -> np.ndarray:
    """Additive PSF-leakage perturbation ``Delta d`` in exact ``DataVector`` row order.

    Evaluates the exact 2-parameter ``(alpha, beta)`` or 3-parameter
    ``(alpha, beta, eta)`` ``rho_{0..5}`` leakage signal on all kept ``xi_+``
    and ``xi_-`` points (zero on ``gamma_t`` and ``w``).
    """
    use_eta = eta is not None
    rho_ks = range(6) if use_eta else (0, 1, 2)

    if rho_templates is None:
        if psf_sacc is None:
            raise ValueError("Provide either rho_templates or a SACC holding rho_k")
        rho = {
            (k, sign): _read_rho_series(psf_sacc, k, sign, grid)
            for k in rho_ks
            for sign in ("plus", "minus")
        }
    else:
        rho = {
            (k, sign): (
                np.asarray(rho_templates[(k, sign)][0], float),
                np.asarray(rho_templates[(k, sign)][1], float),
            )
            for k in rho_ks
            for sign in ("plus", "minus")
        }

    row_arr = np.asarray(rows, dtype=int)
    wl_bins = sorted(
        {
            int(tr.rsplit("_", 1)[1])
            for r in row_arr
            for tr in kept_sacc.data[int(r)].tracers
            if tr.startswith("source_")
        }
    )
    bin_pos = {b: i for i, b in enumerate(wl_bins)}

    def _expand(val: float | list[float]) -> np.ndarray:
        arr = np.asarray(val, float)
        if arr.ndim == 0:
            return np.full(len(wl_bins), float(arr))
        if len(arr) != len(wl_bins):
            raise ValueError(
                f"Expected {len(wl_bins)} per-bin PSF parameters, got {len(arr)}"
            )
        return arr

    a_vec = _expand(alpha)
    b_vec = _expand(beta)
    e_vec = _expand(eta) if use_eta else None

    dd = np.zeros(len(row_arr), dtype=float)
    for out_i, r in enumerate(row_arr):
        dp = kept_sacc.data[int(r)]
        if dp.data_type not in (sacc_io.XI_PLUS, sacc_io.XI_MINUS):
            continue
        sign = "plus" if dp.data_type == sacc_io.XI_PLUS else "minus"
        ia = bin_pos[int(dp.tracers[0].rsplit("_", 1)[1])]
        ib = bin_pos[int(dp.tracers[1].rsplit("_", 1)[1])]
        th = float(dp.tags["theta"])
        r0 = float(np.interp(th, *rho[0, sign]))
        r1 = float(np.interp(th, *rho[1, sign]))
        r2 = float(np.interp(th, *rho[2, sign]))
        aa, ab = a_vec[ia], a_vec[ib]
        ba, bb = b_vec[ia], b_vec[ib]
        xi_sys = aa * ab * r0 + ba * bb * r1 + (aa * bb + ab * ba) * r2
        if use_eta and e_vec is not None:
            ea, eb = e_vec[ia], e_vec[ib]
            r3 = float(np.interp(th, *rho[3, sign]))
            r4 = float(np.interp(th, *rho[4, sign]))
            r5 = float(np.interp(th, *rho[5, sign]))
            xi_sys += ea * eb * r3 + (ba * eb + ea * bb) * r4 + (aa * eb + ea * ab) * r5
        dd[out_i] = xi_sys

    _ = PsfLeakage  # Keep parity reference explicit
    return dd


def _sc01_abc(
    k: np.ndarray, n_eff: np.ndarray, k_nl: float, sigma8_z: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scoccimarro & Couchman (2001, MNRAS 325, 1312, Eqs. 9-12) effective F_2 factors.

    Ported from Calum Murray (``calumhrmurray/pando-theory``).
    """
    n = np.clip(n_eff, -2.9, 1.0)
    q = np.maximum(k / max(k_nl, 1e-6), 1e-6)
    q3 = (4.0 - 2.0**n) / (1.0 + 2.0 ** (n + 1.0))

    p_a = (0.25 * q) ** (n + 3.5)
    a = (1.0 + (sigma8_z ** (-0.2)) * np.sqrt(0.7 * q3) * p_a) / (1.0 + p_a)
    b = (1.0 + 0.4 * (n + 3.0) * (q ** (n + 3.0))) / (1.0 + q ** (n + 3.5))
    q2 = 2.0 * q
    c = (1.0 + (4.5 / (1.5 + (n + 3.0) ** 4)) * (q2 ** (n + 3.0))) / (
        1.0 + q2 ** (n + 3.5)
    )
    return a, b, c


def _bispectrum_sc01(
    k1: np.ndarray,
    k2: np.ndarray,
    k3: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    n3: np.ndarray,
    k_nl: float,
    sigma8_z: float,
) -> np.ndarray:
    """Nonlinear matter bispectrum via Scoccimarro & Couchman (2001) ``F_2^eff``."""
    c12 = np.clip((k3**2 - k1**2 - k2**2) / np.maximum(2.0 * k1 * k2, 1e-24), -1.0, 1.0)
    c23 = np.clip((k1**2 - k2**2 - k3**2) / np.maximum(2.0 * k2 * k3, 1e-24), -1.0, 1.0)
    c31 = np.clip((k2**2 - k3**2 - k1**2) / np.maximum(2.0 * k3 * k1, 1e-24), -1.0, 1.0)

    a1, b1, cc1 = _sc01_abc(k1, n1, k_nl, sigma8_z)
    a2, b2, cc2 = _sc01_abc(k2, n2, k_nl, sigma8_z)
    a3, b3, cc3 = _sc01_abc(k3, n3, k_nl, sigma8_z)

    def _f2_eff(ka, kb, cab, aa, ab, ba, bb, ca, cb):
        return (
            (5.0 / 7.0) * aa * ab
            + 0.5
            * cab
            * (ka / np.maximum(kb, 1e-12) + kb / np.maximum(ka, 1e-12))
            * ba
            * bb
            + (2.0 / 7.0) * (cab**2) * ca * cb
        )

    return 2.0 * (
        _f2_eff(k1, k2, c12, a1, a2, b1, b2, cc1, cc2) * p1 * p2
        + _f2_eff(k2, k3, c23, a2, a3, b2, b3, cc2, cc3) * p2 * p3
        + _f2_eff(k3, k1, c31, a3, a1, b3, b1, cc3, cc1) * p3 * p1
    )


def _camb_survey_context(sv: Any, z_max: float = 2.1, n_z: int = 60) -> dict[str, Any]:
    """Build CAMB background, nonlinear/linear power interpolators, and survey kernels."""
    import camb

    c = sv["cosmology"]
    pars = camb.set_params(
        H0=100 * c["h"],
        ombh2=c["ombh2"],
        omch2=c["omch2"],
        As=1e-10 * np.exp(c["logA"]),
        ns=c["n_s"],
        mnu=c["m_nu"],
        halofit_version="mead2020_feedback",
        HMCode_logT_AGN=c["HMCode_logT_AGN"],
    )
    bg = camb.get_background(pars)
    pk_nl = camb.get_matter_power_interpolator(
        pars,
        nonlinear=True,
        hubble_units=False,
        k_hunit=False,
        zmax=3.0,
        kmax=50.0,
        extrap_kmax=1e4,
    )
    pk_lin = camb.get_matter_power_interpolator(
        pars,
        nonlinear=False,
        hubble_units=False,
        k_hunit=False,
        zmax=3.0,
        kmax=50.0,
        extrap_kmax=1e4,
    )

    z = np.linspace(0.02, z_max, n_z)
    dz = np.gradient(z)
    c_km = 299792.458
    h_z = bg.hubble_parameter(z)
    chi = bg.comoving_radial_distance(z)
    dchi_dz = c_km / h_z
    om0 = (c["omch2"] + c["ombh2"] + pars.omeganu * c["h"] ** 2) / c["h"] ** 2
    pref_l = 1.5 * (100 * c["h"] / c_km) ** 2 * om0 * (1.0 + z) * chi

    z_fine = sv.z
    chi_fine = bg.comoving_radial_distance(z_fine)

    def _lensing_kernel(nz_f: np.ndarray) -> np.ndarray:
        out = np.zeros(len(z), dtype=float)
        for iz, zi in enumerate(z):
            m = z_fine > zi
            if np.any(m):
                out[iz] = pref_l[iz] * np.trapezoid(
                    nz_f[m] * (1.0 - chi[iz] / chi_fine[m]), z_fine[m]
                )
        return out

    w_l = np.array([_lensing_kernel(sv.nz[f"l{i}"]) for i in range(sv.n_source)])
    w_g = np.zeros((sv.n_lens, len(z)), dtype=float)
    w_mag_l = np.zeros((sv.n_lens, len(z)), dtype=float)
    for i in range(sv.n_lens):
        nz_f = sv.nz[f"g{i}"]
        nz_i = np.interp(z, z_fine, nz_f)
        w_g[i] = sv["lenses"]["bias"][i] * nz_i * (h_z / c_km)
        w_mag_l[i] = _lensing_kernel(nz_f)

    k_tab = np.geomspace(1e-4, 80.0, 260)
    lnk_tab = np.log(k_tab)
    p_lin_0 = np.maximum(pk_lin.P(0.0, k_tab, grid=False), 1e-30)
    n_eff_tab = np.gradient(np.log(p_lin_0), lnk_tab)

    r8 = 8.0 / c["h"]
    w_top = (
        3.0 * (np.sin(r8 * k_tab) - r8 * k_tab * np.cos(r8 * k_tab)) / (r8 * k_tab) ** 3
    )
    lnp_tab = np.empty((len(z), len(k_tab)), dtype=float)
    k_nl_z = np.empty(len(z), dtype=float)
    s8_z = np.empty(len(z), dtype=float)
    for iz, zi in enumerate(z):
        pv = np.maximum(pk_nl.P(float(zi), k_tab, grid=False), 1e-30)
        lnp_tab[iz] = np.log(pv)
        pl = np.maximum(pk_lin.P(float(zi), k_tab, grid=False), 1e-30)
        d2 = (k_tab**3) * pl / (2.0 * np.pi**2)
        idx = int(np.searchsorted(d2, 1.0))
        if idx <= 0:
            k_nl_z[iz] = k_tab[0]
        elif idx >= len(k_tab):
            k_nl_z[iz] = k_tab[-1]
        else:
            x0, x1 = np.log(d2[idx - 1]), np.log(d2[idx])
            t = (0.0 - x0) / max(x1 - x0, 1e-12)
            k_nl_z[iz] = float(
                np.exp(lnk_tab[idx - 1] + t * (lnk_tab[idx] - lnk_tab[idx - 1]))
            )
        s8_z[iz] = float(
            np.sqrt(np.trapezoid(k_tab**2 * pl * w_top**2, k_tab) / (2.0 * np.pi**2))
        )

    return dict(
        z=z,
        dz=dz,
        chi=chi,
        dchi_dz=dchi_dz,
        h_z=h_z,
        om0=om0,
        h=float(c["h"]),
        w_l=w_l,
        w_g=w_g,
        w_mag_l=w_mag_l,
        k_tab=k_tab,
        lnk_tab=lnk_tab,
        lnp_tab=lnp_tab,
        n_eff_tab=n_eff_tab,
        k_nl_z=k_nl_z,
        s8_z=s8_z,
        pk_nl=pk_nl,
        lensing_kernel_fn=_lensing_kernel,
    )


def _bispectrum_integral_z(
    ctx: dict[str, Any],
    ell_nodes: np.ndarray,
    *,
    n_l1: int = 32,
    n_phi: int = 24,
    l1_min: float = 5.0,
    l1_max: float = 1.5e4,
) -> np.ndarray:
    """Precompute the 2D bispectrum integral ``I(ell, z)`` once for all tracer triplets.

    Uses exact closed-triangle wavenumbers ``k = ell / chi`` and symmetrized
    ``0.5 * (cos(2 phi_1) + cos(2 phi_2))`` geometry (Calum Murray,
    ``calumhrmurray/pando-theory:los_magnification.py``).
    """
    z = ctx["z"]
    chi = ctx["chi"]
    lnk_tab = ctx["lnk_tab"]
    lnp_tab = ctx["lnp_tab"]
    n_eff_tab = ctx["n_eff_tab"]
    k_nl_z = ctx["k_nl_z"]
    s8_z = ctx["s8_z"]

    ln_l1_nodes, w_ln_l1 = np.polynomial.legendre.leggauss(n_l1)
    a_ln, b_ln = np.log(l1_min), np.log(l1_max)
    ln_l1 = 0.5 * (b_ln - a_ln) * ln_l1_nodes + 0.5 * (b_ln + a_ln)
    l1 = np.exp(ln_l1)
    dl1_w = 0.5 * (b_ln - a_ln) * w_ln_l1 * (l1**2)

    phi_nodes, w_phi = np.polynomial.legendre.leggauss(n_phi)
    phi = 0.5 * np.pi * (phi_nodes + 1.0)
    dphi_w = 2.0 * (0.5 * np.pi * w_phi) / (2.0 * np.pi) ** 2

    L1 = l1[:, None]
    PHI = phi[None, :]
    W2D = dl1_w[:, None] * dphi_w[None, :]

    b_int = np.zeros((len(ell_nodes), len(z)), dtype=float)
    for il, ell in enumerate(ell_nodes):
        lx2 = ell - L1 * np.cos(PHI)
        ly2 = -L1 * np.sin(PHI)
        L2 = np.maximum(np.sqrt(lx2**2 + ly2**2), 1e-3)
        cos2_l2 = (lx2**2 - ly2**2) / (L2**2)
        cos2_l1 = np.cos(2.0 * PHI)
        geom_w = W2D * 0.5 * (cos2_l1 + cos2_l2)

        for iz in range(len(z)):
            inv_chi = 1.0 / chi[iz]
            k_ell = np.array(ell * inv_chi)
            k1 = L1 * inv_chi
            k2 = L2 * inv_chi
            lnk_ell, lnk1, lnk2 = np.log(k_ell), np.log(k1), np.log(k2)
            p_ell = np.exp(
                np.interp(lnk_ell, lnk_tab, lnp_tab[iz], left=-70.0, right=-70.0)
            )
            p1 = np.exp(np.interp(lnk1, lnk_tab, lnp_tab[iz], left=-70.0, right=-70.0))
            p2 = np.exp(np.interp(lnk2, lnk_tab, lnp_tab[iz], left=-70.0, right=-70.0))
            n_ell = np.interp(lnk_ell, lnk_tab, n_eff_tab)
            n1 = np.interp(lnk1, lnk_tab, n_eff_tab)
            n2 = np.interp(lnk2, lnk_tab, n_eff_tab)
            b_m = _bispectrum_sc01(
                k_ell, k1, k2, p_ell, p1, p2, n_ell, n1, n2, k_nl_z[iz], s8_z[iz]
            )
            b_int[il, iz] = float(np.sum(geom_w * b_m))
    return b_int


def _interp_ell_nodes(
    ell_nodes: np.ndarray, nodes_arr: np.ndarray, lmax: int
) -> np.ndarray:
    ells_all = np.arange(2, lmax + 1, dtype=float)
    ln_n = np.log(ell_nodes.astype(float))
    ln_a = np.log(ells_all)
    arr = np.zeros((nodes_arr.shape[0], lmax + 1), dtype=float)
    for p in range(nodes_arr.shape[0]):
        if np.any(nodes_arr[p] != 0):
            arr[p, 2:] = np.interp(ln_a, ln_n, nodes_arr[p])
    return arr


def source_mag_bispectrum_delta_cl(
    sv: Any,
    lmax: int,
    q_source: list[float] | dict[str, list[float]],
    *,
    include_comag: bool = False,
    _ctx: dict[str, Any] | None = None,
    _b_int: np.ndarray | None = None,
    _ell_nodes: np.ndarray | None = None,
) -> np.ndarray | dict[str, np.ndarray]:
    """Leading-order reduced-shear + source-magnification bispectrum shift
    ``Delta C_ell^{LL}`` and ``Delta C_ell^{GL}`` for observed shear
    ``gamma_hat_i = (1 + q_i kappa_i) gamma_i`` (where ``q_i = 1 + c_{S,i}``),
    using Scoccimarro & Couchman (2001, Eqs. 9-12) ``F_2^eff`` in the Limber
    approximation (adapted from Calum Murray, ``calumhrmurray/pando-theory``).

    When ``include_comag=True``, adds the joint lens-source foreground-filament
    co-magnification term ``c_L (1 + c_S) <kappa_L kappa_S gamma_t>`` to ``GL``.
    Accepts either a single ``q_source`` vector (returning ``(n_pair, lmax + 1)``)
    or a ``{tag: q_source}`` dict (computing the bispectrum integral once and
    returning ``{tag: (n_pair, lmax + 1)}``).
    """
    ctx = _camb_survey_context(sv) if _ctx is None else _ctx
    ell_nodes = (
        np.unique(np.round(np.geomspace(10, lmax, 24)).astype(int))
        if _ell_nodes is None
        else _ell_nodes
    )
    b_int = _bispectrum_integral_z(ctx, ell_nodes) if _b_int is None else _b_int

    measure_z = (ctx["dz"] * ctx["dchi_dz"]) / (ctx["chi"] ** 4)
    w_l, w_g, w_mag_l = ctx["w_l"], ctx["w_g"], ctx["w_mag_l"]
    mag_slopes = sv["lenses"]["mag_slope"]
    if np.ndim(mag_slopes) == 0:
        mag_slopes = [float(mag_slopes)] * sv.n_lens
    c_l = [5.0 * float(s) - 2.0 for s in mag_slopes]

    is_dict = isinstance(q_source, dict)
    q_map = q_source if is_dict else {"_": q_source}
    pair_idx = {p: k for k, p in enumerate(sv.pairs)}
    dcl_nodes = {
        tag: np.zeros((len(sv.pairs), len(ell_nodes)), dtype=float) for tag in q_map
    }

    for tag, qs in q_map.items():
        for i in range(sv.n_source):
            for j in range(i, sv.n_source):
                p = pair_idx[(f"l{i}", f"l{j}")]
                w_ijk = (
                    qs[i] * w_l[i] * w_l[i] * w_l[j] + qs[j] * w_l[j] * w_l[j] * w_l[i]
                )
                dcl_nodes[tag][p] = b_int @ (measure_z * w_ijk)
        for i in range(sv.n_lens):
            for j in range(sv.n_source):
                p = pair_idx[(f"g{i}", f"l{j}")]
                w_lens = w_g[i] + c_l[i] * w_mag_l[i] if include_comag else w_g[i]
                w_ijk = qs[j] * w_lens * w_l[j] * w_l[j]
                dcl_nodes[tag][p] = b_int @ (measure_z * w_ijk)

    outs = {
        tag: _interp_ell_nodes(ell_nodes, nodes, lmax)
        for tag, nodes in dcl_nodes.items()
    }
    return outs if is_dict else outs["_"]


def pei92_smc(lam_um: np.ndarray | float) -> np.ndarray:
    """SMC extinction curve ``A(lambda)/A(V)`` from Pei (1992, Table 4).

    Ported from Calum Murray (``calumhrmurray/pando-theory:chromatic_dust.py``).
    """
    lam = np.atleast_1d(np.asarray(lam_um, dtype=float))
    terms = (
        (185.0, 0.042, 90.0, 2.0),
        (27.0, 0.080, 5.50, 4.0),
        (0.005, 0.220, -1.95, 2.0),
        (0.010, 9.7, -1.95, 2.0),
        (0.012, 18.0, -1.80, 2.0),
        (0.030, 25.0, 0.00, 2.0),
    )

    def _xi(w: np.ndarray) -> np.ndarray:
        s = np.zeros_like(w, dtype=float)
        for ai, li, bi, ni in terms:
            r = w / li
            s += ai / (r**ni + r ** (-ni) + bi)
        return s

    out = _xi(lam) / _xi(np.array([0.55]))[0]
    return out[0] if np.ndim(lam_um) == 0 else out


def _photoz_reddening_dz_per_tau_v(
    band_wavelengths_um: np.ndarray,
    z_source: float,
    z_lens: float = 0.35,
) -> float:
    """Linearized photo-z reddening slope ``dz_phot / dtau_V_rest`` (Calum Murray,
    ``calumhrmurray/pando-theory:chromatic_dust.py``).

    The galaxy spectrum is a toy, two blackbodies and a smooth break, so the slope is an
    order of magnitude. Don't quote parameter shifts that depend on it."""
    lam = np.asarray(band_wavelengths_um, dtype=float)

    def _sed_mag(zv: float) -> np.ndarray:
        lam_r = lam / (1.0 + zv)
        x_bb = 14387.77 / (lam_r * 3800.0)
        x_hot = 14387.77 / (lam_r * 9000.0)
        f_cool = (lam_r**-3) / np.expm1(np.clip(x_bb, 1e-4, 500.0))
        f_hot = 0.015 * (lam_r**-3) / np.expm1(np.clip(x_hot, 1e-4, 500.0))
        m_cont = -2.5 * np.log10(np.maximum(f_cool + f_hot, 1e-300))
        break_step = 0.85 * 0.5 * (1.0 - np.tanh((lam_r - 0.40) / 0.035))
        return m_cont + break_step

    eps_z = 1e-4
    dm_dz = (_sed_mag(z_source + eps_z) - _sed_mag(z_source - eps_z)) / (2.0 * eps_z)
    J = np.column_stack([dm_dz, np.ones_like(lam)])
    k_lam = pei92_smc(lam / (1.0 + z_lens))
    delta = np.linalg.solve(J.T @ J, J.T @ k_lam)
    return max(float(delta[0]) * _MAG_PER_TAU, 0.0)


def cgm_dust_delta_cl(
    sv: Any,
    lmax: int,
    *,
    amp_scale: float = 1.0,
    lam_src_um: float = 0.625,
    lam_lens_um: float = 0.784,
    alpha_source: tuple[float, ...] = SOURCE_ALPHA_BY_BIN,
    band_wavelengths_um: tuple[float, ...] = UNIONS_BANDS_UM,
    _ctx: dict[str, Any] | None = None,
    _b_int: np.ndarray | None = None,
    _ell_nodes: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """CGM dust systematic shifts ``Delta C_ell`` on ``sv`` (adapted from Calum Murray,
    ``calumhrmurray/pando-theory:feat/theory-chromatic-dust-los-magnification``).

    Calibrated to Ménard et al. (2010) at ``amp_scale=1.0`` (``amp_scale=0.5``
    matches the empirical LSx dust amplitude). Returns a dict with keys:
    ``dust_lens_2pt`` (2-point lens attenuation in ``GG`` and ``GL``),
    ``dust_src_3pt_gl`` (3-point source attenuation + photo-z reddening in ``GL``),
    ``dust_src_3pt_ll`` (same in ``LL``), and ``dust_total`` (sum of all three).
    """
    ctx = _camb_survey_context(sv) if _ctx is None else _ctx
    ell_nodes = (
        np.unique(np.round(np.geomspace(10, lmax, 24)).astype(int))
        if _ell_nodes is None
        else _ell_nodes
    )
    b_int = _bispectrum_integral_z(ctx, ell_nodes) if _b_int is None else _b_int

    z, dz, chi, dchi_dz = ctx["z"], ctx["dz"], ctx["chi"], ctx["dchi_dz"]
    z_fine = sv.z
    w_l, w_g, w_mag_l = ctx["w_l"], ctx["w_g"], ctx["w_mag_l"]

    # Ménard+2010 Eq. (30) & (35): tau_V_rest / Sigma_mass [pc^2 / (h Msun)]
    k_v_cal = float(pei92_smc(0.55 / (1.0 + 0.36)))
    av_rest_100kpc = amp_scale * 4.14e-3 / k_v_cal
    tau_v_per_sigma = _LN10_OVER_2P5 * (av_rest_100kpc * (10.0**-0.84)) / 8.1
    rho_m0_hmsun_pc2_per_mpc = ctx["om0"] * 0.277536627 * ctx["h"]

    def _dust_rest_kernel(nz_f: np.ndarray) -> np.ndarray:
        nz_z = np.interp(z, z_fine, nz_f)
        dz_seg = np.diff(z)
        seg = 0.5 * (nz_z[:-1] + nz_z[1:]) * dz_seg
        cum_n = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
        return tau_v_per_sigma * rho_m0_hmsun_pc2_per_mpc * (1.0 + z) ** 2 * cum_n

    k_lens_z = pei92_smc(lam_lens_um / (1.0 + z))
    k_src_z = pei92_smc(lam_src_um / (1.0 + z))
    mag_slopes = sv["lenses"]["mag_slope"]
    if np.ndim(mag_slopes) == 0:
        mag_slopes = [float(mag_slopes)] * sv.n_lens

    w_dust_lens = []
    w_g_tot = []
    for i in range(sv.n_lens):
        alpha_l = 2.5 * float(mag_slopes[i])
        c_l = 5.0 * float(mag_slopes[i]) - 2.0
        w_dust_lens.append(-alpha_l * _dust_rest_kernel(sv.nz[f"g{i}"]) * k_lens_z)
        w_g_tot.append(w_g[i] + c_l * w_mag_l[i])

    # Source effective dust + photo-z reddening kernel
    w_dust_src = []
    eps_z = 0.01
    for j in range(sv.n_source):
        nz_f = sv.nz[f"l{j}"]
        mean_z = float(np.trapezoid(z_fine * nz_f, z_fine))
        nz_p = np.interp(z_fine - eps_z, z_fine, nz_f, left=0.0, right=0.0)
        nz_p /= max(float(np.trapezoid(nz_p, z_fine)), 1e-30)
        nz_m = np.interp(z_fine + eps_z, z_fine, nz_f, left=0.0, right=0.0)
        nz_m /= max(float(np.trapezoid(nz_m, z_fine)), 1e-30)
        wk_p = ctx["lensing_kernel_fn"](nz_p)
        wk_m = ctx["lensing_kernel_fn"](nz_m)
        dln_wk_dz = np.where(
            w_l[j] > 1e-10,
            (wk_p - wk_m) / (2.0 * eps_z * np.maximum(w_l[j], 1e-12)),
            0.0,
        )
        dln_wk_dz = np.clip(dln_wk_dz, 0.0, 10.0)
        dz_per_tau = _photoz_reddening_dz_per_tau_v(band_wavelengths_um, mean_z)
        w_rest = _dust_rest_kernel(nz_f)
        alpha_s = (
            float(alpha_source[j]) if j < len(alpha_source) else float(alpha_source[-1])
        )
        w_dust_src.append((alpha_s * k_src_z + dz_per_tau * dln_wk_dz) * w_rest)

    # 2-pt Limber power spectrum on ell_nodes
    w_limber_2pt = (dz * dchi_dz) / (chi**2)
    p_nl_ell = np.empty((len(ell_nodes), len(z)), dtype=float)
    for il, ell in enumerate(ell_nodes):
        for iz, zi in enumerate(z):
            k_val = (ell + 0.5) / chi[iz]
            p_nl_ell[il, iz] = float(ctx["pk_nl"].P(float(zi), k_val))
    measure_3pt = (dz * dchi_dz) / (chi**4)

    pair_idx = {p: k for k, p in enumerate(sv.pairs)}
    n_pair, n_ell = len(sv.pairs), len(ell_nodes)
    lens_2pt = np.zeros((n_pair, n_ell), dtype=float)
    src_3pt_gl = np.zeros((n_pair, n_ell), dtype=float)
    src_3pt_ll = np.zeros((n_pair, n_ell), dtype=float)

    for i in range(sv.n_lens):
        p = pair_idx[(f"g{i}", f"g{i}")]
        dw = w_dust_lens[i]
        lens_2pt[p] = p_nl_ell @ (w_limber_2pt * (2.0 * w_g_tot[i] * dw + dw * dw))
    for i in range(sv.n_lens):
        for j in range(sv.n_source):
            p = pair_idx[(f"g{i}", f"l{j}")]
            lens_2pt[p] = p_nl_ell @ (w_limber_2pt * w_dust_lens[i] * w_l[j])
            src_3pt_gl[p] = -(b_int @ (measure_3pt * w_g[i] * w_dust_src[j] * w_l[j]))
    for i in range(sv.n_source):
        for j in range(i, sv.n_source):
            p = pair_idx[(f"l{i}", f"l{j}")]
            w_ijk = w_l[j] * w_dust_src[i] * w_l[i] + w_l[i] * w_dust_src[j] * w_l[j]
            src_3pt_ll[p] = -(b_int @ (measure_3pt * w_ijk))

    out_lens = _interp_ell_nodes(ell_nodes, lens_2pt, lmax)
    out_gl = _interp_ell_nodes(ell_nodes, src_3pt_gl, lmax)
    out_ll = _interp_ell_nodes(ell_nodes, src_3pt_ll, lmax)
    return {
        "dust_lens_2pt": out_lens,
        "dust_src_3pt_gl": out_gl,
        "dust_src_3pt_ll": out_ll,
        "dust_total": out_lens + out_gl + out_ll,
    }
