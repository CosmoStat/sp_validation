"""Physical systematic perturbation builders for the 3x2pt desk calculator.

Provides exact data-vector perturbation helpers for:
- Real-space PSF leakage ``(alpha, beta[, eta])`` via the ``rho_{0..5}`` model
  matching :class:`sp_validation.cloe.systematics.PsfLeakage`.
- Leading-order reduced-shear and source-magnification bispectrum shift
  ``Delta C_ell^{LL, GL}`` (Scoccimarro & Couchman 2001 / Krause & Hirata 2010).
- Reference LSx v0.92 lens magnification slopes, UNIONS v2.0.0 source count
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


def source_mag_bispectrum_delta_cl(
    sv: Any, lmax: int, q_source: list[float] | dict[str, list[float]]
) -> np.ndarray | dict[str, np.ndarray]:
    """Leading-order reduced-shear + source-magnification bispectrum shift
    ``Delta C_ell^{LL}`` and ``Delta C_ell^{GL}`` for observed shear
    ``gamma_hat_i = (1 + q_i kappa_i) gamma_i``, using Scoccimarro-Couchman
    (2001) nonlinear bispectrum in the Limber approximation.

    Accepts either a single ``q_source`` vector (returning ``(n_pair, lmax + 1)``)
    or a ``{tag: q_source}`` dict (computing the bispectrum integral once and
    returning ``{tag: (n_pair, lmax + 1)}``).
    """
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

    z = np.linspace(0.02, 2.1, 60)
    dz = z[1] - z[0]
    c_km = 299792.458
    h_z = bg.hubble_parameter(z)
    chi = bg.comoving_radial_distance(z)
    om0 = (c["omch2"] + c["ombh2"] + pars.omeganu * c["h"] ** 2) / c["h"] ** 2
    pref_l = 1.5 * (100 * c["h"] / c_km) ** 2 * om0 * (1.0 + z) * chi

    z_fine = sv.z
    chi_fine = bg.comoving_radial_distance(z_fine)
    w_l = np.zeros((sv.n_source, len(z)))
    for i in range(sv.n_source):
        nz_f = sv.nz[f"l{i}"]
        for iz, zi in enumerate(z):
            m = z_fine > zi
            w_l[i, iz] = pref_l[iz] * np.trapezoid(
                nz_f[m] * (1.0 - chi[iz] / chi_fine[m]), z_fine[m]
            )
    w_g = np.zeros((sv.n_lens, len(z)))
    for i in range(sv.n_lens):
        nz_i = np.interp(z, z_fine, sv.nz[f"g{i}"])
        w_g[i] = sv["lenses"]["bias"][i] * nz_i * (h_z / c_km)

    k_tab = np.geomspace(1e-3, 30.0, 200)
    k_nl_z = np.zeros(len(z))
    for iz, zi in enumerate(z):
        d2 = k_tab**3 * pk_lin.P(zi, k_tab) / (2 * np.pi**2)
        k_nl_z[iz] = np.interp(1.0, d2, k_tab)
    r8 = 8.0 / c["h"]
    w_top = (
        3.0 * (np.sin(r8 * k_tab) - r8 * k_tab * np.cos(r8 * k_tab)) / (r8 * k_tab) ** 3
    )
    s8_z = np.array(
        [
            np.sqrt(
                np.trapezoid(k_tab**2 * pk_lin.P(zi, k_tab) * w_top**2, k_tab)
                / (2 * np.pi**2)
            )
            for zi in z
        ]
    )

    def sc01_coeffs(k_arr: np.ndarray, iz: int):
        q = k_arr / max(k_nl_z[iz], 1e-3)
        dk = 1.05
        n_eff = np.log(
            np.maximum(pk_lin.P(z[iz], k_arr * dk), 1e-30)
            / np.maximum(pk_lin.P(z[iz], k_arr / dk), 1e-30)
        ) / (2.0 * np.log(dk))
        n_eff = np.clip(n_eff, -2.5, 0.5)
        q3 = np.clip(q, 1e-4, 1e3)
        q_n = (q3 * 0.7) ** (n_eff + 3.0)
        s8 = s8_z[iz]
        a_sc = (1.0 + (s8 ** (-0.2)) * np.sqrt(0.7) * (q3 * 0.7) ** (n_eff + 3.5)) / (
            1.0 + q_n
        )
        b_sc = (1.0 + 0.2 * (n_eff + 3.0) * q3**2) / (1.0 + 0.4 * q3**2)
        c_sc = (
            1.0 + 4.5 / (1.5 + (n_eff + 3.0) ** 4) * (2.0 * q3) ** (n_eff + 3.0)
        ) / (1.0 + (2.0 * q3) ** (n_eff + 3.5))
        return a_sc, b_sc, c_sc

    ell_nodes = np.unique(np.round(np.geomspace(10, lmax, 24)).astype(int))
    lp_grid = np.geomspace(5.0, 20000.0, 48)
    dln_lp = np.log(lp_grid[1] / lp_grid[0])
    phi_x, phi_w = np.polynomial.legendre.leggauss(24)
    phi = np.pi * (phi_x + 1.0)
    w_phi = np.pi * phi_w
    cos_phi = np.cos(phi)
    cos_2phi = np.cos(2.0 * phi)
    measure_z = (c_km * dz) / (h_z * chi**4)

    is_dict = isinstance(q_source, dict)
    q_map = q_source if is_dict else {"_": q_source}
    pair_idx = {p: k for k, p in enumerate(sv.pairs)}
    dcl_nodes = {
        tag: np.zeros((len(sv.pairs), len(ell_nodes)), dtype=float) for tag in q_map
    }

    for il, ell in enumerate(ell_nodes):
        lp = lp_grid[:, None]
        l3 = np.sqrt(
            np.maximum(ell**2 + lp**2 - 2.0 * ell * lp * cos_phi[None, :], 1.0)
        )
        c12 = -cos_phi[None, :] * np.ones_like(lp)
        c13 = (lp**2 - ell**2 - l3**2) / (2.0 * ell * l3)
        c23 = (ell**2 - lp**2 - l3**2) / (2.0 * lp * l3)
        w2d = (
            (lp_grid**2 * dln_lp)[:, None]
            * (w_phi * cos_2phi)[None, :]
            / (2.0 * np.pi) ** 2
        )

        b_int_z = np.zeros(len(z), dtype=float)
        for iz, zi in enumerate(z):
            k1 = (ell + 0.5) / chi[iz]
            k2 = (lp + 0.5) / chi[iz]
            k3 = (l3 + 0.5) / chi[iz]
            p1 = float(pk_nl.P(zi, k1))
            p2 = pk_nl.P(zi, k2.ravel()).reshape(k2.shape)
            p3 = pk_nl.P(zi, k3.ravel()).reshape(k3.shape)
            a1, b1_c, c1_c = sc01_coeffs(np.array([k1]), iz)
            a1, b1_c, c1_c = float(a1[0]), float(b1_c[0]), float(c1_c[0])
            a2, b2_c, c2_c = sc01_coeffs(k2.ravel(), iz)
            a2, b2_c, c2_c = (
                a2.reshape(k2.shape),
                b2_c.reshape(k2.shape),
                c2_c.reshape(k2.shape),
            )
            a3, b3_c, c3_c = sc01_coeffs(k3.ravel(), iz)
            a3, b3_c, c3_c = (
                a3.reshape(k3.shape),
                b3_c.reshape(k3.shape),
                c3_c.reshape(k3.shape),
            )

            def f2(ka, kb, cab, aa, ab, ba, bb, ca, cb):
                return (
                    (5.0 / 7.0) * aa * ab
                    + 0.5 * cab * (ka / kb + kb / ka) * ba * bb
                    + (2.0 / 7.0) * (cab**2) * ca * cb
                )

            b_d = (
                2.0 * f2(k1, k2, c12, a1, a2, b1_c, b2_c, c1_c, c2_c) * p1 * p2
                + 2.0 * f2(k1, k3, c13, a1, a3, b1_c, b3_c, c1_c, c3_c) * p1 * p3
                + 2.0 * f2(k2, k3, c23, a2, a3, b2_c, b3_c, c2_c, c3_c) * p2 * p3
            )
            b_int_z[iz] = float(np.sum(w2d * b_d))

        for tag, qs in q_map.items():
            for i in range(sv.n_source):
                for j in range(i, sv.n_source):
                    p = pair_idx[(f"l{i}", f"l{j}")]
                    w_ijk = (
                        qs[i] * w_l[i] * w_l[i] * w_l[j]
                        + qs[j] * w_l[j] * w_l[j] * w_l[i]
                    )
                    dcl_nodes[tag][p, il] = float(np.sum(measure_z * w_ijk * b_int_z))
            for i in range(sv.n_lens):
                for j in range(sv.n_source):
                    p = pair_idx[(f"g{i}", f"l{j}")]
                    w_ijk = qs[j] * w_g[i] * w_l[j] * w_l[j]
                    dcl_nodes[tag][p, il] = float(np.sum(measure_z * w_ijk * b_int_z))

    ells_all = np.arange(2, lmax + 1, dtype=float)
    ln_n = np.log(ell_nodes.astype(float))
    ln_a = np.log(ells_all)
    outs = {}
    for tag, nodes in dcl_nodes.items():
        arr = np.zeros((len(sv.pairs), lmax + 1), dtype=float)
        for p in range(len(sv.pairs)):
            if np.any(nodes[p] != 0):
                arr[p, 2:] = np.interp(ln_a, ln_n, nodes[p])
        outs[tag] = arr
    return outs if is_dict else outs["_"]
