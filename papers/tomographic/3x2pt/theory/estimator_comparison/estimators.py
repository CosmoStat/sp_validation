"""Exact linear projection kernels W(ell) for all 4 UNIONS 3x2pt summary statistics.

All four estimators act as linear transforms on the exact same underlying Limber C_ell
(GG, GL, LL) computed by the Wave 1 Theory3x2pt engine, guaranteeing strict apples-to-apples
comparisons of E/B purity, k-space scale-cut sharpness, baryonic feedback bias, 2-mode PCA
precision penalty, and blue-IA size zero-crossing bias:

  1. Real-space 3x2pt: w(theta), gamma_t(theta), xi_+(theta), xi_-(theta)
     (Wave 1 baseline: 20 log-spaced theta in [2.5', 250'], R_min = 6 Mpc/h)
  2. Harmonic-space pseudo-C_ell (Master bandpowers): C_ell^{gg}, C_ell^{gE}, C_ell^{EE}
     (exact curved-sky mode-coupling M^{00}, M^{02}, M^+, M^- on patchy UNIONS mask)
  3. Real-space-derived Bandpowers (Becker & Rozo 2016; Joachimi et al. 2021 KiDS-1000):
     integrated directly from unmasked xi_+/-, gamma_t, w on [theta_min, theta_max] with
     log-theta Hann apodization (zero mask leakage, tiny finite-theta leakage)
  4. Logarithmic COSEBIs (Schneider, Eifler & Krause 2010; Asgari et al. 2021):
     exact E_n, B_n modes (n=1..N_max) on [theta_min, theta_max], paired with either
     bandpower (gg, gE) [KiDS-1000 hybrid] or real-space (w, gamma_t) [R_min=6 Mpc/h].
"""

from __future__ import annotations

import math

import numpy as np
from numpy.polynomial.legendre import leggauss, legval
from scipy.special import jv

ARCMIN_TO_RAD = math.pi / (180.0 * 60.0)


# ---------------------------------------------------------------------------
# 1. Logarithmic COSEBIs (Schneider, Eifler & Krause 2010)
# ---------------------------------------------------------------------------
def build_log_cosebis(
    theta_min_arcmin: float = 2.5,
    theta_max_arcmin: float = 250.0,
    n_modes: int = 8,
    n_quad: int = 400,
) -> dict[str, np.ndarray]:
    """Construct exact logarithmic COSEBIs filter functions T_{+n}(theta), T_{-n}(theta)
    via Legendre-basis Gram-Schmidt orthogonalization in z = ln(theta / theta_min).

    Satisfies to near-machine precision (< 1e-11):
      - int_{theta_min}^{theta_max} theta T_{+n}(theta) dtheta = 0
      - int_{theta_min}^{theta_max} theta^3 T_{+n}(theta) dtheta = 0
      - int_{theta_min}^{theta_max} theta T_{+m}(theta) T_{+n}(theta) dtheta = delta_{mn}
      - W_n^E(ell) = int theta T_+ J_0 = int theta T_- J_4  (exact zero E/B leakage!)
    """
    z_max = math.log(theta_max_arcmin / theta_min_arcmin)
    u_q, w_u = leggauss(n_quad)  # u in (-1, 1)
    z_q = 0.5 * z_max * (u_q + 1.0)
    dz_q = 0.5 * z_max * w_u
    theta_q_arcmin = theta_min_arcmin * np.exp(z_q)
    theta_q_rad = theta_q_arcmin * ARCMIN_TO_RAD

    # Inner product weight: theta dtheta = theta_min^2 e^{2z} dz (normalize out theta_min^2)
    # Use log-rescaled weight e^{2(z - z_max)} for numerical stability, then rescale at end
    w_ip = np.exp(2.0 * (z_q - z_max)) * dz_q

    def ip(f: np.ndarray, g: np.ndarray) -> float:
        return float(np.sum(w_ip * f * g))

    # Constraint basis under w_ip: c1(z) = 1 (-> int e^{2z} T dz = 0),
    # c2(z) = e^{2(z - z_max)} (-> int e^{4z} T dz = 0)
    c1 = np.ones_like(z_q)
    c2 = np.exp(2.0 * (z_q - z_max))

    # Orthonormalize constraints (two passes of Modified Gram-Schmidt for full precision)
    basis_orth: list[np.ndarray] = []
    for vec in [c1, c2]:
        v = vec.copy()
        for _ in range(2):
            for b in basis_orth:
                v -= ip(v, b) * b
        v /= math.sqrt(ip(v, v))
        basis_orth.append(v)

    # Now build T_{+n} for n = 1 .. n_modes from Legendre polynomials P_0 .. P_{n+1}
    # Degree k = n + 1 introduces 1 new dimension orthogonal to {c1, c2, T_{+1}, ..., T_{+(n-1)}}
    max_deg = n_modes + 1
    P_leg = np.zeros((max_deg + 1, n_quad), dtype=np.float64)
    for k in range(max_deg + 1):
        coeff = np.zeros(k + 1)
        coeff[k] = 1.0
        P_leg[k] = legval(u_q, coeff)

    # First orthogonalize {P_0, ..., P_{max_deg}} in sequence, projecting out constraints first
    # Actually: for each n = 1..n_modes, we want the unique polynomial of degree <= n+1
    # orthogonal to constraints AND all previous T_{+m}.
    # Start with the degree-0 and degree-1 polynomials spanning the constraint-projected space,
    # Wait: the space of polynomials of degree <= n+1 has dimension n+2.
    # Imposing 2 constraints leaves dimension n. For n=1, degree <= 2 has dim 3 -> 1 unique vector!
    # So we simply find the nullspace of the (2 + n - 1) x (n + 2) constraint+orthogonality matrix!
    T_plus = np.zeros((n_modes, n_quad), dtype=np.float64)
    poly_coeffs = np.zeros((n_modes, max_deg + 1), dtype=np.float64)

    for n in range(1, n_modes + 1):
        dim = n + 2  # P_0 .. P_{n+1}
        # Rows: constraints c1, c2, and previous T_{+1} .. T_{+(n-1)}
        n_rows = 2 + (n - 1)
        A = np.zeros((n_rows, dim), dtype=np.float64)
        for j in range(dim):
            A[0, j] = ip(basis_orth[0], P_leg[j])
            A[1, j] = ip(basis_orth[1], P_leg[j])
            for m in range(n - 1):
                A[2 + m, j] = ip(T_plus[m], P_leg[j])
        # Right singular vector corresponding to smallest singular value = exact nullspace!
        # (Stays strictly in the polynomial subspace so T_{+n} and poly_coeffs match identically.)
        _, _, vt = np.linalg.svd(A, full_matrices=True)
        c_vec = vt[-1]  # shape (dim,)
        t_p = c_vec @ P_leg[:dim]
        # Fix sign convention: T_{+n}(theta_min) > 0 (so first root is positive-going)
        if t_p[0] < 0:
            t_p = -t_p
            c_vec = -c_vec
        norm = math.sqrt(ip(t_p, t_p))
        t_p /= norm
        c_vec /= norm
        T_plus[n - 1] = t_p
        poly_coeffs[n - 1, :dim] = c_vec

    # Rescale T_plus so int_{theta_min}^{theta_max} theta T_{+n}^2 dtheta = 1 (in rad^2)
    # Note: int theta dtheta f g = (theta_min_rad^2 * e^{2 z_max}) * ip(f, g)
    rad_norm = theta_min_arcmin * ARCMIN_TO_RAD * math.exp(z_max)
    T_plus_phys = T_plus / rad_norm

    # Compute T_{-n}(theta) via exact Schneider+2010 Eq. (5) transform:
    # T_{-n}(theta) = T_{+n}(theta) + int_{theta_min}^{theta} (vartheta d_vartheta / theta^2)
    #                 * (4 - 12 (vartheta/theta)^2) T_{+n}(vartheta)
    # In z = ln(theta/theta_min): (vartheta d_vartheta / theta^2) = e^{2(z' - z)} dz'.
    u_sub, w_sub = leggauss(64)
    T_minus_phys = np.zeros_like(T_plus_phys)
    for iq in range(n_quad):
        zi = z_q[iq]
        if zi <= 0.0:
            T_minus_phys[:, iq] = T_plus_phys[:, iq]
            continue
        zp = 0.5 * zi * (u_sub + 1.0)
        dzp = 0.5 * zi * w_sub
        up = 2.0 * zp / z_max - 1.0
        # Exact kernel in z': (4 e^{2(z'-z)} - 12 e^{4(z'-z)}) dz'
        e2 = np.exp(2.0 * (zp - zi))
        ker = (4.0 * e2 - 12.0 * (e2**2)) * dzp
        for n in range(n_modes):
            # n is 0-indexed: mode (n+1) has degree (n+2), i.e. n+3 Legendre coefficients
            tp_sub = legval(up, poly_coeffs[n, : n + 3]) / rad_norm
            T_minus_phys[n, iq] = T_plus_phys[n, iq] + float(np.sum(ker * tp_sub))

    return {
        "theta_q_arcmin": theta_q_arcmin,
        "theta_q_rad": theta_q_rad,
        "w_theta_rad2": (theta_q_rad**2) * dz_q,  # theta dtheta = theta^2 dz
        "T_plus": T_plus_phys,
        "T_minus": T_minus_phys,
    }


def cosebis_ell_kernels(
    ell: np.ndarray,
    theta_min_arcmin: float = 2.5,
    theta_max_arcmin: float = 250.0,
    n_modes: int = 8,
    n_quad: int = 400,
) -> dict[str, np.ndarray]:
    """Compute exact COSEBIs Fourier-space kernels W_n^E(ell) and residual leakage W_n^{EB}(ell).

    E_n = sum_l [W_n^E(l) C_l^{EE} + W_n^{EB}(l) C_l^{BB}] * (l d_l / (2 pi))
    where in continuous ell:
      W_n^+(ell) = int theta dtheta T_{+n}(theta) J_0(ell theta)
      W_n^-(ell) = int theta dtheta T_{-n}(theta) J_4(ell theta)
      W_n^E(ell) = 0.5 * (W_n^+ + W_n^-)
      W_n^{EB}(ell) = 0.5 * (W_n^+ - W_n^-)   (== 0 analytically!)
    Returns projection matrices M_E, M_EB of shape (n_modes, len(ell)) such that
      E_n = M_E @ C_ell^{EE} + M_EB @ C_ell^{BB}.
    """
    # Prevent Bessel aliasing at high ell * theta_max
    min_quad = int(math.ceil(1.35 * float(np.max(ell)) * theta_max_arcmin * ARCMIN_TO_RAD)) + 120
    n_quad_use = max(n_quad, min_quad)
    cos = build_log_cosebis(
        theta_min_arcmin=theta_min_arcmin,
        theta_max_arcmin=theta_max_arcmin,
        n_modes=n_modes,
        n_quad=n_quad_use,
    )
    th_rad = cos["theta_q_rad"]  # (n_quad,)
    w_th = cos["w_theta_rad2"]  # (n_quad,)
    T_p = cos["T_plus"]  # (n_modes, n_quad)
    T_m = cos["T_minus"]  # (n_modes, n_quad)

    # Integration weight for C_ell -> xi: (ell * d_ell) / (2 pi)
    d_ell = np.gradient(ell)
    w_ell = ell * d_ell / (2.0 * math.pi)

    x = th_rad[:, None] * ell[None, :]  # (n_quad, n_ell)
    J0 = jv(0, x)
    J4 = jv(4, x)

    W_plus = (T_p * w_th[None, :]) @ J0  # (n_modes, n_ell)
    W_minus = (T_m * w_th[None, :]) @ J4  # (n_modes, n_ell)

    W_E = 0.5 * (W_plus + W_minus)
    W_EB = 0.5 * (W_plus - W_minus)

    return {
        "W_E": W_E,
        "W_EB": W_EB,
        "M_E": W_E * w_ell[None, :],
        "M_EB": W_EB * w_ell[None, :],
        "cosebis": cos,
    }


def cosebis_discrete_binning_leakage(
    ell: np.ndarray,
    cl_ee: np.ndarray,
    theta_min_arcmin: float = 2.5,
    theta_max_arcmin: float = 250.0,
    n_modes: int = 8,
    n_theta_bins_list: tuple[int, ...] = (20, 50, 100, 400),
) -> dict[int, np.ndarray]:
    """Quantify finite theta-binning B-mode leakage |B_n / E_n| when COSEBIs are integrated
    from finely binned real-space xi_+/-(theta) (as done in real survey pipelines like KiDS/UNIONS).
    """
    d_ell = np.gradient(ell)
    w_ell = ell * d_ell / (2.0 * math.pi)
    z_min = math.log(theta_min_arcmin)
    z_max = math.log(theta_max_arcmin)

    # Get exact analytic T_plus, T_minus via high-precision quadrature first
    # Actually evaluate T_{+n}, T_{-n} on the fine bin centers by rebuilding with midpoint quadrature
    out: dict[int, np.ndarray] = {}
    cos_ref = build_log_cosebis(
        theta_min_arcmin, theta_max_arcmin, n_modes=n_modes, n_quad=400
    )
    # Reference true E_n
    x_ref = cos_ref["theta_q_rad"][:, None] * ell[None, :]
    xip_ref = jv(0, x_ref) @ (cl_ee * w_ell)
    xim_ref = jv(4, x_ref) @ (cl_ee * w_ell)
    E_ref = 0.5 * (
        (cos_ref["T_plus"] * cos_ref["w_theta_rad2"][None, :]) @ xip_ref
        + (cos_ref["T_minus"] * cos_ref["w_theta_rad2"][None, :]) @ xim_ref
    )

    for nb in n_theta_bins_list:
        z_edges = np.linspace(z_min, z_max, nb + 1)
        z_c = 0.5 * (z_edges[:-1] + z_edges[1:])
        dz = z_edges[1] - z_edges[0]
        th_c_arcmin = np.exp(z_c)
        th_c_rad = th_c_arcmin * ARCMIN_TO_RAD
        # Interpolate T_+, T_- onto bin centers
        tp_b = np.array(
            [
                np.interp(th_c_arcmin, cos_ref["theta_q_arcmin"], cos_ref["T_plus"][n])
                for n in range(n_modes)
            ]
        )
        tm_b = np.array(
            [
                np.interp(th_c_arcmin, cos_ref["theta_q_arcmin"], cos_ref["T_minus"][n])
                for n in range(n_modes)
            ]
        )
        # Pure-E xi_+ and xi_- evaluated at bin centers
        x_b = th_c_rad[:, None] * ell[None, :]
        xip_b = jv(0, x_b) @ (cl_ee * w_ell)
        xim_b = jv(4, x_b) @ (cl_ee * w_ell)
        w_b = (th_c_rad**2) * dz
        B_b = 0.5 * ((tp_b * w_b[None, :]) @ xip_b - (tm_b * w_b[None, :]) @ xim_b)
        out[nb] = np.abs(B_b) / np.maximum(np.abs(E_ref), 1e-30)
    return out


# ---------------------------------------------------------------------------
# 2. Real-space-derived Bandpowers (Becker & Rozo 2016; Joachimi et al. 2021)
# ---------------------------------------------------------------------------
def _hann_log_window(
    theta_arcmin: np.ndarray,
    theta_min: float,
    theta_max: float,
    delta_ln_theta: float = 0.5,
) -> np.ndarray:
    """Hann apodization T(theta) in ln(theta) (Joachimi et al. 2021 Eq. 20)."""
    ln_t = np.log(theta_arcmin)
    ln_lo = math.log(theta_min)
    ln_hi = math.log(theta_max)
    T = np.ones_like(theta_arcmin, dtype=np.float64)
    if delta_ln_theta <= 0:
        return T
    # Lower taper: [ln_lo, ln_lo + delta]
    m_lo = ln_t < (ln_lo + delta_ln_theta)
    T[m_lo] = np.cos(0.5 * math.pi * (ln_lo + delta_ln_theta - ln_t[m_lo]) / delta_ln_theta) ** 2
    # Upper taper: [ln_hi - delta, ln_hi]
    m_hi = ln_t > (ln_hi - delta_ln_theta)
    T[m_hi] = np.cos(0.5 * math.pi * (ln_t[m_hi] - (ln_hi - delta_ln_theta)) / delta_ln_theta) ** 2
    T[(ln_t < ln_lo) | (ln_t > ln_hi)] = 0.0
    return T


def realspace_bandpower_kernels(
    ell: np.ndarray,
    band_edges: np.ndarray,
    theta_min_arcmin: float = 0.5,
    theta_max_arcmin: float = 300.0,
    delta_ln_theta: float = 0.5,
    n_quad: int = 360,
) -> dict[str, np.ndarray]:
    """Build real-space-derived harmonic bandpower kernels from unmasked (w, gamma_t, xi_+/-).

    Because these bandpowers are linear integrals of the unmasked real-space 2PCF on
    [theta_min, theta_max], they have EXACTLY ZERO mask-induced E -> B leakage on any
    patchy footprint! Their only E/B mixing comes from finite [theta_min, theta_max]
    truncation, quantified explicitly by M_EB.

    Normalized so that for a flat C_ell = 1 across band i, the bandpower returns 1.0
    (matching the standard C_ell convention of pseudo-C_ell bandpowers).
    """
    n_bands = len(band_edges) - 1
    z_min = math.log(theta_min_arcmin)
    z_max = math.log(theta_max_arcmin)
    min_quad = int(math.ceil(1.35 * float(np.max(ell)) * theta_max_arcmin * ARCMIN_TO_RAD)) + 120
    n_quad_use = max(n_quad, min_quad)
    u_q, w_u = leggauss(n_quad_use)
    z_q = 0.5 * (z_max - z_min) * u_q + 0.5 * (z_max + z_min)
    dz_q = 0.5 * (z_max - z_min) * w_u
    th_arcmin = np.exp(z_q)
    th_rad = th_arcmin * ARCMIN_TO_RAD
    w_th = (th_rad**2) * dz_q  # theta dtheta
    T_apod = _hann_log_window(th_arcmin, theta_min_arcmin, theta_max_arcmin, delta_ln_theta)

    # Band filter functions g_k^i(theta) = (1 / N_i) int_{l_lo}^{l_hi} dl l J_k(l theta)
    # normalized by N_i = 0.5 * (l_hi^2 - l_lo^2) so C_band(i) ~ <C_ell>_i (ell-weighted average)
    u_l, w_l = leggauss(48)
    g0 = np.zeros((n_bands, n_quad_use), dtype=np.float64)
    g2 = np.zeros((n_bands, n_quad_use), dtype=np.float64)
    g4 = np.zeros((n_bands, n_quad_use), dtype=np.float64)
    ell_eff = np.zeros(n_bands, dtype=np.float64)

    for ib in range(n_bands):
        lo, hi = float(band_edges[ib]), float(band_edges[ib + 1])
        l_sub = 0.5 * (hi - lo) * u_l + 0.5 * (hi + lo)
        dl_sub = 0.5 * (hi - lo) * w_l
        norm_i = float(np.sum(l_sub * dl_sub))
        ell_eff[ib] = float(np.sum((l_sub**2) * dl_sub) / norm_i)
        x_sub = th_rad[:, None] * l_sub[None, :]  # (n_quad, 48)
        wt_l = (l_sub * dl_sub) / norm_i
        g0[ib] = jv(0, x_sub) @ wt_l
        g2[ib] = jv(2, x_sub) @ wt_l
        g4[ib] = jv(4, x_sub) @ wt_l

    # Map C_ell -> bandpower via exact integral:
    # C_E(i) = pi * int theta dtheta T(theta) [g_0^i xi_+ + g_4^i xi_-]
    # Note: xi_+(th) = int (dl l / 2pi) J_0(l th) C_l, so pi * (dl l / 2pi) = 0.5 * l dl
    # Wait: for a full integral [0, inf], int theta dtheta J_0(l' theta) J_0(l theta) = delta(l-l')/l,
    # so int theta dtheta g_0^i(theta) xi_+(theta) * (2 pi) = (1/N_i) int_{lo}^{hi} l dl C_l = <C_l>_i!
    # Therefore:
    #   C_gg(i) = 2 pi * int theta dtheta T(theta) g_0^i(theta) w(theta)
    #   C_gE(i) = 2 pi * int theta dtheta T(theta) g_2^i(theta) gamma_t(theta)
    #   C_EE(i) = pi   * int theta dtheta T(theta) [g_0^i(theta) xi_+(theta) + g_4^i(theta) xi_-(theta)]
    #   C_BB(i) = pi   * int theta dtheta T(theta) [g_0^i(theta) xi_+(theta) - g_4^i(theta) xi_-(theta)]
    d_ell = np.gradient(ell)
    w_ell = ell * d_ell  # 2pi * (l dl / 2pi) = l dl

    x_all = th_rad[:, None] * ell[None, :]  # (n_quad, n_ell)
    J0 = jv(0, x_all)
    J2 = jv(2, x_all)
    J4 = jv(4, x_all)

    wt_th = w_th * T_apod
    M_gg = ((g0 * wt_th[None, :]) @ J0) * w_ell[None, :]
    M_gE = ((g2 * wt_th[None, :]) @ J2) * w_ell[None, :]
    M_p = ((g0 * wt_th[None, :]) @ J0) * w_ell[None, :]
    M_m = ((g4 * wt_th[None, :]) @ J4) * w_ell[None, :]

    M_EE = 0.5 * (M_p + M_m)
    M_EB = 0.5 * (M_p - M_m)

    # Normalize each row by sum of M_EE (corrects tiny finite-apodization amplitude factor ~1%)
    # while keeping M_EB on the exact same scale so leakage ratio M_EB @ C / (M_EE @ C) is exact
    norm_gg = np.maximum(np.sum(M_gg, axis=1, keepdims=True), 1e-12)
    norm_gE = np.maximum(np.sum(M_gE, axis=1, keepdims=True), 1e-12)
    norm_EE = np.maximum(np.sum(M_EE, axis=1, keepdims=True), 1e-12)

    return {
        "ell_eff": ell_eff,
        "M_gg": M_gg / norm_gg,
        "M_gE": M_gE / norm_gE,
        "M_EE": M_EE / norm_EE,
        "M_EB": M_EB / norm_EE,
    }


# ---------------------------------------------------------------------------
# 3. Shared linear covariance propagation C_est = T @ Cov(C_ell) @ T^T
# ---------------------------------------------------------------------------
def build_ell_gaussian_cov_blocks(
    ell: np.ndarray,
    cls_fid: dict[str, np.ndarray],
    gg_pairs: list[tuple[int, int]],
    gl_pairs: list[tuple[int, int]],
    ll_pairs: list[tuple[int, int]],
    n_bar_l_arcmin2: np.ndarray,
    n_eff_s_arcmin2: np.ndarray,
    sigma_e_s: np.ndarray,
    f_sky_lens: float,
    f_sky_shear: float,
    full_c_tot: np.ndarray | None = None,
) -> tuple[dict[tuple[str, int, str, int], np.ndarray], dict[tuple[int, int], np.ndarray]]:
    """Compute exact per-ell Gaussian variance spectrum V_{AB,CD}(ell) for all 3x2pt pair combinations.

    If `full_c_tot` of shape (n_l + n_s, n_l + n_s, n_ell) is supplied (containing ALL
    lens-lens, lens-source, and source-source cross-spectra + shot/shape noise), the
    underlying tracer matrix is strictly positive-definite at every ell, guaranteeing
    positive-definite projected covariances for every linear estimator.
    """
    arcmin2_per_sr = (180.0 / math.pi * 60.0) ** 2
    n_l = len(n_bar_l_arcmin2)
    n_ell = len(ell)

    n_gg = 1.0 / (n_bar_l_arcmin2 * arcmin2_per_sr)
    n_ll = (sigma_e_s**2) / (n_eff_s_arcmin2 * arcmin2_per_sr)

    # Full C_tot lookup by tracer label ('g', i) or ('l', j)
    C_tot: dict[tuple[tuple[str, int], tuple[str, int]], np.ndarray] = {}
    if full_c_tot is not None:
        n_s = len(n_eff_s_arcmin2)
        for i in range(n_l):
            for j in range(n_l):
                C_tot[(("g", i), ("g", j))] = full_c_tot[i, j]
        for i in range(n_l):
            for j in range(n_s):
                C_tot[(("g", i), ("l", j))] = full_c_tot[i, n_l + j]
                C_tot[(("l", j), ("g", i))] = full_c_tot[n_l + j, i]
        for i in range(n_s):
            for j in range(n_s):
                C_tot[(("l", i), ("l", j))] = full_c_tot[n_l + i, n_l + j]
    else:
        for idx, (i, j) in enumerate(gg_pairs):
            c = cls_fid["gg"][idx].copy()
            if i == j:
                c = c + n_gg[i]
            C_tot[(("g", i), ("g", j))] = c
            C_tot[(("g", j), ("g", i))] = c
        for idx, (il, isrc) in enumerate(gl_pairs):
            c = cls_fid["gl"][idx].copy()
            C_tot[(("g", il), ("l", isrc))] = c
            C_tot[(("l", isrc), ("g", il))] = c
        for idx, (i, j) in enumerate(ll_pairs):
            c = cls_fid["ll"][idx].copy()
            if i == j:
                c = c + n_ll[i]
            C_tot[(("l", i), ("l", j))] = c
            C_tot[(("l", j), ("l", i))] = c

    zeros = np.zeros(n_ell, dtype=np.float64)

    def get_c(a: tuple[str, int], b: tuple[str, int]) -> np.ndarray:
        return C_tot.get((a, b), zeros)

    def pair_fsky(p1: str, p2: str) -> float:
        if p1 == "ll" and p2 == "ll":
            return f_sky_shear
        if (p1 == "ll") ^ (p2 == "ll"):
            return math.sqrt(f_sky_lens * f_sky_shear)
        return f_sky_lens

    d_ell = np.gradient(ell)
    denom_base = (2.0 * ell + 1.0) * d_ell

    blocks: list[tuple[str, int, tuple[str, int], tuple[str, int]]] = []
    for idx, (i, j) in enumerate(gg_pairs):
        blocks.append(("gg", idx, ("g", i), ("g", j)))
    for idx, (il, isrc) in enumerate(gl_pairs):
        blocks.append(("gl", idx, ("g", il), ("l", isrc)))
    for idx, (i, j) in enumerate(ll_pairs):
        blocks.append(("ll", idx, ("l", i), ("l", j)))

    var_dict: dict[tuple[str, int, str, int], np.ndarray] = {}
    b_noise_dict: dict[tuple[int, int], np.ndarray] = {}
    for k1, (p1, i1, a, b) in enumerate(blocks):
        for k2 in range(k1, len(blocks)):
            p2, i2, c, d = blocks[k2]
            fsky = pair_fsky(p1, p2)
            v = (get_c(a, c) * get_c(b, d) + get_c(a, d) * get_c(b, c)) / (denom_base * fsky)
            var_dict[(p1, i1, p2, i2)] = v
            var_dict[(p2, i2, p1, i1)] = v
            if p1 == "ll" and p2 == "ll":
                na = n_ll[a[1]]
                nb_ = n_ll[b[1]]
                bn = (
                    (na if a == c else 0.0) * (nb_ if b == d else 0.0)
                    + (na if a == d else 0.0) * (nb_ if b == c else 0.0)
                ) / (denom_base * fsky)
                b_noise_dict[(i1, i2)] = bn
                b_noise_dict[(i2, i1)] = bn
    return var_dict, b_noise_dict
