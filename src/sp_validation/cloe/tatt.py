"""Pure-JAX one-loop TATT (Tidal Alignment and Tidal Torquing) intrinsic-alignment kernels.

Computes all ten one-loop TATT power-spectrum kernels — seven E-mode
(``A_0_0E``, ``C_0_0E``, ``A_0E_0E``, ``A_E2_E2``, ``A_0_E2``, ``B_0_E2``,
``D_0E_E2``) and three B-mode (``A_0B_0B``, ``A_B2_B2``, ``D_0B_B2``; Blazek
et al. 2019; Navarro-Girones et al. 2026 Eqs. 9–16) — from a linear matter
power spectrum ``P_lin(k, z=0)`` on a fixed log-spaced wavenumber grid using
FAST-PT FFTLog tensor convolutions and exact Toeplitz contraction.

All grid-dependent Wigner symbols, Gamma-function weights, and Toeplitz kernels
are precomputed once at construction time in NumPy/SciPy; :meth:`TATTEngine.kernels`
runs purely in JAX with zero ``fastpt`` runtime dependency and traces cleanly
under ``jax.jit``, ``jax.vmap``, and ``jax.grad``.
"""

from __future__ import annotations

import math

import numpy as np

from .nlbias import _c_window, _g_m_vals, _next_fast_len

# (alpha, beta, l1, l2, l, A) tables matching fastpt.IA_ta / IA_tt / IA_ABD.
_L_MAT_DELTAE1 = np.array(
    [
        [0, 0, 0, 2, 0, 17.0 / 21.0],
        [0, 0, 0, 2, 2, 4.0 / 21.0],
        [1, -1, 0, 2, 1, 0.5],
        [-1, 1, 0, 2, 1, 0.5],
    ],
    dtype=float,
)
_L_MAT_0E0E = np.array(
    [
        [0, 0, 0, 0, 0, 29.0 / 90.0],
        [0, 0, 2, 0, 0, 5.0 / 63.0],
        [0, 0, 2, 2, 0, 19.0 / 18.0],
        [0, 0, 0, 4, 0, 19.0 / 35.0],
    ],
    dtype=float,
)
_L_MAT_E = np.array(
    [
        [0, 0, 0, 0, 0, 16.0 / 81.0],
        [0, 0, 2, 0, 0, 713.0 / 1134.0],
        [0, 0, 4, 0, 0, 38.0 / 315.0],
        [0, 0, 2, 2, 0, 95.0 / 162.0],
        [0, 0, 1, 1, 1, -107.0 / 60.0],
        [0, 0, 3, 1, 1, -19.0 / 15.0],
        [0, 0, 0, 0, 2, 239.0 / 756.0],
        [0, 0, 2, 0, 2, 11.0 / 9.0],
        [0, 0, 2, 2, 2, 19.0 / 27.0],
        [0, 0, 1, 1, 3, -7.0 / 10.0],
        [0, 0, 0, 0, 4, 3.0 / 35.0],
    ],
    dtype=float,
)
_L_MAT_IAA = np.array(
    [
        [0, 0, 0, 0, 0, -31.0 / 210.0],
        [0, 0, 2, 0, 0, -34.0 / 63.0],
        [0, 0, 0, 0, 2, -47.0 / 147.0],
        [0, 0, 2, 0, 2, -8.0 / 63.0],
        [0, 0, 1, 1, 1, 93.0 / 70.0],
        [0, 0, 1, 1, 3, 6.0 / 35.0],
        [0, 0, 0, 0, 4, -8.0 / 245.0],
        [1, -1, 0, 0, 1, -3.0 / 10.0],
        [1, -1, 2, 0, 1, -1.0 / 3.0],
        [1, -1, 1, 1, 0, 0.5],
        [1, -1, 1, 1, 2, 1.0],
        [1, -1, 0, 2, 1, -1.0 / 3.0],
        [1, -1, 0, 0, 3, -1.0 / 5.0],
    ],
    dtype=float,
)
_L_MAT_DEE = np.array(
    [
        [0, 0, 0, 0, 0, -43.0 / 540.0],
        [0, 0, 2, 0, 0, -167.0 / 756.0],
        [0, 0, 4, 0, 0, -19.0 / 105.0],
        [0, 0, 0, 0, 2, 1.0 / 18.0],
        [0, 0, 2, 0, 2, -7.0 / 18.0],
        [0, 0, 1, 1, 1, 11.0 / 20.0],
        [0, 0, 3, 1, 1, 19.0 / 20.0],
        [0, 0, 2, 2, 0, -19.0 / 54.0],
    ],
    dtype=float,
)
_L_MAT_0B0B = np.array(
    [
        [0, 0, 0, 0, 0, 2.0 / 45.0],
        [0, 0, 2, 0, 0, -44.0 / 63.0],
        [0, 0, 2, 2, 0, -8.0 / 9.0],
        [0, 0, 0, 4, 0, -16.0 / 35.0],
        [0, 0, 1, 1, 1, 2.0],
    ],
    dtype=float,
)
_L_MAT_B = np.array(
    [
        [0, 0, 0, 0, 0, -41.0 / 405.0],
        [0, 0, 2, 0, 0, -298.0 / 567.0],
        [0, 0, 4, 0, 0, -32.0 / 315.0],
        [0, 0, 2, 2, 0, -40.0 / 81.0],
        [0, 0, 1, 1, 1, 59.0 / 45.0],
        [0, 0, 3, 1, 1, 16.0 / 15.0],
        [0, 0, 0, 0, 2, -2.0 / 9.0],
        [0, 0, 2, 0, 2, -20.0 / 27.0],
        [0, 0, 2, 2, 2, -16.0 / 27.0],
        [0, 0, 1, 1, 3, 2.0 / 5.0],
    ],
    dtype=float,
)
_L_MAT_DBB = np.array(
    [
        [0, 0, 0, 0, 0, 13.0 / 135.0],
        [0, 0, 2, 0, 0, 86.0 / 189.0],
        [0, 0, 4, 0, 0, 16.0 / 105.0],
        [0, 0, 0, 0, 2, 2.0 / 9.0],
        [0, 0, 2, 0, 2, 4.0 / 9.0],
        [0, 0, 1, 1, 1, -13.0 / 15.0],
        [0, 0, 3, 1, 1, -4.0 / 5.0],
        [0, 0, 2, 2, 0, 8.0 / 27.0],
    ],
    dtype=float,
)

# (kernel_name, l_mat, overall_prefactor)
_TENSOR_KERNELS = (
    ("A_0_0E", _L_MAT_DELTAE1, 2.0),
    ("A_0E_0E", _L_MAT_0E0E, 1.0),
    ("A_E2_E2", _L_MAT_E, 2.0),
    ("A_0_E2", _L_MAT_IAA, 2.0),
    ("D_0E_E2", _L_MAT_DEE, 2.0),
    ("A_0B_0B", _L_MAT_0B0B, 1.0),
    ("A_B2_B2", _L_MAT_B, 2.0),
    ("D_0B_B2", _L_MAT_DBB, 2.0),
)


def _three_j_m0(j1: int, j2: int, j3: int) -> float:
    """Wigner 3j symbol ``(j1 j2 j3; 0 0 0)`` for non-negative integers."""
    s = j1 + j2 + j3
    if s % 2 != 0 or j1 + j2 < j3 or j1 + j3 < j2 or j2 + j3 < j1:
        return 0.0
    g = s // 2
    f = math.factorial
    pref = (-1) ** g * math.sqrt(
        f(s - 2 * j1) * f(s - 2 * j2) * f(s - 2 * j3) / f(s + 1)
    )
    return pref * f(g) / (f(g - j1) * f(g - j2) * f(g - j3))


def _delta_tri(a: int, b: int, c: int) -> float:
    if a + b < c or a + c < b or b + c < a:
        return 0.0
    f = math.factorial
    return math.sqrt(f(a + b - c) * f(a + c - b) * f(b + c - a) / f(a + b + c + 1))


def _six_j(j1: int, j2: int, j3: int, j4: int, j5: int, j6: int) -> float:
    """Wigner 6j symbol ``{j1 j2 j3; j4 j5 j6}`` for non-negative integers (Racah)."""
    d1 = _delta_tri(j1, j2, j3)
    d2 = _delta_tri(j1, j5, j6)
    d3 = _delta_tri(j4, j2, j6)
    d4 = _delta_tri(j4, j5, j3)
    tri = d1 * d2 * d3 * d4
    if tri == 0.0:
        return 0.0
    t_min = max(j1 + j2 + j3, j1 + j5 + j6, j4 + j2 + j6, j4 + j5 + j3)
    t_max = min(j1 + j2 + j4 + j5, j2 + j3 + j5 + j6, j3 + j1 + j6 + j4)
    f = math.factorial
    total = 0.0
    for t in range(t_min, t_max + 1):
        denom = (
            f(t - j1 - j2 - j3)
            * f(t - j1 - j5 - j6)
            * f(t - j4 - j2 - j6)
            * f(t - j4 - j5 - j3)
            * f(j1 + j2 + j4 + j5 - t)
            * f(j2 + j3 + j5 + j6 - t)
            * f(j3 + j1 + j6 + j4 - t)
        )
        total += ((-1) ** t) * f(t + 1) / denom
    return tri * total


def _coeff_b(l1: int, l2: int, ell: int, j1: int, j2: int, jk: int) -> float:
    if (j1 + l2 + ell) % 2 or (l1 + j2 + ell) % 2 or (l1 + l2 + jk) % 2:
        return 0.0
    pf = (
        ((-1) ** (ell + (j1 + j2 + jk) // 2))
        * (2 * j1 + 1)
        * (2 * j2 + 1)
        * (2 * jk + 1)
        / (np.pi**3)
    )
    return (
        pf
        * _three_j_m0(j1, l2, ell)
        * _three_j_m0(l1, j2, ell)
        * _three_j_m0(l1, l2, jk)
        * _three_j_m0(j1, j2, jk)
        * _six_j(j1, j2, jk, l1, l2, ell)
    )


def _expand_j_terms():
    """Expand all eight E- and B-mode tensor kernel tables and deduplicate ``(a, b, J1, J2, J)``."""
    term_map: dict[tuple[int, int, int, int, int], int] = {}
    terms: list[tuple[int, int, int, int, int]] = []
    weights_raw: list[dict[int, float]] = []

    for _, l_mat, scale in _TENSOR_KERNELS:
        w: dict[int, float] = {}
        for row in l_mat:
            alpha, beta = int(row[0]), int(row[1])
            l1, l2, ell = int(row[2]), int(row[3]), int(row[4])
            a_coef = float(row[5])
            for j1 in range(abs(l2 - ell), l2 + ell + 1):
                for j2 in range(abs(l1 - ell), l1 + ell + 1):
                    for jk in range(abs(l1 - l2), l1 + l2 + 1):
                        b_coef = _coeff_b(l1, l2, ell, j1, j2, jk)
                        if b_coef == 0.0:
                            continue
                        key = (alpha, beta, j1, j2, jk)
                        if key not in term_map:
                            term_map[key] = len(terms)
                            terms.append(key)
                        idx = term_map[key]
                        w[idx] = w.get(idx, 0.0) + scale * a_coef * b_coef * (
                            np.pi**1.5 / 8.0
                        )
        weights_raw.append(w)

    comb = np.zeros((len(_TENSOR_KERNELS), len(terms)), dtype=float)
    for k_idx, w in enumerate(weights_raw):
        for t_idx, val in w.items():
            comb[k_idx, t_idx] = val
    return terms, comb


def _toeplitz_deltae2(n: int, dl: float) -> np.ndarray:
    """Discrete Toeplitz convolution matrix for ``fastpt.IA_ta.P_IA_deltaE2``."""
    s = np.arange(-n + 1, n, dtype=float) * dl
    cut = 3.0

    def _z1(r):
        return (
            30.0
            + 146.0 * r**2
            - 110.0 * r**4
            + 30.0 * r**6
            + np.log(np.abs(r - 1.0) / (r + 1.0))
            * (15.0 / r - 60.0 * r + 90.0 * r**3 - 60.0 * r**5 + 15.0 * r**7)
        )

    def _z1_hi(r):
        return (
            256.0 * r**2
            - 256.0 * r**4
            + 768.0 * r**6 / 7.0
            - 256.0 * r**8 / 21.0
            - 256.0 * r**10 / 231.0
            - 256.0 * r**12 / 1001.0
            - 256.0 * r**14 / 3003.0
        )

    def _z1_lo(r):
        return (
            768.0 / 7.0
            - 256.0 / (7293.0 * r**10)
            - 256.0 / (3003.0 * r**8)
            - 256.0 / (1001.0 * r**6)
            - 256.0 / (231.0 * r**4)
            - 256.0 / (21.0 * r**2)
        )

    f = np.empty_like(s)
    m_lo = s < -cut
    m_mlo = (s >= -cut) & (s < 0.0)
    m_mhi = (s <= cut) & (s > 0.0)
    m_hi = s > cut
    f[m_lo] = _z1_lo(np.exp(-s[m_lo])) * np.exp(-s[m_lo])
    f[m_mlo] = _z1(np.exp(-s[m_mlo])) * np.exp(-s[m_mlo])
    f[s == 0.0] = 96.0
    f[m_mhi] = _z1(np.exp(-s[m_mhi])) * np.exp(-s[m_mhi])
    f[m_hi] = _z1_hi(np.exp(-s[m_hi])) * np.exp(-s[m_hi])
    f = f * dl
    rows = np.arange(n)[:, None]
    cols = np.arange(n)[None, :]
    return f[(n - 1) + rows - cols]


def _toeplitz_ia_b(n: int, dl: float) -> np.ndarray:
    """Discrete Toeplitz convolution matrix for ``fastpt.IA_ABD.P_IA_B``."""
    s = np.arange(-n + 1, n, dtype=float) * dl
    cut = 3.0

    def _z1(r):
        return (
            (
                2.0
                * r
                * (225.0 - 600.0 * r**2 + 1198.0 * r**4 - 600.0 * r**6 + 225.0 * r**8)
                + 225.0
                * (r**2 - 1.0) ** 4
                * (r**2 + 1.0)
                * np.log(np.abs(r - 1.0) / (r + 1.0))
            )
            / (20160.0 * r**3)
            - 29.0 / 315.0 * r**2
        ) / 2.0

    def _z1_hi(r):
        return (
            -16.0 * r**4 / 147.0
            + 32.0 * r**6 / 441.0
            - 16.0 * r**8 / 1617.0
            - 64.0 * r**10 / 63063.0
            - 16.0 * r**12 / 63063.0
            - 32.0 * r**14 / 357357.0
            - 16.0 * r**16 / 415701.0
        ) / 2.0

    def _z1_lo(r):
        return (
            -16.0 / 147.0
            - 16.0 / (415701.0 * r**12)
            - 32.0 / (357357.0 * r**10)
            - 16.0 / (63063.0 * r**8)
            - 64.0 / (63063.0 * r**6)
            - 16.0 / (1617.0 * r**4)
            + 32.0 / (441.0 * r**2)
        ) / 2.0

    f = np.empty_like(s)
    m_lo = s < -cut
    m_mlo = (s >= -cut) & (s < 0.0)
    m_mhi = (s <= cut) & (s > 0.0)
    m_hi = s > cut
    f[m_lo] = _z1_lo(np.exp(-s[m_lo])) * np.exp(-s[m_lo])
    f[m_mlo] = _z1(np.exp(-s[m_mlo])) * np.exp(-s[m_mlo])
    f[s == 0.0] = -1.0 / 42.0
    f[m_mhi] = _z1(np.exp(-s[m_mhi])) * np.exp(-s[m_mhi])
    f[m_hi] = _z1_hi(np.exp(-s[m_hi])) * np.exp(-s[m_hi])
    f = f * dl
    rows = np.arange(n)[:, None]
    cols = np.arange(n)[None, :]
    return f[(n - 1) + rows - cols]


class TATTEngine:
    """Pure-JAX one-loop TATT E- and B-mode kernel engine on a fixed log-spaced k-grid.

    Matches ``fastpt.FASTPT.IA_ta``, ``IA_tt``, and ``IA_mix`` (with power-law
    edge extrapolation, zero-padding, and Fourier ``C_window`` filtering) to
    machine precision while remaining fully ``jax.jit`` / ``jax.vmap`` /
    ``jax.grad`` compatible.
    """

    def __init__(
        self,
        k_in: np.ndarray,
        *,
        low_extrap: float = -5.0,
        high_extrap: float = 3.0,
        c_window: float = 0.75,
        n_pad: int | None = None,
        include_bmodes: bool = True,
    ):
        k_in = np.asarray(k_in, dtype=float)
        if k_in.ndim != 1 or k_in.size < 4:
            raise ValueError("k_in must be a 1-D array with at least 4 points")
        if np.any(k_in <= 0.0) or not np.all(np.diff(k_in) > 0.0):
            raise ValueError("k_in must be strictly positive and increasing")
        dl = float((np.log(k_in[-1]) - np.log(k_in[0])) / (k_in.size - 1))
        if not np.allclose(np.diff(np.log(k_in)), dl, rtol=1e-4, atol=1e-7):
            raise ValueError("k_in must be evenly spaced in log k")
        self.k_in = k_in
        self.dl = dl

        n_low = max(int((np.log(k_in[0]) - np.log(10.0**low_extrap)) / dl), 0)
        if n_low % 2 != 0:
            n_low += 1
        self.k_low = (
            np.exp(np.log(k_in[0]) - (np.arange(n_low) + 1) * dl)[::-1]
            if n_low > 0
            else np.empty(0, dtype=float)
        )

        n_high = max(int((np.log(10.0**high_extrap) - np.log(k_in[-1])) / dl), 0)
        if n_high % 2 != 0:
            n_high += 1
        self.k_high = (
            np.exp(np.log(k_in[-1]) + (np.arange(n_high) + 1) * dl)
            if n_high > 0
            else np.empty(0, dtype=float)
        )

        k_ext = np.concatenate([self.k_low, k_in, self.k_high])
        if k_ext.size % 2 != 0:
            raise ValueError(
                "extended k grid must have even length (pass an even-length k_in)"
            )
        self.k_ext = k_ext
        self._ext_slice = slice(n_low, n_low + k_in.size)
        self._n_pad = int(k_in.size if n_pad is None else n_pad)

        k_left = np.exp(np.log(k_ext[0]) - np.arange(1, self._n_pad + 1) * dl)[::-1]
        k_right = np.exp(np.log(k_ext[-1]) + np.arange(1, self._n_pad + 1) * dl)
        self.k_pad = np.concatenate([k_left, k_ext, k_right])
        self._pad_slice = slice(self._n_pad, self._n_pad + k_ext.size)
        self._n_total = int(self.k_pad.size)

        omega = 2.0 * np.pi / (float(self._n_total) * dl)
        m = np.arange(-self._n_total // 2, self._n_total // 2 + 1)
        eta_m = omega * m
        n_l = 2 * m.size - 1
        ell = np.arange(-n_l // 2 + 1, n_l // 2 + 1)
        tau_l = omega * ell

        self._l_pos = np.flatnonzero(ell >= 0)[:-1]
        self._l_neg = np.flatnonzero(ell < 0)
        self._c_win = (
            _c_window(m, int(c_window * self._n_total // 2))
            if c_window is not None
            else np.ones(m.size, dtype=float)
        )

        terms, comb = _expand_j_terms()
        self.include_bmodes = bool(include_bmodes)
        comb_active = comb if self.include_bmodes else comb[:5]
        # Unique nu values: nu = -2 - alpha for alpha in {-1, 0, 1} -> {-1, -2, -3}
        unique_nu = sorted({-2 - t[0] for t in terms} | {-2 - t[1] for t in terms})
        nu_to_idx = {nu: i for i, nu in enumerate(unique_nu)}
        self._k_ext_pow = np.stack([k_ext ** (-float(nu)) for nu in unique_nu])

        # Deduplicate unique (nu_idx, J) forward-FFT inputs and unique unordered
        # (pa, pb) convolution products.
        q_m = -0.5 + 1j * eta_m
        q_l = -0.5 - 1j * tau_l
        pair_map: dict[tuple[int, int], int] = {}
        pair_nu: list[int] = []
        pair_j: list[int] = []
        ab_map: dict[tuple[int, int], int] = {}
        ab_a: list[int] = []
        ab_b: list[int] = []
        term_ab: list[int] = []
        for t in terms:
            p1 = (nu_to_idx[-2 - t[0]], t[2])
            p2 = (nu_to_idx[-2 - t[1]], t[3])
            for p in (p1, p2):
                if p not in pair_map:
                    pair_map[p] = len(pair_nu)
                    pair_nu.append(p[0])
                    pair_j.append(p[1])
            i1, i2 = pair_map[p1], pair_map[p2]
            ab_key = (i1, i2) if i1 <= i2 else (i2, i1)
            if ab_key not in ab_map:
                ab_map[ab_key] = len(ab_a)
                ab_a.append(ab_key[0])
                ab_b.append(ab_key[1])
            term_ab.append(ab_map[ab_key])

        self._pair_nu_idx = np.array(pair_nu, dtype=int)
        self._pair_g = np.stack([_g_m_vals(j + 0.5, q_m) for j in pair_j])
        self._ab_a_idx = np.array(ab_a, dtype=int)
        self._ab_b_idx = np.array(ab_b, dtype=int)

        # Fuse comb @ h_l across terms sharing each unique (pa, pb) on the
        # Hermitian-symmetric non-negative frequency half (ell = 0..n_total-1
        # plus Nyquist ell = -n_total) so final synthesis uses real irfft on
        # the active rows (5 for E-only, 8 for E+B).
        self._n_ord = int(self._l_pos.size + self._l_neg.size)
        self._half_idx = np.concatenate([self._l_pos, self._l_neg[:1]])
        h_l_half = np.stack([_g_m_vals(t[4] + 0.5, q_l[self._half_idx]) for t in terms])
        n_out = comb_active.shape[0]
        n_ab = len(ab_a)
        comb_h_half = np.zeros((n_out, n_ab, self._half_idx.size), dtype=complex)
        for t_idx, ab_idx in enumerate(term_ab):
            comb_h_half[:, ab_idx, :] += (
                comb_active[:, t_idx][:, None] * h_l_half[t_idx][None, :]
            )
        self._comb_h_half = comb_h_half
        self._inv_k_in = 1.0 / k_in
        self._conv_len = n_l
        self._conv_fft_len = _next_fast_len(n_l)

        # Exact Toeplitz matrices for C_0_0E (2 * P_IA_deltaE2) and B_0_E2 (4 * P_IA_B)
        self._mat_c00e = _toeplitz_deltae2(k_in.size, dl)
        self._pref_c00e = 2.0 * (k_in**3) / (896.0 * np.pi**2)
        self._mat_b0e2 = _toeplitz_ia_b(k_in.size, dl)
        self._pref_b0e2 = 4.0 * (k_in**3) / (2.0 * np.pi**2)

    def _extrapolate(self, p_in):
        import jax.numpy as jnp

        parts = []
        if self.k_low.size:
            ns_lo = (jnp.log(p_in[1]) - jnp.log(p_in[0])) / self.dl
            p_lo = p_in[0] * (jnp.asarray(self.k_low) / self.k_in[0]) ** ns_lo
            parts.append(p_lo)
        parts.append(p_in)
        if self.k_high.size:
            ns_hi = (jnp.log(p_in[-1]) - jnp.log(p_in[-2])) / self.dl
            p_hi = p_in[-1] * (jnp.asarray(self.k_high) / self.k_in[-1]) ** ns_hi
            parts.append(p_hi)
        return jnp.concatenate(parts)

    def kernels(self, p_lin_z0) -> dict:
        """Compute the TATT one-loop kernels on :attr:`k_in` from ``P_lin(k, z=0)``.

        Requires JAX 64-bit mode (``jax_enable_x64``) to be enabled by the caller.
        Returns a dict with the seven E-mode keys ``A_0_0E``, ``C_0_0E``,
        ``A_0E_0E``, ``A_E2_E2``, ``A_0_E2``, ``B_0_E2``, ``D_0E_E2`` (plus
        B-mode keys ``A_0B_0B``, ``A_B2_B2``, ``D_0B_B2`` when
        ``self.include_bmodes`` is True), each of shape ``(len(k_in),)``.
        """
        import jax.numpy as jnp

        p_in = jnp.asarray(p_lin_z0, dtype=jnp.float64)
        p_ext = self._extrapolate(p_in)

        # Biased spectra for the 3 unique nu values: shape (n_nu, n_total)
        p_b = p_ext[None, :] * jnp.asarray(self._k_ext_pow, dtype=jnp.float64)
        if self._n_pad:
            p_b = jnp.pad(p_b, ((0, 0), (self._n_pad, self._n_pad)))

        c_pos = jnp.fft.rfft(p_b, axis=-1)
        c_neg = jnp.conj(c_pos[:, 1:])[:, ::-1]
        c_m = jnp.concatenate([c_neg, c_pos], axis=-1) / float(self._n_total)
        c_m = c_m * jnp.asarray(self._c_win)[None, :]

        # Deduplicated forward FFTs over unique (nu, J) pairs and deduplicated
        # convolution IFFTs over unique unordered products.
        u_f = jnp.fft.fft(
            c_m[self._pair_nu_idx] * jnp.asarray(self._pair_g),
            n=self._conv_fft_len,
            axis=-1,
        )
        c_l_ab = jnp.fft.ifft(u_f[self._ab_a_idx] * u_f[self._ab_b_idx], axis=-1)[
            :, self._half_idx
        ]
        c_half = jnp.einsum("kal,al->kl", jnp.asarray(self._comb_h_half), c_l_ab)
        a_k = jnp.fft.irfft(c_half, n=self._n_ord, axis=-1) * float(self._n_ord)
        stacked = (
            a_k[:, ::2][:, self._pad_slice][:, self._ext_slice]
            * jnp.asarray(self._inv_k_in, dtype=jnp.float64)[None, :]
        )

        c_00e = (
            jnp.asarray(self._pref_c00e, dtype=jnp.float64)
            * p_in
            * (jnp.asarray(self._mat_c00e, dtype=jnp.float64) @ p_in)
        )
        b_0e2 = (
            jnp.asarray(self._pref_b0e2, dtype=jnp.float64)
            * p_in
            * (jnp.asarray(self._mat_b0e2, dtype=jnp.float64) @ p_in)
        )

        out = {
            "A_0_0E": stacked[0],
            "C_0_0E": c_00e,
            "A_0E_0E": stacked[1],
            "A_E2_E2": stacked[2],
            "A_0_E2": stacked[3],
            "B_0_E2": b_0e2,
            "D_0E_E2": stacked[4],
        }
        if self.include_bmodes:
            out.update(
                {
                    "A_0B_0B": stacked[5],
                    "A_B2_B2": stacked[6],
                    "D_0B_B2": stacked[7],
                }
            )
        return out
