"""Pure-JAX one-loop Eulerian nonlinear galaxy bias (McDonald & Roy 2009 / FAST-PT).

Computes the seven cosmology-dependent one-loop bias kernels
(``Pd1d2``, ``Pd2d2``, ``Pd1s2``, ``Pd2s2``, ``Ps2s2``, ``sig3nl``, ``sig4``)
from a linear matter power spectrum ``P_lin(k, z=0)`` on a fixed log-spaced
wavenumber grid using McEwen et al. (2016) FFTLog convolution.

All grid-dependent Gamma-function weights and window arrays are precomputed once
at construction time in NumPy/SciPy; :meth:`NonlinearBiasEngine.kernels` runs
purely in JAX and traces cleanly under ``jax.jit``, ``jax.vmap``, and ``jax.grad``.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gamma as scipy_gamma

#: Five scalar FAST-PT ``[alpha, beta, l_Bessel]`` rows needed for bias kernels.
_BIAS_PMAT = np.array(
    [
        [0, 0, 0],  # mat[0]
        [0, 0, 2],  # mat[1]
        [0, 0, 4],  # mat[2]
        [1, -1, 1],  # mat[3] (FAST-PT row 4)
        [1, -1, 3],  # mat[4] (FAST-PT row 5)
    ],
    dtype=float,
)
_NU = -2.0


def _g_m_vals(mu: float, q: np.ndarray) -> np.ndarray:
    imag_q = np.imag(q)
    out = np.zeros(q.size, dtype=complex)
    cut = 200.0
    pole = q == (mu + 1.0 + 0.0j)
    asym = np.abs(imag_q) > cut
    good = (~asym) & (~pole)

    q_good = q[good]
    out[good] = scipy_gamma(0.5 * (mu + 1.0 + q_good)) / scipy_gamma(
        0.5 * (mu + 1.0 - q_good)
    )
    if np.any(asym):
        qa = q[asym]
        ap = 0.5 * (mu + 1.0 + qa)
        am = 0.5 * (mu + 1.0 - qa)
        out[asym] = np.exp(
            (ap - 0.5) * np.log(ap)
            - (am - 0.5) * np.log(am)
            - qa
            + (1.0 / 12.0) * (1.0 / ap - 1.0 / am)
            + (1.0 / 360.0) * (1.0 / am**3 - 1.0 / ap**3)
        )
    return out


def _gamsn(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=complex)
    return 0.5 * np.sqrt(np.pi) * (2.0**z) * _g_m_vals(0.5, z - 0.5)


def _c_window(n: np.ndarray, n_cut: int) -> np.ndarray:
    w = np.ones(n.size, dtype=float)
    if n_cut <= 1:
        return w
    n_right = n[-1] - n_cut
    n_left = n[0] + n_cut
    mr = n > n_right
    ml = n < n_left
    tr = (n[-1] - n[mr]) / float(n[-1] - n_right - 1)
    tl = (n[ml] - n[0]) / float(n_left - n[0] - 1)
    w[mr] = tr - np.sin(2.0 * np.pi * tr) / (2.0 * np.pi)
    w[ml] = tl - np.sin(2.0 * np.pi * tl) / (2.0 * np.pi)
    return w


def _y1_kernel(n: int, dl: float) -> np.ndarray:
    """Discrete convolution kernel of FAST-PT's ``Y1_reg_NL``."""
    s = np.arange(-n + 1, n, dtype=float) * dl
    cut = 7.0

    def _z_mid(r):
        return (
            (1.0 / 126.0)
            * (
                -6.0 / r**2
                + 22.0
                + 22.0 * r**2
                - 6.0 * r**4
                + 3.0 / r**3 * (r**2 - 1.0) ** 4 * np.log((r + 1.0) / np.abs(r - 1.0))
            )
            * r
        )

    def _z_low(r):
        return (
            (1.0 / 126.0)
            * (
                256.0 / 5.0
                - 768.0 / 35.0 / r**2
                + 256.0 / 105.0 / r**4
                + 256.0 / 1155.0 / r**6
                + 256.0 / 5005.0 / r**8
            )
            * r
        )

    def _z_high(r):
        return (
            (1.0 / 126.0)
            * (
                256.0 / 5.0 * r**2
                - 768.0 / 35.0 * r**4
                + 256.0 / 105.0 * r**6
                + 256.0 / 1155.0 * r**8
            )
            * r
        )

    f = np.empty_like(s)
    m_high = s > cut
    m_low = s < -cut
    m_mid_hi = (s <= cut) & (s > 0.0)
    m_mid_lo = (s >= -cut) & (s < 0.0)
    f[m_low] = _z_low(np.exp(-s[m_low]))
    f[m_mid_lo] = _z_mid(np.exp(-s[m_mid_lo]))
    f[s == 0.0] = 32.0 / 126.0
    f[m_mid_hi] = _z_mid(np.exp(-s[m_mid_hi]))
    f[m_high] = _z_high(np.exp(-s[m_high]))
    return f * dl


def _next_fast_len(n: int) -> int:
    """Smallest power of two >= ``n`` for fast JAX 1-D FFT linear convolution."""
    return 1 << int(n - 1).bit_length()


class NonlinearBiasEngine:
    """Pure-JAX one-loop Eulerian bias kernel computer on a fixed log-spaced k-grid.

    Matches ``fastpt.FASTPT.one_loop_dd_bias_b3nl`` (with power-law edge
    extrapolation, zero-padding, and Fourier ``C_window`` filtering) to machine
    precision while remaining fully ``jax.jit`` / ``jax.vmap`` / ``jax.grad``
    compatible.
    """

    def __init__(
        self,
        k_in: np.ndarray,
        *,
        low_extrap: float = -5.0,
        high_extrap: float = 3.0,
        c_window: float = 0.75,
        n_pad: int | None = None,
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

        # Power-law extension matching fastpt.P_extend.k_extend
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

        # Padded grid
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

        self._m_nonneg = np.flatnonzero(m >= 0)
        self._l_pos = np.flatnonzero(ell >= 0)[:-1]
        self._l_neg = np.flatnonzero(ell < 0)
        self._c_win = (
            _c_window(m, int(c_window * self._n_total // 2))
            if c_window is not None
            else np.ones(m.size, dtype=float)
        )

        n_terms = _BIAS_PMAT.shape[0]
        g_m = np.zeros((n_terms, m.size), dtype=complex)
        g_n = np.zeros((n_terms, m.size), dtype=complex)
        h_mul = np.zeros((n_terms, ell.size), dtype=complex)
        scale = np.zeros((n_terms, self._n_total), dtype=float)
        log2 = np.log(2.0)

        for i in range(n_terms):
            alpha, beta, l_bes = _BIAS_PMAT[i]
            sigma = l_bes + 0.5
            q_m = 1.5 + _NU + alpha + 1j * eta_m
            q_n = 1.5 + _NU + beta + 1j * eta_m
            p_i = -5.0 - 2.0 * _NU - alpha - beta
            g_m[i] = _g_m_vals(sigma, q_m)
            g_n[i] = _g_m_vals(sigma, q_n)
            pf = (
                ((-1.0) ** l_bes)
                / (np.pi**2)
                * (2.0 ** (2.0 + 2.0 * _NU + alpha + beta))
            )
            two_part = np.exp(1j * tau_l * log2)
            h_l = _gamsn(p_i + 1.0 - 1j * tau_l)
            h_mul[i] = h_l * two_part
            scale[i] = pf * self.k_pad ** (-p_i - 2.0)

        # Deduplicate forward-FFT factors (rows 0..2 have alpha=beta=0 so g_m == g_n)
        # and keep only the Hermitian-symmetric half of h_mul for real irfft.
        self._n_ord = int(self._l_pos.size + self._l_neg.size)
        self._half_idx = np.concatenate([self._l_pos, self._l_neg[:1]])
        self._g_unique = np.vstack([g_m, g_n[3:]])  # 7 unique forward factors
        self._a_idx = np.array([0, 1, 2, 3, 4], dtype=int)
        self._b_idx = np.array([0, 1, 2, 5, 6], dtype=int)
        self._h_mul_half = h_mul[:, self._half_idx]
        self._scale = scale
        self._conv_len = n_l
        self._conv_fft_len = _next_fast_len(n_l)

        # Precompute exact Toeplitz matrix for Y1_reg_NL on k_ext -> k_in (no FFT cancellation)
        n_ext = k_ext.size
        f_y1 = _y1_kernel(n_ext, dl)
        rows = np.arange(self._ext_slice.start, self._ext_slice.stop)[:, None]
        cols = np.arange(n_ext)[None, :]
        self._y1_mat = f_y1[(n_ext - 1) + rows - cols]
        self._y1_pref = k_in**3 / (2.0 * np.pi) ** 2

        # Trapezoidal weights in ln k on k_ext for sig4
        w_trap = np.full(n_ext, dl, dtype=float)
        w_trap[0] = 0.5 * dl
        w_trap[-1] = 0.5 * dl
        self._sig4_weights = (k_ext**3) * w_trap / (2.0 * np.pi**2)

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
        """Compute the seven one-loop bias kernels on :attr:`k_in` from ``P_lin(k, z=0)``.

        Requires JAX 64-bit mode (``jax_enable_x64``) to be enabled by the caller.
        Returns a dict with keys ``Pd1d2``, ``Pd2d2``, ``Pd1s2``, ``Pd2s2``,
        ``Ps2s2``, ``sig3nl`` (each shape ``(len(k_in),)``) and ``sig4`` (scalar).
        """
        import jax.numpy as jnp

        p_ext = self._extrapolate(jnp.asarray(p_lin_z0, dtype=jnp.float64))
        p_b = p_ext * jnp.asarray(self.k_ext ** (-_NU))
        if self._n_pad:
            p_b = jnp.pad(p_b, (self._n_pad, self._n_pad))

        c_pos = jnp.fft.rfft(p_b)
        c_pos = c_pos.at[-1].multiply(0.5)
        c_neg = jnp.conj(c_pos[1:])[::-1]
        c_m = jnp.concatenate([c_neg, c_pos]) / float(self._n_total)
        c_m = c_m * jnp.asarray(self._c_win)

        # Batched 1-D linear convolution across the 5 scalar terms (7 unique FFTs + real irfft)
        u_f = jnp.fft.fft(
            c_m[None, :] * jnp.asarray(self._g_unique), n=self._conv_fft_len, axis=-1
        )
        c_half = jnp.fft.ifft(u_f[self._a_idx] * u_f[self._b_idx], axis=-1)[
            :, self._half_idx
        ] * jnp.asarray(self._h_mul_half)
        a_k = jnp.fft.irfft(c_half, n=self._n_ord, axis=-1) * float(self._n_ord)
        mat = a_k[:, ::2] * jnp.asarray(self._scale)
        mat = mat[:, self._pad_slice]

        c_pos_win = c_m[self._m_nonneg].at[-1].multiply(2.0)
        p_s = (
            jnp.fft.irfft(c_pos_win, n=self._n_total)
            * jnp.asarray(self.k_pad**_NU)
            * float(self._n_total)
        )
        p_s = p_s[self._pad_slice]

        # Regularised sig3nl via exact Toeplitz contraction (zero FFT cancellation)
        g_y1 = jnp.asarray(self._y1_mat, dtype=jnp.float64) @ p_s
        sl = self._ext_slice
        sig3nl = jnp.asarray(self._y1_pref, dtype=jnp.float64) * p_s[sl] * g_y1

        sig4 = jnp.dot(jnp.asarray(self._sig4_weights, dtype=jnp.float64), p_s**2)

        m0, m1, m2, m4, m5 = mat[0], mat[1], mat[2], mat[3], mat[4]
        return {
            "Pd1d2": (2.0 * (17.0 / 21.0 * m0 + m4 + 4.0 / 21.0 * m1))[sl],
            "Pd2d2": (2.0 * m0)[sl],
            "Pd1s2": (
                2.0
                * (
                    8.0 / 315.0 * m0
                    + 4.0 / 15.0 * m4
                    + 254.0 / 441.0 * m1
                    + 2.0 / 5.0 * m5
                    + 16.0 / 245.0 * m2
                )
            )[sl],
            "Pd2s2": (2.0 * (2.0 / 3.0 * m1))[sl],
            "Ps2s2": (2.0 * (4.0 / 45.0 * m0 + 8.0 / 63.0 * m1 + 8.0 / 35.0 * m2))[sl],
            "sig3nl": sig3nl,
            "sig4": sig4,
        }
