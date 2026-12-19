"""Pure-JAX one-loop nonlinear galaxy bias & photometric EFTofLSS module.

Implements FAST-PT's `one_loop_dd_bias_b3nl` (McDonald & Roy 2009, arXiv:0902.0991)
exact FFTLog convolutions in pure JAX (`jax.jit`, `jax.grad`, `jax.vmap` compatible)
using cosmology-independent precomputed tables (`fastpt_nlbias_tables.npz`), plus:
  - `JaxNonlinearBiasLoopComputer`: drop-in JAX replacement for `cloelib`'s
    `PBJNonlinearBiasLoopComputer` (`NonlinearBiasLoopComputer` protocol).
  - `eft_galaxy_power_spectra`: full Eulerian 1-loop EFTofLSS `P_gg(k, z)` and
    `P_gdelta(k, z)` with `(b1, b2, bs2, b3nl, bk2, P_shot)` and optional
    local-Lagrangian coevolution relations.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import jax.numpy as jnp
import numpy as np

_ONE_LOOP_COEF = jnp.array(
    [
        2.0 * 1219.0 / 1470.0,
        2.0 * 671.0 / 1029.0,
        2.0 * 32.0 / 1715.0,
        2.0 * 1.0 / 3.0,
        2.0 * 62.0 / 35.0,
        2.0 * 8.0 / 35.0,
        1.0 / 3.0,
    ]
)


class JaxOneLoopBias:
    """Pure-JAX port of FAST-PT `one_loop_dd_bias_b3nl` (nu = -2, scalar J_k)."""

    def __init__(self, tables: Mapping[str, np.ndarray] | str | Path):
        t = dict(np.load(tables)) if isinstance(tables, (str, Path)) else tables
        self.k = np.asarray(t["k"], dtype=np.float64)
        self.k_old = np.asarray(t["k_old"], dtype=np.float64)
        self.k_final = np.asarray(t["k_final"], dtype=np.float64)
        self.N = int(t["N"])
        self.n_pad = int(t["n_pad"])
        self.id_pad = np.asarray(t["id_pad"])
        self.id_extrap = np.asarray(t["id_extrap"])
        self.dL = float(t["dL"])
        self.W = jnp.asarray(t["W"])
        self.m = np.asarray(t["m"])
        self.l = np.asarray(t["l"])

        n_low = int(np.sum(self.k_old < self.k[0] * (1.0 - 1e-12)))
        self.k_low = jnp.asarray(self.k_old[:n_low])
        self.k_high = jnp.asarray(self.k_old[n_low + len(self.k) :])
        self.k_old_j = jnp.asarray(self.k_old)
        self.k_final_j = jnp.asarray(self.k_final)
        self.k_j = jnp.asarray(self.k)

        self.pf = jnp.asarray(t["pf"])
        self.p = jnp.asarray(t["p"])
        self.g_m = jnp.asarray(t["g_m"])
        self.g_n = jnp.asarray(t["g_n"])
        two_part_l = jnp.asarray(t["two_part_l"])
        if two_part_l.ndim == 1:
            two_part_l = two_part_l[:, None]
        self.h_l = jnp.asarray(t["h_l"]) * two_part_l

        # Precompute k-dependent bias and output factors (nu = -2)
        self.k_bias = self.k_old_j**2  # k_old ** (-nu) for nu = -2
        self.k_unbias = self.k_final_j ** (-2.0)  # k_final ** nu
        self.k_out = self.pf[:, None] * (
            self.k_final_j[None, :] ** (-self.p[:, None] - 2.0)
        )

        self.reorder = np.r_[np.where(self.l >= 0)[0][:-1], np.where(self.l < 0)[0]]
        self.m_pos = np.where(self.m >= 0)[0]
        self.L_conv = 2 * self.g_m.shape[1] - 1

        # Linear convolution kernels for P_13_reg and Y1_reg_NL via FFT
        n_old = len(self.k_old)
        self.n_old = n_old
        self.L_lin = 1 << (2 * n_old - 1).bit_length()
        self.F_p13 = jnp.fft.rfft(jnp.asarray(t["f_p13"]), n=self.L_lin)
        self.F_y1 = jnp.fft.rfft(jnp.asarray(t["f_y1"]), n=self.L_lin)
        self.k3_over_4pi2 = (self.k_old_j**3) / (4.0 * math.pi**2)

    def _extend(self, P: jnp.ndarray) -> jnp.ndarray:
        """FAST-PT power-law extrapolation at both ends of k."""
        lo = (jnp.log(P[1]) - jnp.log(P[0])) / self.dL
        hi = (jnp.log(P[-1]) - jnp.log(P[-2])) / self.dL
        P_low = P[0] * (self.k_low / self.k_j[0]) ** lo
        P_high = P[-1] * (self.k_high / self.k_j[-1]) ** hi
        return jnp.concatenate([P_low, P, P_high])

    def _convolve_lin(self, Ps: jnp.ndarray, F_ker: jnp.ndarray) -> jnp.ndarray:
        """Exact equivalent of scipy.signal.fftconvolve(Ps, f)[N-1:2N-1] * dL."""
        conv = jnp.fft.irfft(jnp.fft.rfft(Ps, n=self.L_lin) * F_ker, n=self.L_lin)
        return conv[self.n_old - 1 : 2 * self.n_old - 1] * self.dL

    def __call__(self, P_lin_z0: jnp.ndarray) -> dict[str, jnp.ndarray]:
        """Compute all 9 FAST-PT `one_loop_dd_bias_b3nl` outputs on `self.k` (h/Mpc units)."""
        P_ext = self._extend(P_lin_z0)
        P_b = jnp.pad(P_ext * self.k_bias, (self.n_pad, self.n_pad))

        pos = jnp.fft.rfft(P_b)
        pos = pos.at[-1].set(pos[-1] / 2.0)
        neg = jnp.conj(pos[1:])[::-1]
        c_m = jnp.concatenate([neg, pos]) / float(self.N)
        c_m = c_m * self.W

        # Batched FFTLog convolution across all 7 scalar J_k components
        a = c_m[None, :] * self.g_m
        b = c_m[None, :] * self.g_n
        C_l = (
            jnp.fft.ifft(
                jnp.fft.fft(a, self.L_conv, axis=-1)
                * jnp.fft.fft(b, self.L_conv, axis=-1),
                axis=-1,
            )
            * self.h_l
        )
        C_l = C_l[:, self.reorder]
        A_k = jnp.fft.ifft(C_l, axis=-1) * C_l.shape[-1]
        mat = jnp.real(A_k[:, ::2]) * self.k_out
        mat = mat[:, self.id_pad]

        # Roundtrip smoothed P_s
        Ps = jnp.fft.irfft(c_m[self.m_pos], n=self.N) * self.k_unbias * float(self.N)
        Ps = Ps[self.id_pad]

        P22 = jnp.sum(_ONE_LOOP_COEF[:, None] * mat, axis=0)
        P13 = (
            (1.0 / 252.0) * self.k3_over_4pi2 * Ps * self._convolve_lin(Ps, self.F_p13)
        )
        P_1loop = P22 + P13

        sig4 = jnp.trapezoid(self.k_old_j**3 * Ps**2, x=jnp.log(self.k_old_j)) / (
            2.0 * math.pi**2
        )
        Pd1d2 = 2.0 * (17.0 / 21.0 * mat[0] + mat[4] + 4.0 / 21.0 * mat[1])
        Pd2d2 = 2.0 * mat[0]
        Pd1s2 = 2.0 * (
            8.0 / 315.0 * mat[0]
            + 4.0 / 15.0 * mat[4]
            + 254.0 / 441.0 * mat[1]
            + 2.0 / 5.0 * mat[5]
            + 16.0 / 245.0 * mat[2]
        )
        Pd2s2 = 2.0 * (2.0 / 3.0 * mat[1])
        Ps2s2 = 2.0 * (4.0 / 45.0 * mat[0] + 8.0 / 63.0 * mat[1] + 8.0 / 35.0 * mat[2])
        sig3nl = self.k3_over_4pi2 * Ps * self._convolve_lin(Ps, self.F_y1)

        sl = self.id_extrap
        return {
            "P_1loop": P_1loop[sl],
            "Ps": Ps[sl],
            "Pd1d2": Pd1d2[sl],
            "Pd2d2": Pd2d2[sl],
            "Pd1s2": Pd1s2[sl],
            "Pd2s2": Pd2s2[sl],
            "Ps2s2": Ps2s2[sl],
            "sig3nl": sig3nl[sl],
            "sig4": sig4,
        }


def coevolution_bias(b1: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Local Lagrangian coevolution relations in FAST-PT sig3nl normalisation (Pandey+2020 / DES Y3)."""
    bs2 = -(4.0 / 7.0) * (b1 - 1.0)
    b3nl = b1 - 1.0
    return bs2, b3nl


def eft_galaxy_power_spectra(
    P_dd: jnp.ndarray,
    kernels: Mapping[str, jnp.ndarray],
    D_z: jnp.ndarray,
    k: jnp.ndarray,
    b1: jnp.ndarray,
    b2: jnp.ndarray,
    bs2: jnp.ndarray | None = None,
    b3nl: jnp.ndarray | None = None,
    bk2: jnp.ndarray = 0.0,
    P_shot: jnp.ndarray = 0.0,
    coevolution: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute 1-loop EFTofLSS P_gg(z, k) and P_gdelta(z, k) in McDonald & Roy + bk2 basis.

    Args:
        P_dd: nonlinear (HMCode2020) or 1-loop EFT matter power spectrum, shape (nz, nk).
        kernels: dict returned by `JaxOneLoopBias` (on the same k grid, at z=0).
        D_z: linear growth factor D(z) normalized to D(0)=1, shape (nz,).
        k: wavenumbers (same units as P_dd and kernels), shape (nk,).
        b1, b2, bs2, b3nl, bk2, P_shot: scalar or shape (nz,) bias / EFT parameters.
        coevolution: if True, set bs2 = -4/7 (b1 - 1) and b3nl = b1 - 1 (FAST-PT sig3nl normalisation).

    Returns:
        (P_gg, P_gm) each of shape (nz, nk).
    """
    if coevolution or bs2 is None or b3nl is None:
        bs2_c, b3nl_c = coevolution_bias(b1)
        bs2 = bs2_c if (coevolution or bs2 is None) else bs2
        b3nl = b3nl_c if (coevolution or b3nl is None) else b3nl

    D4 = (D_z**4)[:, None]
    sig4 = kernels["sig4"]

    Pd1d2 = D4 * kernels["Pd1d2"][None, :]
    Pd2d2 = D4 * (kernels["Pd2d2"][None, :] - 2.0 * sig4)
    Pd1s2 = D4 * kernels["Pd1s2"][None, :]
    Pd2s2 = D4 * (kernels["Pd2s2"][None, :] - (4.0 / 3.0) * sig4)
    Ps2s2 = D4 * (kernels["Ps2s2"][None, :] - (8.0 / 9.0) * sig4)
    sig3nl = D4 * kernels["sig3nl"][None, :]
    k2_Pdd = (k**2)[None, :] * P_dd

    P_gg = (
        (b1**2) * P_dd
        + (b1 * b2) * Pd1d2
        + 0.25 * (b2**2) * Pd2d2
        + (b1 * bs2) * Pd1s2
        + 0.5 * (b2 * bs2) * Pd2s2
        + 0.25 * (bs2**2) * Ps2s2
        + (b1 * b3nl) * sig3nl
        + (b1 * bk2) * k2_Pdd
        + P_shot
    )
    P_gm = (
        b1 * P_dd
        + 0.5 * b2 * Pd1d2
        + 0.5 * bs2 * Pd1s2
        + 0.5 * b3nl * sig3nl
        + 0.5 * bk2 * k2_Pdd
    )
    return P_gg, P_gm
