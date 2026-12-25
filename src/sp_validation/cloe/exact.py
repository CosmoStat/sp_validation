r"""Angular power spectra without the Limber approximation, with redshift-space
distortions, in pure JAX.

In linear theory every tracer enters through one radial transform,

.. math::
    C_\ell^{AB} = \frac{2}{\pi} \int d\ln k\, k^3 P(k)\, \Delta^A_\ell(k) \Delta^B_\ell(k),
    \quad
    \Delta_\ell(k) = \int \frac{d\chi}{\chi} \left[ q_0(\chi) j_\ell(k\chi)
    - q_r(\chi) j_\ell''(k\chi) + s_\ell q_2(\chi) \frac{j_\ell(k\chi)}{(k\chi)^2} \right]

with :math:`P` the linear spectrum at z = 0 and :math:`q = \chi W D` for a window
:math:`W(\chi)` and the growth :math:`D`. :math:`q_0` is galaxy density, :math:`q_r`
(which also carries the growth rate) redshift-space distortions, and :math:`q_2`
magnification (:math:`s_\ell = \ell(\ell+1)`) or shear and alignments
(:math:`s_\ell = \sqrt{(\ell+2)!/(\ell-2)!}`). The integrals over :math:`\chi` are
FFTLog convolutions (Fang et al. 2020, arXiv:1911.11947): the three terms share one
inverse FFT per tracer and multipole, and their Gamma functions depend on no
parameter, so they are tabulated once.

Nonlinear power is added in Limber, C = C_exact(P_lin) + C_Limber(P_nl - P_lin).
"""

from __future__ import annotations

import numpy as np
from scipy.special import loggamma

#: Samples in ln(chi), their spacing, and the zero padding above the top redshift.
#: Against direct integrals over 4100 deg2 and ell <= 200, these cost the LSx lens bins a
#: delta chi2 of 2e-5, and Limber for the nonlinear part 8e-4. They don't resolve sharp
#: edges in redshift: two neighboring top hats 0.025 to 0.1 wide cost 0.1 to 36.
#: Half the spacing (2048, 0.004, 512) brings that to 0.14 or less.
N_CHI = 1024
DLN_CHI = 0.008
N_PAD = 256
#: Power-law bias of the FFTLog; between 1 and 2 every kernel converges at ell >= 2.
BIAS = 1.3


def _bessel_moment(ell, z):
    r""":math:`\int_0^\infty dx\, x^{z-1} j_\ell(x)`."""
    return np.exp(
        (z - 2.0) * np.log(2.0)
        + 0.5 * np.log(np.pi)
        + loggamma(0.5 * (ell + z))
        - loggamma(0.5 * (3.0 + ell - z))
    )


def exact_ells(ell_max: int) -> np.ndarray:
    """Multipoles computed exactly: every one to 20, then log-spaced to ``ell_max``."""
    if ell_max <= 20:
        return np.arange(2, ell_max + 1)
    n = max(int(np.ceil(14 * np.log10(ell_max / 20))), 2)
    tail = np.round(np.geomspace(20, ell_max, n + 1)).astype(int)
    return np.unique(np.r_[np.arange(2, 21), tail])


class ExactProjection:
    """FFTLog transforms of windows sampled on the uniform redshift grid ``z``.

    ``z_top`` is the highest redshift at which any window is nonzero.
    """

    def __init__(self, z: np.ndarray, z_top: float, ell_max: int = 200):
        self.z = np.asarray(z, float)
        self.i_top = min(int(np.searchsorted(self.z, z_top)), len(self.z) - 1)
        self.ells = exact_ells(int(ell_max))
        ell = self.ells[:, None].astype(float)
        eta = 2.0 * np.pi * np.fft.rfftfreq(N_CHI, DLN_CHI)[None, :]
        zeta = BIAS + 1j * eta
        # k = (ell + 1) / chi, reversed: the phases put k_n opposite chi_{N-1-n}.
        phase = np.exp(-1j * eta * (np.log(ell + 1.0) - (N_CHI - 1) * DLN_CHI))
        moment2 = _bessel_moment(ell, zeta - 2.0) * phase
        self.w_density = np.conj(_bessel_moment(ell, zeta) * phase)
        self.w_rsd = np.conj(-(zeta - 1.0) * (zeta - 2.0) * moment2)
        self.w_potential = np.conj(moment2)
        self.offset = (np.arange(N_CHI) - (N_CHI - 1 - N_PAD)) * DLN_CHI
        self.tilt = np.exp(-BIAS * self.offset)
        self.s_mag = self.ells * (self.ells + 1.0)
        self.s_shear = np.sqrt(
            (self.ells + 2.0) * (self.ells + 1.0) * self.ells * (self.ells - 1.0)
        )

    def prepare_chi(self, chi):
        """Precompute the four-point ``z(chi)`` stencil and tilt weights on the log grid,
        shared across all windows and terms of one cosmology."""
        import jax.numpy as jnp

        x = chi[self.i_top] * jnp.exp(self.offset)
        step = self.z[1] - self.z[0]
        u = (jnp.interp(x, chi, self.z) - self.z[0]) / step
        i = jnp.clip(jnp.floor(u).astype(int), 1, len(self.z) - 3)
        t = u - i
        inside = (x >= chi[0]) & (x <= chi[self.i_top])
        scale = jnp.where(inside, x * self.tilt, 0.0)
        w_m1 = (-t * (t - 1) * (t - 2) / 6) * scale
        w_0 = ((t + 1) * (t - 1) * (t - 2) / 2) * scale
        w_1 = (-(t + 1) * t * (t - 2) / 2) * scale
        w_2 = ((t + 1) * t * (t - 1) / 6) * scale
        return i, w_m1, w_0, w_1, w_2

    def _coefficients(self, windows, chi, *, chi_weights=None):
        """FFT of the biased ``chi W`` of ``windows`` (..., n_z), on the log grid."""
        import jax.numpy as jnp

        i, w_m1, w_0, w_1, w_2 = (
            self.prepare_chi(chi) if chi_weights is None else chi_weights
        )
        weighted = (
            w_m1 * windows[..., i - 1]
            + w_0 * windows[..., i]
            + w_1 * windows[..., i + 1]
            + w_2 * windows[..., i + 2]
        )
        return jnp.fft.rfft(weighted, axis=-1)

    def transfer(
        self,
        chi,
        density=None,
        rsd=None,
        potential=None,
        spin2=False,
        *,
        chi_weights=None,
    ):
        """``Delta_ell(k)``, shape ``(n_ell, n, N_CHI)``, at ``k = wavenumbers(chi)``.

        Each window is ``(n, n_z)`` with the growth factor included; ``rsd`` is the
        unbiased density window times f, and ``potential`` a magnification window or,
        with ``spin2``, a shear or alignment window.
        """
        import jax.numpy as jnp

        if chi_weights is None:
            chi_weights = self.prepare_chi(chi)
        win_list, ker_list = [], []
        for windows, kernel, scale in (
            (density, self.w_density, None),
            (rsd, self.w_rsd, None),
            (potential, self.w_potential, self.s_shear if spin2 else self.s_mag),
        ):
            if windows is None:
                continue
            win_list.append(windows)
            ker_list.append(kernel if scale is None else kernel * scale[:, None])
        coeffs = jnp.conj(
            self._coefficients(
                jnp.stack(win_list, axis=0), chi, chi_weights=chi_weights
            )
        )
        kernels = jnp.asarray(np.stack(ker_list, axis=0))
        out = jnp.einsum("tnk,tlk->lnk", coeffs, kernels)
        delta = jnp.fft.irfft(out, n=N_CHI, axis=-1)
        # (k chi_top)^-BIAS, with k chi_top = (ell + 1) chi_top / chi.
        lead = (self.ells[:, None] + 1.0) * np.exp(self.offset_k)[None, :]
        return delta * (lead**-BIAS)[:, None, :]

    @property
    def offset_k(self):
        """ln(k chi_top / (ell + 1)) of the output samples."""
        return -self.offset[::-1]

    def wavenumbers(self, chi):
        """k [1/Mpc], shape ``(n_ell, N_CHI)``."""
        import jax.numpy as jnp

        return (self.ells[:, None] + 1.0) * jnp.exp(self.offset_k) / chi[self.i_top]

    @staticmethod
    def spectra(delta_a, delta_b, k, p):
        """``C_ell`` for every pair of tracers, shape ``(n_ell, n_a, n_b)``."""
        import jax.numpy as jnp

        weight = 2.0 / np.pi * DLN_CHI * k**3 * p
        return jnp.einsum("lak,lbk,lk->lab", delta_a, delta_b, weight)
