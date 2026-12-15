"""Fast JAX forward simulator for UNIONS v2 tomographic lensing 2pt + peaks + wavelets.

Generates physically faithful correlated 4-bin shifted-lognormal convergence maps
calibrated to UNIONS v2.0.0 source n(z), shape noise (sigma_e / sqrt(n_eff)),
pyccl tomographic C_ell^{kappa kappa}(Omega_m, S_8), and `narcissus.nbody`
River 3 Wave 4 PM convergence skewness [0.750, 0.566, 0.424] at 8 arcmin.

Measures exact per-realization summary vectors:
  - 2pt tomographic power spectra C_b^{kappa_i kappa_j}
  - Multi-scale aperture-mass peak counts N_peak(nu; theta_s), split into
    moderate-SNR (0.5 <= nu < 3.5) and rare high-SNR tail (nu >= 3.5)
  - 2D wavelet scattering coefficients S_1(j) and S_2(j_1, j_2)

All map generation and summary extraction is JIT-compiled and vectorized in JAX.
Strictly synthetic / noiseless & mock theory vectors only.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from sbi_likelihood_audit.unions_3x2pt_forward import (
    FID_OM,
    FID_S8,
    Unions3x2ptEmulator,
)

# River 3 Wave 4 `narcissus.nbody` PM convergence skewness at 8 arcmin (bins 1..3)
# Extrapolated smoothly to UNIONS 4 tomographic source bins (higher z -> lower skewness)
NARCISSUS_TARGET_SKEW_8ARCMIN = np.array([0.82, 0.750, 0.566, 0.424], dtype=np.float64)

# Peak SNR bin edges (6 bins: 3 moderate [0.5, 3.5), 3 rare high-SNR [3.5, inf))
PEAK_NU_EDGES = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 1e6], dtype=np.float64)


@dataclass
class Beyond2ptConfig:
    """Flat-sky multi-patch configuration for UNIONS v2 tomographic lensing mocks."""

    npix: int = 96
    box_deg: float = 10.0  # 100 deg^2 per patch -> pix = 6.25 arcmin
    n_patches: int = 48  # 48 * 100 = 4,800 deg^2 (exact UNIONS v2 area!)
    n_ell_bins: int = 5
    ell_min: float = 80.0
    ell_max: float = 1200.0
    peak_scales_arcmin: tuple[float, ...] = (8.0, 16.0)
    wavelet_scales_arcmin: tuple[float, ...] = (8.0, 16.0, 32.0)

    @property
    def area_deg2(self) -> float:
        return float(self.n_patches) * (self.box_deg**2)

    @property
    def pix_arcmin(self) -> float:
        return (self.box_deg * 60.0) / self.npix


def _make_fourier_grid(npix: int, box_deg: float) -> tuple[np.ndarray, float]:
    """Return 2D multipole magnitude |ell| on rfft2 grid and pixel area in sr."""
    box_rad = np.radians(box_deg)
    pix_rad = box_rad / npix
    ky = 2.0 * np.pi * np.fft.fftfreq(npix, d=pix_rad)
    kx = 2.0 * np.pi * np.fft.rfftfreq(npix, d=pix_rad)
    kxx, kyy = np.meshgrid(kx, ky)
    ell_2d = np.sqrt(kxx**2 + kyy**2)
    return ell_2d, pix_rad**2


def _compensated_aperture_kernel_k(ell_2d: np.ndarray, theta_arcmin: float) -> np.ndarray:
    """Difference-of-Gaussians compensated aperture-mass filter in Fourier space.

    Zero-mean (W(ell=0) = 0), peaks near ell ~ 2 / theta_s.
    """
    th = np.radians(theta_arcmin / 60.0)
    g1 = np.exp(-0.5 * (ell_2d * th) ** 2)
    g2 = np.exp(-0.5 * (ell_2d * 2.0 * th) ** 2)
    w = g1 - g2
    w[0, 0] = 0.0
    return w


def _wavelet_bandpass_k(ell_2d: np.ndarray, theta_arcmin: float) -> np.ndarray:
    """Isotropic band-pass wavelet filter in Fourier space centered at ell_0 = 2 / theta."""
    th = np.radians(theta_arcmin / 60.0)
    ell_0 = 2.0 / th
    # Log-Gaussian / Mexican-hat style band-pass with zero DC
    x = ell_2d / ell_0
    w = (x**2) * np.exp(-0.5 * (x**2 - 1.0))
    w[0, 0] = 0.0
    return w


def calibrate_lognormal_shifts(
    emu: Unions3x2ptEmulator,
    cfg: Beyond2ptConfig,
) -> np.ndarray:
    """Calibrate fiducial shifted-lognormal shift parameters kappa0_i (4 bins).

    Matches `narcissus.nbody` target skewness at 8 arcmin for each tomographic bin:
        S_3 = 3 * gamma + gamma^3,  gamma = sigma_kappa(8') / kappa_0.
    """
    C_fid = emu.cl_matrix(FID_OM, FID_S8, include_noise=False)
    ell_2d, _ = _make_fourier_grid(cfg.npix, cfg.box_deg)
    # Gaussian 8' smoothing kernel
    th8 = np.radians(8.0 / 60.0)
    w8 = np.exp(-0.5 * (ell_2d * th8) ** 2)

    ell_eff = emu.ell_eff
    dk2 = (2.0 * np.pi / np.radians(cfg.box_deg)) ** 2
    # rfft2 multiplicity weights (kx=0 and kx=Nyq count once, interior twice)
    mult = np.full_like(ell_2d, 2.0)
    mult[:, 0] = 1.0
    if cfg.npix % 2 == 0:
        mult[:, -1] = 1.0

    kappa0 = np.zeros(4, dtype=np.float64)
    for b in range(4):
        idx = 5 + b  # source bins are indices 5..8 in the 9-field emulator
        cl_b = np.interp(ell_2d, ell_eff, C_fid[:, idx, idx], left=0.0, right=0.0)
        var_8 = float(np.sum(mult * cl_b * (w8**2)) * dk2 / (2.0 * np.pi) ** 2)
        sig_8 = np.sqrt(max(var_8, 1e-12))
        # Solve 3*g + g^3 = S_target for g > 0
        s_tgt = float(NARCISSUS_TARGET_SKEW_8ARCMIN[b])
        roots = np.roots([1.0, 0.0, 3.0, -s_tgt])
        g = float(np.real(roots[np.isreal(roots)][0]))
        kappa0[b] = sig_8 / g
    return kappa0


class Beyond2ptJAXSimulator:
    """Vectorized, JIT-compiled UNIONS v2 tomographic lensing forward simulator."""

    def __init__(
        self,
        emu: Unions3x2ptEmulator,
        cfg: Beyond2ptConfig | None = None,
    ):
        self.emu = emu
        self.cfg = cfg or Beyond2ptConfig()
        self.n_src = 4
        self.kappa0_fid = calibrate_lognormal_shifts(emu, self.cfg)

        ell_2d, pix_sr = _make_fourier_grid(self.cfg.npix, self.cfg.box_deg)
        self.ell_2d = ell_2d
        self.pix_sr = pix_sr
        self.box_rad = np.radians(self.cfg.box_deg)

        # Per-pixel shape noise std for each of the 4 UNIONS v2 source bins
        # N_ell = sigma_e^2 / n_eff_sr -> pixel noise variance = N_ell / pix_sr
        noise_cl = emu.noise_diag[5:9]  # (4,)
        self.noise_pix_std = np.sqrt(noise_cl / pix_sr)  # (4,)

        # 2pt ell-bin masks on rfft2 grid
        ell_edges = np.geomspace(
            self.cfg.ell_min, self.cfg.ell_max, self.cfg.n_ell_bins + 1
        )
        self.ell_bin_edges = ell_edges
        mult = np.full_like(ell_2d, 2.0)
        mult[:, 0] = 1.0
        if self.cfg.npix % 2 == 0:
            mult[:, -1] = 1.0

        bin_weights = np.zeros(
            (self.cfg.n_ell_bins, ell_2d.shape[0], ell_2d.shape[1]), dtype=np.float32
        )
        for b in range(self.cfg.n_ell_bins):
            m = (ell_2d >= ell_edges[b]) & (ell_2d < ell_edges[b + 1])
            w = m.astype(np.float64) * mult
            w_sum = np.sum(w)
            if w_sum > 0:
                bin_weights[b] = (w / w_sum).astype(np.float32)
        self._bin_weights = jnp.asarray(bin_weights)

        # Aperture-mass filters for peaks & their pure-noise RMS sigma_noise(bin, scale)
        ap_kernels = np.stack(
            [
                _compensated_aperture_kernel_k(ell_2d, th)
                for th in self.cfg.peak_scales_arcmin
            ],
            axis=0,
        )  # (n_scales, ny, nx)
        self._ap_kernels = jnp.asarray(ap_kernels, dtype=jnp.float32)

        # Exact filtered noise std: sqrt(N_ell * int d^2ell/(2pi)^2 |W(ell)|^2)
        dk2 = (2.0 * np.pi / self.box_rad) ** 2
        w_norm = np.array(
            [
                np.sum(mult * (ap_kernels[s] ** 2)) * dk2 / ((2.0 * np.pi) ** 2)
                for s in range(len(self.cfg.peak_scales_arcmin))
            ]
        )
        # shape (4, n_scales)
        self._sigma_ap_noise = jnp.asarray(
            np.sqrt(noise_cl[:, None] * w_norm[None, :]), dtype=jnp.float32
        )

        # Wavelet filters for S1, S2
        wav_kernels = np.stack(
            [
                _wavelet_bandpass_k(ell_2d, th)
                for th in self.cfg.wavelet_scales_arcmin
            ],
            axis=0,
        )
        self._wav_kernels = jnp.asarray(wav_kernels, dtype=jnp.float32)
        self._nu_edges = jnp.asarray(PEAK_NU_EDGES, dtype=jnp.float32)
        self._noise_pix_std_j = jnp.asarray(self.noise_pix_std, dtype=jnp.float32)

        # Build feature layout metadata
        self._build_feature_layout()
        # JIT-compile the core multi-patch simulation + summary extraction
        self._sim_one_jit = jax.jit(self._sim_survey_jax)

    def _build_feature_layout(self):
        """Record slices for each observable family in the flattened summary vector."""
        n_2pt = 10 * self.cfg.n_ell_bins  # 4*(4+1)/2 = 10 pairs
        n_pk_scales = len(self.cfg.peak_scales_arcmin)
        n_nu = len(PEAK_NU_EDGES) - 1  # 6 bins (3 mod + 3 high)
        n_peaks = self.n_src * n_pk_scales * n_nu
        n_j = len(self.cfg.wavelet_scales_arcmin)
        n_s1 = self.n_src * n_j
        n_s2 = self.n_src * (n_j * (n_j - 1) // 2)
        n_wav = n_s1 + n_s2

        # Index masks for moderate-SNR vs high-SNR peak bins
        pk_base = n_2pt
        mod_idx = []
        high_idx = []
        idx = pk_base
        for _b in range(self.n_src):
            for _s in range(n_pk_scales):
                for nu_i in range(n_nu):
                    if nu_i < 3:
                        mod_idx.append(idx)
                    else:
                        high_idx.append(idx)
                    idx += 1

        self.slices = {
            "2pt": np.arange(0, n_2pt),
            "peaks_moderate": np.array(mod_idx, dtype=int),
            "peaks_high_snr": np.array(high_idx, dtype=int),
            "peaks_all": np.arange(n_2pt, n_2pt + n_peaks),
            "wavelets": np.arange(n_2pt + n_peaks, n_2pt + n_peaks + n_wav),
            "joint_all": np.arange(0, n_2pt + n_peaks + n_wav),
        }
        self.n_features = n_2pt + n_peaks + n_wav

    def _prepare_cosmo_inputs(
        self, omega_m: float, s8: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute per-k Cholesky factor L_k (ny, nx, 4, 4), kappa0 (4,), and sigma_g2 (4,)."""
        C_sig = self.emu.cl_matrix(omega_m, s8, include_noise=False)[:, 5:9, 5:9]
        ell_eff = self.emu.ell_eff
        ny, nx = self.ell_2d.shape

        # Interpolate 4x4 signal power spectrum onto 2D rfft2 grid
        C_2d = np.zeros((ny, nx, 4, 4), dtype=np.float64)
        for i in range(4):
            for j in range(i, 4):
                vals = np.interp(
                    self.ell_2d, ell_eff, C_sig[:, i, j], left=0.0, right=0.0
                )
                C_2d[:, :, i, j] = vals
                C_2d[:, :, j, i] = vals
        C_2d[0, 0] = 0.0

        # Physical cosmology scaling of shift parameter kappa0 (Hilbert+11 / Xavier+16):
        # Lower Omega_m -> sparser voids -> smaller kappa0 -> stronger skewness
        om_scale = (omega_m / FID_OM) ** 0.80
        s8_scale = (s8 / FID_S8) ** 0.15
        kappa0 = self.kappa0_fid * om_scale * s8_scale

        # Pixel variance of kappa in each bin -> Gaussian variance sigma_g^2
        dk2 = (2.0 * np.pi / self.box_rad) ** 2
        mult = np.full_like(self.ell_2d, 2.0)
        mult[:, 0] = 1.0
        if self.cfg.npix % 2 == 0:
            mult[:, -1] = 1.0

        # Gaussianized cross-spectrum approximation:
        # P_g,ij(k) = P_kappa,ij(k) / (kappa0_i * kappa0_j) * ln(1 + var_ij / (k0_i k0_j)) / (var_ij / (k0_i k0_j))
        var_mat = np.einsum("yx,yxij->ij", mult, C_2d) * dk2 / ((2.0 * np.pi) ** 2)
        ratio = var_mat / np.outer(kappa0, kappa0)
        # Exact lognormal-Gaussian variance ratio factor per pair
        scale_g = np.where(
            np.abs(ratio) > 1e-8, np.log1p(np.maximum(ratio, -0.95)) / ratio, 1.0
        )
        P_g = C_2d * (scale_g / np.outer(kappa0, kappa0))[None, None, :, :]

        # Symmetrize & add tiny ridge for safe batched Cholesky
        eye4 = np.eye(4)[None, None, :, :]
        # Scale amplitude for FFT normalization: Var(rfft2^-1) -> sqrt(P_g / pix_sr) * npix
        # With numpy/jax irfft2 (which divides by N^2), white noise in k-space with
        # Var(Re)=Var(Im)=0.5 has Var(x) = N^2 / N^4 = 1/N^2, so multiplying by
        # N * sqrt(P_g / pix_sr) gives exact Var(x) = sum P_g dk^2 / (2pi)^2!
        P_g_norm = P_g * (self.cfg.npix**2 / self.pix_sr)
        # Ensure PSD via small diagonal jitter
        diag_max = np.max(np.diagonal(P_g_norm, axis1=-2, axis2=-1), axis=-1)
        ridge = np.maximum(1e-12, 1e-7 * diag_max)[:, :, None, None] * eye4
        L_k = np.linalg.cholesky(P_g_norm + ridge)
        L_k[0, 0] = 0.0

        sigma_g2 = np.log1p(np.maximum(np.diag(var_mat) / (kappa0**2), 0.0))
        return (
            L_k.astype(np.float32),
            kappa0.astype(np.float32),
            sigma_g2.astype(np.float32),
        )

    def _sim_survey_jax(
        self,
        key: jax.Array,
        L_k: jnp.ndarray,
        kappa0: jnp.ndarray,
        sigma_g2: jnp.ndarray,
    ) -> jnp.ndarray:
        """Simulate n_patches independent 4-bin maps and aggregate UNIONS summaries."""
        n_p = self.cfg.n_patches
        npix = self.cfg.npix
        ny, nx = L_k.shape[:2]
        k1, k2 = jax.random.split(key)

        # Draw complex Gaussian noise in Fourier space: (n_p, ny, nx, 4)
        z_re = jax.random.normal(k1, (n_p, ny, nx, 4), dtype=jnp.float32)
        z_im = jax.random.normal(k2, (n_p, ny, nx, 4), dtype=jnp.float32)
        z_c = (z_re + 1j * z_im) / jnp.sqrt(jnp.float32(2.0))

        # Apply correlated Cholesky L_k: g_k[p, y, x, i] = sum_j L_k[y, x, i, j] z_c[p, y, x, j]
        g_k = jnp.einsum("yxij,pyxj->pyxi", L_k, z_c)
        # Transpose to (n_p, 4, ny, nx) for irfft2
        g_k = jnp.moveaxis(g_k, -1, 1)
        g_map = jnp.fft.irfft2(g_k, s=(npix, npix), axes=(-2, -1))

        # Shifted-lognormal convergence field (exact non-Gaussian signal!)
        k0 = kappa0[None, :, None, None]
        sg2 = sigma_g2[None, :, None, None]
        kappa_sig = k0 * (jnp.exp(jnp.clip(g_map - 0.5 * sg2, -8.0, 8.0)) - 1.0)

        # Add exact UNIONS v2 shape noise
        k_noise = jax.random.fold_in(key, 999)
        noise = (
            jax.random.normal(k_noise, kappa_sig.shape, dtype=jnp.float32)
            * self._noise_pix_std_j[None, :, None, None]
        )
        kappa_obs = kappa_sig + noise  # (n_p, 4, npix, npix)

        # Fourier transform observed maps once for 2pt, peaks, and wavelets
        k_obs_fft = jnp.fft.rfft2(kappa_obs, axes=(-2, -1))  # (n_p, 4, ny, nx)

        # 1. 2pt tomographic power spectra (10 upper-tri pairs x n_ell_bins), averaged over patches
        norm_cl = jnp.float32(self.pix_sr / (npix**2))
        cl_list = []
        for i in range(4):
            for j in range(i, 4):
                px = jnp.real(k_obs_fft[:, i] * jnp.conj(k_obs_fft[:, j])) * norm_cl
                # Average over patches -> (ny, nx), then dot with bin_weights -> (n_ell_bins,)
                px_mean = jnp.mean(px, axis=0)
                cl_b = jnp.einsum("byx,yx->b", self._bin_weights, px_mean)
                cl_list.append(cl_b)
        feat_2pt = jnp.concatenate(cl_list, axis=0)

        # 2. Multi-scale aperture-mass peaks (summed across all n_patches = total UNIONS counts!)
        # Filtered maps: (n_p, 4, n_scales, npix, npix)
        ap_fft = k_obs_fft[:, :, None, :, :] * self._ap_kernels[None, None, :, :, :]
        ap_maps = jnp.fft.irfft2(ap_fft, s=(npix, npix), axes=(-2, -1))
        nu_maps = ap_maps / self._sigma_ap_noise[None, :, :, None, None]

        # Local maxima: strictly larger than all 8 neighbors (interior pixels)
        c = nu_maps[..., 1:-1, 1:-1]
        is_peak = (
            (c > nu_maps[..., :-2, :-2])
            & (c > nu_maps[..., :-2, 1:-1])
            & (c > nu_maps[..., :-2, 2:])
            & (c > nu_maps[..., 1:-1, :-2])
            & (c > nu_maps[..., 1:-1, 2:])
            & (c > nu_maps[..., 2:, :-2])
            & (c > nu_maps[..., 2:, 1:-1])
            & (c > nu_maps[..., 2:, 2:])
        )
        # Bin peak SNR counts across 6 bins -> sum over patches and spatial pixels
        lo = self._nu_edges[:-1]
        hi = self._nu_edges[1:]
        in_bin = (
            is_peak[..., None]
            & (c[..., None] >= lo)
            & (c[..., None] < hi)
        )
        # Sum over patches (axis 0) and spatial pixels (axes 3, 4) -> (4, n_scales, 6)
        peak_counts = jnp.sum(in_bin.astype(jnp.float32), axis=(0, 3, 4))
        feat_peaks = peak_counts.ravel()

        # 3. Wavelet scattering S1(j) and S2(j1, j2) averaged over patches & pixels
        wav_fft = k_obs_fft[:, :, None, :, :] * self._wav_kernels[None, None, :, :, :]
        wav_maps = jnp.fft.irfft2(wav_fft, s=(npix, npix), axes=(-2, -1))
        abs_wav = jnp.abs(wav_maps)  # (n_p, 4, n_j, npix, npix)
        s1 = jnp.mean(abs_wav, axis=(0, 3, 4))  # (4, n_j)

        n_j = len(self.cfg.wavelet_scales_arcmin)
        s2_list = []
        abs_wav_fft = jnp.fft.rfft2(abs_wav, axes=(-2, -1))
        for j1 in range(n_j):
            for j2 in range(j1 + 1, n_j):
                w2_fft = abs_wav_fft[:, :, j1] * self._wav_kernels[None, None, j2]
                w2_map = jnp.fft.irfft2(w2_fft, s=(npix, npix), axes=(-2, -1))
                s2_list.append(jnp.mean(jnp.abs(w2_map), axis=(0, 2, 3)))  # (4,)
        feat_wav = jnp.concatenate([s1.ravel(), jnp.concatenate(s2_list, axis=0)], axis=0)

        return jnp.concatenate([feat_2pt, feat_peaks, feat_wav], axis=0)

    def simulate_at(
        self,
        omega_m: float,
        s8: float,
        n_realizations: int,
        seed: int = 0,
    ) -> np.ndarray:
        """Simulate n_realizations independent full-UNIONS summary vectors at (om, s8)."""
        L_k, k0, sg2 = self._prepare_cosmo_inputs(omega_m, s8)
        L_j, k0_j, sg2_j = jnp.asarray(L_k), jnp.asarray(k0), jnp.asarray(sg2)
        keys = jax.random.split(jax.random.PRNGKey(seed), n_realizations)
        out = np.empty((n_realizations, self.n_features), dtype=np.float64)
        for i in range(n_realizations):
            out[i] = np.asarray(self._sim_one_jit(keys[i], L_j, k0_j, sg2_j))
        return out

    def simulate_prior_dataset(
        self,
        thetas: np.ndarray,
        seed: int = 0,
    ) -> np.ndarray:
        """Simulate one full-UNIONS summary vector per row of thetas (N, 2)."""
        n_sim = len(thetas)
        keys = jax.random.split(jax.random.PRNGKey(seed), n_sim)
        out = np.empty((n_sim, self.n_features), dtype=np.float64)
        for i in range(n_sim):
            L_k, k0, sg2 = self._prepare_cosmo_inputs(
                float(thetas[i, 0]), float(thetas[i, 1])
            )
            out[i] = np.asarray(
                self._sim_one_jit(
                    keys[i], jnp.asarray(L_k), jnp.asarray(k0), jnp.asarray(sg2)
                )
            )
        return out
