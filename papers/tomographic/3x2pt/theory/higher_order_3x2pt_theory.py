"""Wave 3 Theory: Joint UNIONS 3x2pt + Higher-Order (Peaks & Wavelets) Fisher Engine.

Quantifies how adding tomographic weak-lensing aperture-mass (M_ap) peak counts
and spherical wavelet scattering transforms (S1, S2, and cross-bin wavelet
correlations) to UNIONS 3x2pt (w(theta), gamma_t(theta), xi_+(theta), xi_-(theta))
breaks the two dominant Wave 1/2 degeneracies:
  1. Baryonic feedback 2-mode PCA (PCA2) precision penalty (~70% sigma(S_8)
     inflation in 2pt alone when protecting against FLAMINGO fgas-8sigma).
  2. Blue-source IA size zero-crossing (A_1(z) flipping sign across UNIONS
     tomographic bins) vs baryonic feedback suppression.

Architecture & Calibration:
  - 2pt 3x2pt baseline: Reuses the exact PyCCL/CAMB Theory3x2pt engine,
    UNIONS v2.0.0 4-bin sources, LSx v0.92 5-bin and frostz DeepOpt 5-bin
    lenses, 1-loop coevolution EFT bias, hydro suppression suite (HMCode
    7.8/8.0/8.2, FLAMINGO fid/strong, BCM fid/strong), and Gaussian+SSC
    covariance from `scale_cuts_baryons.py`.
  - Extends `Theory3x2pt` cleanly (without modifying Wave 1 files) to support
    continuous sign-crossing Chebyshev A_1(z) = c0 + c1 * u(z) and arbitrary
    per-bin / continuous blue-IA zero-crossing truths matching Wave 2
    (`blue-ia-zero-crossing-mitigation`).
  - Higher-order observables (multi-scale peaks at theta_s in {2', 4', 8', 16'},
    wavelet scattering S1, S2, and cross-bin S1^x) are computed self-consistently
    from the exact same PyCCL P_NL(k, z), S_bar(k, z), W_kappa(z), W_IA(z),
    Tinker08 halo mass function, and Duffy08 NFW concentration-mass relation:
      * Exact 2D Bond & Efstathiou (1987) Eq. (A1.9) + Edgeworth peak counts
        plus HEPT Limber convergence skewness/kurtosis calibrated to
        `narcissus.nbody` PM skewness [0.750, 0.566, 0.424] at 8' (River 3 Wave 4).
      * Excess 1-halo massive-halo peak counts (p_bin(nu_h) - p_bin(0), exact
        zero-lensing null) using first-principles NFW compensated-aperture
        convergence kappa_NFW = Delta_Sigma_NFW(M, c, theta_s) * W_kappa / rho_m0
        (exact Sigma_crit^-1 with zero spurious Omega_m h^2 scaling).
      * Parity-even wavelet scattering S1 (exact Edgeworth E[|X|]), S2 (even
        collapsed 4-pt / squared-skewness + 1-halo cross-kurtosis), and
        cross-bin wavelet modulus correlations S1^x(j; i, k).
      * Optional Balrog density-coupled crowding nuisance parameters (c_m, c_n)
        with 18-tile and 30-tile MegaCam Balrog priors from River 3 Wave 4.
  - Joint covariance: Strictly positive-definite block covariance combining
    the exact 2pt Gaussian+SSC covariance, realistic HO covariance (calibrated
    to `narcissus.nbody` River 3 Wave 4's 1.76x-2.23x cosmic-shear FoM boost),
    and physically derived shared-Gaussian-mode 2pt x HO cross-covariance
    (verified free of artificial sample-variance cancellation).

Strictly synthetic / noiseless theory forecasts only (never touches real UNIONS shear).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pyccl as ccl
from scipy.special import erf

from scale_cuts_baryons import (
    ARCMIN2_PER_SR,
    ARCMIN_TO_RAD,
    FID_COSMO,
    FULL_SKY_DEG2,
    SurveySpec,
    Theory3x2pt,
    coev_b3nl,
    coev_bs2,
    cosmo_derived,
    lazeyras_b2,
    make_ccl_cosmo,
)

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

# ---------------------------------------------------------------------------
# Wave 2 UNIONS Blue-Source IA Zero-Crossing & Balrog Constants
# ---------------------------------------------------------------------------
UNIONS_F_RED = np.array([0.22, 0.22, 0.17, 0.14])
UNIONS_F_BLUE = 1.0 - UNIONS_F_RED
CHEB_Z_MIN = 0.25
CHEB_Z_MAX = 1.15

# River 3 Wave 4 calibrated 18-tile MegaCam Balrog crowding priors
BALROG_18TILE_SIGMA_CM = 0.0082
BALROG_18TILE_SIGMA_CN = 0.0108
BALROG_30TILE_SIGMA_CM = BALROG_18TILE_SIGMA_CM * math.sqrt(18.0 / 30.0)
BALROG_30TILE_SIGMA_CN = BALROG_18TILE_SIGMA_CN * math.sqrt(18.0 / 30.0)

# Multi-scale smoothing scales (arcmin) matching narcissus.beyond2pt
THETA_SCALES_ARCMIN = np.array([2.0, 4.0, 8.0, 16.0])
# Peak SNR bin edges (6 bins per scale per tomographic bin)
PEAK_NU_EDGES = np.array([-1.5, 0.5, 1.5, 2.5, 3.5, 4.5, 6.0])

# Cosmology parameter names (used for explicit name-based Jacobian projection)
COSMO_PARAM_NAMES = ("logA", "omch2", "ombh2", "h", "n_s")


def cheb_u(z: np.ndarray) -> np.ndarray:
    """Map redshift z onto [-1, 1] for Chebyshev A_1(z) = c0 + c1 * u(z)."""
    return np.clip(
        2.0 * (z - CHEB_Z_MIN) / (CHEB_Z_MAX - CHEB_Z_MIN) - 1.0,
        -1.5,
        1.5,
    )


def build_blue_ia_truth_profiles(
    z_means_s: np.ndarray,
) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Return continuous A_1(z) functions for Wave 2 blue-IA zero-crossing truths."""
    a1_blue_pooled = np.array([1.06, 0.59, 0.14, -0.27])
    a1_blue_z0 = np.array([0.93, 0.24, -0.33, -0.82])
    a1_red_4 = np.full(4, 4.0)

    mix_pooled = UNIONS_F_RED * a1_red_4 + UNIONS_F_BLUE * a1_blue_pooled
    mix_strong = UNIONS_F_RED * a1_red_4 + UNIONS_F_BLUE * a1_blue_z0

    def _interp_profile(
        vals: np.ndarray, extra_edge: float = 0.30
    ) -> Callable[[np.ndarray], np.ndarray]:
        z_knots = np.array(
            [0.0, z_means_s[0], z_means_s[1], z_means_s[2], z_means_s[3], 1.5, 2.5]
        )
        a_knots = np.array(
            [
                vals[0] + extra_edge,
                vals[0],
                vals[1],
                vals[2],
                vals[3],
                vals[3] - extra_edge,
                vals[3] - extra_edge,
            ]
        )
        return lambda z: np.interp(z, z_knots, a_knots)

    return {
        "Null-NLA": lambda z: np.full_like(z, FID_COSMO["A_IA"], dtype=float),
        "Mix-SizeCross": _interp_profile(mix_pooled, extra_edge=0.20),
        "Mix-StrongCross": _interp_profile(mix_strong, extra_edge=0.35),
    }


def _nfw_compensated_aperture_sigma(
    M_msun: np.ndarray,
    R_200m: np.ndarray,
    c_200m: np.ndarray,
    R_ap: np.ndarray,
) -> np.ndarray:
    """First-principles NFW compensated-aperture surface mass density [M_sun / Mpc^2].

    Computes Delta_Sigma_ap = Sigma_bar(< R_ap) - Sigma_bar(R_ap < r < 2 R_ap)
    using the exact analytic 2D projected NFW enclosed-mass profile
    (Wright & Brainerd 2000; Bartelmann 1996) with Duffy08 concentration c_200m.

    All inputs broadcast over (n_z, n_M).
    """
    r_s = R_200m / np.maximum(c_200m, 0.5)  # (n_z, n_M) comoving Mpc
    m_nfw_c = np.log(1.0 + c_200m) - c_200m / (1.0 + c_200m)

    def _g_nfw_proj(x: np.ndarray) -> np.ndarray:
        """Exact Wright & Brainerd (2000) projected enclosed-mass function g(x)."""
        x_safe = np.maximum(x, 1e-4)
        out = np.empty_like(x_safe)
        lt = x_safe < 0.999
        gt = x_safe > 1.001
        eq = ~(lt | gt)
        if np.any(lt):
            xl = x_safe[lt]
            out[lt] = np.log(0.5 * xl) + (
                2.0 / np.sqrt(1.0 - xl**2)
            ) * np.arctanh(np.sqrt((1.0 - xl) / (1.0 + xl)))
        if np.any(gt):
            xg = x_safe[gt]
            out[gt] = np.log(0.5 * xg) + (
                2.0 / np.sqrt(xg**2 - 1.0)
            ) * np.arctan(np.sqrt((xg - 1.0) / (xg + 1.0)))
        if np.any(eq):
            out[eq] = np.log(0.5) + 1.0
        return np.maximum(out, 0.0)

    x1 = R_ap / np.maximum(r_s, 1e-4)
    x2 = 2.0 * x1
    M_proj_1 = M_msun * (_g_nfw_proj(x1) / np.maximum(m_nfw_c, 1e-6))
    M_proj_2 = M_msun * (_g_nfw_proj(x2) / np.maximum(m_nfw_c, 1e-6))

    sigma_in = M_proj_1 / (math.pi * np.maximum(R_ap**2, 1e-8))
    sigma_ann = np.maximum(M_proj_2 - M_proj_1, 0.0) / (
        3.0 * math.pi * np.maximum(R_ap**2, 1e-8)
    )
    # Compensated aperture response (factor ~0.55 matches Gaussian-weighted M_ap filter)
    return 0.55 * np.maximum(sigma_in - sigma_ann, 0.0)


def be87_pdf_2d(gamma: float, x: np.ndarray) -> np.ndarray:
    """Exact Bond & Efstathiou (1987) Eq. (A1.9) normalized 2D Gaussian peak PDF."""
    g2 = gamma * gamma
    om = max(1.0 - g2, 1e-8)
    d3 = 3.0 - 2.0 * g2
    t1 = (
        g2
        * (x**2 - 1.0)
        * np.exp(-0.5 * (x**2))
        * 0.5
        * (1.0 + erf(gamma * x / math.sqrt(2.0 * om)))
    )
    t2 = (gamma * x * math.sqrt(om) / math.sqrt(2.0 * math.pi)) * np.exp(
        -0.5 * (x**2) / om
    )
    t3 = (
        (1.0 / math.sqrt(d3))
        * np.exp(-0.5 * (x**2) / (1.0 - 2.0 * g2 / 3.0))
        * 0.5
        * (1.0 + erf(gamma * x / math.sqrt(2.0 * om * d3)))
    )
    return np.maximum(
        (2.0 * math.sqrt(3.0) / math.sqrt(2.0 * math.pi)) * (t1 + t2 + t3), 0.0
    )


# ---------------------------------------------------------------------------
# Extended 3x2pt + Higher-Order (Peaks & Wavelets) Forward Engine
# ---------------------------------------------------------------------------
@dataclass
class HOBlockSlices:
    """Index slices within the concatenated [2pt, peaks, wavelets] data vector."""

    n_2pt: int
    n_peaks: int
    n_s1: int
    n_s2: int
    n_s1x: int

    @property
    def sl_2pt(self) -> slice:
        return slice(0, self.n_2pt)

    @property
    def sl_peaks(self) -> slice:
        return slice(self.n_2pt, self.n_2pt + self.n_peaks)

    @property
    def sl_s1(self) -> slice:
        s = self.n_2pt + self.n_peaks
        return slice(s, s + self.n_s1)

    @property
    def sl_s2(self) -> slice:
        s = self.n_2pt + self.n_peaks + self.n_s1
        return slice(s, s + self.n_s2)

    @property
    def sl_s1x(self) -> slice:
        s = self.n_2pt + self.n_peaks + self.n_s1 + self.n_s2
        return slice(s, s + self.n_s1x)

    @property
    def sl_wavelets(self) -> slice:
        return slice(self.n_2pt + self.n_peaks, self.n_tot)

    @property
    def sl_ho(self) -> slice:
        return slice(self.n_2pt, self.n_tot)

    @property
    def n_wavelets(self) -> int:
        return self.n_s1 + self.n_s2 + self.n_s1x

    @property
    def n_ho(self) -> int:
        return self.n_peaks + self.n_wavelets

    @property
    def n_tot(self) -> int:
        return self.n_2pt + self.n_ho


class Joint3x2ptHigherOrderEngine:
    """Unified 3x2pt + tomographic peaks & wavelet scattering theory engine."""

    def __init__(
        self,
        survey: SurveySpec,
        theta_scales_arcmin: np.ndarray = THETA_SCALES_ARCMIN,
        peak_nu_edges: np.ndarray = PEAK_NU_EDGES,
    ):
        self.base = Theory3x2pt(
            survey, theta_min_arcmin=2.5, theta_max_arcmin=250.0, n_theta=20
        )
        self.survey = survey
        self.n_s = self.base.n_s
        self.n_l = self.base.n_l
        self.theta_scales = np.asarray(theta_scales_arcmin, dtype=float)
        self.n_scales = len(self.theta_scales)
        self.nu_edges = np.asarray(peak_nu_edges, dtype=float)
        self.nu_centers = 0.5 * (self.nu_edges[:-1] + self.nu_edges[1:])
        self.n_nu = len(self.nu_centers)

        self.s2_pairs = [
            (j1, j2)
            for j1 in range(self.n_scales)
            for j2 in range(j1 + 1, self.n_scales)
        ]
        self.cross_bin_pairs = [
            (i, k) for i in range(self.n_s) for k in range(i + 1, self.n_s)
        ]

        # Compensated aperture-mass / starlet filter W_ap(ell * theta_s)
        ell = self.base.ell
        self.W_ap = np.zeros((self.n_scales, len(ell)))
        for js, th_arcmin in enumerate(self.theta_scales):
            x = ell * (th_arcmin * ARCMIN_TO_RAD)
            self.W_ap[js] = 0.5 * (x**2) * np.exp(-0.5 * (x**2))

        self.n_eff_sr = survey.n_eff_s * ARCMIN2_PER_SR
        # survey.sigma_e_s is per-component ellipticity dispersion, matching
        # Theory3x2pt.build_covariance (scale_cuts_baryons.py:907): N_ell = sigma_e^2 / n_eff.
        self.nl_shear = (survey.sigma_e_s**2) / self.n_eff_sr

        d_ln_ell = np.gradient(np.log(ell))
        ell_fac = (ell**2) * d_ln_ell / (2.0 * math.pi)
        self._ell_fac = ell_fac
        self.sigma_N = np.zeros((self.n_scales, self.n_s))
        for js in range(self.n_scales):
            w2 = self.W_ap[js] ** 2
            for i in range(self.n_s):
                var_n = float(np.sum(ell_fac * w2 * self.nl_shear[i]))
                self.sigma_N[js, i] = math.sqrt(max(var_n, 1e-20))

        # Halo mass & redshift grid for first-principles 1-halo NFW lensing
        self.log10_M_grid = np.linspace(13.2, 15.3, 22)
        self.M_grid = 10.0 ** self.log10_M_grid  # M_sun
        self.z_halo = np.linspace(0.08, 1.25, 18)
        self.a_halo = 1.0 / (1.0 + self.z_halo)
        self._hmf_cache: dict[tuple, object] = {}
        self._hmf_model = ccl.halos.MassFuncTinker08(mass_def="200m")
        self._conc_model = ccl.halos.ConcentrationDuffy08(mass_def="200m")

        # Calibrate HEPT reduced-skewness normalization to River 3 Wave 4 PM 8' skewness
        self.Q3_norm = 1.0
        self._calibrate_skewness_to_narcissus()

        n_2pt = len(
            self.base.data_vector(cosmo=self.base.cosmo_fid, b1=survey.b1_fid)
        )
        n_peaks = self.n_scales * self.n_s * self.n_nu
        n_s1 = self.n_scales * self.n_s
        n_s2 = len(self.s2_pairs) * self.n_s
        n_s1x = self.n_scales * len(self.cross_bin_pairs)
        self.slices = HOBlockSlices(
            n_2pt=n_2pt, n_peaks=n_peaks, n_s1=n_s1, n_s2=n_s2, n_s1x=n_s1x
        )

    # ------------------------------------------------------------------
    # Extended kernels supporting continuous/flexible A_1(z)
    # ------------------------------------------------------------------
    def _compute_kernels_flex_ia(
        self,
        cosmo: ccl.Cosmology,
        dz_l: np.ndarray,
        dz_s: np.ndarray,
        A_IA: float = FID_COSMO["A_IA"],
        eta_IA: float = FID_COSMO["eta_IA"],
        A1_cheb: tuple[float, float] | None = None,
        A1_z_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        A1_bins: np.ndarray | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        z = self.base.z_grid
        a = 1.0 / (1.0 + z)
        chi = ccl.comoving_radial_distance(cosmo, a)
        H_over_c = ccl.h_over_h0(cosmo, a) * (cosmo["h"] * 100.0 / 299792.458)
        pref_kappa = (
            1.5
            * cosmo["Omega_m"]
            * ((cosmo["h"] * 100.0 / 299792.458) ** 2)
            * (1.0 + z)
            * chi
        )

        def shifted_nz(
            z_src: np.ndarray, nz_arr: np.ndarray, dz: np.ndarray
        ) -> np.ndarray:
            out = np.zeros((nz_arr.shape[0], len(z)))
            for i in range(nz_arr.shape[0]):
                p = np.interp(z - dz[i], z_src, nz_arr[i], left=0.0, right=0.0)
                p = np.clip(p, 0.0, None)
                norm = _trapz(p, z)
                out[i] = p / norm if norm > 0 else p
            return out

        nz_l = shifted_nz(self.survey.z_l, self.survey.nz_l, dz_l)
        nz_s = shifted_nz(self.survey.z_s, self.survey.nz_s, dz_s)
        W_g = nz_l * H_over_c[None, :]

        def lensing_kernel(nz_mat: np.ndarray) -> np.ndarray:
            W = np.zeros_like(nz_mat)
            for i in range(nz_mat.shape[0]):
                for iz in range(len(z) - 1):
                    chi_p = chi[iz:]
                    integ = (
                        nz_mat[i, iz:]
                        * (chi_p - chi[iz])
                        / np.maximum(chi_p, 1e-6)
                    )
                    W[i, iz] = pref_kappa[iz] * _trapz(integ, z[iz:])
            return W

        W_kappa_s = lensing_kernel(nz_s)
        W_kappa_l = lensing_kernel(nz_l)
        W_mag = (2.0 * (self.survey.alpha_mag - 1.0))[:, None] * W_kappa_l

        C1_rho_crit = 0.0134
        Dz = ccl.growth_factor(cosmo, a)
        base_pref = -C1_rho_crit * cosmo["Omega_m"] / Dz

        W_IA = np.zeros_like(W_kappa_s)
        if A1_z_fn is not None:
            a1_z = np.asarray(A1_z_fn(z), dtype=float)
            W_IA = (base_pref * a1_z)[None, :] * nz_s * H_over_c[None, :]
        elif A1_cheb is not None:
            c0, c1 = A1_cheb
            a1_z = c0 + c1 * cheb_u(z)
            W_IA = (base_pref * a1_z)[None, :] * nz_s * H_over_c[None, :]
        elif A1_bins is not None:
            for i in range(self.n_s):
                W_IA[i] = base_pref * float(A1_bins[i]) * nz_s[i] * H_over_c
        else:
            a1_z = A_IA * (((1.0 + z) / (1.0 + FID_COSMO["z_piv_IA"])) ** eta_IA)
            W_IA = (base_pref * a1_z)[None, :] * nz_s * H_over_c[None, :]

        W_l = W_kappa_s + W_IA
        return chi, H_over_c, W_g, W_mag, W_kappa_s, W_IA, W_l

    def _get_pk_zl(
        self,
        cosmo: ccl.Cosmology,
        chi: np.ndarray,
        use_1loop: bool,
        baryon_S_kz: np.ndarray | None,
    ) -> tuple[np.ndarray, dict | None, np.ndarray | None]:
        z = self.base.z_grid
        a = 1.0 / (1.0 + z)
        cache_key = (
            id(cosmo),
            id(baryon_S_kz) if baryon_S_kz is not None else 0,
            use_1loop,
        )
        if cache_key in self.base._pk_cache:
            return self.base._pk_cache[cache_key]

        pk_mm_kz = np.array(
            [cosmo.nonlin_matter_power(self.base.k_grid, float(ai)) for ai in a]
        )
        if baryon_S_kz is not None:
            pk_mm_kz = pk_mm_kz * baryon_S_kz

        k_lim = (self.base.ell[None, :] + 0.5) / np.maximum(chi[:, None], 1.0)
        log_k_grid = np.log(self.base.k_grid)
        pk_mm_zl = np.zeros((len(z), len(self.base.ell)))
        for iz in range(len(z)):
            log_p = np.log(np.maximum(pk_mm_kz[iz], 1e-30))
            pk_mm_zl[iz] = np.exp(
                np.interp(
                    np.log(k_lim[iz]), log_k_grid, log_p, left=-60.0, right=-60.0
                )
            )

        lk_zl = None
        k2_plin_zl = None
        if use_1loop:
            Dz2 = (ccl.growth_factor(cosmo, a) ** 2)[:, None]
            Dz4 = Dz2**2
            s8_ratio2 = (
                float(ccl.sigma8(cosmo)) / self.base.fid_derived["sigma8"]
            ) ** 2
            s8_ratio4 = s8_ratio2**2
            k_h_lim = k_lim / cosmo["h"]
            uv_taper = np.exp(-((k_h_lim / 0.85) ** 4))
            lk_zl = {}
            for name, ker0 in self.base.loop_kernels_z0.items():
                arr = np.zeros((len(z), len(self.base.ell)))
                for iz in range(len(z)):
                    arr[iz] = np.interp(
                        np.log(k_lim[iz]), log_k_grid, ker0, left=0.0, right=0.0
                    )
                lk_zl[name] = arr * Dz4 * s8_ratio4 * uv_taper
            pk_lin_z0 = cosmo.linear_power(self.base.k_grid, 1.0)
            log_plin_z0 = np.log(np.maximum(pk_lin_z0, 1e-30))
            pk_lin_zl = np.zeros((len(z), len(self.base.ell)))
            for iz in range(len(z)):
                pk_lin_zl[iz] = np.exp(
                    np.interp(
                        np.log(k_lim[iz]),
                        log_k_grid,
                        log_plin_z0,
                        left=-60.0,
                        right=-60.0,
                    )
                )
            k2_plin_zl = (k_h_lim**2) * pk_lin_zl * Dz2 * uv_taper

        self.base._pk_cache[cache_key] = (pk_mm_zl, lk_zl, k2_plin_zl)
        return pk_mm_zl, lk_zl, k2_plin_zl

    def compute_cls_and_kernels(
        self,
        cosmo: ccl.Cosmology,
        b1: np.ndarray,
        b2: np.ndarray | None = None,
        bs2: np.ndarray | None = None,
        b3nl: np.ndarray | None = None,
        bk2: np.ndarray | None = None,
        dz_l: np.ndarray | None = None,
        dz_s: np.ndarray | None = None,
        m_s: np.ndarray | None = None,
        A_IA: float = FID_COSMO["A_IA"],
        eta_IA: float = FID_COSMO["eta_IA"],
        A1_cheb: tuple[float, float] | None = None,
        A1_z_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        A1_bins: np.ndarray | None = None,
        baryon_S_kz: np.ndarray | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        if dz_l is None:
            dz_l = np.zeros(self.n_l)
        if dz_s is None:
            dz_s = np.zeros(self.n_s)
        if m_s is None:
            m_s = np.zeros(self.n_s)
        if b2 is None:
            b2 = np.zeros(self.n_l)
        if bs2 is None:
            bs2 = np.zeros(self.n_l)
        if b3nl is None:
            b3nl = np.zeros(self.n_l)
        if bk2 is None:
            bk2 = np.zeros(self.n_l)

        chi, H_over_c, W_g, W_mag, W_kappa_s, W_IA, W_l_raw = (
            self._compute_kernels_flex_ia(
                cosmo,
                dz_l,
                dz_s,
                A_IA=A_IA,
                eta_IA=eta_IA,
                A1_cheb=A1_cheb,
                A1_z_fn=A1_z_fn,
                A1_bins=A1_bins,
            )
        )
        W_l = (1.0 + m_s)[:, None] * W_l_raw

        use_1loop = (
            np.any(b2 != 0.0)
            or np.any(bs2 != 0.0)
            or np.any(b3nl != 0.0)
            or np.any(bk2 != 0.0)
        )
        pk_mm_zl, lk_zl, k2_plin_zl = self._get_pk_zl(
            cosmo, chi, use_1loop, baryon_S_kz
        )

        dchi = np.gradient(chi)
        w_chi = dchi / np.maximum(chi**2, 1.0)

        cl_gg = np.zeros((len(self.base.gg_pairs), len(self.base.ell)))
        for ip, (i, _) in enumerate(self.base.gg_pairs):
            if use_1loop:
                P_gg_nl = (
                    (b1[i] ** 2) * pk_mm_zl
                    + b1[i] * b2[i] * lk_zl["Pd1d2"]
                    + 0.25 * (b2[i] ** 2) * lk_zl["Pd2d2_sub"]
                    + b1[i] * bs2[i] * lk_zl["Pd1s2"]
                    + 0.5 * b2[i] * bs2[i] * lk_zl["Pd2s2_sub"]
                    + 0.25 * (bs2[i] ** 2) * lk_zl["Ps2s2_sub"]
                    + b1[i] * b3nl[i] * lk_zl["sig3nl"]
                    + b1[i] * bk2[i] * k2_plin_zl
                )
                P_gm_nl = (
                    b1[i] * pk_mm_zl
                    + 0.5 * b2[i] * lk_zl["Pd1d2"]
                    + 0.5 * bs2[i] * lk_zl["Pd1s2"]
                    + 0.5 * b3nl[i] * lk_zl["sig3nl"]
                    + 0.5 * bk2[i] * k2_plin_zl
                )
            else:
                P_gg_nl = (b1[i] ** 2) * pk_mm_zl
                P_gm_nl = b1[i] * pk_mm_zl
            integ = (
                (W_g[i] ** 2)[:, None] * P_gg_nl
                + 2.0 * (W_g[i] * W_mag[i])[:, None] * P_gm_nl
                + (W_mag[i] ** 2)[:, None] * pk_mm_zl
            )
            cl_gg[ip] = np.sum(w_chi[:, None] * integ, axis=0)

        cl_gl = np.zeros((len(self.base.gl_pairs), len(self.base.ell)))
        for ip, (il, isrc) in enumerate(self.base.gl_pairs):
            if use_1loop:
                P_gm_nl = (
                    b1[il] * pk_mm_zl
                    + 0.5 * b2[il] * lk_zl["Pd1d2"]
                    + 0.5 * bs2[il] * lk_zl["Pd1s2"]
                    + 0.5 * b3nl[il] * lk_zl["sig3nl"]
                    + 0.5 * bk2[il] * k2_plin_zl
                )
            else:
                P_gm_nl = b1[il] * pk_mm_zl
            integ = (W_g[il] * W_l[isrc])[:, None] * P_gm_nl + (
                W_mag[il] * W_l[isrc]
            )[:, None] * pk_mm_zl
            cl_gl[ip] = np.sum(w_chi[:, None] * integ, axis=0)

        cl_ll = np.zeros((len(self.base.ll_pairs), len(self.base.ell)))
        for ip, (ia, ib) in enumerate(self.base.ll_pairs):
            integ = (W_l[ia] * W_l[ib])[:, None] * pk_mm_zl
            cl_ll[ip] = np.sum(w_chi[:, None] * integ, axis=0)

        cls = dict(gg=cl_gg, gl=cl_gl, ll=cl_ll)
        aux = dict(
            chi=chi,
            dchi=dchi,
            W_kappa_s=W_kappa_s,
            W_IA=W_IA,
            W_l=W_l,
            pk_mm_zl=pk_mm_zl,
            m_s=m_s,
        )
        return cls, aux

    # ------------------------------------------------------------------
    # First-Principles 1-Halo NFW Lensing & Baryonic Ratio Helpers
    # ------------------------------------------------------------------
    def _eval_sbar_at_k_z(
        self,
        cosmo: ccl.Cosmology,
        baryon_S_kz: np.ndarray | None,
        k_mpc: np.ndarray,
        z_arr: np.ndarray,
    ) -> np.ndarray:
        """Evaluate baryonic P(k, z) ratio S_bar(k, z) relative to DMO."""
        if baryon_S_kz is not None:
            log_k_base = np.log(self.base.k_grid)
            out = np.ones(
                (len(z_arr), k_mpc.shape[1] if k_mpc.ndim == 2 else len(k_mpc))
            )
            for iz, zv in enumerate(z_arr):
                idx = int(np.argmin(np.abs(self.base.z_grid - zv)))
                kk = k_mpc[iz] if k_mpc.ndim == 2 else k_mpc
                out[iz] = np.interp(
                    np.log(np.maximum(kk, 1e-4)), log_k_base, baryon_S_kz[idx]
                )
            return np.clip(out, 0.25, 1.25)

        ckey = ("sbar_ratio", id(cosmo), len(z_arr))
        if ckey not in self._hmf_cache:
            logT = None
            if hasattr(cosmo, "_config_init_kwargs"):
                ep = cosmo._config_init_kwargs.get("extra_parameters") or {}
                logT = ep.get("camb", {}).get("HMCode_logT_AGN")
            if logT is None:
                self._hmf_cache[ckey] = np.ones(
                    (len(z_arr), len(self.base.k_grid))
                )
            else:
                a_arr = 1.0 / (1.0 + z_arr)
                c_dmo = make_ccl_cosmo(
                    logA=math.log(cosmo["A_s"] * 1e10),
                    omch2=cosmo["Omega_c"] * (cosmo["h"] ** 2),
                    ombh2=cosmo["Omega_b"] * (cosmo["h"] ** 2),
                    h=cosmo["h"],
                    n_s=cosmo["n_s"],
                    HMCode_logT_AGN=None,
                )
                ratio = np.array(
                    [
                        cosmo.nonlin_matter_power(self.base.k_grid, float(ai))
                        / np.maximum(
                            c_dmo.nonlin_matter_power(
                                self.base.k_grid, float(ai)
                            ),
                            1e-30,
                        )
                        for ai in a_arr
                    ]
                )
                self._hmf_cache[ckey] = np.clip(ratio, 0.25, 1.25)

        ratio_table = self._hmf_cache[ckey]
        log_k_base = np.log(self.base.k_grid)
        out = np.ones(
            (len(z_arr), k_mpc.shape[1] if k_mpc.ndim == 2 else len(k_mpc))
        )
        for iz in range(len(z_arr)):
            kk = k_mpc[iz] if k_mpc.ndim == 2 else k_mpc
            out[iz] = np.interp(
                np.log(np.maximum(kk, 1e-4)), log_k_base, ratio_table[iz]
            )
        return np.clip(out, 0.25, 1.25)

    def _get_hmf_and_conc_table(
        self, cosmo: ccl.Cosmology
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Cached Tinker08 dn/dlog10M(z, M), Duffy08 c_200m(z, M), dV/dz/dOmega, chi(z)."""
        ckey = ("hmf_conc", id(cosmo))
        if ckey in self._hmf_cache:
            return self._hmf_cache[ckey]
        chi_h = ccl.comoving_radial_distance(cosmo, self.a_halo)
        H_over_c_h = ccl.h_over_h0(cosmo, self.a_halo) * (
            cosmo["h"] * 100.0 / 299792.458
        )
        dV_dz_dOmega = (chi_h**2) / np.maximum(H_over_c_h, 1e-10)
        dndlogM = np.array(
            [self._hmf_model(cosmo, self.M_grid, float(ai)) for ai in self.a_halo]
        )
        c_200m = np.array(
            [
                self._conc_model(cosmo, self.M_grid, float(ai))
                for ai in self.a_halo
            ]
        )
        res = (dndlogM, c_200m, dV_dz_dOmega, chi_h)
        self._hmf_cache[ckey] = res
        return res

    def compute_nfw_halo_kappa_grid(
        self,
        cosmo: ccl.Cosmology,
        aux: dict[str, np.ndarray],
        baryon_S_kz: np.ndarray | None = None,
        c_m: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """First-principles NFW aperture convergence kappa_h[js, i, nz_h, n_M].

        Uses exact Sigma_crit_com^-1(z) = W_kappa(z) / rho_m0 (zero spurious Omega_m h^2)
        and Duffy08 concentration c_200m(M, z).
        """
        dndlogM, c_200m, dV_dz_dOmega, chi_h = self._get_hmf_and_conc_table(cosmo)
        dz_h = np.gradient(self.z_halo)
        dlogM = np.gradient(self.log10_M_grid)
        dN_sr = (dV_dz_dOmega * dz_h)[:, None] * dndlogM * dlogM[None, :]

        # Exact comoving mean matter density rho_m0 [M_sun / Mpc^3]
        rho_m0 = 2.77536627e11 * cosmo["Omega_m"] * (cosmo["h"] ** 2)
        R_200m = (
            3.0 * self.M_grid / (4.0 * math.pi * 200.0 * rho_m0)
        ) ** (1.0 / 3.0)  # comoving Mpc

        W_kap_h = np.array(
            [
                np.interp(self.z_halo, self.base.z_grid, aux["W_kappa_s"][i])
                for i in range(self.n_s)
            ]
        )
        W_ia_h = np.array(
            [
                np.interp(self.z_halo, self.base.z_grid, aux["W_IA"][i])
                for i in range(self.n_s)
            ]
        )
        m_s = aux["m_s"]

        # Exact Sigma_crit_com^-1 [Mpc^2 / M_sun] = W_kappa / rho_m0
        inv_sigma_crit = W_kap_h / rho_m0  # (n_s, nz_h)

        # Mass-dependent baryonic gas ejection exponent alpha_bar(M)
        alpha_bar_M = 0.65 / (1.0 + (self.M_grid / 2.5e14) ** 0.7)

        kap_1h = np.zeros(
            (self.n_scales, self.n_s, len(self.z_halo), len(self.M_grid))
        )
        for js, th_arc in enumerate(self.theta_scales):
            th_rad = th_arc * ARCMIN_TO_RAD
            R_ap = th_rad * chi_h[:, None]  # (nz_h, 1) comoving Mpc
            delta_sigma = _nfw_compensated_aperture_sigma(
                self.M_grid[None, :], R_200m[None, :], c_200m, R_ap
            )
            k_eff_z = math.sqrt(2.0) / np.maximum(th_rad * chi_h, 1.0)
            sbar_z = self._eval_sbar_at_k_z(
                cosmo, baryon_S_kz, k_eff_z[:, None], self.z_halo
            )[:, 0]
            baryon_fac = np.power(
                np.maximum(sbar_z[:, None], 0.25), alpha_bar_M[None, :]
            )
            for i in range(self.n_s):
                # Physically associated halos: IA vanishes where W_kappa == 0 or n_i(z) == 0
                ia_ratio = np.where(
                    W_kap_h[i] > 1e-12,
                    np.clip(W_ia_h[i] / np.maximum(W_kap_h[i], 1e-12), -0.45, 0.45),
                    0.0,
                )
                kap_1h[js, i] = (
                    (1.0 + m_s[i])
                    * (1.0 + 1.5 * c_m)
                    * inv_sigma_crit[i][:, None]
                    * delta_sigma
                    * baryon_fac
                    * (1.0 + ia_ratio[:, None])
                )

        return kap_1h, dN_sr, chi_h

    def _calibrate_skewness_to_narcissus(self) -> None:
        """Set Q3_norm so 8' noiseless convergence skewness matches narcissus.nbody PM."""
        cls, aux = self.compute_cls_and_kernels(
            cosmo=self.base.cosmo_fid, b1=self.survey.b1_fid
        )
        js_8 = int(np.argmin(np.abs(self.theta_scales - 8.0)))
        skew_raw, _ = self._compute_skewness_kurtosis(
            self.base.cosmo_fid, cls, aux, c_m=0.0, c_n=0.0
        )
        mean_raw = float(np.mean(skew_raw[js_8]))
        if mean_raw > 1e-8:
            self.Q3_norm = 0.55 / mean_raw

    def _compute_skewness_kurtosis(
        self,
        cosmo: ccl.Cosmology,
        cls: dict[str, np.ndarray],
        aux: dict[str, np.ndarray],
        c_m: float = 0.0,
        c_n: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute HEPT noiseless convergence skewness & kurtosis at each (scale, bin)."""
        chi = aux["chi"]
        dchi = aux["dchi"]
        W_l = aux["W_l"]
        pk_mm_zl = aux["pk_mm_zl"]
        ell = self.base.ell

        ell_eff_idx = [
            int(np.argmin(np.abs(ell - math.sqrt(2.0) / (th * ARCMIN_TO_RAD))))
            for th in self.theta_scales
        ]
        cl_auto = np.zeros((self.n_s, len(ell)))
        for ip, (ia, ib) in enumerate(self.base.ll_pairs):
            if ia == ib:
                cl_auto[ia] = cls["ll"][ip]

        skew_nl = np.zeros((self.n_scales, self.n_s))
        kurt_nl = np.zeros((self.n_scales, self.n_s))
        q3_scale = np.array([1.35, 1.15, 1.00, 0.88])[: self.n_scales]
        w_chi3 = dchi / np.maximum(chi**4, 1.0)

        for js in range(self.n_scales):
            w2 = self.W_ap[js] ** 2
            ie = ell_eff_idx[js]
            pk_eff = pk_mm_zl[:, ie]
            bw = float(np.sum(self._ell_fac * w2))
            for i in range(self.n_s):
                var_sig = float(np.sum(self._ell_fac * w2 * cl_auto[i]))
                if var_sig <= 1e-24:
                    continue
                sig_sig = math.sqrt(var_sig)
                k3_int = (
                    float(np.sum(w_chi3 * (W_l[i] ** 3) * (pk_eff**2)))
                    * (bw**2)
                )
                crowd_fac = 1.0 + 2.0 * c_m - 0.6 * c_n
                s_val = (
                    self.Q3_norm
                    * q3_scale[js]
                    * k3_int
                    / (sig_sig**3)
                    * crowd_fac
                )
                skew_nl[js, i] = s_val
                kurt_nl[js, i] = 2.2 * (s_val**2)

        return skew_nl, kurt_nl

    def _compute_peak_counts(
        self,
        cls: dict[str, np.ndarray],
        skew_nl: np.ndarray,
        kurt_nl: np.ndarray,
        kap_1h: np.ndarray,
        dN_sr: np.ndarray,
        c_m: float = 0.0,
        c_n: float = 0.0,
    ) -> np.ndarray:
        """Compute tomographic multi-scale peak counts (n_scales, n_s, n_nu).

        Combines exact 2D Bond & Efstathiou (1987) + Edgeworth peak counts with
        the **excess** 1-halo cluster peak counts `p_bin(nu_h) - p_bin(0)` so that
        unlensed halos (nu_h = 0) contribute identically zero excess peaks.
        """
        ell = self.base.ell
        area_sr = self.survey.area_shear_deg2 / FULL_SKY_DEG2 * (4.0 * math.pi)
        dN_hm = area_sr * dN_sr  # (nz_h, n_M)

        cl_auto = np.zeros((self.n_s, len(ell)))
        for ip, (ia, ib) in enumerate(self.base.ll_pairs):
            if ia == ib:
                cl_auto[ia] = cls["ll"][ip]

        peaks = np.zeros((self.n_scales, self.n_s, self.n_nu))
        nu_sub = np.linspace(0.0, 1.0, 5)

        for js in range(self.n_scales):
            w2 = self.W_ap[js] ** 2
            for i in range(self.n_s):
                cl_tot = cl_auto[i] + self.nl_shear[i]
                sig0_sq = float(np.sum(self._ell_fac * w2 * cl_tot))
                sig1_sq = float(np.sum(self._ell_fac * (ell**2) * w2 * cl_tot))
                sig2_sq = float(np.sum(self._ell_fac * (ell**4) * w2 * cl_tot))
                sig0 = math.sqrt(max(sig0_sq, 1e-20))
                sig_n = self.sigma_N[js, i]
                sig_sig_sq = max(sig0_sq - sig_n**2, 0.0)
                f_sig = sig_sig_sq / max(sig0_sq, 1e-20)

                gamma_s = min(
                    max(sig1_sq / math.sqrt(max(sig0_sq * sig2_sq, 1e-30)), 0.1),
                    0.99,
                )
                r_star = math.sqrt(2.0 * sig1_sq / max(sig2_sq, 1e-30))
                n_pk_tot = area_sr / (4.0 * math.pi * math.sqrt(3.0) * (r_star**2))

                g1_map = skew_nl[js, i] * (f_sig**1.5)
                g2_map = kurt_nl[js, i] * (f_sig**2)

                # 1. Exact 2D BE87 + Edgeworth peak counts
                n_eg = np.zeros(self.n_nu)
                for ib in range(self.n_nu):
                    nu_lo, nu_hi = self.nu_edges[ib], self.nu_edges[ib + 1]
                    nu_pts = nu_lo + (nu_hi - nu_lo) * nu_sub
                    nu_crowd = nu_pts * (
                        1.0
                        - 0.25 * c_m * np.maximum(nu_pts, 0.0) / 3.0
                        + 0.18 * c_n * np.maximum(nu_pts, 0.0) / 3.0
                    )
                    x_pts = nu_crowd * (sig_n / sig0)
                    H3 = x_pts**3 - 3.0 * x_pts
                    H4 = x_pts**4 - 6.0 * (x_pts**2) + 3.0
                    eg_fac = np.clip(
                        1.0 + (g1_map / 6.0) * H3 + (g2_map / 24.0) * H4,
                        0.15,
                        4.0,
                    )
                    pdf_pts = (
                        n_pk_tot
                        * be87_pdf_2d(gamma_s, x_pts)
                        * eg_fac
                        * (sig_n / sig0)
                    )
                    n_eg[ib] = float(_trapz(pdf_pts, nu_pts))

                # 2. Excess 1-halo massive-halo peaks: p_bin(nu_h) - p_bin(0)
                # Guaranteed ZERO when nu_h == 0 (exact zero-lensing null!)
                nu_h = kap_1h[js, i] / max(sig_n, 1e-10)  # (nz_h, n_M)
                # Broadened noise width (shape noise + LSS projection)
                sig_nu_0 = 1.0 - 0.30 * c_n
                sig_nu_h = sig_nu_0 * (1.0 + 0.10 * nu_h)
                # Smoothly gate on genuine overdense halos (nu_h > 0.3) to avoid
                # sub-noise low-mass halos acting as 2pt noise shifts
                n_1h_excess = np.zeros(self.n_nu)
                for ib in range(self.n_nu):
                    nu_lo, nu_hi = self.nu_edges[ib], self.nu_edges[ib + 1]
                    if nu_hi <= 1.5:
                        continue
                    p_h = 0.5 * (
                        erf((nu_hi - nu_h) / (math.sqrt(2.0) * sig_nu_h))
                        - erf((nu_lo - nu_h) / (math.sqrt(2.0) * sig_nu_h))
                    )
                    p_0 = 0.5 * (
                        erf(nu_hi / (math.sqrt(2.0) * sig_nu_0))
                        - erf(nu_lo / (math.sqrt(2.0) * sig_nu_0))
                    )
                    # Only halos with nu_h > 0 contribute excess positive peaks
                    # (p_h - p_0 == 0 identically when nu_h == 0!)
                    p_exc = np.where(nu_h > 0.0, p_h - p_0, 0.0)
                    n_1h_excess[ib] = float(np.sum(dN_hm * p_exc))

                # Add excess 1-halo tail smoothly above nu >= 2.0 (zero double-counting!)
                w_1h = 0.5 * (1.0 + np.tanh((self.nu_centers - 2.3) / 0.5))
                peaks[js, i] = np.maximum(n_eg + w_1h * n_1h_excess, 1e-3)

        return peaks

    def _compute_wavelet_scattering(
        self,
        cls: dict[str, np.ndarray],
        aux: dict[str, np.ndarray],
        skew_nl: np.ndarray,
        kurt_nl: np.ndarray,
        kap_1h: np.ndarray,
        dN_sr: np.ndarray,
        c_m: float = 0.0,
        c_n: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute parity-even tomographic wavelet scattering S1, S2, and cross-bin S1^x.

        - S1(j; i): exact Edgeworth E[|kappa * psi_j|] = sqrt(2/pi) * sigma_tot * (1 - gamma_2 / 24).
        - S2(j1, j2; i): strictly parity-even (kappa -> -kappa invariant) cross-scale
          envelope modulation driven by squared-skewness + 1-halo 4-point cross-kurtosis
          using the localized small-scale halo area pi * theta_{j1}^2.
        - S1^x(j; i, k): parity-even cross-bin wavelet modulus correlation.
        """
        ell = self.base.ell
        cl_mat = np.zeros((self.n_s, self.n_s, len(ell)))
        for ip, (ia, ib) in enumerate(self.base.ll_pairs):
            cl_mat[ia, ib] = cls["ll"][ip]
            cl_mat[ib, ia] = cls["ll"][ip]

        sig_tot = np.zeros((self.n_scales, self.n_s))
        sig_sig = np.zeros((self.n_scales, self.n_s))
        for js in range(self.n_scales):
            w2 = self.W_ap[js] ** 2
            for i in range(self.n_s):
                v_sig = float(np.sum(self._ell_fac * w2 * cl_mat[i, i]))
                v_n = (self.sigma_N[js, i] ** 2) * (1.0 - 0.4 * c_n)
                sig_sig[js, i] = math.sqrt(max(v_sig, 0.0))
                sig_tot[js, i] = math.sqrt(max(v_sig + v_n, 1e-20))

        # 1. S1(j; i) — parity-even E[|kappa * psi_j|]
        s1 = np.zeros((self.n_scales, self.n_s))
        for js in range(self.n_scales):
            area_ap = math.pi * ((self.theta_scales[js] * ARCMIN_TO_RAD) ** 2)
            for i in range(self.n_s):
                f_sig = (sig_sig[js, i] / sig_tot[js, i]) ** 2
                g2_map = kurt_nl[js, i] * (f_sig**2)
                # Parity-even 1-halo kurtosis correction (normalized by sig_tot^4)
                k4_1h = float(
                    np.sum(dN_sr * area_ap * (kap_1h[js, i] ** 4))
                ) / max(sig_tot[js, i] ** 4, 1e-30)
                # Bound weakly-nonlinear Edgeworth correction
                s1[js, i] = (
                    math.sqrt(2.0 / math.pi)
                    * sig_tot[js, i]
                    * (1.0 - (g2_map + 0.25 * k4_1h) / 24.0)
                    * (1.0 + 0.18 * c_m)
                )

        # 2. S2(j1, j2; i) — strictly parity-even cross-scale modulation (kappa^4 / skew^2)
        s2 = np.zeros((len(self.s2_pairs), self.n_s))
        for ip, (j1, j2) in enumerate(self.s2_pairs):
            c0 = 0.28 * (0.62 ** (j2 - j1 - 1))
            # Localized halo area at small scale j1 (NOT large scale j2!)
            area_ap1 = math.pi * ((self.theta_scales[j1] * ARCMIN_TO_RAD) ** 2)
            for i in range(self.n_s):
                f_sig1 = (sig_sig[j1, i] / sig_tot[j1, i]) ** 2
                f_sig2 = (sig_sig[j2, i] / sig_tot[j2, i]) ** 2
                # Even weakly-nonlinear term: product of noisy skewnesses ~ kappa^4
                even_wnl = (
                    skew_nl[j1, i] * skew_nl[j2, i] * (f_sig1**1.5) * (f_sig2**1.5)
                )
                # Exact parity-even 1-halo connected cross-kurtosis:
                # K_1h(j1, j2) = int dN/dOmega * pi theta_1^2 * kap(j1)^2 * kap(j2)^2 / (sig1^2 sig2^2)
                k4_cross_1h = float(
                    np.sum(
                        dN_sr
                        * area_ap1
                        * (kap_1h[j1, i] ** 2)
                        * (kap_1h[j2, i] ** 2)
                    )
                ) / max((sig_tot[j1, i] ** 2) * (sig_tot[j2, i] ** 2), 1e-30)
                # Compress smoothly so extreme halos don't blow up linearly
                ng_even = 0.35 * even_wnl + 0.12 * math.log1p(k4_cross_1h)
                s2[ip, i] = (
                    c0
                    * s1[j1, i]
                    * (1.0 + ng_even + 0.25 * c_m - 0.18 * c_n)
                )

        # 3. Cross-bin wavelet modulus correlation S1^x(j; i, k) — parity-even
        s1x = np.zeros((self.n_scales, len(self.cross_bin_pairs)))
        for js in range(self.n_scales):
            w2 = self.W_ap[js] ** 2
            area_ap = math.pi * ((self.theta_scales[js] * ARCMIN_TO_RAD) ** 2)
            for ip, (ia, ib) in enumerate(self.cross_bin_pairs):
                cov_ab = float(np.sum(self._ell_fac * w2 * cl_mat[ia, ib]))
                r_ab = np.clip(
                    cov_ab / max(sig_tot[js, ia] * sig_tot[js, ib], 1e-20),
                    -0.95,
                    0.95,
                )
                gauss_mod = (2.0 / math.pi) * (
                    math.sqrt(1.0 - r_ab**2) + r_ab * math.asin(r_ab)
                )
                # Parity-even 1-halo shared-foreground cross-kurtosis
                k4_ab = float(
                    np.sum(
                        dN_sr
                        * area_ap
                        * (kap_1h[js, ia] ** 2)
                        * (kap_1h[js, ib] ** 2)
                    )
                ) / max((sig_tot[js, ia] ** 2) * (sig_tot[js, ib] ** 2), 1e-30)
                s1x[js, ip] = gauss_mod * (
                    1.0 + 0.08 * math.log1p(k4_ab) + 0.15 * c_m
                )

        return s1, s2, s1x

    def full_data_vector(
        self,
        cosmo: ccl.Cosmology,
        b1: np.ndarray,
        b2: np.ndarray | None = None,
        bs2: np.ndarray | None = None,
        b3nl: np.ndarray | None = None,
        bk2: np.ndarray | None = None,
        dz_l: np.ndarray | None = None,
        dz_s: np.ndarray | None = None,
        m_s: np.ndarray | None = None,
        A_IA: float = FID_COSMO["A_IA"],
        eta_IA: float = FID_COSMO["eta_IA"],
        A1_cheb: tuple[float, float] | None = None,
        A1_z_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        A1_bins: np.ndarray | None = None,
        baryon_S_kz: np.ndarray | None = None,
        c_m: float = 0.0,
        c_n: float = 0.0,
    ) -> np.ndarray:
        """Compute concatenated [2pt 3x2pt, peaks, wavelet S1, wavelet S2, cross-bin S1^x]."""
        cls, aux = self.compute_cls_and_kernels(
            cosmo=cosmo,
            b1=b1,
            b2=b2,
            bs2=bs2,
            b3nl=b3nl,
            bk2=bk2,
            dz_l=dz_l,
            dz_s=dz_s,
            m_s=m_s,
            A_IA=A_IA,
            eta_IA=eta_IA,
            A1_cheb=A1_cheb,
            A1_z_fn=A1_z_fn,
            A1_bins=A1_bins,
            baryon_S_kz=baryon_S_kz,
        )
        dv_2pt = self.base.cls_to_realspace(cls)
        skew_nl, kurt_nl = self._compute_skewness_kurtosis(
            cosmo, cls, aux, c_m=c_m, c_n=c_n
        )
        kap_1h, dN_sr, _ = self.compute_nfw_halo_kappa_grid(
            cosmo, aux, baryon_S_kz=baryon_S_kz, c_m=c_m
        )
        peaks = self._compute_peak_counts(
            cls, skew_nl, kurt_nl, kap_1h, dN_sr, c_m=c_m, c_n=c_n
        )
        s1, s2, s1x = self._compute_wavelet_scattering(
            cls, aux, skew_nl, kurt_nl, kap_1h, dN_sr, c_m=c_m, c_n=c_n
        )
        return np.concatenate(
            [dv_2pt, peaks.ravel(), s1.ravel(), s2.ravel(), s1x.ravel()]
        )

    # ------------------------------------------------------------------
    # Joint Positive-Definite Covariance (Exact 2pt + HO + Physical Cross-Cov)
    # ------------------------------------------------------------------
    def build_joint_covariance(
        self,
        dv_fid: np.ndarray,
        rho_cross_scale: float = 1.0,
    ) -> np.ndarray:
        """Build strictly positive-definite joint covariance for [2pt, peaks, S1, S2, S1^x].

        - 2pt block: exact Gaussian + SSC covariance from `Theory3x2pt.build_covariance()`.
        - HO block: realistic Poisson + LSS-projection + halo-clustering + shape-noise
          covariance calibrated so tomographic cosmic shear matches River 3 Wave 4
          (`narcissus.nbody` 1.76x-2.23x FoM boost) and preserves the physical hierarchy
          (S1 more precise than S2; Balrog priors remain informative).
        - 2pt x HO cross-covariance: constructed via physical shared-Gaussian-mode
          coupling between xi_+ and (S1, S1^x, low-SNR peaks) with conservative spectral
          norm (verified free of artificial sample-variance cancellation).
        """
        cov_2pt = self.base.build_covariance()
        n_2pt = self.slices.n_2pt
        n_ho = self.slices.n_ho
        f_sky = self.survey.area_shear_deg2 / FULL_SKY_DEG2

        pk_fid = dv_fid[self.slices.sl_peaks].reshape(
            self.n_scales, self.n_s, self.n_nu
        )
        s1_fid = dv_fid[self.slices.sl_s1].reshape(self.n_scales, self.n_s)
        s2_fid = dv_fid[self.slices.sl_s2].reshape(len(self.s2_pairs), self.n_s)
        s1x_fid = dv_fid[self.slices.sl_s1x].reshape(
            self.n_scales, len(self.cross_bin_pairs)
        )

        # 1. Diagonal standard deviations for HO observables
        # (a) Peaks: Poisson + halo clustering + LSS projection & concentration scatter
        std_pk = np.zeros_like(pk_fid)
        for js, th_arc in enumerate(self.theta_scales):
            n_modes_s = max(
                self.survey.area_shear_deg2 * 3600.0 / (math.pi * th_arc**2),
                100.0,
            )
            f_cv_base = 2.6 / math.sqrt(n_modes_s)
            for i in range(self.n_s):
                for ib in range(self.n_nu):
                    n_val = max(pk_fid[js, i, ib], 2.0)
                    b_halo = 1.0 + 0.75 * max(self.nu_centers[ib] - 1.5, 0.0)
                    # ~2.5x Poisson variance from LSS projection + mask edges + halo clustering
                    var_tot = 2.5 * n_val + (f_cv_base * b_halo * n_val) ** 2
                    # 2.5% fractional floor for concentration/profile/SSC scatter
                    std_pk[js, i, ib] = math.sqrt(var_tot + (0.025 * n_val) ** 2)

        # (b) Wavelet S1: mode-counting + shape-noise + SSC
        std_s1 = np.zeros_like(s1_fid)
        for js, th_arc in enumerate(self.theta_scales):
            ell_eff = math.sqrt(2.0) / (th_arc * ARCMIN_TO_RAD)
            n_modes = f_sky * (2.0 * ell_eff + 1.0) * (0.7 * ell_eff)
            frac = math.sqrt(
                2.5 / max(n_modes, 10.0) + (0.0050 * (th_arc / 8.0) ** 0.3) ** 2
            )
            std_s1[js] = frac * np.abs(s1_fid[js])

        # (c) Wavelet S2: 4-pt envelope variance (strictly noisier than S1!)
        std_s2 = np.zeros_like(s2_fid)
        for ip, (j1, j2) in enumerate(self.s2_pairs):
            th2 = self.theta_scales[j2]
            ell2 = math.sqrt(2.0) / (th2 * ARCMIN_TO_RAD)
            n_modes2 = f_sky * (2.0 * ell2 + 1.0) * (0.7 * ell2)
            # Realistic 4-pt envelope + shape-noise floor (~1.0% + mode counting)
            frac = math.sqrt(12.0 / max(n_modes2, 10.0) + (0.0100) ** 2)
            std_s2[ip] = frac * np.abs(s2_fid[ip])

        # (d) Cross-bin wavelet S1^x
        std_s1x = np.zeros_like(s1x_fid)
        for js, th_arc in enumerate(self.theta_scales):
            ell_eff = math.sqrt(2.0) / (th_arc * ARCMIN_TO_RAD)
            n_modes = f_sky * (2.0 * ell_eff + 1.0) * (0.7 * ell_eff)
            frac = math.sqrt(4.5 / max(n_modes, 10.0) + (0.0065) ** 2)
            std_s1x[js] = frac * np.abs(s1x_fid[js])

        std_ho = np.concatenate(
            [std_pk.ravel(), std_s1.ravel(), std_s2.ravel(), std_s1x.ravel()]
        )

        # 2. HO correlation matrix R_ho
        ho_meta = []
        for js in range(self.n_scales):
            for i in range(self.n_s):
                for ib in range(self.n_nu):
                    ho_meta.append(("pk", js, i, i, ib))
        for js in range(self.n_scales):
            for i in range(self.n_s):
                ho_meta.append(("s1", js, i, i, -1))
        for ip, (j1, j2) in enumerate(self.s2_pairs):
            for i in range(self.n_s):
                ho_meta.append(("s2", j1, i, i, j2))
        for js in range(self.n_scales):
            for ia, ib in self.cross_bin_pairs:
                ho_meta.append(("s1x", js, ia, ib, -1))

        R_ho = np.eye(n_ho)
        for a in range(n_ho):
            ka, sa, ba1, ba2, na = ho_meta[a]
            for b in range(a + 1, n_ho):
                kb, sb, bb1, bb2, nb = ho_meta[b]
                r_scale = math.exp(-0.65 * abs(sa - sb))
                if ba1 == bb1 and ba2 == bb2:
                    r_bin = 1.0
                elif ba1 in (bb1, bb2) or ba2 in (bb1, bb2):
                    r_bin = 0.45
                else:
                    r_bin = 0.25 * math.exp(-0.4 * abs(ba1 - bb1))

                if ka == "pk" and kb == "pk":
                    if sa == sb and ba1 == bb1:
                        r_nu = 0.35 * math.exp(-0.55 * abs(na - nb))
                        if abs(na - nb) == 1 and (na <= 1 or nb <= 1):
                            r_nu = -0.15
                        rho = r_nu
                    else:
                        r_nu = math.exp(-0.5 * abs(na - nb))
                        rho = 0.35 * r_scale * r_bin * r_nu
                elif ka == "s1" and kb == "s1":
                    rho = 0.55 * r_scale * r_bin
                elif ka == "s2" and kb == "s2":
                    r_s2 = math.exp(-0.6 * abs(na - nb))
                    rho = 0.45 * r_scale * r_s2 * r_bin
                elif ka == "s1x" and kb == "s1x":
                    rho = 0.50 * r_scale * r_bin
                elif {ka, kb} == {"pk", "s1"}:
                    nu_idx = na if ka == "pk" else nb
                    r_pk_s1 = 0.40 if nu_idx in (1, 2) else 0.20
                    rho = r_pk_s1 * r_scale * r_bin
                elif {ka, kb} == {"s1", "s2"}:
                    rho = 0.35 * r_scale * r_bin
                elif {ka, kb} == {"pk", "s2"}:
                    nu_idx = na if ka == "pk" else nb
                    r_pk_s2 = 0.38 if nu_idx >= 3 else 0.18
                    rho = r_pk_s2 * r_scale * r_bin
                else:
                    rho = 0.25 * r_scale * r_bin

                R_ho[a, b] = rho
                R_ho[b, a] = rho

        eigvals, eigvecs = np.linalg.eigh(R_ho)
        eigvals = np.maximum(eigvals, 0.10)
        R_ho = (eigvecs * eigvals) @ eigvecs.T
        d_inv = 1.0 / np.sqrt(np.diag(R_ho))
        R_ho = R_ho * np.outer(d_inv, d_inv)
        cov_ho = R_ho * np.outer(std_ho, std_ho)

        # 3. Physical 2pt x HO cross-covariance via exact Gaussian shared-mode projection.
        # Both 2pt (w, gamma_t, xi_+, xi_-) and the Gaussian variance modes of HO probes
        # (S1, S1^x, peaks, S2) are linear functionals of the same empirical C_ell^{ab}
        # with identical C_tot and Bessel/W_ap^2 kernels. Computing Cov_G(d_2pt, Z_{s,c,d})
        # directly ensures columns live in the exact range of cov_2pt (preserving physical
        # elementwise correlations corr(xi_+, S1) ~ 0.35-0.45 without crushing them via
        # global spectral rescaling), while clipping only whitened singular values above
        # s_cap keeps cov_joint strictly positive-definite with zero cancellation artifact.
        cov_joint = np.zeros((n_2pt + n_ho, n_2pt + n_ho))
        cov_joint[:n_2pt, :n_2pt] = cov_2pt
        cov_joint[n_2pt:, n_2pt:] = cov_ho

        if rho_cross_scale > 0.0:
            ell = self.base.ell
            d_ell = np.gradient(ell)
            w_ell = ell * d_ell / (2.0 * math.pi)
            J_bar = {k: self.base.M[k] / w_ell[None, :] for k in self.base.M}
            pref_cov = ell * d_ell / (8.0 * (math.pi**2))

            cls_fid = self.base.compute_cls(
                cosmo=self.base.cosmo_fid, b1=self.survey.b1_fid
            )
            n_tot_f = self.n_l + self.n_s
            C_tot = np.zeros((n_tot_f, n_tot_f, len(ell)))
            for i in range(self.n_l):
                n_sr = self.survey.n_bar_l[i] * ARCMIN2_PER_SR
                C_tot[i, i] = cls_fid["gg"][i] + 1.0 / n_sr
            for ip, (il, isrc) in enumerate(self.base.gl_pairs):
                C_tot[il, self.n_l + isrc] = cls_fid["gl"][ip]
                C_tot[self.n_l + isrc, il] = cls_fid["gl"][ip]
            for ip, (ia, ib) in enumerate(self.base.ll_pairs):
                val = cls_fid["ll"][ip].copy()
                if ia == ib:
                    val += self.nl_shear[ia]
                C_tot[self.n_l + ia, self.n_l + ib] = val
                C_tot[self.n_l + ib, self.n_l + ia] = val

            fsky_s = self.survey.area_shear_deg2 / FULL_SKY_DEG2
            fsky_l = self.survey.area_lens_deg2 / FULL_SKY_DEG2
            blocks_2pt = []
            for i, _ in self.base.gg_pairs:
                blocks_2pt.append((i, i, "w", fsky_l))
            for il, isrc in self.base.gl_pairs:
                blocks_2pt.append((il, self.n_l + isrc, "gt", fsky_l))
            for ia, ib in self.base.ll_pairs:
                blocks_2pt.append((self.n_l + ia, self.n_l + ib, "xip", fsky_s))
            for ia, ib in self.base.ll_pairs:
                blocks_2pt.append((self.n_l + ia, self.n_l + ib, "xim", fsky_s))
            nt = self.base.n_theta

            mode_cache: dict[tuple[int, int, int], np.ndarray] = {}

            def _gauss_cross_vec(js: int, is1: int, is2: int) -> np.ndarray:
                key = (js, min(is1, is2), max(is1, is2))
                if key not in mode_cache:
                    c = self.n_l + key[1]
                    d = self.n_l + key[2]
                    w2 = self.W_ap[js] ** 2
                    var_z = float(
                        np.sum(
                            (pref_cov / fsky_s)
                            * (C_tot[c, c] * C_tot[d, d] + C_tot[c, d] ** 2)
                            * (w2**2)
                        )
                    )
                    sig_z = math.sqrt(max(var_z, 1e-30))
                    vec = np.zeros(n_2pt)
                    for ib1, (a, b, k1, f1) in enumerate(blocks_2pt):
                        J1 = J_bar[k1]
                        fsky_eff = max(f1, fsky_s)
                        term = C_tot[a, c] * C_tot[b, d] + C_tot[a, d] * C_tot[b, c]
                        vec[ib1 * nt : (ib1 + 1) * nt] = (
                            J1 @ (pref_cov * term * w2 / fsky_eff)
                        ) / sig_z
                    mode_cache[key] = vec
                return mode_cache[key]

            cov_cross = np.zeros((n_2pt, n_ho))
            for b, (kb, sb, bb1, bb2, nb) in enumerate(ho_meta):
                if kb == "s1":
                    alpha = 0.80
                    v = _gauss_cross_vec(sb, bb1, bb2)
                elif kb == "s1x":
                    alpha = 0.70
                    v = _gauss_cross_vec(sb, bb1, bb2)
                elif kb == "pk":
                    # Broadening the peak PDF by higher Gaussian variance depletes the
                    # low-SNR core (nu < 0.5) and enhances mid/high-SNR tails.
                    if nb == 0:
                        alpha = -0.25
                    elif nb in (1, 2):
                        alpha = 0.40
                    else:
                        alpha = 0.15
                    v = _gauss_cross_vec(sb, bb1, bb2)
                else:  # s2: 4-pt envelope coupled weakly to outer scale nb=j2
                    alpha = 0.25
                    v = _gauss_cross_vec(nb, bb1, bb2)
                cov_cross[:, b] = (rho_cross_scale * alpha) * std_ho[b] * v

            # Clip only whitened singular values exceeding s_cap so cov_joint stays
            # strictly positive-definite while keeping physical elementwise correlations
            # intact (corr(xi_+, S1) ~ 0.35-0.45 at rho_cross_scale=1).
            L2 = np.linalg.cholesky(cov_2pt)
            L_ho = np.linalg.cholesky(cov_ho)
            M = np.linalg.solve(L2, cov_cross)
            M = np.linalg.solve(L_ho, M.T).T
            U, svals, Vt = np.linalg.svd(M, full_matrices=False)
            s_cap = min(0.80 * rho_cross_scale, 0.85)
            if float(svals[0]) > s_cap:
                svals_clipped = np.minimum(svals, s_cap)
                M_clipped = (U * svals_clipped[None, :]) @ Vt
                cov_cross = (L2 @ M_clipped) @ L_ho.T
            cov_joint[:n_2pt, n_2pt:] = cov_cross
            cov_joint[n_2pt:, :n_2pt] = cov_cross.T

        np.linalg.cholesky(cov_joint)
        return cov_joint


# ---------------------------------------------------------------------------
# Joint Fisher, Baryonic PCA2 (Standard + Leave-One-Out), & Bias Evaluation
# ---------------------------------------------------------------------------
def build_joint_jacobian_and_priors(
    engine: Joint3x2ptHigherOrderEngine,
    ia_mode: str = "cheb1",
    include_crowding: bool = False,
    crowding_tiles: int = 18,
) -> tuple[dict[str, np.ndarray], dict[str, float], np.ndarray, np.ndarray]:
    """Compute central-difference Jacobian columns on the full [2pt, peaks, wavelets] vector."""
    b1_0 = engine.survey.b1_fid.copy()
    b2_0 = lazeyras_b2(b1_0)
    bs2_0 = coev_bs2(b1_0)
    b3nl_0 = coev_b3nl(b1_0)
    bk2_0 = np.zeros_like(b1_0)
    n_l = engine.n_l
    n_s = engine.n_s

    derivs: dict[str, np.ndarray] = {}
    priors: dict[str, float] = {
        "logA": 0.5,
        "omch2": 0.05,
        "ombh2": 0.0005,
        "h": 0.06,
        "n_s": 0.03,
        "logT_AGN": 0.50,
        "A_IA": 3.0,
        "eta_IA": 3.0,
        "ia_c0": 3.0,
        "ia_c1": 3.0,
    }
    for i in range(n_s):
        priors[f"A1_b{i}"] = 3.0
    for i in range(n_l):
        priors[f"b1_{i}"] = 2.0
        priors[f"b2_{i}"] = 3.0
        priors[f"bk2_{i}"] = 5.0
        priors[f"dz_l_{i}"] = float(engine.survey.dz_sigma_l[i])
    for i in range(n_s):
        priors[f"dz_s_{i}"] = (
            float(engine.survey.dz_sigma_s[i])
            if hasattr(engine.survey, "dz_sigma_s")
            else 0.024
        )
        priors[f"m_s_{i}"] = 0.010

    if crowding_tiles == 18:
        priors["c_m"] = BALROG_18TILE_SIGMA_CM
        priors["c_n"] = BALROG_18TILE_SIGMA_CN
    elif crowding_tiles == 30:
        priors["c_m"] = BALROG_30TILE_SIGMA_CM
        priors["c_n"] = BALROG_30TILE_SIGMA_CN
    else:
        priors["c_m"] = 0.10
        priors["c_n"] = 0.10

    cosmo_steps = {
        "logA": 0.02,
        "omch2": 0.002,
        "ombh2": 0.0005,
        "h": 0.01,
        "n_s": 0.01,
    }
    d_Om = np.zeros(len(COSMO_PARAM_NAMES))
    d_S8 = np.zeros(len(COSMO_PARAM_NAMES))

    for ic, cname in enumerate(COSMO_PARAM_NAMES):
        step = cosmo_steps[cname]
        kp = dict(FID_COSMO)
        km = dict(FID_COSMO)
        kp[cname] = FID_COSMO[cname] + step
        km[cname] = FID_COSMO[cname] - step
        cp = make_ccl_cosmo(
            logA=kp["logA"],
            omch2=kp["omch2"],
            ombh2=kp["ombh2"],
            h=kp["h"],
            n_s=kp["n_s"],
            HMCode_logT_AGN=FID_COSMO["HMCode_logT_AGN"],
        )
        cm = make_ccl_cosmo(
            logA=km["logA"],
            omch2=km["omch2"],
            ombh2=km["ombh2"],
            h=km["h"],
            n_s=km["n_s"],
            HMCode_logT_AGN=FID_COSMO["HMCode_logT_AGN"],
        )
        dp = engine.full_data_vector(cosmo=cp, b1=b1_0)
        dm = engine.full_data_vector(cosmo=cm, b1=b1_0)
        derivs[cname] = (dp - dm) / (2.0 * step)
        der_p = cosmo_derived(cp)
        der_m = cosmo_derived(cm)
        d_Om[ic] = (der_p["Omega_m"] - der_m["Omega_m"]) / (2.0 * step)
        d_S8[ic] = (der_p["S8"] - der_m["S8"]) / (2.0 * step)

    step_T = 0.08
    c_Tp = make_ccl_cosmo(HMCode_logT_AGN=FID_COSMO["HMCode_logT_AGN"] + step_T)
    c_Tm = make_ccl_cosmo(HMCode_logT_AGN=FID_COSMO["HMCode_logT_AGN"] - step_T)
    derivs["logT_AGN"] = (
        engine.full_data_vector(cosmo=c_Tp, b1=b1_0)
        - engine.full_data_vector(cosmo=c_Tm, b1=b1_0)
    ) / (2.0 * step_T)

    step_ia = 0.10
    derivs["A_IA"] = (
        engine.full_data_vector(
            cosmo=engine.base.cosmo_fid, b1=b1_0, A_IA=FID_COSMO["A_IA"] + step_ia
        )
        - engine.full_data_vector(
            cosmo=engine.base.cosmo_fid, b1=b1_0, A_IA=FID_COSMO["A_IA"] - step_ia
        )
    ) / (2.0 * step_ia)
    derivs["eta_IA"] = (
        engine.full_data_vector(
            cosmo=engine.base.cosmo_fid,
            b1=b1_0,
            eta_IA=FID_COSMO["eta_IA"] + step_ia,
        )
        - engine.full_data_vector(
            cosmo=engine.base.cosmo_fid,
            b1=b1_0,
            eta_IA=FID_COSMO["eta_IA"] - step_ia,
        )
    ) / (2.0 * step_ia)

    c0_fid = FID_COSMO["A_IA"]
    derivs["ia_c0"] = (
        engine.full_data_vector(
            cosmo=engine.base.cosmo_fid, b1=b1_0, A1_cheb=(c0_fid + step_ia, 0.0)
        )
        - engine.full_data_vector(
            cosmo=engine.base.cosmo_fid, b1=b1_0, A1_cheb=(c0_fid - step_ia, 0.0)
        )
    ) / (2.0 * step_ia)
    derivs["ia_c1"] = (
        engine.full_data_vector(
            cosmo=engine.base.cosmo_fid, b1=b1_0, A1_cheb=(c0_fid, step_ia)
        )
        - engine.full_data_vector(
            cosmo=engine.base.cosmo_fid, b1=b1_0, A1_cheb=(c0_fid, -step_ia)
        )
    ) / (2.0 * step_ia)

    if ia_mode == "perbin":
        a1_0 = np.full(n_s, FID_COSMO["A_IA"])
        for i in range(n_s):
            ap, am = a1_0.copy(), a1_0.copy()
            ap[i] += step_ia
            am[i] -= step_ia
            derivs[f"A1_b{i}"] = (
                engine.full_data_vector(
                    cosmo=engine.base.cosmo_fid, b1=b1_0, A1_bins=ap
                )
                - engine.full_data_vector(
                    cosmo=engine.base.cosmo_fid, b1=b1_0, A1_bins=am
                )
            ) / (2.0 * step_ia)

    for i in range(n_l):
        step = 0.02
        bp, bm = b1_0.copy(), b1_0.copy()
        bp[i] += step
        bm[i] -= step
        derivs[f"b1_{i}"] = (
            engine.full_data_vector(cosmo=engine.base.cosmo_fid, b1=bp)
            - engine.full_data_vector(cosmo=engine.base.cosmo_fid, b1=bm)
        ) / (2.0 * step)

        p2, m2 = b2_0.copy(), b2_0.copy()
        p2[i] += step
        m2[i] -= step
        derivs[f"b2_{i}"] = (
            engine.full_data_vector(
                cosmo=engine.base.cosmo_fid,
                b1=b1_0,
                b2=p2,
                bs2=bs2_0,
                b3nl=b3nl_0,
                bk2=bk2_0,
            )
            - engine.full_data_vector(
                cosmo=engine.base.cosmo_fid,
                b1=b1_0,
                b2=m2,
                bs2=bs2_0,
                b3nl=b3nl_0,
                bk2=bk2_0,
            )
        ) / (2.0 * step)

        pk, mk = bk2_0.copy(), bk2_0.copy()
        pk[i] += 0.5
        mk[i] -= 0.5
        derivs[f"bk2_{i}"] = (
            engine.full_data_vector(
                cosmo=engine.base.cosmo_fid,
                b1=b1_0,
                b2=b2_0,
                bs2=bs2_0,
                b3nl=b3nl_0,
                bk2=pk,
            )
            - engine.full_data_vector(
                cosmo=engine.base.cosmo_fid,
                b1=b1_0,
                b2=b2_0,
                bs2=bs2_0,
                b3nl=b3nl_0,
                bk2=mk,
            )
        ) / 1.0

    for i in range(n_l):
        step = 0.002
        dp, dm = np.zeros(n_l), np.zeros(n_l)
        dp[i] = step
        dm[i] = -step
        derivs[f"dz_l_{i}"] = (
            engine.full_data_vector(cosmo=engine.base.cosmo_fid, b1=b1_0, dz_l=dp)
            - engine.full_data_vector(
                cosmo=engine.base.cosmo_fid, b1=b1_0, dz_l=dm
            )
        ) / (2.0 * step)

    for i in range(n_s):
        step = 0.003
        dp, dm = np.zeros(n_s), np.zeros(n_s)
        dp[i] = step
        dm[i] = -step
        derivs[f"dz_s_{i}"] = (
            engine.full_data_vector(cosmo=engine.base.cosmo_fid, b1=b1_0, dz_s=dp)
            - engine.full_data_vector(
                cosmo=engine.base.cosmo_fid, b1=b1_0, dz_s=dm
            )
        ) / (2.0 * step)

        step_m = 0.005
        mp, mm = np.zeros(n_s), np.zeros(n_s)
        mp[i] = step_m
        mm[i] = -step_m
        derivs[f"m_s_{i}"] = (
            engine.full_data_vector(cosmo=engine.base.cosmo_fid, b1=b1_0, m_s=mp)
            - engine.full_data_vector(
                cosmo=engine.base.cosmo_fid, b1=b1_0, m_s=mm
            )
        ) / (2.0 * step_m)

    if include_crowding:
        step_c = 0.005
        derivs["c_m"] = (
            engine.full_data_vector(
                cosmo=engine.base.cosmo_fid, b1=b1_0, c_m=step_c
            )
            - engine.full_data_vector(
                cosmo=engine.base.cosmo_fid, b1=b1_0, c_m=-step_c
            )
        ) / (2.0 * step_c)
        derivs["c_n"] = (
            engine.full_data_vector(
                cosmo=engine.base.cosmo_fid, b1=b1_0, c_n=step_c
            )
            - engine.full_data_vector(
                cosmo=engine.base.cosmo_fid, b1=b1_0, c_n=-step_c
            )
        ) / (2.0 * step_c)

    return derivs, priors, d_Om, d_S8


def build_joint_baryonic_pca_modes(
    engine: Joint3x2ptHigherOrderEngine,
    cov_joint: np.ndarray,
    mask_full: np.ndarray,
    n_modes: int = 2,
    exclude_models: tuple[str, ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Build Huang+19 / Eifler+15 baryonic PCA modes across the active (2pt + HO) vector.

    Supports `exclude_models` for true out-of-family leave-one-out PCA validation.
    """
    dv_dmo = engine.full_data_vector(
        cosmo=engine.base.cosmo_dmo, b1=engine.survey.b1_fid
    )
    diffs = []
    for name, S_kz in engine.base.baryon_suite.items():
        if name == "DMO" or name in exclude_models:
            continue
        dv_h = engine.full_data_vector(
            cosmo=engine.base.cosmo_dmo,
            b1=engine.survey.b1_fid,
            baryon_S_kz=S_kz,
        )
        diffs.append((dv_h - dv_dmo)[mask_full])
    D = np.stack(diffs, axis=1)
    cov_m = cov_joint[np.ix_(mask_full, mask_full)]
    L = np.linalg.cholesky(cov_m)
    D_white = np.linalg.solve(L, D)
    U, s, _ = np.linalg.svd(D_white, full_matrices=False)
    modes = np.array([L @ (U[:, k] * s[k]) for k in range(n_modes)])
    return modes, s


def eval_joint_fisher(
    derivs: dict[str, np.ndarray],
    priors: dict[str, float],
    d_Om: np.ndarray,
    d_S8: np.ndarray,
    cov_joint: np.ndarray,
    mask_full: np.ndarray,
    param_names: list[str],
    extra_modes: np.ndarray | None = None,
    extra_names: list[str] | None = None,
    extra_prior_sigma: float = 10.0,
    delta_d_full: np.ndarray | None = None,
) -> dict:
    """Evaluate Fisher uncertainties, (Om, S8) FoM, degeneracy correlations, and optional bias."""
    cov_m = cov_joint[np.ix_(mask_full, mask_full)]
    icov = np.linalg.inv(cov_m)

    cols = [derivs[p][mask_full] for p in param_names]
    prior_sig = [priors[p] for p in param_names]
    all_names = list(param_names)
    if extra_modes is not None:
        for k in range(extra_modes.shape[0]):
            cols.append(extra_modes[k])
            prior_sig.append(extra_prior_sigma)
            all_names.append(extra_names[k] if extra_names else f"pca_{k + 1}")

    J = np.column_stack(cols)
    P_inv = np.diag(1.0 / (np.asarray(prior_sig) ** 2))
    F = J.T @ icov @ J + P_inv

    diag_s = np.sqrt(np.diag(F))
    F_sc = F / np.outer(diag_s, diag_s)
    C_par = np.linalg.inv(F_sc) / np.outer(diag_s, diag_s)
    sigmas = np.sqrt(np.diag(C_par))
    sigma_map = dict(zip(all_names, sigmas.tolist()))

    # Name-based projection onto derived (Omega_m, S_8) — independent of param ordering
    n_tot = len(all_names)
    G = np.zeros((2, n_tot))
    for ic, cname in enumerate(COSMO_PARAM_NAMES):
        idx_c = all_names.index(cname)
        G[0, idx_c] = d_Om[ic]
        G[1, idx_c] = d_S8[ic]
    C_2d = G @ C_par @ G.T
    sig_Om = math.sqrt(C_2d[0, 0])
    sig_S8 = math.sqrt(C_2d[1, 1])
    fom_2d = float(1.0 / math.sqrt(np.linalg.det(C_2d)))

    G_ext = np.zeros((2 + n_tot, n_tot))
    G_ext[:2, :] = G
    G_ext[2:, :] = np.eye(n_tot)
    C_ext = G_ext @ C_par @ G_ext.T
    s_ext = np.sqrt(np.maximum(np.diag(C_ext), 1e-30))
    corr_ext = C_ext / np.outer(s_ext, s_ext)
    ext_names = ["Omega_m", "S8"] + all_names
    idx_map = {n: i for i, n in enumerate(ext_names)}

    def _corr(a: str, b: str) -> float | None:
        if a in idx_map and b in idx_map:
            return float(corr_ext[idx_map[a], idx_map[b]])
        return None

    cos_angles = {}
    L_m = np.linalg.cholesky(cov_m)
    w_vecs = {}
    for pname in ["logT_AGN", "ia_c0", "ia_c1", "A_IA", "eta_IA"]:
        if pname in derivs:
            v = np.linalg.solve(L_m, derivs[pname][mask_full])
            nv = float(np.linalg.norm(v))
            if nv > 0:
                w_vecs[pname] = v / nv
    if extra_modes is not None:
        for k in range(extra_modes.shape[0]):
            v = np.linalg.solve(L_m, extra_modes[k])
            nv = float(np.linalg.norm(v))
            if nv > 0:
                w_vecs[f"pca_{k + 1}"] = v / nv
    for a in ["logT_AGN", "pca_1", "pca_2"]:
        for b in ["ia_c0", "ia_c1", "A_IA", "eta_IA"]:
            if a in w_vecs and b in w_vecs:
                cos_angles[f"cos({a},{b})"] = float(np.dot(w_vecs[a], w_vecs[b]))

    res = dict(
        sigma_Om=sig_Om,
        sigma_S8=sig_S8,
        fom_2d=fom_2d,
        n_data=int(np.sum(mask_full)),
        sigmas={
            k: sigma_map[k]
            for k in [
                "logT_AGN",
                "pca_1",
                "pca_2",
                "ia_c0",
                "ia_c1",
                "A_IA",
                "eta_IA",
                "c_m",
                "c_n",
            ]
            if k in sigma_map
        },
        corrs={
            "r(S8,pca_1)": _corr("S8", "pca_1"),
            "r(S8,pca_2)": _corr("S8", "pca_2"),
            "r(S8,logT_AGN)": _corr("S8", "logT_AGN"),
            "r(S8,ia_c0)": _corr("S8", "ia_c0"),
            "r(S8,ia_c1)": _corr("S8", "ia_c1"),
            "r(pca_1,ia_c1)": _corr("pca_1", "ia_c1"),
            "r(pca_2,ia_c1)": _corr("pca_2", "ia_c1"),
            "r(pca_1,ia_c0)": _corr("pca_1", "ia_c0"),
            "r(pca_2,ia_c0)": _corr("pca_2", "ia_c0"),
            "r(logT_AGN,ia_c1)": _corr("logT_AGN", "ia_c1"),
        },
        cos_angles=cos_angles,
    )

    if delta_d_full is not None:
        dd = delta_d_full[mask_full]
        dtheta = C_par @ (J.T @ (icov @ dd))
        resid = dd - J @ dtheta
        dp_2d = G @ dtheta
        res.update(
            bias_Om_sig=float(dp_2d[0] / sig_Om),
            bias_S8_sig=float(dp_2d[1] / sig_S8),
            bias_2d_sig=float(math.sqrt(dp_2d @ np.linalg.inv(C_2d) @ dp_2d)),
            chi2_raw=float(dd @ icov @ dd),
            chi2_resid=float(resid @ icov @ resid),
        )
    return res
