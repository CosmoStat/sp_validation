"""Forward model and exact joint covariance for UNIONS 3x2pt + Clusters (N + WL + w_cg + w_cc).

All 2-point angular spectra (gg, g-gamma, gamma-gamma, c-g, c-c) are computed in harmonic
space with pyccl so that the multi-tracer Gaussian Knox + SSC covariance is exact,
positive-definite, and free of mode double-counting. Cluster counts N(lambda, z) use
Tinker08 HMF + Tinker10 halo bias (matching capish) integrated over the exact log-normal +
Poisson richness-mass relation. Cluster weak lensing DeltaSigma(R) on R in [1, 5] Mpc uses
exact analytic NFW 1-halo + linear 2-halo profiles weighted by the UNIONS v2.0.0 source
bins so that source photo-z (dz_s) and shear calibration (m_s) nuisances are shared.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.integrate import trapezoid
from scipy.special import erf, jv, j1

import pyccl as ccl

from .config import (
    ARCMIN2_PER_SR,
    C_KM_S,
    ClusterScalingParams,
    ClusterSurveySpec,
    FULL_SKY_DEG2,
    FiducialCosmology,
    LensBin,
    SourceBin,
)

# Check once whether CAMB is available for pyccl
try:
    import camb  # noqa: F401
    _TRANSFER_FN = "boltzmann_camb"
except ImportError:
    _TRANSFER_FN = "eisenstein_hu"


# Gravitational constant in (Mpc / M_sun) * (km/s)^2
G_MPC_MSUN_KMS2 = 4.30091727003628e-9


def build_ccl_cosmology(cosmo_params: dict[str, float]) -> ccl.Cosmology:
    """Construct a pyccl Cosmology with HMCode2020 baryonic feedback (when CAMB is available)."""
    om = float(cosmo_params["omega_m"])
    s8 = float(cosmo_params["S_8"])
    h = float(cosmo_params["h"])
    ns = float(cosmo_params["n_s"])
    ob = float(cosmo_params["omega_b"])
    w0 = float(cosmo_params.get("w0", -1.0))
    log10_T_AGN = float(cosmo_params.get("log10_T_AGN", 7.8))
    sigma8 = s8 / np.sqrt(om / 0.3)
    oc = om - ob
    if _TRANSFER_FN == "boltzmann_camb":
        return ccl.Cosmology(
            Omega_c=oc,
            Omega_b=ob,
            h=h,
            sigma8=sigma8,
            n_s=ns,
            w0=w0,
            wa=0.0,
            transfer_function="boltzmann_camb",
            matter_power_spectrum="camb",
            extra_parameters={
                "camb": {
                    "halofit_version": "mead2020_feedback",
                    "HMCode_logT_AGN": log10_T_AGN,
                }
            },
        )
    return ccl.Cosmology(
        Omega_c=oc,
        Omega_b=ob,
        h=h,
        sigma8=sigma8,
        n_s=ns,
        w0=w0,
        wa=0.0,
        transfer_function=_TRANSFER_FN,
        matter_power_spectrum="halofit",
    )


def shift_nz(z: np.ndarray, nz: np.ndarray, dz: float) -> np.ndarray:
    """Shift n(z) -> n(z - dz), zeroing z <= 0 and renormalizing."""
    if abs(dz) < 1e-12:
        return nz
    shifted = np.interp(z - dz, z, nz, left=0.0, right=0.0)
    shifted = np.maximum(shifted, 0.0)
    norm = trapezoid(shifted, z)
    return shifted / norm if norm > 0 else nz


def nfw_delta_sigma_analytic(
    R_mpc: np.ndarray,
    M200m: np.ndarray,
    z: float,
    cosmo: ccl.Cosmology,
) -> np.ndarray:
    """Exact analytic Wright & Brainerd (2000) NFW excess surface density DeltaSigma(R).

    Parameters
    ----------
    R_mpc : (nR,) physical transverse radius in Mpc
    M200m : (nM,) halo mass M_200m in M_sun
    z     : redshift
    cosmo : pyccl Cosmology

    Returns
    -------
    ds : (nM, nR) DeltaSigma in M_sun / pc^2 (physical)
    """
    a = 1.0 / (1.0 + z)
    # Physical mean matter density rho_m(z) in M_sun / Mpc^3
    rho_m0 = ccl.physical_constants.RHO_CRITICAL * cosmo["Omega_m"] * cosmo["h"] ** 2
    rho_m_phys = rho_m0 / (a**3)
    # R_200m physical [Mpc]
    r200m = (3.0 * M200m / (4.0 * np.pi * 200.0 * rho_m_phys)) ** (1.0 / 3.0)

    # Duffy et al. (2008) concentration-mass relation for 200m (full sample)
    # c_200m = 10.14 * (M / (2e12 / h))^-0.081 * (1+z)^-1.01
    M_piv_c = 2.0e12 / cosmo["h"]
    c200 = 10.14 * (M200m / M_piv_c) ** (-0.081) * (1.0 + z) ** (-1.01)
    r_s = r200m / c200  # (nM,) physical Mpc

    # Characteristic density delta_c * rho_m * r_s [M_sun / Mpc^2]
    f_c = np.log(1.0 + c200) - c200 / (1.0 + c200)
    delta_c = (200.0 / 3.0) * (c200**3) / f_c
    pref = 2.0 * r_s * delta_c * rho_m_phys  # (nM,) M_sun / Mpc^2

    # Dimensionless radius x = R / r_s, shape (nM, nR)
    x = R_mpc[None, :] / r_s[:, None]
    g = np.empty_like(x)

    m_lt = x < 0.999
    m_gt = x > 1.001
    m_eq = ~(m_lt | m_gt)

    if np.any(m_lt):
        xl = x[m_lt]
        sq = np.sqrt(1.0 - xl**2)
        acosh_term = np.arctanh(np.sqrt((1.0 - xl) / (1.0 + xl)))
        term1 = (8.0 * acosh_term) / (xl**2 * sq)
        term2 = (4.0 / xl**2) * np.log(xl / 2.0)
        term3 = -2.0 / (xl**2 - 1.0)
        term4 = (4.0 * acosh_term) / ((xl**2 - 1.0) * sq)
        g[m_lt] = 0.5 * (term1 + term2 + term3 + term4)

    if np.any(m_gt):
        xg = x[m_gt]
        sq = np.sqrt(xg**2 - 1.0)
        atan_term = np.arctan(np.sqrt((xg - 1.0) / (xg + 1.0)))
        term1 = (8.0 * atan_term) / (xg**2 * sq)
        term2 = (4.0 / xg**2) * np.log(xg / 2.0)
        term3 = -2.0 / (xg**2 - 1.0)
        term4 = (4.0 * atan_term) / ((xg**2 - 1.0) ** 1.5)
        g[m_gt] = 0.5 * (term1 + term2 + term3 + term4)

    if np.any(m_eq):
        # Smooth Taylor limit at x = 1: g(1) = 0.5 * (10/3 + 4 ln(1/2))
        g[m_eq] = 0.5 * (10.0 / 3.0 + 4.0 * np.log(0.5))

    # Convert M_sun / Mpc^2 -> M_sun / pc^2 (factor 1e-12)
    return (pref[:, None] * g) * 1.0e-12


def two_halo_delta_sigma_unit(
    R_mpc: np.ndarray,
    z: float,
    cosmo: ccl.Cosmology,
) -> np.ndarray:
    """Unit-bias 2-halo excess surface density DeltaSigma_2h(R) / b_h in M_sun / pc^2 (physical)."""
    a = 1.0 / (1.0 + z)
    rho_m0 = ccl.physical_constants.RHO_CRITICAL * cosmo["Omega_m"] * cosmo["h"] ** 2
    # Convert physical R to comoving R_com = (1+z) R_phys
    R_com = R_mpc * (1.0 + z)
    k = np.geomspace(1e-4, 10.0, 400)  # comoving Mpc^-1
    pk = ccl.linear_matter_power(cosmo, k, a)  # comoving Mpc^3
    # DeltaSigma_2h,com(R_com) = rho_m0 * int (k dk / 2pi) P_lin(k, z) J_2(k R_com)
    # Physical DeltaSigma_phys(R_phys) = (1+z)^2 * DeltaSigma_com(R_com)
    j2 = jv(2, k[:, None] * R_com[None, :])
    integrand = (k[:, None] / (2.0 * np.pi)) * pk[:, None] * j2
    ds_com = rho_m0 * trapezoid(integrand, k, axis=0)  # M_sun / Mpc^2 comoving
    ds_phys = ds_com * ((1.0 + z) ** 2) * 1.0e-12  # M_sun / pc^2 physical
    return ds_phys


@dataclass
class BlockSlice:
    """Index range and metadata for one observable block in the joint data vector."""

    name: str
    probe: str  # "gg", "g_gamma", "gamma_gamma", "N", "wl", "wcg", "wcc"
    start: int
    stop: int


class JointCluster3x2ptModel:
    """Unified theory & covariance model for UNIONS 3x2pt + Clusters (N + WL + w_cg + w_cc)."""

    def __init__(
        self,
        source_bins: list[SourceBin],
        lens_bins: list[LensBin],
        cluster_spec: ClusterSurveySpec,
        source_dz_cov: np.ndarray,
        shear_area_deg2: float = 4582.4,
        lens_area_deg2: float = 4099.28437790503,
        n_ell: int = 20,
        ell_min: float = 20.0,
        ell_max: float = 1600.0,
        shear_ell_min: float = 100.0,
        kmax_gg_h: float = 0.10,
        kmax_ggamma_h: float = 0.10,
        include_cross_gg: bool = True,
        include_wcc: bool = True,
    ) -> None:
        self.source_bins = source_bins
        self.lens_bins = lens_bins
        self.cluster_spec = cluster_spec
        self.source_dz_cov = source_dz_cov
        self.shear_area_deg2 = shear_area_deg2
        self.lens_area_deg2 = lens_area_deg2
        self.f_sky_shear = shear_area_deg2 / FULL_SKY_DEG2
        self.f_sky_lens = lens_area_deg2 / FULL_SKY_DEG2
        self.f_sky_cluster = cluster_spec.f_sky

        self.ell_edges = np.geomspace(ell_min, ell_max, n_ell + 1)
        self.ell = np.sqrt(self.ell_edges[:-1] * self.ell_edges[1:])
        self.d_ell = np.diff(self.ell_edges)
        self.shear_ell_min = shear_ell_min
        self.kmax_gg_h = kmax_gg_h
        self.kmax_ggamma_h = kmax_ggamma_h
        self.include_cross_gg = include_cross_gg
        self.include_wcc = include_wcc

        # Mass grid for cluster HMF/bias/WL integration
        self.lnM_grid = np.linspace(np.log(1.0e13), np.log(6.0e15), 85)
        self.M_grid = np.exp(self.lnM_grid)
        self.hmf = ccl.halos.MassFuncTinker08(mass_def="200m")
        self.hbf = ccl.halos.HaloBiasTinker10(mass_def="200m")

        # Pre-compute fiducial scale-cut masks & data-vector layout
        fid_cosmo = build_ccl_cosmology(FiducialCosmology().as_dict())
        self._init_layout(fid_cosmo)

    def _init_layout(self, fid_cosmo: ccl.Cosmology) -> None:
        """Fix scale-cut ell masks and pair lists at fiducial cosmology."""
        h = fid_cosmo["h"]
        n_l = len(self.lens_bins)
        n_s = len(self.source_bins)
        n_cz = self.cluster_spec.n_z
        n_cl = self.cluster_spec.n_lam

        # Comoving distances at bin mean redshifts
        self.chi_lens = np.array(
            [ccl.comoving_radial_distance(fid_cosmo, 1.0 / (1.0 + lb.z_mean)) for lb in self.lens_bins]
        )
        z_c_mids = 0.5 * (np.asarray(self.cluster_spec.z_edges[:-1]) + np.asarray(self.cluster_spec.z_edges[1:]))
        self.z_c_mids = z_c_mids
        self.chi_cluster = np.array([ccl.comoving_radial_distance(fid_cosmo, 1.0 / (1.0 + zc)) for zc in z_c_mids])

        # 1. gg pairs (auto + optional |i-j|==1 cross-bins)
        self.gg_pairs: list[tuple[int, int, np.ndarray]] = []
        for i in range(n_l):
            for j in range(i, n_l):
                if j != i and (not self.include_cross_gg or abs(i - j) > 1):
                    continue
                chi_min = min(self.chi_lens[i], self.chi_lens[j])
                lmax = self.kmax_gg_h * h * chi_min
                mask = (self.ell >= 20.0) & (self.ell <= lmax)
                if np.any(mask):
                    self.gg_pairs.append((i, j, mask))

        # 2. g_gamma pairs (lens in front of source: z_l_mean < z_s_mean)
        self.ggamma_pairs: list[tuple[int, int, np.ndarray]] = []
        for i in range(n_l):
            lmax = self.kmax_ggamma_h * h * self.chi_lens[i]
            mask = (self.ell >= 20.0) & (self.ell <= lmax)
            if not np.any(mask):
                continue
            for j in range(n_s):
                if self.lens_bins[i].z_mean < self.source_bins[j].z_mean - 0.05:
                    self.ggamma_pairs.append((i, j, mask))

        # 3. gamma_gamma pairs (all i <= j)
        self.shear_mask = self.ell >= self.shear_ell_min
        self.shear_pairs: list[tuple[int, int, np.ndarray]] = [
            (i, j, self.shear_mask) for i in range(n_s) for j in range(i, n_s)
        ]

        # 4. Cluster-galaxy (w_cg) pairs: keep overlapping (z_c, lens_bin) pairs
        self.wcg_pairs: list[tuple[int, int, int, np.ndarray]] = []  # (iz_c, ilam_c, ilens, mask)
        for iz in range(n_cz):
            zlo_c, zhi_c = self.cluster_spec.z_edges[iz], self.cluster_spec.z_edges[iz + 1]
            # Scale cut: physical r_p > r_p_min_wcg_mpc => comoving R_com = (1+z)*r_p_min
            # ell_max = chi(z) / ((1+z) * r_p_min)
            lmax_c = self.chi_cluster[iz] / ((1.0 + z_c_mids[iz]) * self.cluster_spec.r_p_min_wcg_mpc)
            mask = (self.ell >= self.cluster_spec.ell_min_wcg) & (self.ell <= lmax_c)
            if not np.any(mask):
                continue
            for ilens, lb in enumerate(self.lens_bins):
                # Check redshift overlap between cluster bin and lens bin
                overlap = min(zhi_c, lb.z_max) - max(zlo_c, lb.z_min)
                if overlap > 0.02:
                    for ilam in range(n_cl):
                        self.wcg_pairs.append((iz, ilam, ilens, mask))

        # 5. Cluster auto-clustering (w_cc) pairs: same (iz, ilam) bin
        self.wcc_pairs: list[tuple[int, int, np.ndarray]] = []
        if self.include_wcc:
            for iz in range(n_cz):
                lmax_c = self.chi_cluster[iz] / ((1.0 + z_c_mids[iz]) * self.cluster_spec.r_p_min_wcg_mpc)
                mask = (self.ell >= self.cluster_spec.ell_min_wcg) & (self.ell <= lmax_c)
                if not np.any(mask):
                    continue
                for ilam in range(n_cl):
                    self.wcc_pairs.append((iz, ilam, mask))

        # Record exact block slices in the concatenated data vector
        idx = 0
        self.blocks: dict[str, BlockSlice] = {}

        def _add_block(name: str, probe: str, count: int) -> None:
            nonlocal idx
            self.blocks[name] = BlockSlice(name, probe, idx, idx + count)
            idx += count

        _add_block("gg", "gg", sum(int(np.sum(m)) for _, _, m in self.gg_pairs))
        _add_block("g_gamma", "g_gamma", sum(int(np.sum(m)) for _, _, m in self.ggamma_pairs))
        _add_block("gamma_gamma", "gamma_gamma", sum(int(np.sum(m)) for _, _, m in self.shear_pairs))
        _add_block("N", "N", n_cz * n_cl)
        _add_block("wl", "wl", n_cz * n_cl * len(self.cluster_spec.R_wl_centers_mpc))
        _add_block("wcg", "wcg", sum(int(np.sum(m)) for _, _, _, m in self.wcg_pairs))
        if self.include_wcc:
            _add_block("wcc", "wcc", sum(int(np.sum(m)) for _, _, m in self.wcc_pairs))
        self.n_data = idx

    def default_params(self) -> dict[str, float]:
        """Return full fiducial parameter dictionary."""
        p: dict[str, float] = {}
        p.update(FiducialCosmology().as_dict())
        p["A_IA"] = 0.83
        p["eta_IA"] = 0.0
        for i in range(len(self.source_bins)):
            p[f"dz_s{i+1}"] = 0.0
            p[f"m_s{i+1}"] = 0.0
        for i, lb in enumerate(self.lens_bins):
            p[f"b_g{i+1}"] = lb.b1
            p[f"dz_l{i+1}"] = 0.0
        p.update(ClusterScalingParams().as_dict())
        return p

    def _compute_cluster_quantities(
        self,
        cosmo: ccl.Cosmology,
        params: dict[str, float],
    ) -> dict[str, np.ndarray]:
        """Compute cluster counts N[iz, ilam], mean halo bias b_c[iz, ilam],
        observed bias b_c_obs[iz, ilam], n_c(z) kernels, and stacked WL DeltaSigma[iz, ilam, iR].
        """
        cs = self.cluster_spec
        n_cz, n_cl = cs.n_z, cs.n_lam
        R_wl = cs.R_wl_centers_mpc
        n_R = len(R_wl)

        ln_lam0 = params["ln_lambda0"]
        alpha_M = params["alpha_M"]
        gamma_z = params["gamma_z"]
        sigma_int = params["sigma_int"]
        b_sel0 = params["b_sel0"]
        alpha_sel = params["alpha_sel"]
        beta_sel = params.get("beta_sel", 0.0)
        dz_c = params.get("dz_c", 0.0)
        A_WL = params["A_WL"]

        M_piv = ClusterScalingParams.M_piv
        z_piv = ClusterScalingParams.z_piv
        lam_piv = ClusterScalingParams.lambda_piv

        lnM = self.lnM_grid
        M = self.M_grid
        ln_M_ratio = np.log(M / M_piv)
        ln_lam_edges = np.log(np.asarray(cs.lambda_edges, dtype=float))
        lam_mids = np.sqrt(np.asarray(cs.lambda_edges[:-1]) * np.asarray(cs.lambda_edges[1:]))

        N_counts = np.zeros((n_cz, n_cl))
        b_halo_mean = np.zeros((n_cz, n_cl))
        b_obs_mean = np.zeros((n_cz, n_cl))
        M_mean = np.zeros((n_cz, n_cl))
        ds_obs = np.zeros((n_cz, n_cl, n_R))

        # Common z-grid for cluster redshift kernels
        z_kernel_grid = np.linspace(0.01, 1.4, 280)
        nc_kernels = np.zeros((n_cz, n_cl, len(z_kernel_grid)))

        # Pre-compute UNIONS source Sigma_crit^-1 calibration factor per cluster z-bin
        # (couples cluster WL to source dz_s and m_s!)
        wl_source_cal = self._compute_cluster_wl_source_calibration(cosmo, params)

        for iz in range(n_cz):
            zlo, zhi = cs.z_edges[iz], cs.z_edges[iz + 1]
            z_sub = np.linspace(zlo, zhi, 10)
            z_mid = 0.5 * (zlo + zhi)
            a_sub = 1.0 / (1.0 + z_sub)

            # Comoving volume element dV / (dz dOmega) = c * chi^2 / H(z) [Mpc^3 / sr]
            chi_sub = ccl.comoving_radial_distance(cosmo, a_sub)
            hz_sub = cosmo["h"] * 100.0 * ccl.h_over_h0(cosmo, a_sub)
            dV_dz_dOmega = (C_KM_S / hz_sub) * (chi_sub**2)  # (n_sub,)

            # HMF dn / dlnM = dn/dlog10M / ln(10) [Mpc^-3] and halo bias b(M, z)
            dndlnM = np.array([self.hmf(cosmo, M, a) / np.log(10.0) for a in a_sub])  # (n_sub, nM)
            bM = np.array([self.hbf(cosmo, M, a) for a in a_sub])  # (n_sub, nM)

            # Richness-mass relation on (n_sub, nM)
            mu = ln_lam0 + alpha_M * ln_M_ratio[None, :] + gamma_z * np.log((1.0 + z_sub[:, None]) / (1.0 + z_piv))
            sig_tot = np.sqrt(sigma_int**2 + np.exp(-np.clip(mu, -5.0, 10.0)))

            # 1-halo NFW & 2-halo unit profiles at bin mid-redshift z_mid
            ds_1h_M = nfw_delta_sigma_analytic(R_wl, M, z_mid, cosmo)  # (nM, nR)
            ds_2h_unit = two_halo_delta_sigma_unit(R_wl, z_mid, cosmo)  # (nR,)

            for ilam in range(n_cl):
                x_hi = (ln_lam_edges[ilam + 1] - mu) / (np.sqrt(2.0) * sig_tot)
                x_lo = (ln_lam_edges[ilam] - mu) / (np.sqrt(2.0) * sig_tot)
                P_bin = 0.5 * (erf(x_hi) - erf(x_lo))  # (n_sub, nM)

                # Integrate over M first -> dN / (dz dOmega)
                w_zM = dndlnM * P_bin  # (n_sub, nM)
                dN_dz_dOmega = dV_dz_dOmega * trapezoid(w_zM, lnM, axis=1)
                N_val = cs.area_sr * trapezoid(dN_dz_dOmega, z_sub)
                N_counts[iz, ilam] = max(N_val, 1e-6)

                # Mass-and-z averaged halo bias & mean mass
                dNb_dz_dOmega = dV_dz_dOmega * trapezoid(w_zM * bM, lnM, axis=1)
                b_mean = (cs.area_sr * trapezoid(dNb_dz_dOmega, z_sub)) / N_counts[iz, ilam]
                b_halo_mean[iz, ilam] = b_mean

                b_sel = b_sel0 * ((lam_mids[ilam] / lam_piv) ** alpha_sel) * (((1.0 + z_mid) / (1.0 + z_piv)) ** beta_sel)
                b_obs_mean[iz, ilam] = b_sel * b_mean

                dNM_dz_dOmega = dV_dz_dOmega * trapezoid(w_zM * M[None, :], lnM, axis=1)
                M_mean[iz, ilam] = (cs.area_sr * trapezoid(dNM_dz_dOmega, z_sub)) / N_counts[iz, ilam]

                # Posterior mass distribution P(lnM | lambda_a, z_b) at z_mid
                w_M_mid = trapezoid(dV_dz_dOmega[:, None] * w_zM, z_sub, axis=0)
                norm_M = trapezoid(w_M_mid, lnM)
                if norm_M > 0:
                    p_lnM = w_M_mid / norm_M
                    ds_1h = trapezoid(p_lnM[:, None] * ds_1h_M, lnM, axis=0)
                else:
                    ds_1h = np.zeros(n_R)
                ds_2h = b_obs_mean[iz, ilam] * ds_2h_unit
                ds_obs[iz, ilam] = wl_source_cal[iz] * (A_WL * ds_1h + ds_2h)

                # Smooth cluster photo-z kernel n_c(z) on z_kernel_grid, with shift dz_c
                sig_zc = cs.cluster_z_scatter * (1.0 + z_mid)
                gauss = np.exp(-0.5 * (((z_kernel_grid[:, None] - dz_c) - z_sub[None, :]) / sig_zc) ** 2)
                nz_c = trapezoid(gauss * dN_dz_dOmega[None, :], z_sub, axis=1)
                norm_c = trapezoid(nz_c, z_kernel_grid)
                nc_kernels[iz, ilam] = nz_c / norm_c if norm_c > 0 else nz_c

        return {
            "N": N_counts,
            "b_halo": b_halo_mean,
            "b_obs": b_obs_mean,
            "M_mean": M_mean,
            "ds_obs": ds_obs,
            "z_kernel": z_kernel_grid,
            "nc_kernels": nc_kernels,
        }

    def _compute_cluster_wl_source_calibration(
        self,
        cosmo: ccl.Cosmology,
        params: dict[str, float],
    ) -> np.ndarray:
        """Compute the ratio of true-to-fiducial stacked lensing efficiency (1 + m_s) * <Sigma_crit^-1>
        weighted over UNIONS v2.0.0 background source bins for each cluster redshift bin.

        At fiducial params (m_s=0, dz_s=0), this equals 1.0 identically, while varying
        m_s or dz_s propagates exact multiplicative shear & source photo-z uncertainty
        from UNIONS v2.0.0 into cluster DeltaSigma(R).
        """
        cs = self.cluster_spec
        n_cz = cs.n_z

        def _inv_sigma_crit_weights(c_obj: ccl.Cosmology, p_dict: dict[str, float]) -> np.ndarray:
            eff = np.zeros(n_cz)
            for iz in range(n_cz):
                zc = 0.5 * (cs.z_edges[iz] + cs.z_edges[iz + 1])
                chi_l = ccl.comoving_radial_distance(c_obj, 1.0 / (1.0 + zc))
                dl = chi_l / (1.0 + zc)
                num = 0.0
                den = 0.0
                for isrc, sb in enumerate(self.source_bins):
                    if sb.z_mean <= zc + 0.10:
                        continue
                    dz_s = p_dict[f"dz_s{isrc+1}"]
                    m_s = p_dict[f"m_s{isrc+1}"]
                    nz_s = shift_nz(sb.z, sb.nz, dz_s)
                    mask_bg = sb.z > zc + 0.05
                    if not np.any(mask_bg):
                        continue
                    zs = sb.z[mask_bg]
                    chi_s = ccl.comoving_radial_distance(c_obj, 1.0 / (1.0 + zs))
                    # Sigma_crit^-1 = (4 pi G / c^2) * D_l * (chi_s - chi_l) / chi_s * (1+z_l)
                    # Here we only need the relative sensitivity across parameters; constants cancel
                    sc_inv = dl * (1.0 + zc) * np.maximum(chi_s - chi_l, 0.0) / np.maximum(chi_s, 1e-6)
                    avg_sc_inv = trapezoid(nz_s[mask_bg] * sc_inv, zs)
                    # Optimal inverse-variance weight w_s ~ n_eff / sigma_e^2
                    w_s = sb.n_eff / (sb.sigma_e**2)
                    num += w_s * (1.0 + m_s) * avg_sc_inv
                    den += w_s
                eff[iz] = num / den if den > 0 else 1.0
            return eff

        if not hasattr(self, "_fid_wl_eff"):
            fid_c = build_ccl_cosmology(FiducialCosmology().as_dict())
            self._fid_wl_eff = _inv_sigma_crit_weights(fid_c, self.default_params())
        cur_eff = _inv_sigma_crit_weights(cosmo, params)
        return cur_eff / np.maximum(self._fid_wl_eff, 1e-12)

    def compute_data_vector(
        self,
        params: dict[str, float],
        return_details: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict]:
        """Compute the full concatenated theory vector [gg, g_gamma, gamma_gamma, N, wl, wcg, (wcc)]."""
        cosmo = build_ccl_cosmology(params)
        n_l = len(self.lens_bins)
        n_s = len(self.source_bins)
        cs = self.cluster_spec

        # Build UNIONS source weak-lensing tracers (with NLA IA)
        A_IA = params["A_IA"]
        eta_IA = params["eta_IA"]
        z_ia_pivot = 0.62
        source_tracers = []
        for i, sb in enumerate(self.source_bins):
            nz_s = shift_nz(sb.z, sb.nz, params[f"dz_s{i+1}"])
            ia_bias = A_IA * ((1.0 + sb.z) / (1.0 + z_ia_pivot)) ** eta_IA
            tr = ccl.WeakLensingTracer(cosmo, dndz=(sb.z, nz_s), ia_bias=(sb.z, ia_bias))
            source_tracers.append(tr)

        # Build UNIONS lens galaxy tracers (with magnification bias)
        lens_tracers = []
        for i, lb in enumerate(self.lens_bins):
            nz_l = shift_nz(lb.z, lb.nz, params[f"dz_l{i+1}"])
            b_arr = np.full_like(lb.z, params[f"b_g{i+1}"])
            # ccl mag_bias expects s(z) where magnification amplitude is 5s - 2
            s_arr = np.full_like(lb.z, lb.mag_slope)
            tr = ccl.NumberCountsTracer(
                cosmo,
                has_rsd=False,
                dndz=(lb.z, nz_l),
                bias=(lb.z, b_arr),
                mag_bias=(lb.z, s_arr),
            )
            lens_tracers.append(tr)

        # Cluster quantities & tracers
        cl_q = self._compute_cluster_quantities(cosmo, params)
        z_ck = cl_q["z_kernel"]
        cluster_tracers: dict[tuple[int, int], ccl.Tracer] = {}
        for iz in range(cs.n_z):
            for ilam in range(cs.n_lam):
                b_c_arr = np.full_like(z_ck, cl_q["b_obs"][iz, ilam])
                cluster_tracers[(iz, ilam)] = ccl.NumberCountsTracer(
                    cosmo,
                    has_rsd=False,
                    dndz=(z_ck, cl_q["nc_kernels"][iz, ilam]),
                    bias=(z_ck, b_c_arr),
                )

        # Assemble data vector in exact block order
        parts: list[np.ndarray] = []

        # 1. gg
        gg_vals = []
        for i, j, mask in self.gg_pairs:
            cl = ccl.angular_cl(cosmo, lens_tracers[i], lens_tracers[j], self.ell[mask])
            gg_vals.append(cl)
        parts.append(np.concatenate(gg_vals) if gg_vals else np.array([]))

        # 2. g_gamma
        ggam_vals = []
        for i, j, mask in self.ggamma_pairs:
            m_j = params[f"m_s{j+1}"]
            cl = (1.0 + m_j) * ccl.angular_cl(cosmo, lens_tracers[i], source_tracers[j], self.ell[mask])
            ggam_vals.append(cl)
        parts.append(np.concatenate(ggam_vals) if ggam_vals else np.array([]))

        # 3. gamma_gamma
        shear_vals = []
        for i, j, mask in self.shear_pairs:
            m_i = params[f"m_s{i+1}"]
            m_j = params[f"m_s{j+1}"]
            cl = (1.0 + m_i) * (1.0 + m_j) * ccl.angular_cl(cosmo, source_tracers[i], source_tracers[j], self.ell[mask])
            shear_vals.append(cl)
        parts.append(np.concatenate(shear_vals) if shear_vals else np.array([]))

        # 4. Cluster counts N[iz, ilam]
        parts.append(cl_q["N"].ravel())

        # 5. Cluster WL DeltaSigma[iz, ilam, iR]
        parts.append(cl_q["ds_obs"].ravel())

        # 6. Cluster-galaxy cross-clustering C_ell^{cg}
        wcg_vals = []
        for iz, ilam, ilens, mask in self.wcg_pairs:
            cl = ccl.angular_cl(cosmo, cluster_tracers[(iz, ilam)], lens_tracers[ilens], self.ell[mask])
            wcg_vals.append(cl)
        parts.append(np.concatenate(wcg_vals) if wcg_vals else np.array([]))

        # 7. Cluster auto-clustering C_ell^{cc}
        if self.include_wcc:
            wcc_vals = []
            for iz, ilam, mask in self.wcc_pairs:
                cl = ccl.angular_cl(cosmo, cluster_tracers[(iz, ilam)], cluster_tracers[(iz, ilam)], self.ell[mask])
                wcc_vals.append(cl)
            parts.append(np.concatenate(wcc_vals) if wcc_vals else np.array([]))

        vec = np.concatenate(parts)
        assert len(vec) == self.n_data, f"Data vector length mismatch: {len(vec)} vs {self.n_data}"

        if return_details:
            details = {
                "cosmo": cosmo,
                "source_tracers": source_tracers,
                "lens_tracers": lens_tracers,
                "cluster_tracers": cluster_tracers,
                "cluster_quantities": cl_q,
            }
            return vec, details
        return vec

    def _build_ssc_shell_edges(self) -> np.ndarray:
        """Build contiguous SSC redshift shells spanning [0.02, 2.20] that include all cluster z_edges."""
        base_edges = [0.02, 0.12, 0.20, 0.35, 0.50, 0.65, 0.85, 1.05, 1.30, 1.65, 2.20]
        merged = sorted(set(base_edges) | set(float(z) for z in self.cluster_spec.z_edges))
        return np.asarray(merged, dtype=float)

    def _compute_radial_kernels(
        self,
        cosmo: ccl.Cosmology,
        params: dict[str, float],
        cl_q: dict[str, np.ndarray],
        z_fine: np.ndarray,
    ) -> list[np.ndarray]:
        """Compute true Limber radial kernels W_t(z) for all tracers (lens, source lensing, cluster)."""
        a_fine = 1.0 / (1.0 + z_fine)
        chi_fine = ccl.comoving_radial_distance(cosmo, a_fine)
        hz_fine = cosmo["h"] * 100.0 * ccl.h_over_h0(cosmo, a_fine)
        kernels: list[np.ndarray] = []

        # 1. Lens galaxy tracers: W_g(z) = n_g(z) * (H(z)/c)
        for i, lb in enumerate(self.lens_bins):
            nz_l = shift_nz(lb.z, lb.nz, params[f"dz_l{i+1}"])
            w = np.interp(z_fine, lb.z, nz_l, left=0.0, right=0.0) * (hz_fine / C_KM_S)
            kernels.append(np.maximum(w, 0.0))

        # 2. Source weak-lensing tracers: W_gamma(z) = lensing efficiency q_s(z)
        pref_wl = 1.5 * cosmo["Omega_m"] * ((cosmo["h"] * 100.0 / C_KM_S) ** 2)
        for i, sb in enumerate(self.source_bins):
            nz_s = shift_nz(sb.z, sb.nz, params[f"dz_s{i+1}"])
            nz_fine = np.interp(z_fine, sb.z, nz_s, left=0.0, right=0.0)
            norm = trapezoid(nz_fine, z_fine)
            if norm > 0:
                nz_fine /= norm
            q = np.zeros_like(z_fine)
            for iz_f in range(len(z_fine) - 1):
                chi_l = chi_fine[iz_f]
                chi_s = chi_fine[iz_f:]
                geom = np.maximum(chi_s - chi_l, 0.0) / np.maximum(chi_s, 1e-6)
                q[iz_f] = pref_wl * (1.0 + z_fine[iz_f]) * chi_l * trapezoid(nz_fine[iz_f:] * geom, z_fine[iz_f:])
            kernels.append(np.maximum(q, 0.0))

        # 3. Cluster tracers: W_c(z) = n_c(z) * (H(z)/c)
        z_ck = cl_q["z_kernel"]
        for iz in range(self.cluster_spec.n_z):
            for ilam in range(self.cluster_spec.n_lam):
                w = np.interp(z_fine, z_ck, cl_q["nc_kernels"][iz, ilam], left=0.0, right=0.0) * (hz_fine / C_KM_S)
                kernels.append(np.maximum(w, 0.0))

        return kernels

    def ssc_coverage_report(self, cov: np.ndarray) -> dict[str, dict[str, float]]:
        """Report fraction of each probe's data points with nonzero SSC and mean SSC variance share."""
        ssc_diag = getattr(self, "_last_cov_ssc_diag", np.zeros(self.n_data))
        tot_diag = np.diag(cov)
        out: dict[str, dict[str, float]] = {}
        for name, blk in self.blocks.items():
            sl = slice(blk.start, blk.stop)
            s_d = ssc_diag[sl]
            t_d = tot_diag[sl]
            frac_nonzero = float(np.mean(s_d > 0.0))
            mean_var_share = float(np.mean(s_d / np.maximum(t_d, 1e-30)))
            out[name] = {
                "n_points": int(blk.stop - blk.start),
                "frac_nonzero_ssc": frac_nonzero,
                "mean_ssc_var_share": mean_var_share,
            }
        return out

    def _compute_ssc_sigma2(self, cosmo: ccl.Cosmology, z_edges: np.ndarray, area_sr: float) -> np.ndarray:
        """Compute super-sample variance matrix sigma^2_SSC(z_a, z_b) for a spherical-cap footprint."""
        n_z = len(z_edges) - 1
        theta_s = np.sqrt(area_sr / np.pi)
        k_perp = np.geomspace(1e-4, 0.5, 250)
        sig2 = np.zeros((n_z, n_z))
        for i in range(n_z):
            zi = 0.5 * (z_edges[i] + z_edges[i + 1])
            chi_i = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + zi))
            ai = 1.0 / (1.0 + zi)
            pk_i = ccl.linear_matter_power(cosmo, k_perp, ai)
            # Cylindrical window W(k_perp * R_s) = 2 J_1(x) / x
            x_i = k_perp * chi_i * theta_s
            w_i = 2.0 * j1(x_i) / np.maximum(x_i, 1e-12)
            # Volume-averaged sigma^2 in shell [z_lo, z_hi]
            chi_lo = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + z_edges[i]))
            chi_hi = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + z_edges[i + 1]))
            L_i = max(chi_hi - chi_lo, 50.0)
            # Diagonal shell variance: (1 / L_i) * int (k_perp dk_perp / 2pi) P_lin(k_perp) W^2
            sig2[i, i] = (1.0 / L_i) * trapezoid((k_perp / (2.0 * np.pi)) * pk_i * (w_i**2), k_perp)
        return sig2

    def compute_covariance(self, params: dict[str, float]) -> np.ndarray:
        """Compute the exact joint covariance matrix across all probes.

        Includes:
        - Exact multi-tracer Gaussian Knox covariance for ALL 2-point angular spectra
          (gg, g_gamma, gamma_gamma, wcg, wcc), automatically capturing all cross-covariances
          between UNIONS 3x2pt and cluster-galaxy cross-clustering w_cg!
        - Poisson + Super-Sample Covariance (SSC) for cluster counts N(lambda, z).
        - Exact SSC cross-covariance between cluster counts N(lambda, z) and overlapping
          2-point spectra (gg, g_gamma, wcg, wcc), plus SSC within 3x2pt.
        - UNIONS v2.0.0 source shape noise + intrinsic cluster triaxiality scatter (radially
          correlated) + uncorrelated LSS variance for 1-halo cluster weak lensing DeltaSigma(R).
        """
        _vec, det = self.compute_data_vector(params, return_details=True)
        cosmo = det["cosmo"]
        source_tracers = det["source_tracers"]
        lens_tracers = det["lens_tracers"]
        cluster_tracers = det["cluster_tracers"]
        cl_q = det["cluster_quantities"]

        n_l = len(self.lens_bins)
        n_s = len(self.source_bins)
        cs = self.cluster_spec
        n_cz, n_cl = cs.n_z, cs.n_lam
        n_R = len(cs.R_wl_centers_mpc)

        # Build unified tracer registry for all 2pt spectra:
        # indices: 0..n_l-1 (lens), n_l..n_l+n_s-1 (source), n_l+n_s.. (clusters)
        all_tracers: list[ccl.Tracer] = []
        all_noise: list[float] = []
        tracer_z: list[float] = []

        for lb, tr in zip(self.lens_bins, lens_tracers):
            all_tracers.append(tr)
            all_noise.append(1.0 / lb.n_sr)
            tracer_z.append(lb.z_mean)

        for sb, tr in zip(self.source_bins, source_tracers):
            all_tracers.append(tr)
            all_noise.append((sb.sigma_e**2) / sb.n_sr)
            tracer_z.append(sb.z_mean)

        cluster_tid: dict[tuple[int, int], int] = {}
        for iz in range(n_cz):
            for ilam in range(n_cl):
                cluster_tid[(iz, ilam)] = len(all_tracers)
                all_tracers.append(cluster_tracers[(iz, ilam)])
                n_c_sr = max(cl_q["N"][iz, ilam], 1e-6) / cs.area_sr
                all_noise.append(1.0 / n_c_sr)
                tracer_z.append(float(self.z_c_mids[iz]))

        n_tr = len(all_tracers)
        n_ell = len(self.ell)

        # Compute full noisy C_tilde[t1, t2, i_ell] matrix across all tracers
        C_tilde = np.zeros((n_tr, n_tr, n_ell))
        for a in range(n_tr):
            for b in range(a, n_tr):
                cl_ab = ccl.angular_cl(cosmo, all_tracers[a], all_tracers[b], self.ell)
                if a == b:
                    cl_ab = cl_ab + all_noise[a]
                C_tilde[a, b] = cl_ab
                C_tilde[b, a] = cl_ab

        # Map every 2-point data-vector entry to (t1, t2, i_ell, f_sky)
        entries_2pt: list[tuple[int, int, int, int, float]] = []  # (dv_idx, t1, t2, i_ell, f_sky)

        def _register_block(block_name: str, pair_list: list, f_sky_blk: float) -> None:
            idx = self.blocks[block_name].start
            for item in pair_list:
                if block_name == "gg":
                    i, j, mask = item
                    t1, t2 = i, j
                elif block_name == "g_gamma":
                    i, j, mask = item
                    t1, t2 = i, n_l + j
                elif block_name == "gamma_gamma":
                    i, j, mask = item
                    t1, t2 = n_l + i, n_l + j
                elif block_name == "wcg":
                    iz, ilam, ilens, mask = item
                    t1, t2 = cluster_tid[(iz, ilam)], ilens
                elif block_name == "wcc":
                    iz, ilam, mask = item
                    t1 = t2 = cluster_tid[(iz, ilam)]
                else:
                    raise ValueError(block_name)
                for i_ell in np.where(mask)[0]:
                    entries_2pt.append((idx, t1, t2, int(i_ell), f_sky_blk))
                    idx += 1

        _register_block("gg", self.gg_pairs, self.f_sky_lens)
        _register_block("g_gamma", self.ggamma_pairs, self.f_sky_lens)
        _register_block("gamma_gamma", self.shear_pairs, self.f_sky_shear)
        _register_block("wcg", self.wcg_pairs, self.f_sky_cluster)
        if self.include_wcc:
            _register_block("wcc", self.wcc_pairs, self.f_sky_cluster)

        cov = np.zeros((self.n_data, self.n_data))

        # 1. Exact multi-tracer Gaussian Knox covariance (grouped by i_ell for speed)
        by_ell: dict[int, list[tuple[int, int, int, float]]] = {}
        for dv_idx, t1, t2, i_ell, f_s in entries_2pt:
            by_ell.setdefault(i_ell, []).append((dv_idx, t1, t2, f_s))

        for i_ell, items in by_ell.items():
            n_m = len(items)
            modes_base = (2.0 * self.ell[i_ell] + 1.0) * self.d_ell[i_ell]
            C_l = C_tilde[:, :, i_ell]
            for a_i in range(n_m):
                idx_a, t1, t2, fs_a = items[a_i]
                for b_i in range(a_i, n_m):
                    idx_b, t3, t4, fs_b = items[b_i]
                    # For overlapping surveys, cross-covariance scales with f_overlap / (f_a * f_b)
                    # Since lens/cluster footprint is a subset of shear footprint, f_overlap = min(fs_a, fs_b)
                    f_eff = max(fs_a, fs_b)
                    val = (C_l[t1, t3] * C_l[t2, t4] + C_l[t1, t4] * C_l[t2, t3]) / (modes_base * f_eff)
                    cov[idx_a, idx_b] = val
                    cov[idx_b, idx_a] = val

        # 2. Full continuous-kernel Super-Sample Covariance (SSC) across ALL redshift shells
        #    covering z in [0.02, 2.20] and containing the exact cluster redshift edges.
        #    Every 2-point spectrum (gg, g_gamma, gamma_gamma, wcg, wcc) receives exact
        #    Limber-kernel-weighted SSC across all shells, guaranteeing 100% coverage
        #    (including high-z shear S4 and all cross-redshift GGL pairs) and PSD by construction.
        z_shells = self._build_ssc_shell_edges()
        n_sh = len(z_shells) - 1
        sig2_ssc_sh = self._compute_ssc_sigma2(cosmo, z_shells, cs.area_sr)
        z_fine = np.linspace(0.01, 2.5, 500)
        W_tracers = self._compute_radial_kernels(cosmo, params, cl_q, z_fine)
        # Precompute Limber prefactor H(z) / (c chi^2) * P_lin(k_ref, z) on z_fine
        a_fine = 1.0 / (1.0 + z_fine)
        chi_fine = np.maximum(ccl.comoving_radial_distance(cosmo, a_fine), 1.0)
        hz_fine = cosmo["h"] * 100.0 * ccl.h_over_h0(cosmo, a_fine)
        # Use k_ref = 0.08 Mpc^-1 (shape of shell weights is nearly k-independent)
        pk_fine = np.array([ccl.linear_matter_power(cosmo, 0.08, a) for a in a_fine])
        limber_pref = (hz_fine / (C_KM_S * chi_fine**2)) * pk_fine

        # Precompute normalized shell weights w_shell[s, t1, t2] for all unique (t1, t2) pairs present
        unique_pairs = sorted({(min(t1, t2), max(t1, t2)) for _dv, t1, t2, _il, _fs in entries_2pt})
        shell_weights: dict[tuple[int, int], np.ndarray] = {}
        for t1, t2 in unique_pairs:
            integrand = limber_pref * W_tracers[t1] * W_tracers[t2]
            w_sh = np.zeros(n_sh)
            for s in range(n_sh):
                m_s = (z_fine >= z_shells[s]) & (z_fine <= z_shells[s + 1])
                if np.count_nonzero(m_s) >= 2:
                    w_sh[s] = trapezoid(integrand[m_s], z_fine[m_s])
            tot_w = float(np.sum(w_sh))
            if tot_w > 0:
                w_sh /= tot_w
            shell_weights[(t1, t2)] = w_sh

        # Map each cluster redshift bin iz to its matching shell index in z_shells
        cluster_shell_idx = []
        for iz in range(n_cz):
            z_mid_c = 0.5 * (cs.z_edges[iz] + cs.z_edges[iz + 1])
            s_idx = int(np.searchsorted(z_shells, z_mid_c) - 1)
            cluster_shell_idx.append(max(0, min(s_idx, n_sh - 1)))

        idx_N = self.blocks["N"].start
        N_flat = cl_q["N"].ravel()
        b_flat = cl_q["b_obs"].ravel()

        cov_ssc_only = np.zeros((self.n_data, self.n_data))
        for s in range(n_sh):
            r_vec = np.zeros(self.n_data)
            # Cluster counts whose redshift bin matches shell s: dN / d(delta_b) = b_c * N
            for iz in range(n_cz):
                if cluster_shell_idx[iz] == s:
                    for ilam in range(n_cl):
                        k_n = iz * n_cl + ilam
                        r_vec[idx_N + k_n] = b_flat[k_n] * N_flat[k_n]
            # Every 2-point spectrum weighted by its exact Limber fraction in shell s
            for dv_idx, t1, t2, i_ell, _fs in entries_2pt:
                pair_key = (min(t1, t2), max(t1, t2))
                w_s = shell_weights[pair_key][s]
                if w_s <= 0.0:
                    continue
                is_shear1 = (n_l <= t1 < n_l + n_s)
                is_shear2 = (n_l <= t2 < n_l + n_s)
                if is_shear1 and is_shear2:
                    resp = 2.0
                elif is_shear1 or is_shear2:
                    resp = 1.75
                else:
                    resp = 1.5
                c_sig = C_tilde[t1, t2, i_ell] - (all_noise[t1] if t1 == t2 else 0.0)
                r_vec[dv_idx] = w_s * resp * c_sig
            cov_ssc_only += sig2_ssc_sh[s, s] * np.outer(r_vec, r_vec)

        self._last_cov_ssc_diag = np.diag(cov_ssc_only).copy()
        cov += cov_ssc_only

        # Poisson shot noise on cluster counts diagonal
        for k_n in range(n_cz * n_cl):
            cov[idx_N + k_n, idx_N + k_n] += max(N_flat[k_n], 1.0)

        # 3. Cluster weak lensing DeltaSigma(R; iz, ilam) covariance
        idx_wl = self.blocks["wl"].start
        R_edges = np.asarray(cs.R_wl_edges_mpc, dtype=float)
        R_mids = cs.R_wl_centers_mpc
        # Radial correlation matrix for intrinsic cluster triaxiality/concentration scatter
        logR = np.log(R_mids)
        corr_int = np.exp(-0.5 * ((logR[:, None] - logR[None, :]) / 1.2) ** 2)

        for iz in range(n_cz):
            zc = float(self.z_c_mids[iz])
            chi_l = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + zc))
            dl = chi_l / (1.0 + zc)  # physical angular diameter distance [Mpc]

            # Effective inverse-variance background source density & Sigma_crit for UNIONS v2.0.0
            # Var(DeltaSigma)_shape = 1 / [N_cl * Area_annulus_phys * sum_s (n_eff_s_phys / (sigma_e_s * Sigma_crit_s)^2)]
            inv_var_per_mpc2 = 0.0
            for isrc, sb in enumerate(self.source_bins):
                if sb.z_mean <= zc + 0.10:
                    continue
                mask_bg = sb.z > zc + 0.05
                zs = sb.z[mask_bg]
                chi_s = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + zs))
                # Physical Sigma_crit^-1 in pc^2 / M_sun
                # 4 pi G / c^2 = 4 pi * 4.3009e-9 / (299792.458)^2 = 6.013e-19 Mpc / M_sun
                # Wait: Sigma_crit [M_sun / Mpc^2] = c^2 / (4 pi G) * D_s / (D_l * D_ls)
                # Using comoving distances in flat universe: D_l * D_ls / D_s = (chi_l / (1+zc)) * (chi_s - chi_l) / chi_s
                # So Sigma_crit^-1 [Mpc^2 / M_sun] = (4 pi G / c^2) * (chi_l / (1+zc)) * (chi_s - chi_l) / chi_s
                # Convert to [pc^2 / M_sun] by multiplying by 1e12!
                pref_mpc = (4.0 * np.pi * G_MPC_MSUN_KMS2 / (C_KM_S**2)) * 1.0e12  # pc^2 / (M_sun * Mpc)
                sc_inv_pc2 = pref_mpc * dl * np.maximum(chi_s - chi_l, 0.0) / np.maximum(chi_s, 1e-6)
                avg_sc_inv = trapezoid(sb.nz[mask_bg] * sc_inv_pc2, zs)
                # Physical surface density of background sources at cluster plane [Mpc^-2]:
                # dOmega = dA_phys / D_l^2 => n_phys [Mpc^-2] = n_sr / D_l^2
                f_bg = trapezoid(sb.nz[mask_bg], zs)
                n_phys = (sb.n_sr * f_bg) / (dl**2)
                inv_var_per_mpc2 += n_phys * (avg_sc_inv**2) / (sb.sigma_e**2)

            # Area of each physical radial annulus [Mpc^2]
            annulus_area = np.pi * (R_edges[1:] ** 2 - R_edges[:-1] ** 2)

            for ilam in range(n_cl):
                N_bin = max(cl_q["N"][iz, ilam], 1.0)
                ds_bin = cl_q["ds_obs"][iz, ilam]
                # Shape noise variance per radial bin [(M_sun/pc^2)^2]
                var_shape = 1.0 / np.maximum(N_bin * annulus_area * inv_var_per_mpc2, 1e-30)
                # Intrinsic halo triaxiality/concentration scatter + LSS projection (~20% per cluster)
                sig_int_vec = (cs.wl_int_scatter_frac * np.abs(ds_bin)) / np.sqrt(N_bin)
                cov_wl_bin = np.diag(var_shape) + np.outer(sig_int_vec, sig_int_vec) * corr_int
                # Uncorrelated LSS lensing floor (~0.8 M_sun/pc^2 / sqrt(N_bin) at 1-5 Mpc)
                lss_floor = (0.8 / np.sqrt(N_bin)) ** 2
                cov_wl_bin += lss_floor * np.ones((n_R, n_R))

                k0 = idx_wl + (iz * n_cl + ilam) * n_R
                cov[k0 : k0 + n_R, k0 : k0 + n_R] = cov_wl_bin

        # Symmetrize numerically
        cov = 0.5 * (cov + cov.T)
        return cov

    def probe_indices(self, probes: list[str]) -> np.ndarray:
        """Return sorted data-vector indices belonging to the requested probe list."""
        idxs = []
        for p in probes:
            blk = self.blocks[p]
            idxs.append(np.arange(blk.start, blk.stop, dtype=int))
        return np.concatenate(idxs)

    def compute_real_space_wcg(
        self,
        params: dict[str, float],
        iz: int,
        ilam: int,
        ilens: int,
        theta_arcmin: np.ndarray,
    ) -> np.ndarray:
        """Compute real-space angular cluster-galaxy cross-correlation w_cg(theta) via pyccl."""
        cosmo = build_ccl_cosmology(params)
        cl_q = self._compute_cluster_quantities(cosmo, params)
        z_ck = cl_q["z_kernel"]
        tr_c = ccl.NumberCountsTracer(
            cosmo,
            has_rsd=False,
            dndz=(z_ck, cl_q["nc_kernels"][iz, ilam]),
            bias=(z_ck, np.full_like(z_ck, cl_q["b_obs"][iz, ilam])),
        )
        lb = self.lens_bins[ilens]
        nz_l = shift_nz(lb.z, lb.nz, params[f"dz_l{ilens+1}"])
        tr_g = ccl.NumberCountsTracer(
            cosmo,
            has_rsd=False,
            dndz=(lb.z, nz_l),
            bias=(lb.z, np.full_like(lb.z, params[f"b_g{ilens+1}"])),
            mag_bias=(lb.z, np.full_like(lb.z, lb.mag_slope)),
        )
        ells = np.unique(np.concatenate([np.arange(2, 100), np.geomspace(100, 5000, 150).astype(int)]))
        cl = ccl.angular_cl(cosmo, tr_c, tr_g, ells)
        return ccl.correlation(cosmo, ell=ells, C_ell=cl, theta=theta_arcmin / 60.0, type="NN")
