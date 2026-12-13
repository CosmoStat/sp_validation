"""Direct E_G(z) gravity test forecast leveraging UNIONS 2D GGL (gamma_t) vs 3D RSD (f*sigma_8).

In General Relativity,
    E_G(z) = nabla^2(Psi + Phi) / (3 H_0^2 (1+z) theta) = Omega_{m,0} Sigma(z) / f(z).

In our joint UNIONS 2D (shear + GGL) + 3D full-shape (P0, P2, P4) likelihood, we introduce
per-bin lensing-to-growth ratio parameters alpha_EG_i = E_G(z_i) / E_G^{GR}(z_i) that scale
the lensing convergence kernel W_kappa in bin i's galaxy-galaxy lensing spectra C_ell^{g_i kappa}
relative to 3D RSD f(z_i), while marginalizing over:
  - All shared 1-loop nonlinear galaxy biases (b1, b2, bs2) per bin
  - All 3D EFT counterterms (c0, c2, c4), residual shot noise, photo-z scatter & outlier nuisances
  - All 2D source/lens photo-z shifts, shear calibration m_s, magnification slopes, NLA IA (A_IA, eta_IA)
  - Background LCDM cosmology (omega_m, ln10As, h, n_s, omega_b, log10_T_AGN)

This yields exact, bias-marginalized per-bin fractional precision sigma(E_G(z_i)) / E_G(z_i)
and combined precision across all 8 lens bins (5 LSx + 3 high-z frostz), plus sensitivity to
high-z sigma_NMAD.
"""

from __future__ import annotations

import numpy as np
from joint_3d_fullshape.config import C_KM_S, ForecastConfig, LensBin, SourceBin
from joint_3d_fullshape.fisher_and_likelihood import (
    _nuisance_step,
    build_fiducial_nuisances,
    build_prior_sigmas,
)
from joint_3d_fullshape.model_2d_3x2pt import (
    C1_RHO_CRIT,
    TwoD3x2ptSetup,
    _lensing_efficiency,
    _shift_nz,
    build_2d_setup,
    compute_2d_covariance,
)
from joint_3d_fullshape.model_3d_fullshape import (
    build_3d_setup,
    compute_3d_covariance,
    compute_3d_data_vector,
)
from scipy.integrate import trapezoid

from .external_priors import ExtendedCosmoBank
from .mg_and_background import ExtendedCosmoResult


def compute_2d_data_vector_with_eg(
    ext_cosmo: ExtendedCosmoResult,
    setup: TwoD3x2ptSetup,
    nuis: dict[str, float],
    cfg: ForecastConfig,
    alpha_eg_by_bin: dict[str, float] | None = None,
) -> np.ndarray:
    """Compute 2D data vector [C_ell^{LL}, C_ell^{GL}, (C_ell^{GG})] with:
    - Scale-independent MG Sigma(z) on lensing & magnification, mu(z) on NLA IA
    - Optional per-bin E_G lensing-to-growth multiplier alpha_eg_by_bin[tag] on C_ell^{g_i kappa}
      (specifically scaling the lensing convergence term W_kappa in GGL for lens bin `tag`).
    """
    cosmo = ext_cosmo.base
    z = setup.z_grid
    chi = cosmo.chi(z)
    H_z = cosmo.H(z)
    H0 = 100.0 * cosmo.h
    omega_m = cosmo.params["omega_m"]
    dchi_dz = C_KM_S / H_z
    a = 1.0 / (1.0 + z)
    D_z = cosmo.growth_factor(z)

    Sigma_z = ext_cosmo.Sigma(z)
    mu_z = ext_cosmo.mu(z)

    # Lensing prefactor includes exact Weyl-potential MG factor Sigma(z)
    pref_lens = 1.5 * omega_m * (H0 / C_KM_S) ** 2 * chi / a * Sigma_z

    # Source kernels: split W_kappa and W_ia so alpha_eg scales W_kappa in GGL cleanly
    A_IA = nuis.get("A_IA", cfg.A_IA)
    eta_IA = nuis.get("eta_IA", cfg.eta_IA)
    ia_amp = (
        -A_IA
        * C1_RHO_CRIT
        * omega_m
        * mu_z
        / np.maximum(D_z, 1e-4)
        * ((1.0 + z) / (1.0 + cfg.z_pivot_IA)) ** eta_IA
    )

    W_kappa_src: list[np.ndarray] = []
    W_ia_src: list[np.ndarray] = []
    W_src: list[np.ndarray] = []
    for s in range(len(setup.source_bins)):
        dz_s = nuis.get(f"dz_S{s + 1}", 0.0)
        nz_s = _shift_nz(z, setup.nz_src[s], dz_s)
        g_s = _lensing_efficiency(z, chi, nz_s)
        wk = pref_lens * g_s
        wia = ia_amp * nz_s / dchi_dz
        W_kappa_src.append(wk)
        W_ia_src.append(wia)
        W_src.append(wk + wia)

    # Lens kernels
    W_g_raw: list[np.ndarray] = []
    W_mag: list[np.ndarray] = []
    for i, lb in enumerate(setup.lens_bins):
        tag = lb.name
        dz_l = nuis.get(f"dz_{tag}", 0.0)
        s_mag = nuis.get(f"mag_{tag}", lb.mag_slope)
        nz_l = _shift_nz(z, setup.nz_lens[i], dz_l)
        W_g_raw.append(nz_l / dchi_dz)
        g_l = _lensing_efficiency(z, chi, nz_l)
        W_mag.append((5.0 * s_mag - 2.0) * pref_lens * g_l)

    ell = setup.ell_centers
    chi_safe = np.maximum(chi, 1.0)
    cache_key = (id(cosmo), len(ell), len(z))
    if not hasattr(setup, "_pk_cache"):
        setup._pk_cache = {}
    if cache_key not in setup._pk_cache:
        k_mpc = (ell[:, None] + 0.5) / chi_safe[None, :]
        z_2d = np.broadcast_to(z[None, :], k_mpc.shape)
        k_h_2d = k_mpc / cosmo.h

        P_mm = cosmo.eval_P_mm_nl_mpc3(z_2d, k_mpc)
        P_cb = cosmo.eval_P_cb_nl_h3(z_2d, k_h_2d) / (cosmo.h**3)
        P_cbm = np.sqrt(np.maximum(P_mm * P_cb, 0.0))

        d4_z = (D_z**4)[None, :]
        lk0 = np.log(cosmo.k_1loop)
        lk_2d = np.log(np.clip(k_h_2d, cosmo.k_1loop[0], cosmo.k_1loop[-1]))
        inv_h3 = 1.0 / (cosmo.h**3)
        taper = np.exp(-(np.maximum(k_h_2d - 0.5, 0.0) ** 2) / 0.04)
        P_b1b2 = d4_z * np.interp(lk_2d, lk0, cosmo.P_b1b2_z0) * inv_h3 * taper
        P_b1bs2 = d4_z * np.interp(lk_2d, lk0, cosmo.P_b1bs2_z0) * inv_h3 * taper
        P_b22 = d4_z * np.interp(lk_2d, lk0, cosmo.P_b22_z0) * inv_h3 * taper
        P_b2bs2 = d4_z * np.interp(lk_2d, lk0, cosmo.P_b2bs2_z0) * inv_h3 * taper
        P_bs22 = d4_z * np.interp(lk_2d, lk0, cosmo.P_bs22_z0) * inv_h3 * taper
        setup._pk_cache[cache_key] = (
            P_mm,
            P_cb,
            P_cbm,
            P_b1b2,
            P_b1bs2,
            P_b22,
            P_b2bs2,
            P_bs22,
        )
    P_mm, P_cb, P_cbm, P_b1b2, P_b1bs2, P_b22, P_b2bs2, P_bs22 = setup._pk_cache[
        cache_key
    ]

    w_limber = (dchi_dz / (chi_safe**2))[None, :]
    parts: list[np.ndarray] = []

    # 1) Shear-shear
    for idx, (s1, s2) in enumerate(setup.ll_pairs):
        m1 = 1.0 + nuis.get(f"m_S{s1 + 1}", 0.0)
        m2 = 1.0 + nuis.get(f"m_S{s2 + 1}", 0.0)
        integrand = (W_src[s1] * W_src[s2])[None, :] * P_mm * w_limber
        cl = m1 * m2 * trapezoid(integrand, z, axis=1)
        parts.append(cl[setup.keep_ll[idx]])

    # 2) GGL (with optional alpha_eg multiplier on lensing convergence W_kappa)
    for idx, (i, s) in enumerate(setup.gl_pairs):
        tag = setup.lens_bins[i].name
        b1 = nuis[f"b1_{tag}"]
        b2 = nuis[f"b2_{tag}"]
        bs2 = nuis[f"bs2_{tag}"]
        m_s = 1.0 + nuis.get(f"m_S{s + 1}", 0.0)
        alpha_eg = 1.0 if alpha_eg_by_bin is None else alpha_eg_by_bin.get(tag, 1.0)

        W_src_eff = alpha_eg * W_kappa_src[s] + W_ia_src[s]
        P_gm = b1 * P_cbm + 0.5 * b2 * P_b1b2 + 0.5 * bs2 * P_b1bs2
        integrand = (
            (W_g_raw[i] * W_src_eff)[None, :] * P_gm
            + (W_mag[i] * W_src_eff)[None, :] * P_mm
        ) * w_limber
        cl = m_s * trapezoid(integrand, z, axis=1)
        parts.append(cl[setup.keep_gl[idx]])

    # 3) 2D GG (if included)
    for idx, (i, j) in enumerate(setup.gg_pairs):
        tag_i = setup.lens_bins[i].name
        b1 = nuis[f"b1_{tag_i}"]
        b2 = nuis[f"b2_{tag_i}"]
        bs2 = nuis[f"bs2_{tag_i}"]
        P_gg = (
            (b1**2) * P_cb
            + b1 * b2 * P_b1b2
            + b1 * bs2 * P_b1bs2
            + 0.25 * (b2**2) * P_b22
            + 0.5 * b2 * bs2 * P_b2bs2
            + 0.25 * (bs2**2) * P_bs22
        )
        P_gm = b1 * P_cbm + 0.5 * b2 * P_b1b2 + 0.5 * bs2 * P_b1bs2
        integrand = (
            (W_g_raw[i] * W_g_raw[j])[None, :] * P_gg
            + (W_g_raw[i] * W_mag[j] + W_mag[i] * W_g_raw[j])[None, :] * P_gm
            + (W_mag[i] * W_mag[j])[None, :] * P_mm
        ) * w_limber
        cl = trapezoid(integrand, z, axis=1)
        parts.append(cl[setup.keep_gg[idx]])

    return np.concatenate(parts)


def forecast_eg_gravity_test(
    bank: ExtendedCosmoBank,
    cfg: ForecastConfig,
    source_bins: list[SourceBin],
    lens_bins: list[LensBin],
    F_ext_cosmo: np.ndarray | None = None,
    include_shear_auto: bool = False,
) -> dict[str, object]:
    """Forecast per-bin and combined E_G(z) precision from UNIONS 2D GGL + 3D full-shape.

    Note: By default `include_shear_auto=False` isolates the pure E_G gravity test
    (2D GGL gamma_t vs 3D RSD f*sigma_8, sharing b1, b2, bs2) so cosmic shear alone
    does not indirectly anchor Sigma. We also report the result with cosmic shear included.
    """
    cosmo_names = ["omega_m", "ln10As", "h", "n_s", "omega_b"]
    fid_nuis = build_fiducial_nuisances(source_bins, lens_bins, cfg)

    setup_2d = build_2d_setup(
        source_bins, lens_bins, bank.fid.base, cfg, include_2d_gg=False
    )
    if not include_shear_auto:
        setup_2d.keep_ll[:] = False
    setup_3d = build_3d_setup(lens_bins, bank.fid.base, cfg)

    # Only create alpha_EG parameters for lens bins that have active GGL pairs
    active_ggl_lens_idx = {
        i
        for idx_p, (i, _) in enumerate(setup_2d.gl_pairs)
        if np.any(setup_2d.keep_gl[idx_p])
    }
    eg_lens_bins = [lb for i, lb in enumerate(lens_bins) if i in active_ggl_lens_idx]
    skipped_eg_bins = [
        lb.name for i, lb in enumerate(lens_bins) if i not in active_ggl_lens_idx
    ]

    # Active parameters: [cosmo_names, alpha_EG_{bin}..., nuisances...]
    eg_params = [f"alpha_EG_{lb.name}" for lb in eg_lens_bins]
    param_names: list[str] = list(cosmo_names) + eg_params
    param_names.extend(["log10_T_AGN", "A_IA", "eta_IA"])
    for s in range(len(source_bins)):
        param_names.extend([f"m_S{s + 1}", f"dz_S{s + 1}"])
    for lb in lens_bins:
        tag = lb.name
        param_names.extend(
            [
                f"b1_{tag}",
                f"b2_{tag}",
                f"bs2_{tag}",
                f"dz_{tag}",
                f"mag_{tag}",
                f"c0_{tag}",
                f"c2_{tag}",
                f"c4_{tag}",
                f"pshot_{tag}",
                f"dln_sigz_{tag}",
                f"df_out_{tag}",
            ]
        )

    n_p = len(param_names)
    nbar_map = {
        lb.name: float(setup_3d.n_bar_h3[i]) for i, lb in enumerate(setup_3d.lens_bins)
    }

    # 2D block
    cov_2d = compute_2d_covariance(bank.fid.base, setup_2d, fid_nuis, cfg)
    inv_cov_2d = np.linalg.inv(cov_2d)
    n_d_2d = cov_2d.shape[0]
    J_2d = np.zeros((n_d_2d, n_p), dtype=float)

    for j, p in enumerate(param_names):
        if p in bank.plus:
            dp = bank.steps[p]
            J_2d[:, j] = (
                compute_2d_data_vector_with_eg(bank.plus[p], setup_2d, fid_nuis, cfg)
                - compute_2d_data_vector_with_eg(bank.minus[p], setup_2d, fid_nuis, cfg)
            ) / (2.0 * dp)
        elif p.startswith("alpha_EG_"):
            tag = p[len("alpha_EG_") :]
            dp = 0.02
            J_2d[:, j] = (
                compute_2d_data_vector_with_eg(
                    bank.fid, setup_2d, fid_nuis, cfg, {tag: 1.0 + dp}
                )
                - compute_2d_data_vector_with_eg(
                    bank.fid, setup_2d, fid_nuis, cfg, {tag: 1.0 - dp}
                )
            ) / (2.0 * dp)
        elif p in ("A_IA", "eta_IA") or p.startswith(
            ("m_S", "dz_S", "b1_", "b2_", "bs2_", "dz_", "mag_")
        ):
            dp = _nuisance_step(p, nbar_map)
            n_hi, n_lo = dict(fid_nuis), dict(fid_nuis)
            n_hi[p] += dp
            n_lo[p] -= dp
            J_2d[:, j] = (
                compute_2d_data_vector_with_eg(bank.fid, setup_2d, n_hi, cfg)
                - compute_2d_data_vector_with_eg(bank.fid, setup_2d, n_lo, cfg)
            ) / (2.0 * dp)

    # 3D block (note: alpha_EG does not enter 3D P_ell, only shared cosmology & b1, b2, bs2)
    cov_3d = compute_3d_covariance(bank.fid.base, setup_3d, fid_nuis)
    inv_cov_3d = np.linalg.inv(cov_3d)
    n_d_3d = cov_3d.shape[0]
    J_3d = np.zeros((n_d_3d, n_p), dtype=float)

    for j, p in enumerate(param_names):
        if p in bank.plus and p != "log10_T_AGN":
            dp = bank.steps[p]
            J_3d[:, j] = (
                compute_3d_data_vector(bank.plus[p].base, setup_3d, fid_nuis)
                - compute_3d_data_vector(bank.minus[p].base, setup_3d, fid_nuis)
            ) / (2.0 * dp)
        elif p.startswith(
            (
                "b1_",
                "b2_",
                "bs2_",
                "c0_",
                "c2_",
                "c4_",
                "pshot_",
                "dln_sigz_",
                "df_out_",
            )
        ):
            dp = _nuisance_step(p, nbar_map)
            n_hi, n_lo = dict(fid_nuis), dict(fid_nuis)
            n_hi[p] += dp
            n_lo[p] -= dp
            J_3d[:, j] = (
                compute_3d_data_vector(bank.fid.base, setup_3d, n_hi)
                - compute_3d_data_vector(bank.fid.base, setup_3d, n_lo)
            ) / (2.0 * dp)

    F_data = J_2d.T @ inv_cov_2d @ J_2d + J_3d.T @ inv_cov_3d @ J_3d

    priors = build_prior_sigmas(param_names, source_bins, lens_bins, setup_3d, cfg)
    for ep in eg_params:
        priors[ep] = 1e6  # completely flat prior on E_G(z_i)
    F_prior = np.diag([1.0 / (priors[p] ** 2) for p in param_names])

    F_tot = F_data + F_prior
    if F_ext_cosmo is not None:
        n_c = len(cosmo_names)
        F_tot[:n_c, :n_c] += F_ext_cosmo

    cov_post = np.linalg.inv(F_tot)

    # Extract per-bin E_G^GR(z_i) and marginalized fractional precision sigma(alpha_EG_i)
    eg_idx = [param_names.index(ep) for ep in eg_params]
    cov_eg = cov_post[np.ix_(eg_idx, eg_idx)]
    om0 = float(bank.fid.base.params["omega_m"])

    per_bin: list[dict[str, float | str]] = []
    for i, lb in enumerate(eg_lens_bins):
        zm = lb.z_mid
        f_gr = float(bank.fid.base.growth_rate(zm))
        eg_gr = om0 / f_gr
        frac_err = float(np.sqrt(cov_eg[i, i]))
        per_bin.append(
            {
                "bin": lb.name,
                "sample": lb.sample,
                "z_mid": zm,
                "E_G_GR": eg_gr,
                "frac_err": frac_err,
                "sigma_EG": frac_err * eg_gr,
                "frac_err_pct": 100.0 * frac_err,
            }
        )

    # Combined scale- & redshift-independent alpha_EG precision via inverse-variance projection
    # of cov_eg onto the constant vector 1 = (1, 1, ..., 1):
    # Var(alpha_comb) = 1 / (1^T cov_eg^{-1} 1)
    inv_cov_eg = np.linalg.inv(cov_eg)
    ones = np.ones(len(eg_lens_bins))
    sigma_comb = float(1.0 / np.sqrt(ones @ inv_cov_eg @ ones))

    # Also LSx-only and high-z-only combined precision (accounting for off-diagonal correlations!)
    lsx_pos = [i for i, lb in enumerate(eg_lens_bins) if lb.sample == "lsx"]
    hz_pos = [i for i, lb in enumerate(eg_lens_bins) if lb.sample == "highz"]
    sigma_lsx = None
    if lsx_pos:
        sub = cov_eg[np.ix_(lsx_pos, lsx_pos)]
        o = np.ones(len(lsx_pos))
        sigma_lsx = float(1.0 / np.sqrt(o @ np.linalg.inv(sub) @ o))
    sigma_hz = None
    if hz_pos:
        sub = cov_eg[np.ix_(hz_pos, hz_pos)]
        o = np.ones(len(hz_pos))
        sigma_hz = float(1.0 / np.sqrt(o @ np.linalg.inv(sub) @ o))

    return {
        "include_shear_auto": include_shear_auto,
        "per_bin": per_bin,
        "skipped_no_ggl_bins": skipped_eg_bins,
        "combined_frac_err": sigma_comb,
        "combined_frac_err_pct": 100.0 * sigma_comb,
        "lsx_combined_frac_err_pct": None if sigma_lsx is None else 100.0 * sigma_lsx,
        "highz_combined_frac_err_pct": None if sigma_hz is None else 100.0 * sigma_hz,
        "cov_alpha_eg": cov_eg.tolist(),
    }
