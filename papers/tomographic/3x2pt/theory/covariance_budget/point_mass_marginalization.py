"""Exact analytic point-mass (PM) marginalization for UNIONS 3x2pt galaxy-galaxy lensing.

Run with `unions_forecasts/.venv/bin/python`.

Quantifies for UNIONS v2 (4 source bins, 4,800 deg^2) x LSx v0.92 (5 lens bins, 4,099 deg^2)
in real space (20 log-spaced theta bins in [2.5, 250] arcmin: w(theta), gamma_t(theta), xi_+/-(theta)):
  1. Information cost of exact analytic point-mass marginalization (MacCrann et al. 2020):
       C_PM^{-1} = C^{-1} - C^{-1} U (U^T C^{-1} U)^{-1} U^T C^{-1}
     for both physical per-lens-bin PM (5 modes, weighted by exact beta_{ij} = <Sigma_crit^{-1}/D_A^2>)
     and conservative per-pair PM (12 independent theta^{-2} modes), as a function of gamma_t R_min.
  2. Small-scale non-locality bias elimination (|Delta S_8|/sigma, |Delta Omega_m|/sigma)
     BEFORE vs AFTER PM marginalization for three physical contaminants:
       (A) Enclosed 1-halo halo-mass excess (Delta M = 10^{13} M_sun/h inside R < 1.5 Mpc/h)
       (B) Strong baryonic feedback (HMCode_logT_AGN = 8.3 vs fiducial 7.7)
       (C) 1-halo nonlinear galaxy-matter clustering excess (20% excess at k > 0.3 h/Mpc)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pyccl as ccl
from scipy.special import j0, jn, jv
from unions_setup import (
    FIDUCIAL_COSMO,
    LENS_SOURCE_PAIRS,
    PRIOR_SIGMAS,
    build_tracers,
    fast_angular_cl,
    load_survey,
    make_cosmo,
)

# Physical constants for Sigma_crit^{-1} in Mpc / M_sun
G_OVER_C2_MPC_PER_MSUN = 4.7853e-20  # G / c^2 in Mpc / M_sun
FOUR_PI_G_OVER_C2 = 4.0 * np.pi * G_OVER_C2_MPC_PER_MSUN


def make_theta_bins(
    theta_min_arcmin: float = 2.5, theta_max_arcmin: float = 250.0, n_bins: int = 20
):
    """Log-spaced angular bins matching DES Y3/Y6 & UNIONS real-space 3x2pt."""
    edges = np.geomspace(theta_min_arcmin, theta_max_arcmin, n_bins + 1)
    # Area-weighted effective theta in each annulus
    theta_eff = (
        (2.0 / 3.0)
        * (edges[1:] ** 3 - edges[:-1] ** 3)
        / (edges[1:] ** 2 - edges[:-1] ** 2)
    )
    return edges, theta_eff


def build_hankel_matrices(ell: np.ndarray, edges_arcmin: np.ndarray):
    """Bin-averaged Hankel transform matrices T_type[b, l] mapping C_ell -> xi(theta_b).

    Uses 4-point area-weighted quadrature per angular bin for exact bin averaging,
    which simultaneously ensures exact real-space shot/shape noise covariance.
    """
    n_bins = len(edges_arcmin) - 1
    n_ell = len(ell)
    # Quadrature nodes inside each bin (area-weighted: r dr)
    u = np.array([0.11270167, 0.5, 0.88729833])
    wu = np.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0])

    # Precompute weight (2l + 1) / (4 pi) (exact flat-sky/curved-sky norm for dl=1)
    pref = (2.0 * ell + 1.0) / (4.0 * np.pi)
    pref[0] = 0.0
    pref[1] = 0.0

    T_0 = np.zeros((n_bins, n_ell), dtype=float)  # w(theta) and xi_+(theta): J_0
    T_2 = np.zeros((n_bins, n_ell), dtype=float)  # gamma_t(theta): J_2
    T_4 = np.zeros((n_bins, n_ell), dtype=float)  # xi_-(theta): J_4

    for b in range(n_bins):
        r0 = np.radians(edges_arcmin[b] / 60.0)
        r1 = np.radians(edges_arcmin[b + 1] / 60.0)
        # Area-weighted variable s = r^2 in [r0^2, r1^2]
        r_nodes = np.sqrt(r0**2 + u * (r1**2 - r0**2))
        j0_avg = np.zeros(n_ell)
        j2_avg = np.zeros(n_ell)
        j4_avg = np.zeros(n_ell)
        for rn, w in zip(r_nodes, wu):
            x = (ell + 0.5) * rn
            j0_avg += w * j0(x)
            j2_avg += w * jn(2, x)
            j4_avg += w * jv(4, x)
        T_0[b] = pref * j0_avg
        T_2[b] = pref * j2_avg
        T_4[b] = pref * j4_avg

    return {"NN": T_0, "NG": T_2, "GG+": T_0, "GG-": T_4}


def realspace_probes(survey) -> list[tuple[str, str, str]]:
    """Ordered list of (field_a, field_b, corr_type) for real-space 3x2pt.
    5 w(theta) + 12 gamma_t(theta) + 10 xi_+(theta) + 10 xi_-(theta) = 37 probe blocks.
    """
    probes = []
    for i in range(survey.n_lens):
        probes.append((f"g{i}", f"g{i}", "NN"))
    for i, j in LENS_SOURCE_PAIRS:
        probes.append((f"g{i}", f"l{j}", "NG"))
    for i in range(survey.n_source):
        for j in range(i, survey.n_source):
            probes.append((f"l{i}", f"l{j}", "GG+"))
    for i in range(survey.n_source):
        for j in range(i, survey.n_source):
            probes.append((f"l{i}", f"l{j}", "GG-"))
    return probes


def compute_realspace_vector(
    cosmo: ccl.Cosmology,
    survey,
    ell: np.ndarray,
    T_map: dict[str, np.ndarray],
    probes: list[tuple[str, str, str]],
    params: dict | None = None,
    gl_pk_boost: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Compute real-space 3x2pt vector via exact bin-averaged Hankel transform."""
    p = dict(FIDUCIAL_COSMO)
    if params is not None:
        p.update(params)
    tracers = build_tracers(cosmo, survey, p)

    # Cache C_ell per (a, b) so GG+ and GG- share C_ell
    cl_cache: dict[tuple[str, str], np.ndarray] = {}
    out = []
    for a, b, ctype in probes:
        if (a, b) not in cl_cache:
            if ctype == "NG" and gl_pk_boost is not None:
                pk_obj = gl_pk_boost
                cl = fast_angular_cl(
                    cosmo, tracers[a], tracers[b], ell, p_of_k_a=pk_obj
                )
            else:
                cl = fast_angular_cl(cosmo, tracers[a], tracers[b], ell)
            m_fac = 1.0
            if a[0] == "l":
                m_fac *= 1.0 + p.get(f"m_{int(a[1:])}", 0.0)
            if b[0] == "l":
                m_fac *= 1.0 + p.get(f"m_{int(b[1:])}", 0.0)
            cl_cache[(a, b)] = cl * m_fac
        out.append(T_map[ctype] @ cl_cache[(a, b)])
    return np.concatenate(out)


def compute_realspace_covariance(
    cosmo: ccl.Cosmology,
    survey,
    ell: np.ndarray,
    edges_arcmin: np.ndarray,
    T_map: dict[str, np.ndarray],
    probes: list[tuple[str, str, str]],
    include_ssc: bool = True,
) -> np.ndarray:
    """Compute real-space Gaussian (+ SSC) covariance: exact real-space pure noise + Hankel CV/mixed/SSC."""
    r_edges = np.radians(edges_arcmin / 60.0)
    _annulus_area = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    tracers = build_tracers(cosmo, survey)
    fields = [f"g{i}" for i in range(survey.n_lens)] + [
        f"l{j}" for j in range(survey.n_source)
    ]
    cl_tot: dict[tuple[str, str], np.ndarray] = {}
    for i, a in enumerate(fields):
        for j in range(i, len(fields)):
            b = fields[j]
            cl = fast_angular_cl(cosmo, tracers[a], tracers[b], ell)
            if a == b:
                cl = cl + survey.noise_power(a)
            cl_tot[(a, b)] = cl
            cl_tot[(b, a)] = cl

    n_p = len(probes)
    n_t = T_map["NN"].shape[0]
    cov = np.zeros((n_p, n_t, n_p, n_t), dtype=float)
    f_l = survey.f_sky_source
    f_g = survey.f_sky_lens
    inv_2l1 = np.zeros_like(ell)
    inv_2l1[2:] = 1.0 / (2.0 * ell[2:] + 1.0)

    # Note: for spin-2 pure shape noise, xi_+ and xi_- share the same per-component variance
    # and have zero cross-covariance in pure noise (J_0 * J_4 orthogonality), while signal
    # cross-covariance is automatically captured by T_+ @ diag(Cov_l) @ T_-^T.
    # For GG+ / GG-, the Gaussian variance of E-mode C_ell^EE is 2/(f_sky (2l+1)) * (C+N)^2,
    # wait: in real space, xi_+ = <gamma_t gamma_t + gamma_x gamma_x>, xi_- = <gamma_t gamma_t - gamma_x gamma_x>.
    # Because E and B modes both carry shape noise N_l = sigma_e^2 / n_eff, the shape noise
    # contribution to Cov(xi_+, xi_+) and Cov(xi_-, xi_-) uses BOTH E and B noise -> factor of 2
    # on the pure-noise N_l^2 term when using C_l^EE + N_l alone!
    # Wait: let's check! For E+B white noise, C_l^EE_noise = N_l and C_l^BB_noise = N_l.
    # xi_+ = T_0 @ (C^EE + C^BB), xi_- = T_4 @ (C^EE - C^BB).
    # Therefore:
    #   Var(xi_+) = T_0 @ [Var(C^EE) + Var(C^BB)] @ T_0^T -> pure noise gets 2 * N_l^2!
    #   Var(xi_-) = T_4 @ [Var(C^EE) + Var(C^BB)] @ T_4^T -> pure noise gets 2 * N_l^2!
    #   Cov(xi_+, xi_-) = T_0 @ [Var(C^EE) - Var(C^BB)] @ T_4^T -> pure noise CANCELS!
    # Let's include the exact B-mode noise term so xi_pm shape noise is 100% exact!
    for i, (a, b, ta) in enumerate(probes):
        Ti = T_map[ta]
        has_g_ab = (a[0] == "g") or (b[0] == "g")
        for j in range(i, n_p):
            c, d, tb = probes[j]
            Tj = T_map[tb]
            has_g_cd = (c[0] == "g") or (d[0] == "g")
            inv_fsky = (1.0 / f_g) if (has_g_ab and has_g_cd) else (1.0 / f_l)

            # Separate pure noise (N*N, computed analytically in real space to avoid l_max truncation)
            # from cosmic-variance + mixed (C*C + C*N + N*C, band-limited and exact via Hankel).
            n_ac = survey.noise_power(a) if a == c else 0.0
            n_bd = survey.noise_power(b) if b == d else 0.0
            n_ad = survey.noise_power(a) if a == d else 0.0
            n_bc = survey.noise_power(b) if b == c else 0.0
            pure_noise_ee = n_ac * n_bd + n_ad * n_bc

            cl_cov_cv_mix = (
                (
                    cl_tot[(a, c)] * cl_tot[(b, d)]
                    + cl_tot[(a, d)] * cl_tot[(b, c)]
                    - pure_noise_ee
                )
                * inv_fsky
                * inv_2l1
            )

            block = (Ti * cl_cov_cv_mix[None, :]) @ Tj.T

            # Exact closed-form real-space pure shot/shape noise (diagonal in theta):
            # Var_noise(theta_b) = factor * (N_ac N_bd + N_ad N_bc) / (A_eff * pi * (r_hi^2 - r_lo^2))
            # where factor = 2 for GG+/GG- (E+B modes) and 1 for NN, NG; zero for GG+ x GG-.
            if pure_noise_ee > 0.0 and ta == tb:
                # Edges recovered from global bin geometry (passed via edges_rad below)
                area_sr = 4.0 * np.pi / inv_fsky
                eb_factor = 2.0 if ta in ("GG+", "GG-") else 1.0
                # Using exact annulus solid angle pi * (r_hi^2 - r_lo^2)
                block = block + np.diag(
                    eb_factor * pure_noise_ee / (area_sr * _annulus_area)
                )

            cov[i, :, j, :] = block
            cov[j, :, i, :] = block.T

    cov_flat = cov.reshape(n_p * n_t, n_p * n_t)
    cov_flat = 0.5 * (cov_flat + cov_flat.T)

    if include_ssc:
        # Fast path: reuse exact patchy halo-model SSC from harmonic_covariances.npz if present
        from scipy.interpolate import CubicSpline

        harm_cache = (
            Path(__file__).resolve().parent / "out" / "harmonic_covariances.npz"
        )
        if harm_cache.exists():
            hc = np.load(harm_cache)
            ell_b = hc["ell_eff"]
            nb = len(ell_b)
            n_hp = len(survey.pairs)
            ssc_h = hc["cov_ssc_patchy"].reshape(n_hp, nb, n_hp, nb)
            pair_to_idx = {p: idx for idx, p in enumerate(survey.pairs)}

            # Smooth spline interpolation from 40 harmonic bands to integer ell in [10, 2000]
            interp = np.zeros((len(ell), nb), dtype=float)
            valid_l = (ell >= ell_b[0]) & (ell <= ell_b[-1])
            for n in range(nb):
                sp = CubicSpline(np.log(ell_b), np.eye(nb)[n])
                interp[valid_l, n] = (
                    sp(np.log(ell[valid_l]))
                    * (ell_b[n] * (ell_b[n] + 1.0))
                    / (ell[valid_l] * (ell[valid_l] + 1.0))
                )
            T_b = {k_t: T_map[k_t] @ interp for k_t in T_map}
            cov_ssc = np.zeros((n_p, n_t, n_p, n_t), dtype=float)
            for i, (a, b, ta) in enumerate(probes):
                hi = pair_to_idx[(a, b)]
                for j in range(i, n_p):
                    c, d, tb = probes[j]
                    hj = pair_to_idx[(c, d)]
                    block = T_b[ta] @ ssc_h[hi, :, hj, :] @ T_b[tb].T
                    cov_ssc[i, :, j, :] = block
                    cov_ssc[j, :, i, :] = block.T
            cov_ssc_flat = cov_ssc.reshape(n_p * n_t, n_p * n_t)
            return cov_flat + 0.5 * (cov_ssc_flat + cov_ssc_flat.T)

        # Standalone fallback: compute halo-model SSC directly via pyccl

        z = survey.z
        pivot = FIDUCIAL_COSMO["ia_z_pivot"]
        ia_amp = (
            FIDUCIAL_COSMO["A_IA"]
            * ((1.0 + z) / (1.0 + pivot)) ** FIDUCIAL_COSMO["eta_IA"]
        )
        tr_u, bias = {}, {}
        for i in range(survey.n_lens):
            tr_u[f"g{i}"] = ccl.NumberCountsTracer(
                cosmo,
                has_rsd=False,
                dndz=(z, survey.nz_lens[i]),
                bias=(z, np.ones_like(z)),
            )
            bias[f"g{i}"] = float(survey.bias_lens[i])
        for j in range(survey.n_source):
            tr_u[f"l{j}"] = ccl.WeakLensingTracer(
                cosmo, dndz=(z, survey.nz_source[j]), ia_bias=(z, ia_amp)
            )
            bias[f"l{j}"] = 1.0

        a_arr = np.linspace(1.0 / (1.0 + 4.0), 1.0, 24)
        lk = np.linspace(np.log(1e-4), np.log(40.0), 80)
        k = np.exp(lk)
        md = ccl.halos.MassDef200m
        hmc = ccl.halos.HMCalculator(
            mass_function=ccl.halos.MassFuncTinker08(mass_def=md),
            halo_bias=ccl.halos.HaloBiasTinker10(mass_def=md),
            mass_def=md,
        )
        prof = ccl.halos.HaloProfileNFW(
            mass_def=md,
            concentration=ccl.halos.ConcentrationDuffy08(mass_def=md),
            fourier_analytic=True,
        )
        pl = cosmo.get_linear_power()
        p2 = ccl.halos.Profile2pt()
        r0 = np.zeros((len(a_arr), len(k)))
        phm = np.zeros((len(a_arr), len(k)))
        for ia, a in enumerate(a_arr):
            norm = prof.get_normalization(cosmo, a, hmc=hmc) ** 2
            pk = pl(k, a)
            r0[ia] = (47.0 / 21.0 - pl(k, a, derivative=True) / 3.0) * pk + hmc.I_1_2(
                cosmo, k, a, prof, prof2=prof, prof_2pt=p2
            ) / norm
            phm[ia] = pk + hmc.I_0_2(cosmo, k, a, prof, prof2=prof, prof_2pt=p2) / norm

        def response(af, bf):
            cnt = (af[0] == "g") * bias[af] + (bf[0] == "g") * bias[bf]
            return bias[af] * bias[bf] * (r0 - cnt * phm)

        # Use patchy mask W_ell if available, else circular disk f_sky
        masks_path = Path(__file__).resolve().parent / "out" / "masks_wl.npz"
        a_s2 = np.linspace(1.0 / (1.0 + 4.5), 1.0, 48)
        s2_map = {}
        if masks_path.exists():
            md_npz = np.load(masks_path)
            for u in ("gg", "gl", "ll"):
                for v in ("gg", "gl", "ll"):
                    wl = md_npz[f"patchy__ssc_wl_{u}_{v}"]
                    s2_map[(u, v)] = (
                        a_s2,
                        ccl.sigma2_B_from_mask(cosmo, a_s2, mask_wl=wl),
                    )
        else:
            s2_l = ccl.sigma2_B_disc(cosmo, a_s2, fsky=f_l)
            s2_g = ccl.sigma2_B_disc(cosmo, a_s2, fsky=f_g)
            for u in ("gg", "gl", "ll"):
                for v in ("gg", "gl", "ll"):
                    s2_map[(u, v)] = (a_s2, s2_l if ("ll" in (u, v)) else s2_g)

        nodes = np.geomspace(2.0, ell[-1], 16)
        interp = np.zeros((len(ell), len(nodes)))
        for n in range(len(nodes)):
            sp = CubicSpline(np.log(nodes), np.eye(len(nodes))[n])
            interp[2:, n] = (
                sp(np.log(ell[2:]))
                * (nodes[n] * (nodes[n] + 1.0))
                / (ell[2:] * (ell[2:] + 1.0))
            )
        T_nodes = {k_t: T_map[k_t] @ interp for k_t in T_map}

        def wkey(af, bf):
            return "".join(sorted((af[0], bf[0])))

        # Pre-build the 4 Tk3D objects once
        tk_rr = ccl.Tk3D(a_arr=a_arr, lk_arr=lk, pk1_arr=r0, pk2_arr=r0, is_logt=False)
        tk_rp = ccl.Tk3D(a_arr=a_arr, lk_arr=lk, pk1_arr=r0, pk2_arr=phm, is_logt=False)
        tk_pr = ccl.Tk3D(a_arr=a_arr, lk_arr=lk, pk1_arr=phm, pk2_arr=r0, is_logt=False)
        tk_pp = ccl.Tk3D(
            a_arr=a_arr, lk_arr=lk, pk1_arr=phm, pk2_arr=phm, is_logt=False
        )

        # Cache SSC node matrices per unique ((a,b), (c,d)) pair
        ssc_cache = {}
        cov_ssc = np.zeros((n_p, n_t, n_p, n_t), dtype=float)
        for i, (a, b, ta) in enumerate(probes):
            c_ab = (a[0] == "g") * bias[a] + (b[0] == "g") * bias[b]
            for j in range(i, n_p):
                c, d, tb = probes[j]
                key = ((a, b), (c, d))
                if key not in ssc_cache:
                    c_cd = (c[0] == "g") * bias[c] + (d[0] == "g") * bias[d]
                    b_prod = bias[a] * bias[b] * bias[c] * bias[d]
                    s2 = s2_map[(wkey(a, b), wkey(c, d))]
                    mat = ccl.angular_cl_cov_SSC(
                        cosmo,
                        tr_u[a],
                        tr_u[b],
                        tracer3=tr_u[c],
                        tracer4=tr_u[d],
                        ell=nodes,
                        t_of_kk_a=tk_rr,
                        sigma2_B=s2,
                        integration_method="spline",
                    ).T
                    if c_cd != 0.0:
                        mat = (
                            mat
                            - c_cd
                            * ccl.angular_cl_cov_SSC(
                                cosmo,
                                tr_u[a],
                                tr_u[b],
                                tracer3=tr_u[c],
                                tracer4=tr_u[d],
                                ell=nodes,
                                t_of_kk_a=tk_rp,
                                sigma2_B=s2,
                                integration_method="spline",
                            ).T
                        )
                    if c_ab != 0.0:
                        mat = (
                            mat
                            - c_ab
                            * ccl.angular_cl_cov_SSC(
                                cosmo,
                                tr_u[a],
                                tr_u[b],
                                tracer3=tr_u[c],
                                tracer4=tr_u[d],
                                ell=nodes,
                                t_of_kk_a=tk_pr,
                                sigma2_B=s2,
                                integration_method="spline",
                            ).T
                        )
                    if c_ab != 0.0 and c_cd != 0.0:
                        mat = (
                            mat
                            + (c_ab * c_cd)
                            * ccl.angular_cl_cov_SSC(
                                cosmo,
                                tr_u[a],
                                tr_u[b],
                                tracer3=tr_u[c],
                                tracer4=tr_u[d],
                                ell=nodes,
                                t_of_kk_a=tk_pp,
                                sigma2_B=s2,
                                integration_method="spline",
                            ).T
                        )
                    ssc_cache[key] = b_prod * mat
                block = T_nodes[ta] @ ssc_cache[key] @ T_nodes[tb].T
                cov_ssc[i, :, j, :] = block
                cov_ssc[j, :, i, :] = block.T
        cov_ssc_flat = cov_ssc.reshape(n_p * n_t, n_p * n_t)
        cov_flat = cov_flat + 0.5 * (cov_ssc_flat + cov_ssc_flat.T)

    return cov_flat


def compute_beta_matrix(cosmo: ccl.Cosmology, survey) -> np.ndarray:
    """Exact geometric point-mass efficiency matrix beta_{ij} = <Sigma_crit^{-1} / D_A(z_l)^2>_{ij}.

    In flat LCDM:
      Sigma_crit^{-1}(z_l, z_s) / D_A(z_l)^2 = (4 pi G / c^2) * (1 + z_l) * (chi_s - chi_l) / (chi_l * chi_s)
    in units of M_sun^{-1} (so Delta gamma_t(theta) = Delta M_i * beta_{ij} / (pi * theta_rad^2)).
    """
    z = survey.z
    # Avoid z=0 singularity
    valid = z > 0.005
    zv = z[valid]
    chi = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + zv))  # Mpc

    beta = np.zeros((survey.n_lens, survey.n_source), dtype=float)
    for i in range(survey.n_lens):
        nl = survey.nz_lens[i][valid]
        _trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        nl = nl / _trapz(nl, zv)
        for j in range(survey.n_source):
            ns = survey.nz_source[j][valid]
            ns = ns / _trapz(ns, zv)
            # For each z_l, integrate over z_s > z_l: int ns(z_s) * (1 - chi_l/chi_s) dz_s
            # = int_{z_l} ns(z_s) dz_s - chi_l * int_{z_l} (ns(z_s) / chi_s) dz_s
            dz = np.diff(zv, prepend=zv[0])
            # Cumulative integrals from high z downwards
            c0 = np.cumsum((ns * dz)[::-1])[::-1]
            c1 = np.cumsum(((ns / chi) * dz)[::-1])[::-1]
            geom_l = (1.0 + zv) * np.clip(c0 / chi - c1, 0.0, None)
            beta[i, j] = FOUR_PI_G_OVER_C2 * float(_trapz(nl * geom_l, zv))
    return beta


def build_pm_templates(
    probes: list[tuple[str, str, str]],
    theta_eff_arcmin: np.ndarray,
    beta: np.ndarray,
    n_lens: int,
    mode: str = "per_lens",
) -> np.ndarray:
    """Build point-mass template matrix U (n_data, n_modes).

    mode='per_lens': 5 modes (one per lens bin i), weighting source bins by exact beta_{ij} * theta^{-2}.
    mode='per_pair': 12 modes (one per active (i, j) lens-source pair), independent theta^{-2}.
    """
    n_t = len(theta_eff_arcmin)
    n_data = len(probes) * n_t
    inv_t2 = (theta_eff_arcmin / 10.0) ** (-2)

    if mode == "per_lens":
        U = np.zeros((n_data, n_lens), dtype=float)
        for p_idx, (a, b, ctype) in enumerate(probes):
            if ctype != "NG":
                continue
            li, sj = int(a[1:]), int(b[1:])
            sl = slice(p_idx * n_t, (p_idx + 1) * n_t)
            # Normalize by beta[li, -1] so template entries are O(1)
            scale = beta[li, sj] / max(beta[li, -1], 1e-30)
            U[sl, li] = scale * inv_t2
        return U
    elif mode == "per_pair":
        gl_indices = [idx for idx, (_, _, ct) in enumerate(probes) if ct == "NG"]
        U = np.zeros((n_data, len(gl_indices)), dtype=float)
        for col, p_idx in enumerate(gl_indices):
            sl = slice(p_idx * n_t, (p_idx + 1) * n_t)
            U[sl, col] = inv_t2
        return U
    raise ValueError(f"Unknown mode {mode}")


def pm_precision_matrix(cov: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Exact analytic point-mass marginalized precision matrix (Sherman-Morrison-Woodbury):
    C_PM^{-1} = C^{-1} - C^{-1} U (U^T C^{-1} U)^{-1} U^T C^{-1}.
    """
    iC = np.linalg.inv(cov)
    # Keep only nonzero columns of U (in case a lens bin was completely cut)
    col_norms = np.linalg.norm(U, axis=0)
    keep = col_norms > 1e-15
    if not np.any(keep):
        return iC
    Uk = U[:, keep]
    iCU = iC @ Uk
    M = Uk.T @ iCU
    return iC - iCU @ np.linalg.solve(M, iCU.T)


def realspace_scale_cut_mask(
    cosmo: ccl.Cosmology,
    survey,
    probes: list[tuple[str, str, str]],
    theta_eff_arcmin: np.ndarray,
    r_min_gt_mpch: float,
    r_min_w_mpch: float = 8.0,
    theta_min_xip: float = 6.0,
    theta_min_xim: float = 30.0,
    families: tuple[str, ...] = ("NN", "NG", "GG+", "GG-"),
) -> np.ndarray:
    """Comoving R_min cuts for w(theta) and gamma_t(theta), angular cuts for xi_+/-."""
    h = cosmo["h"]
    chi_lens = np.array(
        [
            ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + zm))
            for zm in survey.mean_z_lens
        ]
    )  # Mpc
    theta_rad = np.radians(theta_eff_arcmin / 60.0)
    masks = []
    for a, b, ctype in probes:
        if ctype not in families:
            masks.append(np.zeros(len(theta_eff_arcmin), dtype=bool))
            continue
        if ctype == "NN":
            li = int(a[1:])
            r_mpch = chi_lens[li] * h * theta_rad
            masks.append(r_mpch >= r_min_w_mpch)
        elif ctype == "NG":
            li = int(a[1:])
            r_mpch = chi_lens[li] * h * theta_rad
            masks.append(r_mpch >= r_min_gt_mpch)
        elif ctype == "GG+":
            masks.append(theta_eff_arcmin >= theta_min_xip)
        else:
            masks.append(theta_eff_arcmin >= theta_min_xim)
    return np.concatenate(masks)


def compute_realspace_jacobian(survey, ell, T_map, probes):
    """Central finite-difference Jacobian for real-space 3x2pt (25 params)."""
    param_names = [
        "logA",
        "omch2",
        "ombh2",
        "h",
        "n_s",
        "A_IA",
        "eta_IA",
        *[f"bias_{i}" for i in range(survey.n_lens)],
        *[f"dz_G_{i}" for i in range(survey.n_lens)],
        *[f"dz_L_{j}" for j in range(survey.n_source)],
        *[f"m_{j}" for j in range(survey.n_source)],
    ]
    base = dict(FIDUCIAL_COSMO)
    for i in range(survey.n_lens):
        base[f"bias_{i}"] = float(survey.bias_lens[i])
        base[f"dz_G_{i}"] = 0.0
    for j in range(survey.n_source):
        base[f"dz_L_{j}"] = 0.0
        base[f"m_{j}"] = 0.0

    steps = {
        "logA": 0.02,
        "omch2": 0.002,
        "ombh2": 0.0005,
        "h": 0.01,
        "n_s": 0.01,
        "A_IA": 0.05,
        "eta_IA": 0.10,
        **{f"dz_G_{i}": 0.002 for i in range(survey.n_lens)},
        **{f"dz_L_{j}": 0.004 for j in range(survey.n_source)},
    }

    cosmo0 = make_cosmo(base)
    d0 = compute_realspace_vector(cosmo0, survey, ell, T_map, probes, base)
    n_t = T_map["NN"].shape[0]
    J = np.zeros((len(d0), len(param_names)), dtype=float)
    D_der = np.zeros((3, len(param_names)), dtype=float)
    cosmo_keys = {"logA", "omch2", "ombh2", "h", "n_s"}

    def derived(c):
        s8 = float(ccl.sigma8(c))
        om = float(c["Omega_m"])
        return np.array([s8 * np.sqrt(om / 0.3), om, s8])

    for idx, name in enumerate(param_names):
        if name.startswith("bias_"):
            bi = int(name.split("_")[1])
            b_val = base[name]
            for p_idx, (a, b, _) in enumerate(probes):
                cnt = (a == f"g{bi}") + (b == f"g{bi}")
                if cnt:
                    sl = slice(p_idx * n_t, (p_idx + 1) * n_t)
                    J[sl, idx] = cnt * d0[sl] / b_val
        elif name.startswith("m_"):
            mj = int(name.split("_")[1])
            for p_idx, (a, b, _) in enumerate(probes):
                cnt = (a == f"l{mj}") + (b == f"l{mj}")
                if cnt:
                    sl = slice(p_idx * n_t, (p_idx + 1) * n_t)
                    J[sl, idx] = cnt * d0[sl]
        else:
            hs = steps[name]
            pp = dict(base, **{name: base[name] + hs})
            pm = dict(base, **{name: base[name] - hs})
            if name in cosmo_keys:
                cp, cm = make_cosmo(pp), make_cosmo(pm)
                D_der[:, idx] = (derived(cp) - derived(cm)) / (2.0 * hs)
            else:
                cp = cm = cosmo0
            dp = compute_realspace_vector(cp, survey, ell, T_map, probes, pp)
            dm = compute_realspace_vector(cm, survey, ell, T_map, probes, pm)
            J[:, idx] = (dp - dm) / (2.0 * hs)

    prior_sig = []
    for name in param_names:
        if name.startswith("bias_"):
            prior_sig.append(PRIOR_SIGMAS["bias"])
        elif name.startswith("dz_G_"):
            prior_sig.append(PRIOR_SIGMAS["dz_G"])
        elif name.startswith("dz_L_"):
            prior_sig.append(PRIOR_SIGMAS["dz_L"])
        elif name.startswith("m_"):
            prior_sig.append(PRIOR_SIGMAS["m"])
        else:
            prior_sig.append(PRIOR_SIGMAS[name])
    prior_prec = np.diag(1.0 / np.asarray(prior_sig) ** 2)
    return cosmo0, d0, J, D_der, prior_prec, param_names


def main():
    t0 = time.time()
    out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    survey = load_survey()
    edges_arcmin, theta_eff = make_theta_bins(2.5, 250.0, 20)
    ell = np.arange(5001, dtype=float)
    T_map = build_hankel_matrices(ell, edges_arcmin)
    probes = realspace_probes(survey)

    jac_cache = out_dir / "realspace_jac.npz"
    if jac_cache.exists():
        print("1. Loading cached real-space Jacobian...")
        jc = np.load(jac_cache)
        cosmo = make_cosmo()
        d0, J, D_der, prior_prec = jc["d0"], jc["J"], jc["D_der"], jc["prior_prec"]
    else:
        print("1. Computing real-space 3x2pt fiducial vector & Jacobian (25 params)...")
        cosmo, d0, J, D_der, prior_prec, param_names = compute_realspace_jacobian(
            survey, ell, T_map, probes
        )
        np.savez_compressed(jac_cache, d0=d0, J=J, D_der=D_der, prior_prec=prior_prec)
    print(f"   Done in {time.time() - t0:.1f}s (N_data_full={len(d0)})")

    cov_cache = out_dir / "realspace_cov_ssc.npz"
    if cov_cache.exists():
        print("2. Loading cached real-space covariance...")
        cov_real = np.load(cov_cache)["cov_real"]
    else:
        print("2. Computing real-space Gaussian + SSC covariance...")
        t1 = time.time()
        cov_real = compute_realspace_covariance(
            cosmo, survey, ell, edges_arcmin, T_map, probes, include_ssc=True
        )
        np.savez_compressed(cov_cache, cov_real=cov_real)
        print(f"   Done in {time.time() - t1:.1f}s")

    # Exact geometric beta_{ij} and point-mass templates
    beta = compute_beta_matrix(cosmo, survey)
    U_lens = build_pm_templates(probes, theta_eff, beta, survey.n_lens, mode="per_lens")
    U_pair = build_pm_templates(probes, theta_eff, beta, survey.n_lens, mode="per_pair")

    # Build the three small-scale contaminants (delta_d = d_contam - d_fid):
    n_t = len(theta_eff)
    theta_rad = np.radians(theta_eff / 60.0)

    # Contaminant A: Enclosed 1-halo halo-mass excess Delta M = 10^{13} M_sun/h per lens bin
    # (exact non-local point-mass signal + finite-extent exponential tail at R_t = 1.5 Mpc/h)
    delta_M_msun = 1.0e13 / cosmo["h"]
    dd_halo_exact = np.zeros_like(d0)
    dd_halo_ext = np.zeros_like(d0)
    chi_lens = np.array(
        [
            ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + zm))
            for zm in survey.mean_z_lens
        ]
    )
    for p_idx, (a, b, ctype) in enumerate(probes):
        if ctype != "NG":
            continue
        li, sj = int(a[1:]), int(b[1:])
        sl = slice(p_idx * n_t, (p_idx + 1) * n_t)
        # Delta gamma_t = Delta M * beta_{ij} / (pi * theta_rad^2)
        gt_pm = (delta_M_msun * beta[li, sj]) / (np.pi * theta_rad**2)
        dd_halo_exact[sl] = gt_pm
        # Extended 1-halo mass profile: enclosed mass M(<R) = Delta M * (1 - exp(-(R/R_0)^2)) with R_0 = 1.5 Mpc/h
        # plus local Sigma(R) term: Delta Sigma(R) = M/(pi R^2) * [1 - (1 + (R/R_0)^2) exp(-(R/R_0)^2)]
        r_mpch = chi_lens[li] * cosmo["h"] * theta_rad
        u2 = (r_mpch / 1.5) ** 2
        dd_halo_ext[sl] = gt_pm * (1.0 - (1.0 + u2) * np.exp(-u2))

    # Contaminant B: Strong baryonic feedback (HMCode_logT_AGN = 8.3 vs fiducial 7.7)
    # Isolate (B1) gamma_t-only baryonic contamination and (B2) full 3x2pt baryonic contamination
    cosmo_bary = make_cosmo(logT_AGN=8.3)
    d_bary = compute_realspace_vector(cosmo_bary, survey, ell, T_map, probes)
    dd_bary_full = d_bary - d0
    dd_bary_gt_only = np.zeros_like(d0)
    for p_idx, (_, _, ctype) in enumerate(probes):
        if ctype == "NG":
            sl = slice(p_idx * n_t, (p_idx + 1) * n_t)
            dd_bary_gt_only[sl] = dd_bary_full[sl]

    # Contaminant C: 1-halo nonlinear galaxy-matter clustering excess (+20% at k > 0.3 h/Mpc)
    a_pk = np.linspace(0.25, 1.0, 24)
    k_pk = np.geomspace(1e-4, 20.0, 200)
    pk_fid = np.array([ccl.nonlin_matter_power(cosmo, k_pk, a) for a in a_pk])
    boost = 1.0 + 0.25 * (k_pk / 0.4) ** 2 / (1.0 + (k_pk / 0.4) ** 2)
    pk_nl_gm = ccl.Pk2D(
        a_arr=a_pk, lk_arr=np.log(k_pk), pk_arr=pk_fid * boost[None, :], is_logp=False
    )
    d_nlgm = compute_realspace_vector(
        cosmo, survey, ell, T_map, probes, gl_pk_boost=pk_nl_gm
    )
    dd_nlgm = d_nlgm - d0

    contaminants = {
        "halo_1e13_exact": dd_halo_exact,
        "halo_1e13_ext1p5": dd_halo_ext,
        "baryon_T83_gt_only": dd_bary_gt_only,
        "baryon_T83_full3x2": dd_bary_full,
        "nl_1h_gm_25pct": dd_nlgm,
    }

    r_min_grid = [2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
    results = {"r_min_grid": r_min_grid, "3x2pt": [], "2x2pt": []}

    for fam_name, fams in [
        ("3x2pt", ("NN", "NG", "GG+", "GG-")),
        ("2x2pt", ("NN", "NG")),
    ]:
        for r_min in r_min_grid:
            m = realspace_scale_cut_mask(
                cosmo, survey, probes, theta_eff, r_min_gt_mpch=r_min, families=fams
            )
            Jm = J[m]
            Cm = cov_real[np.ix_(m, m)]
            iC_no = np.linalg.inv(Cm)
            iC_pm_lens = pm_precision_matrix(Cm, U_lens[m])
            iC_pm_pair = pm_precision_matrix(Cm, U_pair[m])

            row = {"r_min_mpch": r_min, "n_d": int(np.sum(m))}
            for tag, iC in [
                ("no_pm", iC_no),
                ("pm_lens", iC_pm_lens),
                ("pm_pair", iC_pm_pair),
            ]:
                F = Jm.T @ iC @ Jm + prior_prec
                P = np.linalg.inv(F)
                sig = np.sqrt(np.diag(D_der @ P @ D_der.T))
                sub = {
                    "sigma_S8": float(sig[0]),
                    "sigma_Om": float(sig[1]),
                    "sigma_s8": float(sig[2]),
                    "biases": {},
                }
                for cname, dd in contaminants.items():
                    dtheta = P @ (Jm.T @ iC @ dd[m])
                    dder = D_der @ dtheta
                    sub["biases"][cname] = {
                        "dS8_over_sig": float(dder[0] / sig[0]),
                        "dOm_over_sig": float(dder[1] / sig[1]),
                    }
                row[tag] = sub

            # Cost of PM marginalization
            row["pm_lens_cost_S8_pct"] = 100.0 * (
                row["pm_lens"]["sigma_S8"] / row["no_pm"]["sigma_S8"] - 1.0
            )
            row["pm_lens_cost_Om_pct"] = 100.0 * (
                row["pm_lens"]["sigma_Om"] / row["no_pm"]["sigma_Om"] - 1.0
            )
            row["pm_pair_cost_S8_pct"] = 100.0 * (
                row["pm_pair"]["sigma_S8"] / row["no_pm"]["sigma_S8"] - 1.0
            )
            results[fam_name].append(row)

    out_path = out_dir / "point_mass_budget.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path} (total {time.time() - t0:.1f}s)")

    print(
        "\n=== Point-Mass Marginalization: UNIONS 3x2pt (Information Cost & Bias Elimination) ==="
    )
    for r in results["3x2pt"]:
        b_no = r["no_pm"]["biases"]
        b_pm = r["pm_lens"]["biases"]
        print(
            f"  R_min={r['r_min_mpch']:4.1f} Mpc/h (N_d={r['n_d']:3d}) | "
            f"PM cost S8: +{r['pm_lens_cost_S8_pct']:4.2f}% (pair +{r['pm_pair_cost_S8_pct']:4.2f}%) | "
            f"1h-mass |dS8|/s: {abs(b_no['halo_1e13_ext1p5']['dS8_over_sig']):5.2f} -> {abs(b_pm['halo_1e13_ext1p5']['dS8_over_sig']):5.2f} | "
            f"nl-gm |dS8|/s: {abs(b_no['nl_1h_gm_25pct']['dS8_over_sig']):5.2f} -> {abs(b_pm['nl_1h_gm_25pct']['dS8_over_sig']):5.2f} | "
            f"bary(gt) |dS8|/s: {abs(b_no['baryon_T83_gt_only']['dS8_over_sig']):4.2f} -> {abs(b_pm['baryon_T83_gt_only']['dS8_over_sig']):4.2f}"
        )


if __name__ == "__main__":
    main()
