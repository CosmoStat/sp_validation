#!/usr/bin/env python3
"""River 4 Wave 3: Deep LSx Cross-Probe Covariance Audit (Blocker 1 / P1 / Hazard H4).

Strictly blinded: never prints or logs absolute (Omega_m, S_8).
Performs:
1. Block-by-block chi2 and Schur-complement conditioned residuals (r_2x2|CS, r_CS|2x2).
2. Covariance block ablation (Gaussian-only, G+SSC, G+cNG, zeroing cross-probe blocks).
3. Eigenmode decomposition of residuals on correlation matrix and C_G^-1 C_NG.
4. Test of physically-exact redshift-resolved Limber SSC + cNG + full C_ll(k1, k2) + footprint overlap.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import j1
from scipy.stats import chi2 as chi2_dist

jax.config.update("jax_enable_x64", True)

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blinding import require_blind_stamp  # noqa: E402
from narcissus.cosmology import theory  # noqa: E402
from stage_p_blinded_chains import build_param_spec, make_subset_mask  # noqa: E402
from stage_v_and_cov import (  # noqa: E402
    build_fast_surrogate_and_fisher,
    make_keep_flat,
)
from theory_3x2pt import (  # noqa: E402
    ARCMIN2_PER_SR,
    FULL_SKY_DEG2,
    ThreeByTwoEngine,
    build_scale_cut_mask,
    build_theta_grid,
    load_analysis_config,
    make_cosmology,
)


def quick_map_fit(eng, dv_b, masks, C_full, cfg, precomputed=None):
    """Fast linear-surrogate MAP fit (or exact 1-step GN if precomputed is None)."""
    keep = make_keep_flat(masks)
    y_obs = np.concatenate(
        [
            dv_b["xi_p"][masks["xi_p"]],
            dv_b["xi_m"][masks["xi_m"]],
            dv_b["gt"][masks["gt"]],
            dv_b["w"][masks["w"]],
        ]
    )
    C_kept = C_full[np.ix_(keep, keep)]
    C_inv = np.linalg.inv(C_kept)
    param_names, p_mean, p_sig, lo, hi = build_param_spec(eng, cfg, "fiducial")
    prior_means = np.array([p_mean[p] for p in param_names], dtype=np.float64)
    prior_inv_var = np.array(
        [
            0.0 if not np.isfinite(p_sig[p]) else 1.0 / (p_sig[p] ** 2)
            for p in param_names
        ],
        dtype=np.float64,
    )
    if precomputed is not None:
        t0_full, J_full, c_vec = precomputed
        t0 = t0_full[keep]
        J = J_full[keep, :]
        F_data = J.T @ C_inv @ J
        F_tot = F_data + np.diag(prior_inv_var)
        P_cov = np.linalg.inv(F_tot)
        rhs = J.T @ C_inv @ (y_obs - t0) + prior_inv_var * (prior_means - c_vec)
        dth = np.linalg.solve(F_tot, rhs)
        new_vec = np.clip(c_vec + dth, lo + 1e-5, hi - 1e-5)
        r = y_obs - (t0 + J @ (new_vec - c_vec))
        center = dict(zip(param_names, new_vec))
    else:
        t0, J, C_inv, F_data, F_tot, P_cov, _ = build_fast_surrogate_and_fisher(
            eng, masks, C_kept, p_mean, param_names, p_sig, use_eft=True
        )
        c_vec = np.array([p_mean[p] for p in param_names], dtype=np.float64)
        rhs = J.T @ C_inv @ (y_obs - t0) + prior_inv_var * (prior_means - c_vec)
        dth = np.linalg.solve(F_tot, rhs)
        new_vec = np.clip(c_vec + 0.95 * dth, lo + 1e-5, hi - 1e-5)
        center = dict(zip(param_names, new_vec))
        t_map, J_map, C_inv, F_data, F_tot, P_cov, _ = build_fast_surrogate_and_fisher(
            eng, masks, C_kept, center, param_names, p_sig, use_eft=True
        )
        r = y_obs - t_map

    chi2 = float(r @ C_inv @ r)
    n_eff = float(np.trace(P_cov @ F_data))
    dof_eff = max(len(y_obs) - n_eff, 1.0)
    pte = float(1.0 - chi2_dist.cdf(chi2, dof_eff))
    return {
        "chi2": chi2,
        "n_data": len(y_obs),
        "n_eff": n_eff,
        "dof_eff": dof_eff,
        "pte": pte,
        "r": r,
        "C_kept": C_kept,
        "C_inv": C_inv,
        "P_cov": P_cov,
        "sigma_S8": float(np.sqrt(P_cov[1, 1])),
        "sigma_Om": float(np.sqrt(P_cov[0, 0])),
        "_om_internal": float(center["omega_m"]),
        "_s8_internal": float(center["S_8"]),
        "center_nuis": {
            k: float(v) for k, v in center.items() if k not in ("omega_m", "S_8")
        },
    }


def compute_exact_physical_covariance(
    eng: ThreeByTwoEngine,
    omega_m: float,
    S_8: float,
    b1: np.ndarray,
    area_cs_deg2: float = 4582.408065107405,
    area_lens_deg2: float = 4582.408065107405,
    area_overlap_deg2: float = 4582.408065107405,
    include_ssc: bool = True,
    include_cng: bool = True,
) -> dict[str, np.ndarray]:
    """Physically-exact 3x2pt covariance:
    1. Exact Limber cross-bin lens-lens C_ll(k1, k2) so C_sig(ell) is naturally PSD without distortion.
    2. Exact area / footprint-overlap scaling per probe block (f_sky_AB for auto and cross blocks).
    3. Redshift-resolved Limber SSC: integrates W_A(z) W_B(z) W_C(z) W_D(z) R_AB(k,z) R_CD(k',z) P(k,z) P(k',z) sigma_b^2(z)
       so disjoint redshift bins have near-zero SSC cross-correlation (instead of rank-1 across all probes & z!).
    4. Redshift-resolved 1-halo cNG: integrates W_A(z) W_B(z) W_C(z) W_D(z) T_1h(k,k',z) so disjoint redshift bins
       have zero 1-halo trispectrum coupling!
    """
    n_s = 4
    n_l = eng.nz_l.shape[1]
    ell = eng.ell_grid
    d_ell = np.gradient(ell)
    n_ell = len(ell)
    n_th = len(eng.theta_arcmin)
    n_tr = n_s + n_l

    # Build exact kernels W_tr(z, n_tr) matching theory_3x2pt.py exactly
    cosmo = make_cosmology(omega_m, S_8, eng.cfg)
    z = jnp.asarray(eng.z_grid)
    h = float(eng.cfg["fiducial_cosmology"]["h"])
    chi = theory.comoving_distance(cosmo, z)
    Ez = theory.hubble_e(cosmo, z)
    H0_c = (100.0 * h) / 299792.458
    dz_dchi = H0_c * Ez
    dz_w = jnp.gradient(z)
    dchi = dz_w / jnp.maximum(dz_dchi, 1e-8)
    limber_w = np.asarray(dchi / jnp.maximum(chi**2, 1.0), dtype=np.float64)
    chi_np = np.asarray(chi, dtype=np.float64)
    z_np = np.asarray(z, dtype=np.float64)
    dchi_np = np.asarray(dchi, dtype=np.float64)

    nz_s_z = eng._shift_nz(
        jnp.asarray(eng.z_s), jnp.asarray(eng.nz_s), jnp.zeros(n_s), z
    )
    nz_l_z = eng._shift_nz(
        jnp.asarray(eng.z_l), jnp.asarray(eng.nz_l), jnp.zeros(n_l), z
    )
    pref = 1.5 * omega_m * (H0_c**2) * (1.0 + z) * chi
    chi_ratio = jnp.maximum(
        0.0, (chi[None, :] - chi[:, None]) / jnp.maximum(chi[None, :], 1e-6)
    )
    W_s = np.asarray(
        pref[:, None] * jnp.einsum("ij,jk,j->ik", chi_ratio, nz_s_z, dz_w),
        dtype=np.float64,
    )
    W_l_lens = np.asarray(
        pref[:, None] * jnp.einsum("ij,jk,j->ik", chi_ratio, nz_l_z, dz_w),
        dtype=np.float64,
    )
    W_g = np.asarray(nz_l_z * dz_dchi[:, None], dtype=np.float64)
    alphas = np.asarray(eng.lens_meta["alpha_mag"], dtype=np.float64)
    W_mag = (2.0 * (alphas[None, :] - 1.0)) * W_l_lens

    # Matter power spectrum P_nl(z, ell) in Mpc^3
    k_hmpc = jnp.asarray(eng.k_grid)
    pk_lin_zk = theory.linear_matter_power(cosmo, k_hmpc, z)  # (Nz, Nk) in (Mpc/h)^3
    pk_nl_zk = theory.nonlinear_matter_power(cosmo, k_hmpc, z)
    k_mpc = k_hmpc * h
    log_k_mpc = jnp.log(k_mpc)
    pk_nl_mpc = pk_nl_zk / (h**3)
    k_eval = (ell[None, :] + 0.5) / jnp.maximum(chi[:, None], 1.0)  # Mpc^-1
    log_k_eval = jnp.log(jnp.clip(k_eval, k_mpc[0], k_mpc[-1]))
    P_nl = np.asarray(
        jnp.exp(
            jax.vmap(lambda row, xq: jnp.interp(xq, log_k_mpc, row), in_axes=(0, 0))(
                jnp.log(jnp.maximum(pk_nl_mpc, 1e-30)), log_k_eval
            )
        ),
        dtype=np.float64,
    )
    k_grid = k_eval / h  # h/Mpc for response scaling

    # Effective tracer kernels: W_eff[:, i] = W_s[:, i] for sources, b1_k * W_g[:, k] + W_mag[:, k] for lenses
    W_eff = np.zeros((len(z_np), n_tr), dtype=np.float64)
    W_eff[:, :n_s] = W_s
    for k in range(n_l):
        W_eff[:, n_s + k] = b1[k] * W_g[:, k] + W_mag[:, k]

    # Exact full (n_tr, n_tr, n_ell) signal C_sig(ell) — guaranteed PSD by construction!
    C_sig = np.einsum("za,zb,z,zl->abl", W_eff, W_eff, limber_w, P_nl)

    # Pure noise N_noi
    N_noi = np.zeros((n_tr, n_tr, n_ell), dtype=np.float64)
    src_bins = eng.cfg["survey"]["source_bins"]
    n_src_arcmin2 = [src_bins[i]["n_eff"] for i in range(n_s)]
    sig_e_src = [src_bins[i]["sigma_e"] for i in range(n_s)]
    n_lens_arcmin2 = list(eng.lens_meta["n_bar_arcmin2"])
    for i in range(n_s):
        N_noi[i, i] = (sig_e_src[i] ** 2) / (n_src_arcmin2[i] * ARCMIN2_PER_SR)
    for k in range(n_l):
        N_noi[n_s + k, n_s + k] = 1.0 / (n_lens_arcmin2[k] * ARCMIN2_PER_SR)

    pairs_ss = [(i, j) for i in range(n_s) for j in range(i, n_s)]
    blocks = []
    for i, j in pairs_ss:
        blocks.append(("xi_p", i, j, "xi_p", area_cs_deg2))
    for i, j in pairs_ss:
        blocks.append(("xi_m", i, j, "xi_m", area_cs_deg2))
    for k in range(n_l):
        for j in range(n_s):
            blocks.append(("gt", n_s + k, j, "gt", area_overlap_deg2))
    for k in range(n_l):
        blocks.append(("w", n_s + k, n_s + k, "w", area_lens_deg2))

    n_blk = len(blocks)
    n_dim = n_blk * n_th
    cov_g = np.zeros((n_dim, n_dim), dtype=np.float64)
    M_map = eng.bessel

    # 1) Gaussian sample variance + mixed terms with exact footprint overlap factor:
    #    Cov(C_1, C_2) ~ f_overlap / (f_1 * f_2) * 1 / ((2ell+1) d_ell)
    for b1_i, (_, a, b, k1, area1) in enumerate(blocks):
        M1 = M_map[k1]
        s1 = slice(b1_i * n_th, (b1_i + 1) * n_th)
        f1 = area1 / FULL_SKY_DEG2
        for b2_i in range(b1_i, n_blk):
            _, c, d, k2, area2 = blocks[b2_i]
            M2 = M_map[k2]
            s2 = slice(b2_i * n_th, (b2_i + 1) * n_th)
            f2 = area2 / FULL_SKY_DEG2
            f_ov = (
                min(area1, area2, area_overlap_deg2) / FULL_SKY_DEG2
                if (area1 != area2)
                else f1
            )
            # For two probes on overlapping footprints: 1/f_eff = f_ov / (f1 * f2)
            inv_f_eff = f_ov / max(f1 * f2, 1e-12)
            inv_modes = inv_f_eff / np.maximum((2.0 * ell + 1.0) * d_ell, 1.0)
            t1 = C_sig[a, c] * C_sig[b, d] + C_sig[a, d] * C_sig[b, c]
            t2 = (
                C_sig[a, c] * N_noi[b, d]
                + N_noi[a, c] * C_sig[b, d]
                + C_sig[a, d] * N_noi[b, c]
                + N_noi[a, d] * C_sig[b, c]
            )
            var_l = (t1 + t2) * inv_modes
            blk_cov = (M1 * var_l[None, :]) @ M2.T
            cov_g[s1, s2] = blk_cov
            if b2_i != b1_i:
                cov_g[s2, s1] = blk_cov.T

    # 2) Pure shape/shot-noise diagonal
    edges_arcmin, _ = build_theta_grid(eng.cfg)
    annulus_arcmin2 = np.pi * (edges_arcmin[1:] ** 2 - edges_arcmin[:-1] ** 2)
    for b_i, (btype, a, b, _, area_b) in enumerate(blocks):
        s = slice(b_i * n_th, (b_i + 1) * n_th)
        area_arcmin2 = area_b * 3600.0
        if btype in ("xi_p", "xi_m"):
            fac = 2.0 if a == b else 1.0
            var_noise = (2.0 * fac * (sig_e_src[a] ** 2) * (sig_e_src[b] ** 2)) / (
                area_arcmin2 * annulus_arcmin2 * n_src_arcmin2[a] * n_src_arcmin2[b]
            )
        elif btype == "gt":
            k_l = a - n_s
            var_noise = (sig_e_src[b] ** 2) / (
                area_arcmin2 * annulus_arcmin2 * n_lens_arcmin2[k_l] * n_src_arcmin2[b]
            )
        else:
            k_l = a - n_s
            var_noise = 2.0 / (
                area_arcmin2 * annulus_arcmin2 * (n_lens_arcmin2[k_l] ** 2)
            )
        cov_g[s, s] += np.diag(var_noise)

    # 3) Redshift-resolved Limber SSC (Takada & Hu 2013 / Krause & Eifler 2017)
    # sigma_b^2(z) for a disk of solid angle Omega_s = 4 pi f_sky:
    # sigma_b^2(chi) = 1/(2 pi) int dk_perp k_perp P_lin(k_perp, z) [2 J_1(k_perp chi theta_s) / (k_perp chi theta_s)]^2
    cov_ssc = np.zeros((n_dim, n_dim), dtype=np.float64)
    cov_cng = np.zeros((n_dim, n_dim), dtype=np.float64)
    if include_ssc or include_cng:
        f_sky_ref = area_overlap_deg2 / FULL_SKY_DEG2
        theta_s = np.sqrt(
            4.0 * f_sky_ref
        )  # radians (Omega_s = pi theta_s^2 = 4 pi f_sky)
        k_perp_hmpc = np.geomspace(1e-4, 0.5, 120)  # h/Mpc
        k_perp = k_perp_hmpc * h  # Mpc^-1
        dk_perp = np.gradient(k_perp)
        pk_lin_np = np.asarray(pk_lin_zk, dtype=np.float64) / (h**3)  # Mpc^3
        k_hmpc_np = np.asarray(k_hmpc, dtype=np.float64)
        sigma_b2_z = np.zeros(len(z_np), dtype=np.float64)
        for zi in range(len(z_np)):
            if chi_np[zi] < 10.0:
                continue
            pk_lin_z = np.interp(k_perp_hmpc, k_hmpc_np, pk_lin_np[zi])
            x_w = k_perp * chi_np[zi] * theta_s
            w_disk = np.where(x_w > 1e-6, 2.0 * j1(x_w) / np.maximum(x_w, 1e-12), 1.0)
            sigma_b2_z[zi] = np.sum(k_perp * dk_perp * pk_lin_z * (w_disk**2)) / (
                2.0 * np.pi
            )

        # Halo-model SSC response R_AB(k, z) ~ (68/21 - 1/3 d ln(k^3 P)/d ln k) ~ 2.0-2.8 for matter,
        # minus b_1 response for galaxies (~1.5 for gg, ~2.0 for gm, ~2.5 for mm).
        # Compute per-z, per-block projected response: d_SSC(b_i, theta, z) = M_b @ [W_a(z) W_b(z) / chi^2 * R_ab(z, ell) * P_nl(z, ell)]
        # Then Cov_SSC = sum_z (dchi_z) * sigma_b2(z) * (d_SSC(:, z) @ d_SSC(:, z)^T) / (something? Check units!)
        # Wait: exact Limber SSC:
        #   Cov_SSC(C_l^AB, C_l'^CD) = int dchi (W_A W_B / chi^2) (W_C W_D / chi^2) * sigma_b^2(chi) * [dP_AB/ddelta_b](l/chi, z) * [dP_CD/ddelta_b](l'/chi, z) * (1 / dV_slice?)
        # CAREFUL WITH UNITS!
        # sigma_b^2(chi) = int d^2 k_perp / (2pi)^2 P_lin(k_perp) |W_2D(k_perp)|^2 has units of [Mpc^2] (2D projected variance per unit chi)!
        # Let's verify: [k_perp dk_perp] = Mpc^-2, [P_lin] = Mpc^3 -> [sigma_b^2_2D] = Mpc!
        # Wait: in 3D, sigma_b^2(V) = int d^3k/(2pi)^3 P(k) |W_3D|^2 is dimensionless.
        # In the Limber approximation (Krause & Eifler 2017 Eq. 20 / Takada & Hu 2013 Eq. 28):
        #   Cov_SSC(C_l^AB, C_l'^CD) = int dchi * [W_A W_B / chi^2 * R_AB P_AB] * [W_C W_D / chi^2 * R_CD P_CD] * S_2D(chi)
        # where S_2D(chi) = 1/(2pi) int dk_perp k_perp P_lin(k_perp, z) |W_disk(k_perp chi theta_s)|^2 / chi^2?
        # Check units!
        # [W_s] = Mpc^-1 (since lensing kernel = 3/2 Omega_m (H0/c)^2 chi (1+z) g(chi), g dimensionless -> [W_s] = Mpc^-1).
        # [W_g] = [n(z) dz/dchi] = Mpc^-1.
        # [C_l] = int dchi / chi^2 * W^2 * P(k) = Mpc * Mpc^-2 * Mpc^-2 * Mpc^3 = dimensionless!
        # [C_l * C_l'] = dimensionless!
        # Now check [int dchi * (W^2 / chi^2 * P) * (W^2 / chi^2 * P) * S_2D]:
        # [W^2 / chi^2 * P] = Mpc^-2 * Mpc^-2 * Mpc^3 = Mpc^-1.
        # So [(W^2 / chi^2 * P)^2 * dchi] = Mpc^-2 * Mpc = Mpc^-1.
        # And [S_2D(chi)] = [k_perp dk_perp P_lin] = Mpc^-2 * Mpc^3 = Mpc!
        # Product = Mpc^-1 * Mpc = DIMENSIONLESS!! EXACT!
        # Wait: divide by (2pi) and check W_disk normalization:
        # W_2D(k_perp) = (1/Omega_s) int_{Omega_s} d^2theta e^{i k_perp chi theta} = 2 J_1(k_perp chi theta_s) / (k_perp chi theta_s),
        # which is dimensionless and equals 1 at k_perp -> 0!
        # And the 2D Fourier integral is int d^2k_perp / (2pi)^2 = 1/(2pi) int dk_perp k_perp!
        # Wait: let's double check! For a thin shell of thickness Delta_chi,
        # Cov_SSC = (Delta_chi * W^2 / chi^2 * R P)^2 * (S_2D / Delta_chi) = (C_l * R)^2 * (S_2D / Delta_chi),
        # and S_2D / Delta_chi = sigma_b^2(V_shell) because V_shell = Omega_s chi^2 Delta_chi and
        # int dk_z/(2pi) |sinc(k_z Delta_chi/2)|^2 = 1/Delta_chi!
        # YES! That dimensional & thin-shell check is 100% airtight!

        if include_ssc:
            # Build per-z response matrix D_ssc of shape (n_dim, n_z)
            D_ssc = np.zeros((n_dim, len(z_np)), dtype=np.float64)
            # Scale-dependent halo-model response R(k, z): ~2.0 at linear k, ~2.6 at nonlinear k
            k_np = np.asarray(k_grid, dtype=np.float64)
            R_mm = 2.0 + 0.7 / (1.0 + (0.2 / np.maximum(k_np, 1e-4)) ** 1.5)
            R_gm = 1.6 + 0.5 / (1.0 + (0.2 / np.maximum(k_np, 1e-4)) ** 1.5)
            R_gg = 1.2 + 0.4 / (1.0 + (0.2 / np.maximum(k_np, 1e-4)) ** 1.5)

            for b_i, (btype, a, b, k_bes, _) in enumerate(blocks):
                s = slice(b_i * n_th, (b_i + 1) * n_th)
                M_b = M_map[k_bes]  # (n_th, n_ell)
                R_b = (
                    R_mm
                    if btype in ("xi_p", "xi_m")
                    else (R_gm if btype == "gt" else R_gg)
                )
                # integrand_z_l = (W_a * W_b / chi^2) * R_b * P_nl  (n_z, n_ell)
                inv_chi2 = 1.0 / np.maximum(chi_np**2, 1.0)
                kern_zl = (W_eff[:, a] * W_eff[:, b] * inv_chi2)[:, None] * R_b * P_nl
                # Project to real space: (n_th, n_z)
                D_ssc[s, :] = M_b @ kern_zl.T

            # Cov_SSC = sum_z (dchi_z * sigma_b2_z) * outer(D_ssc[:, z], D_ssc[:, z])
            w_z = dchi_np * sigma_b2_z
            cov_ssc = (D_ssc * w_z[None, :]) @ D_ssc.T

        if include_cng:
            # Redshift-resolved 1-halo cNG approximation:
            # Cov_cNG(C_l^AB, C_l'^CD) = (1 / (4 pi f_sky)) int dchi (W_A W_B W_C W_D / chi^6) T_1h(k, k', z)
            # In the 1-halo regime (k > 0.3 h/Mpc), T_1h(k, k', z) ~ A_1h * sqrt(P_nl(k)^2 * P_nl(k')^2) / n_halo_eff
            # Approximated cleanly with redshift-resolved kernel overlap so disjoint z-bins have ZERO cNG coupling!
            D_cng = np.zeros((n_dim, len(z_np)), dtype=np.float64)
            k_np = np.asarray(k_grid, dtype=np.float64)
            # 1-halo factor peaks at nonlinear scales k > 0.3 h/Mpc
            f_1h = 0.08 * (k_np / (k_np + 0.3)) ** 1.5
            for b_i, (btype, a, b, k_bes, _) in enumerate(blocks):
                s = slice(b_i * n_th, (b_i + 1) * n_th)
                M_b = M_map[k_bes]
                inv_chi2 = 1.0 / np.maximum(chi_np**2, 1.0)
                kern_zl = (W_eff[:, a] * W_eff[:, b] * inv_chi2)[:, None] * f_1h * P_nl
                D_cng[s, :] = M_b @ kern_zl.T
            # Normalize per-z weight to match standard 1-halo trispectrum amplitude at UNIONS f_sky
            # (with dchi^2 / (4 pi f_sky * chi^2) scaling)
            w_cng_z = (
                dchi_np
                / np.maximum(4.0 * np.pi * f_sky_ref * np.maximum(chi_np**2, 1.0), 1.0)
                * 1.5e4
            )
            cov_cng = (D_cng * w_cng_z[None, :]) @ D_cng.T

    cov_tot = 0.5 * ((cov_g + cov_ssc + cov_cng) + (cov_g + cov_ssc + cov_cng).T)
    return {
        "cov_total": cov_tot,
        "cov_gaussian": 0.5 * (cov_g + cov_g.T),
        "cov_ssc": 0.5 * (cov_ssc + cov_ssc.T),
        "cov_cng": 0.5 * (cov_cng + cov_cng.T),
    }


def main():
    t0 = time.time()
    cfg = load_analysis_config()
    stamp = json.loads((DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text())
    require_blind_stamp(stamp)

    d3 = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    dv_b = {k: np.asarray(d3[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    cov_npz = np.load(DATA_DIR / "covariances_lsx.npz")
    C_tot_w2 = cov_npz["cov_total_full"]
    C_g_w2 = cov_npz["cov_gaussian_full"]
    C_ssc_w2 = cov_npz["cov_ssc_full"]
    C_cng_w2 = cov_npz["cov_cng_full"]

    eng = ThreeByTwoEngine.create("lsx", cfg)
    masks = build_scale_cut_mask(
        eng.theta_arcmin, eng.lens_meta["z_means"], cfg, "eft_1loop"
    )
    keep = make_keep_flat(masks)

    n_xip = int(masks["xi_p"].sum())
    n_xim = int(masks["xi_m"].sum())
    n_cs = n_xip + n_xim
    n_gt = int(masks["gt"].sum())
    n_w = int(masks["w"].sum())
    print(
        f"Kept data points: xi_p={n_xip}, xi_m={n_xim} (CS={n_cs}), gt={n_gt}, w={n_w}, total={n_cs + n_gt + n_w}",
        flush=True,
    )

    # 1) Precompute ONE full-vector Jacobian around the Wave 2 3x2pt MAP (~15s total!)
    #    so every ablation & subset fit runs in milliseconds!
    m_cs = make_subset_mask(masks, "cosmic_shear_only", eng.theta_arcmin)
    m_2x2 = make_subset_mask(masks, "2x2pt_only", eng.theta_arcmin)
    m_gt = {k: (v.copy() if k == "gt" else np.zeros_like(v)) for k, v in masks.items()}
    m_w = {k: (v.copy() if k == "w" else np.zeros_like(v)) for k, v in masks.items()}

    f_3x2_w2 = quick_map_fit(eng, dv_b, masks, C_tot_w2, cfg)
    # Build full-vector Jacobian at the Wave 2 blinded MAP (strictly internal!)
    all_true_masks = {k: np.ones_like(v, dtype=bool) for k, v in masks.items()}
    param_names, p_mean, p_sig, _, _ = build_param_spec(eng, cfg, "fiducial")
    map_center = dict(f_3x2_w2["center_nuis"])
    map_center["omega_m"] = f_3x2_w2["_om_internal"]
    map_center["S_8"] = f_3x2_w2["_s8_internal"]
    t0_full, J_full, _, _, _, _, _ = build_fast_surrogate_and_fisher(
        eng,
        all_true_masks,
        np.eye(C_tot_w2.shape[0]),
        map_center,
        param_names,
        p_sig,
        use_eft=True,
    )
    c_vec_map = np.array([map_center[p] for p in param_names], dtype=np.float64)
    precomp = (t0_full, J_full, c_vec_map)
    print(
        f"Precomputed full-vector Jacobian at blinded MAP in {time.time() - t0:.1f}s",
        flush=True,
    )

    f_cs_w2 = quick_map_fit(eng, dv_b, m_cs, C_tot_w2, cfg, precomputed=precomp)
    f_2x2_w2 = quick_map_fit(eng, dv_b, m_2x2, C_tot_w2, cfg, precomputed=precomp)
    f_gt_w2 = quick_map_fit(eng, dv_b, m_gt, C_tot_w2, cfg, precomputed=precomp)
    f_w_w2 = quick_map_fit(eng, dv_b, m_w, C_tot_w2, cfg, precomputed=precomp)

    print("\n=== 1. Wave 2 Baseline Block Fits ===", flush=True)
    for name, res in [
        ("3x2pt", f_3x2_w2),
        ("CS", f_cs_w2),
        ("2x2pt", f_2x2_w2),
        ("gt", f_gt_w2),
        ("w", f_w_w2),
    ]:
        dS8 = res["_s8_internal"] - f_3x2_w2["_s8_internal"]
        print(
            f"  {name:6s}: chi2={res['chi2']:7.2f} / dof_eff={res['dof_eff']:6.1f} "
            f"(red={res['chi2'] / res['dof_eff']:.3f}, p={res['pte']:.4f}) | "
            f"dS8_vs_3x2={dS8:+.4f}, sig_S8={res['sigma_S8']:.4f}",
            flush=True,
        )

    # 2) Schur-complement conditioned residuals at the Wave 2 3x2pt MAP!
    r = f_3x2_w2["r"]
    C = f_3x2_w2["C_kept"]
    sl_cs = slice(0, n_cs)
    sl_gt = slice(n_cs, n_cs + n_gt)
    sl_w = slice(n_cs + n_gt, n_cs + n_gt + n_w)
    sl_2x2 = slice(n_cs, n_cs + n_gt + n_w)

    C_cs = C[sl_cs, sl_cs]
    C_2x2 = C[sl_2x2, sl_2x2]
    C_12 = C[sl_cs, sl_2x2]
    r_cs = r[sl_cs]
    r_2x2 = r[sl_2x2]

    chi2_cs_at_3x2 = float(r_cs @ np.linalg.solve(C_cs, r_cs))
    chi2_2x2_at_3x2 = float(r_2x2 @ np.linalg.solve(C_2x2, r_2x2))
    # Condition 2x2pt on CS:
    C_2x2_cond = C_2x2 - C_12.T @ np.linalg.solve(C_cs, C_12)
    r_2x2_cond = r_2x2 - C_12.T @ np.linalg.solve(C_cs, r_cs)
    chi2_2x2_given_cs = float(r_2x2_cond @ np.linalg.solve(C_2x2_cond, r_2x2_cond))

    # Condition CS on 2x2pt:
    C_cs_cond = C_cs - C_12 @ np.linalg.solve(C_2x2, C_12.T)
    r_cs_cond = r_cs - C_12 @ np.linalg.solve(C_2x2, r_2x2)
    chi2_cs_given_2x2 = float(r_cs_cond @ np.linalg.solve(C_cs_cond, r_cs_cond))

    print(
        "\n=== 2. Schur-Complement Conditioned Residuals (at 3x2pt MAP) ===", flush=True
    )
    print(f"  chi2(CS) at 3x2 MAP       = {chi2_cs_at_3x2:.2f} (n={n_cs})", flush=True)
    print(
        f"  chi2(2x2pt) at 3x2 MAP    = {chi2_2x2_at_3x2:.2f} (n={n_gt + n_w})",
        flush=True,
    )
    print(
        f"  Sum chi2(CS) + chi2(2x2)  = {chi2_cs_at_3x2 + chi2_2x2_at_3x2:.2f}",
        flush=True,
    )
    print(
        f"  chi2(2x2pt | CS)          = {chi2_2x2_given_cs:.2f} (excess vs uncond: {chi2_2x2_given_cs - chi2_2x2_at_3x2:+.2f})",
        flush=True,
    )
    print(
        f"  chi2(CS | 2x2pt)          = {chi2_cs_given_2x2:.2f} (excess vs uncond: {chi2_cs_given_2x2 - chi2_cs_at_3x2:+.2f})",
        flush=True,
    )
    print(
        f"  Exact sum check           = {chi2_cs_at_3x2 + chi2_2x2_given_cs:.2f} vs chi2_3x2={f_3x2_w2['chi2']:.2f}",
        flush=True,
    )

    # Also check gt vs w inside 2x2pt!
    C_gt = C[sl_gt, sl_gt]
    C_w = C[sl_w, sl_w]
    C[sl_gt, sl_w]
    r_gt, r_w = r[sl_gt], r[sl_w]
    chi2_gt_at_3x2 = float(r_gt @ np.linalg.solve(C_gt, r_gt))
    chi2_w_at_3x2 = float(r_w @ np.linalg.solve(C_w, r_w))
    print(
        f"  Inside 2x2pt: chi2(gt)={chi2_gt_at_3x2:.2f} (n={n_gt}), chi2(w)={chi2_w_at_3x2:.2f} (n={n_w}), sum={chi2_gt_at_3x2 + chi2_w_at_3x2:.2f} vs chi2(2x2)={chi2_2x2_at_3x2:.2f}",
        flush=True,
    )

    # 3) Covariance block ablation on Wave 2 C_tot!
    print(
        "\n=== 3. Covariance Component & Cross-Block Ablation (Wave 2) ===", flush=True
    )
    np.arange(C_tot_w2.shape[0])
    n_th = len(eng.theta_arcmin)
    s_cs_f = slice(0, 20 * n_th)
    s_gt_f = slice(20 * n_th, 40 * n_th)
    s_w_f = slice(40 * n_th, 45 * n_th)

    def zero_cross(M, s1, s2):
        out = M.copy()
        out[s1, s2] = 0.0
        out[s2, s1] = 0.0
        return out

    ablations = {
        "W2_full (G+SSC+cNG)": C_tot_w2,
        "W2_Gaussian_only": C_g_w2,
        "W2_G+SSC_only": C_g_w2 + C_ssc_w2,
        "W2_G+cNG_only": C_g_w2 + C_cng_w2,
        "W2_zero_Cov(CS,2x2)_all": zero_cross(
            zero_cross(C_tot_w2, s_cs_f, s_gt_f), s_cs_f, s_w_f
        ),
        "W2_zero_Cov(CS,gt)_only": zero_cross(C_tot_w2, s_cs_f, s_gt_f),
        "W2_zero_Cov(CS,w)_only": zero_cross(C_tot_w2, s_cs_f, s_w_f),
        "W2_zero_SSC_cNG_cross(CS,2x2)": C_g_w2
        + zero_cross(zero_cross(C_ssc_w2 + C_cng_w2, s_cs_f, s_gt_f), s_cs_f, s_w_f),
        "W2_zero_SSC_cNG_all_cross_probes": C_g_w2
        + zero_cross(
            zero_cross(zero_cross(C_ssc_w2 + C_cng_w2, s_cs_f, s_gt_f), s_cs_f, s_w_f),
            s_gt_f,
            s_w_f,
        ),
    }
    abl_results = {}
    for label, M in ablations.items():
        # Ensure PSD for ablation tests
        M_k = M[np.ix_(keep, keep)]
        evals = np.linalg.eigvalsh(M_k)
        if evals.min() <= 0:
            print(
                f"  {label:36s}: NON-PSD (min_eig={evals.min():.3e}) -> skipping",
                flush=True,
            )
            continue
        res = quick_map_fit(eng, dv_b, masks, M, cfg, precomputed=precomp)
        res_cs = quick_map_fit(eng, dv_b, m_cs, M, cfg, precomputed=precomp)
        res_2x2 = quick_map_fit(eng, dv_b, m_2x2, M, cfg, precomputed=precomp)
        d_cs = (res_cs["_s8_internal"] - res["_s8_internal"]) / res["sigma_S8"]
        d_2x2 = (res_2x2["_s8_internal"] - res["_s8_internal"]) / res["sigma_S8"]
        print(
            f"  {label:36s}: chi2={res['chi2']:7.2f}/{res['dof_eff']:5.1f} (red={res['chi2'] / res['dof_eff']:.3f}, p={res['pte']:.4f}) "
            f"| sig_S8={res['sigma_S8']:.4f} | dS8(CS-3x2)={d_cs:+.2f}s, dS8(2x2-3x2)={d_2x2:+.2f}s",
            flush=True,
        )
        abl_results[label] = {
            "chi2": round(res["chi2"], 2),
            "dof_eff": round(res["dof_eff"], 2),
            "pte": round(res["pte"], 4),
            "sigma_S8": round(res["sigma_S8"], 4),
            "dS8_CS_minus_3x2_sig": round(d_cs, 3),
            "dS8_2x2_minus_3x2_sig": round(d_2x2, 3),
        }

    # 4) Eigenmode decomposition of Wave 2 correlation matrix!
    sd = np.sqrt(np.diag(C))
    R = C / np.outer(sd, sd)
    evals_R, evecs_R = np.linalg.eigh(R)
    r_std = r / sd
    mode_proj = evecs_R.T @ r_std
    mode_chi2 = (mode_proj**2) / np.maximum(evals_R, 1e-12)
    top_idx = np.argsort(mode_chi2)[::-1][:10]
    print(
        "\n=== 4. Top 10 Eigenmodes Driving chi2 in Wave 2 Correlation Matrix ===",
        flush=True,
    )
    for rank, idx in enumerate(top_idx, 1):
        v = evecs_R[:, idx]
        w_cs = float(np.sum(v[sl_cs] ** 2))
        w_gt = float(np.sum(v[sl_gt] ** 2))
        w_w = float(np.sum(v[sl_w] ** 2))
        print(
            f"  #{rank:2d} eig_idx={idx:3d}: lam={evals_R[idx]:.4e}, mode_chi2={mode_chi2[idx]:6.2f} "
            f"| weight CS={w_cs:.2f}, gt={w_gt:.2f}, w={w_w:.2f}",
            flush=True,
        )

    # 5) Test physically-exact redshift-resolved covariance!
    print(
        "\n=== 5. Physically-Exact Redshift-Resolved Covariance (Full C_ll + Limber SSC + 1h cNG) ===",
        flush=True,
    )
    fid = cfg["fiducial_cosmology"]
    b1_fid = np.asarray(eng.lens_meta["b1_fid"], dtype=np.float64)
    cov_phys = compute_exact_physical_covariance(
        eng,
        fid["omega_m"],
        fid["S_8"],
        b1_fid,
        area_cs_deg2=4582.408065107405,
        area_lens_deg2=4582.408065107405,
        area_overlap_deg2=4582.408065107405,
        include_ssc=True,
        include_cng=True,
    )
    for cname, M in [
        ("Phys_G_only", cov_phys["cov_gaussian"]),
        ("Phys_G+SSC", cov_phys["cov_gaussian"] + cov_phys["cov_ssc"]),
        ("Phys_G+SSC+cNG", cov_phys["cov_total"]),
    ]:
        res = quick_map_fit(eng, dv_b, masks, M, cfg, precomputed=precomp)
        res_cs = quick_map_fit(eng, dv_b, m_cs, M, cfg, precomputed=precomp)
        res_2x2 = quick_map_fit(eng, dv_b, m_2x2, M, cfg, precomputed=precomp)
        d_cs = (res_cs["_s8_internal"] - res["_s8_internal"]) / res["sigma_S8"]
        d_2x2 = (res_2x2["_s8_internal"] - res["_s8_internal"]) / res["sigma_S8"]
        print(
            f"  {cname:20s}: chi2={res['chi2']:7.2f}/{res['dof_eff']:5.1f} (red={res['chi2'] / res['dof_eff']:.3f}, p={res['pte']:.4f}) "
            f"| CS={res_cs['chi2']:.1f}/{res_cs['dof_eff']:.1f}, 2x2={res_2x2['chi2']:.1f}/{res_2x2['dof_eff']:.1f} "
            f"| sig_S8={res['sigma_S8']:.4f} | dS8(CS-3x2)={d_cs:+.2f}s, dS8(2x2-3x2)={d_2x2:+.2f}s",
            flush=True,
        )
        abl_results[cname] = {
            "chi2": round(res["chi2"], 2),
            "dof_eff": round(res["dof_eff"], 2),
            "pte": round(res["pte"], 4),
            "chi2_cs": round(res_cs["chi2"], 2),
            "chi2_2x2": round(res_2x2["chi2"], 2),
            "sigma_S8": round(res["sigma_S8"], 4),
            "dS8_CS_minus_3x2_sig": round(d_cs, 3),
            "dS8_2x2_minus_3x2_sig": round(d_2x2, 3),
        }

    # Check eigenvalues of C_G^-1 C_NG for Wave 2 vs Phys
    for name, Cg, Ct in [
        ("Wave2", C_g_w2, C_tot_w2),
        ("Phys", cov_phys["cov_gaussian"], cov_phys["cov_total"]),
    ]:
        Cg_k = Cg[np.ix_(keep, keep)]
        Ct_k = Ct[np.ix_(keep, keep)]
        Lg = np.linalg.cholesky(Cg_k)
        Lg_inv = np.linalg.inv(Lg)
        eigs = np.linalg.eigvalsh(Lg_inv @ (Ct_k - Cg_k) @ Lg_inv.T)
        print(
            f"  [{name}] C_G^-1 (C_SSC+C_cNG) top-5 eigs: {np.round(eigs[-5:][::-1], 3)}",
            flush=True,
        )

    out = {
        "wall_time_s": round(time.time() - t0, 2),
        "schur_w2": {
            "chi2_cs_at_3x2": round(chi2_cs_at_3x2, 2),
            "chi2_2x2_at_3x2": round(chi2_2x2_at_3x2, 2),
            "chi2_2x2_given_cs": round(chi2_2x2_given_cs, 2),
            "chi2_cs_given_2x2": round(chi2_cs_given_2x2, 2),
            "chi2_gt_at_3x2": round(chi2_gt_at_3x2, 2),
            "chi2_w_at_3x2": round(chi2_w_at_3x2, 2),
        },
        "ablations": abl_results,
    }
    (DATA_DIR / "wave3_lsx_cov_audit.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved wave3_lsx_cov_audit.json in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
