"""Exact Multi-Footprint (Hybrid) 3x2pt Analytic Covariance Engine (Gaussian + SSC + cNG).

Replaces conservative common-overlap single-area scaling (e.g. downgrading all 5 lens bins
to L5_unwise_bright's 3,073 deg^2) with exact per-block footprint areas and exact Gram-matrix
overlap scaling across distinct footprints:
  - Cosmic shear (xi_+, xi_-): A_cs = 4,582.41 deg^2
  - Optical lenses L1-L4 (w, gamma_t): A_opt = 3,722.43 deg^2 (opt_4bin_strat_q70 clean_5b)
  - High-z L5_unwise_bright (w, gamma_t): A_l5 = 3,073.17 deg^2 (subset of clean_5b)

Mathematical PSD guarantee:
  Let Omega_p (p = 1..M) be the distinct survey footprints with sky fractions f_p = A_p / A_sky
  and pairwise overlap fractions f_pq = Area(Omega_p cap Omega_q) / A_sky.
  1. Gaussian sample-variance + mixed terms:
     For blocks on footprints p and q, the mode-counting prefactor is
       G_pq = f_pq / (f_p * f_q) = (1 / 4pi) int_{S^2} (1_{Omega_p} / f_p) (1_{Omega_q} / f_q) dOmega,
     which is a Gram matrix of indicator functions and hence strictly positive semi-definite (PSD).
     By the Schur product theorem, its Hadamard product with the full-sky PSD Gaussian covariance
     is strictly PSD.
  2. Pure shot/shape-noise diagonal:
     Each diagonal block uses its own exact footprint area A_b (strictly positive diagonal).
  3. Redshift-resolved SSC:
     At each redshift z, the cross-footprint super-sample variance matrix is
       Sigma_b(p, q; z) = [f_pq / sqrt(f_p * f_q)] * int (k dk / 2pi) P_lin(k, z) W_p(k chi) W_q(k chi),
     the Hadamard product of two PSD Gram matrices, hence strictly PSD. Eigendecomposing the
     tiny (M x M) matrix Sigma_b(z) yields an exact sum of PSD outer products.
  4. Redshift-resolved 1-halo cNG:
     Scales by the exact same PSD Gram matrix G_pq = f_pq / (f_p * f_q), assembled via
     eigendecomposition of G_pq into an exact sum of PSD outer products.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import j1

from narcissus.cosmology import theory
from theory_3x2pt import (
    ARCMIN2_PER_SR,
    FULL_SKY_DEG2,
    ThreeByTwoEngine,
    build_theta_grid,
    make_cosmology,
)


def build_footprint_gram_matrices(
    areas_deg2: list[float] | np.ndarray,
    overlap_deg2: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Build exact sky-fraction vectors and PSD Gram matrices for M footprints.

    If `overlap_deg2` is None, assumes nested footprints so Area(p cap q) = min(A_p, A_q).
    """
    areas = np.asarray(areas_deg2, dtype=np.float64)
    if np.any(areas <= 0.0):
        raise ValueError("All footprint areas must be strictly positive.")
    m = len(areas)
    if overlap_deg2 is None:
        ov = np.minimum(areas[:, None], areas[None, :])
    else:
        ov = np.asarray(overlap_deg2, dtype=np.float64)
        if ov.shape != (m, m):
            raise ValueError(f"overlap_deg2 shape {ov.shape} != ({m}, {m})")
        ov = 0.5 * (ov + ov.T)
        if np.any(ov < 0.0) or np.any(ov > np.minimum(areas[:, None], areas[None, :]) + 1e-6):
            raise ValueError("Invalid overlap matrix: must satisfy 0 <= A_pq <= min(A_p, A_q).")

    f = areas / FULL_SKY_DEG2
    f_ov = ov / FULL_SKY_DEG2
    # G_mode[p, q] = f_pq / (f_p * f_q)  [units: inverse f_sky]
    G_mode = f_ov / np.maximum(np.outer(f, f), 1e-18)
    # C_ov[p, q] = f_pq / sqrt(f_p * f_q) in [0, 1] (overlap correlation Gram matrix)
    C_ov = f_ov / np.maximum(np.sqrt(np.outer(f, f)), 1e-18)
    return {
        "areas_deg2": areas,
        "overlap_deg2": ov,
        "f_sky": f,
        "f_ov": f_ov,
        "G_mode": 0.5 * (G_mode + G_mode.T),
        "C_ov": 0.5 * (C_ov + C_ov.T),
    }


def compute_hybrid_footprint_covariance(
    eng: ThreeByTwoEngine,
    omega_m: float,
    S_8: float,
    b1: np.ndarray,
    area_cs_deg2: float = 4582.408065107405,
    area_lens_per_bin_deg2: list[float] | np.ndarray | None = None,
    area_gt_per_bin_deg2: list[float] | np.ndarray | None = None,
    n_lens_arcmin2_override: list[float] | None = None,
    include_ssc: bool = True,
    include_cng: bool = True,
) -> dict[str, np.ndarray | dict]:
    """Compute exact multi-footprint (hybrid) 3x2pt analytic covariance: Gaussian + SSC + cNG.

    Parameters
    ----------
    eng : ThreeByTwoEngine
        Configured 3x2pt theory engine (4 source bins + n_l lens bins).
    omega_m, S_8, b1 : float, float, ndarray
        Fiducial cosmology and linear galaxy biases for covariance evaluation.
    area_cs_deg2 : float
        Effective area of cosmic shear (xi_+, xi_-).
    area_lens_per_bin_deg2 : sequence of float, optional
        Effective area of w(theta) for each lens bin k = 0..n_l-1.
        Defaults to [area_cs_deg2] * n_l.
    area_gt_per_bin_deg2 : sequence of float, optional
        Effective overlap area of gamma_t(L_k x S) for each lens bin k = 0..n_l-1.
        Defaults to min(area_cs_deg2, area_lens_per_bin_deg2[k]) for nested footprints.
    n_lens_arcmin2_override : list of float, optional
        Override lens number densities in arcmin^-2.
    include_ssc, include_cng : bool
        Include redshift-resolved SSC and 1-halo cNG terms.

    Returns
    -------
    dict with keys:
      'cov_total', 'cov_gaussian', 'cov_ssc', 'cov_cng', 'diagnostics'
    """
    n_s = 4
    n_l = eng.nz_l.shape[1]
    ell = eng.ell_grid
    d_ell = np.gradient(ell)
    n_ell = len(ell)
    n_th = len(eng.theta_arcmin)
    n_tr = n_s + n_l

    if area_lens_per_bin_deg2 is None:
        a_lens = np.full(n_l, float(area_cs_deg2), dtype=np.float64)
    else:
        a_lens = np.asarray(area_lens_per_bin_deg2, dtype=np.float64)
        if a_lens.shape != (n_l,):
            raise ValueError(f"area_lens_per_bin_deg2 length {len(a_lens)} != n_l ({n_l})")

    if area_gt_per_bin_deg2 is None:
        a_gt = np.minimum(float(area_cs_deg2), a_lens)
    else:
        a_gt = np.asarray(area_gt_per_bin_deg2, dtype=np.float64)
        if a_gt.shape != (n_l,):
            raise ValueError(f"area_gt_per_bin_deg2 length {len(a_gt)} != n_l ({n_l})")

    # Build unique sorted footprint registry (nested footprints: smaller is subset of larger)
    all_block_areas = [float(area_cs_deg2)] + list(a_gt) + list(a_lens)
    uniq_areas = sorted(set(round(a, 6) for a in all_block_areas))
    area_to_fp = {a: idx for idx, a in enumerate(uniq_areas)}
    n_fp = len(uniq_areas)
    gram = build_footprint_gram_matrices(uniq_areas)
    G_mode = gram["G_mode"]  # (n_fp, n_fp)
    C_ov = gram["C_ov"]      # (n_fp, n_fp)
    f_fp = gram["f_sky"]     # (n_fp,)

    # Limber kernels & power spectra (matching compute_physical_covariance exactly)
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

    k_hmpc = jnp.asarray(eng.k_grid)
    pk_lin_zk = theory.linear_matter_power(cosmo, k_hmpc, z)
    pk_nl_zk = theory.nonlinear_matter_power(cosmo, k_hmpc, z)
    k_mpc = k_hmpc * h
    log_k_mpc = jnp.log(k_mpc)
    pk_nl_mpc = pk_nl_zk / (h**3)
    k_eval = (ell[None, :] + 0.5) / jnp.maximum(chi[:, None], 1.0)
    log_k_eval = jnp.log(jnp.clip(k_eval, k_mpc[0], k_mpc[-1]))
    P_nl = np.asarray(
        jnp.exp(
            jax.vmap(lambda row, xq: jnp.interp(xq, log_k_mpc, row), in_axes=(0, 0))(
                jnp.log(jnp.maximum(pk_nl_mpc, 1e-30)), log_k_eval
            )
        ),
        dtype=np.float64,
    )
    k_grid = np.asarray(k_eval / h, dtype=np.float64)

    W_eff = np.zeros((len(z_np), n_tr), dtype=np.float64)
    W_eff[:, :n_s] = W_s
    for k in range(n_l):
        W_eff[:, n_s + k] = b1[k] * W_g[:, k] + W_mag[:, k]

    C_sig = np.einsum("za,zb,z,zl->abl", W_eff, W_eff, limber_w, P_nl)

    N_noi = np.zeros((n_tr, n_tr, n_ell), dtype=np.float64)
    src_bins = eng.cfg["survey"]["source_bins"]
    n_src_arcmin2 = [src_bins[i]["n_eff"] for i in range(n_s)]
    sig_e_src = [src_bins[i]["sigma_e"] for i in range(n_s)]
    n_lens_arcmin2 = (
        list(n_lens_arcmin2_override)
        if n_lens_arcmin2_override is not None
        else list(eng.lens_meta["n_bar_arcmin2"])
    )
    for i in range(n_s):
        N_noi[i, i] = (sig_e_src[i] ** 2) / (n_src_arcmin2[i] * ARCMIN2_PER_SR)
    for k in range(n_l):
        N_noi[n_s + k, n_s + k] = 1.0 / (n_lens_arcmin2[k] * ARCMIN2_PER_SR)

    # Block specification: (btype, tr_a, tr_b, bessel_key, area_deg2, fp_idx)
    pairs_ss = [(i, j) for i in range(n_s) for j in range(i, n_s)]
    blocks = []
    fp_cs = area_to_fp[round(float(area_cs_deg2), 6)]
    for i, j in pairs_ss:
        blocks.append(("xi_p", i, j, "xi_p", float(area_cs_deg2), fp_cs))
    for i, j in pairs_ss:
        blocks.append(("xi_m", i, j, "xi_m", float(area_cs_deg2), fp_cs))
    for k in range(n_l):
        a_k = float(a_gt[k])
        fp_k = area_to_fp[round(a_k, 6)]
        for j in range(n_s):
            blocks.append(("gt", n_s + k, j, "gt", a_k, fp_k))
    for k in range(n_l):
        a_k = float(a_lens[k])
        fp_k = area_to_fp[round(a_k, 6)]
        blocks.append(("w", n_s + k, n_s + k, "w", a_k, fp_k))

    n_blk = len(blocks)
    n_dim = n_blk * n_th
    cov_g = np.zeros((n_dim, n_dim), dtype=np.float64)
    M_map = eng.bessel
    inv_ell_modes = 1.0 / np.maximum((2.0 * ell + 1.0) * d_ell, 1.0)

    # 1) Gaussian sample-variance + mixed terms with exact Gram factor G_mode[fp1, fp2]
    for b1_i, (_, a, b, k1, _, fp1) in enumerate(blocks):
        M1 = M_map[k1]
        s1 = slice(b1_i * n_th, (b1_i + 1) * n_th)
        for b2_i in range(b1_i, n_blk):
            _, c, d, k2, _, fp2 = blocks[b2_i]
            M2 = M_map[k2]
            s2 = slice(b2_i * n_th, (b2_i + 1) * n_th)
            inv_modes = G_mode[fp1, fp2] * inv_ell_modes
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

    # 2) Exact real-space pure shape/shot-noise diagonal using each block's own area
    edges_arcmin, _ = build_theta_grid(eng.cfg)
    annulus_arcmin2 = np.pi * (edges_arcmin[1:] ** 2 - edges_arcmin[:-1] ** 2)
    for b_i, (btype, a, b, _, area_b, _) in enumerate(blocks):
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

    # 3) Redshift-resolved hybrid SSC & cNG (guaranteed PSD!)
    cov_ssc = np.zeros((n_dim, n_dim), dtype=np.float64)
    cov_cng = np.zeros((n_dim, n_dim), dtype=np.float64)
    blk_fp = np.array([b[5] for b in blocks], dtype=np.int32)
    dim_fp = np.repeat(blk_fp, n_th)  # footprint index for every data-vector element

    if include_ssc:
        theta_s_fp = np.sqrt(4.0 * f_fp)  # (n_fp,)
        k_perp_hmpc = np.geomspace(1e-4, 0.5, 120)
        k_perp = k_perp_hmpc * h
        dk_perp = np.gradient(k_perp)
        pk_lin_np = np.asarray(pk_lin_zk, dtype=np.float64) / (h**3)
        k_hmpc_np = np.asarray(k_hmpc, dtype=np.float64)

        # Cross-footprint SSC variance Sigma_b[zi, p, q] (strictly PSD at every z!)
        sigma_b2_z_fp = np.zeros((len(z_np), n_fp, n_fp), dtype=np.float64)
        for zi in range(len(z_np)):
            if chi_np[zi] < 10.0:
                continue
            pk_lin_z = np.interp(k_perp_hmpc, k_hmpc_np, pk_lin_np[zi])
            w_disk = np.empty((n_fp, len(k_perp)), dtype=np.float64)
            for p in range(n_fp):
                x_w = k_perp * chi_np[zi] * theta_s_fp[p]
                w_disk[p] = np.where(
                    x_w > 1e-6, 2.0 * j1(x_w) / np.maximum(x_w, 1e-12), 1.0
                )
            wt_k = k_perp * dk_perp * pk_lin_z / (2.0 * np.pi)
            S_disk = (w_disk * wt_k[None, :]) @ w_disk.T
            sigma_b2_z_fp[zi] = C_ov * S_disk

        D_ssc = np.zeros((n_dim, len(z_np)), dtype=np.float64)
        R_mm = 2.0 + 0.7 / (1.0 + (0.2 / np.maximum(k_grid, 1e-4)) ** 1.5)
        R_gm = 1.6 + 0.5 / (1.0 + (0.2 / np.maximum(k_grid, 1e-4)) ** 1.5)
        R_gg = 1.2 + 0.4 / (1.0 + (0.2 / np.maximum(k_grid, 1e-4)) ** 1.5)
        inv_chi2 = 1.0 / np.maximum(chi_np**2, 1.0)
        for b_i, (btype, a, b, k_bes, _, _) in enumerate(blocks):
            s = slice(b_i * n_th, (b_i + 1) * n_th)
            M_b = M_map[k_bes]
            R_b = (
                R_mm
                if btype in ("xi_p", "xi_m")
                else (R_gm if btype == "gt" else R_gg)
            )
            kern_zl = (W_eff[:, a] * W_eff[:, b] * inv_chi2)[:, None] * R_b * P_nl
            D_ssc[s, :] = M_b @ kern_zl.T

        # Assemble exact PSD SSC covariance by summing over z slices (weighted by Sigma_b[z, fp_i, fp_j])
        for zi in range(len(z_np)):
            if dchi_np[zi] <= 0.0:
                continue
            evals, evecs = np.linalg.eigh(sigma_b2_z_fp[zi])
            evals = np.maximum(evals, 0.0)
            d_z = D_ssc[:, zi]
            for r in range(n_fp):
                if evals[r] <= 0.0:
                    continue
                v_r = d_z * evecs[dim_fp, r] * np.sqrt(dchi_np[zi] * evals[r])
                cov_ssc += np.outer(v_r, v_r)

    if include_cng:
        D_cng = np.zeros((n_dim, len(z_np)), dtype=np.float64)
        f_1h = 0.08 * (k_grid / (k_grid + 0.3)) ** 1.5
        inv_chi2 = 1.0 / np.maximum(chi_np**2, 1.0)
        for b_i, (btype, a, b, k_bes, _, _) in enumerate(blocks):
            s = slice(b_i * n_th, (b_i + 1) * n_th)
            M_b = M_map[k_bes]
            kern_zl = (W_eff[:, a] * W_eff[:, b] * inv_chi2)[:, None] * f_1h * P_nl
            D_cng[s, :] = M_b @ kern_zl.T
        w_cng_base_z = (
            dchi_np / np.maximum(4.0 * np.pi * np.maximum(chi_np**2, 1.0), 1.0) * 1.5e4
        )
        # Scale by exact PSD Gram matrix G_mode[fp_i, fp_j] = f_ij / (f_i * f_j)
        evals_g, evecs_g = np.linalg.eigh(G_mode)
        evals_g = np.maximum(evals_g, 0.0)
        for r in range(n_fp):
            if evals_g[r] <= 0.0:
                continue
            scale_i = evecs_g[dim_fp, r] * np.sqrt(evals_g[r])
            D_r = D_cng * scale_i[:, None]
            cov_cng += (D_r * w_cng_base_z[None, :]) @ D_r.T

    cov_g = 0.5 * (cov_g + cov_g.T)
    cov_ssc = 0.5 * (cov_ssc + cov_ssc.T)
    cov_cng = 0.5 * (cov_cng + cov_cng.T)
    cov_tot = 0.5 * ((cov_g + cov_ssc + cov_cng) + (cov_g + cov_ssc + cov_cng).T)

    # PSD & condition-number audit
    eigs_tot = np.linalg.eigvalsh(cov_tot)
    eigs_g = np.linalg.eigvalsh(cov_g)
    min_eig = float(eigs_tot[0])
    max_eig = float(eigs_tot[-1])
    cond_num = float(max_eig / max(min_eig, 1e-300))

    return {
        "cov_total": cov_tot,
        "cov_gaussian": cov_g,
        "cov_ssc": cov_ssc,
        "cov_cng": cov_cng,
        "diagnostics": {
            "n_dim": int(n_dim),
            "unique_areas_deg2": [round(a, 3) for a in uniq_areas],
            "area_cs_deg2": round(float(area_cs_deg2), 3),
            "area_lens_per_bin_deg2": [round(float(a), 3) for a in a_lens],
            "area_gt_per_bin_deg2": [round(float(a), 3) for a in a_gt],
            "is_psd": bool(min_eig > 0.0),
            "gaussian_is_psd": bool(float(eigs_g[0]) > 0.0),
            "min_eig": min_eig,
            "max_eig": max_eig,
            "cond_number": cond_num,
        },
    }
