"""2D UNIONS 3x2pt harmonic-space theory (C_ell^{kk}, C_ell^{gk}, C_ell^{gg}) sharing
the exact CAMB cosmology backend and 1-loop nonlinear galaxy bias (b1, b2, bs2)
with the 3D full-shape module.

Supports `include_2d_gg=False` so that joint 2D + 3D forecasts can combine
2D (cosmic shear + GGL) + 3D P_l(k) with ZERO double-counting of transverse lens clustering modes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import trapezoid

from .config import (
    C_KM_S,
    FULL_SKY_DEG2,
    ForecastConfig,
    LensBin,
    SourceBin,
    build_lens_nz,
    build_source_nz,
)
from .cosmology_backend import CosmoResult

C1_RHO_CRIT = 0.0134  # Standard Bridle & King (2007) NLA normalization


@dataclass
class TwoD3x2ptSetup:
    """Precomputed ell bins, n(z) grids, pair lists, scale-cut masks, and sky fractions."""

    source_bins: list[SourceBin]
    lens_bins: list[LensBin]
    z_grid: np.ndarray
    nz_src: list[np.ndarray]
    nz_lens: list[np.ndarray]
    ell_edges: np.ndarray
    ell_centers: np.ndarray
    d_ell: np.ndarray
    # Pairs and boolean keep masks of shape (n_pairs, n_ell)
    ll_pairs: list[tuple[int, int]]
    gl_pairs: list[tuple[int, int]]
    gg_pairs: list[tuple[int, int]]
    keep_ll: np.ndarray
    keep_gl: np.ndarray
    keep_gg: np.ndarray
    f_sky_shear: float
    f_sky_lens: float
    include_2d_gg: bool = True


def build_2d_setup(
    source_bins: list[SourceBin],
    lens_bins: list[LensBin],
    fid_cosmo: CosmoResult,
    cfg: ForecastConfig,
    include_2d_gg: bool = True,
) -> TwoD3x2ptSetup:
    """Build 2D 3x2pt ell-binning, n(z) tables, and UNIONS scale cuts."""
    z_grid = np.linspace(0.01, 2.5, 250)
    nz_src = [build_source_nz(z_grid, sb) for sb in source_bins]
    nz_lens = [build_lens_nz(z_grid, lb) for lb in lens_bins]

    ell_edges = np.geomspace(cfg.ell_min_lens, cfg.ell_max_shear, cfg.n_ell_bins + 1)
    ell_centers = np.sqrt(ell_edges[:-1] * ell_edges[1:])
    d_ell = np.diff(ell_edges)

    n_s = len(source_bins)
    n_l = len(lens_bins)

    # Lens comoving distances in Mpc/h for k_max scale cuts
    chi_l_h = np.array([float(fid_cosmo.chi_h(lb.z_mid)) for lb in lens_bins])

    # Shear-shear pairs
    ll_pairs = [(i, j) for i in range(n_s) for j in range(i, n_s)]
    keep_ll = np.array(
        [
            (ell_centers >= cfg.ell_min_shear) & (ell_centers <= cfg.ell_max_shear)
            for _ in ll_pairs
        ]
    )

    # Galaxy-galaxy lensing pairs: keep pairs where source mean z > lens z_mid - 0.05
    gl_pairs = [
        (i, s)
        for i in range(n_l)
        for s in range(n_s)
        if source_bins[s].z_mean > lens_bins[i].z_mid - 0.05
    ]
    keep_gl = np.array(
        [
            (ell_centers >= cfg.ell_min_lens)
            & (ell_centers <= cfg.k_max_2d_gl * chi_l_h[i])
            for i, _ in gl_pairs
        ]
    )

    # Galaxy-galaxy auto pairs (matching unions_v2_lsx.yaml: autos only in 2D)
    gg_pairs = [(i, i) for i in range(n_l)] if include_2d_gg else []
    keep_gg = (
        np.array(
            [
                (ell_centers >= cfg.ell_min_lens)
                & (ell_centers <= cfg.k_max_2d_gg * chi_l_h[i])
                for i, _ in gg_pairs
            ]
        )
        if include_2d_gg
        else np.zeros((0, len(ell_centers)), dtype=bool)
    )

    return TwoD3x2ptSetup(
        source_bins=source_bins,
        lens_bins=lens_bins,
        z_grid=z_grid,
        nz_src=nz_src,
        nz_lens=nz_lens,
        ell_edges=ell_edges,
        ell_centers=ell_centers,
        d_ell=d_ell,
        ll_pairs=ll_pairs,
        gl_pairs=gl_pairs,
        gg_pairs=gg_pairs,
        keep_ll=keep_ll,
        keep_gl=keep_gl,
        keep_gg=keep_gg,
        f_sky_shear=cfg.shear_area_deg2 / FULL_SKY_DEG2,
        f_sky_lens=cfg.overlap_area_deg2 / FULL_SKY_DEG2,
        include_2d_gg=include_2d_gg,
    )


def _shift_nz(z_grid: np.ndarray, nz: np.ndarray, dz: float) -> np.ndarray:
    """Shift n(z) -> n(z - dz) with normalization preserved."""
    if abs(dz) < 1e-12:
        return nz
    shifted = np.interp(z_grid - dz, z_grid, nz, left=0.0, right=0.0)
    norm = trapezoid(shifted, z_grid)
    return shifted / norm if norm > 0 else nz


def _lensing_efficiency(
    z_grid: np.ndarray, chi: np.ndarray, nz: np.ndarray
) -> np.ndarray:
    """Compute g(z) = int_z^infty dz' n(z') * (chi(z') - chi(z)) / chi(z')."""
    # Vectorized upper-triangular integral on z_grid
    # chi_j = chi[None, :], chi_i = chi[:, None]
    ratio = np.where(
        chi[None, :] > chi[:, None],
        (chi[None, :] - chi[:, None]) / np.maximum(chi[None, :], 1e-6),
        0.0,
    )
    return trapezoid(ratio * nz[None, :], z_grid, axis=1)


def compute_2d_spectra_full(
    cosmo: CosmoResult,
    setup: TwoD3x2ptSetup,
    nuis: dict[str, float],
    cfg: ForecastConfig,
) -> tuple[
    dict[tuple[int, int], np.ndarray],
    dict[tuple[int, int], np.ndarray],
    dict[tuple[int, int], np.ndarray],
]:
    """Compute all C_ell^{LL}, C_ell^{GL}, C_ell^{GG} spectra on setup.ell_centers."""
    z = setup.z_grid
    chi = cosmo.chi(z)  # Mpc
    H_z = cosmo.H(z)  # km/s/Mpc
    H0 = 100.0 * cosmo.h
    omega_m = cosmo.params["omega_m"]
    dchi_dz = C_KM_S / H_z  # Mpc
    a = 1.0 / (1.0 + z)
    D_z = cosmo.growth_factor(z)

    # Precompute lensing prefactor: (3/2) Omega_m (H0/c)^2 * chi / a
    pref_lens = 1.5 * omega_m * (H0 / C_KM_S) ** 2 * chi / a

    # Source kernels (lensing + NLA IA)
    A_IA = nuis.get("A_IA", cfg.A_IA)
    eta_IA = nuis.get("eta_IA", cfg.eta_IA)
    ia_amp = (
        -A_IA
        * C1_RHO_CRIT
        * omega_m
        / np.maximum(D_z, 1e-4)
        * ((1.0 + z) / (1.0 + cfg.z_pivot_IA)) ** eta_IA
    )

    W_src: list[np.ndarray] = []
    for s, sb in enumerate(setup.source_bins):
        dz_s = nuis.get(f"dz_S{s + 1}", 0.0)
        nz_s = _shift_nz(z, setup.nz_src[s], dz_s)
        g_s = _lensing_efficiency(z, chi, nz_s)
        W_kappa = pref_lens * g_s
        W_ia = ia_amp * nz_s / dchi_dz
        W_src.append(W_kappa + W_ia)

    # Lens kernels: galaxy density W_g (without bias) and magnification W_mag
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

    # Limber integration grid: k(ell, z) = (ell + 0.5) / chi(z) [Mpc^-1]
    ell = setup.ell_centers
    # Shape (n_ell, n_z)
    chi_safe = np.maximum(chi, 1.0)
    cache_key = (id(cosmo), len(ell), len(z))
    if not hasattr(setup, "_pk_cache"):
        setup._pk_cache = {}
    if cache_key not in setup._pk_cache:
        k_mpc = (ell[:, None] + 0.5) / chi_safe[None, :]
        z_2d = np.broadcast_to(z[None, :], k_mpc.shape)
        k_h_2d = k_mpc / cosmo.h

        P_mm = cosmo.eval_P_mm_nl_mpc3(z_2d, k_mpc)  # Mpc^3
        P_cb = cosmo.eval_P_cb_nl_h3(z_2d, k_h_2d) / (cosmo.h**3)  # Mpc^3
        P_cbm = np.sqrt(np.maximum(P_mm * P_cb, 0.0))

        # 1-loop bias templates on (n_ell, n_z) in Mpc^3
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

    # Integration weight: dchi / chi^2 = (dchi_dz / chi^2) dz
    w_limber = (dchi_dz / (chi_safe**2))[None, :]

    # 1) Shear-shear C_ell^{LL}
    cl_ll: dict[tuple[int, int], np.ndarray] = {}
    for s1, s2 in setup.ll_pairs:
        m1 = 1.0 + nuis.get(f"m_S{s1 + 1}", 0.0)
        m2 = 1.0 + nuis.get(f"m_S{s2 + 1}", 0.0)
        integrand = (W_src[s1] * W_src[s2])[None, :] * P_mm * w_limber
        cl_ll[(s1, s2)] = m1 * m2 * trapezoid(integrand, z, axis=1)

    # 2) Galaxy-galaxy lensing C_ell^{GL}
    cl_gl: dict[tuple[int, int], np.ndarray] = {}
    for i, s in setup.gl_pairs:
        tag = setup.lens_bins[i].name
        b1 = nuis[f"b1_{tag}"]
        b2 = nuis[f"b2_{tag}"]
        bs2 = nuis[f"bs2_{tag}"]
        m_s = 1.0 + nuis.get(f"m_S{s + 1}", 0.0)

        P_gm = b1 * P_cbm + 0.5 * b2 * P_b1b2 + 0.5 * bs2 * P_b1bs2
        integrand = (
            (W_g_raw[i] * W_src[s])[None, :] * P_gm
            + (W_mag[i] * W_src[s])[None, :] * P_mm
        ) * w_limber
        cl_gl[(i, s)] = m_s * trapezoid(integrand, z, axis=1)

    # 3) Galaxy-galaxy clustering C_ell^{GG}
    cl_gg: dict[tuple[int, int], np.ndarray] = {}
    for i, j in setup.gg_pairs:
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
        cl_gg[(i, j)] = trapezoid(integrand, z, axis=1)

    return cl_ll, cl_gl, cl_gg


def compute_2d_data_vector(
    cosmo: CosmoResult,
    setup: TwoD3x2ptSetup,
    nuis: dict[str, float],
    cfg: ForecastConfig,
) -> np.ndarray:
    """Compute masked 2D data vector [C_ell^{LL}, C_ell^{GL}, (optional C_ell^{GG})]."""
    cl_ll, cl_gl, cl_gg = compute_2d_spectra_full(cosmo, setup, nuis, cfg)
    parts: list[np.ndarray] = []
    for idx, pair in enumerate(setup.ll_pairs):
        parts.append(cl_ll[pair][setup.keep_ll[idx]])
    for idx, pair in enumerate(setup.gl_pairs):
        parts.append(cl_gl[pair][setup.keep_gl[idx]])
    for idx, pair in enumerate(setup.gg_pairs):
        parts.append(cl_gg[pair][setup.keep_gg[idx]])
    return np.concatenate(parts)


def compute_2d_covariance(
    fid_cosmo: CosmoResult,
    setup: TwoD3x2ptSetup,
    fid_nuis: dict[str, float],
    cfg: ForecastConfig,
) -> np.ndarray:
    """Exact multi-probe Gaussian Knox covariance for 2D 3x2pt with sky-overlap scaling.

    Each tracer is labeled ('L', s) for source bin s or ('G', i) for lens bin i.
    """
    # Compute ALL needed spectra (including cross-lens and non-kept pairs) for exact Knox formula
    n_s = len(setup.source_bins)
    n_l = len(setup.lens_bins)

    # Build temporary full-pair setup to get all C_ell(A, B) needed for Wick's theorem
    full_setup = TwoD3x2ptSetup(
        source_bins=setup.source_bins,
        lens_bins=setup.lens_bins,
        z_grid=setup.z_grid,
        nz_src=setup.nz_src,
        nz_lens=setup.nz_lens,
        ell_edges=setup.ell_edges,
        ell_centers=setup.ell_centers,
        d_ell=setup.d_ell,
        ll_pairs=[(i, j) for i in range(n_s) for j in range(i, n_s)],
        gl_pairs=[(i, s) for i in range(n_l) for s in range(n_s)],
        gg_pairs=[(i, j) for i in range(n_l) for j in range(i, n_l)],
        keep_ll=np.ones((n_s * (n_s + 1) // 2, len(setup.ell_centers)), dtype=bool),
        keep_gl=np.ones((n_l * n_s, len(setup.ell_centers)), dtype=bool),
        keep_gg=np.ones((n_l * (n_l + 1) // 2, len(setup.ell_centers)), dtype=bool),
        f_sky_shear=setup.f_sky_shear,
        f_sky_lens=setup.f_sky_lens,
        include_2d_gg=True,
    )
    cl_ll, cl_gl, cl_gg = compute_2d_spectra_full(fid_cosmo, full_setup, fid_nuis, cfg)

    # Add noise to auto-spectra
    C_tot: dict[tuple[tuple[str, int], tuple[str, int]], np.ndarray] = {}
    for (s1, s2), spec in cl_ll.items():
        noise = (
            (setup.source_bins[s1].sigma_e ** 2 / setup.source_bins[s1].n_sr)
            if s1 == s2
            else 0.0
        )
        C_tot[(("L", s1), ("L", s2))] = spec + noise
        C_tot[(("L", s2), ("L", s1))] = spec + noise
    for (i, s), spec in cl_gl.items():
        C_tot[(("G", i), ("L", s))] = spec
        C_tot[(("L", s), ("G", i))] = spec
    for (i, j), spec in cl_gg.items():
        noise = (1.0 / setup.lens_bins[i].n_sr) if i == j else 0.0
        C_tot[(("G", i), ("G", j))] = spec + noise
        C_tot[(("G", j), ("G", i))] = spec + noise

    # Enumerate active data-vector elements: (tracerA, tracerB, ell_idx, f_sky_pair)
    elems: list[tuple[tuple[str, int], tuple[str, int], int, float]] = []
    for idx, (s1, s2) in enumerate(setup.ll_pairs):
        for b in np.flatnonzero(setup.keep_ll[idx]):
            elems.append((("L", s1), ("L", s2), int(b), setup.f_sky_shear))
    for idx, (i, s) in enumerate(setup.gl_pairs):
        for b in np.flatnonzero(setup.keep_gl[idx]):
            elems.append((("G", i), ("L", s), int(b), setup.f_sky_lens))
    for idx, (i, j) in enumerate(setup.gg_pairs):
        for b in np.flatnonzero(setup.keep_gg[idx]):
            elems.append((("G", i), ("G", j), int(b), setup.f_sky_lens))

    n_d = len(elems)
    cov = np.zeros((n_d, n_d), dtype=float)
    n_modes_full = (2.0 * setup.ell_centers + 1.0) * setup.d_ell

    # Group by ell_idx since Gaussian Knox covariance is diagonal in ell
    by_ell: dict[int, list[int]] = {}
    for idx_e, (_, _, b, _) in enumerate(elems):
        by_ell.setdefault(b, []).append(idx_e)

    for b, indices in by_ell.items():
        nm = n_modes_full[b]
        for a_pos, i_e in enumerate(indices):
            A, B, _, f_ab = elems[i_e]
            for j_e in indices[a_pos:]:
                C, D, _, f_cd = elems[j_e]
                # Overlap sky fraction: min(f_ab, f_cd) / (f_ab * f_cd) = 1 / max(f_ab, f_cd)
                inv_f_eff = min(f_ab, f_cd) / (f_ab * f_cd)
                val = (
                    inv_f_eff
                    / nm
                    * (
                        C_tot[(A, C)][b] * C_tot[(B, D)][b]
                        + C_tot[(A, D)][b] * C_tot[(B, C)][b]
                    )
                )
                cov[i_e, j_e] = val
                cov[j_e, i_e] = val
    return cov
