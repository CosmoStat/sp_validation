"""3D full-shape galaxy power spectrum multipoles P_0(k), P_2(k), P_4(k) with:
- 1-loop EFTofLSS / Eulerian PT galaxy bias (b1, b2, bs2) shared with 2D 3x2pt
- Kaiser RSD + 1-loop velocity-density coupling + EFT counterterms (c0, c2, c4)
- Exact Alcock-Paczynski (AP) geometric distortion (alpha_par, alpha_perp)
- Exact radial photo-z smearing exp(-(k_par * sigma_chi)^2) and outlier dilution (1 - f_out)^2
- Exact Gaussian multipole covariance Cov[P_l(k), P_l'(k)] (Grieb+2016 / Taruya+2010)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import C_KM_S, FULL_SKY_DEG2, ForecastConfig, LensBin
from .cosmology_backend import CosmoResult


@dataclass
class FullShape3DSetup:
    """Precomputed k-bins, fiducial distances, volumes, and indexing for 3D full-shape."""

    lens_bins: list[LensBin]
    k_edges: np.ndarray  # h/Mpc
    k_centers: np.ndarray  # h/Mpc
    dk: np.ndarray  # h/Mpc
    ell_list: tuple[int, ...] = (0, 2, 4)
    k_max_by_ell: dict[int, float] = None  # type: ignore[assignment]
    # Fiducial background quantities at each bin's z_mid
    z_eff: np.ndarray = None  # type: ignore[assignment]
    H_fid: np.ndarray = None  # type: ignore[assignment]
    DA_fid: np.ndarray = None  # type: ignore[assignment]
    vol_h3: np.ndarray = None  # type: ignore[assignment]
    n_bar_h3: np.ndarray = None  # type: ignore[assignment]
    sigma_chi_h_fid: np.ndarray = None  # type: ignore[assignment]
    # Gauss-Legendre quadrature over mu in [-1, 1]
    mu_nodes: np.ndarray = None  # type: ignore[assignment]
    mu_weights: np.ndarray = None  # type: ignore[assignment]
    leg_polys: dict[int, np.ndarray] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        mu, w = np.polynomial.legendre.leggauss(64)
        self.mu_nodes = mu
        self.mu_weights = w
        self.leg_polys = {
            0: np.ones_like(mu),
            2: 0.5 * (3.0 * mu**2 - 1.0),
            4: 0.125 * (35.0 * mu**4 - 30.0 * mu**2 + 3.0),
        }


def build_3d_setup(
    lens_bins: list[LensBin],
    fid_cosmo: CosmoResult,
    cfg: ForecastConfig,
) -> FullShape3DSetup:
    """Build 3D full-shape binning, volumes, and fiducial radial photo-z smearing scales."""
    k_edges = np.linspace(cfg.k_min_3d, cfg.k_max_3d_p02, cfg.n_k_bins_3d + 1)
    k_centers = 0.5 * (k_edges[:-1] + k_edges[1:])
    dk = np.diff(k_edges)
    k_max_by_ell = {0: cfg.k_max_3d_p02, 2: cfg.k_max_3d_p02, 4: cfg.k_max_3d_p4}

    n_bins = len(lens_bins)
    z_eff = np.zeros(n_bins)
    H_fid = np.zeros(n_bins)
    DA_fid = np.zeros(n_bins)
    vol_h3 = np.zeros(n_bins)
    n_bar_h3 = np.zeros(n_bins)
    sigma_chi_h_fid = np.zeros(n_bins)

    for i, lb in enumerate(lens_bins):
        zm = lb.z_mid
        z_eff[i] = zm
        H_fid[i] = float(fid_cosmo.H(zm))
        DA_fid[i] = float(fid_cosmo.DA(zm))
        f_sky = lb.area_deg2 / FULL_SKY_DEG2
        chi0 = float(fid_cosmo.chi_h(lb.z_min))
        chi1 = float(fid_cosmo.chi_h(lb.z_max))
        vol = (4.0 * np.pi / 3.0) * f_sky * (chi1**3 - chi0**3)
        vol_h3[i] = vol
        n_gal = lb.n_arcmin2 * 3600.0 * lb.area_deg2
        n_bar_h3[i] = n_gal / vol
        # Observed radial comoving dispersion in Mpc/h:
        # sigma_chi = (c / H_fid(z)) * sigma_nmad * (1 + z) [Mpc], times h_fid -> [Mpc/h]
        sigma_chi_h_fid[i] = (
            (C_KM_S * fid_cosmo.h / H_fid[i]) * lb.sigma_nmad * (1.0 + zm)
        )

    return FullShape3DSetup(
        lens_bins=lens_bins,
        k_edges=k_edges,
        k_centers=k_centers,
        dk=dk,
        k_max_by_ell=k_max_by_ell,
        z_eff=z_eff,
        H_fid=H_fid,
        DA_fid=DA_fid,
        vol_h3=vol_h3,
        n_bar_h3=n_bar_h3,
        sigma_chi_h_fid=sigma_chi_h_fid,
    )


def _eval_P_s_2d(
    k_obs: np.ndarray,
    mu_obs: np.ndarray,
    bin_idx: int,
    cosmo: CosmoResult,
    setup: FullShape3DSetup,
    nuis: dict[str, float],
) -> np.ndarray:
    """Evaluate observed 2D redshift-space galaxy power spectrum P_g^s(k_obs, mu_obs) in (Mpc/h)^3.

    Parameters
    ----------
    k_obs : (nk,) array in h/Mpc
    mu_obs : (nmu,) array in [-1, 1]
    """
    lb = setup.lens_bins[bin_idx]
    zm = float(setup.z_eff[bin_idx])
    tag = lb.name

    b1 = nuis[f"b1_{tag}"]
    b2 = nuis[f"b2_{tag}"]
    bs2 = nuis[f"bs2_{tag}"]
    c0 = nuis.get(f"c0_{tag}", 0.0)
    c2 = nuis.get(f"c2_{tag}", 0.0)
    c4 = nuis.get(f"c4_{tag}", 0.0)
    p_shot = nuis.get(f"pshot_{tag}", 0.0)
    dln_sigz = nuis.get(f"dln_sigz_{tag}", 0.0)
    df_out = nuis.get(f"df_out_{tag}", 0.0)

    # Alcock-Paczynski dilation parameters in Mpc/h coordinates:
    # Distances in Mpc/h scale as h * DA(z) and H(z) / h
    # Wait: compute exact dimensionless ratios using stored h_fid on setup via fiducial H and DA
    # Note: k_obs is in h_fid / Mpc; true k in h / Mpc is scaled by (H/h)/(H_fid/h_fid) and (DA_fid*h_fid)/(DA*h)
    h_fid = nuis["_h_fid"]
    alpha_par = (setup.H_fid[bin_idx] / h_fid) / (float(cosmo.H(zm)) / cosmo.h)
    alpha_perp = (float(cosmo.DA(zm)) * cosmo.h) / (setup.DA_fid[bin_idx] * h_fid)

    # Map observed (k, mu) -> true (k_true, mu_true)
    # Shape: (nk, nmu)
    k_grid = k_obs[:, None]
    mu_grid = mu_obs[None, :]
    F_ap = alpha_par / alpha_perp
    fac = np.sqrt(1.0 + (mu_grid**2) * (1.0 / (F_ap**2) - 1.0))
    k_true = (k_grid / alpha_perp) * fac
    mu_true = (mu_grid / F_ap) / fac
    mu2 = mu_true**2

    # Evaluate power spectra on flattened k_true (cached per (cosmo, bin_idx))
    cache_key = (id(cosmo), bin_idx)
    if not hasattr(setup, "_pk3d_cache"):
        setup._pk3d_cache = {}
    if cache_key not in setup._pk3d_cache:
        k_flat = k_true.ravel()
        z_flat = np.full_like(k_flat, zm)
        P_nl = cosmo.eval_P_cb_nl_h3(z_flat, k_flat).reshape(k_true.shape)
        P_lin = cosmo.eval_P_cb_lin_h3(z_flat, k_flat).reshape(k_true.shape)
        P_b1b2, P_b1bs2, P_b22, P_b2bs2, P_bs22 = cosmo.eval_1loop_bias_h3(zm, k_flat)
        P_b1b2 = P_b1b2.reshape(k_true.shape)
        P_b1bs2 = P_b1bs2.reshape(k_true.shape)
        P_b22 = P_b22.reshape(k_true.shape)
        P_b2bs2 = P_b2bs2.reshape(k_true.shape)
        P_bs22 = P_bs22.reshape(k_true.shape)
        f = float(cosmo.growth_rate(zm))
        setup._pk3d_cache[cache_key] = (
            P_nl,
            P_lin,
            P_b1b2,
            P_b1bs2,
            P_b22,
            P_b2bs2,
            P_bs22,
            f,
        )
    P_nl, P_lin, P_b1b2, P_b1bs2, P_b22, P_b2bs2, P_bs22, f = setup._pk3d_cache[
        cache_key
    ]

    # 1-loop EFTofLSS / PT galaxy power spectrum in redshift space:
    # Real-space galaxy auto P_gg (shared b1, b2, bs2 with 2D 3x2pt!)
    P_gg = (
        (b1**2) * P_nl
        + b1 * b2 * P_b1b2
        + b1 * bs2 * P_b1bs2
        + 0.25 * (b2**2) * P_b22
        + 0.5 * b2 * bs2 * P_b2bs2
        + 0.25 * (bs2**2) * P_bs22
    )
    # Galaxy-velocity cross spectrum P_gtheta (1-loop bias coupling)
    P_gt = b1 * P_nl + 0.5 * b2 * P_b1b2 + 0.5 * bs2 * P_b1bs2
    # Velocity-velocity auto spectrum (nonlinear matter proxy; small-scale damping absorbed by c2/c4)
    P_tt = P_nl

    # Redshift-space spectrum + EFT counterterms (c0, c2, c4)
    P_rsd = P_gg + 2.0 * f * mu2 * P_gt + (f**2) * (mu2**2) * P_tt
    P_ct = (c0 + c2 * mu2 + c4 * (mu2**2)) * (k_true**2) * P_lin

    # AP volume factor
    P_ap = (P_rsd + P_ct) / (alpha_perp**2 * alpha_par)

    # Exact radial photo-z smearing & catastrophic outlier dilution in observed coordinates
    sig_chi = setup.sigma_chi_h_fid[bin_idx] * (1.0 + dln_sigz)
    f_out = np.clip(lb.f_out + df_out, 0.0, 0.5)
    k_par = k_grid * mu_grid
    W_photoz_sq = ((1.0 - f_out) ** 2) * np.exp(-((k_par * sig_chi) ** 2))

    return W_photoz_sq * P_ap + p_shot


def compute_3d_data_vector(
    cosmo: CosmoResult,
    setup: FullShape3DSetup,
    nuis: dict[str, float],
) -> np.ndarray:
    """Compute concatenated 3D multipole data vector [P_0(k), P_2(k), P_4(k)] across all bins."""
    parts: list[np.ndarray] = []
    w_mu = setup.mu_weights
    for i in range(len(setup.lens_bins)):
        P2d = _eval_P_s_2d(setup.k_centers, setup.mu_nodes, i, cosmo, setup, nuis)
        for ell in setup.ell_list:
            mask = setup.k_centers <= setup.k_max_by_ell[ell] + 1e-12
            L_ell = setup.leg_polys[ell]
            # P_ell(k) = (2 ell + 1)/2 * int_{-1}^1 dmu P(k, mu) L_ell(mu)
            P_ell = 0.5 * (2 * ell + 1) * (P2d[mask] @ (L_ell * w_mu))
            parts.append(P_ell)
    return np.concatenate(parts)


def compute_3d_covariance(
    fid_cosmo: CosmoResult,
    setup: FullShape3DSetup,
    fid_nuis: dict[str, float],
) -> np.ndarray:
    """Exact Gaussian multipole covariance matrix Cov[P_l(k), P_l'(k)] (block-diagonal in bin & k)."""
    blocks: list[np.ndarray] = []
    w_mu = setup.mu_weights

    # Count total size per bin to assemble clean block-diagonal covariance
    for i in range(len(setup.lens_bins)):
        P2d = _eval_P_s_2d(
            setup.k_centers, setup.mu_nodes, i, fid_cosmo, setup, fid_nuis
        )
        inv_nbar = 1.0 / setup.n_bar_h3[i]
        P_tot_sq = (P2d + inv_nbar) ** 2  # shape (nk, nmu)

        # Number of Fourier modes in spherical shell [k - dk/2, k + dk/2]
        # N_k = V * 4 pi k^2 dk / (2 pi)^3; factor of 2 for real field -> 2 / N_k
        V = setup.vol_h3[i]
        N_modes = (
            V * 4.0 * np.pi * (setup.k_centers**2) * setup.dk / ((2.0 * np.pi) ** 3)
        )

        # Slice indices for each ell in this bin
        ell_masks = {
            ell: setup.k_centers <= setup.k_max_by_ell[ell] + 1e-12
            for ell in setup.ell_list
        }
        offsets: dict[int, tuple[int, int]] = {}
        cur = 0
        for ell in setup.ell_list:
            cnt = int(np.sum(ell_masks[ell]))
            offsets[ell] = (cur, cur + cnt)
            cur += cnt

        cov_bin = np.zeros((cur, cur), dtype=float)
        for ell1 in setup.ell_list:
            m1 = ell_masks[ell1]
            idx1 = np.flatnonzero(m1)
            s1, _ = offsets[ell1]
            L1 = setup.leg_polys[ell1]
            for ell2 in setup.ell_list:
                m2 = ell_masks[ell2]
                idx2 = np.flatnonzero(m2)
                s2, _ = offsets[ell2]
                L2 = setup.leg_polys[ell2]

                # Shared k-bins between ell1 and ell2
                common_k, pos1, pos2 = np.intersect1d(idx1, idx2, return_indices=True)
                # Grieb+2016 Eq. (15):
                # Cov[P_l1(k), P_l2(k)] = (2 l1 + 1)(2 l2 + 1) / N_modes * int_{-1}^1 dmu (P + 1/n)^2 L1 L2
                # Note: (2/N_modes) * (2l1+1)/2 * (2l2+1)/2 * int_{-1}^1 = (2l1+1)(2l2+1) / N_modes * (1/2) int_{-1}^1
                # Double-check for isotropic P (l1=l2=0): int_{-1}^1 dmu = 2 -> (1/2)*2 = 1 -> 2 P_tot^2 / N_modes!
                # Wait: for a real field, Var(P_0) = 2 * P_tot^2 / N_modes!
                # Check: (2*0+1)*(2*0+1) / N_modes * int_{-1}^1 dmu P_tot^2 = 2 * P_tot^2 / N_modes. EXACT!
                pref = (2 * ell1 + 1) * (2 * ell2 + 1) / N_modes[common_k]
                integrand = P_tot_sq[common_k] @ (L1 * L2 * w_mu)
                vals = pref * integrand
                cov_bin[s1 + pos1, s2 + pos2] = vals
        blocks.append(cov_bin)

    total_dim = sum(b.shape[0] for b in blocks)
    cov = np.zeros((total_dim, total_dim), dtype=float)
    pos = 0
    for b in blocks:
        n = b.shape[0]
        cov[pos : pos + n, pos : pos + n] = b
        pos += n
    return cov
