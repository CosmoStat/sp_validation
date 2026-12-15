"""Exact curved-sky spin-2 mode-coupling and E/B-mode separation purity on the patchy UNIONS mask.

Computes:
  1. Exact curved-sky spin-0 (M^{00}), spin-0x2 (M^{02}), and spin-2 (M^+, M^-)
     mode-coupling matrices via Gauss-Legendre quadrature of Wigner d-functions
     d^l_{2,2}(x), d^l_{2,-2}(x), d^l_{2,0}(x) (Brown et al. 2005; Alonso et al. 2019).
  2. C2 cosine mask apodization sweep on the patchy UNIONS Northern footprint
     (two disjoint NGC+SGC lobes + 12% CFIS tile/star holes) and fragmented stress-test
     (22% holes + 3 disjoint lobes), reusing the Wave 1 mask geometry.
  3. Independent healpy pure-E / pure-B Monte Carlo verification of:
     - Raw pseudo-C_ell E -> B leakage <C_tilde^{BB}> / <C_tilde^{EE}>
     - Master-decoupled residual B-mode noise variance inflation (the E-mode leakage
       variance that Master decoupling cannot remove without pure-B projection)
     - Effective sky fraction f_sky,eff = <w^2>^2 / <w^4> trade-off under C2 apodization.
"""

from __future__ import annotations

import sys
from pathlib import Path

import healpy as hp
import numpy as np
from numpy.polynomial.legendre import leggauss

# Reuse Wave 1 UNIONS mask geometry so all waves share identical footprints
_THEORY_DIR = Path(__file__).resolve().parents[1]
if str(_THEORY_DIR) not in sys.path:
    sys.path.insert(0, str(_THEORY_DIR))

from covariance_budget.masks_and_coupling import (  # noqa: E402
    AREA_LENS_DEG2,
    AREA_SOURCE_DEG2,
    FULL_SKY_DEG2,
    _make_cap_mask,
    _make_unions_patchy_masks,
)


def c2_apodize_mask(mask: np.ndarray, nside: int, apod_deg: float) -> np.ndarray:
    """Apply C2 cosine apodization to a binary HEALPix mask using exact angular distance
    to the nearest masked boundary pixel.

    For apod_deg <= 0, returns the binary mask unchanged.
    """
    if apod_deg <= 0.0:
        return mask.astype(np.float64, copy=True)

    m_bin = mask > 0.5
    # Identify boundary masked pixels (masked pixels that have at least one unmasked neighbor)
    # Using healpy.get_all_neighbours (8 neighbors per pixel)
    unmasked_idx = np.flatnonzero(m_bin)
    if len(unmasked_idx) == 0:
        return np.zeros_like(mask, dtype=np.float64)

    # Fast exact spherical distance via KDTree on 3D unit vectors of boundary pixels
    from scipy.spatial import cKDTree

    neigh = hp.get_all_neighbours(nside, unmasked_idx)  # (8, n_unmasked)
    valid = neigh >= 0
    # Masked pixels touching at least one unmasked pixel
    masked_neighbors = neigh[valid & ~m_bin[np.maximum(neigh, 0)]]
    boundary_pix = np.unique(masked_neighbors)
    if len(boundary_pix) == 0:
        return mask.astype(np.float64, copy=True)

    vx_b, vy_b, vz_b = hp.pix2vec(nside, boundary_pix)
    tree = cKDTree(np.column_stack([vx_b, vy_b, vz_b]))

    vx_u, vy_u, vz_u = hp.pix2vec(nside, unmasked_idx)
    chord_dist, _ = tree.query(np.column_stack([vx_u, vy_u, vz_u]), workers=-1)
    # Convert 3D chord distance on unit sphere to angular separation in radians
    ang_rad = 2.0 * np.arcsin(np.clip(0.5 * chord_dist, 0.0, 1.0))

    apod_rad = np.radians(apod_deg)
    x = np.clip(ang_rad / apod_rad, 0.0, 1.0)
    # NaMaster C2 taper: f(x) = x - sin(2*pi*x) / (2*pi) for x < 1, 1 for x >= 1
    taper = np.where(x < 1.0, x - np.sin(2.0 * np.pi * x) / (2.0 * np.pi), 1.0)

    out = np.zeros_like(mask, dtype=np.float64)
    out[unmasked_idx] = taper
    return out


def mask_stats(mask: np.ndarray) -> dict[str, float]:
    """Summary statistics of a HEALPix weight mask."""
    w = np.asarray(mask, dtype=np.float64)
    w1 = float(np.mean(w))
    w2 = float(np.mean(w**2))
    w4 = float(np.mean(w**4))
    f_sky_eff = (w2**2) / w4 if w4 > 0 else 0.0
    return {
        "area_deg2": w1 * FULL_SKY_DEG2,
        "f_sky_mean": w1,
        "mean_w2": w2,
        "f_sky_eff": f_sky_eff,
        "area_eff_deg2": f_sky_eff * FULL_SKY_DEG2,
    }


def make_bandpower_binning(
    ell_min: int = 20, ell_max: int = 2000, n_bands: int = 24
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-spaced (with minimum width >= 8) harmonic bandpower binning matrix B (n_bands, lmax+1)."""
    raw = np.geomspace(ell_min, ell_max + 1, n_bands + 1)
    edges = np.round(raw).astype(int)
    edges[0] = ell_min
    edges[-1] = ell_max + 1
    # Ensure strictly increasing edges
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1
    edges[-1] = max(edges[-1], edges[-2] + 1)
    lmax_use = int(edges[-1] - 1)

    ell = np.arange(lmax_use + 1, dtype=np.float64)
    B = np.zeros((n_bands, lmax_use + 1), dtype=np.float64)
    ell_eff = np.zeros(n_bands, dtype=np.float64)
    for b in range(n_bands):
        lo, hi = edges[b], edges[b + 1]
        w = 2.0 * ell[lo:hi] + 1.0
        B[b, lo:hi] = w / np.sum(w)
        ell_eff[b] = float(np.sum(B[b, lo:hi] * ell[lo:hi]))
    return B, edges, ell_eff


def _eval_w_of_x(cl_w: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate w(x) = (1 / 4pi) sum_L (2L+1) C_L^W P_L(x) via Legendre recurrence."""
    L_max = len(cl_w) - 1
    w_x = np.zeros_like(x)
    p_prev = np.ones_like(x)
    w_x += (1.0 / (4.0 * np.pi)) * cl_w[0] * p_prev
    if L_max >= 1:
        p_curr = x.copy()
        w_x += (3.0 / (4.0 * np.pi)) * cl_w[1] * p_curr
        for L in range(2, L_max + 1):
            p_next = ((2 * L - 1) * x * p_curr - (L - 1) * p_prev) / L
            w_x += ((2 * L + 1) / (4.0 * np.pi)) * cl_w[L] * p_next
            p_prev, p_curr = p_curr, p_next
    return w_x


def compute_binned_spin2_coupling(
    cl_w: np.ndarray,
    B: np.ndarray,
    lmax: int,
) -> dict[str, np.ndarray]:
    """Exact curved-sky spin-2 mode-coupling matrices in bandpower space via Gauss-Legendre.

    Uses exact three-term Wigner d-function recurrence for d^l_{2,2}(x) and d^l_{2,-2}(x):
      M^+_{l1, l2} = (2 l2 + 1) / 4 * int_{-1}^1 [d^{l1}_{2,2} d^{l2}_{2,2} + d^{l1}_{2,-2} d^{l2}_{2,-2}] w(x) dx
      M^-_{l1, l2} = (2 l2 + 1) / 4 * int_{-1}^1 [d^{l1}_{2,2} d^{l2}_{2,2} - d^{l1}_{2,-2} d^{l2}_{2,-2}] w(x) dx

    Also computes the exact iNKA Gaussian covariance coupling kernel Xi^+_{b1, b2} and Xi^-_{b1, b2}
    (using C_L^{W^2} if passed, or C_L^W for binary masks where W^2 = W).

    Returns dict with:
      - op_plus:  (n_bands, lmax + 1) = B @ M^+
      - op_minus: (n_bands, lmax + 1) = B @ M^-
      - M_plus_bb:  (n_bands, n_bands) = B @ M^+ @ P_band (band-to-band EE->EE coupling)
      - M_minus_bb: (n_bands, n_bands) = B @ M^- @ P_band (band-to-band EE->BB coupling)
      - xi_plus:  (n_bands, n_bands)
      - xi_minus: (n_bands, n_bands)
    """
    n_quad = lmax + len(cl_w) // 2 + 24
    x, wt = leggauss(n_quad)
    w_x = _eval_w_of_x(cl_w, x)
    w_quad = 0.25 * wt * w_x  # factor 1/4 in M^+ and M^-

    n_bands = B.shape[0]
    # Accumulate Fp_b(x) = sum_l B_{bl} d^l_{2,2}(x), Fm_b(x) = sum_l B_{bl} d^l_{2,-2}(x)
    Fp = np.zeros((n_bands, n_quad), dtype=np.float64)
    Fm = np.zeros((n_bands, n_quad), dtype=np.float64)

    # Initial values at l = 2
    dp_prev = np.zeros_like(x)
    dm_prev = np.zeros_like(x)
    dp_curr = ((1.0 + x) * 0.5) ** 2
    dm_curr = ((1.0 - x) * 0.5) ** 2

    nz = np.flatnonzero(B[:, 2])
    if len(nz):
        Fp[nz] += B[nz, 2:3] * dp_curr[None, :]
        Fm[nz] += B[nz, 2:3] * dm_curr[None, :]

    for ell in range(2, lmax):
        c_next = ell * ((ell + 1) ** 2 - 4)
        c_curr = 2 * ell + 1
        c_prev = (ell + 1) * (ell**2 - 4)
        ell_ell1_x = (ell * (ell + 1)) * x
        dp_next = (c_curr * (ell_ell1_x - 4.0) * dp_curr - c_prev * dp_prev) / c_next
        dm_next = (c_curr * (ell_ell1_x + 4.0) * dm_curr - c_prev * dm_prev) / c_next

        l_new = ell + 1
        nz = np.flatnonzero(B[:, l_new])
        if len(nz):
            Fp[nz] += B[nz, l_new : l_new + 1] * dp_next[None, :]
            Fm[nz] += B[nz, l_new : l_new + 1] * dm_next[None, :]

        dp_prev, dp_curr = dp_curr, dp_next
        dm_prev, dm_curr = dm_curr, dm_next

    # Band-to-band covariance kernels
    Fpw = Fp * w_quad[None, :]
    Fmw = Fm * w_quad[None, :]
    xi_pp = Fpw @ Fp.T
    xi_mm = Fmw @ Fm.T
    xi_plus = xi_pp + xi_mm
    xi_minus = xi_pp - xi_mm

    # Exact (n_bands, lmax + 1) operators op_plus = B @ M^+ and op_minus = B @ M^-
    op_plus = np.zeros((n_bands, lmax + 1), dtype=np.float64)
    op_minus = np.zeros((n_bands, lmax + 1), dtype=np.float64)

    dp_prev = np.zeros_like(x)
    dm_prev = np.zeros_like(x)
    dp_curr = ((1.0 + x) * 0.5) ** 2
    dm_curr = ((1.0 - x) * 0.5) ** 2

    t_p = Fpw @ dp_curr
    t_m = Fmw @ dm_curr
    op_plus[:, 2] = 5.0 * (t_p + t_m)
    op_minus[:, 2] = 5.0 * (t_p - t_m)

    for ell in range(2, lmax):
        c_next = ell * ((ell + 1) ** 2 - 4)
        c_curr = 2 * ell + 1
        c_prev = (ell + 1) * (ell**2 - 4)
        ell_ell1_x = (ell * (ell + 1)) * x
        dp_next = (c_curr * (ell_ell1_x - 4.0) * dp_curr - c_prev * dp_prev) / c_next
        dm_next = (c_curr * (ell_ell1_x + 4.0) * dm_curr - c_prev * dm_prev) / c_next

        l_new = ell + 1
        t_p = Fpw @ dp_next
        t_m = Fmw @ dm_next
        fac = 2.0 * l_new + 1.0
        op_plus[:, l_new] = fac * (t_p + t_m)
        op_minus[:, l_new] = fac * (t_p - t_m)

        dp_prev, dp_curr = dp_curr, dp_next
        dm_prev, dm_curr = dm_curr, dm_next

    # Piece-wise constant band prolongation P_band (lmax + 1, n_bands)
    P_band = (B > 0).astype(np.float64).T
    M_plus_bb = op_plus @ P_band
    M_minus_bb = op_minus @ P_band

    return {
        "op_plus": op_plus,
        "op_minus": op_minus,
        "M_plus_bb": M_plus_bb,
        "M_minus_bb": M_minus_bb,
        "xi_plus": xi_plus,
        "xi_minus": xi_minus,
    }


def compute_binned_spin02_coupling(
    cl_w_gs: np.ndarray,
    B: np.ndarray,
    lmax: int,
) -> dict[str, np.ndarray]:
    """Exact curved-sky spin-0 x spin-2 mode-coupling matrix M^{02} for GGL (gE).

    Uses exact recurrence for d^l_{2,0}(x) = sqrt((l-2)!/(l+2)!) P_l^2(x):
      M^{02}_{l1, l2} = (2 l2 + 1) / 2 * int_{-1}^1 d^{l1}_{2,0}(x) d^{l2}_{2,0}(x) w_{gs}(x) dx
    """
    n_quad = lmax + len(cl_w_gs) // 2 + 24
    x, wt = leggauss(n_quad)
    w_x = _eval_w_of_x(cl_w_gs, x)
    w_quad = 0.5 * wt * w_x

    n_bands = B.shape[0]
    F02 = np.zeros((n_bands, n_quad), dtype=np.float64)

    # d^l_{2,0}(x): initial l=2: sqrt(3/8) * (1 - x^2)
    # Recurrence from general Varshalovich with m=2, m'=0:
    # l * sqrt((l+1)^2 - 4) * (l+1) * d^{l+1}_{2,0} = (2l+1) l (l+1) x d^l_{2,0} - (l+1) * sqrt(l^2 - 4) * l * d^{l-1}_{2,0}
    # Cancel l*(l+1):
    # sqrt((l+1)^2 - 4) d^{l+1}_{2,0} = (2l+1) x d^l_{2,0} - sqrt(l^2 - 4) d^{l-1}_{2,0}
    d_prev = np.zeros_like(x)
    d_curr = np.sqrt(3.0 / 8.0) * (1.0 - x**2)

    nz = np.flatnonzero(B[:, 2])
    if len(nz):
        F02[nz] += B[nz, 2:3] * d_curr[None, :]

    for ell in range(2, lmax):
        c_next = np.sqrt((ell + 1) ** 2 - 4.0)
        c_prev = np.sqrt(max(ell**2 - 4.0, 0.0))
        d_next = ((2 * ell + 1) * x * d_curr - c_prev * d_prev) / c_next
        l_new = ell + 1
        nz = np.flatnonzero(B[:, l_new])
        if len(nz):
            F02[nz] += B[nz, l_new : l_new + 1] * d_next[None, :]
        d_prev, d_curr = d_curr, d_next

    Fw = F02 * w_quad[None, :]
    xi_02 = Fw @ F02.T

    op_02 = np.zeros((n_bands, lmax + 1), dtype=np.float64)
    d_prev = np.zeros_like(x)
    d_curr = np.sqrt(3.0 / 8.0) * (1.0 - x**2)
    op_02[:, 2] = 5.0 * (Fw @ d_curr)
    for ell in range(2, lmax):
        c_next = np.sqrt((ell + 1) ** 2 - 4.0)
        c_prev = np.sqrt(max(ell**2 - 4.0, 0.0))
        d_next = ((2 * ell + 1) * x * d_curr - c_prev * d_prev) / c_next
        l_new = ell + 1
        op_02[:, l_new] = (2.0 * l_new + 1.0) * (Fw @ d_next)
        d_prev, d_curr = d_curr, d_next

    P_band = (B > 0).astype(np.float64).T
    M_02_bb = op_02 @ P_band
    return {"op_02": op_02, "M_02_bb": M_02_bb, "xi_02": xi_02}


def master_decouple_spin2_block(
    M_plus_bb: np.ndarray,
    M_minus_bb: np.ndarray,
) -> np.ndarray:
    """Invert the 2x2 block spin-2 bandpower coupling matrix [[M+, M-], [M-, M+]]."""
    nb = M_plus_bb.shape[0]
    block = np.block([[M_plus_bb, M_minus_bb], [M_minus_bb, M_plus_bb]])
    inv_block = np.linalg.inv(block)
    assert inv_block.shape == (2 * nb, 2 * nb)
    return inv_block


def run_healpy_pure_e_mc(
    mask: np.ndarray,
    cl_ee_true: np.ndarray,
    B: np.ndarray,
    M_plus_bb: np.ndarray,
    M_minus_bb: np.ndarray,
    n_sims: int = 32,
    seed: int = 2026,
    lmax_sim: int | None = None,
) -> dict[str, np.ndarray]:
    """Independent healpy Monte Carlo verification of spin-2 E -> B leakage on the mask.

    Generates n_sims full-sky pure-E Gaussian realizations (C_l^{BB}=0, C_l^{TT}=0),
    applies the mask to (Q, U), measures pseudo-C_l^{EE}, pseudo-C_l^{BB}, bins with B,
    and applies Master decoupling [[M+, M-], [M-, M+]]^{-1}.

    Returns:
      - cl_ee_raw_mean, cl_bb_raw_mean: mean coupled bandpowers (raw leakage!)
      - cl_ee_dec_mean, cl_bb_dec_mean: mean Master-decoupled bandpowers (unbiased check)
      - cl_bb_dec_std: standard deviation of Master-decoupled B-mode bandpowers (residual
        E-mode leakage sample variance — nonzero even for a pure-E noiseless sky!)
    """
    nside = hp.npix2nside(len(mask))
    lmax_b = B.shape[1] - 1
    if lmax_sim is None:
        lmax_sim = min(2 * nside, lmax_b)

    cl_zero = np.zeros(lmax_sim + 1, dtype=np.float64)
    cl_ee = np.zeros(lmax_sim + 1, dtype=np.float64)
    cl_ee[: min(len(cl_ee_true), lmax_sim + 1)] = cl_ee_true[
        : min(len(cl_ee_true), lmax_sim + 1)
    ]

    nb = B.shape[0]
    B_sub = B[:, : lmax_sim + 1]
    inv_block = master_decouple_spin2_block(M_plus_bb, M_minus_bb)

    ee_raw = np.zeros((n_sims, nb), dtype=np.float64)
    bb_raw = np.zeros((n_sims, nb), dtype=np.float64)
    ee_dec = np.zeros((n_sims, nb), dtype=np.float64)
    bb_dec = np.zeros((n_sims, nb), dtype=np.float64)

    rng = np.random.default_rng(seed)
    for i in range(n_sims):
        np.random.seed(int(rng.integers(0, 2**31 - 1)))
        # synfast with pol=True, new=True takes [TT, EE, BB, TE]
        _, q_map, u_map = hp.synfast(
            [cl_zero, cl_ee, cl_zero, cl_zero],
            nside=nside,
            lmax=lmax_sim,
            pol=True,
            new=True,
            verbose=False,
        )
        # Apply mask to Q, U and measure pseudo-C_l
        alm_t, alm_e, alm_b = hp.map2alm(
            [np.zeros_like(q_map), q_map * mask, u_map * mask],
            lmax=lmax_sim,
            pol=True,
            iter=0,
        )
        cl_e_obs = hp.alm2cl(alm_e, lmax=lmax_sim)
        cl_b_obs = hp.alm2cl(alm_b, lmax=lmax_sim)

        e_b = B_sub @ cl_e_obs
        b_b = B_sub @ cl_b_obs
        ee_raw[i] = e_b
        bb_raw[i] = b_b

        dec = inv_block @ np.concatenate([e_b, b_b])
        ee_dec[i] = dec[:nb]
        bb_dec[i] = dec[nb:]

    return {
        "cl_ee_raw_mean": np.mean(ee_raw, axis=0),
        "cl_bb_raw_mean": np.mean(bb_raw, axis=0),
        "cl_ee_dec_mean": np.mean(ee_dec, axis=0),
        "cl_bb_dec_mean": np.mean(bb_dec, axis=0),
        "cl_ee_dec_std": np.std(ee_dec, axis=0, ddof=1),
        "cl_bb_dec_std": np.std(bb_dec, axis=0, ddof=1),
    }


def build_unions_mask_suite(nside: int = 256) -> dict[str, dict]:
    """Build cap, UNIONS patchy (12% holes), and fragmented (22% holes) source/lens masks."""
    lens_cap = _make_cap_mask(nside, AREA_LENS_DEG2)
    src_cap = _make_cap_mask(nside, AREA_SOURCE_DEG2)
    lens_patchy, src_patchy = _make_unions_patchy_masks(
        nside, hole_frac=0.12, seed=42, extra_split=False
    )
    lens_frag, src_frag = _make_unions_patchy_masks(
        nside, hole_frac=0.22, seed=99, extra_split=True
    )
    return {
        "cap": {"lens": lens_cap, "src": src_cap},
        "patchy": {"lens": lens_patchy, "src": src_patchy},
        "fragmented": {"lens": lens_frag, "src": src_frag},
    }


def precompute_unions_mask_products(
    out_dir: Path,
    nside: int = 256,
    lmax_cl: int = 2048,
    n_bands: int = 20,
    n_mc_sims: int = 32,
) -> Path:
    """Precompute UNIONS patchy-mask curved-sky coupling matrices (spin-0, 0x2, 2) and E/B MC audit.

    Run with an environment providing `healpy` (e.g. `unions_3x2pt/.venv/bin/python`).
    Saves `estimator_masks_and_eb.npz` and `eb_purity_masks.json` in `out_dir`.
    """
    import json

    from covariance_budget.masks_and_coupling import compute_binned_spin0_coupling

    out_dir.mkdir(parents=True, exist_ok=True)
    masks = build_unions_mask_suite(nside=nside)

    # 1. Part A: E/B-mode separation purity audit on cap / patchy / fragmented + C2 apodization
    lmax_mc = min(2 * nside, 512)
    B_mc, _, ell_eff_mc = make_bandpower_binning(20, lmax_mc, n_bands=12)
    ell_mc = np.arange(lmax_mc + 1, dtype=np.float64)
    # Realistic UNIONS bin-3 cosmic-shear-like E-mode power spectrum (C_l ~ l^{-1.25})
    cl_ee_mc = np.zeros_like(ell_mc)
    cl_ee_mc[2:] = 2.5e-8 * (ell_mc[2:] / 100.0) ** (-1.25)

    eb_pseudo_cl = {}
    for geom_name, apod_list in [
        ("cap", [0.0]),
        ("patchy", [0.0, 0.25, 0.5, 1.0]),
        ("fragmented", [0.0, 0.5]),
    ]:
        for apod in apod_list:
            key = f"{geom_name}_apod{apod:.2f}"
            m_src = c2_apodize_mask(masks[geom_name]["src"], nside, apod)
            st = mask_stats(m_src)
            cl_w = hp.anafast(m_src, lmax=2 * nside, iter=0)
            coup = compute_binned_spin2_coupling(cl_w, B_mc, lmax=lmax_mc)
            pred_ee = coup["op_plus"] @ cl_ee_mc
            pred_bb = coup["op_minus"] @ cl_ee_mc
            leak_raw = pred_bb / np.maximum(pred_ee, 1e-30)

            entry = {
                "geometry": geom_name,
                "apod_deg": apod,
                "f_sky_eff": st["f_sky_eff"],
                "area_eff_deg2": st["area_eff_deg2"],
                "ell_eff": ell_eff_mc.tolist(),
                "raw_bb_over_ee": leak_raw.tolist(),
                "raw_bb_over_ee_ell100": float(np.interp(100.0, ell_eff_mc, leak_raw)),
                "raw_bb_over_ee_ell300": float(np.interp(300.0, ell_eff_mc, leak_raw)),
            }

            if key in ("cap_apod0.00", "patchy_apod0.00", "patchy_apod0.50", "fragmented_apod0.00"):
                mc = run_healpy_pure_e_mc(
                    m_src,
                    cl_ee_mc,
                    B_mc,
                    coup["M_plus_bb"],
                    coup["M_minus_bb"],
                    n_sims=n_mc_sims,
                    seed=2026,
                    lmax_sim=lmax_mc,
                )
                true_b = B_mc @ cl_ee_mc
                entry["mc_pred_ee_ratio_median"] = float(np.median(mc["cl_ee_raw_mean"] / pred_ee))
                entry["mc_pred_bb_ratio_median"] = float(np.median(mc["cl_bb_raw_mean"] / pred_bb))
                entry["mc_decoupled_bb_mean_over_ee"] = (
                    mc["cl_bb_dec_mean"] / np.maximum(true_b, 1e-30)
                ).tolist()
                entry["mc_decoupled_bb_std_over_ee"] = (
                    mc["cl_bb_dec_std"] / np.maximum(true_b, 1e-30)
                ).tolist()
                entry["mc_decoupled_bb_std_ell100"] = float(
                    np.interp(100.0, ell_eff_mc, mc["cl_bb_dec_std"] / np.maximum(true_b, 1e-30))
                )
                print(
                    f"  {key:22s} | area_eff={st['area_eff_deg2']:4.0f} deg2 | "
                    f"raw B/E(l=100)={entry['raw_bb_over_ee_ell100']*100:5.2f}% | "
                    f"MC/pred BB={entry['mc_pred_bb_ratio_median']:.3f} | "
                    f"dec BB_std/EE(l=100)={entry['mc_decoupled_bb_std_ell100']*100:.2f}%"
                )
            eb_pseudo_cl[key] = entry

    # 2. Full lmax_cl=2048 bandpower window functions on the patchy UNIONS mask
    m_lens_patchy = masks["patchy"]["lens"]
    m_src_patchy = masks["patchy"]["src"]
    m_src_apod05 = c2_apodize_mask(m_src_patchy, nside, 0.5)
    m_lens_apod05 = c2_apodize_mask(m_lens_patchy, nside, 0.5)
    apod05_fsky_ratio_s = mask_stats(m_src_apod05)["f_sky_eff"] / mask_stats(m_src_patchy)["f_sky_eff"]
    apod05_fsky_ratio_l = mask_stats(m_lens_apod05)["f_sky_eff"] / mask_stats(m_lens_patchy)["f_sky_eff"]

    B_pcl, edges_pcl, ell_eff_pcl = make_bandpower_binning(20, lmax_cl, n_bands=n_bands)
    cl_w_gg = hp.anafast(m_lens_patchy, lmax=2 * nside, iter=0)
    cl_w_ll = hp.anafast(m_src_patchy, lmax=2 * nside, iter=0)
    cl_w_gl = hp.anafast(m_lens_patchy, m_src_patchy, lmax=2 * nside, iter=0)

    op_gg, _ = compute_binned_spin0_coupling(cl_w_gg, B_pcl, lmax=lmax_cl)
    P_band = (B_pcl > 0).astype(np.float64).T
    F_gg_int = np.linalg.inv(op_gg @ P_band) @ op_gg

    c02 = compute_binned_spin02_coupling(cl_w_gl, B_pcl, lmax=lmax_cl)
    F_gl_int = np.linalg.inv(c02["M_02_bb"]) @ c02["op_02"]

    c22 = compute_binned_spin2_coupling(cl_w_ll, B_pcl, lmax=lmax_cl)
    inv_22 = master_decouple_spin2_block(c22["M_plus_bb"], c22["M_minus_bb"])
    nb = B_pcl.shape[0]
    F_ll_int = inv_22[:nb, :nb] @ c22["op_plus"] + inv_22[:nb, nb:] @ c22["op_minus"]

    npz_path = out_dir / "estimator_masks_and_eb.npz"
    np.savez(
        npz_path,
        ell_eff_pcl=ell_eff_pcl,
        edges_pcl=edges_pcl,
        F_gg_int=F_gg_int,
        F_gl_int=F_gl_int,
        F_ll_int=F_ll_int,
        apod05_fsky_ratio_l=np.array(apod05_fsky_ratio_l),
        apod05_fsky_ratio_s=np.array(apod05_fsky_ratio_s),
    )
    (out_dir / "eb_purity_masks.json").write_text(json.dumps(eb_pseudo_cl, indent=2))
    print(f"Saved {npz_path} and eb_purity_masks.json")
    return npz_path


if __name__ == "__main__":
    precompute_unions_mask_products(_THEORY_DIR / "results")
