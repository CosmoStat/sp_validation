"""Construct UNIONS-like patchy footprints and exact curved-sky mode-coupling matrices.

Run with an environment providing `healpy` (e.g. `unions_3x2pt/.venv/bin/python`).
Produces `out/masks_wl.npz` containing:
  - Mask power spectra W_ell for (gg, gl, ll) and cross-spectra for 3 footprint geometries:
      1. `cap`: equal-area circular cap (4,800 deg^2 source, 4,099 deg^2 lens)
      2. `patchy`: UNIONS-like Northern footprint (dec > 30 deg, |b| > 20 deg -> two disjoint
         lobes ~3,633 + 465 deg^2, plus ~12% patchy CFIS tile/star holes)
      3. `fragmented`: stress-test Swiss-cheese footprint (~22% holes + 3 disjoint lobes)
  - Exact curved-sky spin-0 mode-coupling matrices M^{00}_{bb'} and iNKA bandpower
    Gaussian covariance coupling kernels Xi_{bb'} for the 40 sqrt(ell) bandpowers.
"""

from __future__ import annotations

from pathlib import Path

import healpy as hp
import numpy as np
from numpy.polynomial.legendre import leggauss

FULL_SKY_DEG2 = 41252.96124941928
AREA_SOURCE_DEG2 = 4800.0
AREA_LENS_DEG2 = 4099.28


def _make_cap_mask(nside: int, area_deg2: float) -> np.ndarray:
    """Circular polar cap centered at north pole with exact area_deg2."""
    npix = hp.nside2npix(nside)
    theta, _ = hp.pix2ang(nside, np.arange(npix))
    f_sky = area_deg2 / FULL_SKY_DEG2
    cos_t_max = 1.0 - 2.0 * f_sky
    return (np.cos(theta) >= cos_t_max).astype(np.float64)


def _galactic_lat_deg(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Galactic latitude b (deg) from equatorial (RA, Dec) in J2000."""
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    # J2000 North Galactic Pole: RA=192.85948 deg, Dec=27.12825 deg
    ra_ngp = np.radians(192.85948)
    dec_ngp = np.radians(27.12825)
    sin_b = np.sin(dec) * np.sin(dec_ngp) + np.cos(dec) * np.cos(dec_ngp) * np.cos(
        ra - ra_ngp
    )
    return np.degrees(np.arcsin(np.clip(sin_b, -1.0, 1.0)))


def _punch_holes(
    mask: np.ndarray,
    nside: int,
    hole_frac: float,
    r_min_deg: float,
    r_max_deg: float,
    seed: int,
) -> np.ndarray:
    """Punch circular holes (stars/bad tiles) inside active mask pixels."""
    rng = np.random.default_rng(seed)
    m = mask.copy()
    active = np.flatnonzero(m > 0.5)
    target_remove = int(round(hole_frac * len(active)))
    removed = 0
    while removed < target_remove:
        pix = rng.choice(active)
        vec = hp.pix2vec(nside, int(pix))
        r_deg = rng.uniform(r_min_deg, r_max_deg)
        disc = hp.query_disc(nside, vec, np.radians(r_deg))
        newly = int(np.sum(m[disc] > 0.5))
        m[disc] = 0.0
        removed += newly
    return m


def _make_unions_patchy_masks(
    nside: int,
    hole_frac: float = 0.12,
    seed: int = 42,
    extra_split: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build UNIONS-like northern patchy source (4800 deg^2) and lens (4099 deg^2) masks."""
    npix = hp.nside2npix(nside)
    theta, phi = hp.pix2ang(nside, np.arange(npix))
    dec_deg = 90.0 - np.degrees(theta)
    ra_deg = np.degrees(phi)
    b_gal = _galactic_lat_deg(ra_deg, dec_deg)

    # Tune dec_min so that after galactic cut and holes, source area == 4800 deg^2
    # UNIONS is northern sky (dec > ~30 deg), split by Galactic plane into NGC + SGC lobes.
    # Start slightly larger than 4800 / (1 - hole_frac) to punch holes, then fine-tune dec cut.
    base_gal = np.abs(b_gal) > 19.0
    if extra_split:
        # Add an extra declination/RA gap to split into 3 disjoint lobes
        base_gal = base_gal & ~((ra_deg > 165.0) & (ra_deg < 190.0))

    # Find dec_min giving area = AREA_SOURCE_DEG2 / (1 - hole_frac) before holes
    pix_area = hp.nside2pixarea(nside, degrees=True)
    target_pre_src = AREA_SOURCE_DEG2 / (1.0 - hole_frac)
    dec_candidates = dec_deg[base_gal]
    dec_sorted = np.sort(dec_candidates)[::-1]
    n_pre = min(int(round(target_pre_src / pix_area)), len(dec_sorted) - 1)
    dec_cut_src = float(dec_sorted[n_pre])

    src_pre = (base_gal & (dec_deg >= dec_cut_src)).astype(np.float64)
    src_mask = _punch_holes(
        src_pre, nside, hole_frac=hole_frac, r_min_deg=0.25, r_max_deg=0.85, seed=seed
    )

    # Lens mask is a subset of source mask with area == 4099.28 deg^2 (slightly higher |b| cut,
    # matching unions_v2_lsx.yaml: "source footprint above the galactic latitude leaving it")
    src_active = src_mask > 0.5
    b_active = np.abs(b_gal[src_active])
    b_sorted = np.sort(b_active)[::-1]
    n_lens = min(int(round(AREA_LENS_DEG2 / pix_area)), len(b_sorted) - 1)
    b_cut_lens = float(b_sorted[n_lens])
    lens_mask = (src_active & (np.abs(b_gal) >= b_cut_lens)).astype(np.float64)

    return lens_mask, src_mask


def _compute_wl_dict(lens_mask: np.ndarray, src_mask: np.ndarray, lmax_wl: int) -> dict:
    """Compute mask power spectra W_ell = (2l+1) C_ell^W / (A_u A_v) for SSC and raw C_ell^W for iNKA."""
    masks = {"g": lens_mask, "l": src_mask}
    products = ("gg", "gl", "ll")
    alms = {
        w: hp.map2alm(masks[w[0]] * masks[w[1]], lmax=lmax_wl, iter=0) for w in products
    }
    areas = {
        w: float(4.0 * np.pi * np.mean(masks[w[0]] * masks[w[1]])) for w in products
    }
    ell = np.arange(lmax_wl + 1)

    out = {
        "area_g": float(4.0 * np.pi * np.mean(lens_mask)),
        "area_l": float(4.0 * np.pi * np.mean(src_mask)),
        "f_sky_g": float(np.mean(lens_mask)),
        "f_sky_l": float(np.mean(src_mask)),
        "mean_w2_g": float(np.mean(lens_mask**2)),
        "mean_w2_l": float(np.mean(src_mask**2)),
        "f_sky_eff_g": float(np.mean(lens_mask**2) ** 2 / np.mean(lens_mask**4)),
        "f_sky_eff_l": float(np.mean(src_mask**2) ** 2 / np.mean(src_mask**4)),
    }
    for u in products:
        for v in products:
            cl_uv = hp.alm2cl(alms[u], alms[v], lmax=lmax_wl)
            # Normalized W_ell for pyccl.sigma2_B_from_mask: (2l+1) C_l / (A_u A_v)
            out[f"ssc_wl_{u}_{v}"] = (2.0 * ell + 1.0) * cl_uv / (areas[u] * areas[v])
            # Raw C_l^W for mode-coupling M_{ll'}
            out[f"cl_w_{u}_{v}"] = cl_uv
    return out


def _make_bandpower_matrix(ell_min: int = 10, ell_max: int = 2000, n_bands: int = 40):
    edges = np.round(
        np.linspace(np.sqrt(ell_min), np.sqrt(ell_max), n_bands + 1) ** 2
    ).astype(int)
    edges[0] = ell_min
    edges[-1] = ell_max + 1
    ell = np.arange(ell_max + 1, dtype=float)
    B = np.zeros((n_bands, ell_max + 1), dtype=float)
    for b in range(n_bands):
        lo, hi = edges[b], edges[b + 1]
        w = 2.0 * ell[lo:hi] + 1.0
        B[b, lo:hi] = w / np.sum(w)
    return B


def compute_binned_spin0_coupling(
    cl_w: np.ndarray,
    B: np.ndarray,
    lmax: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact curved-sky spin-0 mode-coupling matrix and iNKA bandpower kernel via Gauss-Legendre.

    M^{00}_{l1 l2} = (2 l2 + 1) / 2 * int_{-1}^1 P_{l1}(x) P_{l2}(x) w(x) dx
    Xi^{00}_{l1 l2} = (1 / 2) * int_{-1}^1 P_{l1}(x) P_{l2}(x) w(x) dx
    where w(x) = (1 / 4pi) sum_L (2L + 1) C_L^W P_L(x).

    Returns:
        op_band: (n_band, lmax + 1) = B @ M^{00}
        xi_band: (n_band, n_band)   = B @ Xi^{00} @ B^T
    Note: computed directly in band space via F_b(x) = sum_l B_{bl} P_l(x) to avoid
    allocating (2001 x 2001) dense matrices in inner loops!
    """
    n_quad = lmax + len(cl_w) // 2 + 16
    x, wt = leggauss(n_quad)  # x in (-1, 1), wt weights

    # Evaluate w(x) = (1 / 4pi) sum_L (2L+1) C_L^W P_L(x) via Legendre recurrence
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

    # Accumulate band-weighted Legendre polynomials F_b(x) = sum_l B_{bl} P_l(x)
    # and also op_band[b, l2] = (2 l2 + 1) / 2 * int F_b(x) P_{l2}(x) w(x) dx
    n_bands = B.shape[0]
    F = np.zeros((n_bands, n_quad), dtype=float)
    p_prev = np.ones_like(x)
    # l = 0
    F += B[:, 0:1] * p_prev[None, :]
    p_curr = x.copy()
    F += B[:, 1:2] * p_curr[None, :]
    for ell in range(2, lmax + 1):
        p_next = ((2 * ell - 1) * x * p_curr - (ell - 1) * p_prev) / ell
        # Only bands containing ell have nonzero B[:, ell]
        nz = np.flatnonzero(B[:, ell])
        if len(nz):
            F[nz] += B[nz, ell : ell + 1] * p_next[None, :]
        p_prev, p_curr = p_curr, p_next

    # Xi_band[b1, b2] = 0.5 * sum_q wt_q w(x_q) F_{b1}(x_q) F_{b2}(x_q)
    w_quad = 0.5 * wt * w_x
    xi_band = (F * w_quad[None, :]) @ F.T

    # Also compute band-to-band window coupling M_bb = B @ M @ P_band (for bandpower leakage diagnostic)
    # and exact op_band = B @ M^{00} (n_bands, lmax + 1)
    Fw = F * w_quad[None, :]  # (n_bands, n_quad)
    op_band = np.zeros((n_bands, lmax + 1), dtype=float)
    p_prev = np.ones_like(x)
    op_band[:, 0] = 1.0 * (Fw @ p_prev)
    p_curr = x.copy()
    op_band[:, 1] = 3.0 * (Fw @ p_curr)
    for ell in range(2, lmax + 1):
        p_next = ((2 * ell - 1) * x * p_curr - (ell - 1) * p_prev) / ell
        op_band[:, ell] = (2 * ell + 1) * (Fw @ p_next)
        p_prev, p_curr = p_curr, p_next

    return op_band, xi_band


def main():
    out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    nside = 512
    lmax_wl = 3 * nside - 1  # 1535
    lmax_cl = 2000
    B = _make_bandpower_matrix(10, lmax_cl, 40)

    geometries = {
        "cap": (
            _make_cap_mask(nside, AREA_LENS_DEG2),
            _make_cap_mask(nside, AREA_SOURCE_DEG2),
        ),
        "patchy": _make_unions_patchy_masks(
            nside, hole_frac=0.12, seed=42, extra_split=False
        ),
        "fragmented": _make_unions_patchy_masks(
            nside, hole_frac=0.22, seed=99, extra_split=True
        ),
    }

    payload = {"nside": nside, "lmax_wl": lmax_wl, "lmax_cl": lmax_cl}
    for name, (m_g, m_l) in geometries.items():
        wl = _compute_wl_dict(m_g, m_l, lmax_wl)
        print(
            f"[{name:10s}] A_lens={wl['area_g'] * (180 / np.pi) ** 2:7.1f} deg^2, "
            f"A_src={wl['area_l'] * (180 / np.pi) ** 2:7.1f} deg^2, "
            f"f_sky_l={wl['f_sky_l']:.4f}, f_sky_g={wl['f_sky_g']:.4f}"
        )
        for k, v in wl.items():
            payload[f"{name}__{k}"] = v

        # Compute exact curved-sky iNKA bandpower kernels Xi_{bb'} and window operators op_{bl}
        # for the 6 distinct mask-pair combinations (gg,gg), (gl,gl), (ll,ll), (gg,gl), (gg,ll), (gl,ll)
        for u in ("gg", "gl", "ll"):
            for v in ("gg", "gl", "ll"):
                if u > v:
                    continue
                op_b, xi_b = compute_binned_spin0_coupling(
                    wl[f"cl_w_{u}_{v}"], B, lmax=lmax_cl
                )
                payload[f"{name}__xi_{u}_{v}"] = xi_b
                if u == v:
                    payload[f"{name}__op_{u}"] = op_b
                    # Check normalization: sum_l op_b[b, l] / f_sky should be ~1
                    norm = op_b.sum(axis=1) / wl[f"f_sky_{'l' if u == 'll' else 'g'}"]
                    print(
                        f"    {u}: op_norm=[{norm.min():.4f}, {norm.max():.4f}], "
                        f"offdiag_corr(b=10,11)={xi_b[10, 11] / np.sqrt(xi_b[10, 10] * xi_b[11, 11]):.4f}"
                    )

    out_path = out_dir / "masks_wl.npz"
    np.savez_compressed(out_path, **payload)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
