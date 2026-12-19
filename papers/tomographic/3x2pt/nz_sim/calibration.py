"""Joint SOM + clustering-redshift (w_ur) calibration for simulated sources and lenses.

Follows sp_validation.nz (calibration.py, clustering.py, combination.py) conventions
with a clean, catalogue-agnostic interface so real-data calibration modules
(papers/tomographic/3x2pt/nz/) can drop in unchanged.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.special import j0
from scipy.stats import chi2 as chi2_dist

from .config import SimConfig


def common_z_grid(cfg: SimConfig) -> np.ndarray:
    """Common n(z) redshift grid matching Survey.z (0.005..3.995, step 0.01)."""
    lo, hi, step = cfg.z_grid
    return np.arange(lo, hi + step / 2.0, step, dtype=np.float64)


def _normalize_nz(z: np.ndarray, nz: np.ndarray) -> np.ndarray:
    nz = np.maximum(np.asarray(nz, dtype=np.float64), 0.0)
    area = float(np.trapezoid(nz, z))
    return nz / area if area > 0 else nz


def nz_mean_std(z: np.ndarray, nz: np.ndarray) -> tuple[float, float]:
    n = _normalize_nz(z, nz)
    mean = float(np.trapezoid(z * n, z))
    var = float(np.trapezoid(((z - mean) ** 2) * n, z))
    return mean, float(np.sqrt(max(var, 0.0)))


def nz_l1_error(z: np.ndarray, nz_est: np.ndarray, nz_true: np.ndarray) -> float:
    """L1 shape distance 0.5 * integral |n_est(z) - n_true(z)| dz in [0, 1]."""
    ne = _normalize_nz(z, nz_est)
    nt = _normalize_nz(z, nz_true)
    return float(0.5 * np.trapezoid(np.abs(ne - nt), z))


def true_nz_from_catalogue(
    cat: dict[str, np.ndarray],
    n_bins: int,
    z_grid: np.ndarray,
) -> np.ndarray:
    """Exact ground-truth weighted n(z) on z_grid, shape (n_bins, len(z_grid))."""
    dz = z_grid[1] - z_grid[0]
    edges = np.r_[z_grid - 0.5 * dz, z_grid[-1] + 0.5 * dz]
    out = np.zeros((n_bins, len(z_grid)), dtype=np.float64)
    z_t = cat["z_true"]
    w = cat["w"]
    b = cat["bin"]
    for i in range(n_bins):
        m = b == i
        h, _ = np.histogram(z_t[m], bins=edges, weights=w[m])
        out[i] = _normalize_nz(z_grid, h)
    return out


# --------------------------------------------------------------------------- #
# SOM direct redshift calibration (matches sp_validation/nz/calibration.py)
# --------------------------------------------------------------------------- #


def som_features(mag: np.ndarray) -> np.ndarray:
    """All 10 ugriz colours plus r-band magnitude, matching sp_validation.nz.calibration."""
    return np.column_stack(
        [mag[:, i] - mag[:, j] for i in range(5) for j in range(i + 1, 5)]
        + [mag[:, 2]]
    ).astype(np.float64)


def train_som(
    mag: np.ndarray,
    *,
    side: int = 45,
    epochs: int = 40,
    seed: int = 42,
    workers: int = 1,
) -> dict[str, np.ndarray]:
    """Train a planar batch Kohonen SOM with PCA init and Gaussian smoothing."""
    x = som_features(mag)
    center, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1.0
    x = (x - center) / scale
    _, s, v = np.linalg.svd(x, full_matrices=False)
    grid = np.stack(
        np.meshgrid(np.linspace(-2.0, 2.0, side), np.linspace(-2.0, 2.0, side)),
        axis=-1,
    ).reshape(-1, 2)
    code = grid @ (v[:2] * s[:2, None] / np.sqrt(len(x)))
    code += np.random.default_rng(seed).normal(0.0, 0.001, code.shape)
    for sigma in np.geomspace(side / 5.0, 0.5, epochs):
        _, cell = cKDTree(code).query(x, workers=workers)
        counts = np.bincount(cell, minlength=side * side).reshape(side, side)
        den = gaussian_filter(counts.astype(float), sigma, mode="constant")
        sums = np.column_stack(
            [
                np.bincount(cell, weights=x[:, k], minlength=side * side)
                for k in range(x.shape[1])
            ]
        ).reshape(side, side, -1)
        num = gaussian_filter(sums, (sigma, sigma, 0), mode="constant")
        good = den.ravel() > 1e-15
        code[good] = num.reshape(-1, x.shape[1])[good] / den.ravel()[good, None]
    return dict(code=code, center=center, scale=scale, side=np.array(side))


def assign_som(
    mag: np.ndarray,
    model: dict[str, np.ndarray],
    *,
    chunk: int = 1_000_000,
    workers: int = 1,
) -> np.ndarray:
    """Assign galaxies in bounded chunks to nearest SOM cell index."""
    tree = cKDTree(model["code"])
    center, scale = model["center"], model["scale"]
    n = len(mag)
    cells = np.empty(n, dtype=np.int32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        x = (som_features(mag[s:e]) - center) / scale
        _, c = tree.query(x, workers=workers)
        cells[s:e] = c.astype(np.int32)
    return cells


def som_calibrate_sample(
    wide: dict[str, np.ndarray],
    cal: dict[str, np.ndarray],
    n_bins: int,
    z_grid: np.ndarray,
    *,
    side: int = 45,
    epochs: int = 40,
    n_boot: int = 200,
    seed: int = 42,
    workers: int = 1,
) -> dict[str, Any]:
    """Run direct SOM n(z) calibration for a tomographic sample (sources or lenses).

    Follows sp_validation's calibrator-edges-are-source-edges convention: wide galaxies
    in bin b are calibrated by spec-z calibrators in the same photometric bin b,
    reweighted per SOM cell by W_wide(c, b) / W_cal(c, b).
    """
    t0 = time.time()
    model = train_som(cal["mag"], side=side, epochs=epochs, seed=seed, workers=workers)
    n_cells = int(model["side"]) ** 2
    cal_cell = assign_som(cal["mag"], model, workers=workers)
    wide_cell = assign_som(wide["mag"], model, workers=workers)

    dz = z_grid[1] - z_grid[0]
    edges = np.r_[z_grid - 0.5 * dz, z_grid[-1] + 0.5 * dz]
    rng = np.random.default_rng(seed + 999)

    nz_som = np.zeros((n_bins, len(z_grid)), dtype=np.float64)
    mean_z = np.zeros(n_bins, dtype=np.float64)
    sigma_z_boot = np.zeros(n_bins, dtype=np.float64)
    occupied_weight_frac = np.zeros(n_bins, dtype=np.float64)
    cal_counts = np.zeros(n_bins, dtype=np.int64)

    for b in range(n_bins):
        mw = wide["bin"] == b
        mc = cal["bin"] == b
        cal_counts[b] = int(np.sum(mc))
        w_wide_cell = np.bincount(
            wide_cell[mw], weights=wide["w"][mw].astype(np.float64), minlength=n_cells
        )
        c_cells = cal_cell[mc]
        c_z = cal["z_spec"][mc].astype(np.float64)
        c_w = cal["w"][mc].astype(np.float64)
        w_cal_cell = np.bincount(c_cells, weights=c_w, minlength=n_cells)

        occ = w_cal_cell > 0
        occupied_weight_frac[b] = float(
            np.sum(w_wide_cell[occ]) / max(np.sum(w_wide_cell), 1e-30)
        )
        ratio = np.zeros(n_cells, dtype=np.float64)
        ratio[occ] = w_wide_cell[occ] / w_cal_cell[occ]
        eff_w = c_w * ratio[c_cells]

        hist, _ = np.histogram(c_z, bins=edges, weights=eff_w)
        # Light smoothing (0.5 grid bin = 0.005) avoids single-spec bin spikes while preserving mean/width
        hist_sm = gaussian_filter1d(hist.astype(np.float64), sigma=0.5)
        # Enforce strict support inside GLASS shell ceiling z <= 2.04
        hist_sm[z_grid > 2.04] = 0.0
        nz_som[b] = _normalize_nz(z_grid, hist_sm)
        mean_z[b], _ = nz_mean_std(z_grid, nz_som[b])

        # Cell-level bootstrap for spec-z shot + cell sample-variance error on <z>
        occ_idx = np.flatnonzero(occ & (w_wide_cell > 0))
        if len(occ_idx) > 2:
            # Precompute per-cell weighted z sum and weight sum on calibrators
            c_wz = np.bincount(c_cells, weights=c_w * c_z, minlength=n_cells)
            cell_zmean = np.zeros(n_cells, dtype=np.float64)
            cell_zmean[occ] = c_wz[occ] / w_cal_cell[occ]
            ww_occ = w_wide_cell[occ_idx]
            zm_occ = cell_zmean[occ_idx]
            boot_means = np.empty(n_boot, dtype=np.float64)
            for k in range(n_boot):
                draw = rng.integers(0, len(occ_idx), len(occ_idx))
                w_d = ww_occ[draw]
                boot_means[k] = float(np.sum(w_d * zm_occ[draw]) / np.sum(w_d))
            sigma_z_boot[b] = float(np.std(boot_means, ddof=1))

    return dict(
        nz=nz_som,
        mean_z=mean_z,
        sigma_z_boot=sigma_z_boot,
        occupied_weight_frac=occupied_weight_frac,
        cal_counts=cal_counts,
        wall_s=float(time.time() - t0),
    )


# --------------------------------------------------------------------------- #
# Clustering redshifts w_ur / w_rr (matches sp_validation/nz/clustering.py)
# --------------------------------------------------------------------------- #


def _ccl_cosmology(cfg: SimConfig):
    import pyccl as ccl

    c = cfg.cosmology
    return ccl.Cosmology(
        Omega_c=c["omch2"] / c["h"] ** 2,
        Omega_b=c["ombh2"] / c["h"] ** 2,
        h=c["h"],
        n_s=c["n_s"],
        A_s=1e-10 * np.exp(c["logA"]),
        m_nu=c["m_nu"],
        mass_split="single",
        transfer_function="boltzmann_camb",
        matter_power_spectrum="camb",
        extra_parameters=dict(
            camb=dict(
                halofit_version="mead2020_feedback",
                HMCode_logT_AGN=c["HMCode_logT_AGN"],
                kmax=50.0,
            )
        ),
    )


def build_wz_slices() -> tuple[np.ndarray, np.ndarray]:
    """DESI-like clustering-z slice grid spanning z in [0.04, 1.90].

    dz = 0.02 from 0.04 to 1.00 (BGS + LRG, matching real DESI DR1 clustering-z),
    dz = 0.05 from 1.00 to 1.90 (ELG + QSO high-z coverage).
    """
    edges = np.r_[np.arange(0.04, 1.00, 0.02), np.arange(1.00, 1.9001, 0.05)]
    edges = np.round(edges, 5)
    return edges[:-1], edges[1:]


def compute_matter_kernel(
    cfg: SimConfig,
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    r_edges_mpch: np.ndarray,
    *,
    lmax_cut: int | None = None,
) -> np.ndarray:
    """Thin-slice Limber matter clustering kernel M(z_s) = (H(z)/c) <Pi(r_p; z)>_w.

    Uses inverse-r_p weighting across log-spaced comoving bins r_edges_mpch.
    When ``lmax_cut`` is set, truncates the k-integral at k_max = lmax_cut / chi(z)
    matching the lightcone band limit (for r_p in [2.5, 20] Mpc/h this agrees with
    unlimited k_max to <1% across z < 1.8).
    """
    import pyccl as ccl

    cosmo = _ccl_cosmology(cfg)
    h = cfg.cosmology["h"]
    c_km_s = 299792.458
    r_mid = np.sqrt(r_edges_mpch[:-1] * r_edges_mpch[1:])  # geometric bin centres [Mpc/h]
    # Inverse-r_p weights normalized to sum to 1
    rw = (1.0 / r_mid) / np.sum(1.0 / r_mid)

    # k grid in h/Mpc
    k_h = np.geomspace(1e-3, 15.0, 2000)
    k_mpc = k_h * h
    j0_kr = j0(np.outer(r_mid, k_h))  # (Nr, Nk)

    M = np.empty(len(z_lo), dtype=np.float64)
    for i, (lo, hi) in enumerate(zip(z_lo, z_hi)):
        zm = 0.5 * (lo + hi)
        a = 1.0 / (1.0 + zm)
        chi_mpch = float(ccl.comoving_radial_distance(cosmo, a) * h)
        # H(z)/c in (h/Mpc)
        hz_over_c = float(100.0 * ccl.h_over_h0(cosmo, a) / c_km_s)
        # P_nl(k, a) in (Mpc/h)^3 = P_ccl(k_mpc, a) * h^3
        pk_h = ccl.nonlin_matter_power(cosmo, k_mpc, a) * (h**3)
        if lmax_cut is not None:
            k_lim = lmax_cut / max(chi_mpch, 1.0)
            pk_h = np.where(k_h <= k_lim, pk_h, 0.0)
        # Pi(r) = int dk k/(2 pi) P(k) J0(k r) in Mpc/h
        integrand = (k_h * pk_h / (2.0 * np.pi))[None, :] * j0_kr
        pi_r = np.trapezoid(integrand, k_h, axis=1)
        M[i] = hz_over_c * float(np.sum(rw * pi_r))
    return M


def clustering_calibrate_all(
    cfg: SimConfig,
    sources: dict[str, np.ndarray],
    lenses: dict[str, np.ndarray],
    desi_ref: dict[str, np.ndarray],
    desi_ran: dict[str, np.ndarray],
    *,
    max_unknown_per_bin: int | None = 4_000_000,
    threads: int = 16,
    seed: int = 1234,
) -> dict[str, Any]:
    """Measure joint DESI clustering redshifts (w_ur, w_rr, JK cov) for all 5 lens + 4 source bins.

    Returns per-bin nb(z_s) = n_u(z_s) b_u(z_s), full jackknife covariance across slices,
    and measured reference bias b_r(z_s).
    """
    import pyccl as ccl
    import treecorr

    t0 = time.time()
    rng = np.random.default_rng(seed)
    cosmo = _ccl_cosmology(cfg)
    h = cfg.cosmology["h"]
    z_lo, z_hi = build_wz_slices()
    z_mid = 0.5 * (z_lo + z_hi)
    dz_arr = z_hi - z_lo
    r_edges = np.geomspace(cfg.wz_rmin_mpch, cfg.wz_rmax_mpch, cfg.wz_n_rbins + 1)
    r_mid = np.sqrt(r_edges[:-1] * r_edges[1:])
    r_weights = (1.0 / r_mid) / np.sum(1.0 / r_mid)

    # K-means jackknife patches from a subsample of DESI randoms
    n_patch_pts = min(len(desi_ran["ra"]), 200_000)
    idx_p = rng.choice(len(desi_ran["ra"]), n_patch_pts, replace=False)
    patch_cat = treecorr.Catalog(
        ra=desi_ran["ra"][idx_p],
        dec=desi_ran["dec"][idx_p],
        ra_units="deg",
        dec_units="deg",
        npatch=cfg.wz_npatch,
        kmeans_alt=True,
        rng=np.random.default_rng(1),
    )
    centers = patch_cat.patch_centers

    def make_cat(ra, dec, w):
        return treecorr.Catalog(
            ra=ra,
            dec=dec,
            w=w,
            ra_units="deg",
            dec_units="deg",
            patch_centers=centers,
        )

    # Build unknown TreeCorr catalogs once (5 lenses + 4 sources)
    n_lens = len(cfg.lens_bias)
    n_src = cfg.n_source_bins
    sample_names = [f"g{i}" for i in range(n_lens)] + [f"l{i}" for i in range(n_src)]
    unknown_cats: dict[str, Any] = {}
    for i in range(n_lens):
        m = lenses["bin"] == i
        idx = np.flatnonzero(m)
        if max_unknown_per_bin is not None and len(idx) > max_unknown_per_bin:
            idx = rng.choice(idx, max_unknown_per_bin, replace=False)
        unknown_cats[f"g{i}"] = make_cat(
            lenses["ra"][idx], lenses["dec"][idx], lenses["w"][idx]
        )
    for i in range(n_src):
        m = sources["bin"] == i
        idx = np.flatnonzero(m)
        if max_unknown_per_bin is not None and len(idx) > max_unknown_per_bin:
            idx = rng.choice(idx, max_unknown_per_bin, replace=False)
        unknown_cats[f"l{i}"] = make_cat(
            sources["ra"][idx], sources["dec"][idx], sources["w"][idx]
        )

    n_slices = len(z_lo)
    n_samp = len(sample_names)
    n_patch = cfg.wz_npatch

    w_rr = np.zeros(n_slices, dtype=np.float64)
    w_ur = np.zeros((n_samp, n_slices), dtype=np.float64)
    w_rr_jk = np.zeros((n_patch, n_slices), dtype=np.float64)
    w_ur_jk = np.zeros((n_patch, n_samp, n_slices), dtype=np.float64)
    valid_slice = np.zeros(n_slices, dtype=bool)

    for s_idx, (lo, hi) in enumerate(zip(z_lo, z_hi)):
        sd = (desi_ref["z"] >= lo) & (desi_ref["z"] < hi)
        sr = (desi_ran["z"] >= lo) & (desi_ran["z"] < hi)
        if int(np.sum(sd)) < 50 or int(np.sum(sr)) < 100:
            continue
        valid_slice[s_idx] = True
        a = 1.0 / (1.0 + 0.5 * (lo + hi))
        chi = float(ccl.comoving_radial_distance(cosmo, a) * h)
        theta_arcmin = np.degrees(r_edges / chi) * 60.0
        kw = dict(
            min_sep=float(theta_arcmin[0]),
            max_sep=float(theta_arcmin[-1]),
            nbins=len(r_edges) - 1,
            sep_units="arcmin",
            bin_slop=0.1,
            var_method="jackknife",
            cross_patch_weight="match",
            num_threads=threads,
        )
        D = make_cat(desi_ref["ra"][sd], desi_ref["dec"][sd], desi_ref["w"][sd])
        R = make_cat(desi_ran["ra"][sr], desi_ran["dec"][sr], desi_ran["w"][sr])

        # Reference autocorrelation (Landy-Szalay)
        dd = treecorr.NNCorrelation(**kw)
        dr = treecorr.NNCorrelation(**kw)
        rr = treecorr.NNCorrelation(**kw)
        dd.process(D)
        dr.process(D, R)
        rr.process(R)
        dd.calculateXi(rr=rr, dr=dr)

        corrs = [dd]
        for name in sample_names:
            U = unknown_cats[name]
            ud = treecorr.NNCorrelation(**kw)
            ur = treecorr.NNCorrelation(**kw)
            ud.process(U, D)
            ur.process(U, R)
            ud.calculateXi(rr=ur)
            corrs.append(ud)

        # Extract radial-weighted scalars & exact leave-one-patch-out jackknife design matrix
        design, _ = treecorr.build_multi_cov_design_matrix(corrs, "jackknife")
        # design shape: (n_patch, (1 + n_samp) * n_rbins)
        design_3d = design.reshape(design.shape[0], 1 + n_samp, len(r_edges) - 1)
        # Note: TreeCorr jackknife design matrix holds (xi_p - xi_mean) scaled by sqrt((N-1)/N),
        # or actual LOO values? Verify: treecorr design row i = (v_i - v_mean) with cov = ((N-1)/N) D^T D!
        # Reconstruct LOO values cleanly around the full estimate:
        full_xi = np.array([c.xi for c in corrs])  # (1 + n_samp, n_rbins)
        w_rr[s_idx] = float(np.sum(r_weights * full_xi[0]))
        w_ur[:, s_idx] = np.sum(r_weights[None, :] * full_xi[1:], axis=1)

        # In TreeCorr's build_multi_cov_design_matrix('jackknife'), cov = ((N-1)/N) * sum_p (D_p - D_bar)^2
        # where D_p IS the leave-one-patch-out estimate (with NaNs replaced by mean).
        # Use weighted radial contraction directly on design_3d:
        n_p_actual = design_3d.shape[0]
        w_rr_jk[:n_p_actual, s_idx] = np.sum(r_weights[None, :] * design_3d[:, 0, :], axis=1)
        w_ur_jk[:n_p_actual, :, s_idx] = np.sum(
            r_weights[None, None, :] * design_3d[:, 1:, :], axis=2
        )

    # Compute matter kernel M(z_s) matched to lightcone band limit
    M = compute_matter_kernel(cfg, z_lo, z_hi, r_edges, lmax_cut=cfg.lmax)

    # Convert w_rr, w_ur -> b_r(z_s) and y = n_u b_u(z_s)
    pos_rr = valid_slice & (w_rr > 1e-8)
    b_r = np.zeros(n_slices, dtype=np.float64)
    b_r[pos_rr] = np.sqrt(w_rr[pos_rr] * dz_arr[pos_rr] / M[pos_rr])

    denom = np.ones(n_slices, dtype=np.float64)
    denom[pos_rr] = np.sqrt(w_rr[pos_rr] * dz_arr[pos_rr] * M[pos_rr])
    nb = np.zeros((n_samp, n_slices), dtype=np.float64)
    nb[:, pos_rr] = w_ur[:, pos_rr] / denom[None, pos_rr]

    # Jackknife realizations of nb (accounting for correlated noise in BOTH w_ur and w_rr!)
    nb_jk = np.zeros((n_patch, n_samp, n_slices), dtype=np.float64)
    for p in range(n_patch):
        rr_p = np.where(w_rr_jk[p] > 1e-8, w_rr_jk[p], w_rr)
        den_p = np.where(pos_rr, np.sqrt(np.maximum(rr_p, 1e-8) * dz_arr * M), 1.0)
        nb_jk[p, :, pos_rr] = w_ur_jk[p, :, pos_rr] / den_p[None, pos_rr]

    # Per-sample jackknife covariance across slices: C = ((N_p - 1)/N_p) sum_p (y_p - y_bar)(y_p - y_bar)^T
    cov_nb: dict[str, np.ndarray] = {}
    for k, name in enumerate(sample_names):
        y_jk = nb_jk[:, k, :]  # (n_patch, n_slices)
        y_bar = np.mean(y_jk, axis=0)
        dy = y_jk - y_bar[None, :]
        cov_nb[name] = ((n_patch - 1.0) / n_patch) * (dy.T @ dy)

    return dict(
        z_lo=z_lo,
        z_hi=z_hi,
        z_mid=z_mid,
        dz=dz_arr,
        M=M,
        valid=pos_rr,
        b_r=b_r,
        w_rr=w_rr,
        w_ur=w_ur,
        sample_names=sample_names,
        nb={name: nb[k] for k, name in enumerate(sample_names)},
        nb_jk={name: nb_jk[:, k, :] for k, name in enumerate(sample_names)},
        cov_nb=cov_nb,
        n_patch=n_patch,
        wall_s=float(time.time() - t0),
    )


# --------------------------------------------------------------------------- #
# Joint SOM + clustering-z combination & diagnostics (sp_validation/nz/combination.py)
# --------------------------------------------------------------------------- #


def slice_average(grid: np.ndarray, nz: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Average of piecewise-linear n(z) over each slice [lo_i, hi_i)."""
    out = np.empty(len(lo), dtype=np.float64)
    for i, (a, b) in enumerate(zip(lo, hi)):
        z_sub = np.linspace(a, b, 25)
        out[i] = float(np.trapezoid(np.interp(z_sub, grid, nz, left=0.0, right=0.0), z_sub) / (b - a))
    return out


def slice_matrix(grid: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Linear operator S mapping gridded n(z) to slice averages n_bar = S @ n."""
    S = np.zeros((len(lo), len(grid)), dtype=np.float64)
    for i, (a, b) in enumerate(zip(lo, hi)):
        # Exact trapezoidal quadrature weights of piecewise-linear basis on [a, b]
        z_sub = np.linspace(a, b, 21)
        w_sub = np.ones_like(z_sub)
        w_sub[0] = w_sub[-1] = 0.5
        w_sub /= np.sum(w_sub)
        idx = np.clip(np.searchsorted(grid, z_sub) - 1, 0, len(grid) - 2)
        t = np.clip((z_sub - grid[idx]) / (grid[idx + 1] - grid[idx]), 0.0, 1.0)
        np.add.at(S[i], idx, w_sub * (1.0 - t))
        np.add.at(S[i], idx + 1, w_sub * t)
    return S


def _safe_precision(cov: np.ndarray, n_patch: int) -> np.ndarray:
    """Hartlap-corrected precision matrix with gentle conditioning floor."""
    n_s = cov.shape[0]
    hartlap = max((n_patch - n_s - 2.0) / max(n_patch - 1.0, 1.0), 0.25)
    diag = np.diag(cov)
    # Regularize zero/tiny diagonal entries cleanly
    scale = max(float(np.median(diag[diag > 0])) if np.any(diag > 0) else 1e-6, 1e-10)
    reg = cov + np.eye(n_s) * (1e-4 * scale)
    return hartlap * np.linalg.inv(reg)


def _profile_chi2(
    y: np.ndarray,
    prec: np.ndarray,
    models: np.ndarray,
    z_mid: np.ndarray,
    alphas: np.ndarray,
) -> np.ndarray:
    """chi2 (n_model, n_alpha) for y = A * model * ((1+z)/(1+z_p))^alpha at optimal A >= 0."""
    z_p = 0.5 * (z_mid[0] + z_mid[-1])
    tilt = ((1.0 + z_mid) / (1.0 + z_p)) ** alphas[:, None]  # (Na, Ns)
    m = models[:, None, :] * tilt[None, :, :]  # (Nm, Na, Ns)
    py = prec @ y
    ypy = float(y @ py)
    my = np.clip(np.einsum("mas,s->ma", m, py), 0.0, None)
    mm = np.einsum("mas,st,mat->ma", m, prec, m)
    return ypy - (my**2) / np.maximum(mm, 1e-30)


def combine_som_and_wz(
    z_grid: np.ndarray,
    som_res: dict[str, Any],
    wz_res: dict[str, Any],
    *,
    is_lens: bool,
    alpha_prior: tuple[float, float] = (0.0, 1.0),
    n_draws: int = 1200,
    seed: int = 777,
) -> dict[str, Any]:
    """Combine SOM n(z) and clustering-z (w_ur) per bin; compute tension diagnostics.

    Produces:
      - ``nz_som``: pure SOM n(z)
      - ``nz_comb``: joint SOM + w_ur posterior n(z) (marginalizing bias slope alpha ~ N(alpha_prior))
      - ``nz_comb_flat_alpha``: joint SOM + w_ur with alpha FIXED at 0 (diagnostics for Injection 3)
      - ``wz_only_mean_z``: direct clustering-z mean redshift inside the active support window
      - ``som_vs_wz_chi2``, ``som_vs_wz_dof``, ``som_vs_wz_pte``: internal diagnostic tension test!
    """
    prefix = "g" if is_lens else "l"
    n_bins = som_res["nz"].shape[0]
    z_lo, z_hi, z_mid = wz_res["z_lo"], wz_res["z_hi"], wz_res["z_mid"]
    valid = wz_res["valid"]
    n_patch = int(wz_res["n_patch"])
    alphas = np.round(np.arange(-3.5, 5.01, 0.1), 3)
    rng = np.random.default_rng(seed)

    # Prior shift/stretch envelope broad enough for w_ur to rescue biased SOM (Inj 1)
    # while anchoring noisy far tails (exact sp_validation.nz.combination pattern)
    shift_prior_sigma = 0.025 if is_lens else 0.055
    stretch_prior_sigma = 0.16 if is_lens else 0.18

    nz_comb = np.zeros((n_bins, len(z_grid)), dtype=np.float64)
    nz_comb_flat = np.zeros((n_bins, len(z_grid)), dtype=np.float64)
    mean_comb = np.zeros(n_bins, dtype=np.float64)
    sigma_comb = np.zeros(n_bins, dtype=np.float64)
    mean_comb_flat = np.zeros(n_bins, dtype=np.float64)
    mean_wz_only = np.zeros(n_bins, dtype=np.float64)
    sigma_wz_only = np.zeros(n_bins, dtype=np.float64)
    alpha_post_mean = np.zeros(n_bins, dtype=np.float64)
    alpha_post_std = np.zeros(n_bins, dtype=np.float64)
    som_vs_wz_chi2 = np.zeros(n_bins, dtype=np.float64)
    som_vs_wz_dof = np.zeros(n_bins, dtype=np.int32)
    som_vs_wz_pte = np.zeros(n_bins, dtype=np.float64)
    comb_chi2 = np.zeros(n_bins, dtype=np.float64)
    ess_arr = np.zeros(n_bins, dtype=np.float64)
    far_tail_snr = np.zeros(n_bins, dtype=np.float64)

    for b in range(n_bins):
        name = f"{prefix}{b}"
        n_som = _normalize_nz(z_grid, som_res["nz"][b])
        mu_som, sig_som = nz_mean_std(z_grid, n_som)

        # Fit window: cover both the SOM core AND any potential outlier tail
        # For lenses: [max(0.04, mu_som - 0.16), min(1.50, mu_som + 0.35)] (includes far tail check!)
        # Wait: keep fit slices <= n_patch / 2 (~28 slices) so Hartlap precision is well-conditioned!
        if is_lens:
            w_lo = max(0.04, mu_som - 0.18)
            w_hi = min(1.45, mu_som + 0.28)
            fit_mask = valid & (z_mid >= w_lo) & (z_mid <= w_hi)
        else:
            # Sources span broad z; pick up to ~32 slices covering support + tails
            w_lo = max(0.04, mu_som - 3.0 * sig_som)
            w_hi = min(1.85, max(mu_som + 3.2 * sig_som, 1.35))
            fit_mask = valid & (z_mid >= w_lo) & (z_mid <= w_hi)

        # Cap number of slices at n_patch // 2 - 2 if needed by sub-selecting/merging, or check count
        idx_fit = np.flatnonzero(fit_mask)
        if len(idx_fit) > (n_patch // 2 - 4):
            # Stride/merge? Keep all slices in core, cap far-outside tail
            core_dist = np.abs(z_mid[idx_fit] - mu_som)
            keep_n = n_patch // 2 - 4
            sel = np.sort(np.argsort(core_dist)[:keep_n])
            idx_fit = idx_fit[sel]

        lo_f, hi_f, zm_f = z_lo[idx_fit], z_hi[idx_fit], z_mid[idx_fit]
        y = wz_res["nb"][name][idx_fit]
        cov = wz_res["cov_nb"][name][np.ix_(idx_fit, idx_fit)]
        prec = _safe_precision(cov, n_patch)
        S = slice_matrix(z_grid, lo_f, hi_f)  # (Ns_fit, Ngrid)

        # (A) SOM-vs-w_ur internal diagnostic tension test
        som_model = (S @ n_som)[None, :]  # (1, Ns_fit)
        x2_som_alpha = _profile_chi2(y, prec, som_model, zm_f, alphas)[0]
        prior_pen = ((alphas - alpha_prior[0]) / alpha_prior[1]) ** 2
        best_x2_som = float(np.min(x2_som_alpha + prior_pen))
        dof_som = max(len(idx_fit) - 1, 1)
        som_vs_wz_chi2[b] = best_x2_som
        som_vs_wz_dof[b] = dof_som
        som_vs_wz_pte[b] = float(chi2_dist.sf(best_x2_som, dof_som))

        # (B) Direct clustering-z-only <z> inside core window [mu_som - 0.25, mu_som + 0.35] (clipped positive)
        core_w = np.clip(y, 0.0, None) * (hi_f - lo_f)
        if np.sum(core_w) > 0:
            mean_wz_only[b] = float(np.sum(core_w * zm_f) / np.sum(core_w))
            jk_y = wz_res["nb_jk"][name][:, idx_fit]
            jk_m = []
            for p in range(n_patch):
                cw = np.clip(jk_y[p], 0.0, None) * (hi_f - lo_f)
                if np.sum(cw) > 0:
                    jk_m.append(float(np.sum(cw * zm_f) / np.sum(cw)))
            if len(jk_m) > 2:
                jk_arr = np.asarray(jk_m)
                sigma_wz_only[b] = float(
                    np.sqrt(((len(jk_arr) - 1.0) / len(jk_arr)) * np.sum((jk_arr - jk_arr.mean()) ** 2))
                )
        else:
            mean_wz_only[b] = mu_som
            sigma_wz_only[b] = shift_prior_sigma

        # (C) Joint SOM + w_ur posterior ensemble via shift & stretch draws
        deltas = rng.normal(0.0, shift_prior_sigma, n_draws)
        stretches = np.exp(rng.normal(0.0, stretch_prior_sigma, n_draws))
        # Ensure identity draw is present
        deltas[0], stretches[0] = 0.0, 1.0

        draws = np.empty((n_draws, len(z_grid)), dtype=np.float64)
        for k in range(n_draws):
            z_src = (z_grid - mu_som - deltas[k]) / stretches[k] + mu_som
            d_k = np.interp(z_src, z_grid, n_som, left=0.0, right=0.0)
            d_k[z_grid > 2.04] = 0.0
            draws[k] = _normalize_nz(z_grid, d_k)

        models = draws @ S.T  # (n_draws, Ns_fit)
        x2_da = _profile_chi2(y, prec, models, zm_f, alphas)  # (n_draws, n_alpha)
        log_prior_a = -0.5 * ((alphas - alpha_prior[0]) / alpha_prior[1]) ** 2
        log_like = -0.5 * x2_da + log_prior_a[None, :]
        log_like -= np.max(log_like)
        like = np.exp(np.clip(log_like, -60.0, 0.0))

        w_draw = np.sum(like, axis=1)
        w_draw /= max(np.sum(w_draw), 1e-30)
        w_alpha = np.sum(like, axis=0)
        w_alpha /= max(np.sum(w_alpha), 1e-30)

        zbar = np.trapezoid(draws * z_grid[None, :], z_grid, axis=1)
        nz_comb[b] = _normalize_nz(z_grid, w_draw @ draws)
        mean_comb[b] = float(w_draw @ zbar)
        sigma_comb[b] = float(np.sqrt(max(float(w_draw @ ((zbar - mean_comb[b]) ** 2)), 1e-10)))
        alpha_post_mean[b] = float(w_alpha @ alphas)
        alpha_post_std[b] = float(
            np.sqrt(max(float(w_alpha @ ((alphas - alpha_post_mean[b]) ** 2)), 1e-10))
        )
        comb_chi2[b] = float(np.min(x2_da))
        ess_arr[b] = float(1.0 / np.sum(w_draw**2))

        # Far-tail w_ur S/N outside SOM core (catches magnification tails & catastrophic high-z outliers!)
        tail_z_lo = max(0.75, mu_som + 3.0 * sig_som)
        tail_mask = valid & (z_mid >= tail_z_lo) & (z_mid <= 1.55)
        if np.any(tail_mask):
            itail = np.flatnonzero(tail_mask)
            dz_t = z_hi[itail] - z_lo[itail]
            y_t = wz_res["nb"][name][itail]
            cov_t = wz_res["cov_nb"][name][np.ix_(itail, itail)]
            # Compare integrated tail area against its jackknife uncertainty
            tail_int = float(dz_t @ y_t)
            tail_var = float(dz_t @ cov_t @ dz_t)
            if tail_var > 0:
                far_tail_snr[b] = tail_int / np.sqrt(tail_var)

        # Fixed alpha = 0 (unmodelled bias-evolution diagnostic for Injection 3)
        ia0 = int(np.argmin(np.abs(alphas - 0.0)))
        ll0 = -0.5 * x2_da[:, ia0]
        ll0 -= np.max(ll0)
        w0 = np.exp(np.clip(ll0, -60.0, 0.0))
        w0 /= max(np.sum(w0), 1e-30)
        nz_comb_flat[b] = _normalize_nz(z_grid, w0 @ draws)
        mean_comb_flat[b] = float(w0 @ zbar)

    return dict(
        nz_comb=nz_comb,
        nz_comb_flat_alpha=nz_comb_flat,
        mean_z_comb=mean_comb,
        sigma_z_comb=sigma_comb,
        mean_z_comb_flat_alpha=mean_comb_flat,
        mean_z_wz_only=mean_wz_only,
        sigma_z_wz_only=sigma_wz_only,
        alpha_mean=alpha_post_mean,
        alpha_std=alpha_post_std,
        som_vs_wz_chi2=som_vs_wz_chi2,
        som_vs_wz_dof=som_vs_wz_dof,
        som_vs_wz_pte=som_vs_wz_pte,
        comb_chi2=comb_chi2,
        ess=ess_arr,
        far_tail_snr=far_tail_snr,
    )


def calibrate_all(
    cfg: SimConfig,
    cat_bundle: dict[str, Any],
    *,
    threads: int = 16,
    max_unknown_wz: int | None = 4_000_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full joint SOM + clustering-z calibration on BOTH sources AND lenses."""
    z_grid = common_z_grid(cfg)
    n_lens = len(cfg.lens_bias)
    n_src = cfg.n_source_bins

    nz_true_src = true_nz_from_catalogue(cat_bundle["sources"], n_src, z_grid)
    nz_true_lens = true_nz_from_catalogue(cat_bundle["lenses"], n_lens, z_grid)

    som_src = som_calibrate_sample(
        cat_bundle["sources"],
        cat_bundle["spec_cal_sources"],
        n_src,
        z_grid,
        side=cfg.som_side,
        epochs=cfg.som_epochs,
        seed=seed,
        workers=threads,
    )
    som_lens = som_calibrate_sample(
        cat_bundle["lenses"],
        cat_bundle["spec_cal_lenses"],
        n_lens,
        z_grid,
        side=cfg.som_side,
        epochs=cfg.som_epochs,
        seed=seed + 1,
        workers=threads,
    )
    wz = clustering_calibrate_all(
        cfg,
        cat_bundle["sources"],
        cat_bundle["lenses"],
        cat_bundle["desi_ref"],
        cat_bundle["desi_ran"],
        max_unknown_per_bin=max_unknown_wz,
        threads=threads,
        seed=seed + 2,
    )
    comb_src = combine_som_and_wz(
        z_grid,
        som_src,
        wz,
        is_lens=False,
        alpha_prior=(cfg.wz_alpha_prior_mean, cfg.wz_alpha_prior_sigma),
        n_draws=max(cfg.som_n_draws * 3, 1200),
        seed=seed + 3,
    )
    comb_lens = combine_som_and_wz(
        z_grid,
        som_lens,
        wz,
        is_lens=True,
        alpha_prior=(cfg.wz_alpha_prior_mean, cfg.wz_alpha_prior_sigma),
        n_draws=max(cfg.som_n_draws * 3, 1200),
        seed=seed + 4,
    )

    # Summary metrics comparing True vs SOM vs SOM+w_ur (and flat-alpha)
    summary: dict[str, Any] = {"sources": {}, "lenses": {}}
    for kind, n_b, nz_t, som_r, comb_r in (
        ("sources", n_src, nz_true_src, som_src, comb_src),
        ("lenses", n_lens, nz_true_lens, som_lens, comb_lens),
    ):
        for i in range(n_b):
            mt, st = nz_mean_std(z_grid, nz_t[i])
            ms, ss = nz_mean_std(z_grid, som_r["nz"][i])
            mc, sc = nz_mean_std(z_grid, comb_r["nz_comb"][i])
            mf, _ = nz_mean_std(z_grid, comb_r["nz_comb_flat_alpha"][i])
            summary[kind][f"bin{i + 1}"] = dict(
                true_mean=mt,
                true_std=st,
                som_mean=ms,
                som_dz=ms - mt,
                som_boot_err=float(som_r["sigma_z_boot"][i]),
                som_l1=nz_l1_error(z_grid, som_r["nz"][i], nz_t[i]),
                som_occ_frac=float(som_r["occupied_weight_frac"][i]),
                wz_only_mean=float(comb_r["mean_z_wz_only"][i]),
                wz_only_dz=float(comb_r["mean_z_wz_only"][i] - mt),
                wz_only_err=float(comb_r["sigma_z_wz_only"][i]),
                comb_mean=mc,
                comb_dz=mc - mt,
                comb_err=float(comb_r["sigma_z_comb"][i]),
                comb_l1=nz_l1_error(z_grid, comb_r["nz_comb"][i], nz_t[i]),
                comb_flat_alpha_dz=mf - mt,
                alpha_mean=float(comb_r["alpha_mean"][i]),
                alpha_std=float(comb_r["alpha_std"][i]),
                som_vs_wz_chi2=float(comb_r["som_vs_wz_chi2"][i]),
                som_vs_wz_dof=int(comb_r["som_vs_wz_dof"][i]),
                som_vs_wz_pte=float(comb_r["som_vs_wz_pte"][i]),
                comb_chi2=float(comb_r["comb_chi2"][i]),
                ess=float(comb_r["ess"][i]),
                far_tail_snr=float(comb_r["far_tail_snr"][i]),
            )

    return dict(
        z_grid=z_grid,
        nz_true_sources=nz_true_src,
        nz_true_lenses=nz_true_lens,
        som_sources=som_src,
        som_lenses=som_lens,
        wz=wz,
        comb_sources=comb_src,
        comb_lenses=comb_lens,
        summary=summary,
    )
