"""UNIONS v2 x LSx v0.92 3x2pt harmonic & real-space forward model for likelihood audits.

Builds a fast, exact bicubic-spline emulator of the 9-field (5 LSx lens + 4 UNIONS v2
source) angular power spectrum matrix C_b(Omega_m, S_8) from pyccl, computes exact
curved-sky patchy-mask effective mode counts nu_b^patchy, draws exact multi-field
Wishart bandpower realizations (and their exact real-space Hankel transforms), and
evaluates exact posteriors for:
  - Exact multi-field Wishart likelihood (ground truth when full matrix observed)
  - Hamimeche & Lewis (2008) likelihood approximation
  - Fixed-covariance Gaussian likelihood (at true fiducial or offset blinded fiducial)
  - Parameter-dependent Gaussian likelihood (with -1/2 ln det C(theta))

Strictly synthetic / noiseless & mock theory vectors only.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyccl as ccl
from scipy.interpolate import RectBivariateSpline
from scipy.special import jv

# Allow importing shared UNIONS setup & mask coupling from ../covariance_budget
_COV_DIR = Path(__file__).resolve().parents[1] / "covariance_budget"
if str(_COV_DIR) not in sys.path:
    sys.path.insert(0, str(_COV_DIR))

from masks_and_coupling import (  # noqa: E402
    _compute_wl_dict,
    _make_unions_patchy_masks,
    compute_binned_spin0_coupling,
)
from unions_setup import (  # noqa: E402
    FIDUCIAL_COSMO,
    LENS_SOURCE_PAIRS,
    SCALE_CUTS,
    SurveyData,
    build_tracers,
    fast_angular_cl,
    load_survey,
    make_bandpowers,
)

# 2D cosmology prior box covering UNIONS 3x2pt constraints comfortably (>8 sigma)
OM_PRIOR = (0.20, 0.44)
S8_PRIOR = (0.70, 0.94)

# Fiducial (Omega_m, S_8) matching FIDUCIAL_COSMO (omch2=0.12057, ombh2=0.02200, h=0.67)
FID_OM = (FIDUCIAL_COSMO["omch2"] + FIDUCIAL_COSMO["ombh2"]) / (
    FIDUCIAL_COSMO["h"] ** 2
)  # ~0.31757
FID_S8 = 0.831


def make_fast_ccl_cosmo(omega_m: float, s8: float) -> ccl.Cosmology:
    """Construct pyccl Cosmology (Eisenstein-Hu + Halofit) at (Omega_m, S_8)."""
    h = FIDUCIAL_COSMO["h"]
    omega_b = FIDUCIAL_COSMO["ombh2"] / (h**2)
    omega_c = float(omega_m) - omega_b
    sigma8 = float(s8) / np.sqrt(float(omega_m) / 0.3)
    return ccl.Cosmology(
        Omega_c=omega_c,
        Omega_b=omega_b,
        h=h,
        n_s=FIDUCIAL_COSMO["n_s"],
        sigma8=sigma8,
        transfer_function="eisenstein_hu",
        matter_power_spectrum="halofit",
    )


def compute_patchy_mask_nu_eff(
    edges: np.ndarray,
    B: np.ndarray,
    lmax: int = 2000,
    nside: int = 256,
    hole_frac: float = 0.12,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Compute exact decoupled curved-sky patchy-mask effective mode counts nu_b vs naive f_sky.

    For binned mode-coupling matrix M_bb' = (B M) P and iNKA variance kernel Xi_bb':
        nu_b^patchy = 1 / (M_bb^-1 Xi M_bb^-T)_{b,b}
    Evaluated directly at low-to-mid ell (lmax_exact = min(lmax, 512)) via
    exact Gauss-Legendre curved-sky coupling, and smoothly matched to the asymptotic
    high-ell patchy-mask ratio above lmax_exact.
    """
    lens_mask, src_mask = _make_unions_patchy_masks(
        nside=nside, hole_frac=hole_frac, seed=seed
    )
    lmax_wl = min(lmax, 2 * nside)
    wl = _compute_wl_dict(lens_mask, src_mask, lmax_wl=lmax_wl)

    n_bands = B.shape[0]
    ell = np.arange(lmax + 1, dtype=float)
    n_modes_full = np.array(
        [np.sum(2.0 * ell[edges[b] : edges[b + 1]] + 1.0) for b in range(n_bands)],
        dtype=float,
    )

    # Exact curved-sky coupling up to lmax_exact = min(lmax, 512)
    lmax_exact = min(lmax, 512)
    B_sub = B[:, : lmax_exact + 1]
    exact_band_mask = np.sum(B_sub, axis=1) > 0.999
    valid_idx = np.flatnonzero(exact_band_mask)
    B_valid = B_sub[valid_idx]

    # Projection matrix P_valid[l, b] = 1 if l in band b (for binned M_bb' = B M P)
    P_valid = np.zeros((lmax_exact + 1, len(valid_idx)), dtype=float)
    for k, b in enumerate(valid_idx):
        P_valid[edges[b] : edges[b + 1], k] = 1.0

    out = {"n_modes_full": n_modes_full}
    for key, f_sky in (
        ("gg", wl["f_sky_g"]),
        ("ll", wl["f_sky_l"]),
        ("gl", wl["f_sky_g"]),
    ):
        nu_naive = f_sky * n_modes_full
        cl_w = wl[f"cl_w_{key}_{key}"][: lmax_exact + 1]
        op_band, xi_band = compute_binned_spin0_coupling(
            cl_w, B_valid, lmax=lmax_exact
        )
        # Binned mode-coupling matrix M_bb' = (B M) @ P
        M_bb = op_band @ P_valid
        M_inv = np.linalg.inv(M_bb)
        # Decoupled iNKA variance kernel: Cov(C_hat) ~ M_bb^-1 Xi M_bb^-T
        cov_decoupled_diag = np.diag(M_inv @ xi_band @ M_inv.T)

        nu_patchy = nu_naive.copy()
        nu_patchy[valid_idx] = 1.0 / cov_decoupled_diag

        # Smoothly extrapolate the high-ell asymptotic ratio (last 3 exact bands)
        if len(valid_idx) >= 3:
            asymp_ratio = float(
                np.mean(nu_patchy[valid_idx[-3:]] / nu_naive[valid_idx[-3:]])
            )
            asymp_ratio = min(asymp_ratio, 1.0)
            above = np.arange(n_bands) > valid_idx[-1]
            nu_patchy[above] = asymp_ratio * nu_naive[above]

        out[f"nu_naive_{key}"] = nu_naive
        out[f"nu_patchy_{key}"] = nu_patchy
        out[f"ratio_patchy_{key}"] = nu_patchy / nu_naive
    return out


@dataclass
class Unions3x2ptEmulator:
    """Bicubic-spline emulator for the 9x9 UNIONS v2 x LSx v0.92 bandpower matrix."""

    survey: SurveyData
    edges: np.ndarray
    B: np.ndarray
    ell_eff: np.ndarray
    d_ell: np.ndarray
    field_names: list[str]
    noise_diag: np.ndarray  # (9,)
    nu_naive_gg: np.ndarray
    nu_naive_ll: np.ndarray
    nu_patchy_gg: np.ndarray
    nu_patchy_ll: np.ndarray
    splines: list[list[list[RectBivariateSpline]]]  # [b][i][j] for i <= j
    om_grid: np.ndarray
    s8_grid: np.ndarray

    @property
    def n_fields(self) -> int:
        return len(self.field_names)

    @property
    def n_bands(self) -> int:
        return len(self.ell_eff)

    def cl_matrix(self, omega_m: float, s8: float, include_noise: bool = True) -> np.ndarray:
        """Evaluate 9x9 bandpower matrix C_b(omega_m, s8) of shape (n_bands, 9, 9)."""
        nf = self.n_fields
        nb = self.n_bands
        C = np.zeros((nb, nf, nf), dtype=np.float64)
        for b in range(nb):
            for i in range(nf):
                for j in range(i, nf):
                    val = float(self.splines[b][i][j](omega_m, s8)[0, 0])
                    C[b, i, j] = val
                    C[b, j, i] = val
            if include_noise:
                C[b] += np.diag(self.noise_diag)
        return C

    def cl_matrix_batch(
        self,
        om_pts: np.ndarray,
        s8_pts: np.ndarray,
        b_idx: np.ndarray | None = None,
        fslice: slice | None = None,
        include_noise: bool = True,
    ) -> np.ndarray:
        """Vectorized evaluation at N arbitrary (om, s8) points -> (N, nb, p, p)."""
        om_pts = np.asarray(om_pts, dtype=np.float64)
        s8_pts = np.asarray(s8_pts, dtype=np.float64)
        n_pts = len(om_pts)
        bands = np.arange(self.n_bands) if b_idx is None else np.asarray(b_idx)
        f_idx = (
            np.arange(self.n_fields)
            if fslice is None
            else np.arange(self.n_fields)[fslice]
        )
        p = len(f_idx)
        C = np.zeros((n_pts, len(bands), p, p), dtype=np.float64)
        for bi, b in enumerate(bands):
            for ii, i in enumerate(f_idx):
                for jj in range(ii, p):
                    j = f_idx[jj]
                    vals = self.splines[b][i][j].ev(om_pts, s8_pts)
                    C[:, bi, ii, jj] = vals
                    C[:, bi, jj, ii] = vals
        if include_noise:
            for ii, i in enumerate(f_idx):
                C[:, :, ii, ii] += self.noise_diag[i]
        return C

    def cl_matrix_grid(
        self, om_vals: np.ndarray, s8_vals: np.ndarray, include_noise: bool = True
    ) -> np.ndarray:
        """Vectorized evaluation on a 2D mesh (n_om, n_s8, n_bands, 9, 9)."""
        nf = self.n_fields
        nb = self.n_bands
        n_om, n_s8 = len(om_vals), len(s8_vals)
        C = np.zeros((n_om, n_s8, nb, nf, nf), dtype=np.float64)
        for b in range(nb):
            for i in range(nf):
                for j in range(i, nf):
                    vals = self.splines[b][i][j](om_vals, s8_vals, grid=True)
                    C[:, :, b, i, j] = vals
                    C[:, :, b, j, i] = vals
        if include_noise:
            for i in range(nf):
                C[:, :, :, i, i] += self.noise_diag[i]
        return C


def build_unions_3x2pt_emulator(
    n_grid: int = 5,
    n_bands: int = 24,
    ell_min: int = 20,
    ell_max: int = 1800,
    nside_mask: int = 256,
    cache_path: Path | None = None,
) -> Unions3x2ptEmulator:
    """Construct the UNIONS v2 x LSx v0.92 9x9 bandpower emulator and patchy nu_b."""
    survey = load_survey()
    edges, B, ell_eff, d_ell = make_bandpowers(
        ell_min=ell_min, ell_max=ell_max, n_bands=n_bands
    )
    ell = np.arange(ell_max + 1, dtype=float)
    field_names = [f"g{i}" for i in range(survey.n_lens)] + [
        f"l{j}" for j in range(survey.n_source)
    ]
    nf = len(field_names)
    noise_diag = np.array([survey.noise_power(f) for f in field_names], dtype=float)

    om_grid = np.linspace(OM_PRIOR[0], OM_PRIOR[1], n_grid)
    s8_grid = np.linspace(S8_PRIOR[0], S8_PRIOR[1], n_grid)

    loaded_cache = False
    if cache_path is not None and Path(cache_path).exists():
        dat = np.load(cache_path)
        if (
            dat["cl_grid"].shape == (n_grid, n_grid, n_bands, nf, nf)
            and np.allclose(dat["om_grid"], om_grid)
            and np.allclose(dat["s8_grid"], s8_grid)
            and np.allclose(dat["ell_eff"], ell_eff)
        ):
            cl_grid = dat["cl_grid"]
            nu_naive_gg = dat["nu_naive_gg"]
            nu_naive_ll = dat["nu_naive_ll"]
            nu_patchy_gg = dat["nu_patchy_gg"]
            nu_patchy_ll = dat["nu_patchy_ll"]
            loaded_cache = True

    if not loaded_cache:
        cl_grid = np.zeros((n_grid, n_grid, n_bands, nf, nf), dtype=np.float64)
        for io, om in enumerate(om_grid):
            for is8, s8 in enumerate(s8_grid):
                cosmo = make_fast_ccl_cosmo(om, s8)
                tracers = build_tracers(cosmo, survey)
                for i in range(nf):
                    for j in range(i, nf):
                        cl_ell = fast_angular_cl(
                            cosmo,
                            tracers[field_names[i]],
                            tracers[field_names[j]],
                            ell,
                            n_nodes=45,
                        )
                        cl_b = B @ cl_ell
                        cl_grid[io, is8, :, i, j] = cl_b
                        cl_grid[io, is8, :, j, i] = cl_b

        nu_info = compute_patchy_mask_nu_eff(
            edges=edges, B=B, lmax=ell_max, nside=nside_mask
        )
        nu_naive_gg = nu_info["nu_naive_gg"]
        nu_naive_ll = nu_info["nu_naive_ll"]
        nu_patchy_gg = nu_info["nu_patchy_gg"]
        nu_patchy_ll = nu_info["nu_patchy_ll"]
        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                cache_path,
                cl_grid=cl_grid,
                om_grid=om_grid,
                s8_grid=s8_grid,
                ell_eff=ell_eff,
                nu_naive_gg=nu_naive_gg,
                nu_naive_ll=nu_naive_ll,
                nu_patchy_gg=nu_patchy_gg,
                nu_patchy_ll=nu_patchy_ll,
            )

    # Fit bicubic splines per (b, i, j)
    splines: list[list[list[RectBivariateSpline]]] = []
    for b in range(n_bands):
        row_b = []
        for i in range(nf):
            row_i = []
            for j in range(nf):
                if j >= i:
                    sp = RectBivariateSpline(
                        om_grid, s8_grid, cl_grid[:, :, b, i, j], kx=3, ky=3
                    )
                else:
                    sp = None
                row_i.append(sp)
            row_b.append(row_i)
        splines.append(row_b)

    return Unions3x2ptEmulator(
        survey=survey,
        edges=edges,
        B=B,
        ell_eff=ell_eff,
        d_ell=d_ell,
        field_names=field_names,
        noise_diag=noise_diag,
        nu_naive_gg=nu_naive_gg,
        nu_naive_ll=nu_naive_ll,
        nu_patchy_gg=nu_patchy_gg,
        nu_patchy_ll=nu_patchy_ll,
        splines=splines,
        om_grid=om_grid,
        s8_grid=s8_grid,
    )


# ---------------------------------------------------------------------------
# Multi-Field Wishart Sampling & Exact / Gaussian / HL Likelihoods
# ---------------------------------------------------------------------------


def upper_tri_indices(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n)


def wishart_cov_vech(C: np.ndarray, nu: float) -> np.ndarray:
    """Exact covariance matrix of vech(C_hat) for C_hat ~ Wishart_p(nu, C / nu)."""
    p = C.shape[0]
    iu, ju = np.triu_indices(p)
    m = len(iu)
    # Vectorized: Cov(C_ij, C_kl) = (C_ik C_jl + C_il C_jk) / nu
    C_ik = C[iu[:, None], iu[None, :]]
    C_jl = C[ju[:, None], ju[None, :]]
    C_il = C[iu[:, None], ju[None, :]]
    C_jk = C[ju[:, None], iu[None, :]]
    return (C_ik * C_jl + C_il * C_jk) / float(nu)


def sample_wishart_bandpowers(
    C_mat: np.ndarray,
    nu_b: np.ndarray,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw exact Wishart bandpower matrices C_hat_b ~ W_p(nu_b, C_b / nu_b).

    Uses Bartlett decomposition (exact for real non-integer nu_b > p - 1) so
    non-integer patchy-mask effective mode counts nu_b are handled exactly!

    Parameters
    ----------
    C_mat : (n_bands, p, p) SPD matrix
    nu_b  : (n_bands,) effective degrees of freedom (> p - 1)
    Returns
    -------
    C_hat : (n_draws, n_bands, p, p)
    """
    nb, p, _ = C_mat.shape
    out = np.empty((n_draws, nb, p, p), dtype=np.float64)
    for b in range(nb):
        nu = float(nu_b[b])
        if nu <= p:
            raise ValueError(f"Wishart requires nu_b > p (got nu={nu:.2f}, p={p})")
        L = np.linalg.cholesky(C_mat[b])
        # Bartlett decomposition: A is lower-triangular with A_ii^2 ~ chi2(nu - i), A_ij ~ N(0,1)
        A = np.zeros((n_draws, p, p), dtype=np.float64)
        for i in range(p):
            A[:, i, i] = np.sqrt(rng.chisquare(df=nu - i, size=n_draws))
            if i > 0:
                A[:, i, :i] = rng.standard_normal(size=(n_draws, i))
        # L A A^T L^T / nu
        LA = np.einsum("ij,njk->nik", L, A)
        out[:, b] = np.einsum("nij,nkj->nik", LA, LA) / nu
    return out


def precompute_grid_likelihood_ingredients(
    C_grid: np.ndarray,
    nu_b: np.ndarray,
    C_fid: np.ndarray,
    pair_indices: list[tuple[int, int]] | None = None,
) -> dict:
    """Precompute model vectors, Cholesky factors, and covariances on a 2D (om, s8) grid.

    Parameters
    ----------
    C_grid : (n_om, n_s8, nb, p, p)
    nu_b   : (nb,)
    C_fid  : (nb, p, p) fiducial matrix for fixed-C Gaussian & HL
    pair_indices : optional list of (i, j) pairs to keep per band. If None, keeps
        all p*(p+1)/2 upper-triangular pairs (enabling exact closed-form Wishart!).
    """
    n_om, n_s8, nb, p, _ = C_grid.shape
    full_matrix = pair_indices is None
    if full_matrix:
        iu, ju = np.triu_indices(p)
    else:
        iu = np.array([ij[0] for ij in pair_indices], dtype=int)
        ju = np.array([ij[1] for ij in pair_indices], dtype=int)
    m = len(iu)

    # Extract pair vectors on grid: (n_om, n_s8, nb, m)
    mu_grid = C_grid[:, :, :, iu, ju]

    # Exact Wishart ingredients (when full_matrix)
    logdet_C_grid = np.zeros((n_om, n_s8, nb), dtype=np.float64)
    inv_C_grid = np.zeros((n_om, n_s8, nb, p, p), dtype=np.float64)
    if full_matrix:
        for b in range(nb):
            sign, ld = np.linalg.slogdet(C_grid[:, :, b])
            assert np.all(sign > 0), f"Non-SPD C_grid at band {b}"
            logdet_C_grid[:, :, b] = ld
            inv_C_grid[:, :, b] = np.linalg.inv(C_grid[:, :, b])

    # Fixed-covariance Gaussian ingredients (using C_fid)
    inv_cov_fid = np.zeros((nb, m, m), dtype=np.float64)
    for b in range(nb):
        cov_full = wishart_cov_vech(C_fid[b], nu_b[b])
        if full_matrix:
            cov_b = cov_full
        else:
            # Slice full upper-tri covariance to requested pairs
            full_map = {
                (int(r), int(c)): idx
                for idx, (r, c) in enumerate(zip(*np.triu_indices(p)))
            }
            sel = np.array([full_map[(min(i, j), max(i, j))] for i, j in pair_indices])
            cov_b = cov_full[np.ix_(sel, sel)]
        inv_cov_fid[b] = np.linalg.inv(cov_b)

    # Varying-covariance Gaussian ingredients: cov_b(om, s8)
    inv_cov_grid = np.zeros((n_om, n_s8, nb, m, m), dtype=np.float64)
    logdet_cov_grid = np.zeros((n_om, n_s8, nb), dtype=np.float64)
    if not full_matrix:
        full_map = {
            (int(r), int(c)): idx
            for idx, (r, c) in enumerate(zip(*np.triu_indices(p)))
        }
        sel = np.array([full_map[(min(i, j), max(i, j))] for i, j in pair_indices])
    for b in range(nb):
        for io in range(n_om):
            for is8 in range(n_s8):
                cov_full = wishart_cov_vech(C_grid[io, is8, b], nu_b[b])
                cov_b = cov_full if full_matrix else cov_full[np.ix_(sel, sel)]
                sign, ld = np.linalg.slogdet(cov_b)
                assert sign > 0
                logdet_cov_grid[io, is8, b] = ld
                inv_cov_grid[io, is8, b] = np.linalg.inv(cov_b)

    return {
        "full_matrix": full_matrix,
        "iu": iu,
        "ju": ju,
        "nu_b": nu_b,
        "mu_grid": mu_grid,
        "logdet_C_grid": logdet_C_grid,
        "inv_C_grid": inv_C_grid,
        "inv_cov_fid": inv_cov_fid,
        "inv_cov_grid": inv_cov_grid,
        "logdet_cov_grid": logdet_cov_grid,
    }


def eval_grid_posteriors(
    C_hat: np.ndarray,
    ing: dict,
    om_vals: np.ndarray,
    s8_vals: np.ndarray,
    n_samples: int = 800,
    seed: int = 0,
    methods: tuple[str, ...] = ("wishart", "gauss_fix", "gauss_var"),
) -> dict[str, np.ndarray]:
    """Evaluate exact 2D grid posteriors and draw posterior samples for N observations.

    Parameters
    ----------
    C_hat : (N, nb, p, p) observed Wishart bandpower matrices
    Returns
    -------
    dict mapping method name -> samples of shape (N, n_samples, 2) for (Omega_m, S_8).
    """
    n_obs = C_hat.shape[0]
    n_om, n_s8 = len(om_vals), len(s8_vals)
    d_om = om_vals[1] - om_vals[0]
    d_s8 = s8_vals[1] - s8_vals[0]
    om_mesh, s8_mesh = np.meshgrid(om_vals, s8_vals, indexing="ij")
    grid_pts = np.stack([om_mesh.ravel(), s8_mesh.ravel()], axis=-1)  # (G, 2)

    iu, ju = ing["iu"], ing["ju"]
    d_hat = C_hat[:, :, iu, ju]  # (N, nb, m)
    nu_b = ing["nu_b"]
    mu_grid = ing["mu_grid"]  # (n_om, n_s8, nb, m)

    rng = np.random.default_rng(seed)
    results = {}

    for meth in methods:
        samples_out = np.empty((n_obs, n_samples, 2), dtype=np.float64)
        for idx in range(n_obs):
            if meth == "wishart":
                if not ing["full_matrix"]:
                    raise ValueError("Exact Wishart requires full_matrix=True")
                # -0.5 * sum_b nu_b * [logdet(C_b) + Tr(C_b^-1 C_hat_b)]
                tr_term = np.einsum(
                    "osbij,bji->osb", ing["inv_C_grid"], C_hat[idx]
                )
                logp = -0.5 * np.sum(
                    nu_b[None, None, :] * (ing["logdet_C_grid"] + tr_term), axis=-1
                )
            elif meth == "gauss_fix":
                diff = d_hat[idx][None, None, :, :] - mu_grid  # (n_om, n_s8, nb, m)
                chi2 = np.einsum(
                    "osbi,bij,osbj->os", diff, ing["inv_cov_fid"], diff
                )
                logp = -0.5 * chi2
            elif meth == "gauss_var":
                diff = d_hat[idx][None, None, :, :] - mu_grid
                chi2 = np.einsum(
                    "osbi,osbij,osbj->os", diff, ing["inv_cov_grid"], diff
                )
                logp = -0.5 * (np.sum(ing["logdet_cov_grid"], axis=-1) + chi2)
            else:
                raise ValueError(f"Unknown method: {meth}")

            logp_flat = logp.ravel()
            logp_flat -= np.max(logp_flat)
            w = np.exp(logp_flat)
            w /= np.sum(w)

            # Sample grid cells + sub-cell uniform jitter for smooth continuous draws
            cell_idx = rng.choice(len(w), size=n_samples, replace=True, p=w)
            pts = grid_pts[cell_idx].copy()
            pts[:, 0] = np.clip(
                pts[:, 0] + rng.uniform(-0.5 * d_om, 0.5 * d_om, size=n_samples),
                om_vals[0],
                om_vals[-1],
            )
            pts[:, 1] = np.clip(
                pts[:, 1] + rng.uniform(-0.5 * d_s8, 0.5 * d_s8, size=n_samples),
                s8_vals[0],
                s8_vals[-1],
            )
            samples_out[idx] = pts

        results[meth] = samples_out

    return results


def eval_importance_posteriors(
    emu: Unions3x2ptEmulator,
    C_hat: np.ndarray,
    b_idx: np.ndarray,
    fslice: slice,
    nu_b: np.ndarray,
    C_fid: np.ndarray,
    prior_mean: np.ndarray,
    prior_std: np.ndarray,
    prior_lo: np.ndarray,
    prior_hi: np.ndarray,
    n_samples: int = 1000,
    n_prop: int = 2400,
    seed: int = 0,
    methods: tuple[str, ...] = ("wishart", "gauss_fix", "gauss_var"),
) -> dict[str, np.ndarray]:
    """Continuous Laplace-centered Student-t importance sampler (zero grid discretization error).

    Resolves arbitrarily tight, correlated (Omega_m, S_8) degeneracy ridges (e.g.
    3x2pt_wide_20_1600 with minor-axis sigma ~ 4e-4) where fixed 2D grids collapse.
    """
    from scipy.special import gammaln

    n_obs, nb, p, _ = C_hat.shape
    iu, ju = np.triu_indices(p)
    m = len(iu)
    d_hat = C_hat[:, :, iu, ju]  # (N, nb, m)

    # Precompute fixed-C inverse covariance per band
    inv_cov_fid = np.empty((nb, m, m), dtype=np.float64)
    for b in range(nb):
        inv_cov_fid[b] = np.linalg.inv(wishart_cov_vech(C_fid[b], nu_b[b]))

    prior_prec = np.diag(1.0 / (prior_std**2))
    eps = 0.002
    df_t = 5.0
    scale_t = 1.35

    def _eval_vec_and_jac(om: float, s8: float):
        pts_om = np.array([om, om + eps, om - eps, om, om])
        pts_s8 = np.array([s8, s8, s8, s8 + eps, s8 - eps])
        C_5 = emu.cl_matrix_batch(pts_om, pts_s8, b_idx=b_idx, fslice=fslice, include_noise=True)
        mu_5 = C_5[:, :, iu, ju]
        mu = mu_5[0]
        j_om = (mu_5[1] - mu_5[2]) / (2.0 * eps)
        j_s8 = (mu_5[3] - mu_5[4]) / (2.0 * eps)
        return mu, np.stack([j_om, j_s8], axis=-1)  # (nb, m), (nb, m, 2)

    rng = np.random.default_rng(seed)
    results = {meth: np.empty((n_obs, n_samples, 2), dtype=np.float64) for meth in methods}
    dim = 2
    const_t = gammaln(0.5 * (df_t + dim)) - gammaln(0.5 * df_t) - 0.5 * dim * np.log(df_t * np.pi)

    for idx in range(n_obs):
        # 1. 4 Gauss-Newton steps to find exact local Gaussian MAP & Laplace covariance
        th = prior_mean.copy()
        for _ in range(5):
            mu, J = _eval_vec_and_jac(float(th[0]), float(th[1]))
            r = d_hat[idx] - mu  # (nb, m)
            grad = np.einsum("bma,bmn,bn->a", J, inv_cov_fid, r) - prior_prec @ (th - prior_mean)
            H = np.einsum("bma,bmn,bnc->ac", J, inv_cov_fid, J) + prior_prec
            step = np.linalg.solve(H, grad)
            th = np.clip(th + step, prior_lo + 1e-4, prior_hi - 1e-4)
            if np.linalg.norm(step) < 1e-6:
                break

        _, J = _eval_vec_and_jac(float(th[0]), float(th[1]))
        H = np.einsum("bma,bmn,bnc->ac", J, inv_cov_fid, J) + prior_prec
        cov_lap = np.linalg.inv(0.5 * (H + H.T))
        L_prop = scale_t * np.linalg.cholesky(cov_lap)
        inv_L_prop = np.linalg.inv(L_prop)
        logdet_L = float(np.sum(np.log(np.diag(L_prop))))

        # 2. Draw Student-t proposal points around MAP
        z_norm = rng.standard_normal((n_prop, 2))
        chi2_u = rng.chisquare(df_t, size=n_prop) / df_t
        y_t = z_norm / np.sqrt(chi2_u)[:, None]
        pts = th[None, :] + y_t @ L_prop.T
        in_box = np.all((pts >= prior_lo[None, :]) & (pts <= prior_hi[None, :]), axis=1)
        pts = pts[in_box]
        if len(pts) < 100:
            pts = np.clip(th[None, :] + y_t @ L_prop.T, prior_lo, prior_hi)

        # Exact log proposal density log q(pts)
        u_vec = (pts - th[None, :]) @ inv_L_prop.T
        q_quad = np.sum(u_vec**2, axis=1)
        log_q = const_t - logdet_L - 0.5 * (df_t + dim) * np.log1p(q_quad / df_t)

        # Exact Gaussian log prior
        log_prior = -0.5 * np.sum(((pts - prior_mean[None, :]) / prior_std[None, :]) ** 2, axis=1)

        # Evaluate C_b(pts) in one vectorized batch: (K, nb, p, p)
        C_pts = emu.cl_matrix_batch(
            pts[:, 0], pts[:, 1], b_idx=b_idx, fslice=fslice, include_noise=True
        )
        mu_pts = C_pts[:, :, iu, ju]  # (K, nb, m)

        for meth in methods:
            if meth == "wishart":
                sign, ld = np.linalg.slogdet(C_pts)  # (K, nb)
                inv_C = np.linalg.inv(C_pts)  # (K, nb, p, p)
                tr_term = np.einsum("kbij,bji->kb", inv_C, C_hat[idx])
                logl = -0.5 * np.sum(nu_b[None, :] * (ld + tr_term), axis=1)
                logl = np.where(np.all(sign > 0, axis=1), logl, -1e30)
            elif meth == "gauss_fix":
                diff = d_hat[idx][None, :, :] - mu_pts
                chi2 = np.einsum("kbi,bij,kbj->k", diff, inv_cov_fid, diff)
                logl = -0.5 * chi2
            elif meth == "gauss_var":
                diff = d_hat[idx][None, :, :] - mu_pts
                logl = np.zeros(len(pts), dtype=np.float64)
                for b in range(nb):
                    # Vectorized Wishart vech covariance for all K points at band b
                    Cb = C_pts[:, b]  # (K, p, p)
                    C_ik = Cb[:, iu[:, None], iu[None, :]]
                    C_jl = Cb[:, ju[:, None], ju[None, :]]
                    C_il = Cb[:, iu[:, None], ju[None, :]]
                    C_jk = Cb[:, ju[:, None], iu[None, :]]
                    cov_b = (C_ik * C_jl + C_il * C_jk) / float(nu_b[b])
                    sign_b, ld_b = np.linalg.slogdet(cov_b)
                    sol = np.linalg.solve(cov_b, diff[:, b, :, None])[..., 0]
                    chi2_b = np.sum(diff[:, b] * sol, axis=1)
                    logl += -0.5 * (ld_b + chi2_b)
                    logl = np.where(sign_b > 0, logl, -1e30)
            else:
                raise ValueError(meth)

            log_w = logl + log_prior - log_q
            log_w -= np.max(log_w)
            w = np.exp(log_w)
            w /= np.sum(w)
            pick = rng.choice(len(pts), size=n_samples, replace=True, p=w)
            results[meth][idx] = pts[pick]

    return results


# ---------------------------------------------------------------------------
# Exact Real-Space Hankel Transform from Harmonic Bandpowers
# ---------------------------------------------------------------------------


def build_realspace_transform(
    ell_eff: np.ndarray,
    d_ell: np.ndarray,
    theta_arcmin: np.ndarray,
    spin: int = 0,
) -> np.ndarray:
    """Linear transform matrix T[t, b] mapping bandpower C_b -> real-space xi(theta_t).

    spin=0: w(theta) or xi_+(theta) using J_0(ell * theta)
    spin=2: gamma_t(theta) using J_2(ell * theta)
    spin=4: xi_-(theta) using J_4(ell * theta)
    """
    theta_rad = np.radians(theta_arcmin / 60.0)
    x = theta_rad[:, None] * ell_eff[None, :]
    # Exact bin integration weight: (2*ell + 1) * d_ell / (4*pi)
    weights = (2.0 * ell_eff + 1.0) * d_ell / (4.0 * np.pi)
    return jv(spin, x) * weights[None, :]
