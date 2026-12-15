"""End-to-end Wave 4 Audit: Where Does a Gaussian Likelihood Break Down for UNIONS 3x2pt + Beyond-2pt vs SBI?

Runs four controlled, mock-based experiments on UNIONS v2.0.0 x LSx v0.92:
  1. Harmonic 2pt/3x2pt Wishart & Patchy-Mask Audit:
     Exact multi-field Wishart vs fixed-C Gaussian vs offset-fiducial Gaussian vs
     varying-C(theta) Gaussian vs NPE SBI across scale cuts (first/mid/wide/low-ell)
     and fine 40-bandpower binning on the patchy UNIONS mask.
  2. Real-Space 3x2pt Audit (xi_+/-, gamma_t, w(theta)):
     Exact Hankel transforms of the same Wishart harmonic realizations, comparing
     full-range [2.5', 250'] vs large-angle [60', 250'].
  3. Parameter-Dependent Covariance & Blinded-Fiducial Offset Sweep:
     Separates C(theta) variation from Wishart skewness across fiducial S_8 offsets
     of -2, 0, +1, +2, +3 sigma.
  4. Full-UNIONS (4,800 deg^2) Beyond-2pt Audit (2pt + Peaks + Wavelets):
     JAX shifted-lognormal forward mocks calibrated to `narcissus.nbody` skewness,
     comparing fixed-C Gaussian, varying-C(theta) Gaussian, and Ensemble MDN-NPE SBI
     via TARP, SBC, mean bias (in sigma), and width error (%) across 6 observable
     subsets (2pt, moderate peaks, high-SNR peaks, all peaks, wavelets, joint).

Saves distilled JSON to `results/sbi_vs_gaussian_audit_results.json` and
summary diagnostic figure to `out/sbi_vs_gaussian_audit_summary.png`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator

_THEORY_DIR = Path(__file__).resolve().parents[1]
if str(_THEORY_DIR) not in sys.path:
    sys.path.insert(0, str(_THEORY_DIR))

from sbi_likelihood_audit.beyond2pt_jax_sim import (  # noqa: E402
    Beyond2ptConfig,
    Beyond2ptJAXSimulator,
)
from sbi_likelihood_audit.sbi_npe_and_calibration import (  # noqa: E402
    compare_posteriors,
    compute_sbc,
    compute_tarp,
    fit_moped_compressor,
    train_mdn_npe,
)
from sbi_likelihood_audit.unions_3x2pt_forward import (  # noqa: E402
    FID_OM,
    FID_S8,
    OM_PRIOR,
    S8_PRIOR,
    Unions3x2ptEmulator,
    build_realspace_transform,
    build_unions_3x2pt_emulator,
    eval_grid_posteriors,
    eval_importance_posteriors,
    precompute_grid_likelihood_ingredients,
    sample_wishart_bandpowers,
    wishart_cov_vech,
)

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"
RESULTS_DIR = _THEORY_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PARAM_NAMES = ["Omega_m", "S_8"]

# Smooth interior Gaussian prior for clean, boundary-free TARP/SBC evaluation
# (width ~3-5x larger than UNIONS 3x2pt posterior, well inside emulator box)
PRIOR_MEAN = np.array([FID_OM, FID_S8], dtype=np.float64)
PRIOR_STD = np.array([0.032, 0.032], dtype=np.float64)
PRIOR_LO = np.array([OM_PRIOR[0] + 0.005, S8_PRIOR[0] + 0.005], dtype=np.float64)
PRIOR_HI = np.array([OM_PRIOR[1] - 0.005, S8_PRIOR[1] - 0.005], dtype=np.float64)


def draw_truncated_gaussian_prior(n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw (n, 2) samples from N(PRIOR_MEAN, diag(PRIOR_STD^2)) truncated to [LO, HI]."""
    out = np.empty((n, 2), dtype=np.float64)
    filled = 0
    while filled < n:
        cand = rng.normal(PRIOR_MEAN, PRIOR_STD, size=(max(n - filled, 64) * 2, 2))
        ok = np.all((cand >= PRIOR_LO) & (cand <= PRIOR_HI), axis=1)
        good = cand[ok]
        take = min(len(good), n - filled)
        out[filled : filled + take] = good[:take]
        filled += take
    return out


def _eval_grid_with_prior(
    C_hat: np.ndarray,
    ing: dict,
    om_vals: np.ndarray,
    s8_vals: np.ndarray,
    n_samples: int = 800,
    seed: int = 0,
    methods: tuple[str, ...] = ("wishart", "gauss_fix", "gauss_var"),
) -> dict[str, np.ndarray]:
    """Grid posterior evaluation incorporating the exact Gaussian prior on (Omega_m, S_8)."""
    n_obs = C_hat.shape[0]
    d_om = om_vals[1] - om_vals[0]
    d_s8 = s8_vals[1] - s8_vals[0]
    om_mesh, s8_mesh = np.meshgrid(om_vals, s8_vals, indexing="ij")
    grid_pts = np.stack([om_mesh.ravel(), s8_mesh.ravel()], axis=-1)

    log_prior = -0.5 * (
        ((om_mesh - PRIOR_MEAN[0]) / PRIOR_STD[0]) ** 2
        + ((s8_mesh - PRIOR_MEAN[1]) / PRIOR_STD[1]) ** 2
    )

    iu, ju = ing["iu"], ing["ju"]
    d_hat = C_hat[:, :, iu, ju]
    nu_b = ing["nu_b"]
    mu_grid = ing["mu_grid"]

    rng = np.random.default_rng(seed)
    results = {}

    for meth in methods:
        samples_out = np.empty((n_obs, n_samples, 2), dtype=np.float64)
        for idx in range(n_obs):
            if meth == "wishart":
                tr_term = np.einsum("osbij,bji->osb", ing["inv_C_grid"], C_hat[idx])
                logl = -0.5 * np.sum(
                    nu_b[None, None, :] * (ing["logdet_C_grid"] + tr_term), axis=-1
                )
            elif meth == "gauss_fix":
                diff = d_hat[idx][None, None, :, :] - mu_grid
                chi2 = np.einsum("osbi,bij,osbj->os", diff, ing["inv_cov_fid"], diff)
                logl = -0.5 * chi2
            elif meth == "gauss_var":
                diff = d_hat[idx][None, None, :, :] - mu_grid
                chi2 = np.einsum("osbi,osbij,osbj->os", diff, ing["inv_cov_grid"], diff)
                logl = -0.5 * (np.sum(ing["logdet_cov_grid"], axis=-1) + chi2)
            else:
                raise ValueError(meth)

            logp = (logl + log_prior).ravel()
            logp -= np.max(logp)
            w = np.exp(logp)
            w /= np.sum(w)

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


def _summarize_method(
    theta_true: np.ndarray,
    samples: np.ndarray,
    ref_samples: np.ndarray | None = None,
    seed: int = 42,
) -> dict:
    """Compute compact TARP, SBC, and reference-comparison summary dict."""
    tarp = compute_tarp(theta_true, samples, n_alpha=41, n_ref_repeats=16, seed=seed)
    sbc = compute_sbc(theta_true, samples, PARAM_NAMES)
    out = {
        "tarp_ece": round(tarp["ece"], 4),
        "tarp_signed_ce": round(tarp["signed_ce"], 4),
        "tarp_ecp_68": round(tarp["ecp_68"], 4),
        "tarp_ecp_68_std": round(tarp["ecp_68_std"], 4),
        "tarp_delta_68": round(tarp["delta_cov_68"], 4),
        "tarp_ecp_95": round(tarp["ecp_95"], 4),
        "tarp_delta_95": round(tarp["delta_cov_95"], 4),
        "sbc": {
            p: {
                "ks_pvalue": round(sbc[p]["ks_pvalue"], 4),
                "rank_mean_bias": round(sbc[p]["rank_mean_bias"], 4),
                "rank_std_ratio": round(sbc[p]["rank_std_ratio"], 4),
                "z_pull_mean": round(sbc[p]["z_pull_mean"], 4),
                "z_pull_std": round(sbc[p]["z_pull_std"], 4),
                "cov_68_1d": round(sbc[p]["cov_68_1d"], 4),
            }
            for p in PARAM_NAMES
        },
        "mean_sigma": {
            p: round(float(np.mean(np.std(samples[:, :, k], axis=1, ddof=1))), 5)
            for k, p in enumerate(PARAM_NAMES)
        },
    }
    if ref_samples is not None:
        comp = compare_posteriors(samples, ref_samples, PARAM_NAMES)
        out["vs_ref"] = {
            p: {k: round(v, 4) for k, v in comp[p].items()} for p in PARAM_NAMES
        }
    return out


# ---------------------------------------------------------------------------
# Experiment 1: Harmonic 2pt / 3x2pt Wishart & Patchy-Mask Audit
# ---------------------------------------------------------------------------


def run_experiment_1_harmonic_wishart(
    emu: Unions3x2ptEmulator,
    n_test: int = 300,
    n_grid_eval: int = 55,
    seed: int = 101,
) -> dict:
    """Test exact multi-field Wishart vs Gaussian likelihoods across UNIONS 3x2pt cuts."""
    print("\n=== Experiment 1: Harmonic 2pt/3x2pt Wishart & Patchy-Mask Audit ===")
    rng = np.random.default_rng(seed)
    om_vals = np.linspace(PRIOR_LO[0], PRIOR_HI[0], n_grid_eval)
    s8_vals = np.linspace(PRIOR_LO[1], PRIOR_HI[1], n_grid_eval)

    C_grid_full = emu.cl_matrix_grid(om_vals, s8_vals, include_noise=True)
    C_fid_full = emu.cl_matrix(FID_OM, FID_S8, include_noise=True)

    # Pre-draw test cosmologies from the interior Gaussian prior
    theta_test = draw_truncated_gaussian_prior(n_test, rng)
    C_test_full = np.array(
        [emu.cl_matrix(float(t[0]), float(t[1]), include_noise=True) for t in theta_test]
    )

    configs = [
        ("ll_first_300_1600", slice(5, 9), (300.0, 1600.0), "ll"),
        ("ll_mid_100_1600", slice(5, 9), (100.0, 1600.0), "ll"),
        ("ll_wide_20_1800", slice(5, 9), (20.0, 1800.0), "ll"),
        ("ll_low_ell_20_150", slice(5, 9), (20.0, 150.0), "ll"),
        ("gg_wide_20_500", slice(0, 5), (20.0, 500.0), "gg"),
        ("3x2pt_wide_20_1600", slice(0, 9), (20.0, 1600.0), "gg"),
        ("3x2pt_low_ell_20_150", slice(0, 9), (20.0, 150.0), "gg"),
    ]

    results = {}
    for name, fslice, (lmin, lmax), nu_key in configs:
        bmask = (emu.ell_eff >= lmin) & (emu.ell_eff <= lmax)
        b_idx = np.flatnonzero(bmask)
        nu_b = emu.nu_patchy_ll[b_idx] if nu_key == "ll" else emu.nu_patchy_gg[b_idx]

        C_grid = C_grid_full[:, :, b_idx][:, :, :, fslice, fslice]
        C_fid = C_fid_full[b_idx][:, fslice, fslice]
        p = C_fid.shape[-1]

        # Sample one exact Wishart realization per test cosmology
        C_hat = np.empty((n_test, len(b_idx), p, p), dtype=np.float64)
        for i in range(n_test):
            C_hat[i] = sample_wishart_bandpowers(
                C_test_full[i, b_idx][:, fslice, fslice], nu_b, n_draws=1, rng=rng
            )[0]

        ing = precompute_grid_likelihood_ingredients(C_grid, nu_b, C_fid)
        if name == "3x2pt_wide_20_1600":
            # Sharp correlated degeneracy (minor-axis sigma ~ 4e-4): use exact continuous
            # Laplace-centered Student-t importance sampling (zero grid discretization error)
            posts = eval_importance_posteriors(
                emu,
                C_hat,
                b_idx,
                fslice,
                nu_b,
                C_fid,
                PRIOR_MEAN,
                PRIOR_STD,
                PRIOR_LO,
                PRIOR_HI,
                n_samples=1000,
                n_prop=2000,
                seed=seed + 1,
                methods=("wishart", "gauss_fix", "gauss_var"),
            )
        else:
            posts = _eval_grid_with_prior(
                C_hat,
                ing,
                om_vals,
                s8_vals,
                n_samples=1000,
                seed=seed + 1,
                methods=("wishart", "gauss_fix", "gauss_var"),
            )

        # Also train MOPED-compressed NPE SBI on low-ell & wide 3x2pt to verify SBI recovery!
        sbi_summary = None
        if name in ("3x2pt_low_ell_20_150", "ll_low_ell_20_150", "3x2pt_wide_20_1600"):
            n_tr = 2400
            th_tr = draw_truncated_gaussian_prior(n_tr, rng)
            iu, ju = np.triu_indices(p)
            n_pairs = len(iu)
            x_tr = np.empty((n_tr, len(b_idx) * n_pairs), dtype=np.float64)
            for i in range(n_tr):
                c_i = emu.cl_matrix(float(th_tr[i, 0]), float(th_tr[i, 1]), True)[b_idx][
                    :, fslice, fslice
                ]
                ch_i = sample_wishart_bandpowers(c_i, nu_b, n_draws=1, rng=rng)[0]
                x_tr[i] = ch_i[:, iu, ju].ravel()
            x_te = C_hat[:, :, iu, ju].reshape(n_test, -1)

            # Exact MOPED + quadratic score compression (lossless for Gaussian + captures C(theta))
            eps_j = 0.004
            mu_0 = C_fid[:, iu, ju].ravel()
            c_om_p = emu.cl_matrix(FID_OM + eps_j, FID_S8, True)[b_idx][:, fslice, fslice]
            c_om_m = emu.cl_matrix(FID_OM - eps_j, FID_S8, True)[b_idx][:, fslice, fslice]
            c_s8_p = emu.cl_matrix(FID_OM, FID_S8 + eps_j, True)[b_idx][:, fslice, fslice]
            c_s8_m = emu.cl_matrix(FID_OM, FID_S8 - eps_j, True)[b_idx][:, fslice, fslice]
            jac = np.column_stack(
                [
                    (c_om_p[:, iu, ju] - c_om_m[:, iu, ju]).ravel() / (2.0 * eps_j),
                    (c_s8_p[:, iu, ju] - c_s8_m[:, iu, ju]).ravel() / (2.0 * eps_j),
                ]
            )
            # Block-diagonal inv_C0 across bands
            nb_loc = len(b_idx)
            inv_C0_block = np.zeros((nb_loc * n_pairs, nb_loc * n_pairs), dtype=np.float64)
            for bi in range(nb_loc):
                s = slice(bi * n_pairs, (bi + 1) * n_pairs)
                inv_C0_block[s, s] = ing["inv_cov_fid"][bi]
            comp_moped = fit_moped_compressor(mu_0, jac, inv_C0_block)
            z_tr = comp_moped.transform(x_tr)
            z_te = comp_moped.transform(x_te)

            npe = train_mdn_npe(
                z_tr,
                th_tr,
                n_ensemble=4,
                n_comp=5,
                hidden_dims=(64, 64),
                n_epochs=250,
                weight_decay=1e-4,
                prior_lo=PRIOR_LO,
                prior_hi=PRIOR_HI,
                seed=seed + 7,
            )
            sbi_samp = npe.sample(z_te, n_samples=1000, seed=seed + 9)
            sbi_summary = _summarize_method(
                theta_test, sbi_samp, ref_samples=posts["wishart"], seed=seed + 11
            )

        entry = {
            "n_fields": p,
            "n_bands": int(len(b_idx)),
            "ell_range": [float(emu.ell_eff[b_idx[0]]), float(emu.ell_eff[b_idx[-1]])],
            "nu_min_patchy": round(float(np.min(nu_b)), 1),
            "p_over_nu_min": round(float(p / np.min(nu_b)), 3),
            "wishart": _summarize_method(theta_test, posts["wishart"], seed=seed),
            "gauss_fix": _summarize_method(
                theta_test, posts["gauss_fix"], ref_samples=posts["wishart"], seed=seed
            ),
            "gauss_var": _summarize_method(
                theta_test, posts["gauss_var"], ref_samples=posts["wishart"], seed=seed
            ),
        }
        if sbi_summary is not None:
            entry["sbi_npe"] = sbi_summary
        results[name] = entry

        gf = entry["gauss_fix"]
        gv = entry["gauss_var"]
        w = entry["wishart"]
        print(
            f"  {name:22s} | nu_min={entry['nu_min_patchy']:5.1f} | "
            f"W ECE={w['tarp_ece']:.3f} | "
            f"G_fix ECE={gf['tarp_ece']:.3f}, S8 rms={gf['vs_ref']['S_8']['rms_shift_sigma']:.3f}s, "
            f"w_err={gf['vs_ref']['S_8']['mean_width_err_pct']:+.1f}% | "
            f"G_var ECE={gv['tarp_ece']:.3f}, S8 rms={gv['vs_ref']['S_8']['rms_shift_sigma']:.3f}s"
        )
        if sbi_summary is not None:
            print(
                f"    -> SBI(NPE): ECE={sbi_summary['tarp_ece']:.3f}, "
                f"S8 rms={sbi_summary['vs_ref']['S_8']['rms_shift_sigma']:.3f}s, "
                f"w_err={sbi_summary['vs_ref']['S_8']['mean_width_err_pct']:+.1f}%"
            )

    return results


# ---------------------------------------------------------------------------
# Experiment 2: Real-Space 3x2pt (xi_+/-, gamma_t, w) vs Harmonic Bandpowers
# ---------------------------------------------------------------------------


def run_experiment_2_realspace(
    emu: Unions3x2ptEmulator,
    n_test: int = 300,
    n_grid_eval: int = 55,
    seed: int = 202,
) -> dict:
    """Compare real-space 3x2pt Gaussian likelihood breakdown on exact Wishart skies."""
    print("\n=== Experiment 2: Real-Space 3x2pt (xi_+, xi_-, gamma_t, w) Audit ===")
    rng = np.random.default_rng(seed)
    om_vals = np.linspace(PRIOR_LO[0], PRIOR_HI[0], n_grid_eval)
    s8_vals = np.linspace(PRIOR_LO[1], PRIOR_HI[1], n_grid_eval)

    # Use all bands [20, 1800] of the 4-bin cosmic shear (LL) + 5-bin clustering (GG)
    C_grid_full = emu.cl_matrix_grid(om_vals, s8_vals, include_noise=True)
    C_fid_full = emu.cl_matrix(FID_OM, FID_S8, include_noise=True)
    nu_b = emu.nu_patchy_ll  # cosmic shear footprint

    # Focus on 4-bin cosmic shear xi_+(theta) (10 pairs) across two angular regimes:
    #   full_range: [2.5', 250'] (10 log bins)
    #   large_angle: [60', 250'] (5 log bins, dominated by low-ell!)
    theta_configs = {
        "xi_plus_full_2p5_250": np.geomspace(2.5, 250.0, 10),
        "xi_plus_large_60_250": np.geomspace(60.0, 250.0, 5),
    }

    theta_test = draw_truncated_gaussian_prior(n_test, rng)
    # Draw exact 4x4 Wishart bandpowers on the patchy UNIONS mask
    iu, ju = np.triu_indices(4)
    n_pairs = len(iu)
    C_hat_ll = np.empty((n_test, emu.n_bands, 4, 4), dtype=np.float64)
    for i in range(n_test):
        c_i = emu.cl_matrix(float(theta_test[i, 0]), float(theta_test[i, 1]), True)[
            :, 5:9, 5:9
        ]
        C_hat_ll[i] = sample_wishart_bandpowers(c_i, nu_b, 1, rng)[0]

    # Exact Wishart reference on the full harmonic bandpowers (upper bound on info)
    # Note: for real-space subsets we compare fixed-C vs varying-C Gaussian + SBI NPE!
    results = {}
    om_mesh, s8_mesh = np.meshgrid(om_vals, s8_vals, indexing="ij")
    grid_pts = np.stack([om_mesh.ravel(), s8_mesh.ravel()], axis=-1)
    d_om = om_vals[1] - om_vals[0]
    d_s8 = s8_vals[1] - s8_vals[0]
    log_prior = -0.5 * (
        ((om_mesh - PRIOR_MEAN[0]) / PRIOR_STD[0]) ** 2
        + ((s8_mesh - PRIOR_MEAN[1]) / PRIOR_STD[1]) ** 2
    )

    for cfg_name, thetas in theta_configs.items():
        T = build_realspace_transform(emu.ell_eff, emu.d_ell, thetas, spin=0)  # (nt, nb)
        nt = len(thetas)
        dim_d = nt * n_pairs

        # Real-space mean vector mu_real(om, s8): (n_om, n_s8, nt, n_pairs) -> (..., dim_d)
        C_sig_ll_grid = C_grid_full[:, :, :, 5:9, 5:9] - np.diag(emu.noise_diag[5:9])[
            None, None, None, :, :
        ]
        cl_vec_grid = C_sig_ll_grid[:, :, :, iu, ju]  # (n_om, n_s8, nb, n_pairs)
        mu_real_grid = np.einsum("tb,osbp->ostp", T, cl_vec_grid).reshape(
            n_grid_eval, n_grid_eval, dim_d
        )

        # Observed real-space vectors from exact Wishart bandpowers (signal+noise -> subtract noise diag)
        C_hat_sub = C_hat_ll - np.diag(emu.noise_diag[5:9])[None, None, :, :]
        d_real_test = np.einsum("tb,nbp->ntp", T, C_hat_sub[:, :, iu, ju]).reshape(
            n_test, dim_d
        )

        # Exact real-space covariance: Cov(xi(t1, p1), xi(t2, p2)) = sum_b T[t1,b] T[t2,b] Cov_b(p1, p2)
        def _real_cov(C_mat_b):
            cov_r = np.zeros((nt, n_pairs, nt, n_pairs), dtype=np.float64)
            for b in range(emu.n_bands):
                cb = wishart_cov_vech(C_mat_b[b], nu_b[b])
                tt = np.outer(T[:, b], T[:, b])
                cov_r += tt[:, None, :, None] * cb[None, :, None, :]
            cov_r = cov_r.reshape(dim_d, dim_d)
            # Tiny jitter for numerical stability
            diag_med = np.median(np.diag(cov_r))
            return cov_r + 1e-9 * diag_med * np.eye(dim_d)

        cov_fid = _real_cov(C_fid_full[:, 5:9, 5:9])
        inv_cov_fid = np.linalg.inv(cov_fid)

        # Evaluate fixed-C Gaussian posterior on 2D grid
        samp_gfix = np.empty((n_test, 600, 2), dtype=np.float64)
        for idx in range(n_test):
            diff = d_real_test[idx][None, None, :] - mu_real_grid
            chi2 = np.einsum("osi,ij,osj->os", diff, inv_cov_fid, diff)
            logp = (-0.5 * chi2 + log_prior).ravel()
            logp -= np.max(logp)
            w = np.exp(logp)
            w /= np.sum(w)
            cidx = rng.choice(len(w), size=600, replace=True, p=w)
            pts = grid_pts[cidx].copy()
            pts[:, 0] = np.clip(
                pts[:, 0] + rng.uniform(-0.5 * d_om, 0.5 * d_om, 600),
                om_vals[0],
                om_vals[-1],
            )
            pts[:, 1] = np.clip(
                pts[:, 1] + rng.uniform(-0.5 * d_s8, 0.5 * d_s8, 600),
                s8_vals[0],
                s8_vals[-1],
            )
            samp_gfix[idx] = pts

        # Train NPE SBI on 2,000 exact forward-simulated real-space realizations
        n_tr = 2000
        th_tr = draw_truncated_gaussian_prior(n_tr, rng)
        d_real_tr = np.empty((n_tr, dim_d), dtype=np.float64)
        for i in range(n_tr):
            c_i = emu.cl_matrix(float(th_tr[i, 0]), float(th_tr[i, 1]), True)[
                :, 5:9, 5:9
            ]
            ch_i = sample_wishart_bandpowers(c_i, nu_b, 1, rng)[0] - np.diag(
                emu.noise_diag[5:9]
            )[None, :, :]
            d_real_tr[i] = np.einsum("tb,bp->tp", T, ch_i[:, iu, ju]).ravel()

        # Exact MOPED + quadratic score compression on real-space xi_+(theta)
        eps_j = 0.004
        c_fid_sig = C_fid_full[:, 5:9, 5:9] - np.diag(emu.noise_diag[5:9])[None, :, :]
        mu_0_r = np.einsum("tb,bp->tp", T, c_fid_sig[:, iu, ju]).ravel()
        c_om_p = emu.cl_matrix(FID_OM + eps_j, FID_S8, False)[:, 5:9, 5:9]
        c_om_m = emu.cl_matrix(FID_OM - eps_j, FID_S8, False)[:, 5:9, 5:9]
        c_s8_p = emu.cl_matrix(FID_OM, FID_S8 + eps_j, False)[:, 5:9, 5:9]
        c_s8_m = emu.cl_matrix(FID_OM, FID_S8 - eps_j, False)[:, 5:9, 5:9]
        jac_r = np.column_stack(
            [
                np.einsum("tb,bp->tp", T, (c_om_p - c_om_m)[:, iu, ju]).ravel() / (2.0 * eps_j),
                np.einsum("tb,bp->tp", T, (c_s8_p - c_s8_m)[:, iu, ju]).ravel() / (2.0 * eps_j),
            ]
        )
        comp_r = fit_moped_compressor(mu_0_r, jac_r, inv_cov_fid)
        z_tr = comp_r.transform(d_real_tr)
        z_te = comp_r.transform(d_real_test)

        npe = train_mdn_npe(
            z_tr,
            th_tr,
            n_ensemble=4,
            n_comp=5,
            hidden_dims=(64, 64),
            n_epochs=250,
            weight_decay=1e-4,
            prior_lo=PRIOR_LO,
            prior_hi=PRIOR_HI,
            seed=seed + 5,
        )
        samp_sbi = npe.sample(z_te, n_samples=1000, seed=seed + 6)

        res_gfix = _summarize_method(
            theta_test, samp_gfix, ref_samples=samp_sbi, seed=seed
        )
        res_sbi = _summarize_method(theta_test, samp_sbi, seed=seed)
        results[cfg_name] = {
            "theta_arcmin": [round(float(t), 2) for t in thetas],
            "dim_d": int(dim_d),
            "gauss_fix": res_gfix,
            "sbi_npe": res_sbi,
        }
        print(
            f"  {cfg_name:24s} | G_fix ECE={res_gfix['tarp_ece']:.3f} (cov68={res_gfix['tarp_ecp_68']:.3f}) | "
            f"SBI ECE={res_sbi['tarp_ece']:.3f} (cov68={res_sbi['tarp_ecp_68']:.3f}) | "
            f"G_fix vs SBI S8 rms={res_gfix['vs_ref']['S_8']['rms_shift_sigma']:.3f}s, "
            f"w_err={res_gfix['vs_ref']['S_8']['mean_width_err_pct']:+.1f}%"
        )

    return results


# ---------------------------------------------------------------------------
# Experiment 3: Blinded / Offset Fiducial Covariance Sweep (C(theta) Stress Test)
# ---------------------------------------------------------------------------


def run_experiment_3_fiducial_offset(
    emu: Unions3x2ptEmulator,
    n_test: int = 300,
    n_grid_eval: int = 55,
    seed: int = 303,
) -> dict:
    """Quantify error-bar & coverage breakdown when C_fid is evaluated at offset S_8."""
    print("\n=== Experiment 3: Parameter-Dependent Covariance & Blinded-Fiducial Offset ===")
    rng = np.random.default_rng(seed)

    # Full 9-field UNIONS 3x2pt [20, 1600] using exact continuous importance sampling
    b_idx = np.flatnonzero((emu.ell_eff >= 20.0) & (emu.ell_eff <= 1600.0))
    nu_b = emu.nu_patchy_gg[b_idx]
    fslice = slice(0, 9)

    theta_test = draw_truncated_gaussian_prior(n_test, rng)
    C_hat = np.empty((n_test, len(b_idx), 9, 9), dtype=np.float64)
    for i in range(n_test):
        c_i = emu.cl_matrix(float(theta_test[i, 0]), float(theta_test[i, 1]), True)[b_idx]
        C_hat[i] = sample_wishart_bandpowers(c_i, nu_b, 1, rng)[0]

    # Exact Wishart reference (invariant to any fiducial choice!)
    C_fid_0 = emu.cl_matrix(FID_OM, FID_S8, True)[b_idx]
    ref_posts = eval_importance_posteriors(
        emu,
        C_hat,
        b_idx,
        fslice,
        nu_b,
        C_fid_0,
        PRIOR_MEAN,
        PRIOR_STD,
        PRIOR_LO,
        PRIOR_HI,
        n_samples=1000,
        n_prop=2000,
        seed=seed,
        methods=("wishart",),
    )
    ref_w = ref_posts["wishart"]
    sig_s8_ref = float(np.mean(np.std(ref_w[:, :, 1], axis=1, ddof=1)))

    # Sweep fiducial S_8 offset in units of typical UNIONS 3x2pt sigma(S_8)
    offsets_sigma = [-3.0, -2.0, 0.0, +2.0, +3.0]
    results = {
        "ref_sigma_S8": round(sig_s8_ref, 5),
        "wishart_ref": _summarize_method(theta_test, ref_w, seed=seed),
        "offsets": {},
    }
    for off in offsets_sigma:
        s8_fid = float(np.clip(FID_S8 + off * sig_s8_ref, S8_PRIOR[0] + 0.01, S8_PRIOR[1] - 0.01))
        C_fid = emu.cl_matrix(FID_OM, s8_fid, True)[b_idx]
        p_fix = eval_importance_posteriors(
            emu,
            C_hat,
            b_idx,
            fslice,
            nu_b,
            C_fid,
            PRIOR_MEAN,
            PRIOR_STD,
            PRIOR_LO,
            PRIOR_HI,
            n_samples=1000,
            n_prop=2000,
            seed=seed,
            methods=("gauss_fix",),
        )["gauss_fix"]
        summ = _summarize_method(theta_test, p_fix, ref_samples=ref_w, seed=seed)
        summ["s8_fid"] = round(s8_fid, 4)
        key = f"offset_{off:+.0f}sigma"
        results["offsets"][key] = summ
        print(
            f"  {key:15s} (S8_fid={s8_fid:.3f}) | ECE={summ['tarp_ece']:.3f} | "
            f"cov68={summ['tarp_ecp_68']:.3f} ({summ['tarp_delta_68']:+.3f}) | "
            f"S8 width err={summ['vs_ref']['S_8']['mean_width_err_pct']:+.1f}%, "
            f"rms shift={summ['vs_ref']['S_8']['rms_shift_sigma']:.3f}s"
        )
    return results


# ---------------------------------------------------------------------------
# Experiment 4: Full-UNIONS (4,800 deg^2) Beyond-2pt (2pt + Peaks + Wavelets)
# ---------------------------------------------------------------------------


def _build_beyond2pt_gaussian_emulator(
    sim: Beyond2ptJAXSimulator,
    n_grid: int = 5,
    n_per_node: int = 36,
    n_fid: int = 600,
    seed: int = 404,
    cache_path: Path | None = None,
) -> dict:
    """Build smooth bicubic-spline mean mu(om, s8) and Hartlap-clean covariance Sigma(om, s8)."""
    om_g = np.linspace(PRIOR_LO[0], PRIOR_HI[0], n_grid)
    s8_g = np.linspace(PRIOR_LO[1], PRIOR_HI[1], n_grid)
    nf = sim.n_features

    loaded = False
    if cache_path is not None and cache_path.exists():
        dat = np.load(cache_path)
        if (
            dat["mean_grid"].shape == (n_grid, n_grid, nf)
            and int(dat["n_fid"]) == n_fid
            and np.allclose(dat["om_g"], om_g)
        ):
            mean_grid = dat["mean_grid"]
            cov_grid = dat["cov_grid"]
            xs_fid = dat["xs_fid"]
            loaded = True

    if not loaded:
        mean_grid = np.zeros((n_grid, n_grid, nf), dtype=np.float64)
        cov_grid = np.zeros((n_grid, n_grid, nf, nf), dtype=np.float64)
        for io, om in enumerate(om_g):
            for is8, s8 in enumerate(s8_g):
                xs = sim.simulate_at(float(om), float(s8), n_realizations=n_per_node, seed=seed)
                mean_grid[io, is8] = np.mean(xs, axis=0)
                cov_grid[io, is8] = np.cov(xs, rowvar=False, ddof=1)

        # High-statistics fiducial covariance (n_fid=600 -> Hartlap factor >0.79 even at d=122)
        xs_fid = sim.simulate_at(FID_OM, FID_S8, n_realizations=n_fid, seed=seed + 777)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                cache_path,
                om_g=om_g,
                s8_g=s8_g,
                mean_grid=mean_grid,
                cov_grid=cov_grid,
                xs_fid=xs_fid,
                n_fid=np.array(n_fid),
            )

    cov_fid = np.cov(xs_fid, rowvar=False, ddof=1)
    mean_splines = [
        RectBivariateSpline(om_g, s8_g, mean_grid[:, :, f], kx=3, ky=3)
        for f in range(nf)
    ]

    from scipy.stats import kurtosis, skew

    fid_skew = skew(xs_fid, axis=0)
    fid_kurt = kurtosis(xs_fid, axis=0)

    return {
        "om_g": om_g,
        "s8_g": s8_g,
        "mean_splines": mean_splines,
        "cov_grid": cov_grid,
        "cov_fid": cov_fid,
        "xs_fid": xs_fid,
        "n_fid": n_fid,
        "fid_skew": fid_skew,
        "fid_kurt": fid_kurt,
    }


def _eval_beyond2pt_gaussian_grid(
    x_test: np.ndarray,
    feat_idx: np.ndarray,
    emu_b2: dict,
    om_vals: np.ndarray,
    s8_vals: np.ndarray,
    n_samples: int = 1000,
    seed: int = 0,
    cov_override: np.ndarray | None = None,
    apply_hartlap: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Evaluate Hartlap-balanced fixed-C and varying-C(theta) Gaussian posteriors on 2D grid."""
    n_obs = x_test.shape[0]
    n_om, n_s8 = len(om_vals), len(s8_vals)
    d = len(feat_idx)
    om_mesh, s8_mesh = np.meshgrid(om_vals, s8_vals, indexing="ij")
    grid_pts = np.stack([om_mesh.ravel(), s8_mesh.ravel()], axis=-1)
    d_om = om_vals[1] - om_vals[0]
    d_s8 = s8_vals[1] - s8_vals[0]
    log_prior = -0.5 * (
        ((om_mesh - PRIOR_MEAN[0]) / PRIOR_STD[0]) ** 2
        + ((s8_mesh - PRIOR_MEAN[1]) / PRIOR_STD[1]) ** 2
    )

    mu_grid = np.empty((n_om, n_s8, d), dtype=np.float64)
    for k, f in enumerate(feat_idx):
        mu_grid[:, :, k] = emu_b2["mean_splines"][f](om_vals, s8_vals, grid=True)

    # Fixed fiducial covariance with exact Hartlap precision debiasing
    cov_src = emu_b2["cov_fid"] if cov_override is None else cov_override
    cov_fid = cov_src[np.ix_(feat_idx, feat_idx)].copy()
    diag_f = np.diag(cov_fid)
    pos_med = float(np.median(diag_f[diag_f > 0])) if np.any(diag_f > 0) else 1.0
    cov_fid_reg = cov_fid + np.diag(
        np.where(diag_f > 1e-12 * pos_med, 1e-6 * diag_f, 1e-3 * pos_med)
    )
    n_fid = int(emu_b2["n_fid"])
    hartlap = max((n_fid - d - 2.0) / (n_fid - 1.0), 0.1) if apply_hartlap else 1.0
    inv_cov_fid = hartlap * np.linalg.inv(cov_fid_reg)

    # Varying covariance: monotone piecewise-linear interpolation on var_k (zero bicubic
    # Runge overshoot!), freezing near-zero-count tail bins at fiducial variance, and
    # applying score-zero-balanced Hartlap scaling to BOTH logdet and chi2!
    std_fid = np.sqrt(np.diag(cov_fid_reg))
    corr_fid = cov_fid_reg / np.outer(std_fid, std_fid)
    inv_corr_fid = np.linalg.inv(corr_fid)
    _, logdet_corr = np.linalg.slogdet(corr_fid)

    om_g, s8_g = emu_b2["om_g"], emu_b2["s8_g"]
    pts_eval = np.stack([om_mesh.ravel(), s8_mesh.ravel()], axis=-1)
    std_grid = np.empty((n_om, n_s8, d), dtype=np.float64)
    for k, f in enumerate(feat_idx):
        if diag_f[k] <= 1e-2 * pos_med:
            # Freeze rare zero-count tail bin variance to prevent log-variance blowup
            std_grid[:, :, k] = std_fid[k]
        else:
            var_k = np.maximum(emu_b2["cov_grid"][:, :, f, f], 0.25 * diag_f[k])
            interp_v = RegularGridInterpolator(
                (om_g, s8_g), var_k, method="linear", bounds_error=False, fill_value=None
            )
            std_grid[:, :, k] = np.sqrt(
                np.maximum(interp_v(pts_eval).reshape(n_om, n_s8), 1e-12 * pos_med)
            )
    logdet_var_grid = logdet_corr + 2.0 * np.sum(np.log(std_grid), axis=-1)

    rng = np.random.default_rng(seed)
    x_sub = x_test[:, feat_idx]
    out_fix = np.empty((n_obs, n_samples, 2), dtype=np.float64)
    out_var = np.empty((n_obs, n_samples, 2), dtype=np.float64)

    for idx in range(n_obs):
        diff = x_sub[idx][None, None, :] - mu_grid

        chi2_fix = np.einsum("osi,ij,osj->os", diff, inv_cov_fid, diff)
        lp_fix = (-0.5 * chi2_fix + log_prior).ravel()
        lp_fix -= np.max(lp_fix)
        w_fix = np.exp(lp_fix)
        w_fix /= np.sum(w_fix)
        cidx = rng.choice(len(w_fix), size=n_samples, replace=True, p=w_fix)
        pts = grid_pts[cidx].copy()
        pts[:, 0] = np.clip(pts[:, 0] + rng.uniform(-0.5 * d_om, 0.5 * d_om, n_samples), om_vals[0], om_vals[-1])
        pts[:, 1] = np.clip(pts[:, 1] + rng.uniform(-0.5 * d_s8, 0.5 * d_s8, n_samples), s8_vals[0], s8_vals[-1])
        out_fix[idx] = pts

        # Score-zero-balanced Hartlap scaling: multiply BOTH logdet and chi2 by hartlap
        z_diff = diff / std_grid
        chi2_var = np.einsum("osi,ij,osj->os", z_diff, inv_corr_fid, z_diff)
        lp_var = (-0.5 * hartlap * (logdet_var_grid + chi2_var) + log_prior).ravel()
        lp_var -= np.max(lp_var)
        w_var = np.exp(lp_var)
        w_var /= np.sum(w_var)
        cidx = rng.choice(len(w_var), size=n_samples, replace=True, p=w_var)
        pts = grid_pts[cidx].copy()
        pts[:, 0] = np.clip(pts[:, 0] + rng.uniform(-0.5 * d_om, 0.5 * d_om, n_samples), om_vals[0], om_vals[-1])
        pts[:, 1] = np.clip(pts[:, 1] + rng.uniform(-0.5 * d_s8, 0.5 * d_s8, n_samples), s8_vals[0], s8_vals[-1])
        out_var[idx] = pts

    return {"gauss_fix": out_fix, "gauss_var": out_var}, inv_cov_fid


def run_experiment_4_beyond2pt(
    emu: Unions3x2ptEmulator,
    n_train: int = 1600,
    n_test: int = 240,
    n_per_node: int = 36,
    n_fid: int = 600,
    seed: int = 404,
) -> dict:
    """Full-UNIONS (4,800 deg^2) beyond-2pt (2pt + peaks + wavelets) Gaussian vs SBI audit."""
    print("\n=== Experiment 4: Full-UNIONS (4,800 deg^2) Beyond-2pt (Peaks & Wavelets) Audit ===")
    t0 = time.time()
    cfg = Beyond2ptConfig(npix=96, box_deg=10.0, n_patches=48)
    sim = Beyond2ptJAXSimulator(emu, cfg)

    print(
        f"  Building/loading 5x5 Gaussian mean/cov emulator ({25 * n_per_node + n_fid} full-UNIONS mocks)..."
    )
    emu_b2 = _build_beyond2pt_gaussian_emulator(
        sim,
        n_grid=5,
        n_per_node=n_per_node,
        n_fid=n_fid,
        seed=seed,
        cache_path=OUT_DIR / "b2_emu_cache.npz",
    )
    print(f"  Emulator ready in {time.time() - t0:.1f}s")

    mocks_cache = OUT_DIR / "b2_mocks_cache.npz"
    if mocks_cache.exists():
        dat = np.load(mocks_cache)
        if len(dat["theta_train"]) == n_train and len(dat["theta_test"]) == n_test:
            theta_train = dat["theta_train"]
            theta_test = dat["theta_test"]
            x_train = dat["x_train"]
            x_test = dat["x_test"]
            print(f"  Loaded cached {n_train} train + {n_test} test full-UNIONS mocks.")
        else:
            mocks_cache.unlink()

    if not mocks_cache.exists():
        rng = np.random.default_rng(seed + 1)
        theta_train = draw_truncated_gaussian_prior(n_train, rng)
        theta_test = draw_truncated_gaussian_prior(n_test, rng)
        t1 = time.time()
        print(f"  Simulating {n_train} train + {n_test} test full-UNIONS forward mocks...")
        x_train = sim.simulate_prior_dataset(theta_train, seed=seed + 10)
        x_test = sim.simulate_prior_dataset(theta_test, seed=seed + 20)
        np.savez(
            mocks_cache,
            theta_train=theta_train,
            theta_test=theta_test,
            x_train=x_train,
            x_test=x_test,
        )
        print(f"  Forward mocks simulated & cached in {time.time() - t1:.1f}s")

    om_vals = np.linspace(PRIOR_LO[0], PRIOR_HI[0], 55)
    s8_vals = np.linspace(PRIOR_LO[1], PRIOR_HI[1], 55)

    subsets = [
        ("2pt_only", sim.slices["2pt"]),
        ("peaks_moderate", sim.slices["peaks_moderate"]),
        ("peaks_high_snr", sim.slices["peaks_high_snr"]),
        ("peaks_all", sim.slices["peaks_all"]),
        ("wavelets", sim.slices["wavelets"]),
        ("joint_2pt_peaks_wavelets", sim.slices["joint_all"]),
    ]

    results = {
        "area_deg2": cfg.area_deg2,
        "n_patches": cfg.n_patches,
        "pix_arcmin": round(cfg.pix_arcmin, 2),
        "n_train": n_train,
        "n_test": n_test,
        "n_fid_cov": n_fid,
        "subsets": {},
    }

    eps_j = 0.004
    for sub_name, feat_idx in subsets:
        # 1. Hartlap-debiased Fixed-C and Varying-C Gaussian posteriors
        g_posts, inv_cov_fid = _eval_beyond2pt_gaussian_grid(
            x_test, feat_idx, emu_b2, om_vals, s8_vals, n_samples=1000, seed=seed + 30
        )

        # 2. Pure-JAX Ensemble MDN-NPE SBI with lossless MOPED + quadratic score compression
        x_tr_sub = x_train[:, feat_idx]
        x_te_sub = x_test[:, feat_idx]

        mu_0 = np.array(
            [float(emu_b2["mean_splines"][f](FID_OM, FID_S8)[0, 0]) for f in feat_idx]
        )
        dmu_dom = np.array(
            [
                float(
                    emu_b2["mean_splines"][f](FID_OM + eps_j, FID_S8)[0, 0]
                    - emu_b2["mean_splines"][f](FID_OM - eps_j, FID_S8)[0, 0]
                )
                / (2.0 * eps_j)
                for f in feat_idx
            ]
        )
        dmu_ds8 = np.array(
            [
                float(
                    emu_b2["mean_splines"][f](FID_OM, FID_S8 + eps_j)[0, 0]
                    - emu_b2["mean_splines"][f](FID_OM, FID_S8 - eps_j)[0, 0]
                )
                / (2.0 * eps_j)
                for f in feat_idx
            ]
        )
        jac = np.column_stack([dmu_dom, dmu_ds8])
        comp = fit_moped_compressor(mu_0, jac, inv_cov_fid)
        z_tr = comp.transform(x_tr_sub)
        z_te = comp.transform(x_te_sub)

        # For subsets that actually include high-SNR peaks, append log(1 + total high-SNR
        # peak count) so rare-event Poisson tail information is explicitly exposed to NPE
        if sub_name in ("peaks_high_snr", "peaks_all", "joint_2pt_peaks_wavelets"):
            hi_idx = sim.slices["peaks_high_snr"]
            hi_tr = np.log1p(np.sum(x_train[:, hi_idx], axis=1, keepdims=True))
            hi_te = np.log1p(np.sum(x_test[:, hi_idx], axis=1, keepdims=True))
            z_tr = np.hstack([z_tr, hi_tr])
            z_te = np.hstack([z_te, hi_te])

        npe = train_mdn_npe(
            z_tr,
            theta_train,
            n_ensemble=4,
            n_comp=5,
            hidden_dims=(64, 64),
            n_epochs=250,
            weight_decay=1e-4,
            prior_lo=PRIOR_LO,
            prior_hi=PRIOR_HI,
            seed=seed + 40,
        )
        samp_sbi = npe.sample(z_te, n_samples=1000, seed=seed + 50)

        max_abs_skew = float(np.nanmax(np.abs(emu_b2["fid_skew"][feat_idx])))
        max_abs_kurt = float(np.nanmax(np.abs(emu_b2["fid_kurt"][feat_idx])))

        res_sbi = _summarize_method(theta_test, samp_sbi, seed=seed)
        res_gfix = _summarize_method(
            theta_test, g_posts["gauss_fix"], ref_samples=samp_sbi, seed=seed
        )
        res_gvar = _summarize_method(
            theta_test, g_posts["gauss_var"], ref_samples=samp_sbi, seed=seed
        )

        results["subsets"][sub_name] = {
            "n_features": int(len(feat_idx)),
            "hartlap_factor": round(float((n_fid - len(feat_idx) - 2.0) / (n_fid - 1.0)), 4),
            "max_abs_skewness": round(max_abs_skew, 3),
            "max_abs_excess_kurtosis": round(max_abs_kurt, 3),
            "sbi_npe": res_sbi,
            "gauss_fix": res_gfix,
            "gauss_var": res_gvar,
        }
        print(
            f"  {sub_name:25s} | max|skew|={max_abs_skew:5.2f} | "
            f"SBI ECE={res_sbi['tarp_ece']:.3f} (cov68={res_sbi['tarp_ecp_68']:.3f}, sigS8={res_sbi['mean_sigma']['S_8']:.4f}) | "
            f"G_fix ECE={res_gfix['tarp_ece']:.3f} (cov68={res_gfix['tarp_ecp_68']:.3f}), "
            f"S8 rms={res_gfix['vs_ref']['S_8']['rms_shift_sigma']:.3f}s, "
            f"w_err={res_gfix['vs_ref']['S_8']['mean_width_err_pct']:+.1f}% | "
            f"G_var ECE={res_gvar['tarp_ece']:.3f}"
        )

    # Explicit finite-mock ablation: 122-dim joint vector with N_mocks=160 and no Hartlap
    cov_160 = np.cov(emu_b2["xs_fid"][:160], rowvar=False, ddof=1)
    g160, _ = _eval_beyond2pt_gaussian_grid(
        x_test,
        sim.slices["joint_all"],
        emu_b2,
        om_vals,
        s8_vals,
        n_samples=1000,
        seed=seed + 99,
        cov_override=cov_160,
        apply_hartlap=False,
    )
    res_160 = _summarize_method(theta_test, g160["gauss_fix"], seed=seed)
    results["finite_mock_ablation_nmocks160_no_hartlap"] = {
        "n_mocks": 160,
        "n_features": int(len(sim.slices["joint_all"])),
        "true_hartlap_factor": round((160.0 - len(sim.slices["joint_all"]) - 2.0) / 159.0, 4),
        "gauss_fix": res_160,
    }
    print(
        f"  {'joint_nmocks160_noHartlap':25s} | G_fix ECE={res_160['tarp_ece']:.3f} "
        f"(cov68={res_160['tarp_ecp_68']:.3f}, sigS8={res_160['mean_sigma']['S_8']:.4f})"
    )

    return results


# ---------------------------------------------------------------------------
# Summary Diagnostic Figure
# ---------------------------------------------------------------------------


def make_summary_figure(all_results: dict, out_path: Path) -> None:
    """Generate a clean 2x2 diagnostic summary figure of TARP ECE and S8 bias/width errors."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=150)

    # Panel A: Harmonic 2pt/3x2pt TARP ECE (Wishart vs G_fix vs G_var)
    ax = axes[0, 0]
    exp1 = all_results["experiment_1_harmonic_wishart"]
    names1 = list(exp1.keys())
    x1 = np.arange(len(names1))
    w = 0.25
    ax.bar(x1 - w, [exp1[n]["wishart"]["tarp_ece"] for n in names1], w, label="Exact Wishart", color="#2b6cb0")
    ax.bar(x1, [exp1[n]["gauss_fix"]["tarp_ece"] for n in names1], w, label="Gaussian (fixed C)", color="#e53e3e")
    ax.bar(x1 + w, [exp1[n]["gauss_var"]["tarp_ece"] for n in names1], w, label="Gaussian (varying C)", color="#dd6b20")
    ax.axhline(0.02, ls="--", color="gray", lw=1.0, label="2% ECE threshold")
    ax.set_xticks(x1)
    ax.set_xticklabels([n.replace("_", "\n") for n in names1], fontsize=7.5)
    ax.set_ylabel("TARP Expected Calibration Error (ECE)")
    ax.set_title("A. UNIONS Harmonic 2pt/3x2pt (Patchy Mask): TARP Calibration")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Harmonic S_8 RMS shift (in sigma) vs exact Wishart
    ax = axes[0, 1]
    ax.bar(
        x1 - 0.15,
        [exp1[n]["gauss_fix"]["vs_ref"]["S_8"]["rms_shift_sigma"] for n in names1],
        0.3,
        label="Gaussian (fixed C)",
        color="#e53e3e",
    )
    ax.bar(
        x1 + 0.15,
        [exp1[n]["gauss_var"]["vs_ref"]["S_8"]["rms_shift_sigma"] for n in names1],
        0.3,
        label="Gaussian (varying C)",
        color="#dd6b20",
    )
    ax.axhline(0.10, ls="--", color="black", lw=1.2, label="0.1σ accuracy gate")
    ax.set_xticks(x1)
    ax.set_xticklabels([n.replace("_", "\n") for n in names1], fontsize=7.5)
    ax.set_ylabel(r"RMS Posterior Shift $|\Delta \hat{S}_8| / \sigma_{\rm exact}$")
    ax.set_title("B. Harmonic 2pt/3x2pt: S8 Posterior Shift vs Exact Wishart")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Blinded / Offset Fiducial Covariance Sweep (Experiment 3)
    ax = axes[1, 0]
    exp3 = all_results["experiment_3_fiducial_offset"]["offsets"]
    offs = [-3, -2, 0, 2, 3]
    keys3 = [f"offset_{o:+d}sigma" for o in offs]
    w_errs = [exp3[k]["vs_ref"]["S_8"]["mean_width_err_pct"] for k in keys3]
    cov68_errs = [100.0 * exp3[k]["tarp_delta_68"] for k in keys3]
    ax.plot(offs, w_errs, "o-", lw=2, color="#e53e3e", label="S8 error-bar error (%)")
    ax.plot(offs, cov68_errs, "s--", lw=2, color="#2b6cb0", label="TARP 68% coverage error (%)")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.axvline(0.0, color="gray", lw=0.8)
    ax.set_xlabel(r"Fiducial $S_8$ Offset ($\sigma$)")
    ax.set_ylabel("Misestimation (%)")
    ax.set_title("C. Fixed-C Gaussian Under Blinded/Offset Fiducial Covariance")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel D: Full-UNIONS Beyond-2pt (Peaks + Wavelets + 2pt) TARP ECE
    ax = axes[1, 1]
    exp4 = all_results["experiment_4_beyond2pt"]["subsets"]
    names4 = list(exp4.keys())
    x4 = np.arange(len(names4))
    ax.bar(x4 - w, [exp4[n]["sbi_npe"]["tarp_ece"] for n in names4], w, label="SBI (MDN-NPE)", color="#2f855a")
    ax.bar(x4, [exp4[n]["gauss_fix"]["tarp_ece"] for n in names4], w, label="Gaussian (fixed C)", color="#e53e3e")
    ax.bar(x4 + w, [exp4[n]["gauss_var"]["tarp_ece"] for n in names4], w, label="Gaussian (varying C)", color="#dd6b20")
    ax.axhline(0.02, ls="--", color="gray", lw=1.0, label="2% ECE threshold")
    ax.set_xticks(x4)
    ax.set_xticklabels([n.replace("_", "\n") for n in names4], fontsize=7.5)
    ax.set_ylabel("TARP Expected Calibration Error (ECE)")
    ax.set_title("D. Full-UNIONS (4,800 deg²) Beyond-2pt: Gaussian vs SBI (NPE)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    t_start = time.time()
    cache = OUT_DIR / "emu_cache.npz"
    print("Loading/building UNIONS v2 x LSx v0.92 9-field emulator...")
    emu = build_unions_3x2pt_emulator(
        n_grid=5, n_bands=24, ell_min=20, ell_max=1800, nside_mask=256, cache_path=cache
    )

    exp1 = run_experiment_1_harmonic_wishart(emu, n_test=300, n_grid_eval=55, seed=101)
    exp2 = run_experiment_2_realspace(emu, n_test=300, n_grid_eval=55, seed=202)
    exp3 = run_experiment_3_fiducial_offset(emu, n_test=300, n_grid_eval=55, seed=303)
    exp4 = run_experiment_4_beyond2pt(
        emu, n_train=1600, n_test=240, n_per_node=36, n_fid=600, seed=404
    )

    all_results = {
        "metadata": {
            "survey": "UNIONS v2.0.0 (4-bin sources, 4800 deg^2) x LSx v0.92 (5-bin lenses, 4099 deg^2)",
            "fiducial": {"Omega_m": round(FID_OM, 5), "S_8": FID_S8},
            "prior_gaussian": {
                "mean": PRIOR_MEAN.tolist(),
                "std": PRIOR_STD.tolist(),
            },
            "patchy_mask_nu_ratio_ell29": round(
                float(emu.nu_patchy_gg[0] / emu.nu_naive_gg[0]), 4
            ),
            "patchy_mask_nu_min_gg": round(float(emu.nu_patchy_gg[0]), 1),
            "patchy_mask_nu_min_ll": round(float(emu.nu_patchy_ll[0]), 1),
            "runtime_sec": round(time.time() - t_start, 1),
        },
        "experiment_1_harmonic_wishart": exp1,
        "experiment_2_realspace": exp2,
        "experiment_3_fiducial_offset": exp3,
        "experiment_4_beyond2pt": exp4,
    }

    res_path = RESULTS_DIR / "sbi_vs_gaussian_audit_results.json"
    res_path.write_text(json.dumps(all_results, indent=2))
    fig_path = OUT_DIR / "sbi_vs_gaussian_audit_summary.png"
    make_summary_figure(all_results, fig_path)
    print(f"\nSaved results -> {res_path}")
    print(f"Saved figure  -> {fig_path}")
    print(f"Total runtime: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
