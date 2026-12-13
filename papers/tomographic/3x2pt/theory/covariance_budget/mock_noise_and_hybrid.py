"""Analytic vs mock vs hybrid covariance noise for UNIONS 3x2pt as a function of N_mocks.

Run with `unions_forecasts/.venv/bin/python` after `cov_budget_harmonic.py`.

Quantifies for UNIONS 3x2pt (`first`, `mid`, `wide` harmonic cuts and real-space N_d=259):
  - Hartlap (2007) precision debiasing factor alpha_H
  - Dodelson & Schneider (2013) / Percival+ (2014, 2022) parameter-error inflation sqrt(m_1)
  - Sellentin & Heavens (2016) Student-t 68% and 95% credible-interval widening
  - Direct Wishart Monte Carlo validation on the UNIONS 3x2pt covariance (N_sim = 200)
  - Hybrid covariance via Oracle Approximating Shrinkage (OAS / Pope & Szapudi 2008)
    toward the analytic (G_iNKA + SSC) target, showing how much N_mocks drops.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t
from unions_setup import load_survey, make_bandpowers, make_cosmo, scale_cut_mask


def analytic_mock_factors(n_mocks: int, n_d: int, n_p: int) -> dict:
    """Exact Hartlap (2007), Dodelson-Schneider (2013), Percival+ (2014), Sellentin-Heavens (2016)."""
    if n_mocks <= n_d + 4:
        return {
            "n_mocks": int(n_mocks),
            "valid": False,
        }
    alpha_H = (n_mocks - n_d - 2.0) / (n_mocks - 1.0)
    A = 2.0 / ((n_mocks - n_d - 1.0) * (n_mocks - n_d - 4.0))
    B = (n_mocks - n_d - 2.0) / ((n_mocks - n_d - 1.0) * (n_mocks - n_d - 4.0))

    # Dodelson & Schneider (2013) Eq. 28: variance inflation on parameter covariance
    M_DS = 1.0 + B * (n_d - n_p)
    # Percival et al. (2014) Eq. 18: ratio of true parameter variance to Hartlap-rescaled Fisher variance
    m1_P14 = (1.0 + B * (n_d - n_p)) / (1.0 + A + B * (n_p + 1.0))
    # Percival et al. (2022) Bayesian matched-prior factor (Eq. 54, flat prior on covariance)
    # m_2 = m_1 / alpha_H gives total inflation relative to unrescaled sample cov
    # Relative to TRUE covariance, parameter std inflates by sqrt(M_DS) (frequentist) or sqrt(m1_P14) (after Hartlap).

    # Sellentin & Heavens (2016) 1D marginal Student-t width at E[Q_min]:
    # Exact Wishart expectation: E[P_S] = ((N_m - N_d + N_p - 1)/(N_m - 1)) * P_true,
    # E[Q_min] = (N_d - N_p)/alpha_H. Marginalizing (N_p - 1) params gives Student-t
    # with nu_1d = N_m - N_p and scale^2 = (N_m - N_d + N_p - 1) / (N_m - N_d - 2) * (nu_1d - 2)/nu_1d.
    nu_1d = max(n_mocks - n_p, 3)
    var_sh_ratio = (n_mocks - n_d + n_p - 1.0) / (n_mocks - n_d - 2.0)
    scale_sh = np.sqrt(var_sh_ratio * (nu_1d - 2.0) / nu_1d)
    q68_ratio = student_t.ppf(norm.cdf(1.0), df=nu_1d) / 1.0
    q95_ratio = student_t.ppf(norm.cdf(2.0), df=nu_1d) / 2.0
    sh_68_inflation = float(scale_sh * q68_ratio)
    sh_95_inflation = float(scale_sh * q95_ratio)

    return {
        "n_mocks": int(n_mocks),
        "valid": True,
        "alpha_H": float(alpha_H),
        "inv_sqrt_alpha_H": float(1.0 / np.sqrt(alpha_H)),
        "sqrt_M_DS": float(np.sqrt(M_DS)),
        "sqrt_m1_P14": float(np.sqrt(m1_P14)),
        "SH_68_inflation": sh_68_inflation,
        "SH_95_inflation": sh_95_inflation,
        "pct_sigma_DS": float(100.0 * (np.sqrt(M_DS) - 1.0)),
        "pct_sigma_SH68": float(100.0 * (sh_68_inflation - 1.0)),
        "pct_sigma_SH95": float(100.0 * (sh_95_inflation - 1.0)),
    }


def wishart_mc_hybrid_study(
    cov_true: np.ndarray,
    cov_analytic: np.ndarray,
    J: np.ndarray,
    D_der: np.ndarray,
    prior_prec: np.ndarray,
    n_mocks_grid: list[int],
    n_sim: int = 120,
    seed: int = 12345,
) -> list[dict]:
    """Monte Carlo comparison of pure mock (Hartlap) vs shrunk hybrid covariance.

    In the hybrid scheme, we shrink the sample mock covariance S toward the analytic
    target T = cov_analytic (G_iNKA + SSC) with optimal Frobenius shrinkage weight lambda:
        C_hyb = (1 - lam) * S + lam * T
    where lam* = E[||S - C_true||_F^2] / (E[||S - C_true||_F^2] + ||T - C_true||_F^2)
    (Pope & Szapudi 2008 / Ledoit-Wolf shrinkage toward a structured physical target).
    """
    rng = np.random.default_rng(seed)
    n_d = cov_true.shape[0]
    L_true = np.linalg.cholesky(cov_true)

    # True Fisher baseline
    iC_true = np.linalg.inv(cov_true)
    F_true = J.T @ iC_true @ J + prior_prec
    P_true = np.linalg.inv(F_true)
    sig_S8_true = float(np.sqrt((D_der @ P_true @ D_der.T)[0, 0]))

    # True Frobenius mismatch between analytic target (G+SSC) and full truth (G+SSC+cNG)
    diff_T_sq = float(np.sum((cov_analytic - cov_true) ** 2))
    # Expected Frobenius variance of sample cov for Wishart(C, N-1)/(N-1):
    # E[||S - C||_F^2] = (tr(C^2) + tr(C)^2) / (N_m - 1)
    tr_c2 = float(np.sum(cov_true**2))
    tr_c_sq = float(np.trace(cov_true) ** 2)

    out = []
    for nm in n_mocks_grid:
        # Optimal shrinkage weight toward analytic target
        e_var_S = (tr_c2 + tr_c_sq) / (nm - 1.0)
        lam_opt = float(e_var_S / (e_var_S + diff_T_sq))

        s8_hartlap_sand = []
        s8_hyb_sand = []
        s8_hyb_claimed = []
        chi2_hartlap = []
        chi2_hyb = []

        can_invert_raw = nm > n_d + 4
        alpha_H = (nm - n_d - 2.0) / (nm - 1.0) if can_invert_raw else np.nan

        for _ in range(n_sim):
            # Sample covariance S = (1/(nm-1)) X X^T where X ~ N(0, C_true)
            # Use Bartlett-like normal draws: (n_d, nm - 1)
            Z = rng.standard_normal((n_d, nm - 1))
            X = L_true @ Z
            S = (X @ X.T) / (nm - 1.0)

            # Hybrid shrinkage covariance (always invertible even when nm < n_d!)
            C_hyb = (1.0 - lam_opt) * S + lam_opt * cov_analytic
            iC_hyb = np.linalg.inv(C_hyb)
            F_h = J.T @ iC_hyb @ J + prior_prec
            P_h = np.linalg.inv(F_h)
            # True sandwich error when using C_hyb
            F_hs = J.T @ iC_hyb @ cov_true @ iC_hyb @ J + prior_prec
            P_hs = P_h @ F_hs @ P_h
            s8_hyb_claimed.append(np.sqrt((D_der @ P_h @ D_der.T)[0, 0]))
            s8_hyb_sand.append(np.sqrt((D_der @ P_hs @ D_der.T)[0, 0]))
            chi2_hyb.append(np.trace(iC_hyb @ cov_true) / n_d)

            if can_invert_raw:
                iC_H = alpha_H * np.linalg.inv(S)
                F_m = J.T @ iC_H @ J + prior_prec
                P_m = np.linalg.inv(F_m)
                F_ms = J.T @ iC_H @ cov_true @ iC_H @ J + prior_prec
                P_ms = P_m @ F_ms @ P_m
                s8_hartlap_sand.append(np.sqrt((D_der @ P_ms @ D_der.T)[0, 0]))
                chi2_hartlap.append(np.trace(iC_H @ cov_true) / n_d)

        row = {
            "n_mocks": int(nm),
            "lam_shrinkage_opt": lam_opt,
            "hybrid_sigma_S8_ratio_true": float(np.mean(s8_hyb_sand) / sig_S8_true),
            "hybrid_sigma_S8_claimed_ratio": float(
                np.mean(s8_hyb_claimed) / sig_S8_true
            ),
            "hybrid_lambda_chi2": float(np.mean(chi2_hyb)),
            "hybrid_lambda_chi2_std": float(np.std(chi2_hyb)),
        }
        if can_invert_raw:
            row.update(
                {
                    "hartlap_sigma_S8_ratio_true": float(
                        np.mean(s8_hartlap_sand) / sig_S8_true
                    ),
                    "hartlap_lambda_chi2": float(np.mean(chi2_hartlap)),
                    "hartlap_lambda_chi2_std": float(np.std(chi2_hartlap)),
                }
            )
        out.append(row)
    return out


def main():
    out_dir = Path(__file__).resolve().parent / "out"
    covs = np.load(out_dir / "harmonic_covariances.npz")
    survey = load_survey()
    cosmo = make_cosmo()
    _, _, ell_eff, _ = make_bandpowers(10, 2000, 40)

    J = covs["J"]
    D_der = covs["D_der"]
    prior_prec = covs["prior_prec"]
    cov_true_full = covs["cov_g_patchy"] + covs["cov_ssc_patchy"] + covs["cov_cng"]
    cov_ana_full = covs["cov_g_patchy"] + covs["cov_ssc_patchy"]

    # 1. Analytic Hartlap / DS13 / Sellentin-Heavens tables for UNIONS 3x2pt dimensions
    n_p_eff = 15  # ~15 data-constrained parameters (5 cosmo + IA + 5 bias + dz)
    configs = {
        "realspace_259": (259, 15),
        "harmonic_first": (
            int(np.sum(scale_cut_mask(survey, cosmo, ell_eff, "first"))),
            n_p_eff,
        ),
        "harmonic_mid": (
            int(np.sum(scale_cut_mask(survey, cosmo, ell_eff, "mid"))),
            n_p_eff,
        ),
        "harmonic_wide": (
            int(np.sum(scale_cut_mask(survey, cosmo, ell_eff, "wide"))),
            n_p_eff,
        ),
    }
    nm_grid = [50, 100, 200, 300, 400, 500, 750, 1000, 1500, 2000, 3000, 4224, 5000]

    analytic_tables = {}
    for cname, (nd, np_par) in configs.items():
        analytic_tables[cname] = {
            "n_d": nd,
            "n_p": np_par,
            "rows": [analytic_mock_factors(nm, nd, np_par) for nm in nm_grid],
        }

    # 2. Direct Wishart MC + hybrid shrinkage on the `first` cut (fast, exact)
    mask_first = scale_cut_mask(survey, cosmo, ell_eff, "first")
    nd_first = int(np.sum(mask_first))
    print(
        f"Running Wishart MC + hybrid shrinkage for harmonic `first` cut (N_d={nd_first})..."
    )
    mc_grid = [50, 100, 200, 500, 750, 1000, 2000, 4224]
    mc_res = wishart_mc_hybrid_study(
        cov_true_full[np.ix_(mask_first, mask_first)],
        cov_ana_full[np.ix_(mask_first, mask_first)],
        J[mask_first],
        D_der,
        prior_prec,
        mc_grid,
        n_sim=100,
    )

    payload = {
        "analytic_tables": analytic_tables,
        "wishart_mc_first_cut": mc_res,
    }
    out_path = out_dir / "mock_noise_hybrid.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_path}")

    print(
        "\n=== Analytic Hartlap / DS13 / Sellentin-Heavens (real-space N_d=259 vs harmonic mid) ==="
    )
    for cname in ("realspace_259", "harmonic_first", "harmonic_mid"):
        t = analytic_tables[cname]
        print(f"\n  [{cname}: N_d={t['n_d']}, N_p={t['n_p']}]")
        for r in t["rows"]:
            if r["n_mocks"] in (300, 500, 750, 1000, 2000, 4224):
                if not r["valid"]:
                    print(f"    N_m={r['n_mocks']:4d} | SINGULAR (N_m <= N_d + 4)")
                else:
                    print(
                        f"    N_m={r['n_mocks']:4d} | alpha_H={r['alpha_H']:.3f} "
                        f"| DS13 +{r['pct_sigma_DS']:5.2f}% "
                        f"| SH68 +{r['pct_sigma_SH68']:5.2f}% "
                        f"| SH95 +{r['pct_sigma_SH95']:5.2f}%"
                    )

    print(
        f"\n=== Wishart MC: Pure Mock (Hartlap) vs Hybrid Shrinkage (N_d={nd_first}) ==="
    )
    for r in mc_res:
        hl = (
            f"{100 * (r['hartlap_sigma_S8_ratio_true'] - 1):+5.2f}%"
            if "hartlap_sigma_S8_ratio_true" in r
            else " SING."
        )
        hy = f"{100 * (r['hybrid_sigma_S8_ratio_true'] - 1):+5.2f}%"
        print(
            f"  N_m={r['n_mocks']:4d} | lam_opt={r['lam_shrinkage_opt']:.3f} "
            f"| pure-mock d_s(S8)={hl} | hybrid d_s(S8)={hy} "
            f"| hybrid E[chi2]/Nd={r['hybrid_lambda_chi2']:.4f}"
        )


if __name__ == "__main__":
    main()
