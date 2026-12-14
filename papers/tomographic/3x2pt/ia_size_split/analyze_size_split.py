#!/usr/bin/env python3
"""Analyze strictly blinded UNIONS v2.0.0 x LSx v0.92 size-split GGL measurements.

Computes:
  1. Exact NLA intrinsic-alignment templates T_{k,j}(theta) for unit Delta A_1 = A_1^sm - A_1^lg = +1
     using narcissus.theory (Planck18 flat LCDM + Halofit nonlinear P(k,z)).
  2. Empirical calibration & residual Delta m check on IA-free high-z background pairs
     (L1xS4, L2xS4, L1xS3, and blue_bg_zmatch).
  3. Cross-component gamma_x null tests (full jackknife covariance + Hartlap factor).
  4. Full-covariance GLS fits for Delta A_1 across all suites (blue R_e=4.6 kpc, blue 50/50,
     blue Z_B-matched, all sources, red control, direct photo-z overlap, and background null)
     at multiple physical scale cuts (all scales, r_p > 2 Mpc/h, r_p > 6 Mpc/h).
  5. Three publication-grade figures (strictly blinded: zero raw individual gamma_t plotted).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.special import jv
from scipy.stats import chi2 as chi2_dist

from measure_size_split_ggl import build_distance_interp, compute_sigma_crit_inv

R2_SRC = "/project/6001537/cmurray/holiday_watershed/narcissus-river2/src"
if R2_SRC not in sys.path:
    sys.path.insert(0, R2_SRC)

import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from narcissus import theory as narc_theory  # noqa: E402

LSX_NZ_DIR = Path("/project/6001537/cdaley/3x2pt-first/lens/products")
LENS_BINS_JSON = Path("/project/6001537/cdaley/3x2pt-first/lens/lens_bins.json")

# Planck18 flat LCDM (matching UNIONS River 4 analysis_cosmology.json)
OM_M = 0.3153
OM_B = 0.0493
H_VAL = 0.6736
N_S = 0.9649
SIGMA_8 = 0.8111
C_KMS = 299792.458
C1_RHO_CRIT = 0.0134
ARCMIN_TO_RAD = math.pi / (180.0 * 60.0)


def load_lens_nz_and_bias() -> tuple[list[tuple[np.ndarray, np.ndarray, float]], list[float]]:
    meta = json.loads(LENS_BINS_JSON.read_text())
    nz_list = []
    b_list = []
    for k in range(1, 6):
        d = np.load(LSX_NZ_DIR / f"nz_lens_L{k}.npz")
        zm = np.asarray(d["z_mid"], dtype=np.float64)
        nz = np.asarray(d["n_photoz_fit"] if "n_photoz_fit" in d else d["n"], dtype=np.float64)
        nz = np.maximum(nz, 0.0)
        nz /= max(float(np.trapezoid(nz, zm)), 1e-30)
        z_mean = float(np.trapezoid(zm * nz, zm))
        nz_list.append((zm, nz, z_mean))
        b_list.append(float(meta["bins"][f"L{k}"]["bias"]["wtheta_linear"][0]))
    return nz_list, b_list


class NLATemplateEngine:
    """Fast Limber + Halofit NLA gamma_t_IA(theta) template engine for unit Delta A_1 = +1."""

    def __init__(self) -> None:
        self.cosmo = narc_theory.Cosmology(
            omega_m=OM_M,
            omega_b=OM_B,
            h=H_VAL,
            n_s=N_S,
            sigma_8=SIGMA_8,
            A_s=None,
            w0=-1.0,
            m_nu=0.06,
        )
        # Background grids in z
        self.z_grid = np.linspace(0.005, 2.0, 200)
        ez = np.sqrt(OM_M * (1.0 + self.z_grid) ** 3 + (1.0 - OM_M))
        self.h_over_c = (H_VAL * 100.0 / C_KMS) * ez  # Mpc^-1
        self.chi = cumulative_trapezoid(1.0 / self.h_over_c, self.z_grid, initial=0.0)
        # Ensure chi[0] > 0
        self.chi[0] = (C_KMS / (H_VAL * 100.0)) * self.z_grid[0]
        # Linear growth factor D(z) normalized to D(0) = 1
        self.growth = np.asarray(
            narc_theory.linear_growth(self.cosmo, jnp.asarray(self.z_grid), normalized=True),
            dtype=np.float64,
        )

        # Precompute P_nl(k, z) on a log-spaced (k, z) grid, then interpolate to k=(ell+0.5)/chi(z)
        self.ell = np.geomspace(10.0, 20000.0, 220)
        k_grid = np.geomspace(1e-4, 50.0, 260)
        log_k_grid = np.log(k_grid)
        # nonlinear_matter_power returns shape (n_z, n_k) in Mpc^3 for k in Mpc^-1
        p_zk = np.asarray(
            narc_theory.nonlinear_matter_power(
                self.cosmo, jnp.asarray(k_grid), jnp.asarray(self.z_grid), nonlinear=True
            ),
            dtype=np.float64,
        )
        log_p_zk = np.log(np.maximum(p_zk, 1e-30))
        p_nl = np.zeros((len(self.ell), len(self.z_grid)), dtype=np.float64)
        for iz in range(len(self.z_grid)):
            k_req = np.clip((self.ell + 0.5) / self.chi[iz], k_grid[0], k_grid[-1])
            p_nl[:, iz] = np.exp(np.interp(np.log(k_req), log_k_grid, log_p_zk[iz]))
        self.p_nl = p_nl  # (n_ell, n_z), Mpc^3

    def chi_of_z(self, z_val: float) -> float:
        return float(np.interp(z_val, self.z_grid, self.chi))

    def template_gamma_t_ia(
        self,
        z_l: np.ndarray,
        nz_l: np.ndarray,
        b_g: float,
        z_s: np.ndarray,
        nz_s: np.ndarray,
        theta_arcmin: np.ndarray,
    ) -> np.ndarray:
        """Return positive NLA template T(theta) such that Delta gamma_t = +Delta A_1 * T(theta).

        Here Delta gamma_t = gamma_t(large) - gamma_t(small) and Delta A_1 = A_1(small) - A_1(large).
        """
        nl_g = np.interp(self.z_grid, z_l, nz_l, left=0.0, right=0.0)
        ns_g = np.interp(self.z_grid, z_s, nz_s, left=0.0, right=0.0)
        # Limber kernel: b_g * C1*rho_crit * Om_m * (H/c) * n_L(z) * n_S(z) / (D(z) * chi(z)^2)
        pref = b_g * C1_RHO_CRIT * OM_M
        kern = pref * self.h_over_c * nl_g * ns_g / (self.growth * self.chi**2)  # (n_z,)
        # C_ell for unit +Delta A_1
        c_ell = np.trapezoid(self.p_nl * kern[None, :], self.z_grid, axis=1)  # (n_ell,)
        # Hankel transform: int (ell d_ell / 2pi) J_2(ell * theta) C_ell
        theta_rad = theta_arcmin * ARCMIN_TO_RAD
        ln_ell = np.log(self.ell)
        out = np.zeros(len(theta_rad), dtype=np.float64)
        for it, th in enumerate(theta_rad):
            integrand = (self.ell**2 / (2.0 * math.pi)) * jv(2, self.ell * th) * c_ell
            out[it] = float(np.trapezoid(integrand, ln_ell))
        return out


def active_jk_rows(jk_arr: np.ndarray) -> np.ndarray:
    """Filter out empty footprint patches whose leave-one-out vector is identically constant."""
    # Empty patches leave the statistic identical to the full-sample value (zero deviation from mode)
    med = np.median(jk_arr, axis=0, keepdims=True)
    # Use tiny tolerance relative to typical patch scatter
    scale = max(float(np.std(jk_arr)), 1e-30)
    dev = np.max(np.abs(jk_arr - med), axis=1)
    # An empty patch has exact duplicate rows; detect exact duplicates at the full-sample value
    # Better: count how many rows are identical to each other within 1e-13 * scale
    ref = jk_arr[0]
    # Find the row that repeats most (if empty patches exist, they all have identical vectors)
    active = np.ones(jk_arr.shape[0], dtype=bool)
    for p in range(jk_arr.shape[0]):
        same = np.all(np.abs(jk_arr - jk_arr[p : p + 1]) <= 1e-12 * scale, axis=1)
        if int(same.sum()) >= 3:
            active[same] = False
            break
    if int(active.sum()) < 20:
        return jk_arr
    return jk_arr[active]


def jk_cov(jk_arr: np.ndarray) -> tuple[np.ndarray, int]:
    """Jackknife covariance matrix from (npatch, ndata) leave-one-out array (excluding empty patches)."""
    jk_act = active_jk_rows(jk_arr)
    npatch_eff = jk_act.shape[0]
    mean = np.mean(jk_act, axis=0, keepdims=True)
    diff = jk_act - mean
    return ((npatch_eff - 1.0) / npatch_eff) * (diff.T @ diff), npatch_eff


def hartlap_inv(cov: np.ndarray, npatch: int) -> tuple[np.ndarray, float]:
    """Invert covariance with Hartlap (2007) debiasing factor."""
    nd = cov.shape[0]
    if nd == 0:
        return np.zeros((0, 0)), 1.0
    if nd >= npatch - 3:
        raise ValueError(f"nd={nd} too large for npatch={npatch}")
    fh = (npatch - nd - 2.0) / (npatch - 1.0)
    inv_c = fh * np.linalg.inv(cov)
    return inv_c, fh


def null_test_stats(y: np.ndarray, y_jk: np.ndarray) -> dict:
    """Compute full-covariance null chi2, dof, PTE, and mean/sigma."""
    nd = y_jk.shape[1]
    cov, npatch_eff = jk_cov(y_jk)
    inv_c, fh = hartlap_inv(cov, npatch_eff)
    chi2 = float(y @ inv_c @ y)
    pte = float(chi2_dist.sf(chi2, nd))
    # Constant-amplitude GLS fit
    ones = np.ones(nd)
    denom = float(ones @ inv_c @ ones)
    amp = float((ones @ inv_c @ y) / denom)
    err = float(1.0 / math.sqrt(max(denom, 1e-30)))
    return {
        "nd": int(nd),
        "npatch_eff": int(npatch_eff),
        "chi2": chi2,
        "chi2_red": chi2 / max(nd, 1),
        "pte": pte,
        "hartlap": fh,
        "const_mean": amp,
        "const_err": err,
        "const_snr": amp / err if err > 0 else 0.0,
    }


def gls_template_fit(y: np.ndarray, y_jk: np.ndarray, tmpl: np.ndarray) -> dict:
    """Fit y = A * tmpl with full Hartlap-corrected jackknife covariance."""
    nd = y_jk.shape[1]
    cov, npatch_eff = jk_cov(y_jk)
    inv_c, fh = hartlap_inv(cov, npatch_eff)
    denom = float(tmpl @ inv_c @ tmpl)
    if denom <= 1e-30:
        return {"nd": int(nd), "delta_A1": float("nan"), "sigma_A1": float("nan"), "snr": 0.0}
    amp = float((tmpl @ inv_c @ y) / denom)
    err = float(1.0 / math.sqrt(denom))
    resid = y - amp * tmpl
    chi2_null = float(y @ inv_c @ y)
    chi2_fit = float(resid @ inv_c @ resid)
    return {
        "nd": int(nd),
        "npatch_eff": int(npatch_eff),
        "hartlap": fh,
        "delta_A1": amp,
        "sigma_A1": err,
        "snr": amp / err,
        "chi2_null": chi2_null,
        "pte_null": float(chi2_dist.sf(chi2_null, nd)),
        "chi2_fit": chi2_fit,
        "pte_fit": float(chi2_dist.sf(chi2_fit, max(nd - 1, 1))),
        "delta_chi2": chi2_null - chi2_fit,
    }


def combine_block_fits(fits: list[dict]) -> dict:
    """Inverse-variance combine independent/per-pair Delta A_1 estimates."""
    vals = np.array([f["delta_A1"] for f in fits if np.isfinite(f.get("delta_A1", np.nan)) and f.get("sigma_A1", 0) > 0])
    errs = np.array([f["sigma_A1"] for f in fits if np.isfinite(f.get("delta_A1", np.nan)) and f.get("sigma_A1", 0) > 0])
    if len(vals) == 0:
        return {"delta_A1": float("nan"), "sigma_A1": float("nan"), "snr": 0.0}
    ivar = 1.0 / errs**2
    mean = float(np.sum(ivar * vals) / np.sum(ivar))
    err = float(1.0 / math.sqrt(np.sum(ivar)))
    return {"delta_A1": mean, "sigma_A1": err, "snr": mean / err}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("/project/6001537/cmurray/unions_size_split_ia/results"),
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=Path("/project/6001537/cmurray/unions_size_split_ia/figures"),
    )
    args = parser.parse_args()
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    diag = json.loads((args.results_dir / "size_split_diagnostics.json").read_text())
    meas = np.load(args.results_dir / "size_split_measurements.npz")
    z_hist_mid = meas["z_hist_mid"]
    lens_nz, lens_bias = load_lens_nz_and_bias()

    print("Building NLA Halofit template engine...", flush=True)
    engine = NLATemplateEngine()
    theta = meas["blue_re46__theta_arcmin"]
    npatch = meas["blue_re46__dgt_zcorr_jk"].shape[2]
    nb = len(theta)

    # Physical scale r_p [Mpc/h] at each lens bin mean redshift
    rp_mpch = np.zeros((5, nb), dtype=np.float64)
    for k in range(5):
        chi_l_mpch = engine.chi_of_z(lens_nz[k][2]) * H_VAL
        rp_mpch[k] = chi_l_mpch * (theta * ARCMIN_TO_RAD)

    summary: dict = {
        "theta_arcmin": theta.tolist(),
        "rp_mpch_by_lens": rp_mpch.tolist(),
        "npatch": int(npatch),
        "gt_sign_L1S4_positive": bool(meas["blue_re46__gt_sign_L1S4_positive"]),
        "alignment": diag["alignment"],
        "bg_calibration_check": {},
        "null_tests_gx": {},
        "tomo_suites": {},
        "direct_suites": {},
    }

    # 1) Background IA-free empirical calibration check on (L1,S4), (L2,S4), (L1,S3)
    bg_pairs = [(0, 3, "L1xS4"), (1, 3, "L2xS4"), (0, 2, "L1xS3")]
    for suite in ["blue_re46", "blue_med50", "blue_re46_zmatch", "all_re46", "red_med50"]:
        bg_res = {}
        alphas = np.array(diag["suites"][suite]["alpha_lensing_ratio"])
        for k, j, name in bg_pairs:
            # Ratio gamma_t^lg / gamma_t^sm on scales where S/N is highest (theta in [5, 100] arcmin)
            m_th = (theta >= 5.0) & (theta <= 100.0)
            r_arr = meas[f"{suite}__ratio_gt"][k, j][m_th]
            r_jk = meas[f"{suite}__ratio_gt_jk"][k, j][:, m_th]
            ok = np.isfinite(r_arr) & np.all(np.isfinite(r_jk), axis=0)
            if ok.sum() >= 2:
                cov_r, np_r = jk_cov(r_jk[:, ok])
                inv_r, _ = hartlap_inv(cov_r, np_r)
                ones = np.ones(int(ok.sum()))
                denom = float(ones @ inv_r @ ones)
                r_mean = float((ones @ inv_r @ r_arr[ok]) / denom)
                r_err = float(1.0 / math.sqrt(denom))
            else:
                r_mean, r_err = float("nan"), float("nan")
            dgt_z = meas[f"{suite}__dgt_zcorr"][k, j]
            dgt_z_jk = meas[f"{suite}__dgt_zcorr_jk"][k, j]
            bg_res[name] = {
                "alpha_z_pred": float(alphas[k, j]),
                "ratio_gt_meas": r_mean,
                "ratio_gt_err": r_err,
                "resid_delta_m": float(r_mean / alphas[k, j] - 1.0) if np.isfinite(r_mean) else float("nan"),
                "resid_delta_m_err": float(r_err / alphas[k, j]) if np.isfinite(r_err) else float("nan"),
                "dgt_zcorr_null": null_test_stats(dgt_z, dgt_z_jk),
            }
        summary["bg_calibration_check"][suite] = bg_res

    # Also check blue_bg_zmatch direct background control
    bg_dir_res = {}
    for k in range(5):
        m_th = (theta >= 5.0) & (theta <= 100.0)
        r_arr = meas["blue_bg_zmatch__ratio_gt"][k][m_th]
        r_jk = meas["blue_bg_zmatch__ratio_gt_jk"][k][:, m_th]
        ok = np.isfinite(r_arr) & np.all(np.isfinite(r_jk), axis=0)
        if ok.sum() >= 2:
            cov_r, np_r = jk_cov(r_jk[:, ok])
            inv_r, _ = hartlap_inv(cov_r, np_r)
            ones = np.ones(int(ok.sum()))
            denom = float(ones @ inv_r @ ones)
            r_mean = float((ones @ inv_r @ r_arr[ok]) / denom)
            r_err = float(1.0 / math.sqrt(denom))
        else:
            r_mean, r_err = float("nan"), float("nan")
        alpha_k = float(diag["suites"]["blue_bg_zmatch"]["bins"][f"L{k+1}"]["alpha_lensing_ratio"])
        bg_dir_res[f"L{k+1}"] = {
            "alpha_z_pred": alpha_k,
            "ratio_gt_meas": r_mean,
            "ratio_gt_err": r_err,
            "resid_delta_m": float(r_mean / alpha_k - 1.0) if np.isfinite(r_mean) else float("nan"),
            "resid_delta_m_err": float(r_err / alpha_k) if np.isfinite(r_err) else float("nan"),
            "dgt_zcorr_null": null_test_stats(
                meas["blue_bg_zmatch__dgt_zcorr"][k],
                meas["blue_bg_zmatch__dgt_zcorr_jk"][k],
            ),
        }
    summary["bg_calibration_check"]["blue_bg_zmatch"] = bg_dir_res

    # 2) Tomographic suites: NLA templates, gamma_x null tests, and Delta A_1 fits
    # Overlapping lens-source pairs where NLA template is non-trivial:
    # Check all 20 pairs, and build a joint full-covariance vector across the key overlapping pairs!
    scale_cuts = {"all": 0.0, "rp_gt_2": 2.0, "rp_gt_6": 6.0}
    tomo_templates: dict[str, np.ndarray] = {}

    for suite in ["blue_re46", "blue_med50", "blue_re46_zmatch", "all_re46", "red_med50"]:
        tmpl_arr = np.zeros((5, 4, nb), dtype=np.float64)
        for j in range(4):
            # Average normalized p(z) of small and large for the overlap integral
            pz_avg = 0.5 * (meas[f"{suite}_S{j+1}_pz_sm"] + meas[f"{suite}_S{j+1}_pz_lg"])
            pz_avg /= max(float(np.trapezoid(pz_avg, z_hist_mid)), 1e-30)
            for k in range(5):
                zl, nzl, _ = lens_nz[k]
                tmpl_arr[k, j] = engine.template_gamma_t_ia(zl, nzl, lens_bias[k], z_hist_mid, pz_avg, theta)
        tomo_templates[suite] = tmpl_arr

        # Cross-component null tests per lens bin (pooled over 4 source bins? Check per-pair + median PTE)
        gx_pvals = []
        dgx_pvals = []
        for k in range(5):
            for j in range(4):
                gx_pvals.append(null_test_stats(meas[f"{suite}__gx_lg"][k, j], meas[f"{suite}__gx_lg_jk"][k, j])["pte"])
                dgx_pvals.append(null_test_stats(meas[f"{suite}__dgx"][k, j], meas[f"{suite}__dgx_jk"][k, j])["pte"])
        summary["null_tests_gx"][suite] = {
            "gx_lg_pte_min": float(np.min(gx_pvals)),
            "gx_lg_pte_median": float(np.median(gx_pvals)),
            "dgx_pte_min": float(np.min(dgx_pvals)),
            "dgx_pte_median": float(np.median(dgx_pvals)),
        }

        # Fits for Delta A_1 using dgt_zcorr, dgt_raw, dgt_boost
        # Key overlapping pairs with strongest IA signal:
        # (L1,S1), (L2,S1), (L3,S1), (L3,S2), (L4,S1), (L4,S2), (L4,S3), (L5,S2), (L5,S3)
        # To keep N_d << N_jk=100 for exact full cross-pair jackknife covariance, we ALSO compute:
        # (a) per-source-bin joint fit across its overlapping lens bins (compressed to 4-6 radial bins if needed)
        # (b) global joint full-covariance fit on the top 6 overlapping pairs compressed to 6 radial bins (N_d = 36 << 100!)
        suite_out: dict = {}
        for variant in ["dgt_zcorr", "dgt_raw", "dgt_boost"]:
            var_out: dict = {}
            for sc_name, rp_min in scale_cuts.items():
                # Per-pair fits (all 20 pairs where template max > 1e-5)
                pair_fits = {}
                for k in range(5):
                    m_sc = rp_mpch[k] >= rp_min
                    if m_sc.sum() < 2:
                        continue
                    for j in range(4):
                        if np.max(np.abs(tmpl_arr[k, j, m_sc])) < 2e-5:
                            continue
                        pair_fits[f"L{k+1}xS{j+1}"] = gls_template_fit(
                            meas[f"{suite}__{variant}"][k, j][m_sc],
                            meas[f"{suite}__{variant}_jk"][k, j][:, m_sc],
                            tmpl_arr[k, j][m_sc],
                        )
                # Global FULL-COVARIANCE fit across the 6 strongest overlapping pairs
                # (L2xS1, L3xS1, L3xS2, L4xS2, L5xS2, L5xS3) using paired-averaged radial bins (6 bins -> N_d <= 36)
                top_pairs = [(1, 0), (2, 0), (2, 1), (3, 1), (4, 1), (4, 2)]
                y_list, yjk_list, t_list = [], [], []
                for k, j in top_pairs:
                    # Pair-average adjacent theta bins (12 -> 6) so N_d <= 36 << npatch=100
                    y6 = 0.5 * (meas[f"{suite}__{variant}"][k, j, 0::2] + meas[f"{suite}__{variant}"][k, j, 1::2])
                    yjk6 = 0.5 * (
                        meas[f"{suite}__{variant}_jk"][k, j, :, 0::2]
                        + meas[f"{suite}__{variant}_jk"][k, j, :, 1::2]
                    )
                    t6 = 0.5 * (tmpl_arr[k, j, 0::2] + tmpl_arr[k, j, 1::2])
                    rp6 = 0.5 * (rp_mpch[k, 0::2] + rp_mpch[k, 1::2])
                    m6 = rp6 >= rp_min
                    if m6.sum() > 0:
                        y_list.append(y6[m6])
                        yjk_list.append(yjk6[:, m6])
                        t_list.append(t6[m6])
                y_all = np.concatenate(y_list)
                yjk_all = np.concatenate(yjk_list, axis=1)
                t_all = np.concatenate(t_list)
                joint_fit = gls_template_fit(y_all, yjk_all, t_all)

                # Per-source-bin full-covariance fit (S1: L1-L4, S2: L3-L5, S3: L4-L5)
                per_sbin = {}
                sbin_pairs = {
                    "S1": [(0, 0), (1, 0), (2, 0), (3, 0)],
                    "S2": [(2, 1), (3, 1), (4, 1)],
                    "S3": [(3, 2), (4, 2)],
                }
                for sb_name, plist in sbin_pairs.items():
                    yl, yjkl, tl = [], [], []
                    for k, j in plist:
                        y6 = 0.5 * (meas[f"{suite}__{variant}"][k, j, 0::2] + meas[f"{suite}__{variant}"][k, j, 1::2])
                        yjk6 = 0.5 * (
                            meas[f"{suite}__{variant}_jk"][k, j, :, 0::2]
                            + meas[f"{suite}__{variant}_jk"][k, j, :, 1::2]
                        )
                        t6 = 0.5 * (tmpl_arr[k, j, 0::2] + tmpl_arr[k, j, 1::2])
                        rp6 = 0.5 * (rp_mpch[k, 0::2] + rp_mpch[k, 1::2])
                        m6 = rp6 >= rp_min
                        if m6.sum() > 0:
                            yl.append(y6[m6])
                            yjkl.append(yjk6[:, m6])
                            tl.append(t6[m6])
                    if yl:
                        per_sbin[sb_name] = gls_template_fit(
                            np.concatenate(yl), np.concatenate(yjkl, axis=1), np.concatenate(tl)
                        )

                var_out[sc_name] = {
                    "joint_fullcov": joint_fit,
                    "per_source_bin": per_sbin,
                    "per_pair": pair_fits,
                }
            suite_out[variant] = var_out
        summary["tomo_suites"][suite] = suite_out

    # 3) Direct photometric-overlap suite (`blue_overlap_zmatch`) and paired background (`blue_bg_zmatch`)
    direct_templates = {}
    for label_f in ["blue_overlap_zmatch", "blue_bg_zmatch"]:
        tmpl_f = np.zeros((5, nb), dtype=np.float64)
        for k in range(5):
            zl, nzl, _ = lens_nz[k]
            pz_avg = 0.5 * (meas[f"{label_f}_L{k+1}_pz_sm"] + meas[f"{label_f}_L{k+1}_pz_lg"])
            pz_avg /= max(float(np.trapezoid(pz_avg, z_hist_mid)), 1e-30)
            tmpl_f[k] = engine.template_gamma_t_ia(zl, nzl, lens_bias[k], z_hist_mid, pz_avg, theta)
        direct_templates[label_f] = tmpl_f

        # gamma_x null test
        gx_p = [null_test_stats(meas[f"{label_f}__dgx"][k], meas[f"{label_f}__dgx_jk"][k])["pte"] for k in range(5)]
        summary["null_tests_gx"][label_f] = {
            "dgx_pte_min": float(np.min(gx_p)),
            "dgx_pte_median": float(np.median(gx_p)),
        }

        f_out = {}
        for variant in ["dgt_zcorr", "dgt_raw", "dgt_boost"]:
            v_out = {}
            for sc_name, rp_min in scale_cuts.items():
                per_l = {}
                yl, yjkl, tl = [], [], []
                for k in range(5):
                    m_sc = rp_mpch[k] >= rp_min
                    if m_sc.sum() >= 2:
                        if label_f == "blue_overlap_zmatch":
                            per_l[f"L{k+1}"] = gls_template_fit(
                                meas[f"{label_f}__{variant}"][k][m_sc],
                                meas[f"{label_f}__{variant}_jk"][k][:, m_sc],
                                tmpl_f[k][m_sc],
                            )
                        else:
                            per_l[f"L{k+1}"] = null_test_stats(
                                meas[f"{label_f}__{variant}"][k][m_sc],
                                meas[f"{label_f}__{variant}_jk"][k][:, m_sc],
                            )
                    # 6-bin compressed for full-cov joint across all 5 lens bins (N_d <= 30 << 100)
                    y6 = 0.5 * (meas[f"{label_f}__{variant}"][k, 0::2] + meas[f"{label_f}__{variant}"][k, 1::2])
                    yjk6 = 0.5 * (
                        meas[f"{label_f}__{variant}_jk"][k, :, 0::2]
                        + meas[f"{label_f}__{variant}_jk"][k, :, 1::2]
                    )
                    t6 = 0.5 * (tmpl_f[k, 0::2] + tmpl_f[k, 1::2])
                    rp6 = 0.5 * (rp_mpch[k, 0::2] + rp_mpch[k, 1::2])
                    m6 = rp6 >= rp_min
                    if m6.sum() > 0:
                        yl.append(y6[m6])
                        yjkl.append(yjk6[:, m6])
                        tl.append(t6[m6])
                y_all = np.concatenate(yl)
                yjk_all = np.concatenate(yjkl, axis=1)
                t_all = np.concatenate(tl)
                joint_res = (
                    gls_template_fit(y_all, yjk_all, t_all)
                    if label_f == "blue_overlap_zmatch"
                    else null_test_stats(y_all, yjk_all)
                )
                v_out[sc_name] = {"joint_fullcov": joint_res, "per_lens_bin": per_l}
            f_out[variant] = v_out
        summary["direct_suites"][label_f] = f_out

    # 4) Empirically background-subtracted CLEAN IA estimator:
    #    Delta gamma_t^clean(theta) = Delta gamma_t^overlap(theta) - mult * kappa_k * Delta gamma_t^bg(theta)
    #    where kappa_k = <Sigma_crit^-1>_overlap / <Sigma_crit^-1>_bg cancels ANY constant size-dependent Delta m!
    z_grid_d, chi_grid_d, _ = build_distance_interp()
    kappas_direct = np.zeros(5, dtype=np.float64)
    for k in range(5):
        zl, nzl, _ = lens_nz[k]
        pz_ov = 0.5 * (meas[f"blue_overlap_zmatch_L{k+1}_pz_sm"] + meas[f"blue_overlap_zmatch_L{k+1}_pz_lg"])
        pz_ov /= max(float(np.trapezoid(pz_ov, z_hist_mid)), 1e-30)
        pz_bg = 0.5 * (meas[f"blue_bg_zmatch_L{k+1}_pz_sm"] + meas[f"blue_bg_zmatch_L{k+1}_pz_lg"])
        pz_bg /= max(float(np.trapezoid(pz_bg, z_hist_mid)), 1e-30)
        k_ov = compute_sigma_crit_inv(zl, nzl, z_hist_mid, pz_ov, z_grid_d, chi_grid_d)
        k_bg = compute_sigma_crit_inv(zl, nzl, z_hist_mid, pz_bg, z_grid_d, chi_grid_d)
        kappas_direct[k] = k_ov / max(k_bg, 1e-30)

    clean_out: dict = {"kappa_ov_over_bg": kappas_direct.tolist()}
    for mult, m_key in [(1.0, "bgsub_1x"), (2.0, "bgsub_2x")]:
        m_res = {}
        for sc_name, rp_min in scale_cuts.items():
            per_l = {}
            yl, yjkl, tl = [], [], []
            for k in range(5):
                y_c = meas["blue_overlap_zmatch__dgt_zcorr"][k] - mult * kappas_direct[k] * meas["blue_bg_zmatch__dgt_zcorr"][k]
                yjk_c = meas["blue_overlap_zmatch__dgt_zcorr_jk"][k] - mult * kappas_direct[k] * meas["blue_bg_zmatch__dgt_zcorr_jk"][k]
                m_sc = rp_mpch[k] >= rp_min
                if m_sc.sum() >= 2:
                    per_l[f"L{k+1}"] = gls_template_fit(y_c[m_sc], yjk_c[:, m_sc], direct_templates["blue_overlap_zmatch"][k][m_sc])
                y6 = 0.5 * (y_c[0::2] + y_c[1::2])
                yjk6 = 0.5 * (yjk_c[:, 0::2] + yjk_c[:, 1::2])
                t6 = 0.5 * (direct_templates["blue_overlap_zmatch"][k, 0::2] + direct_templates["blue_overlap_zmatch"][k, 1::2])
                rp6 = 0.5 * (rp_mpch[k, 0::2] + rp_mpch[k, 1::2])
                m6 = rp6 >= rp_min
                if m6.sum() > 0:
                    yl.append(y6[m6])
                    yjkl.append(yjk6[:, m6])
                    tl.append(t6[m6])
            m_res[sc_name] = {
                "joint_fullcov": gls_template_fit(np.concatenate(yl), np.concatenate(yjkl, axis=1), np.concatenate(tl)),
                "per_lens_bin": per_l,
            }
        clean_out[m_key] = m_res
    summary["clean_bgsub_overlap"] = clean_out

    # Also compute background-subtracted tomographic blue_re46_zmatch using blue_bg_zmatch
    tomo_bgsub = {}
    for sc_name, rp_min in scale_cuts.items():
        top_pairs = [(1, 0), (2, 0), (2, 1), (3, 1), (4, 1), (4, 2)]
        yl, yjkl, tl = [], [], []
        for k, j in top_pairs:
            zl, nzl, _ = lens_nz[k]
            pz_s = 0.5 * (meas[f"blue_re46_zmatch_S{j+1}_pz_sm"] + meas[f"blue_re46_zmatch_S{j+1}_pz_lg"])
            pz_s /= max(float(np.trapezoid(pz_s, z_hist_mid)), 1e-30)
            pz_bg = 0.5 * (meas[f"blue_bg_zmatch_L{k+1}_pz_sm"] + meas[f"blue_bg_zmatch_L{k+1}_pz_lg"])
            pz_bg /= max(float(np.trapezoid(pz_bg, z_hist_mid)), 1e-30)
            kap_kj = compute_sigma_crit_inv(zl, nzl, z_hist_mid, pz_s, z_grid_d, chi_grid_d) / max(
                compute_sigma_crit_inv(zl, nzl, z_hist_mid, pz_bg, z_grid_d, chi_grid_d), 1e-30
            )
            y_c = meas["blue_re46_zmatch__dgt_zcorr"][k, j] - kap_kj * meas["blue_bg_zmatch__dgt_zcorr"][k]
            yjk_c = meas["blue_re46_zmatch__dgt_zcorr_jk"][k, j] - kap_kj * meas["blue_bg_zmatch__dgt_zcorr_jk"][k]
            y6 = 0.5 * (y_c[0::2] + y_c[1::2])
            yjk6 = 0.5 * (yjk_c[:, 0::2] + yjk_c[:, 1::2])
            t6 = 0.5 * (tomo_templates["blue_re46_zmatch"][k, j, 0::2] + tomo_templates["blue_re46_zmatch"][k, j, 1::2])
            rp6 = 0.5 * (rp_mpch[k, 0::2] + rp_mpch[k, 1::2])
            m6 = rp6 >= rp_min
            if m6.sum() > 0:
                yl.append(y6[m6])
                yjkl.append(yjk6[:, m6])
                tl.append(t6[m6])
        tomo_bgsub[sc_name] = gls_template_fit(np.concatenate(yl), np.concatenate(yjkl, axis=1), np.concatenate(tl))
    summary["clean_bgsub_tomo_blue_re46_zmatch"] = tomo_bgsub

    out_summary = args.results_dir / "size_split_analysis_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_summary}", flush=True)

    # Print crisp terminal summary
    print("\n=== HEADLINE SUMMARY (STRICTLY BLINDED) ===")
    print(f"Sign check (L1xS4 gamma_t > 0): {summary['gt_sign_L1S4_positive']}")
    print("\n--- Empirical Background Calibration (IA-free pairs) ---")
    for s in ["blue_re46", "blue_re46_zmatch", "all_re46", "red_med50"]:
        r14 = summary["bg_calibration_check"][s]["L1xS4"]
        r24 = summary["bg_calibration_check"][s]["L2xS4"]
        print(
            f"  {s:18s} | L1xS4 resid dm={r14['resid_delta_m']:+.4f}+/-{r14['resid_delta_m_err']:.4f} "
            f"(null PTE={r14['dgt_zcorr_null']['pte']:.3f}) | "
            f"L2xS4 resid dm={r24['resid_delta_m']:+.4f}+/-{r24['resid_delta_m_err']:.4f}"
        )

    print("\n--- Fitted Delta A_1 = A_1(small) - A_1(large) [Wave 2 theory predicts ~ +1.5 for blue!] ---")
    for sc in ["all", "rp_gt_2", "rp_gt_6"]:
        print(f"  Scale cut: {sc}")
        for s in ["blue_re46", "blue_med50", "blue_re46_zmatch", "all_re46", "red_med50"]:
            jf = summary["tomo_suites"][s]["dgt_zcorr"][sc]["joint_fullcov"]
            print(
                f"    {s:18s}: Delta A_1 = {jf['delta_A1']:+.3f} +/- {jf['sigma_A1']:.3f} "
                f"({jf['snr']:+.2f} sigma, null PTE={jf['pte_null']:.3g}, fit PTE={jf['pte_fit']:.3g})"
            )
        ov = summary["direct_suites"]["blue_overlap_zmatch"]["dgt_zcorr"][sc]["joint_fullcov"]
        bg = summary["direct_suites"]["blue_bg_zmatch"]["dgt_zcorr"][sc]["joint_fullcov"]
        print(
            f"    {'blue_overlap_zm':18s}: Delta A_1 = {ov['delta_A1']:+.3f} +/- {ov['sigma_A1']:.3f} "
            f"({ov['snr']:+.2f} sigma, null PTE={ov['pte_null']:.3g}, fit PTE={ov['pte_fit']:.3g})"
        )
        print(
            f"    {'blue_bg_zm (null)':18s}: null chi2/dof = {bg['chi2']:.1f}/{bg['nd']} (PTE={bg['pte']:.3g})"
        )
        cl1 = summary["clean_bgsub_overlap"]["bgsub_1x"][sc]["joint_fullcov"]
        cl2 = summary["clean_bgsub_overlap"]["bgsub_2x"][sc]["joint_fullcov"]
        clt = summary["clean_bgsub_tomo_blue_re46_zmatch"][sc]
        print(
            f"    {'CLEAN ov (1x bg)':18s}: Delta A_1 = {cl1['delta_A1']:+.3f} +/- {cl1['sigma_A1']:.3f} "
            f"({cl1['snr']:+.2f} sigma, null PTE={cl1['pte_null']:.3g}, fit PTE={cl1['pte_fit']:.3g})"
        )
        print(
            f"    {'CLEAN ov (2x bg)':18s}: Delta A_1 = {cl2['delta_A1']:+.3f} +/- {cl2['sigma_A1']:.3f} "
            f"({cl2['snr']:+.2f} sigma, null PTE={cl2['pte_null']:.3g}, fit PTE={cl2['pte_fit']:.3g})"
        )
        print(
            f"    {'CLEAN tomo bgsub':18s}: Delta A_1 = {clt['delta_A1']:+.3f} +/- {clt['sigma_A1']:.3f} "
            f"({clt['snr']:+.2f} sigma, null PTE={clt['pte_null']:.3g}, fit PTE={clt['pte_fit']:.3g})"
        )

    # =========================================================================
    # FIGURES (strictly blinded: zero raw individual gamma_t!)
    # =========================================================================
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: Sample diagnostics (p(Z_B) before/after z-matching, R_gamma, R_e medians)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    bins_x = np.arange(1, 5)
    # Panel A: R_e median & 16-84% vs 4.6 kpc crossing
    ax = axes[0, 0]
    for s_key, col, lbl, off in [
        ("blue_re46", "#1f77b4", "Blue (T_B > 1.7)", -0.12),
        ("red_med50", "#d62728", "Red (T_B <= 1.7)", +0.12),
    ]:
        meds, lo, hi = [], [], []
        for b in range(1, 5):
            bd = diag["suites"][s_key]["bins"][f"S{b}"]
            # Combined approx median from split + quantiles
            if s_key == "red_med50":
                meds.append(bd["split_kpc"])
                lo.append(bd["small"]["re_kpc_q16_50_84"][1])
                hi.append(bd["large"]["re_kpc_q16_50_84"][1])
            else:
                q_sm = bd["small"]["re_kpc_q16_50_84"][1]
                q_lg = bd["large"]["re_kpc_q16_50_84"][1]
                f_sm = bd["w_frac_small"]
                meds.append(f_sm * q_sm + (1 - f_sm) * q_lg)
                lo.append(q_sm)
                hi.append(q_lg)
        ax.errorbar(
            bins_x + off, meds, yerr=[np.array(meds) - np.array(lo), np.array(hi) - np.array(meds)],
            fmt="o-", color=col, capsize=4, label=lbl,
        )
    ax.axhline(4.6, color="k", ls="--", lw=1.5, label="LSx crossing $R_e = 4.6$ kpc")
    ax.set_xticks(bins_x, [f"S{b}" for b in bins_x])
    ax.set_ylabel(r"Effective radius $R_e$ [kpc]")
    ax.set_title("UNIONS v2.0.0 source physical sizes across bins")
    ax.legend(frameon=False)

    # Panel B: Metacal shear response <R_gamma> for small vs large
    ax = axes[0, 1]
    r_sm = [diag["suites"]["blue_re46"]["bins"][f"S{b}"]["small"]["R_gamma_mean"] for b in range(1, 5)]
    r_lg = [diag["suites"]["blue_re46"]["bins"][f"S{b}"]["large"]["R_gamma_mean"] for b in range(1, 5)]
    ax.plot(bins_x, r_sm, "s-", color="#2b83ba", label="Blue small ($R_e < 4.6$ kpc)")
    ax.plot(bins_x, r_lg, "o-", color="#abdda4", mfc="#1b7837", mec="#1b7837", label="Blue large ($R_e \\geq 4.6$ kpc)")
    ax.axhline(diag["constants"]["R_shear_global"], color="k", ls=":", label=f"Global $R_\\gamma$ ({diag['constants']['R_shear_global']:.3f})")
    ax.set_xticks(bins_x, [f"S{b}" for b in bins_x])
    ax.set_ylabel(r"Weighted mean metacal $\langle R_\gamma \rangle$")
    ax.set_title("Size-dependent metacal shear response (recalibrated per half)")
    ax.legend(frameon=False)

    # Panel C & D: p(Z_B) of small vs large before and after Z_B-matching (S1 & S2)
    for col_idx, (s_key, title) in enumerate([
        ("blue_re46", "Before $Z_B$-matching (raw $R_e=4.6$ kpc)"),
        ("blue_re46_zmatch", "After $Z_B$-matching (identical $p(Z_B)$)"),
    ]):
        ax = axes[1, col_idx]
        colors_b = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
        for b in range(1, 5):
            ax.plot(z_hist_mid, meas[f"{s_key}_S{b}_pz_sm"], "-", color=colors_b[b - 1], lw=1.5, label=f"S{b} small" if b <= 2 else None)
            ax.plot(z_hist_mid, meas[f"{s_key}_S{b}_pz_lg"], "--", color=colors_b[b - 1], lw=1.5, label=f"S{b} large" if b <= 2 else None)
        ax.set_xlim(0.0, 1.5)
        ax.set_xlabel(r"BPZ $Z_B$")
        ax.set_ylabel(r"$p(Z_B)$")
        ax.set_title(title)
        if col_idx == 0:
            ax.legend(frameon=False, ncol=2, fontsize=8)

    fig.suptitle("UNIONS v2.0.0 Blue-Source Size-Split Sample & Calibration Diagnostics", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(args.fig_dir / "fig1_sample_diagnostics.png", dpi=180)
    plt.close(fig)

    # Fig 2: 5x4 grid of strictly blinded Delta gamma_t(theta) for blue_re46_zmatch
    fig, axes = plt.subplots(5, 4, figsize=(15, 13), sharex=True)
    tmpl_zm = tomo_templates["blue_re46_zmatch"]
    for k in range(5):
        for j in range(4):
            ax = axes[k, j]
            y = meas["blue_re46_zmatch__dgt_zcorr"][k, j]
            yjk = meas["blue_re46_zmatch__dgt_zcorr_jk"][k, j]
            err = np.sqrt(np.diag(jk_cov(yjk)[0]))
            ax.axhline(0.0, color="k", lw=0.8, alpha=0.6)
            ax.errorbar(theta, y * 1e4, yerr=err * 1e4, fmt="o", ms=3.5, color="#1f77b4", capsize=2, label="Data" if (k == 0 and j == 0) else None)
            # Overlay Wave 2 NLA prediction Delta A_1 = +1.5
            ax.plot(theta, 1.5 * tmpl_zm[k, j] * 1e4, "-", color="#d62728", lw=1.5, label=r"NLA $\Delta A_1=+1.5$" if (k == 0 and j == 0) else None)
            # Shade r_p < 2 Mpc/h
            cut_th = theta[rp_mpch[k] < 2.0]
            if len(cut_th) > 0:
                ax.axvspan(theta[0] * 0.9, cut_th[-1], color="gray", alpha=0.12)
            ax.set_xscale("log")
            if k == 0:
                ax.set_title(f"Source S{j+1}")
            if j == 0:
                ax.set_ylabel(f"L{k+1} (z={lens_nz[k][2]:.2f})\n" + r"$\Delta\gamma_t \times 10^4$")
            if k == 4:
                ax.set_xlabel(r"$\theta$ [arcmin]")
            if (k, j) in [(0, 3), (1, 3), (0, 2)]:
                ax.text(0.05, 0.85, "BG null", transform=ax.transAxes, fontsize=8, color="#555555", fontweight="bold")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(
        r"Strictly Blinded $\Delta\gamma_t = \gamma_t(\mathrm{large}) - \alpha\gamma_t(\mathrm{small})$ — UNIONS Blue ($Z_B$-matched, $R_e=4.6$ kpc) $\times$ LSx",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(args.fig_dir / "fig2_size_split_dgt_tomo.png", dpi=180)
    plt.close(fig)

    # Fig 3: Killer summary — Direct overlap vs BG null + Delta A_1 comparison across suites + BG calibration
    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.0, 1.15], hspace=0.35, wspace=0.32)

    # Top row: Background-subtracted CLEAN overlap vs BG null across L1..L5
    for k in range(5):
        ax = fig.add_subplot(gs[0, k])
        y_ov = meas["blue_overlap_zmatch__dgt_zcorr"][k] - kappas_direct[k] * meas["blue_bg_zmatch__dgt_zcorr"][k]
        e_ov = np.sqrt(np.diag(jk_cov(meas["blue_overlap_zmatch__dgt_zcorr_jk"][k] - kappas_direct[k] * meas["blue_bg_zmatch__dgt_zcorr_jk"][k])[0]))
        y_bg = meas["blue_bg_zmatch__dgt_zcorr"][k]
        e_bg = np.sqrt(np.diag(jk_cov(meas["blue_bg_zmatch__dgt_zcorr_jk"][k])[0]))
        ax.axhline(0.0, color="k", lw=0.8)
        ax.errorbar(theta * 0.94, y_ov * 1e4, yerr=e_ov * 1e4, fmt="o", ms=4, color="#08519c", capsize=2, label="Clean overlap (BG-sub)" if k == 0 else None)
        ax.errorbar(theta * 1.06, (kappas_direct[k] * y_bg) * 1e4, yerr=(kappas_direct[k] * e_bg) * 1e4, fmt="s", ms=3.5, color="#7f7f7f", alpha=0.8, capsize=2, label=r"Scaled BG ($\kappa_k \Delta\gamma_t^{\rm bg}$)" if k == 0 else None)
        ax.plot(theta, 1.5 * direct_templates["blue_overlap_zmatch"][k] * 1e4, "-", color="#d62728", lw=1.5, label=r"Wave 2 NLA ($\Delta A_1=+1.5$)" if k == 0 else None)
        ax.plot(theta, clean_out["bgsub_1x"]["rp_gt_6"]["joint_fullcov"]["delta_A1"] * direct_templates["blue_overlap_zmatch"][k] * 1e4, "--", color="#08519c", lw=1.3, label=r"Best fit ($r_p>6$)" if k == 0 else None)
        ax.set_xscale("log")
        ax.set_title(f"LSx L{k+1} ($z={lens_nz[k][2]:.2f}$)")
        ax.set_xlabel(r"$\theta$ [arcmin]")
        if k == 0:
            ax.set_ylabel(r"$\Delta\gamma_t \times 10^4$")
            ax.legend(frameon=False, fontsize=7.0)

    # Bottom left (3 cols): Fitted Delta A_1 across suites (rp > 2 and rp > 6 Mpc/h)
    ax_a1 = fig.add_subplot(gs[1, :3])
    suite_rows = [
        ("Blue $R_e=4.6$ (tomo, $Z_B$-matched)", "tomo", "blue_re46_zmatch", "#2ca02c"),
        ("Blue $R_e=4.6$ (tomo, BG-subtracted)", "tomo_bgsub", "clean_bgsub_tomo_blue_re46_zmatch", "#006d2c"),
        ("Blue 50/50 median (tomo)", "tomo", "blue_med50", "#1f77b4"),
        ("All sources $R_e=4.6$ (tomo)", "tomo", "all_re46", "#ff7f0e"),
        ("Blue direct overlap (BG-sub, 1$\\times$)", "clean1", "bgsub_1x", "#08519c"),
        ("Blue direct overlap (BG-sub, 2$\\times$)", "clean2", "bgsub_2x", "#6baed6"),
    ]
    y_pos = np.arange(len(suite_rows))
    ax_a1.axvline(0.0, color="k", lw=1.0)
    ax_a1.axvspan(1.1, 1.9, color="#d62728", alpha=0.10, label=r"Wave 1/2 blue prediction ($\Delta A_1 \approx +1.5 \pm 0.4$)")
    ax_a1.axvline(1.5, color="#d62728", ls="--", lw=1.3)
    for idx_r, (lbl, kind, key, col) in enumerate(suite_rows):
        if kind == "tomo":
            f_rp2 = summary["tomo_suites"][key]["dgt_zcorr"]["rp_gt_2"]["joint_fullcov"]
            f_rp6 = summary["tomo_suites"][key]["dgt_zcorr"]["rp_gt_6"]["joint_fullcov"]
        elif kind == "tomo_bgsub":
            f_rp2 = summary[key]["rp_gt_2"]
            f_rp6 = summary[key]["rp_gt_6"]
        else:
            f_rp2 = summary["clean_bgsub_overlap"][key]["rp_gt_2"]["joint_fullcov"]
            f_rp6 = summary["clean_bgsub_overlap"][key]["rp_gt_6"]["joint_fullcov"]
        ax_a1.errorbar(f_rp2["delta_A1"], idx_r - 0.14, xerr=f_rp2["sigma_A1"], fmt="o", color=col, capsize=3, label="$r_p > 2\\,\\mathrm{Mpc}/h$" if idx_r == 0 else None)
        ax_a1.errorbar(f_rp6["delta_A1"], idx_r + 0.14, xerr=f_rp6["sigma_A1"], fmt="s", mfc="white", color=col, capsize=3, label="$r_p > 6\\,\\mathrm{Mpc}/h$" if idx_r == 0 else None)
    ax_a1.set_yticks(y_pos, [r[0] for r in suite_rows])
    ax_a1.invert_yaxis()
    ax_a1.set_xlabel(r"Fitted $\Delta A_1 \equiv A_1(\mathrm{small}) - A_1(\mathrm{large})$ (full JK covariance)")
    ax_a1.set_title("Blue-Source Size-Split IA Detection (Before & After Empirical BG Subtraction)")
    ax_a1.legend(frameon=False, fontsize=8, loc="lower right")

    # Bottom right (2 cols): Empirical background residual Delta m check
    ax_bg = fig.add_subplot(gs[1, 3:])
    bg_keys = ["blue_re46", "blue_med50", "blue_re46_zmatch", "all_re46", "red_med50"]
    bg_lbls = ["Blue 4.6", "Blue 50/50", "Blue $Z_B$-m", "All 4.6", "Red 50/50"]
    xb = np.arange(len(bg_keys))
    ax_bg.axhline(0.0, color="k", lw=1.0)
    for off, p_name, fmt, col in [(-0.12, "L1xS4", "o", "#1f77b4"), (+0.12, "L2xS4", "s", "#ff7f0e")]:
        vals = [summary["bg_calibration_check"][k][p_name]["resid_delta_m"] * 100.0 for k in bg_keys]
        errs = [summary["bg_calibration_check"][k][p_name]["resid_delta_m_err"] * 100.0 for k in bg_keys]
        ax_bg.errorbar(xb + off, vals, yerr=errs, fmt=fmt, color=col, capsize=3, label=p_name)
    ax_bg.set_xticks(xb, bg_lbls, rotation=20, ha="right")
    ax_bg.set_ylabel(r"Residual $\Delta m_{\rm bg} = (\gamma_t^{\rm lg}/\gamma_t^{\rm sm})/\alpha - 1$ [%]")
    ax_bg.set_title("IA-Free Background Calibration Check")
    ax_bg.legend(frameon=False, fontsize=8)

    fig.suptitle("UNIONS v2.0.0 × LSx v0.92 Real-Data Blue-Source IA Size-Split Test (Strictly Blinded)", fontsize=13, fontweight="bold")
    fig.savefig(args.fig_dir / "fig3_overlap_vs_bg_and_blue_vs_red.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 3 figures to {args.fig_dir}", flush=True)


if __name__ == "__main__":
    main()
