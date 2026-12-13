#!/usr/bin/env python
"""Truth-calibrated radial photo-z smearing check on real LSx v0.92 3D multipoles.

Strictly blinded for cosmology: never fits or exposes f, f*sigma8, or BAO alpha.
Instead:
  1. Calibrates the empirical radial error kernel p(Delta_chi) and exact Fourier
     damping kernel D_emp(k_par) = |<exp(i k_par Delta_chi)>|^2 from the 5.37M
     spectroscopic truth matches (`truth_matched.npz`), including bright vs faint
     splits and low-z DESI plume/shelf diagnostics.
  2. Predicts the photo-z damped quadrupole-to-monopole ratio P_2(k)/P_0(k) across
     a conservative fiducial beta = f/b envelope (beta in [0.25, 0.55]) using both
     the empirical truth kernel and a one-parameter radial stretch factor
     eta_sigma = sigma_chi_obs / sigma_chi_truth.
  3. Compares observed P_2(k)/P_0(k) and the radial profile of xi(r_p, pi) against
     the truth kernel, flagging excess radial damping (eta_sigma > 1.15) or low-z
     anomalies for coordination with `lowz-desi-features-diagnosis-and-fix`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import eval_legendre

from fullshape_obs import DEFAULT_SLICES, FIDUCIAL_COSMO
from fullshape_obs.utils import FlatLCDMBackground, write_json


def _nmad(x: np.ndarray) -> float:
    med = float(np.median(x))
    return float(1.4826 * np.median(np.abs(x - med)))


def calibrate_truth_kernel(
    truth: dict[str, np.ndarray],
    z_lo: float,
    z_hi: float,
    bg: FlatLCDMBackground,
    k_par_grid: np.ndarray,
) -> dict[str, Any]:
    """Compute empirical radial error distribution and Fourier damping D_emp(k_par)."""
    z_est = truth["z_est"]
    z_true = truth["z_true"]
    mag_r = truth["mag_r"]
    w_sel = truth["w_sel"].astype(np.float64)

    m = (z_est >= z_lo) & (z_est < z_hi) & np.isfinite(z_true) & np.isfinite(w_sel) & (w_sel > 0)
    ze = z_est[m]
    zt = z_true[m]
    mr = mag_r[m]
    w = w_sel[m]
    w /= np.sum(w)

    dz = ze - zt
    dz_norm = dz / (1.0 + zt)
    dchi = bg.chi(ze) - bg.chi(zt)  # Mpc/h

    sigma_nmad_z = _nmad(dz_norm)
    sigma_nmad_chi = _nmad(dchi)
    bias_z = float(np.median(dz))
    bias_chi = float(np.median(dchi))
    outlier_frac = float(np.sum(w[np.abs(dz_norm) > 0.05]))
    core_frac = float(np.sum(w[np.abs(dchi - bias_chi) < 2.5 * sigma_nmad_chi]))

    # Bright vs faint split (r < 19.5 vs r >= 19.5) to measure magnitude-dependent broadening
    mb = mr < 19.5
    mf = mr >= 19.5
    sig_chi_bright = _nmad(dchi[mb]) if np.sum(mb) > 100 else np.nan
    sig_chi_faint = _nmad(dchi[mf]) if np.sum(mf) > 100 else np.nan

    # Low-z DESI plume / shelf fractions (for coordination with lowz-desi-features-diagnosis-and-fix)
    m_plume = (zt >= 0.08) & (zt <= 0.15) & (ze < zt - 0.025)
    m_shelf = (ze < 0.04) & (zt > 0.06)
    plume_frac = float(np.sum(w[m_plume])) if np.any(m_plume) else 0.0
    shelf_frac = float(np.sum(w[m_shelf])) if np.any(m_shelf) else 0.0

    # Exact empirical Fourier damping kernel D_emp(k_par) = |<exp(i k_par dchi)>|^2
    # Subsample up to 400k rows with probability proportional to w for fast exact FFT/sum
    rng = np.random.default_rng(42)
    n_sub = min(400_000, dchi.size)
    if dchi.size > n_sub:
        idx = rng.choice(dchi.size, size=n_sub, replace=False, p=w)
        dchi_s = dchi[idx]
        w_s = np.full(n_sub, 1.0 / n_sub, dtype=np.float64)
    else:
        dchi_s = dchi
        w_s = w

    # Compute D_emp(k_par) in chunks to stay memory-light
    d_emp = np.empty(k_par_grid.size, dtype=np.float64)
    for i, kp in enumerate(k_par_grid):
        phase = kp * dchi_s
        re = float(np.dot(w_s, np.cos(phase)))
        im = float(np.dot(w_s, np.sin(phase)))
        d_emp[i] = re * re + im * im

    # Also compute D_emp for faint subsample (r >= 19.5) if enough galaxies exist
    d_emp_faint = np.full(k_par_grid.size, np.nan, dtype=np.float64)
    if np.sum(mf) > 5000:
        dchi_f = dchi[mf]
        wf = w[mf]
        wf = wf / np.sum(wf)
        nf_sub = min(200_000, dchi_f.size)
        if dchi_f.size > nf_sub:
            idx_f = rng.choice(dchi_f.size, size=nf_sub, replace=False, p=wf)
            dchi_f = dchi_f[idx_f]
            wf = np.full(nf_sub, 1.0 / nf_sub, dtype=np.float64)
        for i, kp in enumerate(k_par_grid):
            phase = kp * dchi_f
            re = float(np.dot(wf, np.cos(phase)))
            im = float(np.dot(wf, np.sin(phase)))
            d_emp_faint[i] = re * re + im * im

    # Effective 1/e damping scale k_par_half where D_emp(k_par) = 0.5
    k_half = float(np.interp(0.5, d_emp[::-1], k_par_grid[::-1])) if d_emp[-1] < 0.5 else np.nan
    # Effective Gaussian sigma_chi matching D_emp at D=0.5: exp(-(k_half * sig)^2) = 0.5 -> sig = sqrt(ln 2)/k_half
    sig_chi_eff_k = float(np.sqrt(np.log(2.0)) / k_half) if np.isfinite(k_half) and k_half > 0 else np.nan

    return {
        "n_truth": int(ze.size),
        "z_mean_truth": float(np.sum(w * ze)),
        "sigma_nmad_z": sigma_nmad_z,
        "sigma_nmad_chi_mpc_h": sigma_nmad_chi,
        "sigma_chi_eff_from_D_half": sig_chi_eff_k,
        "k_par_half_h_mpc": k_half,
        "bias_z": bias_z,
        "bias_chi_mpc_h": bias_chi,
        "outlier_frac_0p05": outlier_frac,
        "core_frac_2p5nmad": core_frac,
        "sigma_chi_bright_r19p5": sig_chi_bright,
        "sigma_chi_faint_r19p5": sig_chi_faint,
        "faint_to_bright_ratio": float(sig_chi_faint / sig_chi_bright) if np.isfinite(sig_chi_faint) and sig_chi_bright > 0 else np.nan,
        "lowz_plume_frac": plume_frac,
        "lowz_shelf_frac": shelf_frac,
        "k_par_grid": k_par_grid,
        "D_emp": d_emp,
        "D_emp_faint": d_emp_faint,
    }


def predict_p2_over_p0(
    k_vals: np.ndarray,
    k_par_grid: np.ndarray,
    d_kernel: np.ndarray,
    beta: float,
    eta_sigma: float = 1.0,
) -> np.ndarray:
    """Predict P_2(k)/P_0(k) under Kaiser RSD (fixed fiducial beta) x photo-z damping D(eta * k * mu)."""
    mu, w_mu = np.polynomial.legendre.leggauss(64)
    l2 = eval_legendre(2, mu)
    kaiser = (1.0 + beta * mu * mu) ** 2

    out = np.empty(k_vals.size, dtype=np.float64)
    for i, k in enumerate(k_vals):
        kp = np.abs(eta_sigma * k * mu)
        dk = np.interp(kp, k_par_grid, d_kernel, right=d_kernel[-1])
        integrand = kaiser * dk
        m0 = 0.5 * float(np.sum(w_mu * integrand))
        m2 = 2.5 * float(np.sum(w_mu * l2 * integrand))
        out[i] = m2 / m0 if abs(m0) > 1e-12 else np.nan
    return out


def analyze_radial_smearing(
    prep_dir: Path,
    meas_dir: Path,
    out_dir: Path,
) -> None:
    """Compare observed P_2/P_0 and xi(r_p, pi) against truth-calibrated photo-z kernels."""
    truth_path = prep_dir / "truth_matched.npz"
    if not truth_path.exists():
        raise FileNotFoundError(f"Missing {truth_path}; run prep.py first.")
    truth = dict(np.load(truth_path))
    bg = FlatLCDMBackground(FIDUCIAL_COSMO["Omega_m"])
    k_par_grid = np.linspace(0.0, 0.50, 501)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"blinded": True, "slices": {}}

    for sname, (zlo, zhi) in DEFAULT_SLICES.items():
        tk = calibrate_truth_kernel(truth, zlo, zhi, bg, k_par_grid)
        pk = np.load(meas_dir / f"pk_{sname}_r2.npz")
        xi = np.load(meas_dir / f"xi_{sname}_r2.npz")

        k = pk["k"]
        p0 = pk["poles"][0]
        p2 = pk["poles"][1]
        s0 = pk["sigma_gauss"][0]
        s2 = pk["sigma_gauss"][1]
        ratio_obs = p2 / np.where(np.abs(p0) > 1.0, p0, np.nan)
        # Approximate error on P2/P0
        ratio_err = np.sqrt((s2 / np.maximum(np.abs(p0), 1.0)) ** 2 + (p2 * s0 / np.maximum(p0 ** 2, 1.0)) ** 2)

        # Fiducial blinded beta envelope: beta = 0.25, 0.40 (nominal), 0.55
        r_pred_nom = predict_p2_over_p0(k, k_par_grid, tk["D_emp"], beta=0.40, eta_sigma=1.0)
        r_pred_lo = predict_p2_over_p0(k, k_par_grid, tk["D_emp"], beta=0.25, eta_sigma=1.0)
        r_pred_hi = predict_p2_over_p0(k, k_par_grid, tk["D_emp"], beta=0.55, eta_sigma=1.0)
        r_pred_faint = (
            predict_p2_over_p0(k, k_par_grid, tk["D_emp_faint"], beta=0.40, eta_sigma=1.0)
            if np.all(np.isfinite(tk["D_emp_faint"]))
            else np.full_like(k, np.nan)
        )

        # Fit effective radial smearing stretch factor eta_sigma = sigma_obs / sigma_truth
        # over k in [0.04, 0.16] h/Mpc (where photo-z damping dominates over linear RSD & window)
        m_fit = np.isfinite(k) & (k >= 0.04) & (k <= 0.16) & np.isfinite(ratio_obs) & np.isfinite(ratio_err) & (ratio_err > 0)

        def _fit_eta(beta_val: float) -> float:
            def _loss(eta: float) -> float:
                pred = predict_p2_over_p0(k[m_fit], k_par_grid, tk["D_emp"], beta=beta_val, eta_sigma=eta)
                return float(np.sum(((ratio_obs[m_fit] - pred) / ratio_err[m_fit]) ** 2))

            res = minimize_scalar(_loss, bounds=(0.5, 2.5), method="bounded")
            return float(res.x)

        eta_nom = _fit_eta(0.40)
        eta_lo = _fit_eta(0.25)
        eta_hi = _fit_eta(0.55)
        r_pred_best = predict_p2_over_p0(k, k_par_grid, tk["D_emp"], beta=0.40, eta_sigma=eta_nom)

        # Also measure 1D radial profile of xi(r_p, |pi|) stacked over r_p in [5, 30] Mpc/h
        rp = xi["rp"]
        pi_edges = xi["pi_edges"]
        pi_mid = 0.5 * (pi_edges[:-1] + pi_edges[1:])
        xi_rppi = xi["xi_rppi"]
        m_rp = (rp >= 5.0) & (rp <= 30.0)
        xi_pi_prof = np.nanmean(xi_rppi[m_rp, :], axis=0)
        if pi_mid[0] < 0:
            pos_pi = pi_mid >= 0
            pi_abs = pi_mid[pos_pi]
            xi_pi_sym = 0.5 * (xi_pi_prof[pos_pi] + xi_pi_prof[~pos_pi][::-1])
        else:
            pi_abs = pi_mid
            xi_pi_sym = xi_pi_prof
        # Half-maximum scale pi_half
        peak = float(np.nanmax(xi_pi_sym[:5])) if xi_pi_sym.size >= 5 else np.nan
        pi_half = float(np.interp(0.5 * peak, xi_pi_sym[::-1], pi_abs[::-1])) if np.isfinite(peak) and peak > 0 else np.nan

        excess_flag = bool(eta_nom > 1.15 or eta_nom < 0.85)
        lowz_flag = bool(sname == "z0_lowz" and (tk["lowz_plume_frac"] > 0.005 or excess_flag))

        np.savez(
            out_dir / f"radial_smearing_{sname}.npz",
            k=k,
            ratio_obs=ratio_obs,
            ratio_err=ratio_err,
            ratio_pred_nom=r_pred_nom,
            ratio_pred_lo=r_pred_lo,
            ratio_pred_hi=r_pred_hi,
            ratio_pred_faint=r_pred_faint,
            ratio_pred_best=r_pred_best,
            k_par_grid=k_par_grid,
            D_emp=tk["D_emp"],
            D_emp_faint=tk["D_emp_faint"],
            pi_abs=pi_abs,
            xi_pi_sym=xi_pi_sym,
        )

        slice_info = {
            "z_range": [zlo, zhi],
            "n_truth": tk["n_truth"],
            "sigma_nmad_z": tk["sigma_nmad_z"],
            "sigma_nmad_chi_mpc_h": tk["sigma_nmad_chi_mpc_h"],
            "sigma_chi_eff_from_D_half": tk["sigma_chi_eff_from_D_half"],
            "k_par_half_h_mpc": tk["k_par_half_h_mpc"],
            "bias_z": tk["bias_z"],
            "bias_chi_mpc_h": tk["bias_chi_mpc_h"],
            "outlier_frac_0p05": tk["outlier_frac_0p05"],
            "core_frac_2p5nmad": tk["core_frac_2p5nmad"],
            "sigma_chi_bright_r19p5": tk["sigma_chi_bright_r19p5"],
            "sigma_chi_faint_r19p5": tk["sigma_chi_faint_r19p5"],
            "faint_to_bright_ratio": tk["faint_to_bright_ratio"],
            "lowz_plume_frac": tk["lowz_plume_frac"],
            "lowz_shelf_frac": tk["lowz_shelf_frac"],
            "eta_sigma_obs_over_truth_beta040": eta_nom,
            "eta_sigma_beta_envelope": [min(eta_lo, eta_hi), max(eta_lo, eta_hi)],
            "xi_pi_halfmax_mpc_h": pi_half,
            "excess_radial_damping_flag": excess_flag,
            "lowz_anomaly_flag": lowz_flag,
        }
        summary["slices"][sname] = slice_info
        print(
            f"[smear] {sname}: sig_NMAD(chi)={tk['sigma_nmad_chi_mpc_h']:.1f} Mpc/h "
            f"(bright={tk['sigma_chi_bright_r19p5']:.1f}, faint={tk['sigma_chi_faint_r19p5']:.1f}), "
            f"k_par_1/2={tk['k_par_half_h_mpc']:.3f} h/Mpc, "
            f"eta_sigma={eta_nom:.3f} (beta env [{min(eta_lo, eta_hi):.3f}, {max(eta_lo, eta_hi):.3f}]), "
            f"pi_half={pi_half:.1f} Mpc/h, excess_flag={excess_flag}",
            flush=True,
        )

    write_json(out_dir / "radial_smearing_summary.json", summary)


def main() -> None:
    ap = argparse.ArgumentParser(description="Radial photo-z smearing check vs truth kernel.")
    ap.add_argument("--prep-dir", type=Path, required=True)
    ap.add_argument("--meas-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    analyze_radial_smearing(args.prep_dir, args.meas_dir, args.out_dir)


if __name__ == "__main__":
    main()
