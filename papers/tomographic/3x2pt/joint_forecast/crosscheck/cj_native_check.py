"""Tier-1 native cosmicjellyfish end-to-end validation check.

Runs cosmicjellyfish's own FisherMatrix (ComputeCls + PhotoCov + CAMB mead2020)
directly on DES Y6 cosmic shear with exact tabulated n(z) injected via a
TabulatedGalaxyPhotoDist subclass, and compares against our independent CAMB
Fisher engine under identical physics (no baryons, no photo-z/m nuisances,
Gaussian covariance only).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

import cosmicjellyfish.LSSsurvey.photo_window as photo_window
from cosmicjellyfish.fishermatrix import cosmicfish as cff

from camb_fisher_crosscheck import (
    ARCMIN2_PER_SR,
    COSMO_PRIOR_SIGMA,
    FIDUCIAL_COSMO,
    FULL_SKY_DEG2,
    RegionSpec,
    build_cosmo_cache,
    combine_regions,
    compute_camb_cosmo,
    compute_region_fisher_camb,
    make_bandpowers,
)
from local_surveys import Z_GRID, SourceSample, load_all_local


def run_native_cosmicjellyfish_des_shear() -> dict:
    S = load_all_local()
    des = S["des_sources"]

    # cosmicjellyfish uses a single scalar ellipt_error; match by using effective
    # n_eff_scaled = n_eff * (sigma_e_ref / sigma_e_i)^2 so sigma_e_i^2 / n_eff_i is EXACT!
    sigma_e_ref = 0.30
    ngal_wl_sr = des.n_eff * ARCMIN2_PER_SR * (sigma_e_ref / des.sigma_e) ** 2
    fsky = des.area_deg2 / FULL_SKY_DEG2

    # Compute exact fiducial Omegam, Omegab, sigma8 from CAMB mead2020 (DMO)
    c_dmo = compute_camb_cosmo(FIDUCIAL_COSMO, halofit_version="mead2020")
    h = FIDUCIAL_COSMO["h"]
    om_m = c_dmo.omega_m
    om_b = FIDUCIAL_COSMO["ombh2"] / (h**2)
    sig8 = c_dmo.sigma8

    # Subclass GalaxyPhotoDist to serve exact tabulated DES Y6 n(z)
    orig_gpd = photo_window.GalaxyPhotoDist

    class TabulatedDESPhotoDist:
        def __init__(self, photopars, *, specifications=None):
            self.z_bins_WL = [0.005, 0.4, 0.6, 0.9, 3.0]
            self.n_bins_WL = len(self.z_bins_WL)
            self.z_bins_GCph = [0.005, 3.0]
            self.n_bins_GCph = len(self.z_bins_GCph)
            self.z_min = 0.005
            self.z_max = 3.0

        def norm_ngal_photoz(self, z, i, obs):
            z_arr = np.atleast_1d(z)
            nz_i = des.nz[i - 1]
            return np.interp(z_arr, Z_GRID, nz_i, left=0.0, right=0.0)

    # Run native cosmicjellyfish FisherMatrix
    fid_cj = {
        "Omegam": om_m,
        "Omegab": om_b,
        "h": h,
        "ns": FIDUCIAL_COSMO["n_s"],
        "sigma8": sig8,
        "mnu": FIDUCIAL_COSMO["m_nu"],
        "Neff": 3.046,
        "w0": -1.0,
        "wa": 0.0,
    }
    freepars_cj = {
        "Omegam": 0.01,
        "Omegab": 0.01,
        "h": 0.01,
        "ns": 0.01,
        "sigma8": 0.01,
        "AIA": 0.01,
        "etaIA": 0.01,
    }
    ia_fid = {
        "IA_model": "eNLA",
        "AIA": FIDUCIAL_COSMO["A_IA"],
        "etaIA": FIDUCIAL_COSMO["eta_IA"],
        "betaIA": 0.0,
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        options = {
            "feedback": 0,
            "code": "camb",
            "cosmo_model": "LCDM",
            "outroot": "des_y6_wl_native",
            "results_dir": tmpdir,
            "survey_name": "Euclid",
            "survey_name_photo": "Euclid-Photometric-ISTF-Pessimistic",
            "accuracy": 1,
            "ell_sampling": 60,
            "derivatives": "3PT",
            "pivot_z_IA": 0.0,
        }
        photo_window.GalaxyPhotoDist = TabulatedDESPhotoDist
        try:
            fm = cff.FisherMatrix(
                fiducialpars=fid_cj,
                freepars=freepars_cj,
                options=options,
                observables=["WL"],
                cosmoModel="LCDM",
                surveyName="Euclid",
                IApars=ia_fid,
            )
            # Override survey specs with exact DES Y6 parameters
            fm.specs["fsky_WL"] = fsky
            fm.specs["fsky_GCph"] = fsky
            fm.specs["lmin_WL"] = 20
            fm.specs["lmax_WL"] = 2000
            fm.specs["z_bins_WL"] = [0.005, 0.4, 0.6, 0.9, 3.0]
            fm.specs["binrange_WL"] = range(1, 5)
            fm.specs["ngalbin_WL"] = ngal_wl_sr.tolist()
            fm.specs["ellipt_error"] = sigma_e_ref
            # Disable luminosity ratio (betaIA=0)
            fm.IApars["AIA"] = FIDUCIAL_COSMO["A_IA"]
            fm.IApars["etaIA"] = FIDUCIAL_COSMO["eta_IA"]
            fm.IApars["betaIA"] = 0.0

            fish_obj = fm.compute()
        finally:
            photo_window.GalaxyPhotoDist = orig_gpd

    F_cj = np.asarray(fish_obj.fisher_matrix, dtype=float)
    pnames = list(fish_obj.get_param_names())
    print("Native cosmicjellyfish params:", pnames)

    # Add equivalent priors to F_cj:
    # ombh2 = Omegab * h^2, omch2 = Omegam * h^2 - ombh2 - om_nu*h^2
    # Convert prior matrix from (logA, omch2, ombh2, h, ns, AIA, etaIA) -> (Omegam, Omegab, h, ns, sigma8, AIA, etaIA)
    # Simpler: evaluate priors directly in cosmicjellyfish basis using Jacobian at fiducial
    idx = {p: i for i, p in enumerate(pnames)}
    F_prior = np.zeros_like(F_cj)
    # Approximate equivalent priors on Omegab*h^2 (ombh2), h, ns, AIA, etaIA, Omegam*h^2
    # Exact linear Jacobian J_p = d(ombh2, omch2, h, ns, AIA, etaIA) / d(pnames)
    def add_lin_prior(grad_vec, sigma):
        nonlocal F_prior
        F_prior += np.outer(grad_vec, grad_vec) / (sigma**2)

    g_ombh2 = np.zeros(len(pnames))
    g_ombh2[idx["Omegab"]] = h**2
    g_ombh2[idx["h"]] = 2.0 * om_b * h
    add_lin_prior(g_ombh2, COSMO_PRIOR_SIGMA["ombh2"])

    g_omch2 = np.zeros(len(pnames))
    g_omch2[idx["Omegam"]] = h**2
    g_omch2[idx["Omegab"]] = -(h**2)
    g_omch2[idx["h"]] = 2.0 * (om_m - om_b) * h
    add_lin_prior(g_omch2, COSMO_PRIOR_SIGMA["omch2"])

    for p_cj, p_ref in [("h", "h"), ("ns", "n_s"), ("AIA", "A_IA"), ("etaIA", "eta_IA")]:
        g = np.zeros(len(pnames))
        g[idx[p_cj]] = 1.0
        add_lin_prior(g, COSMO_PRIOR_SIGMA[p_ref])

    # sigma8 prior ~ logA prior (2 * d sigma8 / sigma8 ~ d logA)
    g_logA = np.zeros(len(pnames))
    g_logA[idx["sigma8"]] = 2.0 / sig8
    add_lin_prior(g_logA, COSMO_PRIOR_SIGMA["logA"])

    cov_cj = np.linalg.inv(F_cj + F_prior)
    # Project onto (S8, Omegam): S8 = sigma8 * sqrt(Omegam / 0.3)
    S8_fid = sig8 * np.sqrt(om_m / 0.3)
    g_S8 = np.zeros(len(pnames))
    g_S8[idx["sigma8"]] = np.sqrt(om_m / 0.3)
    g_S8[idx["Omegam"]] = 0.5 * S8_fid / om_m
    g_Om = np.zeros(len(pnames))
    g_Om[idx["Omegam"]] = 1.0
    G = np.vstack([g_S8, g_Om])
    cov_s8_om = G @ cov_cj @ G.T
    cj_s8 = float(np.sqrt(cov_s8_om[0, 0]))
    cj_om = float(np.sqrt(cov_s8_om[1, 1]))
    cj_fom = float(1.0 / np.sqrt(np.linalg.det(cov_s8_om)))

    # Compare against our independent CAMB engine under IDENTICAL physics:
    # DES Y6 shear, Gaussian-only, fixed baryons (HMCode_logT_AGN), fixed delta_z_L and m_i
    BP = make_bandpowers()
    fid_c, pert_c, djac = build_cosmo_cache()
    r_des = compute_region_fisher_camb(
        RegionSpec("des_shear_matched", des.area_deg2, des, None, "des", "des_lens"),
        *BP, fid_c, pert_c, djac,
    )
    res_matched = combine_regions(
        [r_des],
        use_ssc=False,
        fix_params=["HMCode_logT_AGN"],
        fix_prefixes=["delta_z_L_", "__m_"],
    )
    res_full = combine_regions([r_des], use_ssc=True)

    d_s8 = 100.0 * (cj_s8 - res_matched["sigma_S8"]) / res_matched["sigma_S8"]
    d_om = 100.0 * (cj_om - res_matched["sigma_Omega_m"]) / res_matched["sigma_Omega_m"]
    d_fom = 100.0 * (cj_fom - res_matched["FoM_S8_Omega_m"]) / res_matched["FoM_S8_Omega_m"]

    print("\n=== TIER-1 NATIVE COSMICJELLYFISH vs MATCHED CAMB ENGINE (DES Y6 shear) ===")
    print(f"  Native cosmicjellyfish (mead2020, Gauss, no baryons/dz/m): s(S8)={cj_s8:.5f}, s(Om)={cj_om:.5f}, FoM={cj_fom:.1f}")
    print(f"  Our CAMB engine (matched: Gauss, fixed baryons/dz/m):      s(S8)={res_matched['sigma_S8']:.5f}, s(Om)={res_matched['sigma_Omega_m']:.5f}, FoM={res_matched['FoM_S8_Omega_m']:.1f}")
    print(f"  Difference (native CJ vs matched CAMB):                    dS8={d_s8:+.2f}%, dOm={d_om:+.2f}%, dFoM={d_fom:+.2f}%")
    print(f"  Full DES Y6 shear (with baryons + dz + m + SSC):           s(S8)={res_full['sigma_S8']:.5f}, s(Om)={res_full['sigma_Omega_m']:.5f}, FoM={res_full['FoM_S8_Omega_m']:.1f}")

    out = {
        "native_cosmicjellyfish": {"sigma_S8": round(cj_s8, 5), "sigma_Omega_m": round(cj_om, 5), "FoM_S8_Omega_m": round(cj_fom, 1)},
        "matched_camb_engine": {"sigma_S8": round(res_matched["sigma_S8"], 5), "sigma_Omega_m": round(res_matched["sigma_Omega_m"], 5), "FoM_S8_Omega_m": round(res_matched["FoM_S8_Omega_m"], 1)},
        "diff_pct": {"sigma_S8": round(d_s8, 2), "sigma_Omega_m": round(d_om, 2), "FoM_S8_Omega_m": round(d_fom, 2)},
        "full_des_shear_with_sys_ssc": {"sigma_S8": round(res_full["sigma_S8"], 5), "sigma_Omega_m": round(res_full["sigma_Omega_m"], 5), "FoM_S8_Omega_m": round(res_full["FoM_S8_Omega_m"], 1)},
    }
    out_path = Path(__file__).resolve().parent / "cj_native_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_native_cosmicjellyfish_des_shear()
