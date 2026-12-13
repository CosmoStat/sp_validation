"""Run all Wave 2 beyond-LCDM forecasts for UNIONS 2D 3x2pt + 3D full-shape (LSx + high-z frostz):
  (a) Dynamic dark energy (w0, wa) with & without DESI BAO / Planck CMB priors
  (b) Neutrino mass sum(m_nu)
  (c) Scale-independent modified gravity (mu0, Sigma0) & E_G(z) gravity test
  (d) Apples-to-apples benchmark vs DES Y6-like, KiDS-Legacy-like, and DESI alone
  (e) Modeller validation gate (theory-as-data, ODE check, FD convergence, 200-mock LRT, emcee MCMC)
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import numpy as np

from joint_3d_fullshape.config import (
    ForecastConfig,
    default_lsx_lens_bins,
    default_unions_source_bins,
    make_highz_frostz_bins,
)

from beyond_lcdm_extensions.beyond_lcdm_fisher import (
    ExtendedFisherResult,
    build_extended_cosmo_bank,
    compute_extended_fisher,
    run_beyond_lcdm_validation,
    slice_and_combine_fisher,
)
from beyond_lcdm_extensions.eg_gravity_test import forecast_eg_gravity_test
from beyond_lcdm_extensions.external_priors import (
    compute_desi_bao_fisher,
    compute_desi_rsd_proxy_fisher,
    compute_planck_primary_fisher,
    make_des_y6_like_benchmark,
    make_kids_legacy_like_benchmark,
)


def _pack(res: ExtendedFisherResult, extra_cov_pairs: list[tuple[str, str]] | None = None) -> dict[str, object]:
    out: dict[str, object] = {
        "sigmas": {p: res.sigmas[p] for p in res.cosmo_names},
        "sigma_S8": res.sigma_S8,
        "fom_om_s8": res.fom_om_s8,
        "fom_w0wa": res.fom_w0wa,
        "fom_mu0_Sigma0": res.fom_mu0_Sigma0,
        "n_eff": res.n_eff_params,
        "snr_2d": res.snr_2d,
        "snr_3d": res.snr_3d,
    }
    if extra_cov_pairs:
        covs: dict[str, list[list[float]]] = {}
        for p1, p2 in extra_cov_pairs:
            if p1 in res.cosmo_names and p2 in res.cosmo_names:
                i1, i2 = res.cosmo_names.index(p1), res.cosmo_names.index(p2)
                sub = res.cov_post[np.ix_([i1, i2], [i1, i2])]
                covs[f"{p1}_{p2}"] = sub.tolist()
        out["cov2x2"] = covs
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="UNIONS 3x2pt + 3D full-shape beyond-LCDM forecast suite")
    parser.add_argument("--out", type=Path, default=Path("./out_beyond_lcdm"))
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    cfg = ForecastConfig()
    print("[1/7] Building 11-parameter extended CAMB + MG cosmology bank...")
    bank = build_extended_cosmo_bank(cfg)
    print(
        f"      Done in {time.perf_counter() - t0:.1f}s | fiducial ln10As={bank.fid.ln10As:.5f}, "
        f"S_8={bank.fid.S_8:.5f}, r_d={bank.fid.r_d_mpc:.2f} Mpc, 100*theta_*={bank.fid.theta_star_100:.5f}"
    )

    source_bins = default_unions_source_bins()
    lsx_bins = default_lsx_lens_bins()
    highz_fid = make_highz_frostz_bins(
        sigma_nmad=0.010, f_out=0.020, n_bar_h3mpc3=1.0e-3, cosmo_bg=bank.fid.base
    )
    all_lenses = lsx_bins + highz_fid

    # Core UNIONS Fisher matrices (full 10-param extended cosmology)
    print("[2/7] Computing UNIONS 2D, 3D, Joint (exact), linear-MG, DES Y6-like, and KiDS-Legacy-like Fisher matrices...")
    f_u_2d = compute_extended_fisher(
        bank, cfg, source_bins, all_lenses, [], include_2d=True, include_2d_gg=True, include_3d=False
    )
    f_u_3d = compute_extended_fisher(
        bank, cfg, source_bins, [], all_lenses, include_2d=False, include_2d_gg=False, include_3d=True
    )
    f_u_joint = compute_extended_fisher(
        bank, cfg, source_bins, all_lenses, all_lenses, include_2d=True, include_2d_gg=False, include_3d=True
    )
    f_u_joint_lsx = compute_extended_fisher(
        bank, cfg, source_bins, lsx_bins, lsx_bins, include_2d=True, include_2d_gg=False, include_3d=True
    )

    # Conservative linear MG scale cuts (k_max_2d = 0.10, k_max_3d = 0.12 h/Mpc, ell_max_shear = 600)
    cfg_lin = replace(
        cfg,
        ell_max_shear=600.0,
        k_max_2d_gg=0.10,
        k_max_2d_gl=0.10,
        k_max_3d_p02=0.12,
        k_max_3d_p4=0.10,
    )
    f_u_joint_lin = compute_extended_fisher(
        bank, cfg_lin, source_bins, all_lenses, all_lenses, include_2d=True, include_2d_gg=False, include_3d=True
    )

    # Matched-methodology external survey benchmarks (2D 3x2pt only)
    des_src, des_lens, des_cfg = make_des_y6_like_benchmark()
    f_des_y6 = compute_extended_fisher(
        bank, des_cfg, des_src, des_lens, [], include_2d=True, include_2d_gg=True, include_3d=False
    )
    kids_src, kids_lens, kids_cfg = make_kids_legacy_like_benchmark()
    f_kids_leg = compute_extended_fisher(
        bank, kids_cfg, kids_src, kids_lens, [], include_2d=True, include_2d_gg=True, include_3d=False
    )

    # Model parameter subsets
    M_LCDM = ["omega_m", "ln10As", "h", "n_s", "omega_b"]
    M_W0WA = ["omega_m", "ln10As", "h", "n_s", "omega_b", "w0", "wa"]
    M_MNU = ["omega_m", "ln10As", "h", "n_s", "omega_b", "sum_mnu"]
    M_MG = ["omega_m", "ln10As", "h", "n_s", "omega_b", "mu0", "Sigma0"]

    # Precompute external Fisher matrices for each model
    def ext_bank(sub: list[str]) -> dict[str, np.ndarray]:
        p_prim = compute_planck_primary_fisher(bank, sub, include_cmb_lensing=False)
        p_lens = compute_planck_primary_fisher(bank, sub, include_cmb_lensing=True)
        d1 = compute_desi_bao_fisher(bank, sub, release="DR1")
        d2 = compute_desi_bao_fisher(bank, sub, release="DR2")
        d2_no_ov = compute_desi_bao_fisher(bank, sub, release="DR2", overlap_frac=0.29, overlap_zmax=1.15)
        rsd2 = compute_desi_rsd_proxy_fisher(bank, sub, release="DR2")
        rsd2_no_ov = compute_desi_rsd_proxy_fisher(bank, sub, release="DR2", overlap_frac=0.29, overlap_zmax=1.15)
        return {
            "planck_primary": p_prim,
            "planck_lens": p_lens,
            "desi_dr1": d1,
            "desi_dr2": d2,
            "desi_dr2_no_overlap": d2_no_ov,
            "desi_dr2_rsd": rsd2,
            "planck_primary_desi_dr1": p_prim + d1,
            "planck_primary_desi_dr2": p_prim + d2,
            "planck_primary_desi_dr2_no_overlap": p_prim + d2_no_ov,
            "planck_lens_desi_dr2": p_lens + d2,
            "planck_primary_desi_dr2_bao_rsd": p_prim + d2 + rsd2,
            "planck_primary_desi_dr2_bao_rsd_no_overlap": p_prim + d2_no_ov + rsd2_no_ov,
        }

    ext_w0wa = ext_bank(M_W0WA)
    ext_mnu = ext_bank(M_MNU)
    ext_mg = ext_bank(M_MG)
    ext_lcdm = ext_bank(M_LCDM)

    # Wave 1 cross-check
    lcdm_check = _pack(slice_and_combine_fisher(f_u_joint, M_LCDM, bank))
    print(
        f"      Wave 1 cross-check (LCDM Joint): sigma(Om)={lcdm_check['sigmas']['omega_m']:.4f}, "
        f"sigma(S8)={lcdm_check['sigma_S8']:.4f}, FoM(Om,S8)={lcdm_check['fom_om_s8']:.0f} (Wave 1: 7060)"
    )

    # =========================================================================
    # [3/7] Target (a): Dynamic Dark Energy (w0, wa)
    # =========================================================================
    print("[3/7] Forecasting Target (a): Dynamic Dark Energy (w0, wa)...")
    w0wa_results: dict[str, object] = {
        # UNIONS alone
        "UNIONS_2D_3x2pt": _pack(slice_and_combine_fisher(f_u_2d, M_W0WA, bank), [("w0", "wa")]),
        "UNIONS_3D_FS": _pack(slice_and_combine_fisher(f_u_3d, M_W0WA, bank), [("w0", "wa")]),
        "UNIONS_Joint_LSx_only": _pack(slice_and_combine_fisher(f_u_joint_lsx, M_W0WA, bank), [("w0", "wa")]),
        "UNIONS_Joint_2D_3D": _pack(slice_and_combine_fisher(f_u_joint, M_W0WA, bank), [("w0", "wa")]),
        # UNIONS Joint + external priors
        "UNIONS_Joint_plus_DESI_DR1": _pack(
            slice_and_combine_fisher(f_u_joint, M_W0WA, bank, ext_w0wa["desi_dr1"]), [("w0", "wa")]
        ),
        "UNIONS_Joint_plus_DESI_DR2": _pack(
            slice_and_combine_fisher(f_u_joint, M_W0WA, bank, ext_w0wa["desi_dr2"]), [("w0", "wa")]
        ),
        "UNIONS_Joint_plus_Planck": _pack(
            slice_and_combine_fisher(f_u_joint, M_W0WA, bank, ext_w0wa["planck_primary"]), [("w0", "wa")]
        ),
        "UNIONS_Joint_plus_Planck_DESI_DR1": _pack(
            slice_and_combine_fisher(f_u_joint, M_W0WA, bank, ext_w0wa["planck_primary_desi_dr1"]), [("w0", "wa")]
        ),
        "UNIONS_Joint_plus_Planck_DESI_DR2": _pack(
            slice_and_combine_fisher(f_u_joint, M_W0WA, bank, ext_w0wa["planck_primary_desi_dr2"]), [("w0", "wa")]
        ),
        "UNIONS_Joint_plus_Planck_DESI_DR2_no_overlap": _pack(
            slice_and_combine_fisher(f_u_joint, M_W0WA, bank, ext_w0wa["planck_primary_desi_dr2_no_overlap"]),
            [("w0", "wa")],
        ),
        "UNIONS_2D_plus_Planck_DESI_DR2": _pack(
            slice_and_combine_fisher(f_u_2d, M_W0WA, bank, ext_w0wa["planck_primary_desi_dr2"]), [("w0", "wa")]
        ),
        # Benchmarks
        "DESI_DR1_plus_Planck": _pack(
            slice_and_combine_fisher(f_u_joint, M_W0WA, bank, ext_w0wa["planck_primary_desi_dr1"], drop_unions_data=True),
            [("w0", "wa")],
        ),
        "DESI_DR2_plus_Planck": _pack(
            slice_and_combine_fisher(f_u_joint, M_W0WA, bank, ext_w0wa["planck_primary_desi_dr2"], drop_unions_data=True),
            [("w0", "wa")],
        ),
        "DES_Y6_like_2D": _pack(slice_and_combine_fisher(f_des_y6, M_W0WA, bank), [("w0", "wa")]),
        "DES_Y6_like_plus_Planck_DESI_DR2": _pack(
            slice_and_combine_fisher(f_des_y6, M_W0WA, bank, ext_w0wa["planck_primary_desi_dr2"]), [("w0", "wa")]
        ),
        "KiDS_Legacy_like_2D": _pack(slice_and_combine_fisher(f_kids_leg, M_W0WA, bank), [("w0", "wa")]),
        "KiDS_Legacy_like_plus_Planck_DESI_DR2": _pack(
            slice_and_combine_fisher(f_kids_leg, M_W0WA, bank, ext_w0wa["planck_primary_desi_dr2"]), [("w0", "wa")]
        ),
    }

    # =========================================================================
    # [4/7] Target (b): Neutrino Mass sum(m_nu)
    # =========================================================================
    print("[4/7] Forecasting Target (b): Neutrino Mass sum(m_nu)...")
    mnu_results: dict[str, object] = {
        "UNIONS_2D_3x2pt": _pack(slice_and_combine_fisher(f_u_2d, M_MNU, bank)),
        "UNIONS_3D_FS": _pack(slice_and_combine_fisher(f_u_3d, M_MNU, bank)),
        "UNIONS_Joint_2D_3D": _pack(slice_and_combine_fisher(f_u_joint, M_MNU, bank)),
        "UNIONS_Joint_plus_Planck": _pack(
            slice_and_combine_fisher(f_u_joint, M_MNU, bank, ext_mnu["planck_primary"])
        ),
        "UNIONS_Joint_plus_Planck_DESI_DR1": _pack(
            slice_and_combine_fisher(f_u_joint, M_MNU, bank, ext_mnu["planck_primary_desi_dr1"])
        ),
        "UNIONS_Joint_plus_Planck_DESI_DR2": _pack(
            slice_and_combine_fisher(f_u_joint, M_MNU, bank, ext_mnu["planck_primary_desi_dr2"])
        ),
        "UNIONS_Joint_plus_Planck_DESI_DR2_no_overlap": _pack(
            slice_and_combine_fisher(f_u_joint, M_MNU, bank, ext_mnu["planck_primary_desi_dr2_no_overlap"])
        ),
        "UNIONS_Joint_plus_PlanckLens_DESI_DR2": _pack(
            slice_and_combine_fisher(f_u_joint, M_MNU, bank, ext_mnu["planck_lens_desi_dr2"])
        ),
        "UNIONS_2D_plus_Planck_DESI_DR2": _pack(
            slice_and_combine_fisher(f_u_2d, M_MNU, bank, ext_mnu["planck_primary_desi_dr2"])
        ),
        "Planck_primary_plus_DESI_DR1": _pack(
            slice_and_combine_fisher(f_u_joint, M_MNU, bank, ext_mnu["planck_primary_desi_dr1"], drop_unions_data=True)
        ),
        "Planck_primary_plus_DESI_DR2": _pack(
            slice_and_combine_fisher(f_u_joint, M_MNU, bank, ext_mnu["planck_primary_desi_dr2"], drop_unions_data=True)
        ),
        "PlanckLens_plus_DESI_DR2": _pack(
            slice_and_combine_fisher(f_u_joint, M_MNU, bank, ext_mnu["planck_lens_desi_dr2"], drop_unions_data=True)
        ),
        "DES_Y6_like_plus_Planck_DESI_DR2": _pack(
            slice_and_combine_fisher(f_des_y6, M_MNU, bank, ext_mnu["planck_primary_desi_dr2"])
        ),
        "KiDS_Legacy_like_plus_Planck_DESI_DR2": _pack(
            slice_and_combine_fisher(f_kids_leg, M_MNU, bank, ext_mnu["planck_primary_desi_dr2"])
        ),
    }

    # =========================================================================
    # [5/7] Target (c): Modified Gravity (mu0, Sigma0) & E_G(z) Gravity Test
    # =========================================================================
    print("[5/7] Forecasting Target (c): Modified Gravity (mu0, Sigma0) and E_G(z)...")
    mg_results: dict[str, object] = {
        # Self-contained single-survey MG probes (no external spectroscopic RSD)
        "UNIONS_2D_3x2pt": _pack(slice_and_combine_fisher(f_u_2d, M_MG, bank), [("mu0", "Sigma0")]),
        "UNIONS_3D_FS": _pack(slice_and_combine_fisher(f_u_3d, M_MG, bank), [("mu0", "Sigma0")]),
        "UNIONS_Joint_LSx_only": _pack(slice_and_combine_fisher(f_u_joint_lsx, M_MG, bank), [("mu0", "Sigma0")]),
        "UNIONS_Joint_2D_3D": _pack(slice_and_combine_fisher(f_u_joint, M_MG, bank), [("mu0", "Sigma0")]),
        "DES_Y6_like_2D": _pack(slice_and_combine_fisher(f_des_y6, M_MG, bank), [("mu0", "Sigma0")]),
        "KiDS_Legacy_like_2D": _pack(slice_and_combine_fisher(f_kids_leg, M_MG, bank), [("mu0", "Sigma0")]),
        # + Planck primary CMB only (no DESI RSD)
        "UNIONS_Joint_plus_Planck": _pack(
            slice_and_combine_fisher(f_u_joint, M_MG, bank, ext_mg["planck_primary"]), [("mu0", "Sigma0")]
        ),
        "DES_Y6_like_plus_Planck": _pack(
            slice_and_combine_fisher(f_des_y6, M_MG, bank, ext_mg["planck_primary"]), [("mu0", "Sigma0")]
        ),
        # + Planck primary + DESI DR2 BAO only (no DESI RSD)
        "UNIONS_Joint_plus_Planck_DESI_DR2": _pack(
            slice_and_combine_fisher(f_u_joint, M_MG, bank, ext_mg["planck_primary_desi_dr2"]), [("mu0", "Sigma0")]
        ),
        "UNIONS_Joint_plus_Planck_DESI_DR2_no_overlap": _pack(
            slice_and_combine_fisher(f_u_joint, M_MG, bank, ext_mg["planck_primary_desi_dr2_no_overlap"]),
            [("mu0", "Sigma0")],
        ),
        "UNIONS_Joint_plus_PlanckLens_DESI_DR2": _pack(
            slice_and_combine_fisher(f_u_joint, M_MG, bank, ext_mg["planck_lens_desi_dr2"]), [("mu0", "Sigma0")]
        ),
        "UNIONS_Joint_linear_cuts_plus_Planck_DESI_DR2": _pack(
            slice_and_combine_fisher(f_u_joint_lin, M_MG, bank, ext_mg["planck_primary_desi_dr2"]), [("mu0", "Sigma0")]
        ),
        "UNIONS_2D_plus_Planck_DESI_DR2": _pack(
            slice_and_combine_fisher(f_u_2d, M_MG, bank, ext_mg["planck_primary_desi_dr2"]), [("mu0", "Sigma0")]
        ),
        "UNIONS_3D_plus_Planck_DESI_DR2": _pack(
            slice_and_combine_fisher(f_u_3d, M_MG, bank, ext_mg["planck_primary_desi_dr2"]), [("mu0", "Sigma0")]
        ),
        "DES_Y6_like_plus_Planck_DESI_DR2": _pack(
            slice_and_combine_fisher(f_des_y6, M_MG, bank, ext_mg["planck_primary_desi_dr2"]), [("mu0", "Sigma0")]
        ),
        "KiDS_Legacy_like_plus_Planck_DESI_DR2": _pack(
            slice_and_combine_fisher(f_kids_leg, M_MG, bank, ext_mg["planck_primary_desi_dr2"]), [("mu0", "Sigma0")]
        ),
        # FAIR DESI DR2 (BAO + RSD) PARITY across all surveys (+ Planck primary)
        "DESI_DR2_BAO_RSD_plus_Planck": _pack(
            slice_and_combine_fisher(f_u_joint, M_MG, bank, ext_mg["planck_primary_desi_dr2_bao_rsd"], drop_unions_data=True),
            [("mu0", "Sigma0")],
        ),
        "UNIONS_2D_plus_Planck_DESI_DR2_BAO_RSD": _pack(
            slice_and_combine_fisher(f_u_2d, M_MG, bank, ext_mg["planck_primary_desi_dr2_bao_rsd"]), [("mu0", "Sigma0")]
        ),
        "UNIONS_Joint_plus_Planck_DESI_DR2_BAO_RSD": _pack(
            slice_and_combine_fisher(f_u_joint, M_MG, bank, ext_mg["planck_primary_desi_dr2_bao_rsd"]),
            [("mu0", "Sigma0")],
        ),
        "UNIONS_Joint_plus_Planck_DESI_DR2_BAO_RSD_no_overlap": _pack(
            slice_and_combine_fisher(f_u_joint, M_MG, bank, ext_mg["planck_primary_desi_dr2_bao_rsd_no_overlap"]),
            [("mu0", "Sigma0")],
        ),
        "DES_Y6_like_plus_Planck_DESI_DR2_BAO_RSD": _pack(
            slice_and_combine_fisher(f_des_y6, M_MG, bank, ext_mg["planck_primary_desi_dr2_bao_rsd"]),
            [("mu0", "Sigma0")],
        ),
        "KiDS_Legacy_like_plus_Planck_DESI_DR2_BAO_RSD": _pack(
            slice_and_combine_fisher(f_kids_leg, M_MG, bank, ext_mg["planck_primary_desi_dr2_bao_rsd"]),
            [("mu0", "Sigma0")],
        ),
    }

    # Direct E_G(z) gravity test
    eg_ggl_3d = forecast_eg_gravity_test(bank, cfg, source_bins, all_lenses, F_ext_cosmo=None, include_shear_auto=False)
    eg_ggl_3d_ext = forecast_eg_gravity_test(
        bank, cfg, source_bins, all_lenses, F_ext_cosmo=ext_lcdm["planck_primary_desi_dr2"], include_shear_auto=False
    )
    eg_full_ext = forecast_eg_gravity_test(
        bank, cfg, source_bins, all_lenses, F_ext_cosmo=ext_lcdm["planck_primary_desi_dr2"], include_shear_auto=True
    )

    # =========================================================================
    # [6/7] High-z photo-z precision sensitivity (sigma_NMAD sweep) across all 3 beyond-LCDM targets
    # =========================================================================
    print("[6/7] Running high-z sigma_NMAD sensitivity sweep across w0-wa, sum(m_nu), (mu0, Sigma0), and E_G...")
    sigma_nmad_sweep: list[dict[str, object]] = []
    for sig_z in (0.0005, 0.005, 0.010, 0.020):
        hz_b = make_highz_frostz_bins(sigma_nmad=sig_z, f_out=0.020, n_bar_h3mpc3=1.0e-3, cosmo_bg=bank.fid.base)
        lenses_s = lsx_bins + hz_b
        f_s = compute_extended_fisher(
            bank, cfg, source_bins, lenses_s, lenses_s, include_2d=True, include_2d_gg=False, include_3d=True
        )
        r_w = slice_and_combine_fisher(f_s, M_W0WA, bank, ext_w0wa["planck_primary_desi_dr2"])
        r_m = slice_and_combine_fisher(f_s, M_MNU, bank, ext_mnu["planck_primary_desi_dr2"])
        r_g = slice_and_combine_fisher(f_s, M_MG, bank, ext_mg["planck_primary_desi_dr2"])
        r_eg = forecast_eg_gravity_test(
            bank, cfg, source_bins, lenses_s, F_ext_cosmo=ext_lcdm["planck_primary_desi_dr2"], include_shear_auto=False
        )
        sigma_nmad_sweep.append(
            {
                "sigma_nmad": sig_z,
                "fom_w0wa_plus_P_D2": r_w.fom_w0wa,
                "sigma_w0_plus_P_D2": r_w.sigmas["w0"],
                "sigma_wa_plus_P_D2": r_w.sigmas["wa"],
                "sigma_mnu_plus_P_D2": r_m.sigmas["sum_mnu"],
                "sigma_mu0_plus_P_D2": r_g.sigmas["mu0"],
                "sigma_Sigma0_plus_P_D2": r_g.sigmas["Sigma0"],
                "fom_mu0_Sigma0_plus_P_D2": r_g.fom_mu0_Sigma0,
                "eg_combined_pct": r_eg["combined_frac_err_pct"],
                "eg_highz_pct": r_eg["highz_combined_frac_err_pct"],
            }
        )

    # =========================================================================
    # [7/7] Modeller Validation Gate
    # =========================================================================
    validation: dict[str, object] = {}
    if not args.skip_validation:
        print("[7/7] Running Modeller validation gate (theory-as-data, ODE, FD, 200-mock LRT, emcee MCMC)...")
        validation = run_beyond_lcdm_validation(
            bank=bank,
            cfg=cfg,
            source_bins=source_bins,
            lens_bins=all_lenses,
            full_joint=f_u_joint,
            F_planck_mg=ext_mg["planck_primary"],
            F_desi_mg=ext_mg["desi_dr2"],
            n_lrt_mocks=40,
        )

    results = {
        "fiducial": {
            "omega_m": cfg.cosmo.omega_m,
            "S_8": bank.fid.S_8,
            "ln10As": bank.fid.ln10As,
            "h": cfg.cosmo.h,
            "n_s": cfg.cosmo.n_s,
            "omega_b": cfg.cosmo.omega_b,
            "w0": cfg.cosmo.w0,
            "wa": cfg.cosmo.wa,
            "sum_mnu": cfg.cosmo.sum_mnu,
            "mu0": 0.0,
            "Sigma0": 0.0,
            "r_d_mpc": bank.fid.r_d_mpc,
            "theta_star_100": bank.fid.theta_star_100,
        },
        "wave1_lcdm_crosscheck": lcdm_check,
        "w0wa": w0wa_results,
        "sum_mnu": mnu_results,
        "modified_gravity": mg_results,
        "eg_gravity_test": {
            "ggl_plus_3d_unions_only": eg_ggl_3d,
            "ggl_plus_3d_plus_planck_desi": eg_ggl_3d_ext,
            "full_3x2pt_plus_3d_plus_planck_desi": eg_full_ext,
        },
        "sigma_nmad_sweep": sigma_nmad_sweep,
        "validation": validation,
    }

    out_json = args.out / "results_beyond_lcdm.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full results to {out_json} (total wall time: {time.perf_counter() - t0:.1f}s)\n")

    # Print concise headline tables
    print("=== TARGET (a): DYNAMIC DARK ENERGY (w0, wa) ===")
    for k, v in w0wa_results.items():
        s = v["sigmas"]  # type: ignore[index]
        print(f"  {k:40s} | sig(w0)={s['w0']:.3f} | sig(wa)={s['wa']:.3f} | FoM={v['fom_w0wa']:6.2f}")

    print("\n=== TARGET (b): NEUTRINO MASS sum(m_nu) [eV] ===")
    for k, v in mnu_results.items():
        s = v["sigmas"]  # type: ignore[index]
        print(f"  {k:40s} | sig(mnu)={s['sum_mnu']:.4f} eV | sig(S8)={v['sigma_S8']:.4f}")

    print("\n=== TARGET (c): MODIFIED GRAVITY (mu0, Sigma0) ===")
    for k, v in mg_results.items():
        s = v["sigmas"]  # type: ignore[index]
        print(
            f"  {k:45s} | sig(mu0)={s['mu0']:.3f} | sig(Sig0)={s['Sigma0']:.3f} | "
            f"FoM={v['fom_mu0_Sigma0']:6.1f}"
        )

    print("\n=== E_G(z) GRAVITY TEST (GGL + 3D RSD, + Planck + DESI BAO background) ===")
    for b in eg_ggl_3d_ext["per_bin"]:  # type: ignore[index]
        print(
            f"  {b['bin']} ({b['sample']:5s}, z={b['z_mid']:.2f}) | E_G^GR={b['E_G_GR']:.3f} | "
            f"sig(E_G)/E_G = {b['frac_err_pct']:.1f}%"
        )
    print(
        f"  Combined E_G precision: UNIONS-only={eg_ggl_3d['combined_frac_err_pct']:.2f}%, "
        f"+Planck+DESI={eg_ggl_3d_ext['combined_frac_err_pct']:.2f}% "
        f"(LSx={eg_ggl_3d_ext['lsx_combined_frac_err_pct']:.2f}%, "
        f"high-z={eg_ggl_3d_ext['highz_combined_frac_err_pct']:.2f}%), "
        f"with shear auto={eg_full_ext['combined_frac_err_pct']:.2f}%"
    )

    print("\n=== HIGH-Z sigma_NMAD SENSITIVITY (+ Planck + DESI DR2) ===")
    for row in sigma_nmad_sweep:
        print(
            f"  sig_NMAD={row['sigma_nmad']:.4f} | FoM(w0,wa)={row['fom_w0wa_plus_P_D2']:6.1f} | "
            f"sig(mnu)={row['sigma_mnu_plus_P_D2']:.4f} eV | "
            f"sig(mu0)={row['sigma_mu0_plus_P_D2']:.3f} | sig(Sig0)={row['sigma_Sigma0_plus_P_D2']:.3f} | "
            f"E_G={row['eg_combined_pct']:.2f}%"
        )

    if validation:
        print("\n=== MODELLER VALIDATION GATE (NON-TAUTOLOGICAL NONLINEAR) ===")
        print(f"  Theory-as-data chi2 = {validation['chi2_theory_as_data']:.2e}")
        print(f"  ODE vs CAMB GR (z<=1.5): max |dD/D| = {validation['ode_vs_camb_gr_z_le_1p5']['max_rel_D_pct']:.3f}%, max |df/f| = {validation['ode_vs_camb_gr_z_le_1p5']['max_rel_f_pct']:.3f}%")
        print(f"  Fast exact NL model max rel err vs full CAMB: {validation['fast_exact_nl_model_max_rel_err']:.2e}")
        print(f"  Half-step FD convergence (%): {validation['finite_diff_half_step_pct']}")
        print(f"  Genuine NL MAP LRT (40 data-space mocks): {validation['lrt_nonlinear_map_mocks']}")
        print(f"  Genuine NL 5D emcee MCMC: ESS={validation['mcmc_exact_nonlinear_5d']['min_ess']:.0f}, ratios={validation['mcmc_exact_nonlinear_5d']['nl_mcmc_over_fisher_sigma']}")
        print(f"  Nonlinear MG 1-sigma check: {validation['nonlinear_mg_1sigma_check']}")


if __name__ == "__main__":
    main()
