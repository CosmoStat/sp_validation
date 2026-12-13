"""UNIONS 3x2pt Shear-Ratio (SR) Cancellation Audit & Photo-z / Blue-IA Forecast Runner.

Executes two comprehensive quantitative studies on Midna (low-compute):
  Study 1 (Cancellation Audit):
    Verifies cosmology (Omega_m, S8, w0), 1-loop EFT nonlinear galaxy bias (b2, bs2),
    point-mass 1-halo excess, and baryonic feedback (HMCode2020 T_AGN & FLAMINGO fgas-8sigma)
    cancellation in UNIONS Shear Ratios (R in [2, 6] Mpc/h and [1, 6] Mpc/h), plus quantifies
    the impact of omitting lens magnification or boost factors.

  Study 2 (Photo-z, IA & Blue-IA Zero-Crossing Self-Calibration):
    Quantifies SR constraints on source photo-z shifts (dz_1..4) and IA models (NLA, NLA-z,
    Cheb-1, per-bin, TATT) for LSx, frostz, and LSx+frostz lenses; tests whether unsplit
    4-bin SR or size-split 8-bin SR (R_e = 4.6 kpc) detects UNIONS's blue-source IA size
    zero-crossing; and computes the joint gain of adding independent SR (R in [2, 6] Mpc/h)
    to the Wave 1/2 UNIONS 3x2pt likelihood (R >= 6 Mpc/h).

Strictly synthetic / noiseless theory forecasts only.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pyccl as ccl

THEORY_DIR = Path(__file__).resolve().parent.parent
if str(THEORY_DIR) not in sys.path:
    sys.path.insert(0, str(THEORY_DIR))

from nonlimber_rsd_mag_lib import build_baryon_pk2d
from shear_ratio.shear_ratio_likelihood import (
    A1_BLUE_LARGE_46,
    A1_BLUE_SMALL_46,
    FIDUCIAL_COSMO,
    UNIONS_DZ_S_COV,
    UNIONS_DZ_S_SIGMA,
    UNIONS_F_BLUE,
    UNIONS_F_RED,
    ShearRatioLikelihood,
    build_ccl_cosmo,
    build_sr_likelihood,
)


def _flamingo_fgas8_suppression(k_mpcinv: np.ndarray, z: float, h: float) -> np.ndarray:
    """Smooth parametric match to FLAMINGO fgas-8sigma strong baryonic suppression S(k, z).

    Matches the scale_cuts_baryons.py FLAMINGO fgas-8sigma curve (~20% suppression at k=1 h/Mpc,
    ~35% at k=3 h/Mpc, tapering slightly at higher z).
    """
    k_h = k_mpcinv / h
    # Smooth log-sigmoid suppression peaking around k ~ 4 h/Mpc
    z_fac = 1.0 / (1.0 + 0.35 * z)
    amp = 0.36 * z_fac
    x = np.log10(np.maximum(k_h, 1e-4))
    # Turns on above k ~ 0.15 h/Mpc, saturates near k ~ 4 h/Mpc
    s = 1.0 - amp / (1.0 + np.exp(-3.2 * (x - (-0.05))))
    return np.clip(s, 0.55, 1.0)


def _eval_ccl_perturbed_ratios(
    sr: ShearRatioLikelihood,
    cosmo_pert: ccl.Cosmology | None = None,
    pk_mm_pert: ccl.Pk2D | None = None,
    pk_gm_per_lens: list[ccl.Pk2D] | None = None,
    point_mass_frac_at_rmin: float = 0.0,
    omit_magnification: bool = False,
    apply_raw_boost_only: bool = False,
    boost_scale_err: float = 0.0,
) -> np.ndarray:
    """Compute exact perturbed shear ratios using pyccl for cancellation audit."""
    cosmo = sr.cosmo if cosmo_pert is None else cosmo_pert
    a_grid = 1.0 / (1.0 + sr.z_safe)
    chi = ccl.comoving_radial_distance(cosmo, a_grid)
    h0_over_c = (100.0 * float(cosmo["h"])) / 299792.458
    ez = ccl.h_over_h0(cosmo, a_grid)
    dchi_dz = 1.0 / (h0_over_c * ez)
    dz_dchi = h0_over_c * ez
    growth = ccl.growth_factor(cosmo, a_grid)
    omega_m = float(cosmo["Omega_m"])
    h = float(cosmo["h"])

    ell_p = sr.ell_nodes + 0.5
    n_ell = len(sr.ell_nodes)
    n_z = len(sr.z_grid)

    def _eval_pk(pk_obj: ccl.Pk2D | None) -> np.ndarray:
        out = np.zeros((n_ell, n_z), dtype=np.float64)
        for iz, (a, ch) in enumerate(zip(a_grid, chi)):
            k = np.clip(ell_p / max(ch, 1e-3), 1e-4, 500.0)
            if pk_obj is None:
                out[:, iz] = ccl.nonlin_matter_power(cosmo, k, a)
            else:
                out[:, iz] = pk_obj(k, a, cosmo)
        return out

    pk_mm = _eval_pk(pk_mm_pert)

    # Compute kernels at perturbed cosmology
    w_z = np.asarray(sr._w_z_j)
    limber_w = w_z * dchi_dz / (chi**2)

    def _q_lens(nz: np.ndarray) -> np.ndarray:
        pref = 1.5 * omega_m * (h0_over_c**2) * (1.0 + sr.z_grid) * chi
        chi_safe = np.maximum(chi, 1e-6)
        ratio = np.clip(1.0 - chi[:, None] / chi_safe[None, :], 0.0, 1.0)
        # Trapezoidal weights for lensing integral
        dz_g = np.diff(sr.z_grid)
        wt = np.zeros_like(sr.z_grid)
        wt[0] = 0.5 * dz_g[0]
        wt[-1] = 0.5 * dz_g[-1]
        wt[1:-1] = 0.5 * (dz_g[:-1] + dz_g[1:])
        return pref * (ratio @ (nz * wt))

    q_s = np.array([_q_lens(sb.nz) for sb in sr.sources])
    q_l = np.array([_q_lens(lb.nz) for lb in sr.lenses])

    c1_nla = -5.0e-14 * 2.77536627e11 * omega_m / growth * float(sr.fid_params["A1"])
    w_i = np.array([c1_nla * sb.nz * dz_dchi for sb in sr.sources])

    gt_3d = np.zeros((sr.n_lens, sr.n_src, sr.config.n_theta_bins), dtype=np.float64)
    for i, lb in enumerate(sr.lenses):
        pk_gm = pk_mm if pk_gm_per_lens is None else _eval_pk(pk_gm_per_lens[i])
        w_g = lb.bias * lb.nz * dz_dchi if pk_gm_per_lens is None else lb.nz * dz_dchi
        c_mag = 0.0 if omit_magnification else 2.0 * (lb.alpha_mag - 1.0)
        w_m = c_mag * q_l[i]

        pk_gm_w = pk_gm * limber_w[None, :]
        pk_mm_w = pk_mm * limber_w[None, :]

        for j, sb in enumerate(sr.sources):
            cl_gG = np.einsum("z,z,lz->l", w_g, q_s[j], pk_gm_w) * sr.shear_pref
            cl_gI = np.einsum("z,z,lz->l", w_g, w_i[j], pk_gm_w) * sr.shear_pref
            cl_mG = np.einsum("z,z,lz->l", w_m, q_s[j], pk_mm_w) * sr.mag_pref * sr.shear_pref
            cl_mI = np.einsum("z,z,lz->l", w_m, w_i[j], pk_mm_w) * sr.mag_pref * sr.shear_pref
            cl_tot = cl_gG + cl_gI + cl_mG + cl_mI
            gt = sr.hankel_j2[i] @ cl_tot

            # Optional point-mass 1-halo excess: Delta gamma_t = A_PM(i) * <q_s(j)>(i) * (theta / theta_0)^-2
            if point_mass_frac_at_rmin != 0.0:
                # Lensing geometric amplitude at lens bin i: int dz n_l(z) q_s(j, z) / chi(z)
                geom_ij = float(np.trapezoid(lb.nz * q_s[j] / np.maximum(chi, 1e-3), sr.z_grid))
                geom_ref = float(np.trapezoid(lb.nz * q_s[sr.config.ref_source_idx] / np.maximum(chi, 1e-3), sr.z_grid))
                th_c = sr.theta_centers_arcmin[i]
                # Normalize PM so it equals point_mass_frac_at_rmin * gamma_t_ref(theta_0) at innermost bin
                amp_ref = point_mass_frac_at_rmin * sr.fid_gammat[i, sr.config.ref_source_idx, 0]
                gt = gt + amp_ref * (geom_ij / max(geom_ref, 1e-30)) * (th_c[0] / th_c) ** 2

            # Optional raw-boost omission or mis-calibration
            if apply_raw_boost_only or boost_scale_err != 0.0:
                boost_ij = sr.fid_boost[i, j, :]
                if apply_raw_boost_only:
                    gt = gt / boost_ij
                else:
                    # Data was boost-corrected with B_est = 1 + (1 + boost_scale_err)*(B_true - 1)
                    b_est = 1.0 + (1.0 + boost_scale_err) * (boost_ij - 1.0)
                    gt = gt * (b_est / boost_ij)

            gt_3d[i, j, :] = gt

    return np.asarray(sr._gammat_to_ratios_jax(jnp.asarray(gt_3d)))


def run_study1_cancellation_audit() -> dict[str, Any]:
    """Deliverable 1: Cosmology, 1-loop EFT bias, baryons & systematics cancellation audit."""
    print("\n=== Study 1: Cosmology, 1-Loop EFT Bias, Baryonic Feedback & Systematics Audit ===")
    results: dict[str, Any] = {}

    # Precompute 1-loop EFT PT calculator once at fiducial cosmology
    cosmo_fid = build_ccl_cosmo()
    ptc = ccl.nl_pt.EulerianPTCalculator(
        with_NC=True, with_IA=False, log10k_min=-4.0, log10k_max=2.5, nk_per_decade=20
    )
    ptc.update_ingredients(cosmo_fid)
    tr_m = ccl.nl_pt.PTMatterTracer()

    def _build_eft_pks(lenses, mode: str) -> list[ccl.Pk2D]:
        out = []
        for lb in lenses:
            b1 = lb.bias
            if mode == "coev":
                b2 = 0.412 - 2.143 * b1 + 0.929 * (b1**2) + 0.008 * (b1**3)
                bs = (-4.0 / 7.0) * (b1 - 1.0)
            elif mode == "extreme_pos":
                b2 = 1.5
                bs = 1.0
            elif mode == "extreme_neg":
                b2 = -1.5
                bs = -1.0
            else:
                raise ValueError(mode)
            tr_g = ccl.nl_pt.PTNumberCountsTracer(b1=b1, b2=b2, bs=bs)
            out.append(ptc.get_biased_pk2d(tr_g, tracer2=tr_m))
        return out

    # Baryonic feedback Pk2D objects
    pk_bary_73 = build_baryon_pk2d(cosmo_fid, 7.3)
    pk_bary_80 = build_baryon_pk2d(cosmo_fid, 8.0)
    pk_bary_83 = build_baryon_pk2d(cosmo_fid, 8.3)

    # FLAMINGO fgas-8sigma custom Pk2D
    a_arr = np.linspace(0.25, 1.0, 40)
    k_arr = np.geomspace(1e-4, 50.0, 200)
    pk_flam = np.zeros((len(a_arr), len(k_arr)), dtype=np.float64)
    h_fid = float(cosmo_fid["h"])
    for ia, a in enumerate(a_arr):
        z = 1.0 / a - 1.0
        pk_dm = ccl.nonlin_matter_power(cosmo_fid, k_arr, a)
        pk_flam[ia] = pk_dm * _flamingo_fgas8_suppression(k_arr, z, h_fid)
    pk_flamingo = ccl.Pk2D(a_arr=a_arr, lk_arr=np.log(k_arr), pk_arr=np.log(pk_flam), is_logp=True)

    configs = [
        ("lsx_2_6", "lsx", 2.0, 6.0),
        ("lsx_frostz_2_6", "lsx+frostz", 2.0, 6.0),
        ("lsx_frostz_1_6", "lsx+frostz", 1.0, 6.0),
    ]

    for tag, lkind, rmin, rmax in configs:
        sr = build_sr_likelihood(lens_kind=lkind, r_min_mpch=rmin, r_max_mpch=rmax)
        mod_nla = sr.build_parameterized_model(
            ia_model="nla_z", free_dz_s=True, free_dz_l=True, free_m_s=True, use_unions_dz_prior=True
        )
        fish = sr.compute_fisher(mod_nla)
        sigmas = fish["sigmas"]

        # Define perturbations
        perturbations: list[tuple[str, np.ndarray]] = [
            ("Closure_Fiducial", sr.fid_ratios.copy()),
            ("Cosmo_Om_plus_0.05", _eval_ccl_perturbed_ratios(sr, cosmo_pert=build_ccl_cosmo(Omega_m=0.365))),
            ("Cosmo_Om_minus_0.05", _eval_ccl_perturbed_ratios(sr, cosmo_pert=build_ccl_cosmo(Omega_m=0.265))),
            ("Cosmo_S8_plus_0.05", _eval_ccl_perturbed_ratios(sr, cosmo_pert=build_ccl_cosmo(S8=0.861))),
            ("Cosmo_S8_minus_0.05", _eval_ccl_perturbed_ratios(sr, cosmo_pert=build_ccl_cosmo(S8=0.761))),
            ("Cosmo_w0_minus_0.8", _eval_ccl_perturbed_ratios(sr, cosmo_pert=build_ccl_cosmo(w0=-0.8))),
            ("Cosmo_w0_minus_1.2", _eval_ccl_perturbed_ratios(sr, cosmo_pert=build_ccl_cosmo(w0=-1.2))),
            ("EFT_1loop_Coev", _eval_ccl_perturbed_ratios(sr, pk_gm_per_lens=_build_eft_pks(sr.lenses, "coev"))),
            ("EFT_1loop_ExtremePos", _eval_ccl_perturbed_ratios(sr, pk_gm_per_lens=_build_eft_pks(sr.lenses, "extreme_pos"))),
            ("EFT_1loop_ExtremeNeg", _eval_ccl_perturbed_ratios(sr, pk_gm_per_lens=_build_eft_pks(sr.lenses, "extreme_neg"))),
            ("PointMass_50pct_Rmin", _eval_ccl_perturbed_ratios(sr, point_mass_frac_at_rmin=0.50)),
            ("Baryon_HMCode_7.3", _eval_ccl_perturbed_ratios(sr, pk_mm_pert=pk_bary_73)),
            ("Baryon_BAHAMAS_8.0", _eval_ccl_perturbed_ratios(sr, pk_mm_pert=pk_bary_80)),
            ("Baryon_HMCode_8.3", _eval_ccl_perturbed_ratios(sr, pk_mm_pert=pk_bary_83)),
            ("Baryon_FLAMINGO_fgas8", _eval_ccl_perturbed_ratios(sr, pk_mm_pert=pk_flamingo)),
            ("Sys_Omit_Magnification", _eval_ccl_perturbed_ratios(sr, omit_magnification=True)),
            ("Sys_Omit_BoostFactor", _eval_ccl_perturbed_ratios(sr, apply_raw_boost_only=True)),
            ("Sys_BoostErr_30pct", _eval_ccl_perturbed_ratios(sr, boost_scale_err=0.30)),
        ]

        rows: dict[str, Any] = {}
        print(f"\n  [{tag}] ({sr.n_ratios} ratios, R in [{rmin}, {rmax}] Mpc/h):")
        print(f"  {'Perturbation':<26} {'dchi2_raw':>10} {'max|dz|/sig':>12} {'dA1/sig':>9} {'deta1/sig':>10}")
        for name, r_pert in perturbations:
            diff = r_pert - sr.fid_ratios
            dchi2_raw = float(diff @ (sr.icov_ratios @ diff))
            fit = sr.fit_map(mod_nla, r_pert)
            dp = fit["delta_params"]
            dz_pulls = {f"dz_s{j+1}": dp[f"dz_s{j+1}"] / sigmas[f"dz_s{j+1}"] for j in range(4)}
            max_dz_sig = max(abs(v) for v in dz_pulls.values())
            da1_sig = dp["A1"] / sigmas["A1"]
            deta1_sig = dp["eta1"] / sigmas["eta1"]
            rows[name] = {
                "dchi2_raw": dchi2_raw,
                "chi2_post_fit": fit["chi2_data"],
                "max_abs_dz_bias_sigma": max_dz_sig,
                "dz_bias_sigma": dz_pulls,
                "A1_bias_sigma": da1_sig,
                "eta1_bias_sigma": deta1_sig,
            }
            print(f"  {name:<26} {dchi2_raw:10.4f} {max_dz_sig:12.3f} {da1_sig:9.3f} {deta1_sig:10.3f}")
        results[tag] = {
            "n_ratios": sr.n_ratios,
            "ref_snr_per_lens": sr.ref_snr_per_lens,
            "mc_ratio_bias": sr.mc_ratio_bias_check(n_mc=20000),
            "perturbations": rows,
        }
    return results


def _build_blue_ia_injections(sr: ShearRatioLikelihood) -> dict[str, dict[str, Any]]:
    """Build exact Wave 2 blue-IA size zero-crossing injections matching run_blue_ia_mitigation.py."""
    a1_blue_pooled = np.array([1.06, 0.59, 0.14, -0.27])
    a1_blue_z0 = np.array([0.93, 0.24, -0.33, -0.82])
    a1_blue_faint = a1_blue_pooled - 0.50
    a1_red_4 = np.full(4, 4.0)
    a1_red_45 = np.full(4, 4.5)

    mix_pooled = (UNIONS_F_RED * a1_red_4 + UNIONS_F_BLUE * a1_blue_pooled)
    mix_strong = (UNIONS_F_RED * a1_red_4 + UNIONS_F_BLUE * a1_blue_z0)
    mix_faint = (UNIONS_F_RED * a1_red_4 + UNIONS_F_BLUE * a1_blue_faint)

    # Red TATT + blue zero-crossing
    mix_redtatt_a1 = UNIONS_F_RED * a1_red_45 + UNIONS_F_BLUE * a1_blue_z0
    mix_redtatt_a1d = UNIONS_F_RED * a1_red_45 * 1.0
    mix_redtatt_a2 = UNIONS_F_RED * (-1.0)

    # Continuous Chebyshev crossing approximating Mix-StrongCross across z in [0.1, 1.4]
    # Fit c0, c1 to mix_strong at UNIONS source z_means
    zm = np.array([b.z_mean for b in sr.sources[:4]])
    u = np.clip(2.0 * (zm - 0.10) / (1.40 - 0.10) - 1.0, -1.0, 1.0)
    c1_fit, c0_fit = np.polyfit(u, mix_strong, 1)

    injections = {
        "Null-NLA": sr.default_params({"mode": "nla", "A1": 0.83, "eta1": 0.0}),
        "Mix-SizeCross": sr.default_params({"mode": "perbin", "A1_bins": mix_pooled}),
        "Mix-StrongCross": sr.default_params({"mode": "perbin", "A1_bins": mix_strong}),
        "Mix-FaintShift": sr.default_params({"mode": "perbin", "A1_bins": mix_faint}),
        "Mix-ContCross": sr.default_params({"mode": "cheb", "cheb_coeffs": np.array([c0_fit, c1_fit])}),
        "Mix-RedTATT": sr.default_params({
            "mode": "perbin",
            "A1_bins": mix_redtatt_a1,
            "A1delta_bins": mix_redtatt_a1d,
            "A2_bins": mix_redtatt_a2,
        }),
    }
    return {
        k: {
            "params": p,
            "ratios": np.asarray(sr.predict_ratios_jax(p)),
        }
        for k, p in injections.items()
    }


def run_study2_photoz_ia_and_blue_crossing() -> dict[str, Any]:
    """Deliverable 2: Photo-z & IA constraining power, blue-IA zero-crossing & joint 3x2pt+SR."""
    print("\n=== Study 2: Photo-z, IA & UNIONS Blue-IA Size Zero-Crossing Constraints ===")
    out: dict[str, Any] = {
        "photoz_and_ia_fisher": {},
        "unsplit_blue_ia_zero_crossing": {},
        "size_split_blue_ia_sr": {},
        "joint_3x2pt_plus_sr": {},
    }

    # --- 2a. Photo-z & IA Fisher constraints across lens samples & IA models ---
    print("\n  [2a] Photo-z (dz_1..4) & IA constraints (SR alone vs UNIONS prior vs SR+prior):")
    for tag, lkind, rmin, rmax in [
        ("lsx_2_6", "lsx", 2.0, 6.0),
        ("frostz_2_6", "frostz", 2.0, 6.0),
        ("lsx_frostz_2_6", "lsx+frostz", 2.0, 6.0),
        ("lsx_frostz_1_6", "lsx+frostz", 1.0, 6.0),
    ]:
        sr = build_sr_likelihood(lens_kind=lkind, r_min_mpch=rmin, r_max_mpch=rmax)
        tag_res: dict[str, Any] = {"n_ratios": sr.n_ratios, "models": {}}
        for ia_mod in ["fixed", "nla", "nla_z", "cheb_1", "perbin", "tatt"]:
            # SR alone (weak dz_s prior = 0.20)
            m_alone = sr.build_parameterized_model(
                ia_model=ia_mod, free_dz_s=True, free_dz_l=True, free_m_s=True, use_unions_dz_prior=False
            )
            f_alone = sr.compute_fisher(m_alone)
            # SR + UNIONS v2.0.0 dz_s prior
            m_joint = sr.build_parameterized_model(
                ia_model=ia_mod, free_dz_s=True, free_dz_l=True, free_m_s=True, use_unions_dz_prior=True
            )
            f_joint = sr.compute_fisher(m_joint)
            tag_res["models"][ia_mod] = {
                "sr_alone_sigmas": {k: v for k, v in f_alone["sigmas"].items() if k.startswith("dz_s") or k in ("A1", "eta1", "c0", "c1", "A2", "b_TA", "A1_b1", "A1_b2", "A1_b3", "A1_b4")},
                "sr_plus_prior_sigmas": {k: v for k, v in f_joint["sigmas"].items() if k.startswith("dz_s") or k in ("A1", "eta1", "c0", "c1", "A2", "b_TA", "A1_b1", "A1_b2", "A1_b3", "A1_b4")},
                "dz_reduction_pct": {
                    f"dz_s{j+1}": 100.0 * (1.0 - f_joint["sigmas"][f"dz_s{j+1}"] / float(UNIONS_DZ_S_SIGMA[j]))
                    for j in range(4)
                },
            }
        out["photoz_and_ia_fisher"][tag] = tag_res
        # Print headline summary for nla_z and cheb_1
        for ia_mod in ("nla_z", "cheb_1"):
            sa = tag_res["models"][ia_mod]["sr_alone_sigmas"]
            sj = tag_res["models"][ia_mod]["sr_plus_prior_sigmas"]
            red = tag_res["models"][ia_mod]["dz_reduction_pct"]
            dz_str = ", ".join(f"{sa[f'dz_s{j+1}']:.4f}" for j in range(4))
            red_str = ", ".join(f"{red[f'dz_s{j+1}']:.1f}%" for j in range(4))
            ia_str = f"A1={sj['A1']:.2f}, eta1={sj['eta1']:.2f}" if ia_mod == "nla_z" else f"c0={sj['c0']:.2f}, c1={sj['c1']:.2f}"
            print(f"    {tag:<15} [{ia_mod:<6}] SR-alone sig(dz)=[{dz_str}] | dz gain=[{red_str}] | SR+prior {ia_str}")

    # --- 2b. Unsplit 4-bin SR on UNIONS Blue-Source IA Size Zero-Crossing ---
    print("\n  [2b] Unsplit 4-bin SR on UNIONS Blue-IA Size Zero-Crossing truths:")
    for tag, lkind in [("lsx_2_6", "lsx"), ("lsx_frostz_2_6", "lsx+frostz")]:
        sr = build_sr_likelihood(lens_kind=lkind, r_min_mpch=2.0, r_max_mpch=6.0)
        injs = _build_blue_ia_injections(sr)
        mod_nla = sr.build_parameterized_model(ia_model="nla", use_unions_dz_prior=True)
        mod_nlaz = sr.build_parameterized_model(ia_model="nla_z", use_unions_dz_prior=True)
        mod_cheb1 = sr.build_parameterized_model(ia_model="cheb_1", use_unions_dz_prior=True)
        f_nla = sr.compute_fisher(mod_nla)
        f_nlaz = sr.compute_fisher(mod_nlaz)
        f_cheb1 = sr.compute_fisher(mod_cheb1)

        tag_rows: dict[str, Any] = {}
        print(f"\n    [{tag}] {'Truth':<16} {'dchi2(NLA)':>10} {'dchi2(NLAz)':>11} {'c1_MAP':>8} {'|c1|/sig':>9} {'max|dz| NLAz':>13} {'max|dz| Cheb1':>14}")
        for tname, tinfo in injs.items():
            r_true = tinfo["ratios"]
            fit_nla = sr.fit_map(mod_nla, r_true)
            fit_nlaz = sr.fit_map(mod_nlaz, r_true)
            fit_cheb1 = sr.fit_map(mod_cheb1, r_true)

            c1_map = fit_cheb1["params_map"]["c1"]
            c1_sig = f_cheb1["sigmas"]["c1"]
            c1_snr = abs(c1_map) / c1_sig
            dz_bias_nlaz = max(abs(fit_nlaz["delta_params"][f"dz_s{j+1}"]) / f_nlaz["sigmas"][f"dz_s{j+1}"] for j in range(4))
            dz_bias_cheb1 = max(abs(fit_cheb1["delta_params"][f"dz_s{j+1}"]) / f_cheb1["sigmas"][f"dz_s{j+1}"] for j in range(4))
            dchi2_nlaz_vs_cheb = max(fit_nlaz["chi2_data"] - fit_cheb1["chi2_data"], 0.0)

            tag_rows[tname] = {
                "chi2_nla": fit_nla["chi2_data"],
                "chi2_nlaz": fit_nlaz["chi2_data"],
                "chi2_cheb1": fit_cheb1["chi2_data"],
                "dchi2_nlaz_vs_cheb1": dchi2_nlaz_vs_cheb,
                "c0_map": fit_cheb1["params_map"]["c0"],
                "c1_map": c1_map,
                "c1_sigma": c1_sig,
                "c1_snr": c1_snr,
                "max_dz_bias_sigma_nla": max(abs(fit_nla["delta_params"][f"dz_s{j+1}"]) / f_nla["sigmas"][f"dz_s{j+1}"] for j in range(4)),
                "max_dz_bias_sigma_nlaz": dz_bias_nlaz,
                "max_dz_bias_sigma_cheb1": dz_bias_cheb1,
            }
            print(
                f"    [{tag}] {tname:<16} {fit_nla['chi2_data']:10.2f} {fit_nlaz['chi2_data']:11.2f} "
                f"{c1_map:8.2f} {c1_snr:9.2f} {dz_bias_nlaz:13.3f} {dz_bias_cheb1:14.3f}"
            )
        out["unsplit_blue_ia_zero_crossing"][tag] = tag_rows

    # --- 2c. Size-Split 8-bin SR (R_e = 4.6 kpc): direct Delta A1 = A1_small - A1_large detection! ---
    print("\n  [2c] Size-Split 8-bin SR (R_e = 4.6 kpc): internal zero-crossing detection:")
    a1_red_4 = np.full(4, 4.0)
    a1_small_true = UNIONS_F_RED * a1_red_4 + UNIONS_F_BLUE * A1_BLUE_SMALL_46
    a1_large_true = UNIONS_F_RED * a1_red_4 + UNIONS_F_BLUE * A1_BLUE_LARGE_46
    da1_true = a1_small_true - a1_large_true  # ~ [1.38, 1.20, 1.35, 1.41]

    for tag, lkind, rmin, rmax in [
        ("lsx_2_6", "lsx", 2.0, 6.0),
        ("lsx_frostz_2_6", "lsx+frostz", 2.0, 6.0),
        ("lsx_frostz_1_6", "lsx+frostz", 1.0, 6.0),
    ]:
        sr_sp = build_sr_likelihood(lens_kind=lkind, size_split=True, r_min_mpch=rmin, r_max_mpch=rmax)
        mod_sp = sr_sp.build_parameterized_model(
            ia_model="size_split_delta", free_dz_s=True, free_dz_l=True, free_m_s=True, use_unions_dz_prior=True
        )
        fish_sp = sr_sp.compute_fisher(mod_sp)
        sl_da = mod_sp["slices"]["dA1_size"]
        cov_da = fish_sp["param_cov"][sl_da, sl_da]
        sig_da = np.sqrt(np.diag(cov_da))
        total_snr = float(np.sqrt(da1_true @ np.linalg.solve(cov_da, da1_true)))

        # Also test with UNINFORMATIVE dz_s prior to prove photo-z immunity!
        mod_sp_noprior = sr_sp.build_parameterized_model(
            ia_model="size_split_delta", free_dz_s=True, free_dz_l=True, free_m_s=True, use_unions_dz_prior=False
        )
        fish_sp_np = sr_sp.compute_fisher(mod_sp_noprior)
        sl_da_np = mod_sp_noprior["slices"]["dA1_size"]
        cov_da_np = fish_sp_np["param_cov"][sl_da_np, sl_da_np]
        total_snr_noprior = float(np.sqrt(da1_true @ np.linalg.solve(cov_da_np, da1_true)))

        # Also test with m_s fixed vs marginalized (m_small - m_large is the main nuisance for size-split!)
        mod_sp_mfixed = sr_sp.build_parameterized_model(
            ia_model="size_split_delta", free_dz_s=True, free_dz_l=True, free_m_s=False, use_unions_dz_prior=True
        )
        fish_sp_mf = sr_sp.compute_fisher(mod_sp_mfixed)
        sl_da_mf = mod_sp_mfixed["slices"]["dA1_size"]
        cov_da_mf = fish_sp_mf["param_cov"][sl_da_mf, sl_da_mf]
        total_snr_mfixed = float(np.sqrt(da1_true @ np.linalg.solve(cov_da_mf, da1_true)))

        # Also test with realistic differential photo-z uncertainty sigma(dz_small - dz_large) = 0.015
        mod_sp_diffdz = sr_sp.build_parameterized_model(
            ia_model="size_split_delta",
            free_dz_s=True,
            free_dz_l=True,
            free_m_s=True,
            use_unions_dz_prior=True,
            diff_dz_size_sigma=0.015,
        )
        fish_sp_dd = sr_sp.compute_fisher(mod_sp_diffdz)
        sl_da_dd = mod_sp_diffdz["slices"]["dA1_size"]
        cov_da_dd = fish_sp_dd["param_cov"][sl_da_dd, sl_da_dd]
        total_snr_diffdz = float(np.sqrt(da1_true @ np.linalg.solve(cov_da_dd, da1_true)))

        # Direct nonlinear MAP recovery check
        p_true = sr_sp.default_params({"mode": "perbin", "A1_bins": np.concatenate([a1_small_true, a1_large_true])})
        r_true = np.asarray(sr_sp.predict_ratios_jax(p_true))
        fit_sp = sr_sp.fit_map(mod_sp, r_true)
        da_map = np.array([fit_sp["params_map"][f"dA1_size_b{j+1}"] for j in range(4)])

        out["size_split_blue_ia_sr"][tag] = {
            "n_ratios": sr_sp.n_ratios,
            "da1_true": da1_true.tolist(),
            "da1_map_recovered": da_map.tolist(),
            "map_chi2_data": fit_sp["chi2_data"],
            "sigma_da1": sig_da.tolist(),
            "per_bin_snr": [float(x) for x in (da1_true / sig_da)],
            "total_snr_with_dz_and_m_priors": total_snr,
            "total_snr_no_dz_prior": total_snr_noprior,
            "total_snr_m_fixed": total_snr_mfixed,
            "total_snr_diff_dz_0p015": total_snr_diffdz,
        }
        print(
            f"    {tag:<15} ({sr_sp.n_ratios} ratios): total SNR(dA1)={total_snr:.2f}sigma "
            f"(no dz prior: {total_snr_noprior:.2f}sigma, diff-dz=0.015: {total_snr_diffdz:.2f}sigma, "
            f"m fixed: {total_snr_mfixed:.2f}sigma, MAP chi2={fit_sp['chi2_data']:.3f}) | "
            f"per-bin SNR={[round(float(x), 2) for x in (da1_true / sig_da)]}"
        )

    # --- 2d. Joint Independent 3x2pt (R >= 6 Mpc/h) + Small-Scale SR (R in [2, 6] Mpc/h) ---
    print("\n  [2d] Joint UNIONS 3x2pt (R >= 6 Mpc/h) + Independent Small-Scale SR (R in [2, 6] Mpc/h):")
    from ia_3x2pt_engine import (
        IAParams,
        Theory3x2ptTATT,
        build_default_survey,
        build_fit_model,
        build_layout,
        compute_fisher as compute_3x2pt_fisher,
    )

    cosmo_fid = build_ccl_cosmo()
    for tag, lkind_3x2, lkind_sr, overlap in [
        ("lsx", "lsx", "lsx", False),
        ("lsx_frostz", "lsx_frostz", "lsx+frostz", True),
    ]:
        survey = build_default_survey(lens_kind=lkind_3x2, include_overlapping_gl=overlap)
        engine = Theory3x2ptTATT(survey)
        layout = build_layout(survey, cosmo_fid)
        cls_fid = engine.compute_all_cls(
            FIDUCIAL_COSMO,
            IAParams(A1=0.83, A2=0.0, b_TA=0.0, eta1=0.0, eta2=0.0),
        )
        cov_3x2 = engine.compute_covariance(cls_fid, layout)
        sr = build_sr_likelihood(lens_kind=lkind_sr, r_min_mpch=2.0, r_max_mpch=6.0)

        tag_joint: dict[str, Any] = {}
        for ia_3x2, ia_sr in [("nla_z", "nla_z"), ("tatt", "tatt"), ("nla_perbin", "perbin")]:
            m_3x2 = build_fit_model(survey, ia_model=ia_3x2)
            f_3x2 = compute_3x2pt_fisher(engine, layout, m_3x2, cov_3x2)

            m_sr = sr.build_parameterized_model(
                ia_model=ia_sr, free_dz_s=True, free_dz_l=True, free_m_s=True, use_unions_dz_prior=True
            )
            f_sr = sr.compute_fisher(m_sr)

            # Map shared parameters between SR and 3x2pt (exact 1-to-1 match on dz_s, dz_l, m_s, IA)
            name_map_sr_to_3x2: dict[str, str] = {}
            for j in range(4):
                name_map_sr_to_3x2[f"dz_s{j+1}"] = f"dz_s_{j}"
                name_map_sr_to_3x2[f"m_s{j+1}"] = f"m_{j}"
                name_map_sr_to_3x2[f"A1_b{j+1}"] = f"A1_b{j}"
            for i in range(len(survey.lenses)):
                name_map_sr_to_3x2[f"dz_l{i+1}"] = f"dz_l_{i}"
            for p in ("A1", "eta1", "A2", "eta2", "b_TA"):
                name_map_sr_to_3x2[p] = p

            sr_names = m_sr["param_names"]
            shared_sr_idx = [k for k, nm in enumerate(sr_names) if name_map_sr_to_3x2.get(nm) in m_3x2.param_names]
            nuis_sr_idx = [k for k in range(len(sr_names)) if k not in shared_sr_idx]

            f_sr_marg_base = f_sr["fisher_data"].copy()
            for k in nuis_sr_idx:
                f_sr_marg_base[k, k] += m_sr["prior_prec"][k, k]
            f_ss = f_sr_marg_base[np.ix_(shared_sr_idx, shared_sr_idx)]
            if nuis_sr_idx:
                f_sn = f_sr_marg_base[np.ix_(shared_sr_idx, nuis_sr_idx)]
                f_nn = f_sr_marg_base[np.ix_(nuis_sr_idx, nuis_sr_idx)]
                f_sr_eff = f_ss - f_sn @ np.linalg.solve(f_nn, f_sn.T)
            else:
                f_sr_eff = f_ss

            f_joint_tot = f_3x2["fisher_tot"].copy()
            idx_3x2 = [m_3x2.param_names.index(name_map_sr_to_3x2[sr_names[k]]) for k in shared_sr_idx]
            for a, ia_idx in enumerate(idx_3x2):
                for b, ib_idx in enumerate(idx_3x2):
                    f_joint_tot[ia_idx, ib_idx] += f_sr_eff[a, b]

            diag_j = np.sqrt(np.maximum(np.diag(f_joint_tot), 1e-30))
            cov_joint = np.linalg.inv(f_joint_tot / np.outer(diag_j, diag_j)) / np.outer(diag_j, diag_j)
            sig_joint = dict(zip(m_3x2.param_names, np.sqrt(np.diag(cov_joint)).tolist()))
            sig_3x2 = f_3x2["sigmas"]

            s8_gain = 100.0 * (1.0 - sig_joint["S8"] / sig_3x2["S8"])
            om_gain = 100.0 * (1.0 - sig_joint["Omega_m"] / sig_3x2["Omega_m"])
            keep_keys = ("S8", "Omega_m", "A1", "eta1", "A2", "b_TA", "dz_s_0", "dz_s_1", "dz_s_2", "dz_s_3", "A1_b0", "A1_b1", "A1_b2", "A1_b3")
            tag_joint[ia_3x2] = {
                "sigma_S8_3x2pt": sig_3x2["S8"],
                "sigma_S8_3x2pt_plus_SR": sig_joint["S8"],
                "S8_improvement_pct": s8_gain,
                "sigma_Om_3x2pt": sig_3x2["Omega_m"],
                "sigma_Om_3x2pt_plus_SR": sig_joint["Omega_m"],
                "Om_improvement_pct": om_gain,
                "sigmas_3x2pt": {k: sig_3x2[k] for k in keep_keys if k in sig_3x2},
                "sigmas_joint": {k: sig_joint[k] for k in keep_keys if k in sig_joint},
            }
            print(
                f"    {tag:<11} [{ia_3x2:<10}]: sig(S8) {sig_3x2['S8']:.5f} -> {sig_joint['S8']:.5f} ({s8_gain:+.1f}%), "
                f"sig(Om) {sig_3x2['Omega_m']:.5f} -> {sig_joint['Omega_m']:.5f} ({om_gain:+.1f}%)"
            )
        out["joint_3x2pt_plus_sr"][tag] = tag_joint

    return out


def main() -> None:
    t0 = time.time()
    summary = {
        "metadata": {
            "fiducial_cosmo": FIDUCIAL_COSMO,
            "area_deg2": 4099.0,
            "r_fiducial_mpch": [2.0, 6.0],
        },
        "study1_cancellation_audit": run_study1_cancellation_audit(),
        "study2_photoz_ia_and_blue_crossing": run_study2_photoz_ia_and_blue_crossing(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    res_dir = THEORY_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / "shear_ratio_study_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved complete Shear-Ratio study summary to {out_path} in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
