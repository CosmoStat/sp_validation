"""Run Wave 3 Theory Study: UNIONS 3x2pt + Higher-Order (Peaks & Wavelets).

Quantifies:
  1. Calibration cross-check vs River 3 Wave 4 `narcissus.nbody` tomographic cosmic shear.
  2. Recovery of the Wave 1 ~70% baryonic PCA2 sigma(S_8) penalty when adding
     multi-scale aperture-mass peaks and spherical wavelet scattering (S1, S2, S1^x),
     both idealized and with 18-tile / 30-tile MegaCam Balrog crowding marginalized.
  3. Simultaneous separation of out-of-family baryonic suppression (FLAMINGO fgas-8sigma)
     and blue-source IA size zero-crossing (Mix-StrongCross): degeneracy correlations,
     signal-space angles, bias budgets, and internal slope detection SNR |c1|/sigma(c1).
  4. Probe ablation (peaks vs S1 vs S2 vs S1^x) and 2pt x HO cross-covariance sweep.

Outputs distilled JSON to `results/higher_order_3x2pt_summary.json`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from higher_order_3x2pt_theory import (
    FID_COSMO,
    Joint3x2ptHigherOrderEngine,
    build_blue_ia_truth_profiles,
    build_joint_baryonic_pca_modes,
    build_joint_jacobian_and_priors,
    eval_joint_fisher,
)
from scale_cuts_baryons import (
    build_survey,
    coev_b3nl,
    coev_bs2,
    lazeyras_b2,
)


def make_probe_mask(
    engine: Joint3x2ptHigherOrderEngine,
    mask_2pt: np.ndarray,
    include_peaks: bool = False,
    include_s1: bool = False,
    include_s2: bool = False,
    include_s1x: bool = False,
    high_peaks_only: bool = False,
) -> np.ndarray:
    """Build boolean mask over the concatenated [2pt, peaks, S1, S2, S1^x] vector."""
    m = np.zeros(engine.slices.n_tot, dtype=bool)
    m[engine.slices.sl_2pt] = mask_2pt
    if include_peaks:
        if high_peaks_only:
            pk_m = np.zeros((engine.n_scales, engine.n_s, engine.n_nu), dtype=bool)
            pk_m[:, :, engine.nu_centers >= 2.5] = True
            m[engine.slices.sl_peaks] = pk_m.ravel()
        else:
            m[engine.slices.sl_peaks] = True
    if include_s1:
        m[engine.slices.sl_s1] = True
    if include_s2:
        m[engine.slices.sl_s2] = True
    if include_s1x:
        m[engine.slices.sl_s1x] = True
    return m


def make_shear_only_2pt_mask(engine: Joint3x2ptHigherOrderEngine) -> np.ndarray:
    """2pt mask selecting only cosmic shear xi_+ (>=2.5') and xi_- (>=25')."""
    m = engine.base.scale_cut_mask(R_min_w=6.0, R_min_gt=6.0, theta_min_xip=2.5, theta_min_xim=25.0)
    nt = engine.base.n_theta
    n_gg = len(engine.base.gg_pairs) * nt
    n_gl = len(engine.base.gl_pairs) * nt
    m[: n_gg + n_gl] = False
    return m


def run_study(out_json: Path) -> dict:
    t0 = time.time()
    out: dict = {
        "meta": {
            "fid_cosmo": FID_COSMO,
            "theta_scales_arcmin": [2.0, 4.0, 8.0, 16.0],
            "peak_nu_edges": [-1.5, 0.5, 1.5, 2.5, 3.5, 4.5, 6.0],
            "R_min_mpc_h": 6.0,
            "theta_min_xip_arcmin": 2.5,
            "theta_min_xim_arcmin": 25.0,
        },
        "samples": {},
    }

    for sample in ["lsx", "frostz"]:
        ts = time.time()
        print(f"\n=== Running sample: {sample} ===")
        survey = build_survey(sample)
        engine = Joint3x2ptHigherOrderEngine(survey)
        dv_fid = engine.full_data_vector(cosmo=engine.base.cosmo_fid, b1=survey.b1_fid)
        cov_joint = engine.build_joint_covariance(dv_fid, rho_cross_scale=1.0)
        mask_2pt = engine.base.scale_cut_mask(
            R_min_w=6.0, R_min_gt=6.0, theta_min_xip=2.5, theta_min_xim=25.0
        )

        # Build Jacobian with Balrog crowding (18-tile) included
        derivs, priors_18, d_Om, d_S8 = build_joint_jacobian_and_priors(
            engine, ia_mode="cheb1", include_crowding=True, crowding_tiles=18
        )
        priors_30 = dict(priors_18)
        priors_30["c_m"] = priors_18["c_m"] * math.sqrt(18.0 / 30.0)
        priors_30["c_n"] = priors_18["c_n"] * math.sqrt(18.0 / 30.0)

        # 1. Calibration check vs River 3 Wave 4 cosmic-shear-only benchmark
        if sample == "lsx":
            m_sh_2pt = make_probe_mask(engine, make_shear_only_2pt_mask(engine))
            m_sh_all = make_probe_mask(
                engine,
                make_shear_only_2pt_mask(engine),
                include_peaks=True,
                include_s1=True,
                include_s2=True,
                include_s1x=True,
            )
            p_sh = [
                "logA", "omch2", "ombh2", "h", "n_s",
                "logT_AGN", "A_IA", "eta_IA",
                *[f"dz_s_{i}" for i in range(engine.n_s)],
                *[f"m_s_{i}" for i in range(engine.n_s)],
            ]
            priors_r3w4 = dict(priors_18)
            priors_r3w4["A_IA"] = 1.0
            priors_r3w4["logT_AGN"] = 0.5
            r_sh_2pt = eval_joint_fisher(
                derivs, priors_r3w4, d_Om, d_S8, cov_joint, m_sh_2pt, p_sh
            )
            r_sh_all = eval_joint_fisher(
                derivs, priors_r3w4, d_Om, d_S8, cov_joint, m_sh_all, p_sh
            )
            fom_ratio_sh = r_sh_all["fom_2d"] / r_sh_2pt["fom_2d"]
            out["narcissus_calibration_check"] = {
                "cosmic_shear_2pt_sigma_S8": r_sh_2pt["sigma_S8"],
                "cosmic_shear_2pt_sigma_Om": r_sh_2pt["sigma_Om"],
                "cosmic_shear_joint_sigma_S8": r_sh_all["sigma_S8"],
                "cosmic_shear_joint_sigma_Om": r_sh_all["sigma_Om"],
                "cosmic_shear_fom_boost": fom_ratio_sh,
                "river3_wave4_target_fom_boost": "1.76x (Hartlap) / 2.23x (LW)",
            }
            print(
                f"  [Calib vs R3W4 cosmic shear] sigma(S8): {r_sh_2pt['sigma_S8']:.4f} -> "
                f"{r_sh_all['sigma_S8']:.4f}, sigma(Om): {r_sh_2pt['sigma_Om']:.4f} -> "
                f"{r_sh_all['sigma_Om']:.4f}, FoM boost = {fom_ratio_sh:.2f}x"
            )

        # Common 1-loop coevolution EFT + nuisance parameter lists
        n_l, n_s = engine.n_l, engine.n_s
        base_cosmo = ["logA", "omch2", "ombh2", "h", "n_s"]
        eft_nuis = (
            [f"b1_{i}" for i in range(n_l)]
            + [f"b2_{i}" for i in range(n_l)]
            + [f"bk2_{i}" for i in range(n_l)]
            + [f"dz_l_{i}" for i in range(n_l)]
            + [f"dz_s_{i}" for i in range(n_s)]
            + [f"m_s_{i}" for i in range(n_s)]
        )
        p_hmcode_nla = base_cosmo + ["logT_AGN", "A_IA", "eta_IA"] + eft_nuis
        p_hmcode_cheb = base_cosmo + ["logT_AGN", "ia_c0", "ia_c1"] + eft_nuis
        p_pca_nla = base_cosmo + ["A_IA", "eta_IA"] + eft_nuis
        p_pca_cheb = base_cosmo + ["ia_c0", "ia_c1"] + eft_nuis

        # Probe masks
        probes = {
            "2pt_only": make_probe_mask(engine, mask_2pt),
            "2pt_peaks": make_probe_mask(engine, mask_2pt, include_peaks=True),
            "2pt_wavelets": make_probe_mask(
                engine, mask_2pt, include_s1=True, include_s2=True, include_s1x=True
            ),
            "2pt_peaks_wavelets": make_probe_mask(
                engine,
                mask_2pt,
                include_peaks=True,
                include_s1=True,
                include_s2=True,
                include_s1x=True,
            ),
            "2pt_peaks_wavelets_balrog18": make_probe_mask(
                engine,
                mask_2pt,
                include_peaks=True,
                include_s1=True,
                include_s2=True,
                include_s1x=True,
            ),
            "2pt_peaks_wavelets_balrog30": make_probe_mask(
                engine,
                mask_2pt,
                include_peaks=True,
                include_s1=True,
                include_s2=True,
                include_s1x=True,
            ),
        }

        # Synthetic truth injections for bias & separation audit
        b1_0 = survey.b1_fid.copy()
        b2_0 = lazeyras_b2(b1_0)
        bs2_0 = coev_bs2(b1_0)
        b3nl_0 = coev_b3nl(b1_0)
        ia_truths = build_blue_ia_truth_profiles(survey.z_means_s)

        dv_flamingo = engine.full_data_vector(
            cosmo=engine.base.cosmo_dmo,
            b1=b1_0,
            b2=b2_0,
            bs2=bs2_0,
            b3nl=b3nl_0,
            baryon_S_kz=engine.base.baryon_suite["FLAMINGO_strong"],
        )
        dv_blue_ia = engine.full_data_vector(
            cosmo=engine.base.cosmo_fid,
            b1=b1_0,
            A1_z_fn=ia_truths["Mix-StrongCross"],
        )
        dv_joint_stress = engine.full_data_vector(
            cosmo=engine.base.cosmo_dmo,
            b1=b1_0,
            b2=b2_0,
            bs2=bs2_0,
            b3nl=b3nl_0,
            A1_z_fn=ia_truths["Mix-StrongCross"],
            baryon_S_kz=engine.base.baryon_suite["FLAMINGO_strong"],
        )
        # Note: subtract 1-loop EFT reference when isolating pure baryonic/IA shifts,
        # or keep full 1-loop (EFT parameters absorb 1-loop!)
        dv_1loop_ref = engine.full_data_vector(
            cosmo=engine.base.cosmo_fid,
            b1=b1_0,
            b2=b2_0,
            bs2=bs2_0,
            b3nl=b3nl_0,
        )
        injections = {
            "FLAMINGO_strong": dv_flamingo - dv_1loop_ref,
            "Mix_StrongCross": dv_blue_ia - dv_fid,
            "FLAMINGO_plus_BlueIA": dv_joint_stress - dv_1loop_ref,
        }

        # True Chebyshev slope c1 of Mix-StrongCross for internal detection SNR |c1_true|/sigma(c1)
        # Fit c0 + c1 * u(z_means_s) to Mix-StrongCross bin means
        u_bins = np.clip(2.0 * (survey.z_means_s - 0.25) / (1.15 - 0.25) - 1.0, -1.5, 1.5)
        a1_mix_strong = ia_truths["Mix-StrongCross"](survey.z_means_s)
        c1_true_mix_strong = float(np.polyfit(u_bins, a1_mix_strong, 1)[0])

        sample_res: dict = {
            "c1_true_Mix_StrongCross": c1_true_mix_strong,
            "probes": {},
            "ablation": {},
            "cross_cov_sweep": {},
        }

        # 2. Evaluate all models x probes
        for pname, m_full in probes.items():
            use_crowd = pname.endswith("balrog18") or pname.endswith("balrog30")
            pr = priors_30 if pname.endswith("balrog30") else priors_18
            crowd_p = ["c_m", "c_n"] if use_crowd else []

            pca2_modes, pca_sv = build_joint_baryonic_pca_modes(
                engine, cov_joint, m_full, n_modes=2
            )
            # True out-of-family leave-one-out PCA2 (excluding FLAMINGO_strong from SVD)
            pca2_loo_modes, _ = build_joint_baryonic_pca_modes(
                engine,
                cov_joint,
                m_full,
                n_modes=2,
                exclude_models=("FLAMINGO_strong",),
            )

            probe_dict: dict = {
                "n_data": int(np.sum(m_full)),
                "pca_singular_values": [float(x) for x in pca_sv[:4]],
                "models": {},
            }

            model_specs = [
                ("HMCode_NLAz", p_hmcode_nla + crowd_p, None, None),
                ("HMCode_Cheb1", p_hmcode_cheb + crowd_p, None, None),
                ("PCA2_NLAz", p_pca_nla + crowd_p, pca2_modes, ["pca_1", "pca_2"]),
                ("PCA2_Cheb1", p_pca_cheb + crowd_p, pca2_modes, ["pca_1", "pca_2"]),
                ("PCA2_LOO_Cheb1", p_pca_cheb + crowd_p, pca2_loo_modes, ["pca_1", "pca_2"]),
            ]

            for mname, plist, emodes, enames in model_specs:
                res_m = eval_joint_fisher(
                    derivs,
                    pr,
                    d_Om,
                    d_S8,
                    cov_joint,
                    m_full,
                    plist,
                    extra_modes=emodes,
                    extra_names=enames,
                )
                # Add internal blue-IA slope detection SNR if Cheb1
                if "ia_c1" in res_m["sigmas"]:
                    res_m["blue_ia_slope_snr"] = abs(c1_true_mix_strong) / res_m["sigmas"]["ia_c1"]

                # Evaluate bias under the 3 stress injections
                res_m["biases"] = {}
                for iname, dd in injections.items():
                    rb = eval_joint_fisher(
                        derivs,
                        pr,
                        d_Om,
                        d_S8,
                        cov_joint,
                        m_full,
                        plist,
                        extra_modes=emodes,
                        extra_names=enames,
                        delta_d_full=dd,
                    )
                    res_m["biases"][iname] = {
                        "bias_S8_sig": rb["bias_S8_sig"],
                        "bias_Om_sig": rb["bias_Om_sig"],
                        "bias_2d_sig": rb["bias_2d_sig"],
                        "chi2_resid": rb["chi2_resid"],
                    }
                probe_dict["models"][mname] = res_m

            sample_res["probes"][pname] = probe_dict

        # Compute headline PCA2 recovery metrics for quick reading
        s8_2pt_hm = sample_res["probes"]["2pt_only"]["models"]["HMCode_NLAz"]["sigma_S8"]
        s8_2pt_pca2 = sample_res["probes"]["2pt_only"]["models"]["PCA2_NLAz"]["sigma_S8"]
        pen_2pt = (s8_2pt_pca2 / s8_2pt_hm - 1.0) * 100.0
        print(
            f"  [2pt only] sigma(S8): HMCode={s8_2pt_hm:.4f}, PCA2={s8_2pt_pca2:.4f} "
            f"(penalty = +{pen_2pt:.1f}%)"
        )
        for pname in [
            "2pt_peaks",
            "2pt_wavelets",
            "2pt_peaks_wavelets",
            "2pt_peaks_wavelets_balrog18",
            "2pt_peaks_wavelets_balrog30",
        ]:
            s8_p = sample_res["probes"][pname]["models"]["PCA2_NLAz"]["sigma_S8"]
            s8_pc = sample_res["probes"][pname]["models"]["PCA2_Cheb1"]["sigma_S8"]
            fom_p = (
                sample_res["probes"][pname]["models"]["PCA2_Cheb1"]["fom_2d"]
                / sample_res["probes"]["2pt_only"]["models"]["PCA2_Cheb1"]["fom_2d"]
            )
            snr_c1 = sample_res["probes"][pname]["models"]["PCA2_Cheb1"]["blue_ia_slope_snr"]
            # Fraction of PCA2 penalty recovered relative to 2pt HMCode baseline
            rec_frac = (s8_2pt_pca2 - s8_p) / max(s8_2pt_pca2 - s8_2pt_hm, 1e-9) * 100.0
            print(
                f"  [{pname:28s}] PCA2+NLA s(S8)={s8_p:.4f} (recov={rec_frac:5.1f}% of penalty), "
                f"PCA2+Cheb1 s(S8)={s8_pc:.4f}, FoM={fom_p:.2f}x, blue-IA SNR={snr_c1:.2f}s"
            )

        # 3. Probe ablation (which HO piece drives PCA2 & blue-IA breaking?)
        ablation_masks = {
            "2pt_only": make_probe_mask(engine, mask_2pt),
            "2pt_high_peaks_nu>=2.5": make_probe_mask(
                engine, mask_2pt, include_peaks=True, high_peaks_only=True
            ),
            "2pt_all_peaks": make_probe_mask(engine, mask_2pt, include_peaks=True),
            "2pt_S1_only": make_probe_mask(engine, mask_2pt, include_s1=True),
            "2pt_S2_only": make_probe_mask(engine, mask_2pt, include_s2=True),
            "2pt_S1x_only": make_probe_mask(engine, mask_2pt, include_s1x=True),
            "2pt_all_wavelets": make_probe_mask(
                engine, mask_2pt, include_s1=True, include_s2=True, include_s1x=True
            ),
            "2pt_all_HO": make_probe_mask(
                engine,
                mask_2pt,
                include_peaks=True,
                include_s1=True,
                include_s2=True,
                include_s1x=True,
            ),
        }
        for aname, amask in ablation_masks.items():
            pca2_m, _ = build_joint_baryonic_pca_modes(engine, cov_joint, amask, n_modes=2)
            r_ab = eval_joint_fisher(
                derivs,
                priors_18,
                d_Om,
                d_S8,
                cov_joint,
                amask,
                p_pca_cheb,
                extra_modes=pca2_m,
                extra_names=["pca_1", "pca_2"],
            )
            sample_res["ablation"][aname] = {
                "sigma_S8": r_ab["sigma_S8"],
                "sigma_Om": r_ab["sigma_Om"],
                "fom_2d": r_ab["fom_2d"],
                "sigma_pca1": r_ab["sigmas"]["pca_1"],
                "sigma_pca2": r_ab["sigmas"]["pca_2"],
                "sigma_ia_c1": r_ab["sigmas"]["ia_c1"],
                "blue_ia_slope_snr": abs(c1_true_mix_strong) / r_ab["sigmas"]["ia_c1"],
                "r(S8,pca_1)": r_ab["corrs"]["r(S8,pca_1)"],
                "r(S8,pca_2)": r_ab["corrs"]["r(S8,pca_2)"],
                "r(pca_2,ia_c1)": r_ab["corrs"]["r(pca_2,ia_c1)"],
            }

        # 4. Cross-covariance sensitivity sweep (rho_cross_scale in {0.0, 0.5, 1.0, 1.25})
        m_all = probes["2pt_peaks_wavelets"]
        for rho_s in [0.0, 0.5, 1.0, 1.25]:
            cov_r = engine.build_joint_covariance(dv_fid, rho_cross_scale=rho_s)
            pca2_r, _ = build_joint_baryonic_pca_modes(engine, cov_r, m_all, n_modes=2)
            r_sw = eval_joint_fisher(
                derivs,
                priors_18,
                d_Om,
                d_S8,
                cov_r,
                m_all,
                p_pca_cheb + ["c_m", "c_n"],
                extra_modes=pca2_r,
                extra_names=["pca_1", "pca_2"],
            )
            sample_res["cross_cov_sweep"][f"rho_{rho_s:.2f}"] = {
                "sigma_S8": r_sw["sigma_S8"],
                "sigma_Om": r_sw["sigma_Om"],
                "fom_2d": r_sw["fom_2d"],
                "blue_ia_slope_snr": abs(c1_true_mix_strong) / r_sw["sigmas"]["ia_c1"],
            }

        out["samples"][sample] = sample_res
        print(f"  Completed {sample} in {time.time() - ts:.1f}s")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2))
    print(f"\nSaved results to {out_json} (total {time.time() - t0:.1f}s)")
    return out


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parent / "results" / "higher_order_3x2pt_summary.json"
    run_study(out_path)
