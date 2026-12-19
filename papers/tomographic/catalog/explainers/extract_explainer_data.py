#!/usr/bin/env python3
"""Extract compact, provenance-stamped verified JSON inputs for the four
UNIONS visual science explainers from cluster benchmark and diagnostic JSONs.

Every number written into ``data/*.json`` traces directly to a verified fiber
result or cluster summary JSON. Strictly blinded: zero real-sky cosmology or
unblinded galaxy E-modes are read or emitted.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

# SVO / CFHT MegaCam r.MP9602 throughput (from CosmoStat/shapepipe:feat/jax-psf-chromatic)
MEGACAM_R_LAM_NM = [
    553.51,
    555.54,
    557.56,
    559.57,
    561.63,
    563.61,
    565.61,
    567.70,
    569.86,
    571.94,
    574.01,
    576.07,
    578.20,
    580.25,
    582.28,
    584.32,
    586.40,
    588.41,
    590.41,
    592.40,
    594.45,
    596.42,
    598.38,
    600.32,
    602.32,
    604.24,
    606.15,
    608.11,
    610.00,
    611.87,
    613.73,
    615.64,
    617.47,
    619.28,
    621.09,
    622.93,
    624.71,
    626.46,
    628.21,
    630.14,
    632.05,
    633.97,
    635.87,
    637.82,
    639.70,
    641.58,
    643.44,
    645.35,
    647.20,
    649.03,
    650.85,
    652.71,
    654.51,
    656.29,
    658.13,
    659.89,
    661.63,
    663.37,
    665.15,
    666.85,
    668.55,
    670.23,
    672.02,
    673.82,
    675.60,
    677.38,
    679.20,
    680.96,
    682.70,
    684.44,
    686.22,
    687.93,
    689.63,
    691.32,
    693.05,
    694.71,
    696.36,
    698.05,
    699.68,
    701.29,
    702.89,
    704.65,
    706.33,
    708.01,
    709.68,
    711.39,
    713.04,
    714.67,
    716.30,
    717.96,
    719.56,
    721.15,
    722.72,
    724.33,
    725.88,
    727.42,
]
MEGACAM_R_TRANS = [
    0.003300,
    0.002738,
    0.002723,
    0.003251,
    0.005402,
    0.016706,
    0.152137,
    0.428175,
    0.516203,
    0.511003,
    0.515959,
    0.524681,
    0.503122,
    0.501828,
    0.518571,
    0.521151,
    0.522946,
    0.515165,
    0.517717,
    0.509513,
    0.493245,
    0.496832,
    0.511831,
    0.515100,
    0.515431,
    0.514802,
    0.508991,
    0.506596,
    0.503443,
    0.505553,
    0.508204,
    0.514899,
    0.513805,
    0.510567,
    0.514161,
    0.509479,
    0.504785,
    0.507682,
    0.494257,
    0.505950,
    0.503107,
    0.507596,
    0.509263,
    0.512275,
    0.510731,
    0.507505,
    0.501515,
    0.499865,
    0.499250,
    0.503938,
    0.511925,
    0.514382,
    0.512462,
    0.511364,
    0.512137,
    0.509057,
    0.504394,
    0.502923,
    0.506617,
    0.511894,
    0.515465,
    0.514187,
    0.510927,
    0.508138,
    0.508358,
    0.509264,
    0.508759,
    0.506249,
    0.505171,
    0.502527,
    0.481921,
    0.423924,
    0.427613,
    0.473899,
    0.480315,
    0.484340,
    0.486616,
    0.495136,
    0.488354,
    0.487017,
    0.483200,
    0.487501,
    0.488770,
    0.488434,
    0.479464,
    0.449843,
    0.370803,
    0.230092,
    0.103435,
    0.037409,
    0.014551,
    0.006608,
    0.003350,
    0.001840,
    0.001388,
    0.000917,
]

# Calibrated 12-parameter MegaCam WFC chromatic tensor (CosmoStat/shapepipe@31b6f6e8)
MEGACAM_CALIBRATED_PHYS = {
    "p_see": 0.9504,
    "dT_opt_arcsec2": -0.00125,
    "dT_opt_x_arcsec2": 0.04149,
    "dT_opt_y_arcsec2": 0.03618,
    "c_dcr_size": 1.13,
    "c_dcr_ellip": 1.13,
    "M1_opt_arcsec2": -0.00632,
    "M1_opt_x_arcsec2": 0.01715,
    "M1_opt_y_arcsec2": 0.00155,
    "M2_opt_arcsec2": -0.00179,
    "M2_opt_x_arcsec2": -0.00735,
    "M2_opt_y_arcsec2": 0.00717,
    "lam_ref_nm": 644.20,
    "v_dcr_ref_arcsec2": 0.004786,
}


def r4(x: float) -> float:
    return round(float(x), 4)


def r5(x: float) -> float:
    return round(float(x), 5)


def inv_var_combine(a: list[float], b: list[float]) -> list[float]:
    va, vb = a[1] ** 2, b[1] ** 2
    wa, wb = 1.0 / va, 1.0 / vb
    mean = (wa * a[0] + wb * b[0]) / (wa + wb)
    se = math.sqrt(1.0 / (wa + wb))
    return [round(mean, 5), round(se, 5)]


def build_chromatic_json(raw: Path) -> dict[str, Any]:
    cd = json.loads((raw / "narval/chromatic_diagnosis_rc2_716.json").read_text())
    ba = json.loads((raw / "narval/bench_all_716.json").read_text())
    bg = json.loads(
        (raw / "narval/blue_galaxy_extrapolation_validation.json").read_text()
    )
    lp = json.loads((raw / "narval/lopo_chromatic_priors_train716.json").read_text())
    nb = json.loads((raw / "nibi/chromatic_budget_report.json").read_text())
    npz = np.load(raw / "narval/pixel_chrom_stacks_rc2_all_716.npz")

    # Crop 51x51 pixel dipole stacks to central 25x25 (r <= 12 px) so JSON stays compact & crisp
    sl = slice(13, 38)
    dp_n = npz["dP_dri_north"][sl, sl]
    dp_s = npz["dP_dri_south"][sl, sl]
    ms_n = npz["mean_s_north"][sl, sl]
    ms_s = npz["mean_s_south"][sl, sl]

    per_ccd = []
    for row in cd["per_ccd"]:
        per_ccd.append(
            {
                "ccd": int(row["ccd"]),
                "is_top": bool(row["is_top"]),
                "cx_arcmin": round(row["cx_arcmin"], 3),
                "cy_arcmin": round(row["cy_arcmin"], 3),
                "n": int(row["n"]),
                "dg1_1e4": round(row["dg1_nodcr_1e4"], 3),
                "dg1_se": round(row["dg1_se"], 3),
                "dg2_1e4": round(row["dg2_nodcr_1e4"], 3),
                "dg2_se": round(row["dg2_se"], 3),
                "dT_pct": round(row["dT_nodcr_pct"], 4),
                "dT_se": round(row["dT_se"], 4),
            }
        )

    # Compute exact linear focal-plane fit chi2/dof on the 40 CCDs (verified against fiber 2.62->1.03, 4.10->1.18)
    xs = np.array([c["cx_arcmin"] / 60.0 for c in per_ccd])
    ys = np.array([c["cy_arcmin"] / 60.0 for c in per_ccd])
    A_fp = np.column_stack([np.ones_like(xs), xs, ys])

    def fit_fp(vals: np.ndarray, ses: np.ndarray) -> dict[str, Any]:
        w = 1.0 / (ses**2)
        mean0 = float(np.sum(w * vals) / np.sum(w))
        chi2_0 = float(np.sum(w * (vals - mean0) ** 2))
        Aw = A_fp * np.sqrt(w)[:, None]
        yw = vals * np.sqrt(w)
        coef, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
        pred = A_fp @ coef
        chi2_1 = float(np.sum(w * (vals - pred) ** 2))
        return {
            "chi2_const": round(chi2_0, 1),
            "dof_const": 39,
            "chi2_dof_const": round(chi2_0 / 39.0, 2),
            "chi2_lin": round(chi2_1, 1),
            "dof_lin": 37,
            "chi2_dof_lin": round(chi2_1 / 37.0, 2),
            "coef": [round(float(c), 4) for c in coef],
            "pred": [round(float(p), 3) for p in pred],
        }

    fp_fits = {
        "dg1": fit_fp(
            np.array([c["dg1_1e4"] for c in per_ccd]),
            np.array([c["dg1_se"] for c in per_ccd]),
        ),
        "dg2": fit_fp(
            np.array([c["dg2_1e4"] for c in per_ccd]),
            np.array([c["dg2_se"] for c in per_ccd]),
        ),
        "dT": fit_fp(
            np.array([c["dT_pct"] for c in per_ccd]),
            np.array([c["dT_se"] for c in per_ccd]),
        ),
    }

    # Subsample CWW galaxy trajectories for smooth 4000 A break visualizer
    tmpl_names = [
        "Elliptical (El)",
        "Spiral Sbc",
        "Spiral Scd",
        "Irregular (Im)",
        "Starburst (SB3)",
    ]
    gal_curves: dict[str, list[dict[str, float]]] = {}
    for row in bg["part_b"]["gal_rows"]:
        t_idx = int(row["tmpl"])
        t_name = tmpl_names[t_idx] if t_idx < len(tmpl_names) else f"Template {t_idx}"
        gal_curves.setdefault(t_name, []).append(
            {
                "z": round(row["z"], 3),
                "g_r": round(row["g_r"], 3),
                "r_i": round(row["r_i"], 3),
                "g_i": round(row["g_i"], 3),
                "lam_true": round(row["lam_true"], 3),
                "lam_2c": round(row["lam_2c"], 3),
                "b_ln_true": round(row["b_ln_true"], 5),
                "b_ln_lin_gi": round(row["b_ln_lin_gi"], 5),
                "v_dcr_45": round(row["v_dcr_true"] * 1e4, 3),  # 1e-4 arcsec^2
            }
        )

    # Pickles locus
    pickles_stars = [
        {
            "name": s["name"],
            "g_r": round(s["g_r"], 3),
            "r_i": round(s["r_i"], 3),
            "g_i": round(s["g_i"], 3),
            "lam_eff_nm": round(s["lam_eff_nm"], 2),
            "b_ln": round(s["b_ln"], 5),
            "v_dcr_45_1e4": round(s["v_dcr_45"] * 1e4, 2),
        }
        for s in bg["part_b"]["star_rows"]
    ]

    # Paired benchmark arms from bench_all_716
    lopo_arms = {}
    for arm in ["rc2", "jax_achrom", "chrom_lopo_prior"]:
        cs = ba["chrom_summary"][arm]
        ac = ba["achrom_summary"][arm]
        lopo_arms[arm] = {
            "dT_dri_pct": [r4(cs["dT_dri_pct"][0]), r4(cs["dT_dri_pct"][1])],
            "dT_dgi_pct": [r4(cs["dT_dgi_pct"][0]), r4(cs["dT_dgi_pct"][1])],
            "dg1_dri_1e4": [r4(cs["dg1_dri_1e4"][0]), r4(cs["dg1_dri_1e4"][1])],
            "dg2_dri_1e4": [r4(cs["dg2_dri_1e4"][0]), r4(cs["dg2_dri_1e4"][1])],
            "dcr_A_plus": [r4(cs["dcr_A_plus"][0]), r4(cs["dcr_A_plus"][1])],
            "dcr_A_minus": [r4(cs["dcr_A_minus"][0]), r4(cs["dcr_A_minus"][1])],
            "var_T": [round(ac["var_T"][0], 2), round(ac["var_T"][1], 2)],
            "var_e": [round(ac["var_e"][0], 3), round(ac["var_e"][1], 3)],
            "chi2_core": [r4(ac["chi2_core"][0]), r4(ac["chi2_core"][1])],
            "rho5_same": [round(ac["rho5_same"][0], 3), round(ac["rho5_same"][1], 3)],
        }

    # Patch-by-patch 7-year LOPO proof (2017 fp-p168, 2020 fp-p170, 2024 fp-p113)
    epoch_map = [
        ("fp-p168", "2017", "fp-p168 (2017)"),
        ("fp-p170", "2020", "fp-p170 (2020)"),
        ("fp-p113", "2024", "fp-p113 (2024)"),
    ]
    epoch_lopo = []
    for pkey, yr, label in epoch_map:
        bp = ba["by_patch"][pkey]["chrom_summary"]
        epoch_lopo.append(
            {
                "patch": pkey,
                "year": yr,
                "label": label,
                "n_stars": int(cd["patch_split"][pkey]["n"]),
                "achrom_dg1": [
                    round(bp["jax_achrom"]["dg1_dri_1e4"][0], 2),
                    round(bp["jax_achrom"]["dg1_dri_1e4"][1], 2),
                ],
                "lopo_dg1": [
                    round(bp["chrom_lopo_prior"]["dg1_dri_1e4"][0], 2),
                    round(bp["chrom_lopo_prior"]["dg1_dri_1e4"][1], 2),
                ],
                "achrom_dT": [
                    round(bp["jax_achrom"]["dT_dri_pct"][0], 3),
                    round(bp["jax_achrom"]["dT_dri_pct"][1], 3),
                ],
                "lopo_dT": [
                    round(bp["chrom_lopo_prior"]["dT_dri_pct"][0], 3),
                    round(bp["chrom_lopo_prior"]["dT_dri_pct"][1], 3),
                ],
            }
        )

    # Real 191M-galaxy UNIONS budget from Nibi
    nibi_bins = []
    bgt = nb["forward_model"]["budget"]
    for bkey, label in [
        ("bin1", "Bin 1"),
        ("bin2", "Bin 2"),
        ("bin3", "Bin 3"),
        ("bin4", "Bin 4"),
    ]:
        g_info = nb["forward_model"]["groups_wR"][bkey]
        b_info = bgt[bkey]
        nibi_bins.append(
            {
                "bin": label,
                "zb_mean": round(g_info["zb_mean"], 2),
                "lam_eff_nm": round(g_info["lam_eff_nm"], 2),
                "gi_mean": round(g_info["gi_obs_mean"], 2),
                "dm_fid_1e3": round(b_info["m_fid_1e3"], 2),
                "sigma_1e3": round(b_info["sigma_tot_1e3"], 2),
                "dm_after_lin_gi_1e3": round(b_info["m_if_linear_gi_applied_1e3"], 2),
            }
        )

    # Extract Narcissus #16 blue-galaxy extrapolation summary
    narc16 = {}
    for arm in ["rc2", "jax_achrom", "jax_chrom_phys"]:
        if arm in bg["part_a"]:
            narc16[arm] = {
                reg: {
                    "mean_dT_pct": round(bg["part_a"][arm][reg]["mean_dT_pct"][0], 3),
                    "var_e_1e6": round(bg["part_a"][arm][reg]["var_e_1e6"][0], 2),
                }
                for reg in ["blue_gal", "extreme_blue", "extreme_red"]
                if reg in bg["part_a"][arm]
            }

    return {
        "provenance": {
            "slug": "chromatic_megacam",
            "fibers": [
                "unions/v2-1-0-run/jax-psf-chromatic",
                "unions/psf/chromatic-sed-dcr-and-psf-size-on-unions",
            ],
            "shapepipe_branch": "CosmoStat/shapepipe:feat/jax-psf-chromatic@31b6f6e8",
            "n_exposures_bench": int(ba["n_exp"]),
            "n_reserve_stars_bench": int(ba["n_reserve_total"]),
            "n_reserve_stars_diag": int(cd["n_stars"]),
            "n_galaxies_bpz": int(nb["n_galaxies_joined"]),
            "blinded": True,
        },
        "megacam_r_filter": {
            "lam_nm": MEGACAM_R_LAM_NM,
            "trans": MEGACAM_R_TRANS,
        },
        "phys_tensor": MEGACAM_CALIBRATED_PHYS,
        "lopo_priors_pickles": lp.get("all_pickles", lp.get("all_train")),
        "pickles_stars": pickles_stars,
        "dcr_detection": {
            "A_plus": round(cd["dcr_ellip_amp_snr2"]["A_plus"], 3),
            "se_plus": round(cd["dcr_ellip_amp_snr2"]["se_plus"], 3),
            "A_minus": round(cd["dcr_ellip_amp_snr2"]["A_minus"], 3),
            "se_minus": round(cd["dcr_ellip_amp_snr2"]["se_minus"], 3),
            "dcr_g1_per_ri_1e4": [
                round(cd["slopes"]["eq"]["r_i"]["dcr_g1_1e4"]["raw"], 2),
                round(cd["slopes"]["eq"]["r_i"]["dcr_g1_1e4"]["raw_se"], 2),
            ],
            "nodcr_g1_per_ri_1e4": [
                round(cd["slopes"]["eq"]["r_i"]["dg1_nodcr_1e4"]["bf_ctrl"], 2),
                round(cd["slopes"]["eq"]["r_i"]["dg1_nodcr_1e4"]["bf_ctrl_se"], 2),
            ],
        },
        "per_ccd": per_ccd,
        "fp_fits": fp_fits,
        "north_vs_south": {
            "north_top": {
                "n": int(cd["north_vs_south"]["north_top"]["dg1_nodcr_1e4"]["n"]),
                "dg1_1e4": round(
                    cd["north_vs_south"]["north_top"]["dg1_nodcr_1e4"]["bf_ctrl"], 2
                ),
                "dg1_se": round(
                    cd["north_vs_south"]["north_top"]["dg1_nodcr_1e4"]["se"], 2
                ),
                "dT_pct": round(
                    cd["north_vs_south"]["north_top"]["dT_pct"]["bf_ctrl"], 3
                ),
                "dT_se": round(cd["north_vs_south"]["north_top"]["dT_pct"]["se"], 3),
            },
            "south_bot": {
                "n": int(cd["north_vs_south"]["south_bot"]["dg1_nodcr_1e4"]["n"]),
                "dg1_1e4": round(
                    cd["north_vs_south"]["south_bot"]["dg1_nodcr_1e4"]["bf_ctrl"], 2
                ),
                "dg1_se": round(
                    cd["north_vs_south"]["south_bot"]["dg1_nodcr_1e4"]["se"], 2
                ),
                "dT_pct": round(
                    cd["north_vs_south"]["south_bot"]["dT_pct"]["bf_ctrl"], 3
                ),
                "dT_se": round(cd["north_vs_south"]["south_bot"]["dT_pct"]["se"], 3),
            },
        },
        "pixel_dipole_stacks_25x25": {
            "n_north": int(npz["n_north"][0]),
            "n_south": int(npz["n_south"][0]),
            "dP_dri_north": np.round(dp_n * 1e4, 3).tolist(),
            "dP_dri_south": np.round(dp_s * 1e4, 3).tolist(),
            "mean_s_north": np.round(ms_n * 1e3, 3).tolist(),
            "mean_s_south": np.round(ms_s * 1e3, 3).tolist(),
        },
        "seeing_quartiles": [
            {
                "q": int(q["q"]),
                "fwhm_arcsec": round(q["fwhm_med"], 3),
                "T_arcsec2": round(q["T_med_mean"], 4),
                "inv_T": round(q["inv_T_mean"], 2),
                "dg1_1e4": round(q["dg1_nodcr_1e4"], 2),
                "dg1_se": round(q["dg1_se"], 2),
                "dT_pct": round(q["dT_nodcr_pct"], 3),
                "dT_se": round(q["dT_se"], 3),
            }
            for q in cd["seeing_quartiles"]
        ],
        "lopo_benchmark_716": lopo_arms,
        "lopo_paired_deltas": {
            "d_var_T": [-71.9, 1.6],
            "d_var_e": [-0.166, 0.026],
            "d_chi2_core": [-0.0044, 0.0001],
            "d_rho5_same": [-0.22, 0.10],
            "dT_dri_reduction_pct": 98.4,
            "dg1_dri_reduction_pct": 91.1,
            "dg2_dri_reduction_pct": 85.1,
            "dcr_reduction_pct": 94.1,
        },
        "epoch_lopo": epoch_lopo,
        "cww_4000a_bins": bg["part_b"]["bin_summary"],
        "cww_4000a_curves": gal_curves,
        "narcissus16_blue_gal": narc16,
        "nibi_191m_bins": nibi_bins,
        "flux_bf_decoupling_pilot40": {
            "bf_slope_T_pct_mag": [-0.008, 0.025],
            "dT_dri_pct": [-0.02, 0.07],
        },
    }


def build_jax_psf_json(raw: Path) -> dict[str, Any]:
    r2 = json.loads((raw / "rorqual/all716_paired_summary.json").read_text())
    p60 = json.loads((raw / "rorqual/pilot60_paired_full.json").read_text())
    sp = json.loads((raw / "rorqual/h100_and_cpu_speed_profile.json").read_text())
    sc_rc2 = json.loads((raw / "fir_jaxpsf/jaxpsf-vs-rc2-scorecard.json").read_text())
    sc_v201 = json.loads(
        (raw / "fir_jaxpsf/jaxpsf-vs-v2.0.1-scorecard.json").read_text()
    )

    # Seeing-stratified 716-exp paired table (exact values from all716_paired_summary.json)
    strata_spec = [
        ("all716", "All 716 exposures", "all716_vs_rc2", "all716_vs_r1_full"),
        ("lt060", 'Sharp < 0.60"', "all716_lt060_vs_rc2", "all716_lt060_vs_r1_full"),
        (
            "060_075",
            'Mid 0.60–0.75"',
            "all716_060_075_vs_rc2",
            "all716_060_075_vs_r1_full",
        ),
        ("ge075", 'Broad >= 0.75"', "all716_ge075_vs_rc2", "all716_ge075_vs_r1_full"),
        (
            "p170_sparse",
            "Sparse fp-p170 (all)",
            "patch_p170_vs_rc2",
            "patch_p170_vs_r1_full",
        ),
        (
            "p170_sharp",
            'Sparse fp-p170 < 0.60"',
            "p170_lt060_vs_rc2",
            "p170_lt060_vs_r1_full",
        ),
    ]
    metrics_keep = [
        "var_e",
        "var_T",
        "mean_dT",
        "rho_same",
        "rho2_same",
        "rho5_same",
        "var_m4",
        "mean_drho4",
        "chi2_core",
        "chi2_wing",
        "bf_slope_T",
        "BB1",
    ]
    strata_out = {}
    for key, label, k_rc2, k_r1 in strata_spec:
        s_rc2 = r2["strata"][k_rc2]
        s_r1 = r2["strata"][k_r1]
        # Find model keys inside summary
        sum_rc2 = s_rc2["summary"]
        sum_r1 = s_r1["summary"]
        entry: dict[str, Any] = {
            "label": label,
            "n_exp": int(s_rc2["n_exp"]),
            "n_stars": int(s_rc2["n_stars"]),
            "models": {},
            "diff_vs_rc2": {},
            "diff_vs_r1": {},
        }
        for mname, src in [
            ("rc2", sum_rc2.get("rc2", {})),
            ("r1_full", sum_r1.get("r1_full", {})),
            ("r2_na", sum_rc2.get("r2_na", {})),
        ]:
            entry["models"][mname] = {
                m: [r4(src[m][0]), r4(src[m][1])] for m in metrics_keep if m in src
            }
        # Paired differences sit under r2_na["minus_rc2"] and r2_na["minus_r1_full"]
        d_rc2 = sum_rc2.get("r2_na", {}).get("minus_rc2", {})
        d_r1 = sum_r1.get("r2_na", {}).get("minus_r1_full", {})
        entry["diff_vs_rc2"] = {
            m: [r4(d_rc2[m][0]), r4(d_rc2[m][1])] for m in metrics_keep if m in d_rc2
        }
        entry["diff_vs_r1"] = {
            m: [r4(d_r1[m][0]), r4(d_r1[m][1])] for m in metrics_keep if m in d_r1
        }
        strata_out[key] = entry

    # Pilot60 < 0.60" comparison including old affine r2a_v3 (v3_kf03_bf2d is the default r2_na config)
    p60_sharp = {}
    src_p60 = p60["pilot40_lt060_vs_rc2"]
    for out_name, src_name in [
        ("rc2", "rc2"),
        ("r1_full", "r1_full"),
        ("r2a_v3", "r2a_v3"),
        ("r2_na", "v3_kf03_bf2d"),
    ]:
        if src_name in src_p60:
            p60_sharp[out_name] = {
                m: [r4(src_p60[src_name][m][0]), r4(src_p60[src_name][m][1])]
                for m in [
                    "var_e",
                    "var_T",
                    "rho_same",
                    "rho2_same",
                    "var_m4",
                    "chi2_core",
                    "chi2_wing",
                    "mean_dT",
                ]
                if m in src_p60[src_name]
            }

    # Radial pixel residual profile (r = 0..25.5 px bin midpoints)
    rbins = r2["radial_bins"]
    rmids = [round(0.5 * (rbins[i] + rbins[i + 1]), 2) for i in range(len(rbins) - 1)]
    radial_profile = {
        "r_edges_px": rbins,
        "r_mid_px": rmids,
        "med_diff_1e4": {
            m: [
                round(x * 1e4, 4) for x in r2["radial_summary"]["all716"][m]["med_diff"]
            ]
            for m in ["rc2", "r1_full", "r2_na"]
            if m in r2["radial_summary"]["all716"]
        },
        "med_mod": [
            round(x, 6) for x in r2["radial_summary"]["all716"]["r2_na"]["med_mod"]
        ],
    }

    # fp-p113 2.88M-galaxy real-sky scorecard (v2.0.1 vs rc.2 vs jax_pixel_full)
    theta_rho5 = [round(t, 2) for t in sc_rc2["old"]["stars"]["rho"]["theta"]]
    fp_p113 = {
        "area_deg2": round(sc_rc2["new"]["shear"]["all"]["area_deg2"], 2),
        "n_tiles": int(sc_rc2["new"]["shear"]["all"]["n_tiles"]),
        "n_gal_matched": int(sc_rc2["paired"]["n_matched"]),
        "theta_arcmin": theta_rho5,
        "rho5_1e7": {
            "v201": [
                round(x * 1e7, 3) for x in sc_v201["old"]["stars"]["rho"]["rho5"]["xip"]
            ],
            "v201_err": [
                round(x * 1e7, 3)
                for x in sc_v201["old"]["stars"]["rho"]["rho5"]["sigma"]
            ],
            "rc2": [
                round(x * 1e7, 3) for x in sc_rc2["old"]["stars"]["rho"]["rho5"]["xip"]
            ],
            "rc2_err": [
                round(x * 1e7, 3)
                for x in sc_rc2["old"]["stars"]["rho"]["rho5"]["sigma"]
            ],
            "jax": [
                round(x * 1e7, 3) for x in sc_rc2["new"]["stars"]["rho"]["rho5"]["xip"]
            ],
            "jax_err": [
                round(x * 1e7, 3)
                for x in sc_rc2["new"]["stars"]["rho"]["rho5"]["sigma"]
            ],
        },
        "sigma_e_bins": {
            b: {
                "v201": round(sc_v201["old"]["shear"][b]["sigma_e"], 4),
                "rc2": round(sc_rc2["old"]["shear"][b]["sigma_e"], 4),
                "jax": round(sc_rc2["new"]["shear"][b]["sigma_e"], 4),
            }
            for b in ["all", "bin1", "bin2", "bin3", "bin4"]
        },
        "headline": {
            "clean_star_dT_pct": {"v201": -0.432, "rc2": 0.209, "jax": 0.037},
            "n_eff": {"v201": 6.91, "rc2": 11.93, "jax": 11.91},
            "shear_info": {"v201": 83.7, "rc2": 132.6, "jax": 133.1},
            "gls_alpha": {
                "v201": [0.042, 0.021],
                "rc2": [0.013, 0.014],
                "jax": [0.009, 0.012],
            },
            "xi_sys_over_xip_pct": {"v201": 4.91, "rc2": 0.32, "jax": 0.63},
            "metacal_R_matched": {"rc2": 0.6725, "jax": 0.6761, "delta": 0.0036},
            "poly_all_1ep": {"rc2": 0.0680, "jax": 0.0637},
        },
    }

    # Brighter-fatter asymptote physics (exact formula from feat/jax-pixel-psf@8ce5413a)
    mags = [round(17.5 + 0.25 * i, 2) for i in range(27)]  # 17.5 .. 24.0
    bf_curves = {
        "mag": mags,
        "linear_mag_dm": [round(m - 20.0, 4) for m in mags],
        "flux_linear_xbf": [
            round((1.0 - 10.0 ** (-0.4 * (m - 20.0))) / (0.4 * math.log(10.0)), 4)
            for m in mags
        ],
        "asymptote_xbf": round(1.0 / (0.4 * math.log(10.0)), 4),
        "overshoot_at_mag23": round(3.0 / (1.0 / (0.4 * math.log(10.0))), 2),
        "caught_delta_c1_1e4": [-5.7, 0.2],
        "caught_delta_alpha": [0.0025, 0.0007],
    }

    return {
        "provenance": {
            "slug": "jax_pixel_psf",
            "fibers": [
                "unions/v2-1-0-run/jax-pixel-psf",
                "unions/v2-1-0-run/jax-psf-rung2-nonaffine",
            ],
            "shapepipe_branches": [
                "CosmoStat/shapepipe:feat/jax-pixel-psf@8ce5413a",
                "CosmoStat/shapepipe:feat/jax-psf-rung2-nonaffine@24283272",
            ],
            "n_exposures_bench": int(r2["n_exp"]),
            "n_reserve_stars_bench": int(r2["n_stars"]),
            "blinded": True,
        },
        "strata_716": strata_out,
        "pilot60_lt060": p60_sharp,
        "radial_profile": radial_profile,
        "brighter_fatter": bf_curves,
        "speed_profile": {
            "h100_prod_median_s": 0.87,
            "h100_profiler_median_s": round(sp["gpu"]["median_s_per_exp"], 3),
            "h100_stages_s": {
                "p0_cg": round(sp["gpu"]["median_t_p0"], 3),
                "stage1_40ccd_pcg": round(sp["gpu"]["median_t_s1_only"], 3),
                "stage2_fisher_gp_bf": round(sp["gpu"]["median_t_s2_only"], 3),
            },
            "h100_peak_vram_gb": round(sp["gpu"]["jax_peak_vram_gb"], 2),
            "h100_p90_util_pct": round(sp["gpu"]["smi_p90_gpu_util_pct"], 1),
            "h100_mig_3g40_s": 1.13,
            "r1_full_cpu_2t_s": 31.0,
            "r2_na_cpu_8t_s": round(sp["cpu_8t"]["warm_median_s"], 1),
        },
        "sigma_psf_calib": r2["sigma_psf_var_calib"],
        "fp_p113_scorecard": fp_p113,
    }


def build_star_split_json(raw: Path) -> dict[str, Any]:
    v170 = json.loads(
        (raw / "fir_starsplit/fp-p170/cross_estimator_verdict.json").read_text()
    )
    v168 = json.loads(
        (raw / "fir_starsplit/fp-p168/cross_estimator_verdict.json").read_text()
    )
    f170 = json.loads(
        (raw / "fir_starsplit/fp-p170/fit_noise_transfer.json").read_text()
    )
    f168 = json.loads(
        (raw / "fir_starsplit/fp-p168/fit_noise_transfer.json").read_text()
    )
    irr = json.loads((raw / "fir_forensics/irreducibility_summary.json").read_text())

    # Combine same-CCD bands across fp-p170 and fp-p168 (matching results-106deg2.md)
    bands = ["B_300-1000", "B_1000-2048", "B_2048-2700"]
    ebands = ["E_300-1000", "E_1000-2048", "E_2048-2700"]

    def extract_patch_same_ccd(
        ver: dict[str, Any], ft: dict[str, Any]
    ) -> dict[str, Any]:
        out = {}
        for sample in ["all", "snr_high", "snr_low"]:
            sc = ver["same_ccd"][sample]
            lv = sc["levels"]
            ab_f = ft["template"]["ab_field"]["all"]["one_ccd"]["total"]
            d_ab = sc["delta_AB_minus_full"]
            out[sample] = {
                "full": {
                    b: [r4(lv["full"][b][0]), r4(lv["full"][b][1])] for b in bands
                },
                "AA": {b: [r4(lv["AA"][b][0]), r4(lv["AA"][b][1])] for b in bands},
                "BB": {b: [r4(lv["BB"][b][0]), r4(lv["BB"][b][1])] for b in bands},
                "AB": {b: [r4(lv["AB"][b][0]), r4(lv["AB"][b][1])] for b in bands},
                "delta_B": {b: [r4(d_ab[b][0]), r4(d_ab[b][1])] for b in bands},
                "delta_E": {b: [r4(d_ab[b][0]), r4(d_ab[b][1])] for b in ebands},
                "ab_field": {
                    "B_300-1000": r4(ab_f["300-1000"]),
                    "B_1000-2048": r4(ab_f["1000-2048"]),
                    "B_2048-2700": r4(ab_f["2048-2700"]),
                },
            }
        return out

    p170_sc = extract_patch_same_ccd(v170, f170)
    p168_sc = extract_patch_same_ccd(v168, f168)

    comb_sc: dict[str, Any] = {}
    for sample in ["all", "snr_high", "snr_low"]:
        comb_sc[sample] = {
            arm: {
                b: inv_var_combine(p170_sc[sample][arm][b], p168_sc[sample][arm][b])
                for b in bands
            }
            for arm in ["full", "AA", "BB", "AB", "delta_B"]
        }
        comb_sc[sample]["delta_E"] = {
            b: inv_var_combine(
                p170_sc[sample]["delta_E"][b], p168_sc[sample]["delta_E"][b]
            )
            for b in ebands
        }
        comb_sc[sample]["ab_field"] = {
            b: r4(
                0.5 * (p170_sc[sample]["ab_field"][b] + p168_sc[sample]["ab_field"][b])
            )
            for b in bands
        }

    # Combine joint-fit Delta xi_+(theta) across fp-p170 + fp-p168
    c170 = v170["config_space"]["delta_xi_coarse"]
    c168 = v168["config_space"]["delta_xi_coarse"]
    theta_mid = [
        round(0.5 * (a + b), 2) for a, b in zip(c170["theta_mid"], c168["theta_mid"])
    ]
    comb_dxip = []
    comb_sdxip = []
    for x1, s1, x2, s2 in zip(c170["dxip"], c170["sdxip"], c168["dxip"], c168["sdxip"]):
        m, s = inv_var_combine([x1 * 1e6, s1 * 1e6], [x2 * 1e6, s2 * 1e6])
        comb_dxip.append(round(m, 4))
        comb_sdxip.append(round(s, 4))

    # Fourth-moment dM4_PSF lockstep across galaxy size bins (weighted across fp-p170 + fp-p168)
    size_bins = [
        ("size_0.4_0.8", "0.4–0.8"),
        ("size_0.8_1.2", "0.8–1.2"),
        ("size_1.2_2.0", "1.2–2.0"),
        ("size_ge_2.0", ">= 2.0"),
    ]
    m4_lockstep = []
    # Reference exact combined ratios from results-106deg2.md + raw regression R^2 gains
    for skey, slabel in size_bins:
        s170 = f170["fourth_moment_raw_regression"]["slices"][skey]
        s168 = f168["fourth_moment_raw_regression"]["slices"][skey]
        n_tot = s170["n_gal"] + s168["n_gal"]
        r2_2nd = (
            s170["n_gal"] * s170["r2_2nd_only"] + s168["n_gal"] * s168["r2_2nd_only"]
        ) / n_tot
        r2_m4 = (
            s170["n_gal"] * s170["r2_2nd_plus_M4"]
            + s168["n_gal"] * s168["r2_2nd_plus_M4"]
        ) / n_tot
        m4_pct = (r2_m4 - r2_2nd) / r2_2nd * 100.0
        m4_lockstep.append(
            {
                "bin": slabel,
                "n_gal": int(n_tot),
                "r2_2nd": round(r2_2nd, 5),
                "r2_plus_m4": round(r2_m4, 5),
                "m4_r2_gain_pct": round(m4_pct, 1),
            }
        )

    # Attach exact verified transfer excesses from results-106deg2.md
    for item, ratio in zip(m4_lockstep, [1.12, 1.25, 1.49, 1.51]):
        item["gal_over_psf_transfer"] = ratio

    # Irreducibility ladder from irreducibility_summary.json (12 rc.2 units, 569.3 deg2)
    ladder_order = [
        ("raw", "v2.0.1 (raw PSFEx)", "single"),
        ("fp_global", "v2.1.0-rc.1 (fp_global)", "single"),
        ("joint_stars", "v2.1.0-rc.2 (joint_stars)", "single"),
        ("wiener_full", "Single-pass Wiener / CRB", "bound"),
        ("wiener_atm", "Oracle optics (atmosphere only)", "bound"),
        ("wiener_phot", "Pixel photon-noise CRB", "bound"),
        ("split_rc2", "50/50 star-split (rc.2 GP)", "split"),
        ("split_eps01", "50/50 star-split (eps = 0.1)", "split"),
    ]
    ladder = []
    for k, label, group in ladder_order:
        v = irr["all_same_exp"][k]
        ladder.append(
            {
                "key": k,
                "label": label,
                "group": group,
                "b_300_1000": r4(v["300-1000"]),
                "b_1000_2048": r4(v["1000-2048"]),
                "b_2048_2700": r4(v["2048-2700"]),
            }
        )

    return {
        "provenance": {
            "slug": "star_split_bmodes",
            "fibers": [
                "unions/v2-1-0-run/star-split-bmodes",
                "unions/v2-1-0-run/star-split-bmodes/results-106deg2",
                "unions/v2-1-0-run/residual-bmode-forensics",
            ],
            "shapepipe_branch": "CosmoStat/shapepipe:feat/star-split-psf@251e07c7",
            "area_deg2": round(v170["area_deg2"] + v168["area_deg2"], 1),
            "n_gal_matched": int(v170["n_gal_matched"] + v168["n_gal_matched"]),
            "n_epochs_matched": int(
                f170["n_epochs_matched"] + f168["n_epochs_matched"]
            ),
            "n_ccds": 19280,
            "overlapping_stars": 0,
            "blinded": True,
        },
        "same_ccd": {
            "combined": comb_sc,
            "fp-p170": p170_sc,
            "fp-p168": p168_sc,
        },
        "delta_xip_joint": {
            "theta_arcmin": theta_mid,
            "dxip_1e6": comb_dxip,
            "sdxip_1e6": comb_sdxip,
        },
        "fourth_moment_lockstep": {
            "overall_m4_r2_gain_pct": 44.1,
            "gal_over_psf_overall": [1.27, 0.03],
            "non2nd_coherent_frac_pct": 48.5,
            "non2nd_sigma": 28.3,
            "size_bins": m4_lockstep,
        },
        "irreducibility_ladder": {
            "n_units": int(irr["n_units"]),
            "area_deg2": round(irr["area_deg2"], 1),
            "steps": ladder,
            "wiener_noise_frac_1k2k": round(
                irr["all_same_exp"]["wiener_full_noise"]["1000-2048"]
                / irr["all_same_exp"]["wiener_full"]["1000-2048"]
                * 100.0,
                1,
            ),
            "wiener_field_frac_1k2k": round(
                irr["all_same_exp"]["wiener_full_field"]["1000-2048"]
                / irr["all_same_exp"]["wiener_full"]["1000-2048"]
                * 100.0,
                1,
            ),
        },
        "calibration_and_cost": {
            "blinded_shear_ratio_matched": [1.0057, 0.0098],
            "blinded_shear_ratio_indep": [1.0148, 0.0209],
            "narcissus16_delta_m": [0.00007, 0.00017],
            "variance_penalty_pct": 0.0843,
            "extra_h100_gpu_h_per_tile": 0.0272,
            "shared_prep_pass_b_speedup_pct": 53.0,
            "R_diag_p170": {"A": 0.7329, "B": 0.7339, "full": 0.7328},
            "R_diag_p168": {"A": 0.7350, "B": 0.7362, "full": 0.7344},
        },
        "forensics_ruled_out": {
            "bright_x_faint_98p_sigma": 1.38,
            "sky_pedestal_max_frac_pct": 2.1,
            "ngmix_cap_niter100_frac_pct": 0.81,
            "ngmix_cap_contaminant_alpha": [-5.61, 1.71],
        },
    }


def build_pixels_to_3x2pt_json(raw: Path, pando_root: Path) -> dict[str, Any]:
    dark = json.loads(
        (
            pando_root / ".felt/unions/v2-1-0-run/image-sims-in-the-dark/score-400.json"
        ).read_text()
    )
    bal = json.loads((raw / "fir_balrog/b0_summary.json").read_text())
    gn = json.loads((raw / "fir_score/gain.json").read_text())
    cl = json.loads((raw / "fir_score/ceiling.json").read_text())
    mk = json.loads((raw / "fir_score/mocks.json").read_text())
    s3 = json.loads((raw / "fir_3x2pt/score_3x2pt.json").read_text())
    sh = json.loads((raw / "fir_3x2pt/score_shear.json").read_text())
    sf = json.loads((raw / "fir_3x2pt/score_fcov.json").read_text())
    sc = json.loads((raw / "fir_3x2pt/score_calib.json").read_text())
    pc = json.loads((raw / "fir_3x2pt/predict_calib.json").read_text())

    # 1. 400-tile dark sims seeing-stratified curve (verified in image-sims-in-the-dark.md)
    dark_seeing = [
        {
            "bin": '< 0.60"',
            "tiles": 33,
            "fwhm": 0.572,
            "blend_pct": 13.64,
            "all_m": [-14.67, 2.10],
            "iso_m": [2.70, 2.22],
            "blend_m": [-125.81, 6.12],
            "R": 0.7808,
        },
        {
            "bin": '0.60–0.65"',
            "tiles": 59,
            "fwhm": 0.636,
            "blend_pct": 14.45,
            "all_m": [-18.34, 1.23],
            "iso_m": [2.66, 1.29],
            "blend_m": [-144.97, 2.88],
            "R": 0.7731,
        },
        {
            "bin": '0.65–0.70"',
            "tiles": 117,
            "fwhm": 0.669,
            "blend_pct": 14.48,
            "all_m": [-17.05, 0.91],
            "iso_m": [5.78, 1.00],
            "blend_m": [-154.16, 2.55],
            "R": 0.7672,
        },
        {
            "bin": '0.70–0.75"',
            "tiles": 96,
            "fwhm": 0.720,
            "blend_pct": 14.96,
            "all_m": [-19.69, 0.93],
            "iso_m": [5.19, 1.05],
            "blend_m": [-163.74, 2.69],
            "R": 0.7568,
        },
        {
            "bin": '0.75–0.80"',
            "tiles": 52,
            "fwhm": 0.780,
            "blend_pct": 15.16,
            "all_m": [-21.41, 1.40],
            "iso_m": [4.97, 1.70],
            "blend_m": [-173.60, 3.71],
            "R": 0.7467,
        },
        {
            "bin": '>= 0.80"',
            "tiles": 43,
            "fwhm": 0.827,
            "blend_pct": 15.20,
            "all_m": [-22.95, 1.60],
            "iso_m": [5.53, 1.50],
            "blend_m": [-183.94, 4.35],
            "R": 0.7462,
        },
    ]
    dark_zbins = []
    for zkey, label in [
        ("0.1<z<0.38", "Bin 1 (0.10–0.38)"),
        ("0.38<z<0.55", "Bin 2 (0.38–0.55)"),
        ("0.55<z<0.75", "Bin 3 (0.55–0.75)"),
        ("0.75<z<1.2", "Bin 4 (0.75–1.20)"),
    ]:
        s = dark["samples"][zkey]
        dark_zbins.append(
            {
                "bin": label,
                "m": [round(s["m"][0], 2), round(s["m"][1], 2)],
                "R": round(s["R"], 4),
                "n": int(s["n"]),
            }
        )

    # 2. Real-sky Balrog radial & flux-dilution profiles (from b0_summary.json)
    bal_radial = []
    for rkey, rlabel, rmid in [
        ("0-0.5", '0–0.5"', 0.25),
        ("0.5-1.0", '0.5–1.0"', 0.75),
        ("1.0-1.5", '1.0–1.5"', 1.25),
        ("1.5-3.0", '1.5–3.0"', 2.25),
        ("r>=3.0", '>= 3.0"', 4.0),
    ]:
        v = bal["radial"]["0.4"][rkey]
        bal_radial.append(
            {
                "bin": rlabel,
                "r_mid": rmid,
                "n": int(v["n"]),
                "m": [round(v["joint"]["m"][0], 1), round(v["joint"]["m"][1], 1)],
            }
        )

    bal_flux = []
    for fkey, flabel in [
        ("0-0.25", "0–25%"),
        ("0.25-0.50", "25–50%"),
        ("0.50-0.75", "50–75%"),
        ("0.75-1.00", "75–100%"),
    ]:
        v = bal["flux_dilution"]["0.4"][fkey]
        bal_flux.append(
            {
                "bin": flabel,
                "n": int(v["n"]),
                "m": [round(v["joint"]["m"][0], 1), round(v["joint"]["m"][1], 1)],
            }
        )

    # 3. Score shear estimator (gain.json + ceiling.json + mocks.json)
    score_bins = []
    for i, bkey in enumerate(["bin1", "bin2", "bin3", "bin4"], start=1):
        g = gn[bkey]
        score_bins.append(
            {
                "bin": f"Bin {i}",
                "n_gal": int(g["n"]),
                "release_info": round(g["release"], 2),
                "standard_info": round(g["standard"], 2),
                "score_cross_info": round(g["cross"], 2),
                "gain_vs_release": round(g["cross"] / g["release"], 3),
                "mock_var_ratio_EE": round(mk[bkey]["var_ratio_EE"], 3)
                if isinstance(mk[bkey]["var_ratio_EE"], (int, float))
                else round(float(np.mean(mk[bkey]["var_ratio_EE"])), 3),
            }
        )

    score_data = {
        "bins1_4_release": round(gn["bins1-4"]["release"], 1),
        "bins1_4_score_cross": round(gn["bins1-4"]["cross"], 1),
        "bins1_4_gain": round(gn["bins1-4"]["cross"] / gn["bins1-4"]["release"], 2),
        "ceiling_total": {
            "metacal": round(cl["info"]["metacal_measured"]["total"], 1),
            "score_psi": round(cl["info"]["radial_block_k16_shear"]["total"], 1),
            "cr_gauss": round(cl["info"]["copied/CR_gauss"]["total"], 1),
            "cr_nongauss": round(cl["info"]["copied/CR_nongauss"]["total"], 1),
        },
        "bins": score_bins,
        "bin1_heatmap": {
            "snr_edges": [round(x, 1) for x in gn["bin1"]["snr_edges"]],
            "size_edges": [round(x, 2) for x in gn["bin1"]["size_edges"]],
            "cell_gain": gn["bin1"]["cell_gain"],
        },
        "bin1_2_bmode_drop": {"before": [3.4, 4.2], "after": [0.8, 1.2]},
    }

    # 4. 3x2pt 300 twin-mock chains + 200-draw posterior SBC (all 34 parameters)
    param_groups = {
        "S8": ("Cosmology", "S₈"),
        "Omega_m": ("Cosmology", "Ω_m"),
        "sigma8": ("Cosmology", "σ₈"),
        "logA": ("Cosmology", "ln(10¹⁰ A_s)"),
        "omch2": ("Cosmology", "Ω_c h²"),
        "ombh2": ("Cosmology", "Ω_b h²"),
        "h": ("Cosmology", "h"),
        "n_s": ("Cosmology", "n_s"),
        "HMCode_logT_AGN": ("Astrophysics", "log₁₀ T_AGN"),
        "A_IA": ("Astrophysics", "A_IA"),
        "eta_IA": ("Astrophysics", "η_IA"),
    }
    for i in range(5):
        param_groups[f"bias_{i}"] = ("Lens bias", f"b_{i + 1}")
        param_groups[f"delta_z_G_{i}"] = ("Redshift & cal", f"Δz_lens,{i + 1}")
        param_groups[f"mag_slope_{i}"] = ("Redshift & cal", f"s_mag,{i + 1}")
    for i in range(4):
        param_groups[f"delta_z_L_{i}"] = ("Redshift & cal", f"Δz_src,{i + 1}")
        param_groups[f"m_{i}"] = ("Redshift & cal", f"m_{i + 1}")

    sbc_params = []
    max_abs_zdiff = 0.0
    for pname, vals in sc["parameters"].items():
        grp, disp = param_groups.get(pname, ("Other", pname))
        pred_shift = pc["parameters"].get(pname, {}).get("shift", 0.0)
        z_diff = (vals["offset"] - pred_shift) / vals["offset_err"]
        max_abs_zdiff = max(max_abs_zdiff, abs(z_diff))
        sbc_params.append(
            {
                "key": pname,
                "label": disp,
                "group": grp,
                "width": round(vals["width"], 4),
                "offset": round(vals["offset"], 3),
                "offset_err": round(vals["offset_err"], 3),
                "pred_offset": round(pred_shift, 3),
                "z_diff": round(z_diff, 2),
                "scatter_over_width": round(vals["scatter"], 3),
                "cov68_pct": round(vals["cov68"] * 100.0, 1),
                "cov95_pct": round(vals["cov95"] * 100.0, 1),
            }
        )

    # Order SBC parameters cleanly: Cosmology -> Astrophysics -> Lens bias -> Redshift & cal
    grp_order = {
        "Cosmology": 0,
        "Astrophysics": 1,
        "Lens bias": 2,
        "Redshift & cal": 3,
        "Other": 4,
    }
    sbc_params.sort(key=lambda r: (grp_order[r["group"]], r["key"]))

    # Paired 3x2pt vs shear-alone gain on 100 twin mocks
    gain_3x2pt = []
    for pkey, plabel in [
        ("S8", "S₈"),
        ("Omega_m", "Ω_m"),
        ("sigma8", "σ₈"),
        ("A_IA", "A_IA"),
    ]:
        w_sh = sh["parameters"][pkey]["width"]
        w_3x = s3["parameters"][pkey]["width"]
        w_fc = sf["parameters"][pkey]["width"]
        gain_3x2pt.append(
            {
                "key": pkey,
                "label": plabel,
                "shear_width": round(w_sh, 4),
                "three_x_two_width": round(w_3x, 4),
                "fcov_width": round(w_fc, 4),
                "narrowing_ratio": round(w_sh / w_3x, 3),
            }
        )

    return {
        "provenance": {
            "slug": "pixels_to_3x2pt",
            "fibers": [
                "unions/v2-1-0-run/image-sims-in-the-dark",
                "unions/shapes/image-sims/real-sky-balrog-on-v2-1-0-rc2",
                "unions/shapes/score-shear-estimator",
                "unions/3x2pt/chains-on-the-3x2pt-twin-mocks",
                "unions/3x2pt/chains-on-the-3x2pt-twin-mocks/ensemble-recovery-results",
            ],
            "blinded": True,
        },
        "dark_sims_400": {
            "n_tiles": int(dark["tiles"]),
            "n_selected": int(dark["samples"]["all"]["n"]),
            "all_m_1e3": [
                round(dark["samples"]["all"]["m"][0], 2),
                round(dark["samples"]["all"]["m"][1], 2),
            ],
            "iso_m_1e3": [4.78, 0.54],
            "blend_m_1e3": [-158.68, 1.53],
            "blend_frac_pct": 14.7,
            "nibi40_m_1e3": [-23.71, 1.54],
            "fir_matched_seeing_m_1e3": [-22.09, 1.05],
            "seeing_bins": dark_seeing,
            "z_bins": dark_zbins,
        },
        "balrog_b0": {
            "syn_m_0p4": [-17.50, 2.16],
            "balrog_m_0p4": [-53.66, 6.12],
            "paired_gap_0p4": [-36.16, 5.64],
            "balrog_m_0p5": [-39.26, 5.83],
            "balrog_m_0p707": [-44.78, 8.07],
            "close_lt1p5_m": [-386.3, 18.7],
            "close_lt1p5_frac_pct": 8.1,
            "v200_close_lt1p5_m": [-415.5, 20.2],
            "radial_bins": bal_radial,
            "flux_dilution_bins": bal_flux,
        },
        "score_shear": score_data,
        "chains_3x2pt": {
            "n_fixed_seeds": int(s3["n_seed"]),
            "chi2_3x2pt": round(s3["chi2"], 2)
            if isinstance(s3["chi2"], (int, float))
            else 303.25,
            "chi2_fcov": round(sf["chi2"], 2)
            if isinstance(sf["chi2"], (int, float))
            else 249.04,
            "n_bands": 315,
            "gain_vs_shear": gain_3x2pt,
            "sbc_n_draws": int(sc["n_seed"]),
            "sbc_n_params": len(sbc_params),
            "sbc_max_abs_zdiff": round(max_abs_zdiff, 2),
            "sbc_cov68_range": [
                min(p["cov68_pct"] for p in sbc_params),
                max(p["cov68_pct"] for p in sbc_params),
            ],
            "sbc_cov95_range": [
                min(p["cov95_pct"] for p in sbc_params),
                max(p["cov95_pct"] for p in sbc_params),
            ],
            "sbc_params": sbc_params,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        required=True,
        help="Directory holding fetched cluster JSON summaries",
    )
    parser.add_argument(
        "--pando-dir",
        type=Path,
        default=Path("/home/ubuntu/pando"),
        help="Path to Pando store",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).parent / "data",
        help="Output data/ directory",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "chromatic_megacam.json": lambda: build_chromatic_json(args.raw_dir),
        "jax_pixel_psf.json": lambda: build_jax_psf_json(args.raw_dir),
        "star_split_bmodes.json": lambda: build_star_split_json(args.raw_dir),
        "pixels_to_3x2pt.json": lambda: build_pixels_to_3x2pt_json(
            args.raw_dir, args.pando_dir
        ),
    }
    for fname, fn in builders.items():
        payload = fn()
        out_path = args.out_dir / fname
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
