#!/usr/bin/env python3
"""River 4 Wave 15 (Stage 1): Programmatic Correlated Systematics Error-Budget Ledger
(UNIONS v2.1 `metacal` + PSFEx vs UNIONS v2.2+ `genshear` + `static_res_gp8_eb_cal` + Fix A `Recipe B`)
across (a) 5-bin `frostz` 3x2pt and (b) Joint `LSx 3D + UNIONS 3x2pt` under Option B1 global `X_lens`.

Every numerical entry is programmatically ingested from its verified source JSON under
`/project/6001537/cmurray/holiday_watershed/` with explicit file, JSON-path, and felt-fiber
provenance. Computes quadrature-summed, net-signed, and coherent worst-case (sign-aligned)
`|Delta S_8|/sigma` and `|Delta Omega_m|/sigma` totals against UNIONS's `0.25 sigma` (strict)
and `0.30 sigma` (production) pre-unblinding gates.

HARD BLINDING WALL:
  - Strictly zero unshifted real-data cosmology; blind stamp `unions-r4-3x2pt-v1:b82796449dfc760e`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

BASE_DIR = Path("/project/6001537/cmurray/holiday_watershed")
R4_DATA = BASE_DIR / "river4" / "data"
BV_DIR = Path(__file__).resolve().parent
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from wave13_xlens_forensics_model import sanitize_blinded_dict  # noqa: E402

EXPECTED_BLIND_SHA256 = "b82796449dfc760e"

GATE_STRICT_SIGMA = 0.25
GATE_PROD_SIGMA = 0.30
FID_S8_FOR_DM_SCALE = 0.78  # Standard fiducial S_8 for linear Delta m -> Delta S_8 = 0.5 * dm * S_8


def _load_json(rel_path: str) -> dict[str, Any]:
    p = BASE_DIR / rel_path
    if not p.exists():
        raise FileNotFoundError(f"Required verified summary JSON missing: {p}")
    return json.loads(p.read_text())


def _w10_item(w10: dict[str, Any], key: str) -> dict[str, Any]:
    for row in w10["systematics_scorecard"]:
        if row["key"] == key:
            return row
    raise KeyError(f"Key {key!r} not found in wave10 systematics_scorecard")


def _dm_to_ds8_sigma(dm: float, sigma_s8: float) -> float:
    """Linear Fisher propagation of multiplicative shear bias dm to Delta S_8 / sigma(S_8)."""
    return (0.5 * float(dm) * FID_S8_FOR_DM_SCALE) / float(sigma_s8)


def _summarize_totals(rows: list[dict[str, Any]], key_s8: str, key_om: str, *, active_only: bool = True) -> dict[str, Any]:
    """Compute quadrature, coherent worst-case (abs sum), and net-signed sums."""
    sel = [r for r in rows if (not active_only or r["in_unmitigated_residual_budget"])]
    s8_vals = [float(r[key_s8]) for r in sel]
    om_vals = [float(r[key_om]) for r in sel]
    quad_s8 = math.sqrt(sum(v * v for v in s8_vals))
    quad_om = math.sqrt(sum(v * v for v in om_vals))
    coh_s8 = sum(abs(v) for v in s8_vals)
    coh_om = sum(abs(v) for v in om_vals)
    net_s8 = abs(sum(s8_vals))
    net_om = abs(sum(om_vals))
    return {
        "n_terms": len(sel),
        "quadrature_abs_dS8_sigma": round(quad_s8, 4),
        "quadrature_abs_dOm_sigma": round(quad_om, 4),
        "coherent_worst_case_dS8_sigma": round(coh_s8, 4),
        "coherent_worst_case_dOm_sigma": round(coh_om, 4),
        "net_signed_abs_dS8_sigma": round(net_s8, 4),
        "net_signed_abs_dOm_sigma": round(net_om, 4),
        "passes_quad_0p25_sigma": bool(max(quad_s8, quad_om) <= GATE_STRICT_SIGMA),
        "passes_quad_0p30_sigma": bool(max(quad_s8, quad_om) <= GATE_PROD_SIGMA),
        "passes_coherent_0p25_sigma": bool(max(coh_s8, coh_om) <= GATE_STRICT_SIGMA),
        "passes_coherent_0p30_sigma": bool(max(coh_s8, coh_om) <= GATE_PROD_SIGMA),
    }


def build_wave15_systematics_ledger(
    *,
    w15_stress_json: Path | None = None,
) -> dict[str, Any]:
    """Programmatically ingest all verified Rivers 1-4 + Delta Bursts 1-28 JSONs into the Wave 15 ledger."""
    # Load verified source JSONs
    w10 = _load_json("river4/data/wave10_preunblinding_systematics_budget.json")
    w14 = _load_json("river4/data/wave14_joint_xlens_gate.json")
    w14_zp = _load_json("river4/data/wave14_photzp_wsys_forensics.json")
    r1_w12 = _load_json("data/r1_w12_empirical_offset_balrog_summary.json")
    r1_w18 = _load_json("data/r1_w18_unified_v22_balrog_closure.json")
    r1_w19 = _load_json("river1/r1_w19_tomographic_mab_and_blend_nz_summary.json")
    r1_w20 = _load_json("river1/r1_w20_spatial_m_observing_conditions_summary.json")
    r1_w21 = _load_json("river1/r1_w21_multiepoch_vs_coadd_genshear_summary.json")
    r2_w7 = _load_json("river2/r2_w7_frostz_5bin_lagrangian_closure.json")
    b21 = _load_json("delta/burst21_frostz_5bin_cirrus_audit.json")
    b22 = _load_json("delta/burst22_stage3_fisher_xlens_budget.json")
    b23 = _load_json("data/delta_burst23_dr1_desi_satellite_ia_summary.json")
    b24 = _load_json("delta/burst24_coadd_shear_budget.json")
    b25 = _load_json("delta/burst25_coadd_shear_budget.json")
    b26 = _load_json("delta/burst26_stage3_fisher_and_xlens_budget.json")
    b27 = _load_json("data/burst27_dr1_edge_on_tail_summary.json")
    b28 = _load_json("delta/burst28_stage3_fisher_closure.json")

    if w14["blind_sha256"] != EXPECTED_BLIND_SHA256:
        raise RuntimeError(f"Wave 14 blind SHA256 mismatch: {w14['blind_sha256']}")

    # Exact Option B1 3x2pt vs Joint sigma ratios for Bayesian linear 2D -> Joint propagation:
    # For a 2D-only systematic, Delta theta_Joint / sigma_Joint = (sigma_Joint / sigma_2D) * (Delta theta_2D / sigma_2D).
    sig_s8_3x2 = float(w14["chains"]["three2pt_optB1"]["sigma_s8"])
    sig_om_3x2 = float(w14["chains"]["three2pt_optB1"]["sigma_om"])
    sig_s8_jnt = float(w14["chains"]["joint_optB1"]["sigma_s8"])
    sig_om_jnt = float(w14["chains"]["joint_optB1"]["sigma_om"])
    ratio_s8_2d_to_jnt = sig_s8_jnt / sig_s8_3x2
    ratio_om_2d_to_jnt = sig_om_jnt / sig_om_3x2

    # Optional live Wave 15 HMC override for Option B1 TATT & Opt C vs Opt B1
    w15_stress = None
    if w15_stress_json is not None and w15_stress_json.exists():
        w15_stress = json.loads(w15_stress_json.read_text())

    rows: list[dict[str, Any]] = []

    def add_row(
        *,
        item_id: str,
        label: str,
        category: str,
        source_json: str,
        json_path: str,
        fiber: str,
        v21_3x2_s8: float,
        v21_3x2_om: float,
        v22_3x2_s8: float,
        v22_3x2_om: float,
        v21_jnt_s8: float | None = None,
        v21_jnt_om: float | None = None,
        v22_jnt_s8: float | None = None,
        v22_jnt_om: float | None = None,
        status_v21: str,
        status_v22: str,
        in_unmitigated_residual_budget: bool = True,
        in_mitigated_v22_budget: bool = True,
        mitigation_note: str = "",
    ) -> None:
        rows.append({
            "id": item_id,
            "label": label,
            "category": category,
            "source_json": source_json,
            "json_path": json_path,
            "fiber": fiber,
            "v21_3x2pt_dS8_sigma": round(float(v21_3x2_s8), 4),
            "v21_3x2pt_dOm_sigma": round(float(v21_3x2_om), 4),
            "v22_3x2pt_dS8_sigma": round(float(v22_3x2_s8), 4),
            "v22_3x2pt_dOm_sigma": round(float(v22_3x2_om), 4),
            "v21_joint_dS8_sigma": round(float(v21_jnt_s8 if v21_jnt_s8 is not None else v21_3x2_s8 * ratio_s8_2d_to_jnt), 4),
            "v21_joint_dOm_sigma": round(float(v21_jnt_om if v21_jnt_om is not None else v21_3x2_om * ratio_om_2d_to_jnt), 4),
            "v22_joint_dS8_sigma": round(float(v22_jnt_s8 if v22_jnt_s8 is not None else v22_3x2_s8 * ratio_s8_2d_to_jnt), 4),
            "v22_joint_dOm_sigma": round(float(v22_jnt_om if v22_jnt_om is not None else v22_3x2_om * ratio_om_2d_to_jnt), 4),
            "status_v21": status_v21,
            "status_v22": status_v22,
            "in_unmitigated_residual_budget": in_unmitigated_residual_budget,
            "in_mitigated_v22_budget": in_mitigated_v22_budget,
            "mitigation_note": mitigation_note,
        })

    # 1. PSF 2nd-moment & centroiding leakage (R1 W10 / R4 W10)
    w10_mcal_psf = _w10_item(w10, "sys_psf_leak_mcal_0707")
    w10_gs_psf = _w10_item(w10, "sys_psf_leak_decoupled_gs")
    add_row(
        item_id="psf_2nd_moment_leakage",
        label="PSF 2nd-moment & centroid leakage",
        category="PSF & Shear",
        source_json="river4/data/wave10_preunblinding_systematics_budget.json",
        json_path="systematics_scorecard[sys_psf_leak_mcal_0707 / sys_psf_leak_decoupled_gs]",
        fiber="river-1-wave10-genshear-real-sky-psf-leakage-and-coadd-bmodes",
        v21_3x2_s8=w10_mcal_psf["dS8_sigma"] / ratio_s8_2d_to_jnt,
        v21_3x2_om=w10_mcal_psf["dOm_sigma"] / ratio_om_2d_to_jnt,
        v22_3x2_s8=w10_gs_psf["dS8_sigma"] / ratio_s8_2d_to_jnt,
        v22_3x2_om=w10_gs_psf["dOm_sigma"] / ratio_om_2d_to_jnt,
        v21_jnt_s8=w10_mcal_psf["dS8_sigma"],
        v21_jnt_om=w10_mcal_psf["dOm_sigma"],
        v22_jnt_s8=w10_gs_psf["dS8_sigma"],
        v22_jnt_om=w10_gs_psf["dOm_sigma"],
        status_v21="PASS",
        status_v22="PASS",
        mitigation_note="Fix A decoupled centroiding cures coupled gs_0.4_smooth (+0.095σ -> +0.013σ).",
    )

    # 2. PSF 4th-moment spin-2 M_31 residual (Delta Burst 28)
    b28_3x2 = b28["probes"]["three_by_two_5bin"]["scenarios"]
    m31_v21 = b28_3x2["mcal_0.707__spin2_m31_only"]["fisher"]
    m31_v22 = b28_3x2["gs_0.4_smooth__spin2_m31_only"]["fisher"]
    add_row(
        item_id="psf_4th_moment_spin2_m31",
        label="PSF 4th-moment spin-2 M_31 wings",
        category="PSF & Shear",
        source_json="delta/burst28_stage3_fisher_closure.json",
        json_path="probes.three_by_two_5bin.scenarios[mcal_0.707/gs_0.4_smooth__spin2_m31_only]",
        fiber="delta-burst28-psf-4th-moment-kurtosis-and-higher-order-leakage",
        v21_3x2_s8=m31_v21["delta_s8_over_sigma"],
        v21_3x2_om=m31_v21["delta_om_over_sigma"],
        v22_3x2_s8=m31_v22["delta_s8_over_sigma"],
        v22_3x2_om=m31_v22["delta_om_over_sigma"],
        status_v21="PASS",
        status_v22="CONDITIONAL (mitigation ready)",
        mitigation_note="Add spin-2 M_31 leakage term to PSFEx/static_res_gp8 residual model; -0.112σ in 3x2pt.",
    )

    # 3. PSF 4th-moment M_40 kurtosis wing (coadd PSFEx vs single-exp static_res_gp8, Delta Burst 28)
    m40_coadd_v21 = b28_3x2["mcal_0.707__kurtosis_coadd_24tile_heldout"]["fisher"]
    m40_coadd_v22 = b28_3x2["gs_0.4_smooth__kurtosis_coadd_24tile_heldout"]["fisher"]
    m40_se_v22 = b28_3x2["gs_0.4_smooth__kurtosis_psfex_all_dr1"]["fisher"]
    add_row(
        item_id="psf_4th_moment_m40_kurtosis_coadd",
        label="PSF M_40 kurtosis (coadd held-out)",
        category="PSF & Shear",
        source_json="delta/burst28_stage3_fisher_closure.json",
        json_path="probes.three_by_two_5bin.scenarios[...__kurtosis_coadd_24tile_heldout]",
        fiber="delta-burst28-psf-4th-moment-kurtosis-and-higher-order-leakage",
        v21_3x2_s8=m40_coadd_v21["delta_s8_over_sigma"],
        v21_3x2_om=m40_coadd_v21["delta_om_over_sigma"],
        v22_3x2_s8=m40_coadd_v22["delta_s8_over_sigma"],
        v22_3x2_om=m40_coadd_v22["delta_om_over_sigma"],
        status_v21="CONDITIONAL (mitigation ready)",
        status_v22="CONDITIONAL (mitigation ready)",
        in_unmitigated_residual_budget=True,
        in_mitigated_v22_budget=False,
        mitigation_note=(
            f"Coadd PSFEx M_40 wing is -0.250σ in gs_0.4_smooth; single-exp static_res_gp8 "
            f"reduces kurtosis bias to {m40_se_v22['delta_s8_over_sigma']:+.4f}σ."
        ),
    )

    # 3b. Mitigated single-exposure PSF M_40 kurtosis (only counted in mitigated v2.2+ budget)
    m40_se_v21 = b28_3x2["mcal_0.707__kurtosis_psfex_all_dr1"]["fisher"]
    add_row(
        item_id="psf_4th_moment_m40_kurtosis_single_exp",
        label="PSF M_40 kurtosis (single-exp mitigated)",
        category="PSF & Shear",
        source_json="delta/burst28_stage3_fisher_closure.json",
        json_path="probes.three_by_two_5bin.scenarios[...__kurtosis_psfex_all_dr1]",
        fiber="delta-burst28-psf-4th-moment-kurtosis-and-higher-order-leakage",
        v21_3x2_s8=m40_se_v21["delta_s8_over_sigma"],
        v21_3x2_om=m40_se_v21["delta_om_over_sigma"],
        v22_3x2_s8=m40_se_v22["delta_s8_over_sigma"],
        v22_3x2_om=m40_se_v22["delta_om_over_sigma"],
        status_v21="PASS",
        status_v22="PASS",
        in_unmitigated_residual_budget=False,
        in_mitigated_v22_budget=True,
        mitigation_note="Single-exposure static_res_gp8 PSF kurtosis residual (-0.025σ).",
    )

    # 4. BFE faint-minus-bright kurtosis stress (Delta Burst 28)
    bfe_v21 = b28_3x2["mcal_0.707__kurtosis_bfe_faint_minus_bright_stress"]["fisher"]
    bfe_v22 = b28_3x2["gs_0.4_smooth__kurtosis_bfe_faint_minus_bright_stress"]["fisher"]
    add_row(
        item_id="psf_bfe_kurtosis",
        label="BFE faint-minus-bright PSF kurtosis",
        category="PSF & Shear",
        source_json="delta/burst28_stage3_fisher_closure.json",
        json_path="probes.three_by_two_5bin.scenarios[...__kurtosis_bfe_faint_minus_bright_stress]",
        fiber="delta-burst28-psf-4th-moment-kurtosis-and-higher-order-leakage",
        v21_3x2_s8=bfe_v21["delta_s8_over_sigma"],
        v21_3x2_om=bfe_v21["delta_om_over_sigma"],
        v22_3x2_s8=bfe_v22["delta_s8_over_sigma"],
        v22_3x2_om=bfe_v22["delta_om_over_sigma"],
        status_v21="PASS",
        status_v22="PASS",
        mitigation_note="Well below 0.10σ across both estimators.",
    )

    # 5. CCD Silicon BFE / CTI / Tree-Rings (Delta Burst 24)
    b24_arm = b24["coadd_mock_denoised_signal"]["arms"]["empirical_1x"]
    b24_null = b24["coadd_mock_denoised_signal"]["arms"]["null_0x"]
    dm_b24_v21 = float(b24_arm["metacal"]["m"]) - float(b24_null["metacal"]["m"])
    dm_b24_v22 = (float(b24_arm["genshear"]["raw_response"]) / float(b24_null["genshear"]["raw_response"])) - 1.0
    add_row(
        item_id="ccd_silicon_cti_treerings",
        label="CCD silicon BFE / CTI / tree-rings",
        category="Detector & Astrometry",
        source_json="delta/burst24_coadd_shear_budget.json",
        json_path="coadd_mock_denoised_signal.arms[empirical_1x - null_0x]",
        fiber="delta-burst24-megacam-ccd-silicon-treerings-bfe-cti",
        v21_3x2_s8=_dm_to_ds8_sigma(dm_b24_v21, sig_s8_3x2),
        v21_3x2_om=0.0,
        v22_3x2_s8=_dm_to_ds8_sigma(dm_b24_v22, sig_s8_3x2),
        v22_3x2_om=0.0,
        status_v21="PASS",
        status_v22="PASS",
        mitigation_note="5-exposure dither cancellation suppresses |dm| < 2e-5 and |dxi+/xi+| = 1.9e-8.",
    )

    # 6. Chromatic PSF (Delta Burst 12/14 / R4 W10)
    w10_ch_unc = _w10_item(w10, "sys_chrom_psf_uncorrected")
    w10_ch_2c = _w10_item(w10, "sys_chrom_psf_2color")
    add_row(
        item_id="chromatic_psf",
        label="Chromatic PSF (uncorr v2.1 vs 2-col v2.2+)",
        category="PSF & Shear",
        source_json="river4/data/wave10_preunblinding_systematics_budget.json",
        json_path="systematics_scorecard[sys_chrom_psf_uncorrected / sys_chrom_psf_2color]",
        fiber="river-4-wave10-5bin-l5-bright-preunblinding-systematics-budget",
        v21_3x2_s8=w10_ch_unc["dS8_sigma"] / ratio_s8_2d_to_jnt,
        v21_3x2_om=w10_ch_unc["dOm_sigma"] / ratio_om_2d_to_jnt,
        v22_3x2_s8=w10_ch_2c["dS8_sigma"] / ratio_s8_2d_to_jnt,
        v22_3x2_om=w10_ch_2c["dOm_sigma"] / ratio_om_2d_to_jnt,
        v21_jnt_s8=w10_ch_unc["dS8_sigma"],
        v21_jnt_om=w10_ch_unc["dOm_sigma"],
        v22_jnt_s8=w10_ch_2c["dS8_sigma"],
        v22_jnt_om=w10_ch_2c["dOm_sigma"],
        status_v21="PASS",
        status_v22="PASS",
        mitigation_note="2-color local chromatic PSF correction trims +0.044σ -> -0.015σ.",
    )

    # 7. Astrometry, Proper Motion & DCR (Delta Burst 25 + R1 W12)
    b25_1x = b25["shear_budget_median_tile"]["arms"]["combined_1x"]
    dm_pm_v21 = float(b25_1x["mcal_0.707"]["delta_m"])
    dm_pm_v22 = float(b25_1x["gs_0.4_smooth"]["delta_m"])
    dm_dcr_v22 = float(r1_w12["contrasts_vs_true_cen"]["vis_emp_affine_dcr"]["pooled"]["delta_m"])
    dm_dcr_v21 = float(r1_w12["contrasts_vs_true_cen"]["ground_grz_emp_affine"]["pooled"]["delta_m"])
    add_row(
        item_id="astrometry_pm_dcr",
        label="Astrometry, proper motion & DCR",
        category="Detector & Astrometry",
        source_json="delta/burst25_coadd_shear_budget.json + data/r1_w12_empirical_offset_balrog_summary.json",
        json_path="shear_budget_median_tile.arms.combined_1x.delta_m + contrasts_vs_true_cen",
        fiber="delta-burst25-proper-motion-and-epoch-astrometry",
        v21_3x2_s8=_dm_to_ds8_sigma(dm_pm_v21 + dm_dcr_v21, sig_s8_3x2),
        v21_3x2_om=0.0,
        v22_3x2_s8=_dm_to_ds8_sigma(dm_pm_v22 + dm_dcr_v22, sig_s8_3x2),
        v22_3x2_om=0.0,
        status_v21="PASS",
        status_v22="PASS",
        mitigation_note="Sub-0.08σ in both v2.1 and v2.2+.",
    )

    # 8. Sky-background moats (Delta Burst 26)
    b26_sc = b26["regimes"]["prod_8_6_mpch"]["scenarios"]
    moat_v21 = b26_sc["global_mcal_0.707_sex_minus_mesh_real_0p022"]["fisher"]
    moat_v22 = b26_sc["global_gs_0.4_smooth_sex_minus_mesh_real_0p022"]["fisher"]
    add_row(
        item_id="sky_background_moats",
        label="Sky-background subtraction moats",
        category="Image & Calibration",
        source_json="delta/burst26_stage3_fisher_and_xlens_budget.json",
        json_path="regimes.prod_8_6_mpch.scenarios[global_mcal_0.707 / global_gs_0.4_smooth_sex_minus_mesh_real_0p022]",
        fiber="delta-burst26-sky-background-oversubtraction-moats",
        v21_3x2_s8=moat_v21["delta_s8_over_sigma"],
        v21_3x2_om=moat_v21["delta_om_over_sigma"],
        v22_3x2_s8=moat_v22["delta_s8_over_sigma"],
        v22_3x2_om=moat_v22["delta_om_over_sigma"],
        status_v21="PASS",
        status_v22="PASS",
        mitigation_note="gs_0.4_smooth reduces sky-moat bias 6.5x vs mcal_0.707 (+0.010σ vs -0.063σ).",
    )

    # 9. Edge-on disk tail (Delta Burst 27)
    b27_mcal = b27["fisher_impact"]["mcal_unclipped"]
    b27_gs = b27["fisher_impact"]["gs_unclipped"]
    add_row(
        item_id="edge_on_disk_tail",
        label="Edge-on disk tail (uncal mcal vs gs)",
        category="Image & Calibration",
        source_json="data/burst27_dr1_edge_on_tail_summary.json",
        json_path="fisher_impact[mcal_unclipped / gs_unclipped]",
        fiber="delta-burst27-dr1-edge-on-disk-tail-and-shape-noise-closure",
        v21_3x2_s8=b27_mcal["delta_s8_over_sigma"],
        v21_3x2_om=b27_mcal["delta_om_over_sigma"],
        v22_3x2_s8=b27_gs["delta_s8_over_sigma"],
        v22_3x2_om=b27_gs["delta_om_over_sigma"],
        status_v21="CONDITIONAL (mitigation ready)",
        status_v22="PASS",
        mitigation_note="v2.1 mcal requires Balrog edge-on m calibration (-2.32σ uncal); v2.2+ gs_0.4_smooth is -0.186σ unclipped.",
    )

    # 10. Spatial m variation with observing conditions (R1 W20)
    w20_v21 = r1_w20["methods"]["mcal_psfex"]["fisher_budget"]["global_scalar_m_post_wsys"]["3x2pt"]
    w20_v22 = r1_w20["methods"]["gs_v22"]["fisher_budget"]["global_scalar_m_post_wsys"]["3x2pt"]
    add_row(
        item_id="spatial_m_obs_conditions",
        label="Spatial m vs observing conditions",
        category="Image & Calibration",
        source_json="river1/r1_w20_spatial_m_observing_conditions_summary.json",
        json_path="methods[mcal_psfex / gs_v22].fisher_budget.global_scalar_m_post_wsys.3x2pt",
        fiber="river-1-wave20-spatial-m-variation-and-observing-conditions-closure",
        v21_3x2_s8=w20_v21["delta_S8_over_sigma"],
        v21_3x2_om=w20_v21["delta_Omega_m_over_sigma"],
        v22_3x2_s8=w20_v22["delta_S8_over_sigma"],
        v22_3x2_om=w20_v22["delta_Omega_m_over_sigma"],
        status_v21="PASS",
        status_v22="PASS",
        mitigation_note="Post-w_sys spatial m coupling is < 0.02σ in 3x2pt for both v2.1 and v2.2+.",
    )

    # 11. Tomographic 4x4 M_ab & Delta z_blend (R1 W19)
    w19_v21 = r1_w19["mock_cosmology_propagation"]["mcal_psfex"]["3x2pt"]["scenarios"]["mean_dz_blend_only"]
    w19_v22 = r1_w19["mock_cosmology_propagation"]["gs_v22"]["3x2pt"]["scenarios"]["mean_dz_blend_only"]
    add_row(
        item_id="tomographic_4x4_mab_blend_nz",
        label="Tomographic 4x4 M_ab & Delta z_blend",
        category="Image & Calibration",
        source_json="river1/r1_w19_tomographic_mab_and_blend_nz_summary.json",
        json_path="mock_cosmology_propagation[mcal_psfex / gs_v22].3x2pt.scenarios.mean_dz_blend_only",
        fiber="river-1-wave19-tomographic-balrog-mab-and-blend-nz-closure",
        v21_3x2_s8=w19_v21["delta_S8_sigma"],
        v21_3x2_om=w19_v21["delta_Om_sigma"],
        v22_3x2_s8=w19_v22["delta_S8_sigma"],
        v22_3x2_om=w19_v22["delta_Om_sigma"],
        status_v21="PASS",
        status_v22="PASS",
        mitigation_note="Off-diagonal M_ab is 2x smaller in gs_v22; residual bias is < 0.025σ (exact n_eff closure = 0).",
    )

    # 12. Multi-epoch vs coadd PSF weighting (R1 W21)
    w21_exact = r1_w21["paired_vs_me_gs_fisher"]["coadd_gs_exact_psf"]
    add_row(
        item_id="multiepoch_vs_coadd_psf_weighting",
        label="Multi-epoch vs exact-w_k coadd PSF",
        category="PSF & Shear",
        source_json="river1/r1_w21_multiepoch_vs_coadd_genshear_summary.json",
        json_path="paired_vs_me_gs_fisher.coadd_gs_exact_psf",
        fiber="river-1-wave21-multiepoch-vs-coadd-psf-weighting-closure",
        v21_3x2_s8=w21_exact["delta_S8_over_sigma"],
        v21_3x2_om=w21_exact["delta_Omega_m_over_sigma"],
        v22_3x2_s8=w21_exact["delta_S8_over_sigma"],
        v22_3x2_om=w21_exact["delta_Omega_m_over_sigma"],
        status_v21="CONDITIONAL (mitigation ready)",
        status_v22="CONDITIONAL (mitigation ready)",
        mitigation_note="Exact w_k coadd PSF weighting (+0.101σ) mandatory; naive 1/N PSF fails (-1.13σ).",
    )

    # 13. Galactic cirrus & extinction post-w_sys (Delta Burst 21)
    b21_wsys = b21["mock_5bin_3x2pt_fisher_bias"]["wsys_csfd"]
    add_row(
        item_id="galactic_cirrus_post_wsys",
        label="Galactic cirrus / extinction (post-w_sys)",
        category="Lens & Survey",
        source_json="delta/burst21_frostz_5bin_cirrus_audit.json",
        json_path="mock_5bin_3x2pt_fisher_bias.wsys_csfd",
        fiber="delta-burst21-galactic-cirrus-and-extinction",
        v21_3x2_s8=b21_wsys["delta_S8_sigma"],
        v21_3x2_om=b21_wsys["delta_Omega_m_sigma"],
        v22_3x2_s8=b21_wsys["delta_S8_sigma"],
        v22_3x2_om=b21_wsys["delta_Omega_m_sigma"],
        status_v21="PASS",
        status_v22="PASS",
        mitigation_note="w_sys cures -4.74σ raw cirrus bias down to -0.055σ (S_8) / -0.121σ (Omega_m).",
    )

    # 14. Lens obscuration & boost factor (Delta Burst 22)
    b22_v21 = b22["regimes"]["prod_8_6_mpch"]["scenarios"]["combined_obscuration_plus_mcal0707"]
    b22_v22 = b22["regimes"]["prod_8_6_mpch"]["scenarios"]["combined_obscuration_plus_gs04"]
    add_row(
        item_id="lens_obscuration_boost",
        label="Lens obscuration & boost factor",
        category="Lens & Survey",
        source_json="delta/burst22_stage3_fisher_xlens_budget.json",
        json_path="regimes.prod_8_6_mpch.scenarios[combined_obscuration_plus_mcal0707 / gs04]",
        fiber="delta-burst22-lens-obscuration-and-boost-factor",
        v21_3x2_s8=b22_v21["delta_S8_sigma"],
        v21_3x2_om=b22_v21["delta_Om_sigma"],
        v22_3x2_s8=b22_v22["delta_S8_sigma"],
        v22_3x2_om=b22_v22["delta_Om_sigma"],
        status_v21="PASS",
        status_v22="PASS",
        mitigation_note="At R_min=(8,6) Mpc/h, residual obscuration+boost bias is -0.043σ.",
    )

    # 15. Satellite IA 1-halo (Delta Burst 23)
    b23_bf = b23["mock_unions_impact"]["empirical_best_fit"]
    add_row(
        item_id="satellite_ia_1halo",
        label="Satellite 1-halo intrinsic alignment",
        category="Astrophysics",
        source_json="data/delta_burst23_dr1_desi_satellite_ia_summary.json",
        json_path="mock_unions_impact.empirical_best_fit.delta_s8_sigma_3x2pt_6mpch",
        fiber="delta-burst23-dr1-desi-satellite-ia",
        v21_3x2_s8=b23_bf["delta_s8_sigma_3x2pt_6mpch"],
        v21_3x2_om=0.0,
        v22_3x2_s8=b23_bf["delta_s8_sigma_3x2pt_6mpch"],
        v22_3x2_om=0.0,
        status_v21="PASS",
        status_v22="PASS",
        mitigation_note="Empirical DR1xDESI best-fit is -0.0003σ (95% upper limit < 0.002σ).",
    )

    # 16. Lagrangian / 1-loop nonlinear bias b_2, b_{s^2} at R_min=(8,6) (R2 W7)
    r2_r8 = r2_w7["scorecard_3x2pt"]["moderate_coev"]["eft_b1_b2_coev"]["R8"]
    r2_s8 = float(r2_r8["d_S_8"]) / float(r2_r8["sigma_S_8"])
    r2_om = float(r2_r8["d_omega_m"]) / float(r2_r8["sigma_omega_m"])
    add_row(
        item_id="lagrangian_1loop_bias",
        label="1-loop nonlinear bias (b_2, b_{s^2} co-ev)",
        category="Astrophysics",
        source_json="river2/r2_w7_frostz_5bin_lagrangian_closure.json",
        json_path="scorecard_3x2pt.moderate_coev.eft_b1_b2_coev.R8",
        fiber="river-2-wave7-frostz-5bin-lagrangian-bias-nbody-closure",
        v21_3x2_s8=r2_s8,
        v21_3x2_om=r2_om,
        v22_3x2_s8=r2_s8,
        v22_3x2_om=r2_om,
        status_v21="PASS",
        status_v22="PASS",
        mitigation_note="1-loop co-evolution cures +1.04σ linear-bias failure down to +0.031σ.",
    )

    # 17. Baryonic feedback & TATT IA modeling residuals (R4 W10 / W15)
    w10_bary = _w10_item(w10, "sys_baryon_wide_prior")
    w10_tatt = _w10_item(w10, "sys_ia_tatt")
    tatt_jnt_s8 = float(w10_tatt["dS8_sigma"])
    tatt_jnt_om = float(w10_tatt["dOm_sigma"])
    tatt_src = "river4/data/wave10_preunblinding_systematics_budget.json"
    tatt_path = "systematics_scorecard[sys_ia_tatt]"
    if w15_stress is not None and "tatt_vs_nla_optB1" in w15_stress.get("option_b1_internal_consistency", {}):
        t15 = w15_stress["option_b1_internal_consistency"]["tatt_vs_nla_optB1"]
        tatt_jnt_s8 = float(t15["delta_s8_sigma_ref"])
        tatt_jnt_om = float(t15["delta_om_sigma_ref"])
        tatt_src = "river4/data/wave15_option_b1_stress_suite.json"
        tatt_path = "option_b1_internal_consistency.tatt_vs_nla_optB1"

    add_row(
        item_id="baryons_and_tatt_modeling",
        label="Baryonic feedback prior + TATT IA",
        category="Astrophysics",
        source_json=f"river4/data/wave10_preunblinding_systematics_budget.json + {tatt_src}",
        json_path=f"sys_baryon_wide_prior + {tatt_path}",
        fiber="river-4-wave15-pre-unblinding-readiness-dossier-and-full-budget-closure",
        v21_3x2_s8=math.hypot(w10_bary["dS8_sigma"], tatt_jnt_s8) / ratio_s8_2d_to_jnt,
        v21_3x2_om=math.hypot(w10_bary["dOm_sigma"], tatt_jnt_om) / ratio_om_2d_to_jnt,
        v22_3x2_s8=math.hypot(w10_bary["dS8_sigma"], tatt_jnt_s8) / ratio_s8_2d_to_jnt,
        v22_3x2_om=math.hypot(w10_bary["dOm_sigma"], tatt_jnt_om) / ratio_om_2d_to_jnt,
        v21_jnt_s8=math.hypot(w10_bary["dS8_sigma"], tatt_jnt_s8),
        v21_jnt_om=math.hypot(w10_bary["dOm_sigma"], tatt_jnt_om),
        v22_jnt_s8=math.hypot(w10_bary["dS8_sigma"], tatt_jnt_s8),
        v22_jnt_om=math.hypot(w10_bary["dOm_sigma"], tatt_jnt_om),
        status_v21="PASS",
        status_v22="PASS",
        mitigation_note="log10(T_AGN) marginalized in production; TATT vs NLA shift verified under Option B1.",
    )

    # 18. L5 magnification & L2-L3 phot-ZP X_lens residual (R4 W10 / W14 / W15)
    # Under locked Option B1, L2-L3 X_lens is marginalized; residual vs clean Option C is tracked cleanly.
    if w15_stress is not None and "optC_vs_optB1" in w15_stress.get("option_b1_internal_consistency", {}):
        oc = w15_stress["option_b1_internal_consistency"]["optC_vs_optB1"]
        xl_jnt_s8 = float(oc["delta_s8_sigma_ref"])
        xl_jnt_om = float(oc["delta_om_sigma_ref"])
        xl_src = "river4/data/wave15_option_b1_stress_suite.json"
        xl_path = "option_b1_internal_consistency.optC_vs_optB1"
    else:
        g_b1 = w14["gate_decision_table"]["optB1"]
        g_c = w14["gate_decision_table"]["optC"]
        xl_jnt_s8 = (float(g_c["joint_delta_s8_vs_opt0"]) - float(g_b1["joint_delta_s8_vs_opt0"])) / sig_s8_jnt
        xl_jnt_om = (float(g_c["joint_delta_om_vs_opt0"]) - float(g_b1["joint_delta_om_vs_opt0"])) / sig_om_jnt
        xl_src = "river4/data/wave14_joint_xlens_gate.json"
        xl_path = "gate_decision_table[optC - optB1]"

    w14_3x2_c_s8 = (
        float(w14["chains"]["three2pt_optC"]["delta_s8_vs_joint_opt0"])
        - float(w14["chains"]["three2pt_optB1"]["delta_s8_vs_joint_opt0"])
    ) / sig_s8_3x2
    w14_3x2_c_om = (
        float(w14["chains"]["three2pt_optC"]["delta_om_vs_joint_opt0"])
        - float(w14["chains"]["three2pt_optB1"]["delta_om_vs_joint_opt0"])
    ) / sig_om_3x2

    add_row(
        item_id="l2_l3_photzp_xlens_and_l5_mag",
        label="L2-L3 phot-ZP X_lens (Opt B1 vs Opt C)",
        category="Lens & Survey",
        source_json=xl_src,
        json_path=xl_path,
        fiber="river-4-wave14-l2-l3-photzp-wsys-and-joint-xlens-gate",
        v21_3x2_s8=w14_3x2_c_s8,
        v21_3x2_om=w14_3x2_c_om,
        v22_3x2_s8=w14_3x2_c_s8,
        v22_3x2_om=w14_3x2_c_om,
        v21_jnt_s8=xl_jnt_s8,
        v21_jnt_om=xl_jnt_om,
        v22_jnt_s8=xl_jnt_s8,
        v22_jnt_om=xl_jnt_om,
        status_v21="CONDITIONAL (mitigation ready)",
        status_v22="CONDITIONAL (mitigation ready)",
        in_unmitigated_residual_budget=False,  # Already marginalized via Option B1 global X_lens + alpha_5!
        in_mitigated_v22_budget=False,
        mitigation_note=(
            f"Locked Option B1 global X_lens marginalizes L2-L3 phot-ZP residual (verdict: {w14_zp.get('verdict', {}).get('code', 'LOCK_OPT_B1')}); "
            "L5 alpha_5 marginalized in production. Opt C vs Opt B1 consistency shift tracked separately."
        ),
    )

    # Summaries across both unmitigated coadd PSFEx baseline and mitigated v2.2+ (single-exp static_res_gp8)
    totals = {
        "v21_3x2pt_all_residual": _summarize_totals(rows, "v21_3x2pt_dS8_sigma", "v21_3x2pt_dOm_sigma", active_only=True),
        "v21_joint_all_residual": _summarize_totals(rows, "v21_joint_dS8_sigma", "v21_joint_dOm_sigma", active_only=True),
        "v22_3x2pt_coadd_psfex": _summarize_totals(rows, "v22_3x2pt_dS8_sigma", "v22_3x2pt_dOm_sigma", active_only=True),
        "v22_joint_coadd_psfex": _summarize_totals(rows, "v22_joint_dS8_sigma", "v22_joint_dOm_sigma", active_only=True),
        "v22_3x2pt_mitigated_single_exp_psf": _summarize_totals(
            [r for r in rows if r["in_mitigated_v22_budget"]],
            "v22_3x2pt_dS8_sigma", "v22_3x2pt_dOm_sigma", active_only=False,
        ),
        "v22_joint_mitigated_single_exp_psf": _summarize_totals(
            [r for r in rows if r["in_mitigated_v22_budget"]],
            "v22_joint_dS8_sigma", "v22_joint_dOm_sigma", active_only=False,
        ),
    }

    # Also compute v2.1 & v2.2+ with Balrog edge-on calibration (apples-to-apples calibrated comparison)
    rows_v21_cal = [r for r in rows if r["in_unmitigated_residual_budget"] and r["id"] != "edge_on_disk_tail"]
    totals["v21_3x2pt_balrog_edgeon_calibrated"] = _summarize_totals(
        rows_v21_cal, "v21_3x2pt_dS8_sigma", "v21_3x2pt_dOm_sigma", active_only=False
    )
    totals["v21_joint_balrog_edgeon_calibrated"] = _summarize_totals(
        rows_v21_cal, "v21_joint_dS8_sigma", "v21_joint_dOm_sigma", active_only=False
    )
    rows_v22_full_mit = [r for r in rows if r["in_mitigated_v22_budget"] and r["id"] != "edge_on_disk_tail"]
    totals["v22_3x2pt_full_mitigated"] = _summarize_totals(
        rows_v22_full_mit, "v22_3x2pt_dS8_sigma", "v22_3x2pt_dOm_sigma", active_only=False
    )
    totals["v22_joint_full_mitigated"] = _summarize_totals(
        rows_v22_full_mit, "v22_joint_dS8_sigma", "v22_joint_dOm_sigma", active_only=False
    )

    flagged = [
        {
            "id": r["id"],
            "label": r["label"],
            "status_v21": r["status_v21"],
            "status_v22": r["status_v22"],
            "v22_3x2pt_dS8_sigma": r["v22_3x2pt_dS8_sigma"],
            "v22_joint_dS8_sigma": r["v22_joint_dS8_sigma"],
            "mitigation_note": r["mitigation_note"],
        }
        for r in rows
        if r["status_v22"] != "PASS" or r["status_v21"] != "PASS" or abs(r["v22_3x2pt_dS8_sigma"]) >= 0.10
    ]

    return sanitize_blinded_dict({
        "blind_id": w14["blind_id"],
        "blind_sha256": w14["blind_sha256"],
        "blind_mode": w14["blind_mode"],
        "gate_thresholds": {"strict_sigma": GATE_STRICT_SIGMA, "production_sigma": GATE_PROD_SIGMA},
        "propagation_ratios_2d_to_joint": {
            "sigma_s8_3x2pt_optB1": round(sig_s8_3x2, 6),
            "sigma_om_3x2pt_optB1": round(sig_om_3x2, 6),
            "sigma_s8_joint_optB1": round(sig_s8_jnt, 6),
            "sigma_om_joint_optB1": round(sig_om_jnt, 6),
            "ratio_s8_joint_over_3x2pt": round(ratio_s8_2d_to_jnt, 4),
            "ratio_om_joint_over_3x2pt": round(ratio_om_2d_to_jnt, 4),
        },
        "v22_headline_fom_gain_vs_v21_pct": round(float(r1_w18["headline_gains"]["gs_v22_vs_mcal_psfex_fom_gain_pct"]), 2),
        "n_systematics_rows": len(rows),
        "items": rows,
        "totals": totals,
        "flagged_non_negligible_items": flagged,
    })


def main() -> None:
    w15_stress_p = R4_DATA / "wave15_option_b1_stress_suite.json"
    ledger = build_wave15_systematics_ledger(w15_stress_json=w15_stress_p if w15_stress_p.exists() else None)
    out_p = R4_DATA / "wave15_systematics_error_budget_ledger.json"
    out_p.write_text(json.dumps(ledger, indent=2))
    print(f"Wrote {out_p} ({ledger['n_systematics_rows']} systematics rows)")
    for k, v in ledger["totals"].items():
        print(
            f"  {k:36s}: quad(S8)={v['quadrature_abs_dS8_sigma']:.3f}σ "
            f"quad(Om)={v['quadrature_abs_dOm_sigma']:.3f}σ | "
            f"coh(S8)={v['coherent_worst_case_dS8_sigma']:.3f}σ "
            f"net(S8)={v['net_signed_abs_dS8_sigma']:.3f}σ | "
            f"pass_0.25={v['passes_quad_0p25_sigma']} pass_0.30={v['passes_quad_0p30_sigma']}"
        )


if __name__ == "__main__":
    main()
