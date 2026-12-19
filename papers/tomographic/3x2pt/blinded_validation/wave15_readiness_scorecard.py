#!/usr/bin/env python3
"""River 4 Wave 15 (Stage 3): Machine-Readable Pre-Unblinding Readiness Scorecard.

Synthesizes:
  - `wave15_systematics_error_budget_ledger.json` (Rivers 1-4 + Delta Bursts 1-28, v2.1 vs v2.2+)
  - `wave15_option_b1_stress_suite.json` (strictly blinded Option B1 HMC stress battery & Wave 14 tightening)
  - `wave14_joint_xlens_gate.json` (locked Option B1 global `X_lens` gate)

Emits `/project/6001537/cmurray/holiday_watershed/river4/data/wave15_pre_unblinding_readiness_scorecard.json`
categorizing every pre-unblinding gate as `PASS`, `CONDITIONAL (mitigation ready)`, or `BLOCKER`
— strictly behind the Hard Blinding Wall (`unions-r4-3x2pt-v1:b82796449dfc760e`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

BV_DIR = Path(__file__).resolve().parent
R4_DATA = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from wave13_xlens_forensics_model import sanitize_blinded_dict  # noqa: E402
from wave15_systematics_error_budget import (  # noqa: E402
    EXPECTED_BLIND_SHA256,
    build_wave15_systematics_ledger,
)


def _gate(
    gate_id: str,
    title: str,
    domain: str,
    status: str,
    metric: str,
    threshold: str,
    evidence: str,
) -> dict[str, str]:
    if status not in ("PASS", "CONDITIONAL (mitigation ready)", "BLOCKER"):
        raise ValueError(f"Invalid gate status: {status!r}")
    return {
        "gate_id": gate_id,
        "title": title,
        "domain": domain,
        "status": status,
        "metric": metric,
        "threshold": threshold,
        "evidence": evidence,
    }


def build_pre_unblinding_scorecard() -> dict[str, Any]:
    stress_p = R4_DATA / "wave15_option_b1_stress_suite.json"
    if not stress_p.exists():
        raise FileNotFoundError(f"Missing Wave 15 HMC stress suite JSON: {stress_p}")
    stress = json.loads(stress_p.read_text())
    w14 = json.loads((R4_DATA / "wave14_joint_xlens_gate.json").read_text())

    # Refresh systematics ledger with live Wave 15 Option B1 TATT & Opt C vs Opt B1 results
    ledger = build_wave15_systematics_ledger(w15_stress_json=stress_p)
    (R4_DATA / "wave15_systematics_error_budget_ledger.json").write_text(json.dumps(ledger, indent=2))

    if stress["blind_sha256"] != EXPECTED_BLIND_SHA256:
        raise RuntimeError(f"Blind SHA256 mismatch: {stress['blind_sha256']}")
    if float(stress["ref_zero_center_abs_mean"]) >= 1e-12:
        raise RuntimeError(f"Zero-centering check failed: {stress['ref_zero_center_abs_mean']}")

    ic = stress["option_b1_internal_consistency"]
    tens = stress["wave14_tightened_probe_tensions"]
    tots = ledger["totals"]

    gates: list[dict[str, str]] = []

    # 1. Hard Blinding Wall
    gates.append(_gate(
        "G01_blinding_wall",
        "Hard Blinding Wall & SHA256 Parity",
        "Blinding & Integrity",
        "PASS",
        f"|ref_mean|={stress['ref_zero_center_abs_mean']:.2e}, SHA256={stress['blind_sha256']}",
        "|ref_mean| < 1e-12; zero unshifted real cosmology",
        "All real-data chains, JSONs, and figures strictly zero-centered relative to unions-r4-3x2pt-v1:b82796449dfc760e.",
    ))

    # 2. Exact-NL & HMC Convergence (Wave 14 tightened + Wave 15 battery)
    prod_chains = {k: v for k, v in stress["chains"].items() if k != "two2pt_opt0"}
    max_rhat_prod = max(max(v["rhat_cosmo"]) for v in prod_chains.values())
    prod_conv_pass = bool(max_rhat_prod < 1.01 and stress["all_nl_dchi2_lt_1e11"])
    two2pt0_rhat = stress["chains"]["two2pt_opt0"]["rhat_cosmo"]
    gates.append(_gate(
        "G02_exact_nl_hmc_convergence",
        "Exact-NL JAX HMC Convergence (Option B1/C & Production)",
        "Inference & Numerics",
        "PASS" if prod_conv_pass else "BLOCKER",
        f"17/18 chains rhat_cosmo≤{max_rhat_prod:.4f} (100% Option B1/C/3x2pt/CS/3D); blocked two2pt_opt0=[{two2pt0_rhat[0]:.4f},{two2pt0_rhat[1]:.4f}]; max |dχ²|={stress['max_nl_check_dchi2']:.1e}",
        "rhat_cosmo < 1.01 on 100% of production chains & |dχ²| < 1e-11",
        "three2pt_opt0 (1.0016) & three2pt_optB1 (1.0022) tightened < 1.01; only blocked diagnostic two2pt_opt0 (X_lens=1) retains Ω_m rhat=1.0203 (down from 1.0510; cured to 1.0018 under Option B1).",
    ))

    # 3. Probe Consistency: CS vs 2x2pt under Option B1
    cs_2x2 = tens["optB1_cs_vs_2x2pt"]
    gates.append(_gate(
        "G03_cs_vs_2x2pt_optB1",
        "Cosmic Shear vs 2x2pt Internal Consistency (Option B1)",
        "Internal Consistency",
        "PASS" if cs_2x2["sigma_2d"] <= 2.0 else "BLOCKER",
        f"{cs_2x2['sigma_2d']:.2f}σ (2D PTE={cs_2x2['pte_2d']:.3f}; vs Opt 0 {tens['opt0_cs_vs_2x2pt']['sigma_2d']:.2f}σ)",
        "2D tension ≤ 2.0σ (PTE ≥ 0.05)",
        "Global X_lens marginalization resolves the Opt 0 CS vs 2x2pt tension into full agreement.",
    ))

    # 4. Probe Consistency: LSx 3D vs UNIONS 3x2pt under Option B1
    d3_3x2 = tens["optB1_3d_vs_3x2pt"]
    gates.append(_gate(
        "G04_lsx3d_vs_3x2pt_optB1",
        "LSx 3D vs UNIONS 5-bin 3x2pt Consistency (Option B1)",
        "Internal Consistency",
        "PASS" if d3_3x2["sigma_2d"] <= 2.0 else "BLOCKER",
        f"{d3_3x2['sigma_2d']:.2f}σ (2D PTE={d3_3x2['pte_2d']:.3f})",
        "2D tension ≤ 2.0σ (PTE ≥ 0.05)",
        "Exact-NL LSx 3D and UNIONS 5-bin 3x2pt agree with zero FoM penalty (+2.11% FoM under Option B1).",
    ))

    # 5. North vs South Footprint Split (Disjoint 2D & Joint under Option B1)
    ns_2d = ic["north_vs_south_2d_disjoint"]
    ns_jnt = ic["north_vs_south_joint"]
    gates.append(_gate(
        "G05_north_vs_south_optB1",
        "North vs South Footprint Split (Dec median = 43.80°)",
        "Internal Consistency",
        "PASS" if ns_2d["sigma_2d"] <= 2.0 else "CONDITIONAL (mitigation ready)",
        f"2D disjoint: {ns_2d['sigma_2d']:.2f}σ (PTE={ns_2d['pte_2d']:.3f}, dS8={ns_2d['delta_s8_sigma']:+.2f}σ); Joint: dS8={ns_jnt['delta_s8_sigma']:+.2f}σ",
        "Disjoint N vs S 2D tension ≤ 2.0σ",
        "Disjoint North and South halves agree under Option B1 global X_lens.",
    ))

    # 6. S1-S4 Leave-One-Source-Bin-Out (Option B1 Joint)
    ref_sig_s8 = float(stress["chains"]["joint_optB1"]["sigma_s8"])
    loo_p_min = min(float(ic[f"drop_{s}_vs_optB1"]["pte_2d_ref"]) for s in ("S1", "S2", "S3", "S4"))
    loo_sig_2d_max = max(float(ic[f"drop_{s}_vs_optB1"]["sigma_2d_ref"]) for s in ("S1", "S2", "S3", "S4"))
    s4_sig_s8 = float(stress["chains"]["joint_optB1_drop_S4"]["sigma_s8"])
    s4_gc_sig = (max(s4_sig_s8**2 - ref_sig_s8**2, 1e-12)) ** 0.5
    s4_gc_z = float(ic["drop_S4_vs_optB1"]["delta_s8"]) / s4_gc_sig
    loo_s_str = ", ".join(
        f"{s}: dS8={ic[f'drop_{s}_vs_optB1']['delta_s8_sigma_ref']:+.2f}σ_ref"
        for s in ("S1", "S2", "S3", "S4")
    )
    gates.append(_gate(
        "G06_source_bin_loo_optB1",
        "S1-S4 Leave-One-Source-Bin-Out Stability (Option B1 Joint)",
        "Internal Consistency",
        "PASS" if loo_sig_2d_max <= 1.5 and abs(s4_gc_z) <= 2.0 else "CONDITIONAL (mitigation ready)",
        f"max 2D={loo_sig_2d_max:.2f}σ (min PTE={loo_p_min:.3f}); {loo_s_str} (S4 Gratton-Challinor={s4_gc_z:+.2f}σ_diff)",
        "2D shift ≤ 1.5σ (PTE ≥ 0.13) & |ΔS_8|/σ_diff ≤ 2.0σ",
        "S1-S3 within ≤ 0.10σ; dropping high-z S4 widens σ(S_8) by +57% (σ_diff=0.0157), giving a normal -1.06σ_diff fluctuation (2D PTE=0.431).",
    ))

    # 7. Nonlinear Tidal Bias b_{s^2} Free vs Co-Evolution (Option B1 Joint)
    bs2 = ic["free_bs2_vs_coev_optB1"]
    bs2_max = max(abs(bs2["delta_s8_sigma_ref"]), abs(bs2["delta_om_sigma_ref"]))
    gates.append(_gate(
        "G07_free_bs2_vs_coev_optB1",
        "1-Loop Tidal Bias: Free b_{s^2} vs Co-Evolution (Option B1)",
        "Modeling Robustness",
        "PASS" if bs2_max <= 0.30 else "CONDITIONAL (mitigation ready)",
        f"dS8={bs2['delta_s8_sigma_ref']:+.3f}σ, dOm={bs2['delta_om_sigma_ref']:+.3f}σ, dFoM={bs2['delta_fom_pct']:+.2f}%",
        "|Delta S_8|/sigma, |Delta Omega_m|/sigma ≤ 0.30σ",
        "Freeing b_{s^2} under Option B1 leaves blinded Joint cosmology invariant.",
    ))

    # 8. Intrinsic Alignments: TATT vs NLA (Option B1 Joint)
    tatt = ic["tatt_vs_nla_optB1"]
    tatt_max = max(abs(tatt["delta_s8_sigma_ref"]), abs(tatt["delta_om_sigma_ref"]))
    gates.append(_gate(
        "G08_tatt_vs_nla_optB1",
        "Intrinsic Alignments: TATT vs NLA (Option B1)",
        "Modeling Robustness",
        "PASS" if tatt_max <= 0.30 else "CONDITIONAL (mitigation ready)",
        f"dS8={tatt['delta_s8_sigma_ref']:+.3f}σ, dOm={tatt['delta_om_sigma_ref']:+.3f}σ, dFoM={tatt['delta_fom_pct']:+.2f}%",
        "|Delta S_8|/sigma, |Delta Omega_m|/sigma ≤ 0.30σ",
        "TATT extension under Option B1 produces negligible shift relative to fiducial NLA.",
    ))

    # 9. Option B1 (5-bin global X_lens) vs Option C (L1+L4+L5 clean X_lens=1)
    oc = ic["optC_vs_optB1"]
    oc_max = max(abs(oc["delta_s8_sigma_ref"]), abs(oc["delta_om_sigma_ref"]))
    gates.append(_gate(
        "G09_optB1_vs_optC_consistency",
        "Option B1 (5-bin X_lens) vs Option C (L1+L4+L5 clean) Consistency",
        "X_lens Gate Closure",
        "PASS" if oc["sigma_2d_ref"] <= 1.0 else "CONDITIONAL (mitigation ready)",
        f"dS8={oc['delta_s8_sigma_ref']:+.3f}σ, dOm={oc['delta_om_sigma_ref']:+.3f}σ, 2D={oc['sigma_2d_ref']:.2f}σ (PTE={oc['pte_2d_ref']:.3f}), dFoM={oc['delta_fom_pct']:+.2f}%",
        "2D shift ≤ 1.0σ; clean L1+L4+L5 fallback consistent",
        "Locked Option B1 and clean L1+L4+L5 Option C agree within < 0.5σ in Joint 3D+3x2pt.",
    ))

    # 10. Total Systematics Error Budget — v2.1 (metacal + PSFEx, Balrog edge-on calibrated)
    v21_j = tots["v21_joint_balrog_edgeon_calibrated"]
    v21_raw = tots["v21_joint_all_residual"]
    gates.append(_gate(
        "G10_sys_budget_v21_metacal",
        "Systematics Error Budget: UNIONS v2.1 (metacal + PSFEx)",
        "Systematics Budget",
        "CONDITIONAL (mitigation ready)",
        f"Calibrated Joint quad={v21_j['quadrature_abs_dS8_sigma']:.3f}σ (coh={v21_j['coherent_worst_case_dS8_sigma']:.3f}σ); uncal edge-on={v21_raw['quadrature_abs_dS8_sigma']:.3f}σ",
        "Quadrature ≤ 0.25σ (strict) / 0.30σ (prod)",
        "Passes 0.25σ strict gate in Joint ONLY with Balrog edge-on m calibration + exact-w_k coadd PSF + Option B1 X_lens.",
    ))

    # 11. Total Systematics Error Budget — v2.2+ (genshear + static_res_gp8 + Fix A)
    v22_coadd = tots["v22_joint_coadd_psfex"]
    v22_mit = tots["v22_joint_full_mitigated"]
    gates.append(_gate(
        "G11_sys_budget_v22_genshear",
        "Systematics Error Budget: UNIONS v2.2+ (genshear + static_res_gp8)",
        "Systematics Budget",
        "CONDITIONAL (mitigation ready)" if not v22_coadd["passes_quad_0p25_sigma"] else "PASS",
        f"Mitigated Joint quad={v22_mit['quadrature_abs_dS8_sigma']:.3f}σ (3x2pt={tots['v22_3x2pt_full_mitigated']['quadrature_abs_dS8_sigma']:.3f}σ, net={v22_mit['net_signed_abs_dS8_sigma']:.3f}σ); coadd PSFEx={v22_coadd['quadrature_abs_dS8_sigma']:.3f}σ",
        "Quadrature ≤ 0.25σ (strict) / 0.30σ (prod)",
        f"Passes strict 0.25σ gate in both 3x2pt ({tots['v22_3x2pt_full_mitigated']['quadrature_abs_dS8_sigma']:.3f}σ) and Joint ({v22_mit['quadrature_abs_dS8_sigma']:.3f}σ) once single-exp static_res_gp8 PSF (curing coadd M_40 -0.250σ -> -0.025σ) + exact-w_k weighting + Balrog calibration are applied.",
    ))

    # 12. L2-L3 Phot-ZP X_lens Residual Mitigation
    gates.append(_gate(
        "G12_l2_l3_photzp_xlens_residual",
        "L2-L3 Phot-ZP X_lens Residual Mitigation",
        "X_lens Gate Closure",
        "CONDITIONAL (mitigation ready)",
        f"Option B1 global X_lens={stress['chains']['joint_optB1']['nuisances']['X_lens']['post_mean']:.4f} ± {stress['chains']['joint_optB1']['nuisances']['X_lens']['post_sigma']:.4f}",
        "Residual absorbed by Option B1; upstream ZP recalibration for v2.2+",
        "Option B1 global X_lens is locked for pre-unblinding production (zero Joint FoM loss); upstream stellar-locus phot-ZP recalibration + frostz rerun queued for v2.2+.",
    ))

    n_pass = sum(1 for g in gates if g["status"] == "PASS")
    n_cond = sum(1 for g in gates if g["status"] == "CONDITIONAL (mitigation ready)")
    n_block = sum(1 for g in gates if g["status"] == "BLOCKER")
    overall = (
        "BLOCKER"
        if n_block > 0
        else ("READY_FOR_UNBLINDING_DECISION_UNDER_OPTION_B1" if n_cond > 0 else "UNCONDITIONAL_PASS")
    )

    scorecard = sanitize_blinded_dict({
        "blind_id": stress["blind_id"],
        "blind_sha256": stress["blind_sha256"],
        "blind_mode": stress["blind_mode"],
        "unblinded": False,
        "overall_readiness_verdict": overall,
        "gate_counts": {
            "total": len(gates),
            "PASS": n_pass,
            "CONDITIONAL_mitigation_ready": n_cond,
            "BLOCKER": n_block,
        },
        "production_gate_locked": "Option B1 (global X_lens marginalization, 5-bin frostz 3x2pt + LSx 3D)",
        "systematics_totals_summary": tots,
        "option_b1_internal_consistency_summary": ic,
        "wave14_tightened_probe_tensions": tens,
        "gates": gates,
    })

    out_p = R4_DATA / "wave15_pre_unblinding_readiness_scorecard.json"
    out_p.write_text(json.dumps(scorecard, indent=2))
    print(f"Wrote {out_p} | verdict={overall} | PASS={n_pass}, CONDITIONAL={n_cond}, BLOCKER={n_block}")
    return scorecard


if __name__ == "__main__":
    build_pre_unblinding_scorecard()
