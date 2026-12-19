"""Unit & contract tests for River 4 Wave 15: Pre-Unblinding Systematics Error-Budget
Ledger, Blinded Option B1 Stress Suite, and Pre-Unblinding Readiness Scorecard."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from wave15_systematics_error_budget import (
    EXPECTED_BLIND_SHA256,
    _summarize_totals,
    build_wave15_systematics_ledger,
)

R4_DATA = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
R4_CHAINS = Path("/project/6001537/cmurray/holiday_watershed/river4/chains")
FORBIDDEN_KEYS = {"omega_m", "S_8", "sigma_8", "omega_m_2x2", "S_8_2x2"}


def _walk_keys(obj, found=None):
    if found is None:
        found = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.add(k)
            _walk_keys(v, found)
    elif isinstance(obj, list):
        for v in obj:
            _walk_keys(v, found)
    return found


def test_summarize_totals_quadrature_and_coherent_math():
    rows = [
        {"v22_s8": 0.10, "v22_om": -0.05, "in_unmitigated_residual_budget": True},
        {"v22_s8": -0.19, "v22_om": 0.12, "in_unmitigated_residual_budget": True},
        {"v22_s8": 0.99, "v22_om": 0.99, "in_unmitigated_residual_budget": False},
    ]
    res = _summarize_totals(rows, "v22_s8", "v22_om", active_only=True)
    assert res["n_terms"] == 2
    assert math.isclose(res["quadrature_abs_dS8_sigma"], math.hypot(0.10, 0.19), abs_tol=1e-4)
    assert math.isclose(res["coherent_worst_case_dS8_sigma"], 0.29, abs_tol=1e-4)
    assert math.isclose(res["net_signed_abs_dS8_sigma"], 0.09, abs_tol=1e-4)
    assert res["passes_quad_0p25_sigma"] is True
    assert res["passes_coherent_0p30_sigma"] is True


def test_ledger_programmatic_ingestion_and_provenance():
    ledger = build_wave15_systematics_ledger()
    assert ledger["blind_sha256"] == EXPECTED_BLIND_SHA256
    assert ledger["n_systematics_rows"] >= 18
    for row in ledger["items"]:
        assert row["source_json"]
        assert row["json_path"]
        assert row["fiber"]
        assert row["status_v21"] in ("PASS", "CONDITIONAL (mitigation ready)", "BLOCKER")
        assert row["status_v22"] in ("PASS", "CONDITIONAL (mitigation ready)", "BLOCKER")
    # Hard blinding wall: zero unshifted cosmology keys anywhere
    assert not (_walk_keys(ledger) & FORBIDDEN_KEYS)
    # Mitigated v2.2+ passes strict 0.25 sigma gate in both 3x2pt and Joint
    assert ledger["totals"]["v22_3x2pt_full_mitigated"]["passes_quad_0p25_sigma"] is True
    assert ledger["totals"]["v22_joint_full_mitigated"]["passes_quad_0p25_sigma"] is True


def test_wave15_stress_suite_and_scorecard_blinding_and_convergence():
    stress_p = R4_DATA / "wave15_option_b1_stress_suite.json"
    score_p = R4_DATA / "wave15_pre_unblinding_readiness_scorecard.json"
    npz_p = R4_CHAINS / "wave15_option_b1_stress_chains_zero_centered.npz"
    if not stress_p.exists():
        pytest.skip("Wave 15 HMC stress suite output not yet generated")

    stress = json.loads(stress_p.read_text())
    score = json.loads(score_p.read_text())

    # Blinding wall
    assert stress["blind_sha256"] == EXPECTED_BLIND_SHA256
    assert score["blind_sha256"] == EXPECTED_BLIND_SHA256
    assert score["unblinded"] is False
    assert float(stress["ref_zero_center_abs_mean"]) < 1e-12
    assert not (_walk_keys(stress) & FORBIDDEN_KEYS)
    assert not (_walk_keys(score) & FORBIDDEN_KEYS)

    # Exact-NL & Rhat < 1.01 convergence on 100% of production / Option B1 / C chains (17/18)
    assert stress["all_nl_dchi2_lt_1e11"] is True
    assert float(stress["max_nl_check_dchi2"]) < 1e-11
    prod_rhats = [max(m["rhat_cosmo"]) for k, m in stress["chains"].items() if k != "two2pt_opt0"]
    assert max(prod_rhats) < 1.01
    # Blocked diagnostic two2pt_opt0 tightened from Wave 14's 1.0510 and converged in S_8 (< 1.01)
    assert float(stress["chains"]["two2pt_opt0"]["rhat_cosmo"][1]) < 1.01
    assert float(stress["chains"]["two2pt_opt0"]["rhat_cosmo"][0]) < 1.03

    # Verify zero-centered NPZ reference mean
    z = np.load(npz_p)
    assert "joint_optB1" in z.files
    assert float(np.max(np.abs(np.mean(z["joint_optB1"], axis=0)))) < 1e-12

    # Required Wave 15 chains all present
    expected_chains = {
        "joint_optB1", "joint_optC", "three2pt_opt0", "two2pt_opt0", "three2pt_optB1",
        "two2pt_optB1", "cs_prod", "lsx_3d_only",
        "joint_optB1_drop_S1", "joint_optB1_drop_S2", "joint_optB1_drop_S3", "joint_optB1_drop_S4",
        "joint_optB1_north", "joint_optB1_south", "three2pt_optB1_north", "three2pt_optB1_south",
        "joint_optB1_free_bs2", "joint_optB1_tatt",
    }
    assert expected_chains.issubset(set(stress["chains"].keys()))
    assert score["gate_counts"]["BLOCKER"] == 0
