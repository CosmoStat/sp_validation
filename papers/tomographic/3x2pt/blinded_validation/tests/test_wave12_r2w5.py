"""Unit tests for River 2 Wave 5 (bright completeness cut sweep and L5_unwise_bright closure)."""

from __future__ import annotations

import sys
from pathlib import Path

BV_DIR = Path(__file__).resolve().parents[1]
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from wave12_l5_bright_sweep import SWEEP_CANDIDATES, select_winner  # noqa: E402


def _make_cand(
    name: str,
    n_selected: int,
    w_rchi2: float,
    opt_dw: float,
    wise_dw: float,
    gx_pass: bool = True,
) -> dict:
    return {
        "name": name,
        "n_selected": n_selected,
        "w_l5_rchi2": w_rchi2,
        "opt_depth_med_abs_dw": opt_dw,
        "wise_w1_med_abs_dw": wise_dw,
        "passes_w_rchi2": w_rchi2 < 2.0,
        "passes_opt_dw": opt_dw < 0.005,
        "passes_wise_dw": wise_dw < 0.005,
        "passes_gx_null": gx_pass,
        "passes_all_gates": (w_rchi2 < 2.0) and (opt_dw < 0.005) and (wise_dw < 0.005) and gx_pass,
    }


def test_select_winner_maximizes_density_among_strict_passers() -> None:
    cands = [
        _make_cand("faint_fail", 430_000, 3.9, 0.022, 0.017, gx_pass=False),
        _make_cand("bright_pass_low_n", 80_000, 1.0, 0.002, 0.002, gx_pass=True),
        _make_cand("bright_pass_high_n", 150_000, 1.3, 0.003, 0.003, gx_pass=True),
        _make_cand("gx_fail_high_n", 200_000, 1.2, 0.002, 0.003, gx_pass=False),
    ]
    winner, passes_all = select_winner(cands)
    assert passes_all is True
    assert winner["name"] == "bright_pass_high_n"


def test_select_winner_fallback_when_none_pass_all() -> None:
    cands = [
        _make_cand("fail_all", 400_000, 4.0, 0.020, 0.018, gx_pass=False),
        _make_cand("pass_three", 180_000, 1.4, 0.003, 0.004, gx_pass=False),
        _make_cand("pass_two", 120_000, 1.1, 0.009, 0.006, gx_pass=True),
    ]
    winner, passes_all = select_winner(cands)
    assert passes_all is False
    assert winner["name"] == "pass_three"


def test_sweep_candidates_schema_is_valid() -> None:
    names = [c["name"] for c in SWEEP_CANDIDATES]
    assert len(names) == len(set(names)), "Duplicate candidate names in SWEEP_CANDIDATES"
    assert "w11_ref_m23p5_snr0" in names
    for c in SWEEP_CANDIDATES:
        assert 22.0 <= c["mref_max"] <= 23.5
        assert 0.0 <= c["w1_snr_min"] <= 20.0
        assert 0.5 <= c["keep_frac"] <= 1.0
        assert 0.0 <= c["opt_depth_q_min"] < 0.5
