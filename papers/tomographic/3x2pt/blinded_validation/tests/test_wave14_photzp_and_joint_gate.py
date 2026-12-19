#!/usr/bin/env python3
"""Unit & blinding-invariant tests for River 4 Wave 14:
Multi-survey g/r/i phot-ZP w_sys forensics & blinded Joint LSx 3D + UNIONS 3x2pt X_lens-gate closure.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from wave14_photzp_model import (
    aggregate_pixel_medians,
    build_survey_boundary_features,
    decompose_delta_g_variance,
    fit_stellar_locus_residual,
    predict_ns_w_split_from_nz,
    predict_xlens_after_wsys,
)
from wave14_joint_xlens_gate import compute_probe_tension

R4_DATA = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
R4_CHAINS = Path("/project/6001537/cmurray/holiday_watershed/river4/chains")
FORBIDDEN_KEYS = frozenset({"omega_m", "S_8", "sigma_8", "omega_m_2x2", "S_8_2x2"})


def test_stellar_locus_residual_recovers_injected_zp_offset() -> None:
    """3-pass sigma-clipped cubic locus recovers a regional +0.04 mag ZP offset cleanly."""
    rng = np.random.default_rng(202614)
    n = 5000
    gr = rng.uniform(0.3, 1.2, size=n)
    # True nonlinear stellar locus r-i = f(g-r)
    ri_true = 0.15 + 0.45 * (gr - 0.75) + 0.20 * (gr - 0.75) ** 2 - 0.08 * (gr - 0.75) ** 3
    region_b = np.arange(n) >= (n // 2)
    zp_shift = np.where(region_b, 0.04, 0.0)
    noise = rng.normal(0.0, 0.01, size=n)
    ri_obs = ri_true + zp_shift + noise
    # Inject 2% gross outliers
    ri_obs[:100] += 1.5

    resid, inlier, _ = fit_stellar_locus_residual(gr, ri_obs, deg=3, n_iter=3, sigma_clip=3.0)
    assert np.mean(inlier[100:]) > 0.95
    assert np.mean(inlier[:100]) < 0.05
    diff = float(np.median(resid[inlier & region_b]) - np.median(resid[inlier & ~region_b]))
    assert abs(diff - 0.04) < 0.003


def test_aggregate_pixel_medians_min_count_and_accuracy() -> None:
    """Pixel median aggregator enforces min_count and returns exact medians."""
    pix = np.array([2] * 35 + [5] * 10 + [7] * 40, dtype=np.int64)
    vals = np.concatenate([np.full(35, 0.02), np.full(10, 0.99), np.linspace(-0.05, 0.05, 40)])
    med, cnt = aggregate_pixel_medians(pix, vals, npix=12, min_count=30)
    assert cnt[2] == 35 and cnt[5] == 10 and cnt[7] == 40
    assert abs(med[2] - 0.02) < 1e-12
    assert np.isnan(med[5])
    assert abs(med[7]) < 1e-12


def test_survey_boundary_features_shape_and_finiteness() -> None:
    """Survey boundary feature builder returns 13 finite columns with expected flags."""
    n = 100
    ra = np.linspace(120.0, 240.0, n)
    dec = np.linspace(30.0, 60.0, n)
    fnames = [
        "f_ok_g", "f_ok_i", "f_ok_z", "f_ok_z2",
        "depth_g", "depth_r", "depth_i", "depth_z", "depth_z2",
    ]
    sp = np.ones((n, len(fnames)), dtype=np.float64)
    sp[:50, 2] = 0.0  # South half missing HSC z
    mat, names = build_survey_boundary_features(ra, dec, sp, fnames)
    assert mat.shape == (n, len(names))
    assert np.all(np.isfinite(mat))
    assert "has_hsc_z" in names
    assert float(np.mean(mat[:, names.index("has_hsc_z")])) == 0.5


def test_decompose_delta_g_variance_recovers_unique_signal() -> None:
    """Variance decomposition assigns unique Delta R^2 to the true driving group."""
    rng = np.random.default_rng(7)
    n = 2000
    g1 = rng.normal(size=(n, 3))
    g2 = rng.normal(size=(n, 3))
    g3 = rng.normal(size=(n, 2))
    # True signal driven 90% by g2 and 10% by g1, 0% by g3
    y = 0.9 * g2[:, 0] + 0.3 * g1[:, 1] + rng.normal(0.0, 0.2, size=n)
    dec = decompose_delta_g_variance(y, {"bnd": g1, "zp": g2, "dec": g3})
    assert dec["r2_all"] > 0.90
    assert dec["delta_r2_unique"]["zp"] > 0.70
    assert dec["delta_r2_unique"]["bnd"] > 0.05
    assert dec["delta_r2_unique"]["dec"] < 0.01


def test_xlens_recovery_and_ns_nz_split_scaling() -> None:
    """Exact scaling of X_lens ~ w^{-1/2} and Limber N-S w(theta) split ~ 1/W_eff."""
    # If w(theta) drops by 36% (ratio=0.64), X_lens scales by 1/0.8 = 1.25 -> 0.80 -> 1.00
    w_before = np.ones(10) * 1e-2
    w_after = np.ones(10) * 0.64e-2
    out = predict_xlens_after_wsys(0.80, w_before, w_after, np.ones(10, dtype=bool))
    assert abs(out["xlens_pred_after"] - 1.0) < 1e-4
    assert abs(out["rel_dw_mean"] - (-0.36)) < 1e-4

    # If North has identical W_eff to South -> 0% predicted split
    assert abs(predict_ns_w_split_from_nz(0.20, 0.20)) < 1e-12
    # If North is wider (W_N > W_S), w_N < w_S -> negative split
    assert predict_ns_w_split_from_nz(0.22, 0.18) < -0.15


def test_compute_probe_tension_zero_and_shifted() -> None:
    """Probe tension returns ~0 sigma for identical distributions and ~3 sigma for 3-sigma shift."""
    rng = np.random.default_rng(123)
    s_a = rng.normal(0.0, 0.01, size=(20000, 2))
    s_b = rng.normal(0.0, 0.01, size=(20000, 2))
    t0 = compute_probe_tension(s_a, s_b)
    assert t0["sigma_2d"] < 0.3

    s_c = s_b + np.array([0.0, 3.0 * np.sqrt(2.0) * 0.01])
    t3 = compute_probe_tension(s_a, s_c)
    assert 2.3 < t3["sigma_2d"] < 3.5
    assert abs(t3["sigma_s8_1d"] - 3.0) < 0.2


def _assert_no_forbidden_keys(obj: object) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k not in FORBIDDEN_KEYS, f"Forbidden unblinded key {k!r} found!"
            _assert_no_forbidden_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_forbidden_keys(item)


def test_wave14_outputs_blinding_and_convergence_if_present() -> None:
    """Verify Hard Blinding Wall, zero-centering (<1e-12), and convergence on Wave 14 outputs."""
    j_path = R4_DATA / "wave14_joint_xlens_gate.json"
    c_path = R4_CHAINS / "wave14_joint_xlens_gate_chains_zero_centered.npz"
    if not j_path.exists():
        pytest.skip("wave14_joint_xlens_gate.json not yet generated")
    d = json.loads(j_path.read_text())
    _assert_no_forbidden_keys(d)
    assert d["blind_sha256"] == "b82796449dfc760e"
    assert d["ref_zero_center_abs_mean"] < 1e-12
    assert d["all_nl_dchi2_lt_1e11"] is True
    for k, m in d["chains"].items():
        if k.startswith("joint_") or k in ("cs_prod", "lsx_3d_only"):
            assert max(m["rhat_cosmo"]) < 1.01, f"{k} rhat_cosmo={m['rhat_cosmo']} >= 1.01"

    if c_path.exists():
        nz = np.load(c_path)
        assert "joint_opt0" in nz.files
        ref_mean = np.max(np.abs(np.mean(nz["joint_opt0"], axis=0)))
        assert ref_mean < 1e-12
