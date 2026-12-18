#!/usr/bin/env python3
"""Unit tests for River 4 Wave 13: Catalogue-level frostz L2-L3 X_lens < 1 Forensics."""

from __future__ import annotations

import numpy as np
import pytest

from wave13_xlens_forensics_model import (
    FROSTZ_EDGES_4BIN,
    build_w13_rband_masks_2d,
    compute_composite_depth_and_seeing,
    compute_nz_width_metrics,
    compute_probe_pull_summary,
    predict_xlens_from_clustered_stars,
    predict_xlens_from_nz_ratio,
    sanitize_blinded_dict,
    select_depth_stratified_quality,
)


class _DummyEngine:
    """Minimal mock of ThreeByTwoEngine for unit-testing R-band masks."""

    def __init__(self) -> None:
        self.z_l = np.linspace(0.0, 1.5, 151)
        centers = [0.30, 0.44, 0.60, 0.75, 0.90]
        self.nz_l = np.array([np.exp(-0.5 * ((self.z_l - c) / 0.05) ** 2) for c in centers])
        self.theta_arcmin = np.geomspace(2.5, 250.0, 20)
        self.fid = {"h": 0.6736}

    def chi_of_z(self, z: float) -> float:
        # Approximate linear comoving distance in Mpc (chi * h ~ 3000 * z Mpc/h)
        return (3000.0 / self.fid["h"]) * float(z)


def test_nz_width_metrics_gaussian_exact() -> None:
    """For a Gaussian n(z) ~ N(mu, sig^2), W_eff = [int n^2 dz]^{-1} = 2*sqrt(pi)*sig."""
    z = np.linspace(0.0, 1.5, 3001)
    mu, sig = 0.50, 0.06
    p = np.exp(-0.5 * ((z - mu) / sig) ** 2)
    m = compute_nz_width_metrics(z, p)
    assert abs(m["z_mean"] - mu) < 1e-4
    assert abs(m["z_std"] - sig) < 1e-4
    assert abs(m["sigma_68"] - sig) < 2e-4
    expected_weff = 2.0 * np.sqrt(np.pi) * sig
    assert abs(m["w_eff"] - expected_weff) / expected_weff < 1e-3
    # Gaussian 3-sigma two-sided tail is 0.0027
    assert abs(m["tail_frac_3sig"] - 0.0027) < 5e-4


def test_predict_xlens_from_nz_ratio_scaling() -> None:
    """A 25% narrower true n(z) (W_eff_true = 0.75 * W_eff_som) yields X_lens = sqrt(0.75) = 0.8660."""
    xl = predict_xlens_from_nz_ratio(0.75, 1.00)
    assert abs(xl - np.sqrt(0.75)) < 1e-12
    assert abs(predict_xlens_from_nz_ratio(1.0, 1.0) - 1.0) < 1e-12


def test_predict_xlens_from_clustered_stars_limits() -> None:
    """Unclustered stars (w_ss=0) cancel identically (X_lens=1); clustered stars suppress X_lens < 1."""
    assert predict_xlens_from_clustered_stars(0.05, 0.0) == 1.0
    assert predict_xlens_from_clustered_stars(0.0, 100.0) == 1.0
    # 1% stars with w_ss = 10 * w_gg gives tiny suppression
    xl_small = predict_xlens_from_clustered_stars(0.01, 10.0)
    assert 0.999 < xl_small < 1.0
    # 10% stars with w_ss = 50 * w_gg gives strong suppression
    xl_big = predict_xlens_from_clustered_stars(0.10, 50.0)
    assert xl_big < 0.85
    with pytest.raises(ValueError):
        predict_xlens_from_clustered_stars(1.0, 1.0)


def test_rband_masks_2d_disjoint_and_respect_theta_max() -> None:
    """R-band masks partition w(theta) and gamma_t(theta) cleanly and respect theta_max."""
    eng = _DummyEngine()
    ml_base = {"xi_p": np.ones((10, 20), dtype=bool), "xi_m": np.ones((10, 20), dtype=bool), "gt": np.ones((5, 4, 20), dtype=bool)}
    mf_base = {"w": np.ones((5, 20), dtype=bool), "gt": np.ones((5, 4, 20), dtype=bool)}

    ml_s, mf_s = build_w13_rband_masks_2d(ml_base, mf_base, eng, r_min_gg_mpch=8.0, r_max_gg_mpch=15.0, r_min_gk_mpch=6.0, r_max_gk_mpch=15.0, theta_max_w_arcmin=100.0)
    ml_m, mf_m = build_w13_rband_masks_2d(ml_base, mf_base, eng, r_min_gg_mpch=15.0, r_max_gg_mpch=40.0, r_min_gk_mpch=15.0, r_max_gk_mpch=40.0, theta_max_w_arcmin=100.0)
    ml_l, mf_l = build_w13_rband_masks_2d(ml_base, mf_base, eng, r_min_gg_mpch=40.0, r_max_gg_mpch=100.0, r_min_gk_mpch=40.0, r_max_gk_mpch=100.0, theta_max_w_arcmin=100.0)

    # CS preserved, LSx gt masked when keep_lsx_gt=False
    assert ml_s["xi_p"].all()
    assert not ml_s["gt"].any()
    # Non-empty bands and no theta > 100' included
    assert mf_s["w"].any() and mf_m["w"].any() and mf_l["w"].any()
    assert not mf_l["w"][:, eng.theta_arcmin > 100.0].any()
    # Small and large bands strictly disjoint
    assert not np.any(mf_s["w"] & mf_l["w"])


def test_depth_stratified_selection_is_depth_invariant() -> None:
    """select_depth_stratified_quality keeps exact 70% inside every (depth, seeing) stratum."""
    rng = np.random.default_rng(42)
    n = 20_000
    depth = rng.normal(0.0, 1.0, size=n)
    seeing = rng.normal(0.0, 1.0, size=n)
    z_phot = rng.uniform(0.20, 0.85, size=n)
    # Strongly couple sig_z to depth so naive cut would fail
    sig_z = np.clip(0.03 - 0.01 * depth + rng.normal(0.0, 0.005, size=n), 0.002, 0.2)
    odds = np.clip(0.8 + 0.05 * depth + rng.normal(0.0, 0.05, size=n), 0.1, 1.0)

    sel = select_depth_stratified_quality(z_phot, sig_z, odds, depth, seeing, bin_edges=FROSTZ_EDGES_4BIN, keep_frac=0.70)
    assert sel.shape == (n, 4)
    # Check depth invariance in every bin: fraction selected in deep vs shallow halves matches to <1%
    for b in range(4):
        in_b = (z_phot >= FROSTZ_EDGES_4BIN[b]) & (z_phot < FROSTZ_EDGES_4BIN[b + 1])
        deep = in_b & (depth >= np.median(depth[in_b]))
        shal = in_b & (depth < np.median(depth[in_b]))
        f_deep = float(sel[deep, b].mean())
        f_shal = float(sel[shal, b].mean())
        assert abs(f_deep - 0.70) < 0.015
        assert abs(f_shal - 0.70) < 0.015
        assert abs(f_deep - f_shal) < 0.015


def test_composite_depth_and_seeing_and_pull_summary() -> None:
    """Composite depth/seeing standardization and whitened chi2 pull summary."""
    feats = np.array([[24.0, 24.5, 25.0, 0.7], [23.0, 23.5, 24.0, 0.9]], dtype=np.float64)
    names = ["depth_g", "depth_r", "depth_i", "seeing_T"]
    d, s = compute_composite_depth_and_seeing(feats, names)
    assert d[0] > d[1]
    assert s[0] < s[1]

    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = np.array([1.0, 1.0, 3.0, 4.0])
    C = np.diag([0.25, 0.25, 0.25, 0.25])  # sigma = 0.5
    mask = np.array([True, True, True, False])
    ps = compute_probe_pull_summary(y, m, C, mask)
    assert ps["n"] == 3
    assert abs(ps["chi2"] - 4.0) < 1e-6  # (2-1)^2 / 0.25 = 4
    assert abs(ps["max_abs_pull"] - 2.0) < 1e-6


def test_sanitize_blinded_dict_blocks_absolute_cosmology() -> None:
    """Hard Blinding Wall sanitizer allows zero-centered deltas and rejects absolute cosmology."""
    safe = {"blind_sha256": "b82796449dfc760e", "d_cosmo_vs_ref": [0.001, -0.002], "params": {"X_lens_fr_1": {"mean": 0.76}}}
    assert sanitize_blinded_dict(safe) is safe
    for bad_key in ("omega_m", "S_8", "sigma_8", "S_8_2x2"):
        with pytest.raises(RuntimeError, match="HARD BLINDING WALL"):
            sanitize_blinded_dict({"nested": {bad_key: 0.78}})
