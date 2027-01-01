"""Tests for the auto-spectra-only B-mode statistic (no pass rule).

Verifies both:
1. ``null_tests_3x2pt.auto_bmode_statistic`` — 1-dof matched-filter amplitude on
   the four source auto-spectra alone (with full or diagonal covariance, flat or
   power-law template, and optional mock distribution), with no pass rule.
2. ``cosmo_val.bmode_ptes.GROUPS["auto"]`` — covariance-weighted auto-only
   amplitude alongside ``all``, ``low``, ``low_high``, ``high``.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest
from scipy import stats

from sp_validation import null_tests_3x2pt as nt
from sp_validation import sacc_io


def _import_bmode_ptes(monkeypatch):
    """Import bmode_ptes even in minimal envs lacking cosmo_val's optional deps."""
    try:
        from sp_validation.cosmo_val import bmode_ptes
        return bmode_ptes
    except ModuleNotFoundError:
        import importlib.util
        from pathlib import Path

        import sp_validation

        pkg_dir = Path(sp_validation.__file__).parent / "cosmo_val"
        pkg = types.ModuleType("sp_validation.cosmo_val")
        pkg.__path__ = [str(pkg_dir)]
        monkeypatch.setitem(sys.modules, "sp_validation.cosmo_val", pkg)
        spec = importlib.util.spec_from_file_location(
            "sp_validation.cosmo_val.bmode_ptes", pkg_dir / "bmode_ptes.py"
        )
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, "sp_validation.cosmo_val.bmode_ptes", mod)
        spec.loader.exec_module(mod)
        return mod


def test_auto_bmode_statistic_recovers_auto_only_signal_and_has_no_pass_rule():
    """An auto-only B-mode planted on the 4 diagonal pairs is recovered exactly
    and with higher SNR than an all-pair average; no pass/fail key is emitted."""
    n_source = 4
    pairs = [
        (f"l{i}", f"l{j}") for i in range(n_source) for j in range(i, n_source)
    ]
    ell = np.geomspace(30.0, 1800.0, 10)
    gamma = 0.8
    template = (ell / 1000.0) ** (-gamma)
    amp_true = 2.5e-9

    # Plant signal ONLY on the 4 auto-spectra (i == j); cross-spectra are zero.
    bb = np.zeros((len(pairs), len(ell)))
    for k, (a, b) in enumerate(pairs):
        if a == b:
            bb[k] = amp_true * template

    # Equal per-point variance across all pairs
    sigma_pt = 1e-9
    var = np.full_like(bb, sigma_pt**2)

    res_auto = nt.auto_bmode_statistic(bb, var, pairs=pairs, ell=ell, gamma=gamma)
    assert res_auto["value"] == pytest.approx(amp_true, rel=1e-12)
    expected_sigma = sigma_pt / np.sqrt(n_source * np.sum(template**2))
    assert res_auto["sigma"] == pytest.approx(expected_sigma, rel=1e-12)
    assert res_auto["z"] == pytest.approx(amp_true / expected_sigma, rel=1e-12)
    assert res_auto["pte"] == pytest.approx(
        2 * stats.norm.sf(abs(res_auto["z"])), rel=1e-12
    )
    assert res_auto["n_auto"] == 4
    assert res_auto["n_band"] == len(ell)
    # Explicitly a statistic without a pass rule
    for forbidden in ("pass", "passed", "fails", "fires", "threshold", "verdict"):
        assert forbidden not in res_auto

    # Compare against an all-pair matched filter on the same data: auto-only SNR
    # must exceed all-pair SNR by sqrt(10 / 4) = sqrt(2.5)
    t_all = np.tile(template, len(pairs))
    w_all = t_all / var.ravel()
    z_all = (w_all @ bb.ravel()) / np.sqrt(w_all @ t_all)
    assert res_auto["z"] / z_all == pytest.approx(np.sqrt(len(pairs) / n_source))

    # Full 2D covariance (with off-diagonal correlations) and mock ensemble
    rng = np.random.default_rng(7)
    n_tot = len(pairs) * len(ell)
    a_mat = rng.normal(scale=0.1 * sigma_pt, size=(n_tot, n_tot))
    cov = np.diag(var.ravel()) + (a_mat @ a_mat.T) / n_tot
    mocks = rng.multivariate_normal(np.zeros(n_tot), cov, size=200).reshape(
        200, len(pairs), len(ell)
    )
    res_cov = nt.auto_bmode_statistic(
        bb, cov, pairs=pairs, ell=ell, gamma=gamma, mocks=mocks
    )
    assert res_cov["value"] == pytest.approx(amp_true, rel=1e-10)
    assert res_cov["mocks"]["n"] == 200
    assert res_cov["mocks"]["scatter"] == pytest.approx(res_cov["sigma"], rel=0.2)


def test_bmode_ptes_includes_auto_group_without_pass_rule(monkeypatch):
    """bmode_ptes.GROUPS includes 'auto' (i == j) and amplitudes() isolates
    an auto-only BB offset on the 4 auto-spectra."""
    bmode_ptes = _import_bmode_ptes(monkeypatch)
    assert "auto" in bmode_ptes.GROUPS
    assert bmode_ptes.GROUPS["auto"](1, 1) and bmode_ptes.GROUPS["auto"](4, 4)
    assert not bmode_ptes.GROUPS["auto"](1, 2)

    z = np.linspace(0.01, 2.0, 20)
    s = sacc_io.new_sacc(
        {i: (z, np.exp(-((z - 0.3 - 0.25 * i) ** 2))) for i in range(4)}
    )
    ell = np.linspace(100, 1800, 6)
    for i in range(4):
        for j in range(i, 4):
            bb = np.full(len(ell), 1.0e-6 if i == j else 0.0)
            zeros = np.zeros(len(ell))
            sacc_io.add_pseudo_cl(
                s,
                (i, j),
                ell,
                zeros,
                bb,
                zeros,
                window_ells=np.arange(2000),
                window_weights=np.full((2000, len(ell)), 1 / 2000),
            )
    s.add_covariance(np.diag(np.full(len(s.mean), 1e-12)))

    amps = bmode_ptes.amplitudes(s, (300, 1600))
    assert "auto" in amps
    auto_bb = amps["auto"]["cl_bb"]
    # 4 auto-spectra x 4 ell bins in (300, 1600) = 16 points
    assert auto_bb["value"] == pytest.approx(1.0e-6)
    assert auto_bb["sigma"] == pytest.approx(1e-6 / np.sqrt(16))
    # All-pair average dilutes the 4 auto-spectra across all 10 pairs -> 0.4e-6
    assert amps["all"]["cl_bb"]["value"] == pytest.approx(0.4e-6)
    assert abs(auto_bb["value"] / auto_bb["sigma"]) > abs(
        amps["all"]["cl_bb"]["value"] / amps["all"]["cl_bb"]["sigma"]
    )
    for forbidden in ("pass", "passed", "fails", "fires", "threshold", "verdict"):
        assert forbidden not in auto_bb
