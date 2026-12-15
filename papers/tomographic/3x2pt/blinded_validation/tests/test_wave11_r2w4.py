"""Unit tests for River 2 Wave 4 (5-bin L3 DESI rescue & high-z L5_unwise helpers)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

BV_DIR = Path(__file__).resolve().parents[1]
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from wave11_5bin_l3_desi_rescue import (  # noqa: E402
    fit_clustering_z_template_bounded,
    shift_and_stretch_nz,
)
from wave11_l5_unwise_som_nz_and_alpha import build_8band_color_features  # noqa: E402


def test_shift_and_stretch_nz_preserves_norm_and_moments() -> None:
    z = np.linspace(0.0, 1.5, 601)
    nz = np.exp(-0.5 * ((z - 0.55) / 0.06) ** 2)
    nz /= np.trapezoid(nz, z)

    dz_in = -0.020
    st_in = 1.15
    nz_mod = shift_and_stretch_nz(z, nz, dz=dz_in, stretch=st_in)

    assert np.all(nz_mod >= 0.0)
    assert np.isclose(np.trapezoid(nz_mod, z), 1.0, atol=1e-6)
    zm = float(np.trapezoid(z * nz_mod, z))
    zs = float(np.sqrt(np.trapezoid(((z - zm) ** 2) * nz_mod, z)))
    assert abs(zm - (0.55 + dz_in)) < 5e-4
    assert abs(zs - 0.06 * st_in) < 5e-4


def test_fit_clustering_z_template_bounded_recovers_shift_and_respects_alpha_bound() -> None:
    z_tpl = np.linspace(0.0, 1.5, 301)
    nz_tpl = np.exp(-0.5 * ((z_tpl - 0.53) / 0.07) ** 2)
    nz_tpl /= np.trapezoid(nz_tpl, z_tpl)

    z_mids = np.arange(0.20, 0.90, 0.03)
    nz_shifted = shift_and_stretch_nz(z_tpl, nz_tpl, dz=-0.017, stretch=1.08)
    y_wz = 0.02 * np.interp(z_mids, z_tpl, nz_shifted) * ((1.0 + z_mids) / 1.53) ** 0.8
    y_err = np.full_like(z_mids, 2e-4)

    res = fit_clustering_z_template_bounded(
        z_mids, y_wz, y_err, z_tpl, nz_tpl, z_window=(0.30, 0.78), alpha_bound=1.5
    )
    assert abs(res["dz_wz"] - (-0.017)) < 2e-3
    assert abs(res["stretch_wz"] - 1.08) < 0.03
    assert abs(res["alpha_u"]) <= 1.5 + 1e-6


def test_build_8band_color_features_handles_missing_bands_and_standardizes() -> None:
    rng = np.random.default_rng(42)
    f = rng.uniform(0.5, 20.0, size=(200, 8)).astype(np.float32)
    ok = np.ones((200, 8), dtype=bool)
    ok[:15, 0] = False
    ok[20:30, 7] = False
    f[5, 6] = -1.0

    X, mean, std = build_8band_color_features(f, ok)
    assert X.shape == (200, 8)
    assert np.all(np.isfinite(X))
    assert np.all(std > 0)
    assert np.max(np.abs(np.mean(X, axis=0))) < 1e-6

    X2, _, _ = build_8band_color_features(f[:50], ok[:50], ref_mean=mean, ref_std=std)
    assert X2.shape == (50, 8)
    assert np.all(np.isfinite(X2))
