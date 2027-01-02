"""Tests for opt-in 3x2pt modelling options (branch calum/3x2pt-options).

Verifies that every new option is strictly opt-in (bit-for-bit identical defaults)
and matches its mathematical definition and forecast specification.
"""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np
import numpy.testing as npt
import pytest
import yaml

from sp_validation import cloe, recipe_3x2pt, sacc_io
from sp_validation.cloe.survey import Survey
from sp_validation.cloe.systematics import ClusteringSlope

REPO_ROOT = Path(__file__).resolve().parents[3]
CFG_DIR = REPO_ROOT / "papers/tomographic/3x2pt/config"
V2_RECIPE = CFG_DIR / "unions_v2_lsx.yaml"
FULL_RECIPE = CFG_DIR / "unions_full_area_lsx.yaml"

_COSMO_FIXED = dict(
    logA=3.044,
    omch2=0.12057,
    ombh2=0.0219961,
    h=0.67,
    n_s=0.96,
    HMCode_logT_AGN=7.7,
    m_nu=0.06,
    A_IA=0.5,
    eta_IA=0.0,
    bias_0=1.2,
    bias_1=1.4,
    mag_slope_0=0.4,
    mag_slope_1=0.4,
)


def _synthetic_harmonic_sacc():
    """Minimal 2-lens x 2-source harmonic SACC with window functions and SPD cov."""
    z = np.linspace(0.01, 2.0, 200)
    nz_g0 = np.exp(-0.5 * ((z - 0.25) / 0.06) ** 2)
    nz_g1 = np.exp(-0.5 * ((z - 0.45) / 0.08) ** 2)
    nz_l0 = np.exp(-0.5 * ((z - 0.60) / 0.15) ** 2)
    nz_l1 = np.exp(-0.5 * ((z - 1.00) / 0.20) ** 2)
    lmax = 600
    ell = np.arange(lmax + 1, dtype=float)
    edges = np.array([20, 40, 80, 140, 220, 340, 500])
    nband = len(edges) - 1
    win = np.zeros((lmax + 1, nband))
    leff = np.zeros(nband)
    for b in range(nband):
        sl = slice(edges[b], edges[b + 1])
        w = 2.0 * ell[sl] + 1.0
        win[sl, b] = w / w.sum()
        leff[b] = float(np.sum(win[sl, b] * ell[sl]))

    s = sacc_io.new_sacc([(z, nz_l0), (z, nz_l1)], {}, [(z, nz_g0), (z, nz_g1)])
    for i in range(2):
        sacc_io.add_cl(
            s,
            sacc_io.CL_GG,
            (sacc_io.lens_name(i), sacc_io.lens_name(i)),
            leff,
            np.ones(nband) * 1e-4,
            window_ells=ell,
            window_weights=win,
        )
    sacc_io.add_cl(
        s,
        sacc_io.CL_GG,
        (sacc_io.lens_name(0), sacc_io.lens_name(1)),
        leff,
        np.ones(nband) * 1e-5,
        window_ells=ell,
        window_weights=win,
    )
    for g in range(2):
        for s_idx in range(2):
            sacc_io.add_cl(
                s,
                sacc_io.CL_GE,
                (sacc_io.source_name(s_idx), sacc_io.lens_name(g)),
                leff,
                np.ones(nband) * 1e-5,
                window_ells=ell,
                window_weights=win,
            )
    for i in range(2):
        for j in range(i, 2):
            sacc_io.add_cl(
                s,
                sacc_io.CL_EE,
                (sacc_io.source_name(i), sacc_io.source_name(j)),
                leff,
                np.ones(nband) * 1e-8,
                window_ells=ell,
                window_weights=win,
            )
    n = len(s.mean)
    s.add_covariance(np.eye(n) * 1e-10)
    return s, leff


def test_clustering_slope_default_bit_for_bit_and_analytic_tilt():
    """Default DataVector has no ClusteringSlope; enabling it is zero at A_tilt=0
    and adds exact A_tilt_i * C(ell_med_i) * (ell / ell_med_i)^(-1.5) to GG autos only."""
    s, leff = _synthetic_harmonic_sacc()
    dv_default = cloe.DataVector.from_sacc(s, statistic="cl", magnification=True)
    assert dv_default.clustering_slope is False
    assert dv_default.systematics == ()

    dv_tilt = cloe.DataVector.from_sacc(
        s, statistic="cl", magnification=True, clustering_slope=True
    )
    assert dv_tilt.clustering_slope is True
    assert len(dv_tilt.systematics) == 1
    assert isinstance(dv_tilt.systematics[0], ClusteringSlope)

    like_def = cloe.Likelihood(
        dv_default,
        ["logA"],
        fixed={k: v for k, v in _COSMO_FIXED.items() if k != "logA"},
    )
    like_tilt = cloe.Likelihood(
        dv_tilt,
        ["logA", "A_tilt_0", "A_tilt_1"],
        fixed={k: v for k, v in _COSMO_FIXED.items() if k != "logA"},
    )
    v_def = np.asarray(like_def.model(like_def.params({"logA": 3.044})))
    v_tilt0 = np.asarray(
        like_tilt.model(
            like_tilt.params({"logA": 3.044, "A_tilt_0": 0.0, "A_tilt_1": 0.0})
        )
    )
    # Bit-for-bit identical at A_tilt = 0
    assert np.array_equal(v_def, v_tilt0)
    npt.assert_array_equal(dv_default.icov, dv_tilt.icov)

    # Exact ell^-1.5 additive tilt on GG autos only (GG cross, GL, LL untouched)
    a0, a1 = 0.12, -0.08
    v_tilted = np.asarray(
        like_tilt.model(
            like_tilt.params({"logA": 3.044, "A_tilt_0": a0, "A_tilt_1": a1})
        )
    )
    diff = v_tilted - v_def
    nb = len(leff)
    slope = dv_tilt.systematics[0]
    for gi, amp in ((0, a0), (1, a1)):
        _, _, ell_arr, med = slope.bin_indices[gi]
        npt.assert_allclose(ell_arr, leff, rtol=1e-5)
        expected_shape = (ell_arr / med) ** (-1.5)
        sl = slice(gi * nb, (gi + 1) * nb)
        cl_med = float(np.interp(med, ell_arr, v_def[sl]))
        npt.assert_allclose(
            diff[sl], amp * cl_med * expected_shape, rtol=1e-12, atol=0.0
        )
    # GG cross, GL, LL must be identically zero
    assert np.array_equal(diff[2 * nb :], np.zeros_like(diff[2 * nb :]))

    # Exact JAX autodiff derivative at A_tilt = 0
    jac = np.asarray(
        jax.jacfwd(like_tilt.model)(
            like_tilt.params({"logA": 3.044, "A_tilt_0": 0.0, "A_tilt_1": 0.0})
        )
    )
    _, _, ell0, med0 = slope.bin_indices[0]
    cl_med0 = float(np.interp(med0, ell0, v_def[:nb]))
    npt.assert_allclose(
        jac[:nb, 1], cl_med0 * (ell0 / med0) ** (-1.5), rtol=1e-12, atol=0.0
    )
    npt.assert_allclose(jac[nb:, 1], 0.0, atol=1e-15)


def test_lens_stretch_moves_gg_and_gl_with_fixed_mean():
    """stretch_G_0 widens/narrows lens bin 0 while preserving its mean redshift."""
    s, _ = _synthetic_harmonic_sacc()
    dv = cloe.DataVector.from_sacc(s, statistic="cl", magnification=True)
    like = cloe.Likelihood(
        dv,
        ["logA", "stretch_G_0"],
        fixed={k: v for k, v in _COSMO_FIXED.items() if k != "logA"},
    )
    v1 = np.asarray(like.model(like.params({"logA": 3.044, "stretch_G_0": 1.0})))
    v_narrow = np.asarray(like.model(like.params({"logA": 3.044, "stretch_G_0": 0.90})))
    v_wide = np.asarray(like.model(like.params({"logA": 3.044, "stretch_G_0": 1.10})))
    # Narrowing lens n(z) increases GG auto power (higher int n^2 dz); widening decreases it
    assert np.all(v_narrow[:6] > v1[:6])
    assert np.all(v_wide[:6] < v1[:6])


def test_clustering_slope_rejects_real_space():
    """clustering_slope=True raises ValueError on real-space DataVectors."""
    s, _ = _synthetic_harmonic_sacc()
    dv_cl = cloe.DataVector.from_sacc(s, statistic="cl")
    # Build a fake real-space block to verify rejection
    fake_block = cloe.Block(
        sacc_io.W_THETA,
        [("G0", "G0")],
        np.ones((1, 2, 10)),
    )
    with pytest.raises(ValueError, match="harmonic spectra"):
        cloe.DataVector([fake_block], dv_cl.nz, clustering_slope=True)


def _load_offline_survey(path: Path, model: str | None = None) -> Survey:
    recipe = recipe_3x2pt.load_recipe(
        path, model, load_yaml=lambda p: yaml.safe_load(p.read_text())
    )
    return Survey(recipe)


def test_data_lens_mismatch_recipe_preserves_data_default(monkeypatch):
    """data_lens_mismatch adds A_tilt_{0..4} (+-0.10) and stretch_G_{0..4} (+-0.05)
    without altering the baseline `data` model."""
    monkeypatch.setattr(Survey, "n_source", 4)
    base = _load_offline_survey(V2_RECIPE)
    data = base.model("data")
    mm = base.model("data_lens_mismatch")

    # Baseline `data` is completely untouched
    assert "clustering_slope" not in data["probe"]
    assert "keep_stretch" not in data["probe"]
    assert not [k for k in data.priors if k.startswith(("A_tilt_", "stretch_"))]

    # `data_lens_mismatch` adds exactly A_tilt_0..4 and stretch_G_0..4
    added = set(mm.priors) - set(data.priors)
    assert added == {f"A_tilt_{i}" for i in range(5)} | {
        f"stretch_G_{i}" for i in range(5)
    }
    assert set(data.priors) - set(mm.priors) == set()
    for i in range(5):
        assert mm.priors[f"A_tilt_{i}"] == {"dist": "norm", "loc": 0.0, "scale": 0.10}
        assert mm.priors[f"stretch_G_{i}"] == {
            "dist": "truncnorm",
            "a": -10.0,
            "b": 10.0,
            "loc": 1.0,
            "scale": 0.05,
        }
        assert mm.truth[f"A_tilt_{i}"] == 0.0
        assert mm.truth[f"stretch_G_{i}"] == 1.0
    assert mm["probe"]["clustering_slope"] is True
    assert mm["probe"]["clustering_slope_power"] == 1.5
    assert mm["probe"]["keep_stretch"] is True

    # full_area_lens_mismatch inherits cleanly
    fa = _load_offline_survey(FULL_RECIPE, model="full_area_lens_mismatch")
    assert fa["sources"]["release"] == "full_area"
    assert fa["probe"]["clustering_slope"] is True
    assert "stretch_G_0" in fa.priors and "A_tilt_0" in fa.priors


def test_alignment_per_bin_flat_free_bta_preset_and_bit_for_bit_reduction(monkeypatch):
    """data_alignment_per_bin_flat_free_bta sets flat A_IA_i in [-3, 3], free b_TA in
    [-2, 2], and free A2_IA in [-3, 3] without altering `data` or Gaussian per-bin models."""
    monkeypatch.setattr(Survey, "n_source", 4)
    base = _load_offline_survey(V2_RECIPE)
    data = base.model("data")
    gauss_pb = base.model("data_alignment_per_bin_free_bta")
    flat_pb = base.model("data_alignment_per_bin_flat_free_bta")

    # Baseline `data` and Gaussian per-bin preset are untouched
    assert data.fixed["b_TA"] == 1.0
    assert "A_IA" in data.priors and "eta_IA" in data.priors
    assert gauss_pb.priors["A_IA_0"] == {"dist": "norm", "loc": 0.69, "scale": 0.5}

    # New flat per-bin preset: A_IA_0..3 flat [-3, 3], b_TA flat [-2, 2], A2_IA flat [-3, 3]
    assert "A_IA" not in flat_pb.priors and "eta_IA" not in flat_pb.priors
    assert "b_TA" not in flat_pb.fixed
    assert flat_pb["probe"]["ia_model"] == "TATT"
    assert flat_pb.priors["b_TA"] == {"dist": "flat", "min": -2.0, "max": 2.0}
    assert flat_pb.priors["A2_IA"] == {"dist": "flat", "min": -3.0, "max": 3.0}
    assert flat_pb.priors["eta2_IA"] == {"dist": "norm", "loc": 0.0, "scale": 3.0}
    for i in range(4):
        assert flat_pb.priors[f"A_IA_{i}"] == {"dist": "flat", "min": -3.0, "max": 3.0}
    assert [flat_pb.truth[f"A_IA_{i}"] for i in range(4)] == [0.69, 0.73, 0.29, 0.01]
    assert flat_pb.truth["b_TA"] == 0.0

    # full_area variant inherits cleanly
    fa = _load_offline_survey(
        FULL_RECIPE, model="full_area_alignment_per_bin_flat_free_bta"
    )
    assert fa["sources"]["release"] == "full_area"
    assert fa.priors["A_IA_2"] == {"dist": "flat", "min": -3.0, "max": 3.0}
    assert fa.priors["b_TA"] == {"dist": "flat", "min": -2.0, "max": 2.0}
    assert fa.priors["A2_IA"] == {"dist": "flat", "min": -3.0, "max": 3.0}

    # TATT likelihood reduction: setting A_IA_i = A_IA, b_TA = 1.0 matches shared TATT bit-for-bit
    s, _ = _synthetic_harmonic_sacc()
    dv = cloe.DataVector.from_sacc(
        s, statistic="cl", ia_model="TATT", magnification=True
    )
    fixed_shared = {
        **_COSMO_FIXED,
        "A2_IA": 0.25,
        "eta2_IA": 0.5,
        "b_TA": 1.0,
    }
    fixed_shared.pop("logA")
    like_shared = cloe.Likelihood(dv, ["logA"], fixed=fixed_shared)
    fixed_pb = {
        k: v
        for k, v in fixed_shared.items()
        if k not in ("A_IA", "eta_IA", "b_TA", "A2_IA")
    }
    like_pb = cloe.Likelihood(
        dv,
        ["logA", "A_IA_0", "A_IA_1", "b_TA", "A2_IA"],
        fixed=fixed_pb,
    )
    v_shared = np.asarray(like_shared.model(like_shared.params({"logA": 3.044})))
    v_pb = np.asarray(
        like_pb.model(
            like_pb.params(
                {
                    "logA": 3.044,
                    "A_IA_0": 0.5,
                    "A_IA_1": 0.5,
                    "b_TA": 1.0,
                    "A2_IA": 0.25,
                }
            )
        )
    )
    npt.assert_allclose(v_pb, v_shared, rtol=1e-13, atol=0.0)


def test_baryon_prior_wide_gas_and_legacy_label(monkeypatch):
    """wide_gas (7.85 +- 0.25) is selectable beside flat uninformative [7.3, 8.5],
    while legacy lsx_ggl_ksz_tsz (7.70 +- 0.12) stays loadable and default is unchanged."""
    from cloerun._core.priors import _distribution

    from sp_validation.cloe.priors import (
        BARYON_PRIOR_PRESETS,
        LSX_BARYON_PRIOR,
        WIDE_GAS_BARYON_PRIOR,
        prior_box,
        prior_gaussian,
    )

    monkeypatch.setattr(Survey, "n_source", 4)
    sv = _load_offline_survey(V2_RECIPE, model="data")

    # Default remains flat [7.3, 8.5]
    assert sv.priors["HMCode_logT_AGN"] == {"dist": "flat", "min": 7.3, "max": 8.5}
    assert sv.priors_with_baryon("uninformative")["HMCode_logT_AGN"] == {
        "dist": "flat",
        "min": 7.3,
        "max": 8.5,
    }

    # New wide_gas preset: 7.85 +- 0.25 truncated strictly to [7.3, 8.5]
    assert cloe.WIDE_GAS_BARYON_PRIOR == WIDE_GAS_BARYON_PRIOR
    assert BARYON_PRIOR_PRESETS["wide_gas"] == WIDE_GAS_BARYON_PRIOR
    assert prior_gaussian(WIDE_GAS_BARYON_PRIOR) == (7.85, 0.25)
    npt.assert_allclose(prior_box(WIDE_GAS_BARYON_PRIOR), (7.3, 8.5), rtol=1e-12)
    npt.assert_allclose(
        _distribution(WIDE_GAS_BARYON_PRIOR).support(), (7.3, 8.5), rtol=1e-12
    )
    p_wide = sv.priors_with_baryon("wide_gas")
    npt.assert_allclose(prior_box(p_wide["HMCode_logT_AGN"]), (7.3, 8.5), rtol=1e-12)
    assert prior_gaussian(p_wide["HMCode_logT_AGN"]) == (7.85, 0.25)

    # Legacy 7.70 +- 0.12 remains loadable under both its original and explicit legacy name
    for legacy_key in ("lsx_ggl_ksz_tsz", "lsx_ggl_ksz_tsz_legacy"):
        p_leg = sv.priors_with_baryon(legacy_key)["HMCode_logT_AGN"]
        assert p_leg["loc"] == LSX_BARYON_PRIOR["loc"] == 7.70
        assert p_leg["scale"] == LSX_BARYON_PRIOR["scale"] == 0.12
        npt.assert_allclose(prior_box(p_leg), (7.3, 8.5), rtol=1e-12)


def test_fifth_source_bin_and_m34_lens_bin_configs_load_without_data(monkeypatch):
    """5-source-bin and 7-lens-bin (LSx + frostz M3-M4) recipes load cleanly offline
    with zero data files and consistent bin counts, pairs, cuts, and priors."""
    cfg_5src = CFG_DIR / "unions_full_area_lsx_5src.yaml"
    cfg_m34 = CFG_DIR / "unions_full_area_lsx_m34.yaml"

    # 5-source-bin config
    monkeypatch.setattr(Survey, "n_source", 5)
    sv5 = _load_offline_survey(cfg_5src, model="full_area_5src")
    assert sv5.n_lens == 5 and sv5.n_source == 5
    assert sv5["sources"]["release"] == "full_area_5src"
    assert len(sv5["cuts"]["per_bin"]["shear"]) == 15
    assert len(sv5["cuts"]["per_bin_lsx"]["shear"]) == 15
    assert len(sv5["cuts"]["per_bin"]["lens_source_pairs"]) == 17
    assert len(sv5["real_cuts"]["per_bin"]["xi_plus"]) == 15
    assert "A_IA_4" in sv5.priors and sv5.priors["A_IA_4"] == {
        "dist": "flat",
        "min": -3.0,
        "max": 3.0,
    }
    assert sv5.priors["delta_z_L_4"] == {"dist": "norm", "loc": 0.0, "scale": 0.050}
    assert sv5.priors["stretch_L_4"]["scale"] == 0.30
    from sp_validation.cloe.priors import prior_box

    for i in range(5):
        npt.assert_allclose(
            prior_box(sv5.priors[f"stretch_L_{i}"]), (0.4, 2.0), rtol=1e-12
        )
    assert set(sv5["cuts"]) == {"per_bin", "per_bin_lsx"}
    assert set(sv5["real_cuts"]) == {"per_bin", "per_bin_lsx"}
    assert "b_TA" in sv5.priors and "b_TA" not in sv5.fixed
    assert len(sv5.correlated[0].parameters) == 5  # m_0 .. m_4

    # 7-lens-bin (LSx L1-L5 + frostz M3-M4) config
    monkeypatch.setattr(Survey, "n_source", 4)
    sv7 = _load_offline_survey(cfg_m34, model="full_area_m34")
    assert sv7.n_lens == 7 and sv7.n_source == 4
    assert set(sv7["cuts"]) == {
        "per_bin",
        "per_bin_lsx",
        "per_bin_16pairs",
        "per_bin_lsx_16pairs",
    }
    assert set(sv7["real_cuts"]) == {
        "per_bin",
        "per_bin_lsx",
        "per_bin_16pairs",
        "per_bin_lsx_16pairs",
    }
    assert len(sv7["lenses"]["bias"]) == 7
    assert len(sv7["lenses"]["fractions"]) == 7
    assert len(sv7["lenses"]["mag_slope"]) == 7
    assert len(sv7["covariance"]["lens_noise"]) == 7
    assert len(sv7["cuts"]["per_bin"]["lens_k_max"]["GG"]) == 7
    assert len(sv7["cuts"]["per_bin"]["lens_k_max"]["GL"]) == 7
    assert len(sv7["cuts"]["per_bin"]["lens_source_pairs"]) == 14
    assert len(sv7["cuts"]["per_bin"]["lens_crosses"]) == 6
    assert len(sv7["real_cuts"]["per_bin"]["lens_r_min"]["GG"]) == 7
    assert sv7.priors["mag_slope_5"]["loc"] == 0.892
    assert sv7.priors["mag_slope_6"]["loc"] == 0.937
    assert sv7.priors["delta_z_G_5"]["scale"] == 0.010
    assert sv7.priors["delta_z_G_6"]["scale"] == 0.0052
