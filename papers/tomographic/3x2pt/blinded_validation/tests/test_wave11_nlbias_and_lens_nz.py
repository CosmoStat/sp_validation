"""Unit tests for River 4 Wave 11: 1-loop nonlinear/tidal bias, 2x2pt scale cuts, and lens n(z) stretch."""

from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

BV_DIR = Path(__file__).resolve().parents[1]
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from wave11_nlbias_lens_nz_model import (  # noqa: E402
    LENS_STRETCH_SIGMA_5BIN,
    _shift_stretch_nz_jax,
    build_w11_2d_exact_and_table_predictors,
    build_w11_2d_param_spec,
    build_w11_scale_masks_2d,
    ensure_narcissus_compat,
    pin_uncoupled_nuisances_w11,
)

ensure_narcissus_compat()

from exact_nonlinear_sampler import (  # noqa: E402
    _shift_nz_jax,
    build_jit_2d_exact_and_table_predictors,
    build_multitracer_param_spec,
)
from theory_3x2pt import ThreeByTwoEngine, load_analysis_config  # noqa: E402
from wave10_systematics_templates import assemble_keep_2d, build_probe_split_masks_2d  # noqa: E402
from wave11_nlbias_and_lens_nz_closure import extract_nuisance_calibration  # noqa: E402


@pytest.fixture(scope="module")
def cfg_and_engines():
    cfg = load_analysis_config()
    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr.lens_meta["stretch_sigma"] = list(LENS_STRETCH_SIGMA_5BIN)
    return cfg, eng_lsx, eng_fr


def test_w10_phenom_matches_exact_nonlinear_sampler(cfg_and_engines):
    """`w10_phenom` mode must reproduce Wave 10's exact_nonlinear_sampler predictor to <1e-13."""
    cfg, eng_lsx, eng_fr = cfg_and_engines
    ml, mf = build_w11_scale_masks_2d(eng_lsx, eng_fr, cfg, r_min_gg_mpch=8.0, r_min_gk_mpch=6.0)
    keep_2d = assemble_keep_2d(ml, mf)

    p10, m10, _, _, _ = build_multitracer_param_spec(eng_lsx, eng_fr, cfg, use_eft=True)
    p11, m11, _, _, _ = build_w11_2d_param_spec(eng_lsx, eng_fr, cfg, bias_mode="w10_phenom", lens_nz_mode="dz_only")
    assert p10 == p11

    pred10, _ = build_jit_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, p10, cfg)
    pred11, _ = build_w11_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, p11, cfg, bias_mode="w10_phenom")

    th = np.array([m11[p] for p in p11], dtype=np.float64)
    th[p11.index("b2_fr_0")] = 0.65
    th[p11.index("b2_fr_2")] = -0.40
    y10 = np.asarray(pred10(jnp.asarray(th)), dtype=np.float64)
    y11 = np.asarray(pred11(jnp.asarray(th)), dtype=np.float64)
    rel = float(np.max(np.abs(y11 - y10)) / max(float(np.max(np.abs(y10))), 1e-30))
    assert rel < 1e-13, f"w10_phenom mismatch: {rel}"


def test_fastpt_1loop_limits_and_coevolution(cfg_and_engines):
    """Exact FAST-PT 1-loop models must reduce cleanly to linear at b1=1, b2=0 and satisfy co-evolution nesting."""
    cfg, eng_lsx, eng_fr = cfg_and_engines
    ml, mf = build_w11_scale_masks_2d(eng_lsx, eng_fr, cfg, r_min_gg_mpch=8.0, r_min_gk_mpch=6.0)
    keep_2d = assemble_keep_2d(ml, mf)

    p_lin, m_lin, _, _, _ = build_w11_2d_param_spec(eng_lsx, eng_fr, cfg, bias_mode="linear_b1_only")
    p_coev, m_coev, _, _, _ = build_w11_2d_param_spec(eng_lsx, eng_fr, cfg, bias_mode="nl_b1_b2_coev")
    p_bs2, m_bs2, _, _, _ = build_w11_2d_param_spec(eng_lsx, eng_fr, cfg, bias_mode="nl_b1_b2_free_bs2")
    p_bk2, m_bk2, _, _, _ = build_w11_2d_param_spec(eng_lsx, eng_fr, cfg, bias_mode="nl_b1_b2_bk2")

    f_lin, _ = build_w11_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, p_lin, cfg, bias_mode="linear_b1_only")
    f_coev, _ = build_w11_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, p_coev, cfg, bias_mode="nl_b1_b2_coev")
    f_bs2, _ = build_w11_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, p_bs2, cfg, bias_mode="nl_b1_b2_free_bs2")
    f_bk2, _ = build_w11_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, p_bk2, cfg, bias_mode="nl_b1_b2_bk2")

    # 1) Unbiased limit: b1 = 1, b2 = 0 -> bs2_coev = 0, b3nl_coev = 0 -> exact match to linear
    th_lin = np.array([m_lin[p] for p in p_lin], dtype=np.float64)
    th_coev = np.array([m_coev[p] for p in p_coev], dtype=np.float64)
    for p in p_lin:
        if p.startswith("b1_"):
            th_lin[p_lin.index(p)] = 1.0
            th_coev[p_coev.index(p)] = 1.0
    y_lin_u = np.asarray(f_lin(jnp.asarray(th_lin)))
    y_coev_u = np.asarray(f_coev(jnp.asarray(th_coev)))
    rel_u = float(np.max(np.abs(y_coev_u - y_lin_u)) / max(float(np.max(np.abs(y_lin_u))), 1e-30))
    assert rel_u < 1e-12, f"Unbiased 1-loop != linear: {rel_u}"

    # 2) Co-evolution nesting at general b1, b2: dbs2 = 0 and bk2 = 0 match coev identically
    th_coev_g = np.array([m_coev[p] for p in p_coev], dtype=np.float64)
    th_bs2_g = np.array([m_bs2[p] for p in p_bs2], dtype=np.float64)
    th_bk2_g = np.array([m_bk2[p] for p in p_bk2], dtype=np.float64)
    for k in range(5):
        th_coev_g[p_coev.index(f"b2_fr_{k}")] = 0.5 - 0.1 * k
        th_bs2_g[p_bs2.index(f"b2_fr_{k}")] = 0.5 - 0.1 * k
        th_bk2_g[p_bk2.index(f"b2_fr_{k}")] = 0.5 - 0.1 * k

    y_coev = np.asarray(f_coev(jnp.asarray(th_coev_g)))
    y_bs2_0 = np.asarray(f_bs2(jnp.asarray(th_bs2_g)))
    y_bk2_0 = np.asarray(f_bk2(jnp.asarray(th_bk2_g)))
    assert float(np.max(np.abs(y_bs2_0 - y_coev)) / np.max(np.abs(y_coev))) < 1e-13
    assert float(np.max(np.abs(y_bk2_0 - y_coev)) / np.max(np.abs(y_coev))) < 1e-13

    # 3) Non-zero dbs2 and bk2 produce finite, non-zero changes
    th_bs2_g[p_bs2.index("dbs2_fr_2")] = 0.8
    th_bk2_g[p_bk2.index("bk2_fr_2")] = -2.0
    y_bs2_nz = np.asarray(f_bs2(jnp.asarray(th_bs2_g)))
    y_bk2_nz = np.asarray(f_bk2(jnp.asarray(th_bk2_g)))
    assert np.all(np.isfinite(y_bs2_nz)) and np.all(np.isfinite(y_bk2_nz))
    assert float(np.linalg.norm(y_bs2_nz - y_coev)) > 1e-8
    assert float(np.linalg.norm(y_bk2_nz - y_coev)) > 1e-8


def test_chebyshev_table_matches_exact_fastpt(cfg_and_engines):
    """Chebyshev 3D table predictor for FAST-PT 1-loop must match exact predictor to <1e-4."""
    cfg, eng_lsx, eng_fr = cfg_and_engines
    ml, mf = build_w11_scale_masks_2d(eng_lsx, eng_fr, cfg, r_min_gg_mpch=8.0, r_min_gk_mpch=6.0)
    keep_2d = assemble_keep_2d(ml, mf)
    pnames, pmean, _, _, _ = build_w11_2d_param_spec(eng_lsx, eng_fr, cfg, bias_mode="nl_b1_b2_coev", lens_nz_mode="dz_stretch")
    exact_fn, make_tab = build_w11_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, pnames, cfg, bias_mode="nl_b1_b2_coev")
    tab_fn = make_tab(np.linspace(0.24, 0.38, 6), np.linspace(0.74, 0.90, 6))

    th = np.array([pmean[p] for p in pnames], dtype=np.float64)
    th[0] = 0.295
    th[1] = 0.805
    th[pnames.index("log10_T_AGN")] = 7.95
    th[pnames.index("b2_fr_1")] = 0.7
    th[pnames.index("sz_fr_1")] = 1.12
    y_ex = np.asarray(exact_fn(jnp.asarray(th)))
    y_tb = np.asarray(tab_fn(jnp.asarray(th)))
    rel = float(np.max(np.abs(y_tb - y_ex)) / max(float(np.max(np.abs(y_ex))), 1e-30))
    assert rel < 1e-4, f"Chebyshev table vs exact FAST-PT relative error too large: {rel}"


def test_scale_cut_ladder_monotonicity(cfg_and_engines):
    """2x2pt scale cuts (8,6) > (10,8) > (12,8) must strictly reduce lens bandpowers while keeping CS fixed."""
    cfg, eng_lsx, eng_fr = cfg_and_engines
    ml8, mf8 = build_w11_scale_masks_2d(eng_lsx, eng_fr, cfg, r_min_gg_mpch=8.0, r_min_gk_mpch=6.0)
    ml10, mf10 = build_w11_scale_masks_2d(eng_lsx, eng_fr, cfg, r_min_gg_mpch=10.0, r_min_gk_mpch=8.0)
    ml12, mf12 = build_w11_scale_masks_2d(eng_lsx, eng_fr, cfg, r_min_gg_mpch=12.0, r_min_gk_mpch=8.0)

    # CS invariant
    assert np.array_equal(ml8["xi_p"], ml10["xi_p"]) and np.array_equal(ml10["xi_p"], ml12["xi_p"])
    assert np.array_equal(ml8["xi_m"], ml10["xi_m"]) and np.array_equal(ml10["xi_m"], ml12["xi_m"])
    # Lens clustering w(theta) strictly decreasing: 8 > 10 > 12
    assert int(np.sum(mf8["w"])) > int(np.sum(mf10["w"])) > int(np.sum(mf12["w"]))
    # GGL gamma_t strictly decreasing from 6 -> 8, invariant from (10,8) -> (12,8)
    assert int(np.sum(mf8["gt"])) > int(np.sum(mf10["gt"]))
    assert int(np.sum(mf10["gt"])) == int(np.sum(mf12["gt"]))


def test_lens_nz_shift_stretch_moments_and_pinning(cfg_and_engines):
    """Shift+stretch must match shift at sz=1, scale width by sz, preserve norm, and pin when uncoupled."""
    cfg, eng_lsx, eng_fr = cfg_and_engines
    z_in = jnp.asarray(eng_fr.z_l, dtype=jnp.float64)
    nz_in = jnp.asarray(eng_fr.nz_l, dtype=jnp.float64)
    z_out = jnp.asarray(eng_fr.z_grid, dtype=jnp.float64)
    z_means = jnp.asarray(eng_fr.lens_meta["z_means"], dtype=jnp.float64)
    n_l = int(nz_in.shape[1])

    dz = jnp.linspace(-0.02, 0.02, n_l)
    sz_one = jnp.ones(n_l)
    nz_s = np.asarray(_shift_nz_jax(z_in, nz_in, dz, z_out))
    nz_ss = np.asarray(_shift_stretch_nz_jax(z_in, nz_in, dz, sz_one, z_means, z_out))
    assert np.max(np.abs(nz_ss - nz_s)) < 1e-12

    # Stretching by 1.25 widens std by ~1.25 while keeping unit integral and non-negativity
    sz_wide = jnp.full(n_l, 1.25)
    nz_w = np.asarray(_shift_stretch_nz_jax(z_in, nz_in, jnp.zeros(n_l), sz_wide, z_means, z_out))
    nz_0 = np.asarray(_shift_stretch_nz_jax(z_in, nz_in, jnp.zeros(n_l), sz_one, z_means, z_out))
    z_np = np.asarray(z_out)
    assert np.all(nz_w >= 0.0)
    for k in range(n_l):
        norm = float(np.trapezoid(nz_w[:, k], z_np))
        assert abs(norm - 1.0) < 1e-10
        m0 = float(np.trapezoid(z_np * nz_0[:, k], z_np))
        mw = float(np.trapezoid(z_np * nz_w[:, k], z_np))
        s0 = float(np.sqrt(np.trapezoid(((z_np - m0) ** 2) * nz_0[:, k], z_np)))
        sw = float(np.sqrt(np.trapezoid(((z_np - mw) ** 2) * nz_w[:, k], z_np)))
        assert sw > 1.15 * s0, f"Bin {k} did not widen under sz=1.25: {sw} vs {s0}"

    # Pinning in CS-only must pin sz_fr_*, dbs2_fr_*, bk2_fr_*
    ml, mf = build_w11_scale_masks_2d(eng_lsx, eng_fr, cfg)
    ml_cs, mf_cs = build_probe_split_masks_2d(ml, mf, "cs")
    pnames, pmean, psig, lo, hi = build_w11_2d_param_spec(
        eng_lsx, eng_fr, cfg, bias_mode="nl_b1_b2_free_bs2", lens_nz_mode="dz_stretch"
    )
    _, psig_p, _, _, pinned = pin_uncoupled_nuisances_w11(pnames, pmean, psig, lo, hi, ml_cs, mf_cs)
    assert "sz_fr_0" in pinned and "dbs2_fr_0" in pinned
    assert psig_p["sz_fr_0"] == pytest.approx(1e-3)


def test_extract_nuisance_calibration_never_exposes_cosmology():
    """Hard blinding check: nuisance calibration helper must strictly exclude cosmology parameters."""
    pnames = ["omega_m", "S_8", "sigma_8", "dz_fr_0", "sz_fr_0"]
    rng = np.random.default_rng(42)
    samples = rng.normal(size=(200, 5))
    pmean = {p: 0.0 for p in pnames}
    psig = {p: 1.0 for p in pnames}
    cal = extract_nuisance_calibration(
        samples, pnames, pmean, psig, prefixes=("omega_m", "S_8", "sigma_8", "dz_fr_", "sz_fr_")
    )
    assert "omega_m" not in cal and "S_8" not in cal and "sigma_8" not in cal
    assert "dz_fr_0" in cal and "sz_fr_0" in cal
