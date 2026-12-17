"""Unit tests for River 4 Wave 10 pre-unblinding probe splits, 9-bin LOO, and systematics templates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

BV_DIR = Path(__file__).resolve().parents[1]
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from exact_nonlinear_sampler import (  # noqa: E402
    build_jit_2d_exact_and_table_predictors,
    build_multitracer_param_spec,
)
from theory_3x2pt import ThreeByTwoEngine, load_analysis_config  # noqa: E402
from wave10_systematics_templates import (  # noqa: E402
    DEFAULT_BURST12_PATH,
    DEFAULT_R1W10_PATH,
    assemble_keep_2d,
    build_base_masks_2d,
    build_chromatic_psf_template_2d,
    build_loo_masks_2d,
    build_probe_split_masks_2d,
    build_psf_leakage_template_2d,
    pin_uncoupled_nuisances_2d,
)


@pytest.fixture(scope="module")
def cfg_and_engines():
    cfg = load_analysis_config()
    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    return cfg, eng_lsx, eng_fr


def test_tatt_exact_nl_predictor_matches_engine(cfg_and_engines):
    """TATT in `exact_nonlinear_sampler` must match `ThreeByTwoEngine.predict_real_space` to <1e-12."""
    cfg, eng_lsx, eng_fr = cfg_and_engines
    ml, mf = build_base_masks_2d(eng_lsx, eng_fr, cfg)
    keep_2d = assemble_keep_2d(ml, mf)
    pnames, pmean, _, _, _ = build_multitracer_param_spec(eng_lsx, eng_fr, cfg, use_eft=True, use_tatt=True)
    assert "A2_TATT" in pnames and "b_TA" in pnames

    pred_exact, _ = build_jit_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, pnames, cfg)
    th = np.array([pmean[p] for p in pnames], dtype=np.float64)
    th[pnames.index("A_IA")] = 0.75
    th[pnames.index("A2_TATT")] = -1.25
    th[pnames.index("b_TA")] = 1.40

    y_jit = np.asarray(pred_exact(jnp.asarray(th)), dtype=np.float64)

    n_l1 = int(eng_lsx.nz_l.shape[1])
    n_l2 = int(eng_fr.nz_l.shape[1])
    d_lsx = eng_lsx.predict_real_space(
        omega_m=th[0], S_8=th[1], A_IA=0.75, log10_T_AGN=th[pnames.index("log10_T_AGN")],
        b1=jnp.array([th[pnames.index(f"b1_lsx_{k}")] for k in range(n_l1)]),
        b2=jnp.array([th[pnames.index(f"b2_lsx_{k}")] for k in range(n_l1)]),
        m_s=jnp.array([th[pnames.index(f"m_{i}")] for i in range(4)]),
        dz_s=jnp.array([th[pnames.index(f"dz_s_{i}")] for i in range(4)]),
        dz_l=jnp.array([th[pnames.index(f"dz_lsx_{k}")] for k in range(n_l1)]),
        A2_TATT=-1.25, b_TA=1.40,
    )
    d_fr = eng_fr.predict_real_space(
        omega_m=th[0], S_8=th[1], A_IA=0.75, log10_T_AGN=th[pnames.index("log10_T_AGN")],
        b1=jnp.array([th[pnames.index(f"b1_fr_{k}")] for k in range(n_l2)]),
        b2=jnp.array([th[pnames.index(f"b2_fr_{k}")] for k in range(n_l2)]),
        m_s=jnp.array([th[pnames.index(f"m_{i}")] for i in range(4)]),
        dz_s=jnp.array([th[pnames.index(f"dz_s_{i}")] for i in range(4)]),
        dz_l=jnp.array([th[pnames.index(f"dz_fr_{k}")] for k in range(n_l2)]),
        A2_TATT=-1.25, b_TA=1.40,
    )
    y_ref = np.concatenate([
        np.asarray(d_lsx["xi_p"]).reshape(-1),
        np.asarray(d_lsx["xi_m"]).reshape(-1),
        np.asarray(d_lsx["gt"]).reshape(-1),
        np.asarray(d_lsx["w"]).reshape(-1),
        np.asarray(d_fr["gt"]).reshape(-1),
        np.asarray(d_fr["w"]).reshape(-1),
    ])[keep_2d]

    max_rel = float(np.max(np.abs(y_jit - y_ref)) / max(float(np.max(np.abs(y_ref))), 1e-30))
    assert max_rel < 1e-11, f"TATT JIT vs Engine relative diff too large: {max_rel}"


def test_probe_split_and_loo_masks_and_pinning(cfg_and_engines):
    """Probe splits partition 3x2pt exactly; 9-bin LOO drops strictly positive counts; pinning isolates uncoupled."""
    cfg, eng_lsx, eng_fr = cfg_and_engines
    ml, mf = build_base_masks_2d(eng_lsx, eng_fr, cfg)
    k_3x2 = assemble_keep_2d(ml, mf)

    k_xip = assemble_keep_2d(*build_probe_split_masks_2d(ml, mf, "xi_p"))
    k_xim = assemble_keep_2d(*build_probe_split_masks_2d(ml, mf, "xi_m"))
    k_cs = assemble_keep_2d(*build_probe_split_masks_2d(ml, mf, "cs"))
    k_2x2 = assemble_keep_2d(*build_probe_split_masks_2d(ml, mf, "2x2pt"))

    assert not np.any(k_xip & k_xim)
    assert np.array_equal(k_xip | k_xim, k_cs)
    assert not np.any(k_cs & k_2x2)
    assert np.array_equal(k_cs | k_2x2, k_3x2)

    # 2x wider CS cuts strictly reduce CS data points while keeping 2x2pt invariant
    ml_2x, mf_2x = build_base_masks_2d(eng_lsx, eng_fr, cfg, cs_scale_factor=2.0)
    k_2x = assemble_keep_2d(ml_2x, mf_2x)
    assert int(np.sum(k_2x)) < int(np.sum(k_3x2))
    assert np.array_equal(mf_2x["w"], mf["w"])

    # 9-bin LOO
    for b in ("L1", "L2", "L3", "L4", "L5", "S1", "S2", "S3", "S4"):
        ml_l, mf_l = build_loo_masks_2d(ml, mf, b)
        k_l = assemble_keep_2d(ml_l, mf_l)
        assert int(np.sum(k_l)) < int(np.sum(k_3x2))

    # Pinning in CS-only must pin all lens biases and dz_l
    pnames, pmean, psig, lo, hi = build_multitracer_param_spec(eng_lsx, eng_fr, cfg, use_eft=True)
    ml_cs, mf_cs = build_probe_split_masks_2d(ml, mf, "cs")
    _, psig_p, _, _, pinned = pin_uncoupled_nuisances_2d(pnames, pmean, psig, lo, hi, ml_cs, mf_cs)
    assert "b1_fr_0" in pinned and "b1_lsx_0" in pinned
    assert "m_0" not in pinned and "A_IA" not in pinned
    assert psig_p["b1_fr_0"] == pytest.approx(1e-3)


def test_chromatic_and_psf_leakage_templates(cfg_and_engines):
    """Chromatic 2-color correction reduces template L2 norm vs uncorrected; decoupled gs << coupled gs & mcal."""
    cfg, eng_lsx, eng_fr = cfg_and_engines
    if not DEFAULT_BURST12_PATH.exists() or not DEFAULT_R1W10_PATH.exists():
        pytest.skip("Watershed summary JSONs not present on this host")

    ml, mf = build_base_masks_2d(eng_lsx, eng_fr, cfg)
    keep_2d = assemble_keep_2d(ml, mf)

    dy_unc, m_unc = build_chromatic_psf_template_2d(eng_lsx, eng_fr, keep_2d, cfg, variant="uncorrected")
    dy_2c, m_2c = build_chromatic_psf_template_2d(eng_lsx, eng_fr, keep_2d, cfg, variant="2col_tomo_local_ref")
    assert len(dy_unc) == int(np.sum(keep_2d))
    assert np.all(np.isfinite(dy_unc)) and np.all(np.isfinite(dy_2c))
    assert float(np.linalg.norm(dy_2c)) < 0.35 * float(np.linalg.norm(dy_unc))
    assert m_2c["max_abs_dxip_over_xip_S1_S4"]["S3"] < 0.0015

    dy_cgs, _ = build_psf_leakage_template_2d(
        eng_lsx, eng_fr, keep_2d,
        arm_budget_key="static_res_rbf__coupled_round_det",
        arm_summary_key="real_uberseg__static_res_rbf__coupled_round",
        estimator="gs_0.4_smooth",
    )
    dy_dgs, _ = build_psf_leakage_template_2d(
        eng_lsx, eng_fr, keep_2d,
        arm_budget_key="static_res_rbf__decoupled_indep",
        arm_summary_key="real_uberseg__static_res_rbf__decoupled_indep",
        estimator="gs_0.4_smooth",
    )
    dy_mcal, _ = build_psf_leakage_template_2d(
        eng_lsx, eng_fr, keep_2d,
        arm_budget_key="static_res_rbf__decoupled_indep",
        arm_summary_key="real_uberseg__static_res_rbf__decoupled_indep",
        estimator="mcal_0.707",
    )
    assert np.all(np.isfinite(dy_cgs)) and np.all(np.isfinite(dy_dgs)) and np.all(np.isfinite(dy_mcal))
    assert float(np.linalg.norm(dy_dgs)) < 0.35 * float(np.linalg.norm(dy_cgs))
    assert float(np.linalg.norm(dy_dgs)) < 0.25 * float(np.linalg.norm(dy_mcal))
