"""Unit tests for River 4 Wave 12: CS vs 2x2pt Tension Forensics model, X_lens, split_cosmo, and correlated tension."""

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
    build_w11_2d_exact_and_table_predictors,
    build_w11_2d_param_spec,
    build_w11_scale_masks_2d,
    ensure_narcissus_compat,
)

ensure_narcissus_compat()

from theory_3x2pt import ThreeByTwoEngine, load_analysis_config  # noqa: E402
from wave10_systematics_templates import assemble_keep_2d  # noqa: E402
from wave12_tension_forensics_model import (  # noqa: E402
    build_w12_2d_exact_and_table_predictors,
    build_w12_2d_param_spec,
    build_w12_subset_masks_2d,
    compute_correlated_probe_tension,
    pin_uncoupled_nuisances_w12,
)


@pytest.fixture(scope="module")
def cfg_and_engines():
    cfg = load_analysis_config()
    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr.lens_meta["stretch_sigma"] = list(LENS_STRETCH_SIGMA_5BIN)
    return cfg, eng_lsx, eng_fr


def test_xlens_unity_matches_wave11_and_leaves_cs_w_invariant(cfg_and_engines):
    """At X_lens=1, Wave 12 matches Wave 11 identically; X_lens!=1 changes only gamma_t."""
    cfg, eng_lsx, eng_fr = cfg_and_engines
    ml, mf = build_w11_scale_masks_2d(eng_lsx, eng_fr, cfg, r_min_gg_mpch=8.0, r_min_gk_mpch=6.0)
    keep_2d = assemble_keep_2d(ml, mf)

    p11, m11, _, _, _ = build_w11_2d_param_spec(
        eng_lsx, eng_fr, cfg, bias_mode="nl_b1_b2_coev", lens_nz_mode="dz_stretch", marg_alpha_fr_bins=(4,)
    )
    p12g, m12g, _, _, _ = build_w12_2d_param_spec(
        eng_lsx, eng_fr, cfg, bias_mode="nl_b1_b2_coev", lens_nz_mode="dz_stretch", marg_alpha_fr_bins=(4,), xlens_mode="global"
    )
    p12p, m12p, _, _, _ = build_w12_2d_param_spec(
        eng_lsx, eng_fr, cfg, bias_mode="nl_b1_b2_coev", lens_nz_mode="dz_stretch", marg_alpha_fr_bins=(4,), xlens_mode="per_bin"
    )

    f11, _ = build_w11_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, p11, cfg, bias_mode="nl_b1_b2_coev")
    f12g, _ = build_w12_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, p12g, cfg, bias_mode="nl_b1_b2_coev")
    f12p, _ = build_w12_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, p12p, cfg, bias_mode="nl_b1_b2_coev")

    th11 = np.array([m11[p] for p in p11], dtype=np.float64)
    th12g = np.array([m12g[p] for p in p12g], dtype=np.float64)
    th12p = np.array([m12p[p] for p in p12p], dtype=np.float64)

    y11 = np.asarray(f11(jnp.asarray(th11)))
    y12g = np.asarray(f12g(jnp.asarray(th12g)))
    y12p = np.asarray(f12p(jnp.asarray(th12p)))
    assert float(np.max(np.abs(y12g - y11)) / np.max(np.abs(y11))) < 1e-13
    assert float(np.max(np.abs(y12p - y11)) / np.max(np.abs(y11))) < 1e-13

    # Perturb X_lens = 0.80: CS (xi_p, xi_m) and w_fr must be strictly unchanged, gt must change
    th12g_pert = th12g.copy()
    th12g_pert[p12g.index("X_lens")] = 0.80
    y12g_pert = np.asarray(f12g(jnp.asarray(th12g_pert)))

    n_cs = int(np.sum(ml["xi_p"]) + np.sum(ml["xi_m"]))
    n_gt = int(np.sum(ml["gt"]) + np.sum(mf["gt"]))
    n_w = int(np.sum(mf["w"]))
    assert n_cs + n_gt + n_w == len(y11)
    assert float(np.max(np.abs(y12g_pert[:n_cs] - y11[:n_cs]))) < 1e-15
    assert float(np.max(np.abs(y12g_pert[n_cs + n_gt :] - y11[n_cs + n_gt :]))) < 1e-15
    assert float(np.linalg.norm(y12g_pert[n_cs : n_cs + n_gt] - y11[n_cs : n_cs + n_gt])) > 1e-6


def test_split_cosmo_decouples_cs_and_2x2pt(cfg_and_engines):
    """split_cosmo=True matches shared 3x2pt at equality and decouples CS vs 2x2pt when perturbed."""
    cfg, eng_lsx, eng_fr = cfg_and_engines
    ml, mf = build_w11_scale_masks_2d(eng_lsx, eng_fr, cfg, r_min_gg_mpch=8.0, r_min_gk_mpch=6.0)
    keep_2d = assemble_keep_2d(ml, mf)

    p_sh, m_sh, _, _, _ = build_w12_2d_param_spec(eng_lsx, eng_fr, cfg, split_cosmo=False)
    p_sp, m_sp, _, _, _ = build_w12_2d_param_spec(eng_lsx, eng_fr, cfg, split_cosmo=True)
    f_sh, _ = build_w12_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, p_sh, cfg)
    f_sp, make_tab_sp = build_w12_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, p_sp, cfg)

    th_sh = np.array([m_sh[p] for p in p_sh], dtype=np.float64)
    th_sp = np.array([m_sp[p] for p in p_sp], dtype=np.float64)
    y_sh = np.asarray(f_sh(jnp.asarray(th_sh)))
    y_sp = np.asarray(f_sp(jnp.asarray(th_sp)))
    assert float(np.max(np.abs(y_sp - y_sh)) / np.max(np.abs(y_sh))) < 1e-13

    # Perturb S_8_2x2 only -> CS part invariant, 2x2pt part changes
    th_sp2 = th_sp.copy()
    th_sp2[p_sp.index("S_8_2x2")] -= 0.05
    y_sp2 = np.asarray(f_sp(jnp.asarray(th_sp2)))
    n_cs = int(np.sum(ml["xi_p"]) + np.sum(ml["xi_m"]))
    assert float(np.max(np.abs(y_sp2[:n_cs] - y_sp[:n_cs]))) < 1e-15
    assert float(np.linalg.norm(y_sp2[n_cs:] - y_sp[n_cs:])) > 1e-6

    # Chebyshev table predictor agrees with exact predictor on split_cosmo
    tab_sp = make_tab_sp(np.linspace(0.24, 0.38, 17), np.linspace(0.68, 0.86, 17))
    y_tab = np.asarray(tab_sp(jnp.asarray(th_sp2)))
    assert float(np.max(np.abs(y_tab - y_sp2)) / np.max(np.abs(y_sp2))) < 1e-4


def test_tatt_reduces_to_nla_and_subset_masks_pin_cleanly(cfg_and_engines):
    """TATT at A2_TATT=0, b_TA=0 matches NLA identically; subset masks and pinning behave cleanly."""
    cfg, eng_lsx, eng_fr = cfg_and_engines
    ml, mf = build_w11_scale_masks_2d(eng_lsx, eng_fr, cfg, r_min_gg_mpch=8.0, r_min_gk_mpch=6.0)
    keep_2d = assemble_keep_2d(ml, mf)

    p_nla, m_nla, _, _, _ = build_w12_2d_param_spec(eng_lsx, eng_fr, cfg, use_tatt=False)
    p_tatt, m_tatt, _, _, _ = build_w12_2d_param_spec(eng_lsx, eng_fr, cfg, use_tatt=True)
    f_nla, _ = build_w12_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, p_nla, cfg)
    f_tatt, _ = build_w12_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, p_tatt, cfg)

    th_nla = np.array([m_nla[p] for p in p_nla], dtype=np.float64)
    th_tatt = np.array([m_tatt[p] for p in p_tatt], dtype=np.float64)
    th_tatt[p_tatt.index("A2_TATT")] = 0.0
    th_tatt[p_tatt.index("b_TA")] = 0.0
    y_nla = np.asarray(f_nla(jnp.asarray(th_nla)))
    y_tatt = np.asarray(f_tatt(jnp.asarray(th_tatt)))
    assert float(np.max(np.abs(y_tatt - y_nla)) / np.max(np.abs(y_nla))) < 1e-13

    # Subset masks: L1_L3_only + L4_L5_only partition frostz cleanly
    ml_13, mf_13 = build_w12_subset_masks_2d(ml, mf, probe_split="2x2pt", drop_bin="L1_L3_only")
    ml_45, mf_45 = build_w12_subset_masks_2d(ml, mf, probe_split="2x2pt", drop_bin="L4_L5_only")
    assert np.all(mf_13["w"][:3] == mf["w"][:3]) and not np.any(mf_13["w"][3:])
    assert np.all(mf_45["w"][3:] == mf["w"][3:]) and not np.any(mf_45["w"][:3])

    # Pinning: 2x2pt_fr_only pins X_lens_lsx
    ml_fr, mf_fr = build_w12_subset_masks_2d(ml, mf, probe_split="2x2pt_fr_only")
    p_xl, m_xl, s_xl, lo_xl, hi_xl = build_w12_2d_param_spec(eng_lsx, eng_fr, cfg, xlens_mode="per_bin")
    _, _, _, _, pinned = pin_uncoupled_nuisances_w12(p_xl, m_xl, s_xl, lo_xl, hi_xl, ml_fr, mf_fr)
    assert "X_lens_lsx" in pinned
    assert "X_lens_fr_0" not in pinned


def test_correlated_probe_tension_math():
    """Verify correlated sandwich covariance matches indep when C_AB=0 and tightens when C_AB>0."""
    J_A = np.eye(2)
    J_B = np.eye(2)
    C_AA = np.diag([0.04**2, 0.02**2])
    C_BB = np.diag([0.03**2, 0.02**2])
    C_inv_A = np.linalg.inv(C_AA)
    C_inv_B = np.linalg.inv(C_BB)
    piv = np.array([1e-6, 1e-6])
    diff = np.array([0.0, 0.06])

    # Zero cross-covariance -> corr == indep
    res0 = compute_correlated_probe_tension(
        diff_cosmo_AB=diff,
        cov_post_A=C_AA,
        cov_post_B=C_BB,
        J_A=J_A,
        C_inv_A=C_inv_A,
        prior_iv_A=piv,
        J_B=J_B,
        C_inv_B=C_inv_B,
        prior_iv_B=piv,
        C_AA=C_AA,
        C_BB=C_BB,
        C_AB=np.zeros((2, 2)),
        chi2_A=100.0,
        chi2_B=100.0,
        chi2_3x2_shared=210.0,
        chi2_3x2_split=201.0,
    )
    assert abs(res0["corr_post_cov"]["n_sigma_2d"] - res0["indep"]["n_sigma_2d"]) < 1e-3
    assert abs(res0["q_dmap_corr"]["Q_DMAP"] - 9.0) < 1e-6

    # Positive cross-covariance rho = +0.5 -> tighter sigma_diff_S8 -> higher tension
    C_AB = 0.5 * np.sqrt(C_AA @ C_BB)
    res_pos = compute_correlated_probe_tension(
        diff_cosmo_AB=diff,
        cov_post_A=C_AA,
        cov_post_B=C_BB,
        J_A=J_A,
        C_inv_A=C_inv_A,
        prior_iv_A=piv,
        J_B=J_B,
        C_inv_B=C_inv_B,
        prior_iv_B=piv,
        C_AA=C_AA,
        C_BB=C_BB,
        C_AB=C_AB,
    )
    assert res_pos["rho_data_S8_AB"] > 0.49
    assert res_pos["corr_post_cov"]["sigma_diff_S8"] < res_pos["indep"]["sigma_diff_S8"]
    assert res_pos["corr_post_cov"]["n_sigma_2d"] > res_pos["indep"]["n_sigma_2d"]
