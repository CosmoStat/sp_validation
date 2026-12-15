"""Unit and physical invariant tests for the UNIONS 3x2pt Shear-Ratio likelihood."""

from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pyccl as ccl
import pytest

THEORY_DIR = Path(__file__).resolve().parent.parent
if str(THEORY_DIR) not in sys.path:
    sys.path.insert(0, str(THEORY_DIR))

from shear_ratio.shear_ratio_likelihood import (
    ShearRatioConfig,
    build_sr_likelihood,
)


@pytest.fixture(scope="module")
def sr_lsx_frostz():
    return build_sr_likelihood(lens_kind="lsx+frostz", r_min_mpch=2.0, r_max_mpch=6.0)


def test_ccl_oracle_cl_and_gammat_agreement(sr_lsx_frostz):
    """Verify JAX Limber C_ell^{g gamma} and Hankel gamma_t match pyccl to < 1%."""
    sr = sr_lsx_frostz
    cosmo = sr.cosmo
    res = sr.predict_cls_and_gammat_jax(sr.fid_params)
    ell_int = np.unique(
        np.concatenate([np.arange(2, 200), np.geomspace(200, 30000, 300).astype(int)])
    )
    for li, si in [(1, 3), (2, 1), (5, 3)]:
        lb, sb = sr.lenses[li], sr.sources[si]
        tr_l = ccl.NumberCountsTracer(
            cosmo,
            has_rsd=False,
            dndz=(lb.z, lb.nz),
            bias=(lb.z, np.full_like(lb.z, lb.bias)),
            mag_bias=(lb.z, np.full_like(lb.z, 0.4 * lb.alpha_mag)),
        )
        tr_s = ccl.WeakLensingTracer(
            cosmo,
            dndz=(sb.z, sb.nz),
            ia_bias=(sb.z, np.full_like(sb.z, 0.83)),
        )
        cl_ccl = ccl.angular_cl(cosmo, tr_l, tr_s, sr.ell_nodes)
        cl_jax = np.asarray(res["cl_tot"][li, si])
        m = (sr.ell_nodes >= 50.0) & (sr.ell_nodes <= 5000.0)
        rel_cl = np.max(np.abs(cl_jax[m] - cl_ccl[m]) / np.maximum(np.abs(cl_ccl[m]), 1e-12))
        assert rel_cl < 5e-3, f"C_ell mismatch for ({lb.name}, {sb.name}): {rel_cl}"

        cl_ccl_fine = ccl.angular_cl(cosmo, tr_l, tr_s, ell_int)
        gt_ccl = ccl.correlation(
            cosmo,
            ell=ell_int,
            C_ell=cl_ccl_fine,
            theta=sr.theta_centers_arcmin[li] / 60.0,
            type="NG",
        )
        gt_jax = np.asarray(res["gamma_t_corr"][li, si])
        rel_gt = np.max(np.abs(gt_jax - gt_ccl) / np.maximum(np.abs(gt_ccl), 1e-9))
        assert rel_gt < 1e-2, f"gamma_t mismatch for ({lb.name}, {sb.name}): {rel_gt}"


def test_tatt_exact_normalization(sr_lsx_frostz):
    """Verify JAX 1-loop TATT (A1, b_TA, A2) matches pyccl EulerianPTCalculator to < 0.2%."""
    sr = sr_lsx_frostz
    cosmo = sr.cosmo
    ptc = ccl.nl_pt.EulerianPTCalculator(
        with_NC=False, with_IA=True, log10k_min=-4.0, log10k_max=2.5, nk_per_decade=20
    )
    ptc.update_ingredients(cosmo)
    z = sr.z_grid
    c1, c1d, c2 = ccl.nl_pt.translate_IA_norm(
        cosmo,
        z=z,
        a1=np.full_like(z, 0.83),
        a1delta=np.full_like(z, 0.83 * 1.5),
        a2=np.full_like(z, -1.0),
    )
    tr_m = ccl.nl_pt.PTMatterTracer()
    tr_ia = ccl.nl_pt.PTIntrinsicAlignmentTracer(c1=(z, c1), c2=(z, c2), cdelta=(z, c1d))
    pk_mI = ptc.get_biased_pk2d(tr_m, tracer2=tr_ia)
    li, si = 2, 1
    lb, sb = sr.lenses[li], sr.sources[si]
    tr_l = ccl.NumberCountsTracer(
        cosmo, has_rsd=False, dndz=(lb.z, lb.nz), bias=(lb.z, np.full_like(lb.z, lb.bias))
    )
    tr_s_i = ccl.WeakLensingTracer(
        cosmo, dndz=(sb.z, sb.nz), has_shear=False, ia_bias=(sb.z, np.ones_like(sb.z)), use_A_ia=False
    )
    cl_gI_ccl = ccl.angular_cl(cosmo, tr_l, tr_s_i, sr.ell_nodes, p_of_k_a=pk_mI)
    p = sr.default_params({"mode": "nla", "A1": 0.83, "b_TA": 1.5, "A2": -1.0})
    cl_gI_jax = np.asarray(sr.predict_cls_and_gammat_jax(p)["cl_gI"][li, si])
    m = (sr.ell_nodes >= 100.0) & (sr.ell_nodes <= 3000.0)
    rel = np.max(np.abs(cl_gI_jax[m] - cl_gI_ccl[m]) / np.maximum(np.abs(cl_gI_ccl[m]), 1e-12))
    assert rel < 2e-3, f"TATT gI mismatch: {rel}"


def test_jax_autodiff_matches_finite_differences(sr_lsx_frostz):
    """Verify exact JAX forward-mode Jacobian agrees with central finite differences."""
    sr = sr_lsx_frostz
    mod = sr.build_parameterized_model(
        ia_model="tatt",
        free_dz_s=True,
        free_dz_l=True,
        free_m_s=True,
        free_alpha_mag=True,
        free_b_s_boost=True,
    )
    jac_ad = np.asarray(mod["jac_fn"](jnp.asarray(mod["fiducial"])))
    jac_fd = np.zeros_like(jac_ad)
    eps = 1e-6
    for k in range(len(mod["fiducial"])):
        tp = mod["fiducial"].copy()
        tm = mod["fiducial"].copy()
        tp[k] += eps
        tm[k] -= eps
        jac_fd[:, k] = (
            np.asarray(mod["predict_fn"](jnp.asarray(tp)))
            - np.asarray(mod["predict_fn"](jnp.asarray(tm)))
        ) / (2.0 * eps)
    rel = np.max(np.abs(jac_ad - jac_fd)) / np.max(np.abs(jac_ad))
    assert rel < 5e-3, f"Autodiff vs FD Jacobian relative mismatch: {rel}"


def test_exact_linear_bias_cancellation():
    """In pure lensing (no magnification), scaling galaxy bias b_l cancels identically in SR."""
    sr = build_sr_likelihood(lens_kind="lsx", include_magnification=False, include_ia=False)
    r_fid = np.asarray(sr.predict_ratios_jax(sr.fid_params))
    p_2x = dict(sr.fid_params)
    p_2x["b_l"] = sr.fid_params["b_l"] * 2.5
    r_2x = np.asarray(sr.predict_ratios_jax(p_2x))
    assert np.allclose(r_fid, r_2x, rtol=1e-12, atol=1e-12)


def test_closure_map_fit_zero_bias(sr_lsx_frostz):
    """Noiseless fiducial data vector recovers zero parameter shift and chi^2 = 0."""
    sr = sr_lsx_frostz
    mod = sr.build_parameterized_model(ia_model="cheb_1", use_unions_dz_prior=True)
    fit = sr.fit_map(mod, sr.fid_ratios)
    assert fit["success"]
    assert fit["chi2_data"] < 1e-10
    assert np.max(np.abs(fit["delta_theta"])) < 1e-7


def test_mc_ratio_bias_negligible(sr_lsx_frostz):
    """Monte Carlo ratio bias is < 0.08 sigma and analytic covariance matches MC std within 5%."""
    mc = sr_lsx_frostz.mc_ratio_bias_check(n_mc=10000, seed=123)
    assert mc["max_abs_bias_sigma"] < 0.08
    assert 0.95 < mc["min_std_ratio_mc_over_analytic"]
    assert mc["max_std_ratio_mc_over_analytic"] < 1.05


@pytest.mark.parametrize("lens_kind", ["lsx", "lsx+frostz"])
def test_size_split_ratios_non_redundant_and_well_conditioned(lens_kind):
    """Size-split SR must have at most (n_src - 1) independent ratios/lens bin and cond(cov) < 1e3."""
    sr_sp = build_sr_likelihood(lens_kind=lens_kind, size_split=True, r_min_mpch=2.0, r_max_mpch=6.0)
    assert sr_sp.n_ratios <= sr_sp.n_lens * (sr_sp.n_src - 1)
    # Check per-lens ratio count never exceeds n_src - 1 (= 7 for 8 size-split source bins)
    counts_per_lens: dict[int, int] = {}
    for i, _, _, _ in sr_sp.ratio_pairs:
        counts_per_lens[i] = counts_per_lens.get(i, 0) + 1
    assert all(c <= sr_sp.n_src - 1 for c in counts_per_lens.values())
    cond = float(np.linalg.cond(sr_sp.cov_ratios))
    assert cond < 1e3, f"Ill-conditioned size-split cov_ratios for {lens_kind}: cond={cond:.2e}"
