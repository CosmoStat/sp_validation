"""Unit tests for the small-scale shear-ratio likelihood (sp_validation.cloe.shear_ratio)."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

from sp_validation import blinding, sacc_io
from sp_validation.cloe import data as cloe_data
from sp_validation.cloe import likelihood as cloe_like
from sp_validation.cloe import probe as cloe_probe
from sp_validation.cloe import shear_ratio as sr
from sp_validation.cloe import theory as cloe_theory
from sp_validation.cloe.priors import GaussianTransform

REF = dict(
    Omega_c=0.26,
    Omega_b=0.049,
    h=0.67,
    n_s=0.96,
    A_s=2.1e-9,
    m_nu=0.06,
)

FIDUCIAL = dict(
    omch2=0.26 * 0.67**2,
    ombh2=0.049 * 0.67**2,
    h=0.67,
    n_s=0.96,
    logA=float(np.log(2.1e-9 * 1e10)),
    m_nu=0.06,
    HMCode_logT_AGN=7.7,
    A_IA=0.5,
    eta_IA=0.0,
    A2_IA=0.0,
    eta2_IA=0.0,
    b_TA=1.0,
    bias_0=1.3,
    bias_1=1.6,
    mag_slope_0=0.4,
    mag_slope_1=0.6,
    m_0=0.0,
    m_1=0.0,
    m_2=0.0,
    delta_z_G_0=0.0,
    delta_z_G_1=0.0,
    delta_z_L_0=0.0,
    delta_z_L_1=0.0,
    delta_z_L_2=0.0,
)


def _synthetic_real_sacc(
    *,
    rel_sigma: float = 0.02,
    corr_strength: float = 0.25,
    seed: int = 7,
    ia_model: str = "TATT",
    magnification: bool = True,
    fiducial: dict | None = None,
):
    """Build a realistic synthetic 3x2pt real-space SACC (2 lenses x 3 sources)."""
    z = np.arange(0.01, 2.0, 0.01)
    lens_nz = [
        (z, np.exp(-0.5 * ((z - 0.25) / 0.04) ** 2)),
        (z, np.exp(-0.5 * ((z - 0.45) / 0.05) ** 2)),
    ]
    src_nz = [
        (z, np.exp(-0.5 * ((z - 0.30) / 0.08) ** 2)),
        (z, np.exp(-0.5 * ((z - 0.65) / 0.10) ** 2)),
        (z, np.exp(-0.5 * ((z - 1.10) / 0.14) ** 2)),
    ]
    s = sacc_io.new_sacc(src_nz, lens_nz=lens_nz)
    edges = np.geomspace(2.5, 160.0, 13)
    theta = np.sqrt(edges[:-1] * edges[1:])
    tags_base = [
        {
            "theta_nom": float(t),
            "theta_min": float(lo),
            "theta_max": float(hi),
            "grid": "reporting",
        }
        for lo, hi, t in zip(edges[:-1], edges[1:], theta)
    ]

    # Add xi_+, xi_- for 3 source bins, gamma_t for 2x3 pairs, w for 2 lens autos
    for i in range(3):
        for j in range(i, 3):
            for dt in (sacc_io.XI_PLUS, sacc_io.XI_MINUS):
                for t, tg in zip(theta, tags_base):
                    s.add_data_point(
                        dt, (f"source_{i}", f"source_{j}"), 0.0, theta=float(t), **tg
                    )
    for li in range(2):
        for sj in range(3):
            for t, tg in zip(theta, tags_base):
                s.add_data_point(
                    sacc_io.GAMMA_T,
                    (f"lens_{li}", f"source_{sj}"),
                    0.0,
                    theta=float(t),
                    **tg,
                )
    for li in range(2):
        for t, tg in zip(theta, tags_base):
            s.add_data_point(
                sacc_io.W_THETA,
                (f"lens_{li}", f"lens_{li}"),
                0.0,
                theta=float(t),
                **tg,
            )

    # Populate noiseless theory mean from CLOE at fiducial
    fid = FIDUCIAL if fiducial is None else fiducial
    n_pts = len(s.data)
    s.add_covariance(np.eye(n_pts))
    mean = np.asarray(
        cloe_theory.predict(
            fid,
            s,
            engine="cosmopower_mead2020_feedback",
            ia_model=ia_model,
            ia_z_pivot=0.62,
            magnification=magnification,
            xi_operator="points",
            xi_lmax=6000,
            correction_reference=REF,
        ),
        dtype=float,
    )
    for dp, val in zip(s.data, mean):
        dp.value = float(val)
    # Construct correlated positive-definite covariance scaled to signal
    rng = np.random.default_rng(seed)
    scale = np.maximum(rel_sigma * np.abs(mean), 1e-6)
    idx = np.arange(n_pts)
    corr = (1.0 - corr_strength) * np.eye(n_pts) + corr_strength * np.exp(
        -np.abs(idx[:, None] - idx[None, :]) / 3.0
    )
    # Add weak cross-pair correlation to test cross-covariance thoroughly
    low_rank = rng.normal(scale=0.05, size=(n_pts, 4))
    corr = corr + low_rank @ low_rank.T
    d_norm = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d_norm, d_norm)
    cov = np.outer(scale, scale) * corr
    cov = 0.5 * (cov + cov.T)
    s.add_covariance(cov, overwrite=True)
    return s


# --------------------------------------------------------------------------- #
# Algebraic non-redundancy validation
# --------------------------------------------------------------------------- #
def test_validate_non_redundant_accepts_forests_and_rejects_cycles():
    # Standard star topology around S3 for two lens bins
    good = [(0, 0, 3), (0, 1, 3), (0, 2, 3), (1, 0, 3), (1, 1, 3), (1, 2, 3)]
    assert sr.validate_non_redundant(good) == good

    # Size-split tree topology (4 same-z small/large + 3 large/S3_large = 7 independent)
    # Source indices: 0..3 = small 0..3, 4..7 = large 0..3
    size_split_good = [
        (0, 0, 4), (0, 1, 5), (0, 2, 6), (0, 3, 7),
        (0, 4, 7), (0, 5, 7), (0, 6, 7),
    ]
    assert sr.validate_non_redundant(size_split_good) == size_split_good

    # Adding redundant small_0 / small_3 closes a 4-cycle (0-4-7-3-0) -> rejected!
    with pytest.raises(ValueError, match="redundant"):
        sr.validate_non_redundant(size_split_good + [(0, 0, 3)])

    # Direct 3-cycle S0/S2, S1/S2, S0/S1 -> rejected!
    with pytest.raises(ValueError, match="redundant"):
        sr.validate_non_redundant([(0, 0, 2), (0, 1, 2), (0, 0, 1)])

    # Self-ratio, duplicate, and inverse -> rejected!
    with pytest.raises(ValueError, match="self-ratio"):
        sr.validate_non_redundant([(0, 2, 2)])
    with pytest.raises(ValueError, match="duplicate"):
        sr.validate_non_redundant([(0, 0, 2), (0, 2, 0)])
    with pytest.raises(ValueError, match="zero ratios"):
        sr.validate_non_redundant([])


# --------------------------------------------------------------------------- #
# Estimator, GLS weights, covariance, and physical invariants
# --------------------------------------------------------------------------- #
def test_gls_weights_and_mc_vs_analytic_covariance():
    s = _synthetic_real_sacc(rel_sigma=0.015)
    sr_mc = sr.build_shear_ratio_data(
        s,
        reference=REF,
        fiducial=FIDUCIAL,
        r_min=2.0,
        r_max=6.0,
        xi_operator="points",
        xi_lmax=6000,
        ia_model="TATT",
        magnification=True,
        method="gls",
        cov_method="mc",
        n_mc=40_000,
        mc_seed=123,
    )
    assert sr_mc.n_ratios == 4  # 2 lenses x 2 source ratios (S0/S2, S1/S2)
    assert sr_mc.labels == ("L0:S0/S2", "L0:S1/S2", "L1:S0/S2", "L1:S1/S2")
    for sp in sr_mc.specs:
        npt.assert_allclose(sp.weights.sum(), 1.0, atol=1e-12)
        assert len(sp.theta) >= 2

    # Noiseless SACC data matches fiducial ratios (within sparse_ells spline ~1e-5)
    npt.assert_allclose(sr_mc.data, sr_mc.fiducial_ratios, rtol=1e-4, atol=1e-6)

    # MC covariance matches analytic Jacobian propagation to < 3% and is Gaussian
    sig_mc = np.sqrt(np.diag(sr_mc.cov))
    sig_lin = np.sqrt(np.diag(sr_mc.cov_analytic))
    npt.assert_allclose(sig_mc, sig_lin, rtol=0.03)
    assert sr_mc.mc_diagnostics["max_abs_bias_sigma"] < 0.05
    assert abs(sr_mc.mc_diagnostics["mean_chi2"] - sr_mc.n_ratios) < 0.15

    # Amplitude method also works; by Gauss-Markov, GLS variance <= amplitude variance
    sr_amp = sr.build_shear_ratio_data(
        s,
        reference=REF,
        fiducial=FIDUCIAL,
        r_min=2.0,
        r_max=6.0,
        xi_operator="points",
        xi_lmax=6000,
        ia_model="TATT",
        magnification=True,
        method="amplitude",
        cov_method="analytic",
    )
    sig_amp = np.sqrt(np.diag(sr_amp.cov))
    assert np.all(sig_lin <= sig_amp * 1.01)
    npt.assert_allclose(sig_amp, sig_lin, rtol=0.20)


def test_min_ref_snr_and_modeling_cov_and_boost_err():
    s = _synthetic_real_sacc(rel_sigma=0.02)
    # Huge min_ref_snr drops all ratios cleanly
    with pytest.raises(ValueError, match="min_ref_snr"):
        sr.build_shear_ratio_data(
            s,
            reference=REF,
            fiducial=FIDUCIAL,
            xi_operator="points",
            xi_lmax=6000,
            min_ref_snr=1e6,
            cov_method="analytic",
        )

    base = sr.build_shear_ratio_data(
        s,
        reference=REF,
        fiducial=FIDUCIAL,
        xi_operator="points",
        xi_lmax=6000,
        cov_method="analytic",
    )
    extra = np.diag([1e-4] * base.n_ratios)
    with_mod = sr.build_shear_ratio_data(
        s,
        reference=REF,
        fiducial=FIDUCIAL,
        xi_operator="points",
        xi_lmax=6000,
        cov_method="analytic",
        modeling_cov=extra,
    )
    npt.assert_allclose(with_mod.cov, base.cov + extra, rtol=1e-12)

    with_boost = sr.build_shear_ratio_data(
        s,
        reference=REF,
        fiducial=FIDUCIAL,
        xi_operator="points",
        xi_lmax=6000,
        cov_method="analytic",
        boost_frac_err=0.05,
    )
    assert np.all(np.diag(with_boost.cov) > np.diag(base.cov))

    # Ambiguous 1D boost_values raises ValueError rather than silently averaging
    with pytest.raises(ValueError, match="boost_values"):
        sr.build_shear_ratio_data(
            s,
            reference=REF,
            fiducial=FIDUCIAL,
            xi_operator="points",
            xi_lmax=6000,
            cov_method="analytic",
            boost_frac_err=0.05,
            boost_values={(0, 0): np.array([1.1, 1.2])},
        )

    # Selective min_ref_snr drops a low-SNR lens bin and prunes sr_vector.gc_bins cleanly
    s_noisy = s.copy()
    cov_n = s_noisy.covariance.dense.copy()
    l1_rows = [
        i
        for i, dp in enumerate(s_noisy.data)
        if dp.data_type == sacc_io.GAMMA_T and "lens_1" in dp.tracers
    ]
    for r in l1_rows:
        cov_n[r, r] *= 1e6
    s_noisy.add_covariance(cov_n, overwrite=True)
    pruned = sr.build_shear_ratio_data(
        s_noisy,
        reference=REF,
        fiducial=FIDUCIAL,
        xi_operator="points",
        xi_lmax=6000,
        min_ref_snr=5.0,
        cov_method="analytic",
    )
    assert pruned.vector.gc_bins == [0]
    assert pruned.n_ratios == 2


def test_linear_bias_cancels_and_m_scales_exactly():
    """Without magnification or IA, galaxy bias cancels identically and m scales (1+m_j)/(1+m_k)."""
    fid_pure = {**FIDUCIAL, "A_IA": 0.0, "A2_IA": 0.0}
    s = _synthetic_real_sacc(ia_model="NLA", magnification=False, fiducial=fid_pure)
    sr_data = sr.build_shear_ratio_data(
        s,
        reference=REF,
        fiducial=fid_pure,
        xi_operator="points",
        xi_lmax=6000,
        ia_model="NLA",
        magnification=False,
        cov_method="analytic",
    )
    sampled = ["bias_0", "bias_1", "m_0", "m_1", "m_2", "A_IA", "delta_z_L_0"]
    fixed = {
        k: v
        for k, v in fid_pure.items()
        if k not in sampled and cloe_like.reads(sr_data.vector, k)
    }
    like = sr.ShearRatioLikelihood(
        sr_data, sampled, fixed=fixed, correction_reference=REF
    )

    p0 = {k: fid_pure[k] for k in sampled}
    like.fill(like.array(p0))
    r0 = np.asarray(like.model(like.array(p0)))
    assert float(like.chi2(like.array(p0))) < 1e-12

    # Doubling lens biases leaves pure-lensing shear ratios invariant to machine precision
    p_bias = {**p0, "bias_0": 2.9, "bias_1": 0.7}
    r_bias = np.asarray(like.model(like.array(p_bias)))
    npt.assert_allclose(r_bias, r0, rtol=1e-12, atol=1e-14)

    # Multiplicative shear bias scales R(L, s_j / s_2) by (1 + m_j) / (1 + m_2)
    p_m = {**p0, "m_0": 0.05, "m_1": -0.03, "m_2": 0.02}
    r_m = np.asarray(like.model(like.array(p_m)))
    expected_scale = np.array([
        1.05 / 1.02, 0.97 / 1.02, 1.05 / 1.02, 0.97 / 1.02
    ])
    npt.assert_allclose(r_m / r0, expected_scale, rtol=1e-12)

    # Nonzero IA and source delta_z move overlapping ratios strongly
    r_ia = np.asarray(like.model(like.array({**p0, "A_IA": 1.0})))
    r_dz = np.asarray(like.model(like.array({**p0, "delta_z_L_0": 0.05})))
    assert abs(r_ia[0] - r0[0]) > 0.02
    assert abs(r_dz[0] - r0[0]) > 0.02


def test_per_bin_ia_and_bta_and_jax_gradients():
    """Verify per-bin A_IA_i, free b_TA, and exact autodiff gradients."""
    fid_pb = {
        k: v
        for k, v in FIDUCIAL.items()
        if k not in ("A_IA", "eta_IA")
    }
    fid_pb.update({"A_IA_0": 0.7, "A_IA_1": 0.3, "A_IA_2": 0.0, "b_TA": 0.5})
    s = _synthetic_real_sacc(ia_model="TATT", magnification=True, fiducial=fid_pb)
    sr_data = sr.build_shear_ratio_data(
        s,
        reference=REF,
        fiducial=fid_pb,
        xi_operator="points",
        xi_lmax=6000,
        ia_model="TATT",
        magnification=True,
        cov_method="analytic",
    )
    sampled = ["omch2", "logA", "A_IA_0", "A_IA_1", "A_IA_2", "b_TA", "delta_z_L_0"]
    fixed = {k: v for k, v in fid_pb.items() if k not in sampled}
    like = sr.ShearRatioLikelihood(
        sr_data, sampled, fixed=fixed, correction_reference=REF
    )

    theta0 = jnp.asarray(like.array({k: fid_pb[k] for k in sampled}))
    like.fill(theta0)
    assert float(like.chi2(theta0)) < 1e-10

    # Offset slightly so gradient is nonzero, check JAX grad vs central finite differences
    start = theta0 + jnp.array([0.004, 0.04, 0.15, -0.1, 0.08, -0.2, 0.015])
    grad = np.asarray(jax.grad(like.loglike)(start))
    steps = [1e-4, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-4]
    for i, step in enumerate(steps):
        up = float(like.loglike(start.at[i].add(step)))
        dn = float(like.loglike(start.at[i].add(-step)))
        fd = (up - dn) / (2.0 * step)
        npt.assert_allclose(grad[i], fd, rtol=2e-2, atol=1e-4, err_msg=f"param {sampled[i]}")


# --------------------------------------------------------------------------- #
# JointLikelihood, shared Perturbations, cross-covariance, and probe.py
# --------------------------------------------------------------------------- #
def test_joint_likelihood_shared_pert_and_cross_cov():
    s = _synthetic_real_sacc(rel_sigma=0.02, corr_strength=0.3)
    sc = dict(
        statistic="xi",
        families=("GG", "GL", "LL"),
        theta=[2.5, 160.0],
        lens_r_min={"GG": 8.0, "GL": 6.0},
        lens_autos_only=True,
        reference=REF,
    )
    kept = cloe_data.cut(s, **sc)
    base_vec = cloe_data.DataVector.from_sacc(
        kept,
        engine="cosmopower_mead2020_feedback",
        ia_model="TATT",
        ia_z_pivot=0.62,
        magnification=True,
        statistic="xi",
        xi_operator="points",
        xi_lmax=6000,
        point_mass="geometric",
        point_mass_reference=REF,
    )
    sr_data = sr.build_shear_ratio_data(
        s,
        reference=REF,
        fiducial=FIDUCIAL,
        r_min=2.0,
        r_max=6.0,
        xi_operator="points",
        xi_lmax=6000,
        ia_model="TATT",
        magnification=True,
        cov_method="analytic",
    )
    sampled = ["omch2", "logA", "A_IA", "b_TA", "bias_0", "bias_1", "delta_z_L_0"]
    fixed = {k: v for k, v in FIDUCIAL.items() if k not in sampled}

    like_base = cloe_like.Likelihood(
        base_vec, sampled, fixed=fixed, correction_reference=REF
    )
    like_sr = sr.ShearRatioLikelihood(
        sr_data, sampled, fixed=fixed, correction_reference=REF
    )
    like_joint = sr.JointLikelihood(
        base_vec, sr_data, sampled, fixed=fixed, correction_reference=REF
    )
    assert like_joint._share_pert is True

    theta = jnp.asarray(
        like_joint.array(
            {
                "omch2": 0.120,
                "logA": 3.08,
                "A_IA": 0.8,
                "b_TA": 0.4,
                "bias_0": 1.35,
                "bias_1": 1.55,
                "delta_z_L_0": 0.02,
            }
        )
    )
    # Independent JointLikelihood equals sum of base + SR (to float32 emulator precision)
    ll_j = float(like_joint.loglike(theta))
    ll_sum = float(jax.jit(like_base.loglike)(theta)) + float(like_sr.loglike(theta))
    npt.assert_allclose(ll_j, ll_sum, rtol=1e-6, atol=1e-6)

    # Disabling shared pert gives identical output
    like_joint._share_pert = False
    npt.assert_allclose(float(like_joint.loglike(theta)), ll_j, rtol=1e-12, atol=1e-12)
    like_joint._share_pert = True

    # Batched evaluation matches scalar evaluation (CosmoPower-JAX uses float32 net weights)
    batch = jnp.stack([theta, theta * 1.01, theta * 0.99])
    b_ll, _ = like_joint.batched_loglike(chunk=2)(batch)
    for i in range(3):
        npt.assert_allclose(float(b_ll[i]), float(like_joint.loglike(batch[i])), rtol=1e-5)

    # Exact cross-covariance mode runs cleanly, gives zero chi2 at truth, and differs off truth
    rows_main = sr._map_dv_rows_to_sacc(s, kept, base_vec)
    like_xcov = sr.JointLikelihood(
        base_vec,
        sr_data,
        sampled,
        fixed=fixed,
        correction_reference=REF,
        include_cross_cov=True,
        base_sacc=s,
        base_sacc_rows=rows_main,
    )
    theta_truth = jnp.asarray(like_xcov.array({k: FIDUCIAL[k] for k in sampled}))
    like_xcov.fill(theta_truth)
    assert float(like_xcov.chi2(theta_truth)) < 1e-10
    assert abs(float(like_xcov.loglike(theta)) - ll_j) > 1e-4

    # S8-basis fiducial dict produces identical fiducial ratios as logA-basis dict
    s8_val = float(like_base.derived(theta_truth)[1])
    fid_s8 = {k: v for k, v in FIDUCIAL.items() if k != "logA"}
    fid_s8["S8"] = s8_val
    sr_from_s8 = sr.build_shear_ratio_data(
        s,
        reference=REF,
        fiducial=fid_s8,
        r_min=2.0,
        r_max=6.0,
        xi_operator="points",
        xi_lmax=6000,
        ia_model="TATT",
        magnification=True,
        cov_method="analytic",
    )
    npt.assert_allclose(
        sr_from_s8.fiducial_ratios, sr_data.fiducial_ratios, rtol=1e-5, atol=1e-6
    )

    # Overlapping gamma_t scales between base 2pt vector and shear ratios are rejected
    sr_overlap = sr.build_shear_ratio_data(
        s,
        reference=REF,
        fiducial=FIDUCIAL,
        r_min=2.0,
        r_max=15.0,
        xi_operator="points",
        xi_lmax=6000,
        ia_model="TATT",
        magnification=True,
        cov_method="analytic",
    )
    with pytest.raises(ValueError, match="overlap"):
        sr.JointLikelihood(
            base_vec,
            sr_overlap,
            sampled,
            fixed=fixed,
            correction_reference=REF,
            base_sacc_rows=rows_main,
        )


def test_probe_integration_shear_plus_sr_and_standalone(tmp_path):
    """probe.build_model / build_likelihood work for shear+SR, harmonic+SR, and standalone SR."""
    s = _synthetic_real_sacc(rel_sigma=0.02)
    sacc_path = tmp_path / "real.sacc"
    sacc_io.save(s, sacc_path, blind=blinding.NONE)

    sampled = ["omch2", "logA", "A_IA", "bias_0", "bias_1", "delta_z_L_0", "m_0_u", "m_1_u", "m_2_u"]
    m_prior = GaussianTransform(["m_0", "m_1", "m_2"], np.zeros(3), 1e-4 * np.eye(3))
    fixed = {
        k: v
        for k, v in FIDUCIAL.items()
        if k not in ("omch2", "logA", "A_IA", "bias_0", "bias_1", "delta_z_L_0", "m_0", "m_1", "m_2")
    }
    probe_cfg = dict(
        engine="cosmopower_mead2020_feedback",
        statistic="xi",
        xi_operator="points",
        xi_lmax=6000,
        ia_model="TATT",
        ia_z_pivot=0.62,
        magnification=True,
        reference=REF,
        correlated_priors=[m_prior],
        threads=1,
        chunk=2,
        shear_ratio=dict(
            r_min=2.0,
            r_max=6.0,
            fiducial=FIDUCIAL,
            cov_method="analytic",
        ),
    )

    # 1. Cosmic shear (LL) + SR keeps lens biases bias_0, bias_1 because SR reads them!
    sc_ll = dict(families=("LL",), theta=[2.5, 160.0])
    cfg = SimpleNamespace(
        probe=probe_cfg,
        scale_cuts=sc_ll,
        data=SimpleNamespace(sacc=str(sacc_path), expect_blind="none", config_dir=str(tmp_path)),
        sampled_parameters=sampled,
        fixed_parameters=fixed,
        prune_parameters=True,
    )
    model = cloe_probe.build_likelihood(cfg)
    assert isinstance(model, sr.JointLikelihood)
    assert "bias_0" in model.names and "bias_1" in model.names
    params = {k: FIDUCIAL.get(k, 0.0) for k in model.names}
    ll = cloe_probe.loglike(model, params)
    assert abs(ll) < 1e-4
    batch_params = {k: np.array([v, v]) for k, v in params.items()}
    b_ll = cloe_probe.loglike_batch(model, batch_params)
    npt.assert_allclose(b_ll, [ll, ll], atol=1e-10)
    deriv = cloe_probe.derived_outputs_batch(model, batch_params, ["S8", "Omega_m"])
    assert len(deriv) == 2 and deriv[0].shape == (2,)

    # 2. Standalone SR via probe.shear_ratio.standalone = True
    probe_sr_only = {**probe_cfg, "shear_ratio": {**probe_cfg["shear_ratio"], "standalone": True}}
    model_sr = cloe_probe.build_model(
        probe_sr_only, sc_ll, s, sampled, fixed, config_dir=str(tmp_path)
    )
    assert isinstance(model_sr, sr.ShearRatioLikelihood)
    assert abs(float(model_sr.loglike(model_sr.array(params)))) < 1e-4

    # 3. Companion real-space SACC path (as used by harmonic C_ell + SR)
    probe_ext = {
        **probe_cfg,
        "shear_ratio": {**probe_cfg["shear_ratio"], "sacc": "real.sacc"},
    }
    model_ext = cloe_probe.build_model(
        probe_ext, sc_ll, s, sampled, fixed, config_dir=str(tmp_path), expect_blind="none"
    )
    assert isinstance(model_ext, sr.JointLikelihood)
    npt.assert_allclose(
        float(model_ext.loglike(model_ext.array(params))), ll, atol=1e-6
    )

    # 4. In-memory companion SACC object and `probe.shear_ratio: true` shorthand
    probe_mem = {**probe_cfg, "shear_ratio": {**probe_cfg["shear_ratio"], "sacc": s}}
    model_mem = cloe_probe.build_model(probe_mem, sc_ll, s, sampled, fixed)
    assert isinstance(model_mem, sr.JointLikelihood)
    assert len(model_mem.labels) == len(model_mem.base_vector.labels) + model_mem.sr_data.n_ratios
    npt.assert_allclose(model_mem.params(params), model_mem.array(params))

    probe_bool = {**probe_cfg, "shear_ratio": True}
    model_bool = cloe_probe.build_model(probe_bool, sc_ll, s, sampled, fixed)
    assert isinstance(model_bool, sr.JointLikelihood)
    assert model_bool.sr_data.n_ratios == 4


def test_combined_sacc_fiducial_overrides_and_diagnostics():
    """Verify combined cl+xi+cosebis SACC, A_s_1e9/partial overrides, scaled_bias,
    w_constant, point_mass null space, enforce_box VJP, modeling_cov, and split_consistency."""
    s = _synthetic_real_sacc(rel_sigma=0.02, corr_strength=0.25)
    # Add harmonic cl and COSEBIs points to verify combined-SACC compatibility
    s_comb = s.copy()
    n_old = s.covariance.dense.shape[0]
    cov_big = np.eye(n_old + 2) * 1e-18
    cov_big[:n_old, :n_old] = s.covariance.dense
    s_comb.covariance = None
    s_comb.add_data_point(
        sacc_io.CL_EE, ("source_0", "source_0"), 1e-9, ell=100.0, grid="reporting"
    )
    s_comb.add_data_point(
        sacc_io.COSEBI_EE,
        ("source_0", "source_0"),
        1e-10,
        n=1,
        theta_min=2.5,
        theta_max=160.0,
        grid="reporting",
    )
    s_comb.add_covariance(cov_big)

    # A_s_1e9 and partial omch2 override without HMCode_logT_AGN in reference
    sr_a = sr.build_shear_ratio_data(
        s_comb,
        reference=REF,
        fiducial={"A_s_1e9": 2.1, "omch2": 0.26 * 0.67**2, "A_IA": 0.5},
        r_min=2.0,
        r_max=6.0,
        xi_operator="points",
        xi_lmax=6000,
        ia_model="TATT",
        magnification=True,
        cov_method="analytic",
    )
    assert sr_a.n_ratios == 4

    # Real-space 3x2pt with w_constant, scaled_bias, point_mass + include_cross_cov
    sc = dict(
        statistic="xi",
        families=("GG", "GL", "LL"),
        theta=[2.5, 160.0],
        lens_r_min={"GG": 8.0, "GL": 6.0},
        lens_autos_only=True,
        reference=REF,
    )
    kept = cloe_data.cut(s_comb, **sc)
    base_vec = cloe_data.DataVector.from_sacc(
        kept,
        engine="cosmopower_mead2020_feedback",
        ia_model="TATT",
        ia_z_pivot=0.62,
        magnification=True,
        statistic="xi",
        xi_operator="points",
        xi_lmax=6000,
        point_mass="geometric",
        point_mass_reference=REF,
        w_constant=True,
    )
    rows_main = sr._map_dv_rows_to_sacc(s_comb, kept, base_vec)
    sampled = ["omch2", "logA", "A_IA", "bias_0", "bias_1"]
    fixed = {k: v for k, v in FIDUCIAL.items() if k not in sampled}
    like_xc = sr.JointLikelihood(
        base_vec,
        sr_a,
        sampled,
        fixed=fixed,
        correction_reference=REF,
        scaled_bias=True,
        include_cross_cov=True,
        point_mass_sr=True,
        base_sacc=s_comb,
        base_sacc_rows=rows_main,
    )
    assert like_xc.sigma8_power == 2

    # Point-mass null-space invariance (joint large-scale + small-scale SR template)
    t_fid = jnp.asarray(like_xc.params({k: FIDUCIAL[k] for k in sampled}))
    like_xc.fill(t_fid)
    u_base = base_vec.point_mass_templates
    _, u_sr = sr._sr_point_mass_templates(sr_a, REF)
    shift_b = u_base @ np.array([2.5, -1.5])
    shift_s = u_sr @ np.array([2.5, -1.5])
    like_xc.base_data = like_xc.base_data + shift_b
    like_xc.sr_obs = like_xc.sr_obs + shift_s
    like_xc._jit_chi2 = jax.jit(like_xc._chi2_with_status)
    like_xc._jit_loglike = jax.jit(like_xc._loglike_with_box)
    assert float(like_xc.chi2(t_fid)) < 1e-10

    # enforce_box rejection and finite zero gradient outside CosmoPower box
    t_oob = jnp.asarray(like_xc.params({**{k: FIDUCIAL[k] for k in sampled}, "logA": 9.0}))
    assert float(like_xc.loglike(t_oob)) < -1e299
    g_oob = np.asarray(jax.grad(like_xc.loglike)(t_oob))
    assert np.all(np.isfinite(g_oob)) and np.allclose(g_oob, 0.0)

    # estimate_modeling_cov and split_consistency
    c_mod = sr.estimate_modeling_cov(
        sr_a, {"var1": sr_a.fiducial_ratios + 0.01, "var2": sr_a.fiducial_ratios - 0.005}
    )
    assert c_mod.shape == (4, 4)
    npt.assert_allclose(np.diag(c_mod), 0.01**2 + 0.005**2, rtol=1e-12)
    sc_diag = sr.split_consistency(sr_a, sr_a.fiducial_ratios, [0, 1], [2, 3])
    assert sc_diag["subset_a"]["dof"] == 2 and sc_diag["conditional_b_given_a"]["dof"] == 2
    assert set(sc_diag["by_lens"]) == {"L0", "L1"}
