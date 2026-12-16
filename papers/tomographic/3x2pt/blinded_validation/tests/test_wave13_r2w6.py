"""Unit tests for River 2 Wave 6 (Wave 13):
- Exact multi-footprint hybrid covariance (PSD, Gram matrices, uniform-limit & 4-bin sub-block invariance)
- B-mode gamma_x forensics helpers (evaluate_gx_null, compute_tile_interior_mask)
- Extended parameter specification (alpha_mag marginalization, b2 modes, NLA vs TATT, L5 gamma_t scale cuts)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

BV_DIR = Path(__file__).resolve().parent.parent
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from hybrid_footprint_cov import (  # noqa: E402
    build_footprint_gram_matrices,
    compute_hybrid_footprint_covariance,
)
from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config  # noqa: E402
from wave13_l5_bright_bmode_forensics import (  # noqa: E402
    compute_tile_interior_mask,
    evaluate_gx_null,
)
from wave13_l5_bright_stress_and_hybrid_closure import (  # noqa: E402
    build_extended_param_spec,
    make_l5_gt_theta_cut_mask,
)


def test_footprint_gram_matrices_are_psd_and_nested() -> None:
    areas = [3073.17, 3722.43, 4582.41]
    g = build_footprint_gram_matrices(areas)
    assert g["G_mode"].shape == (3, 3)
    assert g["C_ov"].shape == (3, 3)
    assert np.allclose(g["G_mode"], g["G_mode"].T)
    assert np.allclose(g["C_ov"], g["C_ov"].T)
    assert np.min(np.linalg.eigvalsh(g["G_mode"])) > 0.0
    assert np.min(np.linalg.eigvalsh(g["C_ov"])) > 0.0
    # For nested footprints A0 < A1 < A2, G_mode[0, 1] = f0 / (f0 * f1) = 1 / f1 = G_mode[1, 1]
    assert np.isclose(g["G_mode"][0, 1], g["G_mode"][1, 1], rtol=1e-12)
    assert np.isclose(g["G_mode"][0, 2], g["G_mode"][2, 2], rtol=1e-12)


def test_footprint_gram_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        build_footprint_gram_matrices([1000.0, 2000.0], overlap_deg2=np.array([[1000.0, 1500.0], [1500.0, 2000.0]]))
    with pytest.raises(ValueError):
        build_footprint_gram_matrices([-10.0, 1000.0])


def test_hybrid_covariance_is_strictly_psd_and_scales_with_area() -> None:
    cfg = load_analysis_config()
    eng = ThreeByTwoEngine.create("frostz", cfg)
    fid = cfg["fiducial_cosmology"]
    b1 = np.asarray(eng.lens_meta["b1_fid"], dtype=np.float64)

    out_hyb = compute_hybrid_footprint_covariance(
        eng,
        fid["omega_m"],
        fid["S_8"],
        b1,
        area_cs_deg2=4582.41,
        area_lens_per_bin_deg2=[3722.43, 3722.43, 3722.43, 3722.43, 3073.17],
        include_ssc=True,
        include_cng=True,
    )
    out_comm = compute_hybrid_footprint_covariance(
        eng,
        fid["omega_m"],
        fid["S_8"],
        b1,
        area_cs_deg2=4582.41,
        area_lens_per_bin_deg2=[3073.17] * 5,
        include_ssc=True,
        include_cng=True,
    )
    assert out_hyb["diagnostics"]["is_psd"] is True
    assert out_hyb["diagnostics"]["gaussian_is_psd"] is True
    assert np.allclose(out_hyb["cov_total"], out_hyb["cov_total"].T)

    # Diagonal variance of w(L1) must be strictly smaller in hybrid (3722 deg^2) than common (3073 deg^2)
    nb = len(eng.theta_arcmin)
    i_w0 = 2 * 10 * nb + 5 * 4 * nb
    diag_hyb_w0 = np.diag(out_hyb["cov_total"])[i_w0 : i_w0 + nb]
    diag_comm_w0 = np.diag(out_comm["cov_total"])[i_w0 : i_w0 + nb]
    assert np.all(diag_hyb_w0 < diag_comm_w0)

    # Diagonal variance of w(L5) must match between hybrid and common (both 3073.17 deg^2)
    i_w4 = i_w0 + 4 * nb
    diag_hyb_w4 = np.diag(out_hyb["cov_total"])[i_w4 : i_w4 + nb]
    diag_comm_w4 = np.diag(out_comm["cov_total"])[i_w4 : i_w4 + nb]
    assert np.allclose(diag_hyb_w4, diag_comm_w4, rtol=1e-10)


def test_evaluate_gx_null_and_tile_interior_mask() -> None:
    theta = np.geomspace(2.5, 250.0, 20)
    rng = np.random.default_rng(42)
    gx_err = np.full((4, 20), 1e-4)
    gx = rng.normal(0.0, 1e-4, size=(4, 20))
    jk_cov = np.diag((gx_err.ravel() * 1.2) ** 2)
    res = evaluate_gx_null(gx, gx_err, theta, 10.0, 100.0, jk_cov=jk_cov, n_patches=48)
    assert res["dof"] == 4 * int(((theta >= 10.0) & (theta <= 100.0)).sum())
    assert 0.0 <= res["pte_diag"] <= 1.0
    assert np.isclose(res["jk_to_shape_var_ratio_med"], 1.44, rtol=1e-3)
    assert set(res["per_bin"].keys()) == {"S1", "S2", "S3", "S4"}

    # Tile interior mask trims boundary points of each tile
    ra = np.array([10.0, 10.5, 11.0, 20.0, 20.5, 21.0])
    dec = np.array([30.0, 30.5, 31.0, 40.0, 40.5, 41.0])
    tiles = np.array(["T1", "T1", "T1", "T2", "T2", "T2"])
    mask = compute_tile_interior_mask(ra, dec, tiles, edge_frac=0.10)
    assert mask.tolist() == [False, True, False, False, True, False]


def test_extended_param_spec_and_l5_gt_mask() -> None:
    cfg = load_analysis_config()
    eng = ThreeByTwoEngine.create("frostz", cfg)

    p_mag, _, sig_mag, _, _ = build_extended_param_spec(
        eng, cfg, b2_mode="all_free", ia_mode="nla_const", alpha_mode="marg_l5",
        alpha_priors_sigma=[0.1, 0.1, 0.1, 0.1, 0.596],
    )
    assert "alpha_mag_4" in p_mag
    assert "alpha_mag_0" not in p_mag
    assert np.isclose(sig_mag["alpha_mag_4"], 0.596)

    p_tatt, _, _, _, _ = build_extended_param_spec(
        eng, cfg, b2_mode="l5_zero", ia_mode="tatt_full", alpha_mode="fixed"
    )
    assert "eta_IA" in p_tatt and "A2_TATT" in p_tatt and "b_TA" in p_tatt
    assert "b2_4" not in p_tatt and "b2_0" in p_tatt

    masks = build_scale_cut_mask(eng.theta_arcmin, eng.lens_meta["z_means"], cfg, "eft_1loop")
    m_15 = make_l5_gt_theta_cut_mask(masks, eng.theta_arcmin, 15.0, 100.0)
    assert np.array_equal(m_15["gt"][:4], masks["gt"][:4])
    assert np.all(eng.theta_arcmin[m_15["gt"][4, 0]] >= 15.0)
    assert np.all(eng.theta_arcmin[m_15["gt"][4, 0]] <= 100.0)
