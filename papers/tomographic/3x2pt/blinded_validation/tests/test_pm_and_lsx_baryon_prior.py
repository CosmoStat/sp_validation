"""Unit tests for analytic real-space gamma_t point-mass marginalization and the
100% shear-independent LSx baryon feedback prior (log10 T_AGN = 7.70 +/- 0.12)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

BV_DIR = Path(__file__).resolve().parents[1]
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from point_mass import (  # noqa: E402
    POINT_MASS_MODES,
    apply_point_mass_marginalization,
    build_gammat_pm_templates,
    compute_geometric_pm_weights,
)


def _toy_nz():
    z = np.linspace(0.0, 2.0, 401)
    nz_l = np.column_stack(
        [np.exp(-0.5 * ((z - z0) / 0.04) ** 2) for z0 in (0.15, 0.30, 0.45)]
    )
    nz_s = np.column_stack(
        [np.exp(-0.5 * ((z - z0) / 0.10) ** 2) for z0 in (0.35, 0.65, 0.95)]
    )
    return z, nz_l, nz_s


def test_geometric_pm_weights_positive_and_monotonic_in_source_z() -> None:
    z, nz_l, nz_s = _toy_nz()
    beta = compute_geometric_pm_weights(z, nz_l, z, nz_s)
    assert beta.shape == (3, 3)
    assert np.all(beta >= 0.0)
    # Deeper source bins have strictly larger <D_ls / (D_l D_s)> for every lens bin
    for i in range(3):
        assert beta[i, 0] < beta[i, 1] < beta[i, 2]


@pytest.mark.parametrize("mode", POINT_MASS_MODES)
def test_woodbury_null_space_and_schur_complement_equivalence(mode: str) -> None:
    rng = np.random.default_rng(123)
    z, nz_l, nz_s = _toy_nz()
    beta = compute_geometric_pm_weights(z, nz_l, z, nz_s)
    thetas = np.geomspace(5.0, 150.0, 6)
    n_shear = 12
    gammat_rows = []
    row = n_shear
    for gi in range(3):
        for lj in range(gi, 3):
            for th in thetas:
                gammat_rows.append((row, gi, lj, float(th)))
                row += 1
    n_tot = row + 8  # add trailing w(theta) block

    a = rng.normal(size=(n_tot, n_tot))
    cov = (a @ a.T) / n_tot + 0.5 * np.eye(n_tot)
    icov = np.linalg.inv(cov)

    u = build_gammat_pm_templates(n_tot, gammat_rows, mode=mode, beta_ij=beta)
    assert u.shape[0] == n_tot
    expected_modes = 6 if mode == "per_pair" else 3
    assert u.shape[1] == expected_modes

    # 1. Exact uninformative limit (sigma_B -> inf): C_marg^{-1} U == 0
    icov_inf = apply_point_mass_marginalization(icov, u, prior_sigma=None)
    np.testing.assert_allclose(icov_inf, icov_inf.T, atol=1e-14)
    rel_null = np.max(np.abs(icov_inf @ u)) / np.max(np.abs(icov @ u))
    assert rel_null < 1e-13

    # Adding any linear combination U @ B leaves chi2 strictly invariant
    dv = rng.normal(size=n_tot)
    b_inj = rng.normal(scale=50.0, size=expected_modes)
    chi2_0 = float(dv @ icov_inf @ dv)
    chi2_1 = float((dv + u @ b_inj) @ icov_inf @ (dv + u @ b_inj))
    assert abs(chi2_1 - chi2_0) / max(abs(chi2_0), 1.0) < 1e-12

    # 2. Finite prior_sigma: matches direct inverse (C + sigma^2 U U^T)^{-1} and
    #    augmented Fisher Schur complement to machine precision
    sigma = 25.0
    icov_fin = apply_point_mass_marginalization(icov, u, prior_sigma=sigma)
    icov_direct = np.linalg.inv(cov + (sigma**2) * (u @ u.T))
    np.testing.assert_allclose(icov_fin, icov_direct, rtol=1e-11, atol=1e-11)

    j_mat = rng.normal(size=(n_tot, 4))
    f_woodbury = j_mat.T @ icov_fin @ j_mat
    j_aug = np.hstack([j_mat, u])
    prior_aug = np.diag([0.0] * 4 + [sigma**-2] * expected_modes)
    cov_aug = np.linalg.inv(j_aug.T @ icov @ j_aug + prior_aug)
    f_schur = np.linalg.inv(cov_aug[:4, :4])
    np.testing.assert_allclose(f_woodbury, f_schur, rtol=1e-11, atol=1e-11)


def test_empty_gammat_rows_is_noop() -> None:
    icov = np.eye(10) * 3.0
    u = build_gammat_pm_templates(10, [], mode="geometric", beta_ij=np.ones((2, 2)))
    assert u.shape == (10, 0)
    np.testing.assert_allclose(apply_point_mass_marginalization(icov, u), icov)


def test_lsx_baryon_prior_constants_in_wave16_source() -> None:
    """Verify Wave 16 module registers the shear-independent LSx baryon prior cleanly
    without requiring Nibi-only narcissus imports."""
    src = (BV_DIR / "wave16_baryon_scalecut_m31_wcdm_model.py").read_text()
    assert '"hmcode_lsx_prior"' in src
    assert "LSX_BARYON_TAGN_MEAN: float = 7.70" in src
    assert "LSX_BARYON_TAGN_SIGMA: float = 0.12" in src
