"""Unit tests for shear-free NGMIX_IVAR-weighted joint_psf in sp_validation.response."""

import numpy as np
import pytest

from sp_validation import response as R


def test_joint_psf_ivar_shear_invariant():
    """NGMIX_IVAR-weighted joint_psf is invariant to sheared-branch SNR shifts."""
    n = 4
    rows = {
        "NGMIX_T_PSF_RECONV_NOSHEAR": np.array([0.20, 0.25, 0.20, 0.30]),
        "NGMIX_T_PSF_RECONV_1P": np.array([0.20, 0.25, 0.20, 0.30]),
        "NGMIX_T_PSF_RECONV_G": np.array([0.16, np.nan, 0.16, 0.18]),
        "NGMIX_T_PSF_RECONV_Z": np.array([0.12, 0.12, np.nan, 0.12]),
        "NGMIX_IVAR_R": np.array([10.0, 10.0, 10.0, 0.0]),
        "NGMIX_IVAR_G": np.array([5.0, 0.0, 10.0, 0.0]),
        "NGMIX_IVAR_Z": np.array([15.0, 10.0, 0.0, 0.0]),
        "NGMIX_SNR_R_NOSHEAR": np.array([12.0, 15.0, 10.0, 8.0]),
        "NGMIX_SNR_R_1P": np.array([18.0, 9.0, 14.0, 8.0]),
        "NGMIX_SNR_G_NOSHEAR": np.array([8.0, 0.0, 12.0, 0.0]),
        "NGMIX_SNR_G_1P": np.array([5.0, 0.0, 6.0, 0.0]),
        "NGMIX_SNR_Z_NOSHEAR": np.array([14.0, 10.0, 0.0, 0.0]),
        "NGMIX_SNR_Z_1P": np.array([20.0, 16.0, 0.0, 0.0]),
    }
    a_ns, g_ns, z_ns = R.joint_psf(rows, "ns", weighting="ivar")
    a_1p, g_1p, z_1p = R.joint_psf(rows, "p1", weighting="ivar")
    np.testing.assert_allclose(a_ns, a_1p, rtol=1e-14)
    np.testing.assert_allclose(g_ns, g_1p, rtol=1e-14)
    np.testing.assert_array_equal(z_ns, z_1p)

    # Row 0: (10 + 5 + 15) / (10/0.20 + 5/0.16 + 15/0.12) = 30 / (50 + 31.25 + 125) = 30 / 206.25
    assert np.isclose(a_ns[0], 30.0 / 206.25)
    assert np.isclose(g_ns[0], 5.0 / 30.0)
    assert z_ns[0]
    # Row 3: all ivar == 0 falls back to t_r
    assert np.isclose(a_ns[3], 0.30)
    assert g_ns[3] == 0.0
    assert not z_ns[3]


def test_joint_psf_ivar_invalid_weighting():
    rows = {"NGMIX_T_PSF_RECONV_NOSHEAR": np.array([0.2])}
    with pytest.raises(ValueError, match="weighting"):
        R.joint_psf(rows, "ns", weighting="bad")
