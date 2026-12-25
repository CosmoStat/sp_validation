"""Tests for 3x2pt OneCovariance config generation and list-output conversion."""

import configparser

import numpy as np
import pytest

from sp_validation import onecovariance, theory


def test_prepare_3x2pt_writes_clustering_ggl_bias_and_npair(tmp_path):
    nz_s = tmp_path / "src" / "nz_source.ascii"
    nz_l = tmp_path / "lens" / "nz_lens.ascii"
    nz_s.parent.mkdir()
    nz_l.parent.mkdir()
    nz_s.write_text("# z n1 n2\n0.5 1.0 0.5\n")
    nz_l.write_text("# z n1 n2\n0.3 1.0 0.8\n")
    mask = tmp_path / "mask.fits"
    mask.write_bytes(b"")
    npair_dir = tmp_path / "npair"
    npair_dir.mkdir()

    ini = tmp_path / "run" / "config.ini"
    onecovariance.prepare(
        ini,
        filename="covariance_list.dat, covariance_matrix.mat",
        non_gaussian=True,
        min_sep=2.5,
        max_sep=995.2679,
        nbins=26,
        n_e=[2.0, 2.1],
        sigma_e=[0.27, 0.28],
        area=4031.036,
        nz=nz_s,
        nz_clust=nz_l,
        n_e_clust=[0.12, 0.10],
        bias=[1.55, 1.80],
        cosmology=theory.onecovariance(),
        mask=mask,
        clustering=True,
        ggl=True,
        split_gauss=True,
        style="list, matrix",
        npair_dir=npair_dir,
        num_cores=4,
    )

    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read(ini)
    assert cfg["covariance terms"]["split_gauss"] == "True"
    assert cfg["observables"]["cosmic_shear"] == "True"
    assert cfg["observables"]["clustering"] == "True"
    assert cfg["observables"]["est_clust"] == "w"
    assert cfg["observables"]["ggl"] == "True"
    assert cfg["observables"]["est_ggl"] == "gamma_t"
    assert cfg["observables"]["cross_terms"] == "True"
    assert cfg["output settings"]["list_style_spatial_first"] == "True"
    assert cfg["survey specs"]["n_eff_clust"] == "0.12, 0.1"
    assert cfg["survey specs"]["mask_file_clust"] == "mask.fits"
    assert cfg["survey specs"]["mask_file_ggl"] == "mask.fits"
    assert cfg["survey specs"]["mask_file_lensing"] == "mask.fits"
    assert cfg["redshift"]["zclust_file"] == "nz_lens.ascii"
    assert cfg["redshift"]["zlens_file"] == "nz_source.ascii"
    assert (tmp_path / "run" / "nz" / "nz_lens.ascii").is_symlink()
    assert (tmp_path / "run" / "bias.ascii").is_file()
    assert cfg["bias"]["bias_files"] == str((tmp_path / "run" / "bias.ascii").resolve())
    assert cfg["tabulated inputs files"]["npair_mm_file"] == "npair_mm_??.ascii"
    assert cfg["tabulated inputs files"]["npair_gm_file"] == "npair_gm_??.ascii"
    assert cfg["tabulated inputs files"]["npair_gg_file"] == "npair_gg_??.ascii"
    assert cfg["covTHETAspace settings"]["theta_bins_clustering"] == "26"
    assert cfg["covTHETAspace settings"]["theta_bins_lensing"] == "26"
    assert cfg["covELLspace settings"]["limber"] == "True"


def test_prepare_3x2pt_requires_lens_inputs(tmp_path):
    kw = dict(
        filename="cov.dat",
        non_gaussian=False,
        min_sep=2.5,
        max_sep=250.0,
        nbins=20,
        n_e=[1.0],
        sigma_e=[0.27],
        area=4000.0,
        nz=tmp_path / "nz.txt",
        cosmology=theory.onecovariance(),
        clustering=True,
    )
    with pytest.raises(ValueError, match="n_e_clust"):
        onecovariance.prepare(tmp_path / "a.ini", **kw)
    with pytest.raises(ValueError, match="nz_clust"):
        onecovariance.prepare(tmp_path / "b.ini", n_e_clust=[0.1], **kw)
    with pytest.raises(ValueError, match="bias"):
        onecovariance.prepare(
            tmp_path / "c.ini",
            n_e_clust=[0.1],
            nz_clust=tmp_path / "nzl.txt",
            **kw,
        )


def test_read_list_covariance_maps_and_symmetrizes(tmp_path):
    row_map = {
        ("xip", 1, 1, 0): 0,
        ("xip", 1, 1, 1): 1,
        ("gammat", 1, 1, 0): 2,
        ("wtheta", 1, 1, 0): 3,
    }
    # 6 value columns (split_gauss=True): cov, gsva, gmix, gsn, covng, covssc
    # Include an unmapped cross-bin wtheta pair (gg 1 2) that should be skipped cleanly
    lines = [
        "# obs th1 th2 p1 p2 t1 t2 t3 t4 cov gsva gmix gsn covng covssc",
        "xipxip 3.0 3.0 0 0 1 1 1 1 10.0 1 2 3 2 2",
        "xipxip 3.0 6.0 0 0 1 1 1 1 1.5 0.5 0 0 0.5 0.5",
        "xipxip 6.0 6.0 0 0 1 1 1 1 8.0 1 1 2 2 2",
        "xipgm 3.0 3.0 0 0 1 1 1 1 0.4 0.1 0 0 0.2 0.1",
        "xipgm 6.0 3.0 0 0 1 1 1 1 0.3 0.1 0 0 0.1 0.1",
        "xipgg 3.0 3.0 0 0 1 1 1 1 0.2 0.05 0 0 0.1 0.05",
        "xipgg 6.0 3.0 0 0 1 1 1 1 0.1 0.02 0 0 0.05 0.03",
        "gmgm 3.0 3.0 0 0 1 1 1 1 5.0 1 1 1 1 1",
        "gmgg 3.0 3.0 0 0 1 1 1 1 0.6 0.2 0 0 0.2 0.2",
        "gggg 3.0 3.0 0 0 1 1 1 1 4.0 1 0 1 1 1",
        "gggg 3.0 3.0 0 0 1 2 1 2 99.0 1 0 1 1 1",
    ]
    p = tmp_path / "covariance_list.dat"
    p.write_text("\n".join(lines) + "\n")

    mats = onecovariance.read_list_covariance(p, row_map)
    assert set(mats) == {"cov", "gsva", "gmix", "gsn", "covng", "covssc"}
    cov = mats["cov"]
    assert cov.shape == (4, 4)
    np.testing.assert_allclose(cov, cov.T)
    np.testing.assert_allclose(np.diag(cov), [10.0, 8.0, 5.0, 4.0])
    assert cov[0, 1] == pytest.approx(1.5)
    assert cov[0, 2] == pytest.approx(0.4)
    assert cov[2, 3] == pytest.approx(0.6)
    assert mats["covssc"][0, 0] == pytest.approx(2.0)
