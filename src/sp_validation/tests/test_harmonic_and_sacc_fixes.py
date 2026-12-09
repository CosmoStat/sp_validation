"""Unit tests for harmonic, SACC assembly, and GLASS cache fixes (#381)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from sp_validation import pseudo_cl
from sp_validation.cosmo_val import sacc_writers as sw

REPO_ROOT = Path(__file__).resolve().parents[3]


def _nz(seed=0):
    z = np.linspace(0.05, 1.5, 20)
    nz = np.exp(-(((z - (0.5 + 0.1 * seed)) / 0.25) ** 2))
    return z, nz


def test_linear_make_namaster_bin_honours_exact_n_ell_bins():
    for nside, nbins in [(1024, 32), (512, 32), (1024, 96), (1024, 2040)]:
        lmin = 8
        lmax = 2 * nside - 1
        b = pseudo_cl.make_namaster_bin(
            lmin, lmax, lmax, "linear", ell_step=None, n_ell_bins=nbins
        )
        assert b.get_n_bands() == nbins


def test_config_yaml_uses_ccl_hmcode_logt_agn_key():
    cfg = yaml.safe_load(
        (REPO_ROOT / "cosmo_val" / "config" / "config.yaml").read_text()
    )
    camb_extra = cfg["cosmo_val"]["cosmo_params"]["extra_params"]["camb"]
    assert "HMCode_logT_AGN" in camb_extra
    assert "HMCode_log_T_AGN" not in camb_extra


def test_cosmo_val_routes_camb_extra_params_to_camb_backend(monkeypatch):
    from sp_validation.cosmo_val import core

    seen = {}

    def fake_get_cosmo(**kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(core, "get_cosmo", fake_get_cosmo)
    # Minimal init exercising only the cosmology wiring via __new__? Test directly on __init__
    # using a tiny temp cat_config.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        cat_cfg = Path(tmp) / "cat.yaml"
        cat_cfg.write_text(
            yaml.safe_dump(
                {
                    "paths": {"output": tmp},
                    "v": {"blind": "none", "subdir": tmp, "shear": {}},
                }
            )
        )
        core.CosmologyValidation(
            versions=["v"],
            catalog_config=str(cat_cfg),
            output_dir=tmp,
            cosmo_params={
                "Omega_m": 0.31,
                "Omega_b": 0.049,
                "h": 0.68,
                "sig8": 0.81,
                "ns": 0.96,
                "mnu": 0.06,
                "extra_params": {
                    "camb": {
                        "halofit_version": "mead2020_feedback",
                        "HMCode_logT_AGN": 7.8,
                    }
                },
            },
        )
    assert seen["matter_power_spectrum"] == "camb"
    assert seen["mnu"] == 0.06
    assert seen["extra_params"]["camb"]["HMCode_logT_AGN"] == 7.8


def test_assemble_analysis_sacc_rejects_mismatched_tracers_and_metadata():
    theta = np.geomspace(1.0, 100.0, 4)
    xi = sw.xi_to_sacc(
        {0: _nz(0)},
        {"catalogue_version": "A", "npatch": 1},
        theta,
        np.ones(4) * 1e-5,
        np.ones(4) * 1e-6,
        grid="reporting",
        covariance=np.eye(8),
    )
    co_bad_meta = sw.cosebis_to_sacc(
        {0: _nz(0)},
        {"catalogue_version": "B", "npatch": 1},
        [((0, 0), {"En": np.ones(3), "Bn": np.zeros(3)})],
        (1.0, 100.0),
        covariance=np.eye(6),
    )
    with pytest.raises(ValueError, match="conflicting metadata"):
        sw.assemble_analysis_sacc([xi, co_bad_meta])

    co_bad_nz = sw.cosebis_to_sacc(
        {0: _nz(1)},
        {"catalogue_version": "A", "npatch": 1},
        [((0, 0), {"En": np.ones(3), "Bn": np.zeros(3)})],
        (1.0, 100.0),
        covariance=np.eye(6),
    )
    with pytest.raises(ValueError, match="shared tracer 'source_0' differs"):
        sw.assemble_analysis_sacc([xi, co_bad_nz])

    # Disjoint tracers (e.g. psf_stars in rho/tau part) are preserved in the union
    rho = {
        "theta": theta,
        **{
            f"{p}_{k}_{s}": np.ones(4)
            for k in sw.RHO_K
            for s in ("p", "m")
            for p in ("rho", "varrho")
        },
    }
    tau = {
        "theta": theta,
        **{
            f"{p}_{k}_{s}": np.ones(4)
            for k in sw.TAU_K
            for s in ("p", "m")
            for p in ("tau", "vartau")
        },
    }
    # Provenance keys that legitimately differ across pipeline parts (e.g.
    # npatch=100 for xi vs npatch=1 for pseudo_cl, or sp_validation_version)
    # are allowed and keep parts[0]'s value; disjoint tracers are preserved.
    rt = sw.rho_tau_to_sacc(
        {0: _nz(0)},
        {"catalogue_version": "A", "npatch": 100, "sp_validation_version": "0.9"},
        rho,
        [(0, tau)],
    )
    xi_with_ver = sw.xi_to_sacc(
        {0: _nz(0)},
        {"catalogue_version": "A", "npatch": 1, "sp_validation_version": "1.0"},
        theta,
        np.ones(4) * 1e-5,
        np.ones(4) * 1e-6,
        grid="reporting",
        covariance=np.eye(8),
    )
    assembled = sw.assemble_analysis_sacc([xi_with_ver, rt])
    assert "source_0" in assembled.tracers
    assert "psf_stars" in assembled.tracers
    assert assembled.metadata["npatch"] == 1
    assert assembled.metadata["sp_validation_version"] == "1.0"


def test_generate_pseudo_cl_scripts_preserve_nonlinear_cosmo_and_linear_nbins(
    tmp_path, monkeypatch
):
    import importlib.util

    for script_name, fn_name, method_name in [
        ("generate_pseudo_cl.py", "generate_pseudo_cl", "calculate_pseudo_cl"),
        (
            "generate_pseudo_cl_cov.py",
            "generate_pseudo_cl_cov",
            "calculate_pseudo_cl_inka_cov",
        ),
    ]:
        path = REPO_ROOT / "workflow" / "scripts" / script_name
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        seen = {}

        class _FakeCV:
            def __init__(self, **kwargs):
                seen.update(kwargs)
                self._pseudo_cls = {
                    "v": {"a": {"pseudo_cl": {"ELL": np.arange(1, 33)}}}
                }

            def calculate_pseudo_cl(self, **kwargs):
                pass

            def calculate_pseudo_cl_inka_cov(self, **kwargs):
                pass

            def _output_path_pseudo_cl_cov(self, *args, **kwargs):
                return str(tmp_path / "cov.fits")

        from cs_util.cosmo import PLANCK18, get_cosmo

        monkeypatch.setattr(mod, "CosmologyValidation", _FakeCV)
        cosmo = {
            **PLANCK18,
            "extra_params": {"camb": {"halofit_version": "mead2020_feedback"}},
        }
        fn = getattr(mod, fn_name)
        target = str(tmp_path / "out.sacc") if "cov" not in fn_name else str(tmp_path)
        fn(
            version="v",
            out_path=target,
            cat_config=str(tmp_path / "cat.yaml"),
            nside=512,
            cosmo_params=cosmo,
            binning="linear",
            nbins=32,
        ) if "cov" not in fn_name else fn(
            version="v",
            output_dir=target,
            cat_config=str(tmp_path / "cat.yaml"),
            nside=512,
            cosmo_params=cosmo,
            binning="linear",
            nbins=32,
        )
        assert seen["ell_step"] is None
        assert seen["n_ell_bins"] == 32
        assert seen["cosmo_params"]["sig8"] == PLANCK18["sigma_8"]
        assert seen["cosmo_params"]["ns"] == PLANCK18["n_s"]
        assert seen["cosmo_params"]["mnu"] == PLANCK18["m_nu"]
        assert "A_s" not in seen["cosmo_params"]
        assert "Omega_v" not in seen["cosmo_params"]
        assert "m_nu" not in seen["cosmo_params"]
        assert (
            seen["cosmo_params"]["extra_params"]["camb"]["halofit_version"]
            == "mead2020_feedback"
        )
        # Verify the filtered kwargs actually instantiate get_cosmo without TypeError
        c = get_cosmo(**seen["cosmo_params"])
        assert c is not None


def test_glass_cache_keys_change_with_mask_content_and_cosmology(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from types import ModuleType

    from sp_validation.mocks.glass import GlassMockConfig

    monkeypatch.setitem(sys.modules, "glass", ModuleType("glass"))
    path = REPO_ROOT / "scripts" / "glass_mock" / "make_glass_sim.py"
    spec = importlib.util.spec_from_file_location("make_glass_sim", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    m1 = tmp_path / "mask.fits"
    m1.write_bytes(b"mask-version-1")
    k1 = mod._mask_cache_key(str(m1), 512)
    m1.write_bytes(b"mask-version-2")
    k2 = mod._mask_cache_key(str(m1), 512)
    assert k1 != k2

    cfg1 = GlassMockConfig(nside=512, sigma8=0.81, seed=1)
    cfg1_other_seed = GlassMockConfig(nside=512, sigma8=0.81, seed=2)
    cfg2 = GlassMockConfig(nside=512, sigma8=0.65, seed=1)
    assert mod._cls_cache_key(cfg1, True) == mod._cls_cache_key(cfg1_other_seed, True)
    assert mod._cls_cache_key(cfg1, True) != mod._cls_cache_key(cfg2, True)
    assert mod._cls_cache_key(cfg1, True) != mod._cls_cache_key(cfg1, False)
