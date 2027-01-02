"""Unit tests for CosmoSIS inference scripts (#391)."""

import ast
import configparser
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
NON_TOMO_DIR = REPO_ROOT / "papers" / "non_tomographic"
TEMPLATES_DIR = REPO_ROOT / "cosmo_inference" / "cosmosis_config" / "templates"


def _load_script(relpath):
    path = NON_TOMO_DIR / relpath
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_priors_psf_m1_mean_matches_priors():
    p_base = configparser.ConfigParser()
    p_psf = configparser.ConfigParser()
    p_base.read(TEMPLATES_DIR / "priors.ini")
    p_psf.read(TEMPLATES_DIR / "priors_psf.ini")
    assert (
        p_psf["shear_calibration_parameters"]["m1"]
        == p_base["shear_calibration_parameters"]["m1"]
        == "gaussian -0.057 0.014"
    )


def test_derive_parameter_om_uses_reduced_h_and_baryons():
    mod = _load_script("chain_postprocessing.py")
    added = {}

    class _FakeChain:
        def getParams(self):
            return SimpleNamespace(
                omch2=np.array([0.120]),
                ombh2=np.array([0.0224]),
                h0=np.array([0.70]),
            )

        def addDerived(self, vals, name, label):
            added[name] = vals

    mod.derive_parameter_Om(_FakeChain())
    expected = (0.120 + 0.0224) / 0.70**2
    np.testing.assert_allclose(added["OMEGA_M"], [expected], rtol=1e-12)


def test_polychord_getdist_format_writes_negative_log_posterior(tmp_path):
    mod = _load_script("chain_postprocessing.py")
    # Columns: param0, like, prior, post (col -2), weight (col -1)
    raw = np.array(
        [
            [0.10, -5.0, 0.0, -5.0, 0.7],  # highest posterior (best fit)
            [0.50, -8.0, 0.0, -8.0, 0.2],
            [0.90, -15.0, 0.0, -15.0, 0.1],  # worst posterior
        ]
    )
    src = tmp_path / "samples.txt"
    dst = tmp_path / "gd.txt"
    np.savetxt(src, raw)
    mod.write_samples_getdist_format(str(src), str(dst), chain_type="polychord")
    gd = np.loadtxt(dst)
    # GetDist column 1 is -log(like/post): minimum value must be the best-fit row (param=0.10).
    np.testing.assert_allclose(gd[:, 0], raw[:, -1])
    np.testing.assert_allclose(gd[:, 1], -raw[:, -2])
    best_idx = int(np.argmin(gd[:, 1]))
    assert gd[best_idx, 2] == pytest.approx(0.10)


def test_k_analysis_nla_and_planck18_fixes():
    from cs_util.cosmo import PLANCK18

    source = (NON_TOMO_DIR / "realspace" / "k_analysis.py").read_text()
    # Must compile cleanly and reference valid PLANCK18 key A_s (not As)
    ast.parse(source)
    assert 'PLANCK18["A_s"]' in source
    assert 'PLANCK18["As"]' not in source
    assert "A_s" in PLANCK18
    # Float speed of light, dimensionless C1 * rho_crit, sqrt growth factor, 2*GI term
    assert 'const.c.to("km/s").value' in source
    assert "c1 = 5e-14 * 2.775e11" in source
    assert "np.sqrt(" in source
    assert "C_ell_gg + 2 * C_ell_gI + C_ell_II" in source
