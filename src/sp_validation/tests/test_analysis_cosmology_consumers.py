"""Every fiducial consumer reads config/analysis_cosmology.json, and none keeps its own copy.

The blind's reference point (``blinding.fiducial``) is deliberately separate and
frozen; it is checked in test_blinding.
"""

import configparser
import re
from pathlib import Path

import pytest

from sp_validation import onecovariance, theory
from sp_validation.mocks.glass import GlassMockConfig

REPO_ROOT = Path(__file__).resolve().parents[3]
SOURCE = theory.load_analysis_cosmology()

# A numeric fiducial written into code or config: feedback, IA, or a Planck18 digit
# string. Matches e.g. ``logT_AGN: 7.8``, ``HMCode_logT_AGN=7.75``, ``0.30966``.
LITERAL = re.compile(
    r"(log_?T_AGN|A_IA|eta_IA|z_pivot_IA)\w*\"?(?:\s*:\s*\w+)?\s*[:=]\s*-?[\d.]+"
    r"|0\.30966|0\.04897|0\.6766|0\.9665|0\.8102"
)
# Files allowed to spell the values out: the source and its loader, the frozen
# blind reference, CosmoSIS sampler ranges, and the frozen non-tomographic papers.
ALLOWED = (
    "config/analysis_cosmology.json",
    "src/sp_validation/theory.py",
    "src/sp_validation/blinding.py",
    "src/sp_validation/tests/",
    "cosmo_inference/",
    "papers/non_tomographic/",
    "scratch/",
)


def _tracked(*globs):
    for pattern in globs:
        for path in REPO_ROOT.glob(pattern):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if path.is_file() and not rel.startswith(ALLOWED):
                yield rel, path


def test_no_consumer_keeps_its_own_fiducial_values():
    hits = [
        f"{rel}:{n}: {line.strip()}"
        for rel, path in _tracked(
            "src/**/*.py",
            "workflow/**/*.py",
            "workflow/**/*.smk",
            "workflow/Snakefile",
            "scripts/**/*.py",
            "config/**/*.yaml",
            "cosmo_val/**/*.yaml",
            "cosmo_val/**/*.json",
        )
        for n, line in enumerate(path.read_text(errors="ignore").splitlines(), 1)
        if LITERAL.search(line) and not line.lstrip().startswith("#")
    ]
    assert not hits, "fiducial literals outside the source:\n" + "\n".join(hits)


def test_onecovariance_ini_takes_every_value_from_the_source(tmp_path):
    expected = theory.onecovariance(SOURCE)
    onecovariance.prepare(
        tmp_path / "run.ini",
        filename="cov.dat",
        non_gaussian=True,
        min_sep=1,
        max_sep=250,
        nbins=20,
        n_e=[0.8, 1.4],
        sigma_e=[0.26, 0.27],
        area=4582.0,
        nz=tmp_path / "nz.txt",
        cosmology=expected,
    )
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(tmp_path / "run.ini")
    for section, values in expected.items():
        for key, value in values.items():
            assert parser[section][key] == str(value)
    assert parser["survey specs"]["n_eff_lensing"] == "0.8, 1.4"
    assert expected["powspec evaluation"]["HMCode_logT_AGN"] == SOURCE.logT_AGN
    assert expected["cosmo"]["sigma8"] == pytest.approx(SOURCE.sigma_8, rel=1e-12)
    assert expected["IA"]["A_IA"] == SOURCE.A_IA


def test_glass_mock_defaults_are_the_source():
    cfg = GlassMockConfig()
    assert (cfg.h, cfg.Om, cfg.Ob, cfg.ns, cfg.sigma8, cfg.mnu, cfg.log_T_AGN) == (
        SOURCE.h,
        SOURCE.Omega_m,
        SOURCE.Omega_b,
        SOURCE.n_s,
        SOURCE.sigma_8,
        SOURCE.m_nu,
        SOURCE.logT_AGN,
    )


@pytest.mark.parametrize("name", ["values_ia.ini", "values_psf.ini"])
def test_cosmosis_fixed_parameters_are_the_source(name):
    """Parameters CosmoSIS holds fixed equal the source; sampled ones carry ranges."""
    values = configparser.ConfigParser()
    values.read(REPO_ROOT / "cosmo_inference/cosmosis_config/templates" / name)
    cosmo = values["cosmological_parameters"]
    assert float(cosmo["w"]) == SOURCE.w0
    assert float(cosmo["wa"]) == SOURCE.wa
    assert float(cosmo["mnu"]) == SOURCE.m_nu
