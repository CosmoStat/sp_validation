"""The DES-like recipe of UNIONS holds DES's choices, our samples, and nothing else."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from sp_validation import recipe_3x2pt
from sp_validation.cloe.survey import Survey

CONFIG = Path(__file__).resolve().parents[3] / "papers/tomographic/3x2pt/config"


def load(name, model=None):
    return recipe_3x2pt.load_recipe(
        CONFIG / name,
        model,
        load_yaml=lambda p: yaml.safe_load(Path(p).read_text()),
        localise=None,
    )


@pytest.fixture(scope="module")
def ours():
    return load("unions_like_des_y6.yaml")


def test_des_choices(ours):
    des = load("des_y6.yaml")
    for key in ("theta", "fixed"):
        assert ours[key] == des[key]
    skip = {"nz_modes"}
    assert {k: v for k, v in ours["probe"].items() if k not in skip} == {
        k: v for k, v in des["probe"].items() if k not in skip
    }
    assert ours["priors"]["cosmology"] == des["priors"]["cosmology"]
    assert ours["priors"]["lenses"]["bias_{i}"] == des["priors"]["lenses"]["bias_{i}"]
    assert ours["models"] == des["models"]


def test_unions_samples(ours):
    m34 = load("unions_full_area_lsx_m34.yaml", "full_area_m34")
    lens = {k: v for k, v in m34["lenses"].items() if k != "delta_z"}
    assert ours["lenses"] == lens
    assert ours["covariance"] == m34["covariance"]
    release = m34["sources"]["release"]
    assert ours["releases"][release] == m34["releases"][release]
    for name, prior in ours["priors"]["lenses"].items():
        if name != "bias_{i}":
            assert prior == m34["priors"]["lenses"][name]


def test_input_is_the_des_methods_paper(ours, monkeypatch):
    monkeypatch.setattr(Survey, "n_source", 4)
    truth = Survey(ours).truth
    point = dict(Omega_m=0.31, Omega_b=0.051, h=0.69, n_s=0.965, A_s_1e9=1.831)
    for name, value in point.items():
        assert truth[name] == pytest.approx(value, rel=1e-6)


def test_sampled_parameters(ours, monkeypatch):
    monkeypatch.setattr(Survey, "n_source", 4)
    names = set(Survey(ours).priors)
    assert not {n for n in names if n.startswith(("HMCode", "b_TA", "nbody", "A_IA_"))}
    # redshift modes move the sources and L1-L5; M3 and M4 keep a shift and a stretch
    shifted = {n for n in names if n.startswith(("delta_z", "stretch"))}
    assert shifted == {"delta_z_G_5", "delta_z_G_6", "stretch_G_5", "stretch_G_6"}
    extra = set(Survey(ours).model("nonlinear").priors) - names
    assert extra == {f"b2_{i}" for i in range(7)}


def test_lens_scales_are_des_rules(ours):
    from sp_validation.cloe.data import camb_background
    from sp_validation.cloe.operators import ARCMIN

    cuts = ours["real_cuts"]
    assert cuts["linear"]["lens_r_min"] == {"GG": 9.0, "GL": 6.0}
    assert cuts["nonlinear"]["lens_r_min"] == {"GG": 4.0, "GL": 4.0}
    for cut in cuts.values():
        assert cut["lens_autos_only"] and "lens_source_pairs" not in cut
    # The rule gives DES's own published angles at their bins' mean redshifts.
    des = load("des_y6.yaml")["real_cuts"]["linear"]
    ratio = des["w"]["0-0"][0] / des["gammat"]["0-0"][0]
    assert ratio == pytest.approx(9.0 / 6.0, rel=1e-3)
    chi = camb_background(Survey(ours).reference).comoving_distance(0.31)
    angle = 9.0 / 0.69 / float(chi) / ARCMIN
    np.testing.assert_allclose(angle, des["w"]["0-0"][0], rtol=0.05)


def test_shear_cuts_cover_every_pair(ours):
    pairs = {f"{i}-{j}" for i in range(4) for j in range(i, 4)}
    for cut in ours["real_cuts"].values():
        for stat in ("xi_plus", "xi_minus"):
            assert set(cut[stat]) == pairs
            assert all(2.5 <= lo < hi == 250.0 for lo, hi in cut[stat].values())
