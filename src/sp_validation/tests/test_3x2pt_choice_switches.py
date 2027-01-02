"""Tests for composable 3x2pt analysis-choice switches and working defaults.

Verifies that every 3x2pt analysis choice can be switched via recipe settings
and Survey.with_choices() / pipeline_3x2pt CLI flags, that data models default
to the published cosmology priors with Flagship-2 selectable, and that
full_area_m34 resolves its staged 7-bin lens n(z) and priors on disk.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from sp_validation import pipeline_3x2pt, recipe_3x2pt
from sp_validation.cloe.survey import Survey

REPO_ROOT = Path(__file__).resolve().parents[3]
CFG_DIR = REPO_ROOT / "papers/tomographic/3x2pt/config"
V2_RECIPE = CFG_DIR / "unions_v2_lsx.yaml"
FULL_RECIPE = CFG_DIR / "unions_full_area_lsx.yaml"
M34_RECIPE = CFG_DIR / "unions_full_area_lsx_m34.yaml"
SRC5_RECIPE = CFG_DIR / "unions_full_area_lsx_5src.yaml"


def _load_survey(path: Path, model: str) -> Survey:
    recipe = recipe_3x2pt.load_recipe(
        path,
        model,
        load_yaml=lambda p: yaml.safe_load(Path(p).read_text()),
        localise=None,
    )
    return Survey(recipe)


def test_with_choices_noop_returns_same_survey():
    sv = _load_survey(M34_RECIPE, "full_area_m34")
    assert sv.with_choices() is sv


def test_all_preset_switches_and_composition_on_m34(monkeypatch):
    monkeypatch.setattr(Survey, "n_source", 4)
    sv = _load_survey(M34_RECIPE, "full_area_m34")
    assert sv.n_lens == 7
    assert sv.n_source == 4

    # Compose the working 7-lens baseline: per-bin N(0,1), A2=0, free b_TA,
    # wide_gas, free DES Y6 neutrinos, published cosmology priors.
    sv_comp = sv.with_choices(
        baryon_prior="wide_gas",
        alignment_prior="per_bin_normal",
        a2_prior="fixed_0",
        b_ta_prior="free",
        neutrino_prior="free_desy6",
        cosmology_priors="published",
    )

    p = sv_comp.priors
    f = sv_comp.fixed
    assert p["HMCode_logT_AGN"]["loc"] == pytest.approx(7.85)
    assert p["HMCode_logT_AGN"]["scale"] == pytest.approx(0.25)

    assert "A_IA" not in p and "eta_IA" not in p
    for i in range(4):
        assert p[f"A_IA_{i}"] == {"dist": "norm", "loc": 0.0, "scale": 1.0}

    assert "A2_IA" not in p and "eta2_IA" not in p
    assert f["A2_IA"] == 0.0 and f["eta2_IA"] == 0.0

    assert "b_TA" in p and p["b_TA"] == {"dist": "flat", "min": -2.0, "max": 2.0}
    assert "b_TA" not in f

    assert "m_nu" in p and p["m_nu"] == {"dist": "flat", "min": 0.06, "max": 0.6}
    assert "m_nu" not in f
    assert sv_comp["probe"]["n_massive_nu"] == 3

    assert p["ombh2"]["loc"] == pytest.approx(0.02218)
    assert p["h"] == {"dist": "flat", "min": 0.58, "max": 0.80}
    assert p["n_s"]["loc"] == pytest.approx(0.9649)
    assert p["omch2"] == {"dist": "flat", "min": 0.051, "max": 0.255}

    rec = sv_comp.choice_record(cut="per_bin_16pairs", space="harmonic")
    assert rec["n_lens"] == 7
    assert rec["n_source"] == 4
    assert rec["n_lens_source_pairs"] == 16
    assert rec["alignment_mode"] == "per_bin"
    assert rec["a2_mode"] == "fixed_0"
    assert rec["n_massive_nu"] == 3
    assert rec["choices"] == {
        "baryon_prior": "wide_gas",
        "alignment_prior": "per_bin_normal",
        "a2_prior": "fixed_0",
        "b_ta_prior": "free",
        "neutrino_prior": "free_desy6",
        "cosmology_priors": "published",
    }

    # Original survey must remain untouched (immutability).
    assert "A_IA" in sv.priors
    assert sv.fixed["b_TA"] == 1.0
    assert sv.fixed["m_nu"] == 0.06


def test_alignment_a2_bta_neutrino_roundtrips(monkeypatch):
    monkeypatch.setattr(Survey, "n_source", 4)
    sv = _load_survey(M34_RECIPE, "full_area_m34")

    # Roundtrip per_bin_flat -> one_amp cleanly drops A_IA_i and restores A_IA/eta_IA.
    sv_pb = sv.with_choices(alignment_prior="per_bin_flat")
    assert "A_IA_0" in sv_pb.priors and "A_IA" not in sv_pb.priors
    sv_one = sv_pb.with_choices(alignment_prior="one_amp")
    assert "A_IA" in sv_one.priors and "eta_IA" in sv_one.priors
    assert "A_IA_0" not in sv_one.priors

    # A2 normal_0p75 fixes eta2_IA = 0 and gives A2_IA ~ N(0, 0.75).
    sv_a2 = sv.with_choices(a2_prior="normal_0p75")
    assert sv_a2.priors["A2_IA"] == {"dist": "norm", "loc": 0.0, "scale": 0.75}
    assert "eta2_IA" not in sv_a2.priors
    assert sv_a2.fixed["eta2_IA"] == 0.0
    assert sv_a2.choice_record()["a2_mode"] == "normal"

    # b_TA fixed_0 vs fixed_1 vs free
    sv_b0 = sv.with_choices(b_ta_prior="fixed_0")
    assert "b_TA" not in sv_b0.priors and sv_b0.fixed["b_TA"] == 0.0
    sv_bf = sv_b0.with_choices(b_ta_prior="free")
    assert "b_TA" in sv_bf.priors and "b_TA" not in sv_bf.fixed
    sv_b1 = sv_bf.with_choices(b_ta_prior="fixed_1")
    assert "b_TA" not in sv_b1.priors and sv_b1.fixed["b_TA"] == 1.0

    # Neutrino fixed_0p06 after free_desy6 restores fixed m_nu=0.06 and n_massive_nu=1.
    sv_nu = sv.with_choices(neutrino_prior="free_desy6").with_choices(
        neutrino_prior="fixed_0p06"
    )
    assert "m_nu" not in sv_nu.priors
    assert sv_nu.fixed["m_nu"] == 0.06
    assert sv_nu["probe"]["n_massive_nu"] == 1


def test_16pair_and_14pair_cut_presets(monkeypatch):
    monkeypatch.setattr(Survey, "n_source", 4)
    sv7 = _load_survey(M34_RECIPE, "full_area_m34")
    for space, key in (("harmonic", "cuts"), ("real", "real_cuts")):
        p14 = sv7[key]["per_bin"]["lens_source_pairs"]
        p16 = sv7[key]["per_bin_16pairs"]["lens_source_pairs"]
        p16_lsx = sv7[key]["per_bin_lsx_16pairs"]["lens_source_pairs"]
        assert len(p14) == 14
        assert len(p16) == 16
        assert len(p16_lsx) == 16
        added = [pair for pair in p16 if pair not in p14]
        assert added == [[2, 1], [4, 2]], f"{space}: unexpected added pairs {added}"

    sv5 = _load_survey(FULL_RECIPE, "full_area_data")
    for key in ("cuts", "real_cuts"):
        p12 = sv5[key]["per_bin"]["lens_source_pairs"]
        p14 = sv5[key]["per_bin_14pairs"]["lens_source_pairs"]
        assert len(p12) == 12
        assert len(p14) == 14
        assert [pair for pair in p14 if pair not in p12] == [[2, 1], [4, 2]]

    # 5-source recipe still loads cleanly, prunes unextended 14pairs cuts, and
    # fails fast on 4-bin list IA presets.
    monkeypatch.setattr(Survey, "n_source", 5)
    sv5src = _load_survey(SRC5_RECIPE, "full_area_5src")
    assert sv5src.n_source == 5
    assert "per_bin_14pairs" not in sv5src["cuts"]
    assert "per_bin_14pairs" not in sv5src["real_cuts"]
    for bad_ia in ("per_bin_measured", "per_bin_murray26"):
        with pytest.raises(ValueError, match="unknown alignment_prior"):
            sv5src.with_choices(alignment_prior=bad_ia)
    # Scalar per_bin_normal works for 5 source bins too.
    sv5src_n = sv5src.with_choices(alignment_prior="per_bin_normal", a2_prior="fixed_0")
    assert "A_IA_4" in sv5src_n.priors
    assert sv5src_n.priors["A_IA_4"] == {"dist": "norm", "loc": 0.0, "scale": 1.0}


def test_unknown_preset_raises_loudly():
    sv = _load_survey(M34_RECIPE, "full_area_m34")
    for kw in (
        {"baryon_prior": "nonexistent"},
        {"alignment_prior": "nonexistent"},
        {"a2_prior": "nonexistent"},
        {"b_ta_prior": "nonexistent"},
        {"neutrino_prior": "nonexistent"},
        {"cosmology_priors": "nonexistent"},
    ):
        with pytest.raises(ValueError, match="unknown"):
            sv.with_choices(**kw)


def test_pipeline_cli_rejects_choice_flags_on_non_inference_step(tmp_path):
    for flag in (
        "--alignment-prior",
        "--a2-prior",
        "--b-ta-prior",
        "--neutrino-prior",
        "--cosmology-priors",
    ):
        with pytest.raises(SystemExit):
            pipeline_3x2pt.main(
                [
                    "masks",
                    str(V2_RECIPE),
                    flag,
                    "dummy",
                    "--out",
                    str(tmp_path / "m.npz"),
                ]
            )


def test_published_cosmology_priors_are_default_and_flagship2_restores(monkeypatch):
    monkeypatch.setattr(Survey, "n_source", 4)
    published_expected = {
        "ombh2": {"dist": "norm", "loc": 0.02218, "scale": 0.00055},
        "h": {"dist": "flat", "min": 0.58, "max": 0.80},
        "n_s": {"dist": "norm", "loc": 0.9649, "scale": 0.042},
        "omch2": {"dist": "flat", "min": 0.051, "max": 0.255},
    }
    flagship2_expected = {
        "ombh2": {"dist": "norm", "loc": 0.0219961, "scale": 0.00055},
        "h": {"dist": "flat", "min": 0.4, "max": 0.91},
        "n_s": {"dist": "norm", "loc": 0.96, "scale": 0.042},
        "omch2": {"dist": "flat", "min": 0.051, "max": 0.2},
    }

    for path, model in (
        (V2_RECIPE, "data"),
        (FULL_RECIPE, "full_area_data"),
        (M34_RECIPE, "full_area_m34"),
    ):
        sv = _load_survey(path, model)
        for k, want in published_expected.items():
            assert sv.priors[k] == want, f"{model}.{k}"

        sv_f2 = sv.with_choices(cosmology_priors="legacy_flagship2")
        for k, want in flagship2_expected.items():
            assert sv_f2.priors[k] == want, f"{model}.legacy_flagship2.{k}"
        # Original survey stays unchanged.
        assert sv.priors["omch2"] == published_expected["omch2"]

    # N-body skies retain their WMAP9 ombh2 and n_s prior centers.
    sv_nb = _load_survey(CFG_DIR / "nbody.yaml", "data")
    assert sv_nb.priors["ombh2"] == {"dist": "norm", "loc": 0.02254, "scale": 0.00055}
    assert sv_nb.priors["n_s"] == {"dist": "norm", "loc": 0.97, "scale": 0.042}


def test_published_priors_contain_blinding_box_corners_up_to_h_0p80(monkeypatch):
    import itertools

    import jax.numpy as jnp

    from sp_validation import blinding
    from sp_validation.cloe.cosmology import Basis
    from sp_validation.cloe.theory import normalize_cosmology

    monkeypatch.setattr(Survey, "n_source", 4)
    priors = _load_survey(V2_RECIPE, "data").priors
    fid = blinding.fiducial()
    max_omch2_at_h080 = 0.0

    for h_val in (fid["h"], 0.74, 0.80):
        for ds8, dom in itertools.product((-0.075, 0.075), (-0.10, 0.10)):
            point = dict(fid)
            point["h"] = h_val
            point["S8"] += ds8
            point["Omega_m"] += dom
            names = normalize_cosmology(point)
            at = Basis.from_names(names).resolve(
                lambda name, default: jnp.asarray(names.get(name, default), float),
                log_t=jnp.asarray(names["HMCode_logT_AGN"], float),
                n_nu=1,
                nonlinear_model="mead2020_feedback",
            )
            omch2 = float(at["omch2"])
            logA = float(at["logA"])
            assert priors["omch2"]["min"] < omch2 < priors["omch2"]["max"]
            assert priors["logA"]["min"] < logA < priors["logA"]["max"]
            if h_val == 0.80:
                max_omch2_at_h080 = max(max_omch2_at_h080, omch2)

    # Confirms why omch2 <= 0.20 clipped high-h corners while 0.255 contains them.
    assert 0.20 < max_omch2_at_h080 < priors["omch2"]["max"]


def test_full_area_m34_resolves_staged_7bin_lens_nz_and_priors(monkeypatch):
    import numpy as np

    monkeypatch.setattr("sp_validation.cloe.survey.localise", lambda recipe: recipe)
    monkeypatch.setattr(Survey, "n_source", 4)

    sv = Survey.load(M34_RECIPE).model("full_area_m34")
    nz_path = sv["lenses"]["nz"]
    assert "${" not in nz_path
    assert Path(nz_path).is_file()
    assert Path(nz_path) == (
        REPO_ROOT / "papers/tomographic/3x2pt/inputs/lsx_frostz_m34/nz_lenses_7bin.txt"
    ).resolve()

    assert sv.n_lens == 7
    means = [
        float(np.trapezoid(sv.z * sv.nz[f"g{i}"], sv.z) / np.trapezoid(sv.nz[f"g{i}"], sv.z))
        for i in range(7)
    ]
    assert np.allclose(
        means,
        [0.1133, 0.2028, 0.2998, 0.3949, 0.4920, 0.6221, 0.7882],
        atol=1e-4,
    )

    mag_locs = [0.293, 0.302, 0.397, 0.570, 0.779, 0.892, 0.937]
    mag_scales = [0.2, 0.2, 0.2, 0.2, 0.2, 0.1, 0.1]
    dz_scales = [0.008, 0.008, 0.008, 0.008, 0.008, 0.010, 0.0052]
    assert sv["lenses"]["mag_slope"] == mag_locs
    for i in range(7):
        assert sv.priors[f"mag_slope_{i}"] == {
            "dist": "norm",
            "loc": mag_locs[i],
            "scale": mag_scales[i],
        }
        assert sv.priors[f"delta_z_G_{i}"] == {
            "dist": "norm",
            "loc": 0.0,
            "scale": dz_scales[i],
        }
        assert sv.priors[f"stretch_G_{i}"] == {
            "dist": "truncnorm",
            "a": -10.0,
            "b": 10.0,
            "loc": 1.0,
            "scale": 0.05,
        }
        assert sv.truth[f"stretch_G_{i}"] == 1.0
