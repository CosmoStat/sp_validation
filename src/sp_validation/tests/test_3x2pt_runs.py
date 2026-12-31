"""The 3x2pt run files and the inputs they name, without running a step."""

import hashlib
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
PAPER = REPO / "papers/tomographic/3x2pt"

pytestmark = pytest.mark.skipif(
    not PAPER.is_dir(), reason="the papers directory is not installed"
)


def _unions():
    path = PAPER / "config/runs/unions.yaml"
    return yaml.safe_load(path.read_text())["threextwopt"]["runs"]["unions"]


def test_unions_run_fits_the_real_sky_under_the_shear_analysis_blind():
    from sp_validation.cloe.survey import Survey

    run = _unions()
    assert run["blind"] == "unions"
    for chain in run["chains"].values():
        # the mocks hold no power above their band limit; the sky does
        assert chain.get("xi_lmax", 25000) >= 25000
    recipe = yaml.safe_load((REPO / run["survey"]).read_text())
    survey = Survey(recipe).model(run["model"])
    assert survey["probe"]["exact"] == ["GG"] and survey["probe"]["rsd"]
    assert survey["sources"]["release"] == "v2.0.1"


def test_unions_priors_hold_every_point_the_blind_can_hide():
    """A hidden point outside the prior box is one the blinded chains cannot reach: they
    pile up on the box's walls and miss the hidden S8."""
    import jax.numpy as jnp

    from sp_validation import blinding
    from sp_validation.cloe.cosmology import Basis
    from sp_validation.cloe.theory import normalize_cosmology

    recipe = yaml.safe_load((PAPER / "config/unions_v2_lsx.yaml").read_text())
    priors = recipe["models"]["data"]["priors"]["cosmology"]
    for ds8, dom in itertools.product((-0.075, 0.075), (-0.1, 0.1)):
        point = blinding.fiducial()
        point["S8"] += ds8
        point["Omega_m"] += dom
        names = normalize_cosmology(point)
        at = Basis.from_names(names).resolve(
            lambda name, default: jnp.asarray(names.get(name, default), float),
            log_t=jnp.asarray(names["HMCode_logT_AGN"], float),
            n_nu=1,
            nonlinear_model="mead2020_feedback",
        )
        for name in ("logA", "omch2"):
            assert priors[name]["min"] < float(at[name]) < priors[name]["max"], name


def test_unions_source_nz_holds_the_calibrated_tail():
    """The source n(z) is found from the recipe, whatever the working directory, and
    2 to 3% of each bin is above z 1.5."""
    recipe = yaml.safe_load((PAPER / "config/unions_v2_lsx.yaml").read_text())
    table = PAPER / "config" / recipe["releases"]["v2.0.1"]["nz"]
    modes = PAPER / "config" / recipe["models"]["data"]["probe"]["nz_modes"]
    lenses = PAPER / "config" / recipe["models"]["data"]["lenses"]["nz"]
    # the modes are deviations about the two tables
    assert table.parent == modes.parent == lenses.parent
    z, *bins = np.loadtxt(table).T
    assert len(bins) == 4
    for n in bins:
        tail = np.trapezoid(n * (z > 1.5), z) / np.trapezoid(n, z)
        assert 0.015 < tail < 0.04


def test_the_draw_of_the_blind_in_use_is_as_it_was():
    """The blind `unions` reads this file for the biases, slopes and settings of its
    shift, so an edit changes what a blinded vector hides. Another release's blind takes
    another file, and this digest changes only when that blind is retired."""
    from sp_validation import blinding

    digest = hashlib.sha256(blinding.DRAW.read_bytes()).hexdigest()
    assert digest == "45d58c0c147cfaee8c198c472d50310cb3ffa38ef6e9ba7691530fa9f98c5025"


def test_every_recorded_chain_declares_its_blind():
    outputs = yaml.safe_load((PAPER / "astra.yaml").read_text())["outputs"]
    chains = [
        step
        for o in outputs.values()
        for step in o.get("recipe", {}).get("command", "").split("&&")
        if "pipeline_3x2pt chain" in step
    ]
    assert chains and all("--blind " in step for step in chains)


def test_release_and_lsx_files_become_the_pipelines_catalogues(tmp_path):
    ten = np.arange(10)
    np.savez(tmp_path / "galaxies.npz", ra=ten, bin=ten % 4)
    np.savez(tmp_path / "lens.npz", ra=ten, dec=ten, w=ten, shell=ten)
    command = [sys.executable, str(PAPER / "unions/convert.py")]
    command += ["--galaxies", str(tmp_path / "galaxies.npz")]
    command += ["--lsx", str(tmp_path / "lens.npz"), "--out", str(tmp_path / "out")]
    subprocess.run([*command, "--blind", "toy"], check=True)
    sources = np.load(tmp_path / "out/sources.npz")
    assert str(sources["blind"]) == "toy"
    np.testing.assert_array_equal(sources["bin"], ten % 4)
    lenses = np.load(tmp_path / "out/lenses.npz")
    np.testing.assert_array_equal(lenses["bin"], ten // 2)
    refused = subprocess.run([*command, "--blind", "none"], capture_output=True)
    assert refused.returncode != 0


def test_the_depth_split_sorts_the_sky_and_not_the_galaxies(monkeypatch):
    """A limiting magnitude in each galaxy's aperture follows its brightness; the halves
    of the split are regions, whatever the galaxies in them."""
    monkeypatch.syspath_prepend(str(PAPER / "unions"))
    import healpy as hp
    from null_inputs import sky_depth

    rng = np.random.default_rng(1)
    n = 40_000
    ra, dec = rng.uniform(10, 12, n), rng.uniform(30, 32, n)
    mag, sky = rng.uniform(20, 25, n), np.where(ra > 11, 26.7, 26.4)
    rows = dict(ra=ra, dec=dec, r_depth=(sky + 0.1 * (mag - 22.5)).astype(np.float32))
    depth = sky_depth(rows)[hp.ang2pix(512, ra, dec, lonlat=True)]
    known = np.isfinite(depth) & (abs(ra - 11) > 0.2)
    assert known.mean() > 0.6
    np.testing.assert_allclose(depth[known], sky[known], atol=0.1)
    assert abs(np.corrcoef(depth[known], mag[known])[0, 1]) < 0.03


def test_sky_z_depth_classifies_regions_without_magnitude_leakage(monkeypatch):
    """Sky-pixel Subaru-z classification keeps faint z dropouts on Subaru tiles in the
    Subaru-z region so galaxy brightness never leaks into the Pan-STARRS-z side."""
    hp = pytest.importorskip("healpy")
    monkeypatch.syspath_prepend(str(PAPER / "unions"))
    from null_inputs import sky_z_depth

    rng = np.random.default_rng(17)
    n = 40_000
    ra, dec = rng.uniform(10, 13, n), rng.uniform(30, 32, n)
    mag = rng.uniform(20, 24.5, n)
    # 2/3 Subaru z (ra >= 11), 1/3 Pan-STARRS z (ra < 11); 10% faint dropouts on Subaru tiles
    true_sub = ra >= 11.0
    z_fit = (true_sub & ~((mag > 24.0) & (rng.random(n) < 0.4))).astype(np.float32)
    z_map = sky_z_depth(dict(ra=ra, dec=dec, z_depth=z_fit))
    classified = z_map[hp.ang2pix(512, ra, dec, lonlat=True)]
    interior = np.isfinite(classified) & (abs(ra - 11.0) > 0.2)
    assert interior.mean() > 0.6
    np.testing.assert_array_equal(classified[interior], true_sub[interior].astype(np.float32))
    assert abs(np.corrcoef(classified[interior], mag[interior])[0, 1]) < 0.03

    # Single-z-band sky (e.g. 100% Subaru z rehearsal) returns a constant map without NaN blowup
    all_sub = sky_z_depth(dict(ra=ra, dec=dec, z_depth=np.ones(n, np.float32)))
    vals = all_sub[hp.ang2pix(512, ra, dec, lonlat=True)]
    finite = vals[np.isfinite(vals)]
    assert len(finite) > 0 and np.all(finite == 1.0)
