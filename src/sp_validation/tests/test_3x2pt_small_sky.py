"""Two small Narcissus skies through the 3x2pt workflow itself, catalogues to
posterior, in harmonic and real space.

Two lens and two source bins on a polar cap, at low resolution and with a short
chain: minutes on a few cores. The rules run as launched for a survey
(``workflow/threextwopt/Snakefile``), so a step whose command line, file layout
or row order no longer matches its neighbours' fails here. Each vector must be a
plausible draw of its own covariance about the input theory, and each chain must
hold the input S8 and Omega_m.

It needs Snakemake on the path beside the image's Python; CI installs it with
``uv tool install snakemake``. ``SMALL_SKY_CORES`` sets the cores (default 4).
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
STAR_SHAPES = ("e1", "e2", "de1", "de2")
CORES = os.environ.get("SMALL_SKY_CORES", "4")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not shutil.which("snakemake"), reason="needs snakemake"),
]


def _recipe(tmp):
    """The recipe of a small survey, its input files written beside it."""
    import healpy as hp

    theta, _ = hp.pix2ang(64, np.arange(hp.nside2npix(64)))
    cap = (theta < np.radians(50)).astype(np.float32)
    hp.write_map(tmp / "footprint.fits", cap, dtype=np.float32)
    area = float(cap.mean() * 4 * np.pi * np.degrees(1) ** 2)
    z = np.arange(0.0, 2.0, 0.01)

    def bins(*peaks):
        return np.column_stack(
            [z, *(np.exp(-0.5 * ((z - m) / s) ** 2) * (z < 1.55) for m, s in peaks)]
        )

    np.savetxt(tmp / "nz_lens.txt", bins((0.35, 0.08), (0.75, 0.08)))
    np.savetxt(tmp / "nz_source.txt", bins((0.6, 0.12), (1.0, 0.12)))
    sample = dict(n_eff=0.03, sigma_e_per_component=0.05)
    (tmp / "survey.json").write_text(
        json.dumps(dict(samples=dict(bin1=sample, bin2=sample)))
    )
    pairs = [[0, 0], [0, 1], [1, 1]]
    flat = {
        "logA": (1.609, 3.664),
        "omch2": (0.085, 0.2),
        "h": (0.4, 0.91),
        "HMCode_logT_AGN": (7.3, 8.5),
        "eta_IA": (-5.0, 5.0),
    }
    norm = {"ombh2": (0.022, 0.00055), "n_s": (0.96, 0.042), "A_IA": (0.83, 0.78)}
    recipe = dict(
        nside=64,
        lmax=160,
        bands=dict(ell_min=10, ell_max=150, n=5),
        theta=dict(min_arcmin=80.0, max_arcmin=500.0, nbins=5),
        z_grid=[0.005, 1.995, 0.01],
        sources=dict(
            nz=str(tmp / "nz_source.txt"),
            survey=str(tmp / "survey.json"),
            footprint=str(tmp / "footprint.fits"),
        ),
        lenses=dict(
            count=200_000,
            area_deg2=area,
            footprint=str(tmp / "footprint.fits"),
            nz=str(tmp / "nz_lens.txt"),
            bias=[1.2, 1.5],
            fractions=[1.0, 1.0],
            mag_slope=0.4,
        ),
        mock=dict(
            nside=64,
            randoms_per_lens=4,
            # fine enough for the lens bins: a shell as wide as a bin smears its w
            znodes=np.linspace(0.0, 1.6, 33).tolist(),
        ),
        cosmology=dict(
            logA=3.044,
            omch2=0.12,
            ombh2=0.022,
            h=0.67,
            n_s=0.96,
            HMCode_logT_AGN=7.7,
            m_nu=0.06,
            A_IA=0.83,
            eta_IA=0.0,
        ),
        probe=dict(
            engine="cosmopower_mead2020_feedback", ia_z_pivot=0.62, magnification=True
        ),
        priors=dict(
            cosmology={
                **{k: dict(dist="flat", min=a, max=b) for k, (a, b) in flat.items()},
                **{k: dict(dist="norm", loc=a, scale=b) for k, (a, b) in norm.items()},
            },
            lenses={
                "bias_{i}": dict(dist="flat", min=0.5, max=3.0),
                "delta_z_G_{i}": dict(dist="norm", loc=0.0, scale=0.008),
                "mag_slope_{i}": dict(dist="norm", loc=0.4, scale=0.2),
            },
            sources={
                "delta_z_L_{i}": dict(dist="norm", loc=0.0, scale=0.024),
                "m_{i}": dict(dist="norm", loc=0.0, scale=0.01),
            },
        ),
        cuts=dict(
            first=dict(
                shear=[10, 150],
                lens_ell_min=10,
                lens_k_max=dict(GG=0.2, GL=0.2),
                lens_source_pairs=pairs,
            )
        ),
        real_cuts=dict(
            first=dict(
                xi_plus=[80.0, 500.0],
                xi_minus=[80.0, 500.0],
                gammat=[80.0, 500.0],
                w=[80.0, 500.0],
                lens_r_min=dict(GG=8.0, GL=8.0),
                lens_autos_only=True,
                lens_source_pairs=pairs,
            )
        ),
    )
    path = tmp / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe))
    return path


def _as_variation(path):
    """The recipe at ``path`` with its sources in the variation ``sky``, and a decoy
    in their place: the two n(z) swapped. A step of the run that does not follow the
    run's ``model`` predicts or labels the wrong bins."""
    recipe = yaml.safe_load(path.read_text())
    table = np.loadtxt(recipe["sources"]["nz"])
    decoy = path.parent / "nz_decoy.txt"
    np.savetxt(decoy, table[:, [0, 2, 1]])
    recipe["releases"] = dict(
        sky=recipe["sources"], decoy=dict(recipe["sources"], nz=str(decoy))
    )
    recipe["sources"] = dict(release="decoy")
    recipe["models"] = dict(sky=dict(sources=dict(release="sky")))
    path.write_text(yaml.safe_dump(recipe))
    return path


def _launch(tmp, name, run):
    """The workflow to the end of ``run``, under ``<tmp>/out/<name>``."""
    config = tmp / f"{name}.yaml"
    block = dict(output_dir=str(tmp / "out"), runs={name: run})
    config.write_text(yaml.safe_dump(dict(threextwopt=block)))
    done = subprocess.run(
        ["snakemake", "--cores", CORES, "--workflow-profile", "none", "--notemp"]
        + ["-s", str(REPO / "workflow/threextwopt/Snakefile"), "threextwopt"]
        + ["--configfile", str(config), "--show-failed-logs"],
        cwd=tmp,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert done.returncode == 0, done.stdout[-6000:]


def test_small_sky_from_catalogues_to_posterior(tmp_path):
    import healpy as hp

    from sp_validation import null_tests_3x2pt, sacc_io
    from sp_validation.cloe.covariance import real_space_operators
    from sp_validation.cloe.survey import Survey
    from sp_validation.pipeline_3x2pt import measured_windows

    recipe = _as_variation(_recipe(tmp_path))
    rng = np.random.default_rng(1)
    stars = dict(ra=360 * rng.random(3000), dec=90 - 45 * rng.random(3000) ** 0.5)
    stars.update({k: 0.03 * rng.standard_normal(3000) for k in STAR_SHAPES})
    np.savez(tmp_path / "stars.npz", **stars)
    hp.write_map(tmp_path / "depth.fits", rng.random(hp.nside2npix(8)))
    run = dict(
        survey=str(recipe),
        nulls=dict(
            stars=str(tmp_path / "stars.npz"),
            maps=dict(depth=str(tmp_path / "depth.fits")),
        ),
        blind="none",
        model="sky",
        catalogues=dict(narcissus=dict(seeds="1:2")),
        chains=dict(
            harmonic=dict(space="harmonic"), real=dict(space="real", xi_lmax=160)
        ),
        chain=dict(n_eff=300, n_live=300),
    )
    _launch(tmp_path, "small", run)

    survey = Survey.load(recipe, "sky")
    out = tmp_path / "out/small"
    cl = np.load(out / "spectra.npz")["cl"]
    s8 = {k: float(np.load(out / "spectra.npz")[k]) for k in ("S8", "Omega_m")}
    row = {pair: k for k, pair in enumerate(survey.pairs)}
    ops = real_space_operators(survey)
    for space in ("harmonic", "real"):
        s = sacc_io.load(out / f"1/{space}/vector.sacc", blind="none")
        if space == "harmonic":
            model = np.einsum("pbl,pl->pb", measured_windows(survey, s), cl)
        else:
            model = [ops[st] @ cl[row[a, b]] for _, st, a, b in survey.real_blocks]
        for i in range(survey.n_source):
            np.testing.assert_allclose(s.tracers[f"source_{i}"].nz, survey.nz[f"l{i}"])
        x = s.mean - np.ravel(model)
        chi2 = x @ np.linalg.solve(s.covariance.dense, x)
        sigma = (chi2 - len(x)) / np.sqrt(2 * len(x))
        summary = json.loads((out / f"1/{space}/summary.json").read_text())["chain"]
        print(space, f"chi2 {chi2:.1f} of {len(x)}", summary, s8)
        assert abs(sigma) < 4, (space, chi2, len(x))
        for name, value in s8.items():
            mean, sd = summary[name]
            assert abs(mean - value) < 4 * sd, (space, name, mean, sd, value)
        score = json.loads((out / f"recovery_{space}.json").read_text())
        assert score["n_seed"] == 2
        ensemble = json.loads((out / f"vectors_{space}.json").read_text())
        assert np.isclose(ensemble["all"]["chi2"][0], chi2)
        assert 0 < ensemble["cut"]["points"] <= len(x)
        print({k: ensemble["all"][k] for k in ("scatter", "mean_theory", "mean_mock")})
    # two skies are too few to rank; that every test was measured is what shows here
    assert "fewer" in json.loads((out / "nulls.json").read_text())["note"]
    tests, _ = null_tests_3x2pt.read([out / "1", out / "2"])
    names = {name for name, x in tests.items() if np.isfinite(x).all()}
    assert {
        "harmonic/BB",
        "real/cross_shear",
        "catalogue/density_against_depth",
    } <= names
    assert {"catalogue/shear_x_psf", "catalogue/shear_around_stars"} <= names
    _check_blind(survey, recipe, out, tmp_path, run)


def _check_blind(survey, recipe, out, tmp_path, run):
    """The same sky as catalogue files declared to a throwaway blind, the route of real
    data: it cannot be measured without that blind, and through the workflow with it the
    vectors leave stamped and shifted (clustering too unless the record holds it fixed),
    the chains' S8 moves by the hidden shift, and no summary tells where to."""
    from sp_validation import blinding, measure_3x2pt, pipeline_3x2pt, sacc_io
    from sp_validation.cloe.theory import normalize_cosmology

    blind = blinding.init("toy", dict(paths=dict(blinds=str(tmp_path / "blinds"))))
    sky = measure_3x2pt.load(out / "1/sources.npz")
    np.savez(tmp_path / "declared.npz", **dict(sky, blind="toy"))
    del sky["blind"]
    np.savez(tmp_path / "undeclared.npz", **sky)
    files = dict(
        lenses=out / "1/lenses.npz",
        randoms=out / "randoms.npz",
        lens_mask=out / "lens_mask.fits",
    )
    files = {k: str(v) for k, v in files.items()}
    for sources, name in (
        ("declared.npz", "none"),
        ("undeclared.npz", "none"),
        ("undeclared.npz", blind.path),
    ):
        path = tmp_path / "refused.sacc"
        args = [str(recipe), "--model", "sky", "--sources", str(tmp_path / sources)]
        for k, v in files.items():
            args += [f"--{k.replace('_', '-')}", v]
        args += ["--space", "real", "--out", str(path), "--blind", str(name)]
        with pytest.raises(ValueError, match="declares blind"):
            measure_3x2pt.main([*args, "--threads", CORES])
        assert not path.exists()

    # biases fitted to clustering that a blind moved would carry its shift
    moving = tmp_path / "moving.blind.json"
    moving.write_text(json.dumps(dict(blind.record(), clustering="shifted")))
    args = ["lens-biases", str(recipe), "--sacc", str(out / "1/real/vector.sacc")]
    args += ["--cut", "first", "--out", str(tmp_path / "refused.json")]
    with pytest.raises(ValueError, match="shifts the clustering"):
        pipeline_3x2pt.main([*args, "--blind", str(moving)])

    files["sources"] = str(tmp_path / "declared.npz")
    run = {k: v for k, v in run.items() if k != "nulls"}
    run.update(blind=str(blind.path), catalogues=dict(files=files))
    run.update(covariance_biases="first")
    _launch(tmp_path, "blinded", run)
    hidden, reference = (
        normalize_cosmology(p)["S8"]
        for p in (blinding.hidden(blind.record()), blind.record()["reference"])
    )
    fixed = blind.record()["clustering"] == "fixed"
    for space in ("harmonic", "real"):
        here = tmp_path / f"out/blinded/data-toy/{space}"
        bare = sacc_io.load(out / f"1/{space}/vector.sacc", blind="none")
        shift = sacc_io.load(here / "vector.sacc", blind="toy").mean - bare.mean
        expected = blinding.conceal(bare, blind).mean - bare.mean
        np.testing.assert_allclose(shift, expected, rtol=1e-3, atol=1e-9)
        blocks = (
            [a[0] == b[0] == "g" for a, b in survey.pairs]
            if space == "harmonic"
            else [stat == "w" for _, stat, _, _ in survey.real_blocks]
        )
        for moved, clustering in zip((shift != 0).reshape(len(blocks), -1), blocks):
            assert not moved.any() if clustering and fixed else moved.any()
        # the chain fits the same vector, its covariance at the measured lens biases
        measured = sacc_io.load(here / "vector.sacc", blind=blind)
        rebuilt = sacc_io.load(here / "vector_new_covariance.sacc", blind=blind)
        np.testing.assert_array_equal(rebuilt.mean, measured.mean)
        biases = json.loads((here / "lens_biases.json").read_text())
        assert json.loads(rebuilt.metadata["covariance_at"]) == biases
        ratio = np.array(list(biases.values())) / survey["lenses"]["bias"]
        np.testing.assert_allclose(ratio, 1, atol=0.15)
        errors = [np.sqrt(np.diag(v.covariance.dense)) for v in (rebuilt, measured)]
        assert not np.array_equal(*errors)
        np.testing.assert_allclose(*errors, rtol=0.3)
        nulls = measure_3x2pt.load(out / f"1/{space}/nulls.npz")
        for name, x in measure_3x2pt.load(here / "nulls.npz").items():
            np.testing.assert_allclose(
                x, nulls[name], rtol=1e-6, atol=1e-12, err_msg=name
            )

        summary = json.loads((here / "summary.json").read_text())["chain"]
        assert summary["blind"] == "toy"
        assert all(summary[k][0] is None for k in ("S8", "sigma8", "Omega_m"))
        mean = {}
        for name, path in (("bare", out / f"1/{space}"), ("blinded", here)):
            d = np.load(path / "chain.npz")
            columns = list(map(str, d["columns"]))
            w = np.exp(d["samples"][:, columns.index("logweight")])
            mean[name] = np.average(d["samples"][:, columns.index("S8")], weights=w)
        moved = mean["blinded"] - mean["bare"]
        print(space, f"S8 moved by {moved:.4f}, hidden {hidden - reference:.4f}")
        assert abs(moved - (hidden - reference)) < 0.7 * summary["S8"][1]
