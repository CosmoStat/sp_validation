"""OneCovariance inputs for tomographic and whole-sample covariances."""

import json
from contextlib import contextmanager
from pathlib import Path

import yaml
from conftest import VERSIONS

# Bin integrals 0.5 and 0.625: not unit-normalised.
NZ_ROWS = "0.0 0.0 0.0\n0.5 1.0 0.5\n1.0 0.0 1.5\n"
UNMASKED = ['covariance={"default_masked":false,"shape_noise":"analytic"}']


def _ini(toy, tomo_suffix=""):
    # Unmasked target: no site-specific footprint needed by this test.
    grid = toy.common.xi_grids(toy.config, toy.config["fiducial"])["integration"]
    return toy.common.covariance_path(
        VERSIONS[0],
        "g",
        grid["min_sep"],
        grid["max_sep"],
        grid["nbins"],
        "",
        tomo_suffix,
        suffix=".ini",
    )


@contextmanager
def _two_bin_catalogue(toy, tomo_cov_th=True, nz_rows=NZ_ROWS):
    """The toy version as a two-bin catalogue: a 2-column n(z), cov_th.tomo."""
    nz = toy.root / "data" / "nz_SP_v0.1_A.txt"
    cat_config = toy.root / "cosmo_val" / "cat_config.yaml"
    originals = {p: p.read_text() if p.exists() else None for p in (nz, cat_config)}
    nz.write_text(nz_rows)
    entries = yaml.safe_load(originals[cat_config])
    if tomo_cov_th:
        entries[VERSIONS[0]]["cov_th"]["tomo"] = {
            "n_e": [2.0, 3.0],
            "sigma_e": [0.25, 0.35],
            "A": 7.5,
            "mask": str(toy.root / "data" / "tomo_footprint.fits"),
        }
        if isinstance(tomo_cov_th, dict):  # overrides; None drops the key
            tomo = entries[VERSIONS[0]]["cov_th"]["tomo"]
            tomo.update(tomo_cov_th)
            for key in [k for k, v in tomo_cov_th.items() if v is None]:
                tomo.pop(key)
    entries[VERSIONS[0]]["shear"]["tomo_bin_col"] = "TOM_BIN_ID"
    cat_config.write_text(yaml.safe_dump(entries))
    try:
        yield entries[VERSIONS[0]]["cov_th"]
    finally:
        for path, text in originals.items():
            if text is None:
                path.unlink(missing_ok=True)
            else:
                path.write_text(text)


def test_tomographic_catalogue_covariance_inputs(toy):
    """One multi-bin entry serves both covariances: the tomographic ini reads its
    per-bin n(z) and cov_th.tomo (with the binned sample's own area), the
    non-tomographic one the bin-summed n(z) and the whole-sample cov_th."""
    with _two_bin_catalogue(toy) as cov_th:
        texts = {}
        for suffix in ("", "_tomo"):
            target = _ini(toy, suffix)
            result = toy.snakemake(
                "-F",
                target,
                "--allowed-rules",
                "covariance_ini",
                "nz_bin_sum",
                config=UNMASKED,
            )
            assert result.returncode == 0, result.stdout
            texts[suffix] = Path(target).read_text()
    assert "zlens_file = nz_SP_v0.1_A.txt" in texts["_tomo"]
    assert "ellipticity_dispersion = 0.25, 0.35" in texts["_tomo"]
    assert "n_eff_lensing = 2.0, 3.0" in texts["_tomo"]
    assert "survey_area_lensing_in_deg2 = 7.5\n" in texts["_tomo"]
    assert f"survey_area_lensing_in_deg2 = {cov_th['A']}\n" in texts[""]
    assert f"ellipticity_dispersion = {float(cov_th['sigma_e'])!r}\n" in texts[""]
    assert f"n_eff_lensing = {float(cov_th['n_e'])!r}\n" in texts[""]
    summed = toy.cosmo_val / "nz" / f"{VERSIONS[0]}_nz_bin_sum.txt"
    assert f"zlens_file = {summed.name}" in texts[""]
    table = [
        list(map(float, line.split()))
        for line in summed.read_text().splitlines()
        if not line.startswith("#")
    ]
    assert table == [[0.0, 0.0], [0.5, 1.5], [1.0, 1.5]]


def test_tomographic_covariance_refuses_whole_sample_cov_th(toy):
    """Without cov_th.tomo, a binned entry's tomographic ini is refused rather
    than given the whole-sample n_e and sigma_e for every bin."""
    with _two_bin_catalogue(toy, tomo_cov_th=False):
        result = toy.snakemake("-n", _ini(toy, "_tomo"), config=UNMASKED)
    assert result.returncode != 0
    assert "per-bin n_e and sigma_e in cov_th.tomo" in result.stdout


def test_tomographic_area_needs_its_footprint(toy):
    """cov_th.tomo.A without cov_th.tomo.mask is refused: the area and the
    footprint OneCovariance reads would describe different samples."""
    with _two_bin_catalogue(toy, tomo_cov_th={"mask": None}):
        result = toy.snakemake("-n", _ini(toy, "_tomo"), config=UNMASKED)
    assert result.returncode != 0
    assert "sets A and mask together" in result.stdout


def test_unit_normalised_bins_refused(toy):
    """Bins that each integrate to one carry no weights; summing them is refused."""
    with _two_bin_catalogue(toy, nz_rows="0.0 0.0 0.0\n0.5 2.0 2.0\n1.0 0.0 0.0\n"):
        result = toy.snakemake(
            "-F",
            _ini(toy),
            "--allowed-rules",
            "covariance_ini",
            "nz_bin_sum",
            config=UNMASKED,
        )
    assert result.returncode != 0
    assert "weight the bins equally" in result.stdout


def test_covariance_ini_reads_survey_json_and_isolates_mask_dir(toy):
    """Without inline cov_th numbers, covariance_ini reads survey*.json beside
    the catalogue, tracks it as an input, and symlinks the footprint inside
    outdir/mask so OneCovariance never writes alms_lens.ascii into the release."""
    nz = toy.root / "data" / "nz_SP_v0.1_A.txt"
    cat_config = toy.root / "cosmo_val" / "cat_config.yaml"
    survey_json = toy.root / "data" / "survey.json"
    survey_tomo = toy.root / "data" / "survey_tomo.json"
    mask_file = toy.root / "data" / "tomo_footprint.fits"
    originals = {
        p: p.read_text() if p.exists() else None
        for p in (nz, cat_config, survey_json, survey_tomo, mask_file)
    }
    nz.write_text(NZ_ROWS)
    mask_file.write_text("placeholder")
    survey_json.write_text(
        json.dumps(
            {
                "area_deg2": 5223.4,
                "samples": {"all": {"n_eff": 6.91, "sigma_e": 0.289}},
            }
        )
    )
    survey_tomo.write_text(
        json.dumps(
            {
                "area_deg2": 4582.2,
                "full_area_deg2": 5223.4,
                "samples": {
                    "bin1": {"n_eff": 0.82, "sigma_e": 0.265},
                    "bin2": {"n_eff": 0.87, "sigma_e": 0.262},
                },
            }
        )
    )
    entries = yaml.safe_load(originals[cat_config])
    entries[VERSIONS[0]]["cov_th"] = {"tomo": {"mask": str(mask_file)}}
    entries[VERSIONS[0]]["shear"]["tomo_bin_col"] = "TOM_BIN_ID"
    cat_config.write_text(yaml.safe_dump(entries))
    try:
        grid = toy.common.xi_grids(toy.config, toy.config["fiducial"])["integration"]
        target = Path(
            toy.common.covariance_path(
                VERSIONS[0],
                "g",
                grid["min_sep"],
                grid["max_sep"],
                grid["nbins"],
                "_masked",
                "_tomo",
                suffix=".ini",
            )
        )
        result = toy.snakemake(
            "-F",
            str(target),
            "--allowed-rules",
            "covariance_ini",
            config=['covariance={"shape_noise":"analytic"}'],
        )
        assert result.returncode == 0, result.stdout
        text = target.read_text()
        assert "ellipticity_dispersion = 0.265, 0.262\n" in text
        assert "n_eff_lensing = 0.82, 0.87\n" in text
        assert "survey_area_lensing_in_deg2 = 4582.2\n" in text
        expected_mask_dir = target.parent / "mask"
        assert f"mask_directory = {expected_mask_dir}\n" in text
        assert f"mask_file_lensing = {mask_file.name}\n" in text
        linked = expected_mask_dir / mask_file.name
        assert linked.is_symlink() and linked.resolve() == mask_file.resolve()
    finally:
        for path, text in originals.items():
            if text is None:
                path.unlink(missing_ok=True)
            else:
                path.write_text(text)
