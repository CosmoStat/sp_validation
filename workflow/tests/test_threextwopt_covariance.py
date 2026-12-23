"""The steps that make a 3x2pt run's covariance read what its estimator measures."""

from test_threextwopt_dag import _dry_run, _files


def test_covariance_is_of_the_runs_model_galaxies_and_random_points(toy, tmp_path):
    """A run that names its two catalogues alone, as the UNIONS run does, has its lens
    mask and random points made for it. An option left out of a command stops nothing:
    the matrix is then of the recipe's own sky, of sources without clustering or of
    lenses without random points. The one rebuilt at the run's lens biases takes the
    same options."""
    files = _files(tmp_path)
    catalogues = dict(files={k: files[k] for k in ("sources", "lenses")})
    run = dict(blind="none", model="sky", covariance_biases="first")
    plan = _dry_run(toy, tmp_path, catalogues=catalogues, **run)
    assert plan.returncode == 0, plan.stdout

    commands = [x for x in plan.stdout.splitlines() if "python -m sp_validation." in x]
    for command in commands:
        assert "survey.yaml" not in command or "--model sky" in command
    lens_mask = f"--lens-mask {tmp_path}/out/toy/lens_mask.fits"
    (masks,) = (x for x in commands if " masks " in x)
    assert f"--sources {files['sources']}" in masks and lens_mask in masks
    first, rebuilt = (x for x in commands if " covariance-real " in x)
    for command in (first, rebuilt):
        assert f"--randoms {tmp_path}/out/toy/randoms.npz" in command
        assert lens_mask in command
