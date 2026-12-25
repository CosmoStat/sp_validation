"""Likelihood inputs from the joint n(z) realizations of :func:`nz.export_cloe_inputs`.

    python -m nz.write_modes RECIPE SACC REALISATIONS OUT [--cut first] [--no-other-fields] [--no-bias-bend] [--no-high-z-tail]

RECIPE is the survey's (``config/unions_v2_lsx.yaml``), SACC a vector with its
covariance, whose scale cut says which n(z) variations matter, and REALISATIONS the
``realisations_joint.npz`` of a calibration, lenses first. The lens
bins get the extra freedom that simulated skies call for (:mod:`nz.lens_error`, unless
``--no-lens-error``). The sources get
room for their bias to leave its power law (:mod:`nz.source_bias`), are conditioned on the
redshifts of our sources in other fields (:mod:`nz.other_fields`; ``--other-fields``
takes other files than those of ``fields/``), and get the high-redshift tail that
the calibrating spectra miss (:mod:`nz.tail`), unless ``--no-other-fields``,
``--no-bias-bend`` or ``--no-high-z-tail``. OUT receives:

- ``nz_lens.txt`` and ``nz_source.txt``: the mean n(z) on the survey's grid, for
  ``lenses.nz`` and ``sources.nz``;
- ``nz_modes.npz``: the modes about it, for ``probe.nz_modes``. They replace the
  ``delta_z`` priors of the recipe, whose prior on m stays.
"""

import argparse
from pathlib import Path

import numpy as np

from sp_validation import sacc_io
from sp_validation.cloe.probe import build_model
from sp_validation.cloe.survey import Survey

from .lens_error import widen_lenses
from .modes import compress, nz_fisher, save_modes
from .other_fields import FIELD_FILES, with_other_fields
from .source_bias import bend_source_bias
from .tail import with_high_z_tail


def main(
    recipe,
    sacc,
    realisations,
    out,
    cut="first",
    n_modes=None,
    lens_error=True,
    other_fields=FIELD_FILES,
    bias_bend=True,
    high_z_tail=True,
):
    survey = Survey.load(recipe)
    truth = survey.truth
    probe = survey.probe(correlated_priors=())
    data = sacc_io.load(sacc, blind="none")
    vector = build_model(probe, survey["cuts"][cut], data, [], truth).vector
    with np.load(realisations) as f:
        z, draws = f["z"], f["realisations"]
    lens, source = np.split(draws, [survey.n_lens], axis=1)
    if lens_error:
        lens = widen_lenses(z, lens)
    if bias_bend:
        source = bend_source_bias(z, source)
    if other_fields:
        source = with_other_fields(z, source, other_fields)
    if high_z_tail:
        source = with_high_z_tail(z, source)
    draws = np.concatenate([lens, source], axis=1)
    grid = survey.z
    on_grid = np.apply_along_axis(
        lambda n: np.interp(grid, z, n, left=0, right=0), -1, draws
    )
    on_grid /= np.trapezoid(on_grid, grid, axis=-1)[..., None]
    nodes = grid[grid < min(z[-1], 3.0)][::2]
    fisher = nz_fisher(
        vector,
        truth,
        [f.upper() for f in survey.fields],
        grid,
        nodes,
        free=[f"bias_{i}" for i in range(survey.n_lens)],
    )
    modes = compress(grid, on_grid, fisher, nodes, n_modes=n_modes)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lens, source = np.split(modes.mean, [survey.n_lens])
    for name, table in (("lens", lens), ("source", source)):
        np.savetxt(out / f"nz_{name}.txt", np.c_[grid, table.T])
    save_modes(out / "nz_modes.npz", survey.fields, modes, m_mean=[], m_cov=[[]])
    print(
        f"{modes.n_modes} modes lose chi2 {modes.chi2_left[modes.n_modes]:.3f} "
        f"of {modes.chi2_left[0]:.2f}; next {np.round(modes.eigenvalues[:20], 3)}"
    )
    return modes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("recipe")
    p.add_argument("sacc")
    p.add_argument("realisations")
    p.add_argument("out")
    p.add_argument("--cut", default="first")
    p.add_argument("--n-modes", type=int)
    p.add_argument("--no-lens-error", dest="lens_error", action="store_false")
    fields = p.add_mutually_exclusive_group()
    fields.add_argument("--other-fields", nargs="+", default=FIELD_FILES)
    fields.add_argument(
        "--no-other-fields", dest="other_fields", action="store_const", const=()
    )
    p.add_argument("--no-bias-bend", dest="bias_bend", action="store_false")
    p.add_argument("--no-high-z-tail", dest="high_z_tail", action="store_false")
    main(**vars(p.parse_args()))
