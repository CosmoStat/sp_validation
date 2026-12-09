"""Accumulate global and optional per-true-z-bin metacalibration sums.

Reads a ShapePipe HDF5 catalogue (``final_cat_{sim}.hdf5``) or a HATS catalogue
directory together with the mask config, writes per-tile
:class:`sp_validation.response.Sums` for the global sample, and when
``z_bin_edges`` is set, matches detections to ``truth.fits`` and writes per-bin
sums alongside it.

``snakemake`` is the global Snakemake's ``script:`` directive injects.
"""

import yaml

from sp_validation.image_sims import accumulate_simulation, save_binned_sums

params = snakemake.params  # noqa: F821

with open(snakemake.input.mask) as fh:  # noqa: F821
    selection = yaml.safe_load(fh)

global_sums, bin_sums, summary = accumulate_simulation(
    params.cat_path,
    selection,
    truth_path=params.truth_path,
    z_bin_edges=params.z_bin_edges,
    z_match=params.z_match,
    max_radius_arcsec=params.max_radius_arcsec,
)
global_sums.save(snakemake.output.sums)  # noqa: F821
if params.z_bin_edges is not None:
    save_binned_sums(snakemake.output.zbins, bin_sums, summary)  # noqa: F821
