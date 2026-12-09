"""Accumulate per-tile metacalibration sums from an image-simulation final_cat.

Reads ``final_cat_{sim}.hdf5`` and ``config_mask.yaml`` directly through
:func:`sp_validation.sample.pipeline.accumulate_catalogue` and writes the
per-tile :class:`sp_validation.response.Sums` consumed by ``im_mbias``.

``snakemake`` is the global Snakemake's ``script:`` directive injects.
"""

import yaml

from sp_validation.sample import pipeline

with open(snakemake.input.mask) as fh:  # noqa: F821
    selection = yaml.safe_load(fh)

sums = pipeline.accumulate_catalogue(snakemake.input.cat, selection)  # noqa: F821
sums.save(snakemake.output.sums)  # noqa: F821
