"""Snakemake's ``cv_bmode_ptes_tomo`` rule: the B-mode null tests of a
tomographic data vector (sp_validation.cosmo_val.bmode_ptes, which a Lightcone
recipe calls from the command line)."""

import json
from pathlib import Path

from sp_validation import sacc_io
from sp_validation.cosmo_val.bmode_ptes import ptes

p = snakemake.params  # noqa: F821 — injected by Snakemake's script: directive
table = ptes(
    sacc_io.load(snakemake.input.sacc),  # noqa: F821
    p["reporting"],
    p["scale_cut"],
    p["ell_range"],
)
Path(snakemake.output.ptes).write_text(json.dumps(table, indent=1) + "\n")  # noqa: F821
