"""Snakemake's ``assemble_sacc`` rule: the terminal ``{version}.sacc`` from its
parts (sp_validation.cosmo_val.assemble, which a Lightcone recipe calls from
the command line)."""

from sp_validation.cosmo_val.assemble import CANONICAL, assemble_sacc

p, inputs = snakemake.params, snakemake.input  # noqa: F821
assemble_sacc(
    version=p["version"],
    part_paths={name: inputs.get(name) for name in CANONICAL},
    out_path=str(snakemake.output[0]),  # noqa: F821
    blind=p["blind"],
    expected=list(p["expected"]),
    xi_cov=inputs.get("xi_cov"),
    pseudo_cl_cov=inputs.get("pseudo_cl_cov"),
)
