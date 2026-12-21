"""Rule cv_summarize_bmodes: collect B-mode PTEs across all statistics."""

import json

from cv_runner import _unbuffer_streams, verify_outputs

from sp_validation.cosmo_val.diagnostics import summarize_bmodes

_unbuffer_streams()
p = snakemake.params
summary = summarize_bmodes(
    p["versions"],
    p["blinds"],
    snakemake.input["pure_eb"],
    snakemake.input["cosebis"],
    p["fiducial_scale_cut"],
    pseudo_cl_paths=snakemake.input["pseudo_cl"],
    pseudo_cl_cov_paths=snakemake.input["pseudo_cl_cov"],
    include_pseudo_cl=p["include_pseudo_cl"],
)
with open(snakemake.output["summary_json"], "w") as f:
    json.dump(summary, f, indent=2, default=str)

verify_outputs(snakemake)
