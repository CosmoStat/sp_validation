"""Snakemake's ``cv_cosebis`` rule: COSEBIs of a concealed integration-grid ξ±
part (sp_validation.cosmo_val.derived, which a Lightcone recipe calls from the
command line)."""

from cv_runner import _unbuffer_streams, verify_outputs

from sp_validation.cosmo_val.derived import cosebis

_unbuffer_streams()
p = snakemake.params
cosebis(
    snakemake.input["xi"],
    snakemake.input["cov"],
    snakemake.output["sacc"],
    integration={key: p[key] for key in ("min_sep", "max_sep", "nbins")},
    nmodes=p["nmodes"],
    scale_cuts=p["scale_cuts"],
    fiducial=p["fiducial_scale_cut"],
    blind=p["blind"],
    npz=snakemake.output["npz"],
)
verify_outputs(snakemake)
