"""Snakemake's ``cv_pure_eb`` rule: pure E/B modes of a concealed
integration-grid ξ± part (sp_validation.cosmo_val.derived, which a Lightcone
recipe calls from the command line)."""

from cv_runner import _unbuffer_streams, verify_outputs

from sp_validation.cosmo_val.derived import pure_eb

_unbuffer_streams()
p = snakemake.params
pure_eb(
    snakemake.input["xi_integration"],
    snakemake.input["cov_integration"],
    snakemake.output["sacc"],
    integration=p["integration"],
    reporting={key: p[key] for key in ("min_sep", "max_sep", "nbins")},
    blind=p["blind"],
    npz=snakemake.output["npz"],
)
verify_outputs(snakemake)
