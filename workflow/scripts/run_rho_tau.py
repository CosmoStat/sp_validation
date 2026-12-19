"""Snakemake's ``rho_tau_stats`` rules: ρ/τ for one catalogue version, as FITS
tables and a SACC part (sp_validation.cosmo_val.rho_tau, which a Lightcone
recipe calls from the command line)."""

from cv_runner import _unbuffer_streams, verify_outputs

from sp_validation.cosmo_val.rho_tau import measure

_unbuffer_streams()
p = snakemake.params
measure(
    p["ver"],
    p["min_sep"],
    p["max_sep"],
    p["nbins"],
    p["npatch"],
    cat_config=p["cat_config"],
    output_dir=p["output_dir"],
    cov_estimate_method=p.get("cov_estimate_method", "th"),
    b_target=p.get("b_target", 0.01),
    compute_tomography=p.get("compute_tomography", False),
    cv_params=p.get("cv_params"),
)
verify_outputs(snakemake)
