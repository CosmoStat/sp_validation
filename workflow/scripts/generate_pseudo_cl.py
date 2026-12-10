"""Snakemake's ``pseudo_cl`` rule: the pseudo-Cℓ of one catalogue version, as
its concealed SACC part (sp_validation.cosmo_val.cl, which a Lightcone recipe
calls from the command line)."""

from sp_validation.cosmo_val.cl import measure

p = snakemake.params  # noqa: F821 — injected by Snakemake's script: directive
measure(
    version=p["version"],
    out_path=snakemake.output.pseudo_cl,  # noqa: F821
    cat_config=p["cat_config"],
    nside=int(p["nside"]),
    npatch=int(p["npatch"]),
    cosmo_params=p.get("cosmo_params"),
    binning=p["binning"],
    nbins=int(p["nbins"]),
    power=float(p.get("power", 0.5)),
    compute_tomography=p.get("compute_tomography", False),
    cv_params=p.get("cv_params"),
)
