"""Snakemake's ``xi`` rule: ξ±(θ) of one catalogue version on one grid, as its
concealed SACC part (sp_validation.cosmo_val.xi, which a Lightcone recipe
calls from the command line)."""

from sp_validation.cosmo_val.xi import measure

p = snakemake.params  # noqa: F821 — injected by Snakemake's script: directive
measure(
    ver=p["ver"],
    min_sep=float(p["min_sep"]),
    max_sep=float(p["max_sep"]),
    nbins=int(p["nbins"]),
    npatch=int(p["npatch"]),
    cat_config=p["cat_config"],
    out=snakemake.output["sacc"],  # noqa: F821
    grid=p.get("grid", "reporting"),
    b_target=p.get("b_target", 0.01),
    compute_tomography=bool(p.get("compute_tomography", False)),
    output_dir=p["output_dir"],
    full_sample=p.get("full_sample", "every_calibrated_galaxy"),
)
