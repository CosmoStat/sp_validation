"""Pair counts of one catalogue version on one ξ± grid."""

from sp_validation.pair_counts import measure

measure(
    snakemake.input.catalog,
    snakemake.output[0],
    min_sep=float(snakemake.wildcards.min_sep),
    max_sep=float(snakemake.wildcards.max_sep),
    nbins=int(snakemake.wildcards.nbins),
    num_threads=snakemake.threads,
    **snakemake.params.columns,
)
