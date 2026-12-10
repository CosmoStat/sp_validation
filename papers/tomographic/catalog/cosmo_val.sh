#!/usr/bin/env bash
# Build one product of the v2.0.0 cosmology-validation suite with the shared
# Snakemake workflow and copy it to an ASTRA output.
#
#     cosmo_val.sh <product, relative to the run directory> <output> [snakemake args]
#
# Snakemake runs on the host and wraps each job in the sp_validation container,
# so call this outside the container. Every product of one run directory
# (COSMO_VAL_RUN, default: run/ beside this script) shares Snakemake's cache.
# Jobs run locally on the allocation's cores (SLURM_CPUS_PER_TASK).
# With -n among the snakemake arguments nothing is built or copied.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(git -C "$here" rev-parse --show-toplevel)
run=$(realpath -m "${COSMO_VAL_RUN:-$here/run}")
product=$1
output=$2
shift 2
export PYTHONUNBUFFERED=1 COSMO_VAL=$run/cosmo_val COSMO_INFERENCE=$run/cosmo_inference
snakemake --profile "$repo/workflow/profiles/default" -s "$repo/workflow/Snakefile" \
    --directory "$repo" --cores "${SLURM_CPUS_PER_TASK:-1}" "$run/$product" "$@" \
    --configfile "$repo/cosmo_val/config/v2.0.0.yaml"
[[ " $* " == *" -n "* ]] || cp "$run/$product" "$output"
