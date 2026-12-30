#!/bin/bash
# ShapePipe on real images before anything is injected: uninjected.sh SP OUT [sp arguments].
# OUT holds run.yaml, with `clean: false`, and gets the run's products and in kept/ the files
# that the injection reads and ShapePipe does not publish: headers-<exposure>.npy, each
# exposure's WCS refined on Gaia, and <tile>/hsc_{g,z}.pkl, its prepared Subaru coadds.
set -euo pipefail
sp=$1 out=$2
shift 2
ulimit -Su hard
unset PYTHONPATH APPTAINERENV_PYTHONPATH
scratch=${SLURM_TMPDIR:-/scratch/$USER/${SLURM_JOB_ID:-}}
mkdir -p "$scratch"
SLURM_TMPDIR=$(mktemp -d "$scratch/uninjected-XXXXXX")
export SLURM_TMPDIR
trap 'rm -rf "$SLURM_TMPDIR"' EXIT
"$sp" run -c "$out/run.yaml" "$@"
mkdir -p "$out/kept"
find "$SLURM_TMPDIR" -name 'headers-*.npy' -path '*/exp/*' -exec cp {} "$out/kept/" \;
find "$SLURM_TMPDIR" -name 'hsc_[gz].pkl' -path '*/tiles/*' | while read -r pkl; do
    tile=${pkl#*/tiles/*/}
    mkdir -p "$out/kept/${tile%%/*}"
    cp "$pkl" "$out/kept/${tile%%/*}/"
done
