#!/bin/bash
# Re-run the real-space path with full (Gaussian+SSC+cNG) covariance for the
# reproductions and the UNIONS exploration sweeps. Each config already carries
# covariance.model=gaussian_ssc_cng; src/realspace.py now honours it (computing
# the NG blocks on a coarse ell grid, interpolating to the fine Hankel grid, and
# projecting through the same W). Launches one srun per config in parallel.
set -u
SCI=/softs/intelpython/intelpython3-2025.0.0_71/bin/python
CONFIGS=(
  desy6like_lcdm
  kidslike_lcdm
  unions_area2450_lcdm
  lcdm_no_prior
  unions_area9800_lcdm
  unions1bin_lcdm
  lcdm_lens6_no_prior
)
for name in "${CONFIGS[@]}"; do
  srun --ntasks=1 --cpus-per-task=4 --time=01:00:00 --mem=16G \
    env PYTHONPATH=src "$SCI" src/main.py --config "configs/${name}.yaml" \
    --out "results/baseline/${name}" --realspace --no-plot \
    > "/tmp/rs_${name}.log" 2>&1 &
done
wait
echo "ALL REALSPACE FULLCOV RUNS DONE"
