#!/bin/bash
#SBATCH --job-name=lsx-mag-gauss
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=/scratch/cmurray/unions_3x2pt/magnification/logs/%x-%j.out
# Gaussian-covariance-only analysis on the products of job 28952454 (which stalled in SSC).
set -euo pipefail
source /scratch/cmurray/unions_3x2pt/spv/env.sh
D=/scratch/cmurray/unions_3x2pt/magnification; O=$D/forecast; cd $D
python forecast_mag.py sacc_gauss $O
python -m sp_validation.cloe.forecast fisher $O/lsx/recipe.yaml $O/lsx first --sacc $O/lsx/forecast_gauss.sacc
python forecast_mag.py deltas $O forecast_gauss.sacc
python forecast_mag.py fishers $O forecast_gauss.sacc
touch $O/GAUSS_DONE
