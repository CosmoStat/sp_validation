#!/bin/bash
#SBATCH --job-name=lsx-mag-forecast
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=240G
#SBATCH --output=/scratch/cmurray/unions_3x2pt/magnification/logs/%x-%j.out
# The UNIONS v2 x LSx forecast with the LSx magnification slopes (forecast_mag.py).
set -euo pipefail
source /scratch/cmurray/unions_3x2pt/spv/env.sh
D=/scratch/cmurray/unions_3x2pt/magnification
O=$D/forecast
F="python -m sp_validation.cloe.forecast"
cd $D
python forecast_mag.py recipes lsx_bin_slopes.json $O
$F masks $O/lsx/recipe.yaml $O/lsx
$F spectra $O/lsx/recipe.yaml $O/lsx
$F spectra $O/c0/recipe.yaml $O/c0
$F covariance $O/lsx/recipe.yaml $O/lsx --processes 32
$F ssc $O/lsx/recipe.yaml $O/lsx --processes 32
$F sacc $O/lsx/recipe.yaml $O/lsx
$F fisher $O/lsx/recipe.yaml $O/lsx first        # sp_validation's own Fisher, measured priors
python forecast_mag.py deltas $O
python forecast_mag.py fishers $O
