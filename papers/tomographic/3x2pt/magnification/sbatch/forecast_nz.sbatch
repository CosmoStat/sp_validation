#!/bin/bash
#SBATCH --job-name=lsx-mag-nz
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=240G
#SBATCH --output=/scratch/cmurray/unions_3x2pt/magnification/logs/%x-%j.out
# The magnification forecast again, with the release's measured lens n(z) (lsx_lens_nz.py). Gaussian covariance.
set -euo pipefail
source /scratch/cmurray/unions_3x2pt/spv/env.sh
D=/scratch/cmurray/unions_3x2pt/magnification; O=$D/forecast_nz; F="python -m sp_validation.cloe.forecast"; cd $D
mkdir -p $O
python lsx_lens_nz.py lsx_bin_slopes.json $O/lsx_lens_nz.txt
python forecast_mag.py recipes lsx_bin_slopes.json $O $O/lsx_lens_nz.txt
cp forecast/lsx/masks.npz $O/lsx/ && cp -r forecast/lsx/couplings $O/lsx/   # masks and NaMaster couplings do not depend on n(z)
$F spectra $O/lsx/recipe.yaml $O/lsx
$F spectra $O/c0/recipe.yaml $O/c0
$F covariance $O/lsx/recipe.yaml $O/lsx --processes 32
python forecast_mag.py sacc_gauss $O
python forecast_mag.py deltas $O forecast_gauss.sacc
python forecast_mag.py fishers $O forecast_gauss.sacc
MAG_CUT=first_x python forecast_mag.py deltas $O forecast_gauss.sacc
MAG_CUT=first_x python forecast_mag.py fishers $O forecast_gauss.sacc
touch $O/NZ_DONE
