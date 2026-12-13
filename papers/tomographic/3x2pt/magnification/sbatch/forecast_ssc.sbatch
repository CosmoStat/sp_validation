#!/bin/bash
#SBATCH --job-name=lsx-mag-ssc
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=/scratch/cmurray/unions_3x2pt/magnification/logs/%x-%j.out
# SSC single-process (the 32-worker pool stalled after JAX was imported), then the full analysis.
set -euo pipefail
export OMP_NUM_THREADS=1   # pyccl OpenMP in the parent deadlocks the forked SSC pool otherwise
source /scratch/cmurray/unions_3x2pt/spv/env.sh
D=/scratch/cmurray/unions_3x2pt/magnification; O=$D/forecast; F="python -m sp_validation.cloe.forecast"; cd $D
$F ssc $O/lsx/recipe.yaml $O/lsx --processes 32
$F sacc $O/lsx/recipe.yaml $O/lsx
$F fisher $O/lsx/recipe.yaml $O/lsx first
python forecast_mag.py deltas $O
python forecast_mag.py fishers $O
touch $O/SSC_DONE
