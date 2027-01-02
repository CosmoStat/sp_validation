#!/bin/bash
#SBATCH --job-name=ladder-priors
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/scratch/cmurray/unions_3x2pt/ladder/logs/%x-%j.out
set -euo pipefail
source /scratch/cmurray/unions_3x2pt/spv/env.sh
L=/scratch/cmurray/unions_3x2pt/ladder
python $L/prior_ladder.py /scratch/cmurray/unions_3x2pt/magnification/forecast/lsx $L/nz_mean_errors.json $L/prior_ladder.json
