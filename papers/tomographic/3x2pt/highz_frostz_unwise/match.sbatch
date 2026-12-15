#!/bin/bash
#SBATCH --job-name=hzu_match
#SBATCH --output=/project/6001537/cmurray/highz_frostz_unwise/logs/%x_%j.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
set -euo pipefail
source /project/6001537/cmurray/zsed_unions/wt/env.sh >/dev/null
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -u /project/6001537/cmurray/highz_frostz_unwise/code/02_match_spec_and_widefield.py "$@"
