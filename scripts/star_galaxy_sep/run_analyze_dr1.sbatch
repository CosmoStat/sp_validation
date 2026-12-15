#!/bin/bash
#SBATCH --job-name=unions-x-dr1
#SBATCH --time=0:45:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=/project/6001537/cmurray/euclid_dr1_sg_validation/logs/%x-%j.out
set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.11.5 arrow/23.0.1
source /project/6001537/cmurray/des_y6_redo/image_patch/.venv/bin/activate
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -u /project/6001537/cmurray/euclid_dr1_sg_validation/scripts/analyze_unions_vs_euclid_dr1.py
python -u /project/6001537/cmurray/euclid_dr1_sg_validation/scripts/prep_dr1_exposure_truth.py
