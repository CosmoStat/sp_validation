#!/bin/bash
#SBATCH --job-name=edfn-euclid-xmatch
#SBATCH --time=0:30:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=/project/6001537/cmurray/sharp_seeing_sg_sep/logs/%x-%j.out
set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.11.5 arrow/23.0.1
source /project/6001537/cmurray/des_y6_redo/image_patch/.venv/bin/activate
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python /project/6001537/cmurray/sharp_seeing_sg_sep/scripts/analyze_edfn_euclid.py
