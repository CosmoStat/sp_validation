#!/bin/bash
#SBATCH --job-name=r2-nz-cal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:35:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river2/logs/%x-%j.out
set -eo pipefail
module load python/3.11 scipy-stack arrow
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
python3 /project/6001537/cmurray/holiday_watershed/river2/lens_nz_calibration.py
