#!/bin/bash
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --job-name=lsx3d-fisher
#SBATCH --output=/scratch/cmurray/unions_3x2pt/lsx3d/logs/%x-%j.out
source /scratch/cmurray/unions_3x2pt/spv/env.sh
cd /scratch/cmurray/unions_3x2pt/lsx3d
python fisher3d.py ${DC:-dc.npz} ${OUT:-fisher.json} ${WHICH:-}
