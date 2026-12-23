#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --job-name=lsx3d-nlshift
#SBATCH --output=/scratch/cmurray/unions_3x2pt/lsx3d/logs/%x-%j.out
source /scratch/cmurray/unions_3x2pt/spv/env.sh
cd /scratch/cmurray/unions_3x2pt/lsx3d
export NL=/scratch/cmurray/unions_3x2pt/lsx3d/nl.npz
python fisher3d.py dc2.npz nlshift_${WHICH}.json ${WHICH}
