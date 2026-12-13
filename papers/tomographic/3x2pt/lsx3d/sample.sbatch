#!/bin/bash
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --job-name=lsx3d-post
#SBATCH --output=/scratch/cmurray/unions_3x2pt/lsx3d/logs/%x-%j.out
# SAMPLE=<truths> WHICH=<config> TAG=<name> [FOG=1] [PSCALE=..] [NWARM NSAMP NCHAIN] sbatch-fair sample.sbatch
source /scratch/cmurray/unions_3x2pt/spv/env.sh
cd /scratch/cmurray/unions_3x2pt/lsx3d
export XLA_FLAGS=--xla_force_host_platform_device_count=4
export NL=/scratch/cmurray/unions_3x2pt/lsx3d/${NLFILE:-nl3.npz} CHAINS=/scratch/cmurray/unions_3x2pt/lsx3d/post/${TAG}
mkdir -p post
python fisher3d.py dc2.npz post/${TAG}.json ${WHICH}
