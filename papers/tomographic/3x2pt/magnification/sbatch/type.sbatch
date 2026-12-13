#!/bin/bash
#SBATCH --job-name=lsx-mag-type
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --output=/scratch/cmurray/unions_3x2pt/magnification/logs/%x-%j.out
# TYPE != PSF response: k_t from noiseless Tractor fits in the DR10 container, then the margin density from 1500 Tractor brick catalogues.
set -euo pipefail
D=/scratch/cmurray/unions_3x2pt/magnification; cd $D
module load apptainer/1.3.5 >/dev/null 2>&1
export APPTAINERENV_OMP_NUM_THREADS=1
[ -f $D/type_xslope.json ] || apptainer exec --cleanenv -B /scratch/cmurray --pwd $D /project/6001537/cmurray/tractor_sims/containers/legacypipe_DR10.0.1.sif python -u type_xslope.py $D/type_xslope.json
source ~/spherex-allsky/env.sh >/dev/null
python -u lsx_type_response.py $D/lsx_type_response.json 1500 $D/type_xslope.json
