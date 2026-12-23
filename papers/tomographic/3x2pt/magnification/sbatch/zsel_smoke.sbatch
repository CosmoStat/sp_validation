#!/bin/bash
#SBATCH --job-name=lsx-mag-zsel-smoke
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --output=/scratch/cmurray/unions_3x2pt/magnification/logs/%x-%j.out
set -euo pipefail
source ~/spherex-allsky/env.sh >/dev/null
export SPX_HOME=$HOME/spherex-allsky PYTHONPATH=$HOME/spherex-allsky/src:$PYTHONPATH ZM_GRID=n102
pip install --quiet --no-index --no-deps --target "$SLURM_TMPDIR/pt" torch filelock networkx mpmath sympy fsspec
export PYTHONPATH=$SLURM_TMPDIR/pt:$PYTHONPATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
D=/scratch/cmurray/unions_3x2pt/magnification; cd $D
python -u lsx_zsel_response.py pick $D/zsel 6
mkdir -p $D/zsel_smoke && python -c "import json;c=json.load(open('$D/zsel/cells.json'));c['cells']=c['cells'][:1];json.dump(c,open('$D/zsel_smoke/cells.json','w'))"
ZSEL_NROWS=3000 python -u lsx_zsel_response.py fit $D/zsel_smoke 0.01
python - <<P
import pandas as pd, glob
v=None
for f in sorted(glob.glob("$D/zsel_smoke/fits/*.parquet")):
    t=pd.read_parquet(f); print(f.split('/')[-1], len(t), t.z50.median(), t.z_ok.mean())
import json; ck=json.load(open("$D/zsel_smoke/cells.json"))["cells"][0]
v2=pd.read_parquet(f"/project/6001537/cmurray/spherex-allsky/zsed_2026-11-07/fullsky_v2/tables/{ck}.parquet",columns=["targetid","z50_L11"]).iloc[:3000]
t=pd.read_parquet(f"$D/zsel_smoke/fits/{ck}_k+0.000.parquet")
print("ids equal", (t.targetid.values==v2.targetid.values).all(), "max|dz| vs production", (t.z50-v2.z50_L11).abs().max())
P
