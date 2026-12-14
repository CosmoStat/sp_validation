#!/bin/bash
#SBATCH --job-name=r4w6-meas
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river4/logs/%x-%j.out
set -eo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"

BV_DIR=/project/6001537/cmurray/holiday_watershed/sp_validation/papers/tomographic/3x2pt/blinded_validation
mkdir -p /scratch/cmurray/river4_w6_tmp

if [ ! -f /scratch/cmurray/river4_w6_tmp/frostz_w6_rows.npz ]; then
  module load python/3.11 scipy-stack arrow
  python -c "
import time
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
t0 = time.time()
edges = np.array([0.20, 0.33, 0.46, 0.59, 0.72, 0.85])
shards = sorted(Path('/project/6001537/cmurray/zsed_unions/catalogue/p3_deep_akl').glob('phot_full_learnt_*.parquet'))
row_l, bin_l = [], []
for sp in shards:
    df = pq.read_table(sp, columns=['row', 'z50', 'fail', 'mref']).to_pandas()
    sel = (df['fail'] == 0) & (df['mref'] >= 17.5) & (df['mref'] <= 22.5) & (df['z50'] >= edges[0]) & (df['z50'] < edges[-1])
    df = df.loc[sel]
    row_l.append(df['row'].to_numpy(dtype=np.int64))
    bin_l.append((np.digitize(df['z50'].to_numpy(dtype=np.float32), edges) - 1).astype(np.int8))
rows, bins = np.concatenate(row_l), np.concatenate(bin_l)
np.savez('/scratch/cmurray/river4_w6_tmp/frostz_w6_rows.npz', rows=rows, bin=bins)
print(f'Extracted {len(rows):,} frostz rows in {time.time()-t0:.1f}s', flush=True)
"
  module purge
fi

/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python \
  ${BV_DIR}/wave6_bstar_and_splits_measure.py
