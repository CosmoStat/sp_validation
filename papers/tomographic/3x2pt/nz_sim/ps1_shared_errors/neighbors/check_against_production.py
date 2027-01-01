"""prod.py SKYCELL: the production function itself on the same seeds, to check that fake.py measures what the release measures."""
import sys; from pathlib import Path; import numpy as np, pandas as pd, pyarrow as pa
sys.path.insert(0, '../run23/repo/ps1_forced_photometry'); import ps1_tractor_jax as P
P.forced_chunk_for = lambda S, K, B=3, budget=0: 128
s = sys.argv[1]; p, k = map(int, s.split('.')); r = pd.read_parquet(f'out/real_{s}.parquet'); n = len(r); t = r.L_type.str.strip()
ns = np.where(t == 'DEV', 4., np.where(t == 'SER', np.clip(r.L_sersic.fillna(1.), .5, 6), 1.)); g = r.L_gaia_phot_g_mean_mag.fillna(0)
star = r.pt & (((g > 15) & (g < 19.5)) | ((r.mr > 15.5) & (r.mr < 19.5)))
T = pa.table(dict(source_id=np.arange(n), ra=r.L_ra.values, dec=r.L_dec.values, primary_skycell=[s] * n, mag_r=r.mr.values, re_pix=r.re.values, sersic_n=ns.astype('f4'),
    g1=r.L_shape_e1.fillna(0).values, g2=r.L_shape_e2.fillna(0).values, is_point=r.pt.values, is_psf_star=star.values, seed_flags=np.zeros(n, np.int32)))
print(P.process_skycell(p, k, T, Path(f'fits/{s}'), Path(f'out/prod_{s}.parquet'), delete_fits=False))
q = pd.read_parquet(f'out/prod_{s}.parquet')
for b in 'iz': d = (q[f'gaap_flux_{b}'].values - r[f'gaap_{b}'].values) * np.sqrt(q[f'gaap_ivar_{b}'].values); print(b, 'difference in sigma, percentiles 1 50 99 and max', np.round(np.nanpercentile(d, [1, 50, 99]), 4), np.nanmax(np.abs(d)))
