from core import *
for tag,sc in (('0.3_3',(.3,3)),('1_5',(1,5))):
    d=load(tag)
    for t in TR:
        for tr in TR[t]:
            q=d[(d.tomo_bin==t)&(d.tracer==tr)].sort_values('redshift');z=q.redshift.values
            v=q.npz_bs_bp.values.astype(float);rel=q.npz_bs_bp_mag.values.astype(float);e=q.npz_bs_bp_err.values.astype(float)
            mine=np.linalg.solve(matrix(z,tr,t,sc),v)
            print(tag,t,f'{tr:10s} rms released change {np.std(rel-v):.5f}  rms(mine-released) {np.std(mine-rel):.5f}  corr {np.corrcoef(mine-v,rel-v)[0,1]:.4f} slope {np.sum((mine-v)*(rel-v))/np.sum((rel-v)**2):.3f} median err {np.median(e):.3f}')
