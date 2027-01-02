"""Are the published per-point errors of the HSC x DESI release the size of the actual scatter? Use redshifts where a bin holds almost no galaxies,
and neighbor differences (x[i]-2x[i+1]+x[i+2])/sqrt6, which remove any smooth signal."""
import sys; sys.path.insert(0,'..'); from core import *
from scipy.stats import chi2
for tag in('0.3_3','1_5'):
    d=load(tag)
    for col in('npz_bs_bp','npz_bs_bp_mag'):
        o=[]
        for t,tr,lo,hi in((2,'QSO',1.25,3),(3,'QSO',1.6,3),(4,'QSO',1.85,3)):
            q=d[(d.tomo_bin==t)&(d.tracer==tr)&(d.redshift>lo)&(d.redshift<hi)].sort_values('redshift');v,e=q[col].values.astype(float),q[col+'_err'].values.astype(float)
            m=np.sum(v/e**2)/np.sum(1/e**2);c0=np.sum((v-m)**2/e**2);n=len(v)-1
            s=(v[:-2]-2*v[1:-1]+v[2:])/np.sqrt(e[:-2]**2+4*e[1:-1]**2+e[2:]**2);r=(v-m)/e;ac=np.sum(r[1:]*r[:-1])/np.sum(r*r)
            o.append(f'bin {t}: chi2 {c0:.1f}/{n} (p={chi2.cdf(c0,n):.1e}) error ratio {np.sqrt(c0/n):.2f}, from neighbors {np.sqrt(np.mean(s**2)):.2f}, lag-1 corr {ac:+.2f}')
        print(tag,col,*o,sep='\n   ')
