import glob,json,re,numpy as np,pandas as pd
from analyse import nm
rows=[]
for f in sorted(glob.glob('out/*.parquet')):
    m=re.search(r'out/([\d.]+)_([iz])(_wt)?.parquet',f);o=pd.read_parquet(f);o['sc']=m[1];o['b']=m[2];rows.append(o)
t=pd.concat(rows);t=t[(t.G<18)&(t.off<.75)&t.bprp.between(.8,2.4)&(t.ruwe<1.2)&(t.w24>0)&(t.Cstar_3>0)]
meta=json.load(open('release_meta.json'))
for s in open('cells_pilot.txt').read().split():
    for b in 'iz':
        q=t[(t.sc==s)&(t.b==b)];print(s,b,'mine fwhm %.3f ac %.3f | release fwhm %.3f ac %.3f'%(q.fwhm.iloc[0],q.ac.iloc[0],meta[s]['psf_fwhm_arcsec'][b],meta[s]['ap_corr'][b]))
print('band, estimator: per-skycell zero point against Gaia locus: sd (robust), sd expected from star counts; star scatter')
ZP={}
for b in 'iz':
    q=t[t.b==b].copy()
    for name,fl in (('6 arcsec',q.w24),('3 arcsec',q.w12),('GAaP no ac',q.Cstar_3),('GAaP x ac (release)',q.Cstar_3*q.ac),('PSF x ac',q.Cpsf_3*q.ac),):
        y=22.5-2.5*np.log10(fl)-q.G;x=q.bprp-1.4;k=np.isfinite(y);X=np.vander(x,5)
        z=pd.Series(0.,index=q.sc.unique())
        for _ in range(8):
            r0=y-q.sc.map(z);u=k if _==0 else abs(r0-X@c)<4*nm(r0-X@c)
            c=np.linalg.lstsq(X[u],r0[u],rcond=None)[0];res=y-X@c;z=res.groupby(q.sc).median();z=z-z.median()
        d=res-q.sc.map(z);e=d.groupby(q.sc).agg(lambda v:1.25*nm(v)/len(v)**.5)
        ZP[b,name]=z;print(b,f'{name:20s} sd {z.std():.4f} (nmad {nm(z):.4f}) counting {np.sqrt((e**2).mean()):.4f} star scatter {nm(d):.4f}')
    a=np.log(q.Cstar_3*q.ac/q.w24).groupby(q.sc).median()
    print(b,'GAaP x ac over 6 arcsec: mean %.3f sd %.3f'%(a.mean(),a.std()),' corr with locus zp (mag) %.2f'%np.corrcoef(a,-ZP[b,'GAaP x ac (release)'][a.index])[0,1])
z=ZP['z','GAaP x ac (release)']-ZP['i','GAaP x ac (release)'];w=ZP['z','6 arcsec']-ZP['i','6 arcsec'];print('i-z colour zero point sd: release %.4f, 6 arcsec %.4f'%(z.std(),w.std()),len(z))
# proposed fix: calibrate GAaP itself on half of the stars, test on the other half
for b in 'iz':
    q=t[t.b==b];r=np.log(q.w24/q.Cstar_3);h=q.half==0
    d=(r[h].groupby(q.sc[h]).median()-r[~h].groupby(q.sc[~h]).median());print(b,'new correction, half against half: sd of one half %.4f'%(d.std()/2**.5))
