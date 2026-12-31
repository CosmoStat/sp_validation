"""Correct aperture fluxes for the local PSF size (DR9 psfsize maps). Updates the ap_ files once. Usage: psf_correction.py BRICK [...]"""
import sys,numpy as np,pandas as pd
from astropy.io import fits
PX=.262
for b in sys.argv[1:]:
    for k in('z','r'):
        m=fits.getdata(f'coadd/legacysurvey-{b}-psfsize-{k}.fits.fz');d=pd.read_parquet(f'ap_{k}_{b}.parquet');assert 'pf' not in d;q=m[np.round(d.y).astype(int),np.round(d.x).astype(int)].astype(float)
        c='f_z' if k=='z' else 'f_r';s=(d.type==2)&(d.maskbits==0)&(d.x_i>19.3)&(d[c]>12)&(d.x_FWHM_WORLD_HSC_I*3600<.75);q0=np.median(q[s&(q>0)]);q=np.where(q>0,q,q0)
        D=(q**2-q0**2)/(2.355*PX)**2;sw2=(d.sa/PX)**2;V=sw2+(d.re/1.1774/PX)**2   # sw^2+st^2 = sa^2 for the aperture, plus the source
        d['pf']=(V+D)/V;d['psf']=q;d['psf0']=q0
        for x in('ap','nbf'): d[x]*=d.pf
        d['ape']*=d.pf;d.to_parquet(f'ap_{k}_{b}.parquet')
    print(b,round(q0,2),np.percentile(q,[2,50,98]).round(2),end=' | ')
