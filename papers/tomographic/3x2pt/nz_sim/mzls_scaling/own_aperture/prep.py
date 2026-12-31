"""Deep catalogue in the used bricks: all sources r<24.95 (stars too, as neighbours), HSC sizes and apertures, Legacy match."""
import json,os,numpy as np,pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree
CFG=json.load(open(os.environ['MZLS_SCALING_CONFIG']))
u=lambda a,b:np.c_[np.cos(np.radians(b))*np.cos(np.radians(a)),np.cos(np.radians(b))*np.sin(np.radians(a)),np.sin(np.radians(b))]
d=pd.read_parquet(CFG['deep'])
t=fits.open(CFG['deep_fits'],memmap=True)[1].data;o=[]
for a in range(0,len(t),300000):
    c=np.array(t[a:a+300000]);c=c[(c['MASK']==0)&(c['ST_TRAIL']==0)&(c['r']>17)&(c['r']<24.95)]
    o.append(pd.DataFrame({k:c[k].astype('f8') for k in('RA','DEC','A_WORLD','B_WORLD','FWHM_WORLD_HSC_I','MAG_APER_2s_i','MAG_APER_3s_i','i')}))
o=pd.concat(o,ignore_index=True);q,j=cKDTree(u(o.RA.values,o.DEC.values)).query(u(d.ra.values,d.dec.values));print('position match max arcsec',np.degrees(q.max())*3600)
for k in o.columns[2:]: d['x_'+k]=o[k].values[j]
m=pd.read_parquet(CFG['matched']);q,j=cKDTree(u(m.ra.values,m.dec.values)).query(u(d.ra.values,d.dec.values));ok=np.degrees(q)*3600<.01
for k in('L_r','Le_r','L_z','Le_z','zs','shape_r','ltype','fracflux_z','nnb'): d[k]=np.where(ok,m[k].values[j],None if k=='ltype' else np.nan)
d['listed']=ok
g=d[ok&(d.r<22)&d.type.eq(0)&d.ltype.isin(['DEV','EXP','SER'])&(d.rad>1.3)&(d.rad<8)]
x=np.sqrt(g.rad**2-1.14**2);k=np.median(g.shape_r.astype(float)/x);print('arcsec per size unit, from Legacy half-light radii',k)
print(pd.Series(g.shape_r.astype(float)/x).groupby(pd.qcut(g.rad,6)).median())
s=d[d.type==1];print('point sources A_WORLD, FWHM arcsec',(s.x_A_WORLD.median()*3600).round(3),(s.x_FWHM_WORLD_HSC_I.median()*3600).round(3))
d['re']=k*np.sqrt(np.clip(d.rad**2-1.14**2,0,None)).clip(upper=12);d.loc[d.type==1,'re']=0
d.to_parquet('deep.parquet');print(len(d))
