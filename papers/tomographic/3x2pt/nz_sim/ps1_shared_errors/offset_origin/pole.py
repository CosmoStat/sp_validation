import glob,numpy as np,pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
import warnings;warnings.filterwarnings('ignore')
d=pd.concat([pd.read_csv(f,dtype={'s':str}) for f in glob.glob('out/2643*.csv')],ignore_index=True)
c={l.split()[0]:[float(q) for q in l.split()[1:]] for l in open('pole.txt')}
o=[]
for r in d.itertuples():
    w=WCS(fits.open(f'fits/{r.s}.fits')[1].header);ra,de=c[r.s]
    p=np.array(w.world_to_pixel_values(ra,de));n=np.array(w.world_to_pixel_values(ra,de+.01))-p;n/=np.hypot(*n)
    west=np.array([n[1],-n[0]])        # x points west where y points north
    for k,v in (('raw',(r.dx,r.dy)),('minus 2MASS',(r.dx-r.nx,r.dy-r.ny))):
        v=np.array(v);o.append(dict(s=r.s,k=k,n=r.n,angle=np.degrees(np.arctan2(n[0],n[1])),x=v[0],y=v[1],W=v@west,N=v@n))
o=pd.DataFrame(o)
print(o.round(2).to_string())
for k,g in o.groupby('k'):
    print(k,len(g));[print('  ',q,'mean %.2f +- %.2f  median %.2f'%(g[q].mean(),g[q].std()/len(g)**.5,g[q].median())) for q in 'xyWN']
o.to_csv('pole_out.csv',index=False)
