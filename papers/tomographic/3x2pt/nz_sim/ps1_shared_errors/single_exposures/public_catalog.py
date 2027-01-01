"""public DR2 fluxes (stack PSF; forced on the single exposures, averaged) against 3 arcsec flux and Gaia colors, same stars as our own measurements"""
import glob,json,numpy as np,pandas as pd
from scipy.spatial import cKDTree
mad=lambda a:1.4826*np.nanmedian(abs(a-np.nanmedian(a)));rng=np.random.default_rng(1);R={}
def near(g,f,cols,dec):
    c=np.cos(np.radians(dec));d=pd.read_csv(f).replace(-999,np.nan);d,i=d,None
    T=cKDTree(np.c_[d.raMean*c,d.decMean]*3600);q,j=T.query(np.c_[g.ra*c,g.dec]*3600);return d,q,j
for f in sorted(glob.glob('res_*.parquet')):
    sc=f[4:-8];t=pd.read_parquet(f);g=pd.read_csv(f'../run21/gaia/{sc}.csv').loc[t.index];G=g.phot_g_mean_mag.values;c=g.bp_rp.values;V={v:t['d_'+v].values+np.log(t.w12.values) for v in('stack 3x3','warps 3x3')};V['3 arcsec']=np.log(t.w12.values)
    d,q,j=near(g,f'cat/{sc}.forced_mean.csv',None,g.dec.median())
    for a,b in(('iFPSFFlux','public forced PSF'),('iFmeanflxR5','public forced 3 arcsec'),('iFKronFlux','public forced Kron')): y=d[a].values[j];V[b]=np.where((q<1)&(y>0),np.log(np.where(y>0,y,1)),np.nan)
    d,q,j=near(g,f'cat/{sc}.stack.csv',None,g.dec.median());y=d['iPSFFlux'].values[j];V['public stack PSF']=np.where((q<1)&(y>0),np.log(np.where(y>0,y,1)),np.nan)
    ok=(c>.7)&(c<2.2)&(G>15)&(G<18)&(g.ruwe.values<1.3)&np.all([np.isfinite(v) for v in V.values()],0);r={}
    for v,l in V.items():
        y=l+.4*np.log(10)*G;k=ok.copy()
        for _ in range(4): P=np.polyfit(c[k],y[k],4);e=y-np.polyval(P,c);k=ok&(abs(e-np.median(e[k]))<3.5*mad(e[k]))
        bs=np.std([mad(rng.choice(e[ok],ok.sum())) for _ in range(200)]);r[v]=(round(100*mad(e[ok]),2),round(100*bs,2),round(100*mad((l-V['3 arcsec'])[ok]),2))
    R[sc]=dict(N=int(ok.sum()),**r);print(sc,ok.sum());[print('   %-24s Gaia colors %.2f +- %.2f%%   against 3 arcsec %.2f%%'%(v,*x)) for v,x in r.items()]
json.dump(R,open('pub.json','w'))
