"""Swap one input at a time between two versions of the mock on COSMOS: COSMOS2020 photometry (A), CLAUDS (G).

python -m nz_sim.cosmos_depth.photometry_ladder N_DRAWS FLUX_OFFSET TAG

SCOUT_DIR is the working folder that holds the prepared catalogs and the photo-z (run5, run6, run8, run13 on epona).
Output goes to the current folder.
"""
import sys,os,json,numpy as np,pandas as pd
from .depth_mock import EDGES,SIGMA_MAG
OUT=os.getcwd();R=os.environ['SCOUT_DIR'].rstrip('/')+'/'
sys.path.insert(0,R+'run5');os.chdir(R+'run5');import bpz;G,ty=bpz.grid();os.chdir(OUT)
from scipy.spatial import cKDTree
from sklearn.cluster import AgglomerativeClustering
from sklearn.isotonic import IsotonicRegression
NREAL=int(sys.argv[1]);OFF=float(sys.argv[2]);TAG=sys.argv[3]
E=EDGES;s0=10**(.4*(23.9-SIGMA_MAG));B5='ugriz'
h=json.load(open(R+'run8/weights.json'));grid=np.array(h['grid']);gold_h=np.array(h['gold'],float);gold_h/=gold_h.sum()
FB=['f_'+b for b in B5];NB=[f'n{i}' for i in range(10)]
T=pd.read_parquet(R+'run13/orig.parquet');T['nid']=np.arange(len(T));T['r']=T.rmag
L=pd.read_parquet(R+'run6/data/L_COSMOS.parquet');C=pd.read_parquet(R+'run6/data/COSref.parquet',columns=['ra','dec','inref'])
key=lambda d:(d.ra*1e6).round().astype('i8')*10**9+((d.dec+90)*1e6).round().astype('i8')
m=C.set_index(key(C));L['inref']=m[~m.index.duplicated()].inref.reindex(key(L)).values.astype(bool)
v=lambda d:np.c_[np.cos(np.radians(d.dec))*np.cos(np.radians(d.ra)),np.cos(np.radians(d.dec))*np.sin(np.radians(d.ra)),np.sin(np.radians(d.dec))]
q,j=cKDTree(v(T)).query(v(L));k=q<np.radians(.6/3600)
o=pd.DataFrame(dict(j=j,q=q,i=np.arange(len(L))))[k].sort_values('q').drop_duplicates('j');t=np.full(len(L),-1);t[o.i]=o.j
L['nid']=np.where(t>=0,t,len(T)+np.arange(len(L)))
for a in('ztrue','zspec'): L[a]=np.where(t>=0,T[a].values[t],np.nan)
p15=(L[NB].values>1.5).mean(1);L['p15']=p15;L=L.drop(columns=NB)
T['p15']=(T.ztrue>1.5).astype(float)
good=(L[FB]>0).all(axis=1)&(t>=0)&L.inref&T.rmag.reindex(t).between(18,24.9).values
P=L[good].reset_index(drop=True);Q=T.iloc[P.nid.values].reset_index(drop=True)      # same galaxies, row by row
own=Q.p15.values
def tab(src,**kw): d=src[['ra','dec','r','ztrue','zspec','nid','p15']+FB].copy();[d.__setitem__(a,b) for a,b in kw.items()];return d
col=lambda f,c,r:{b:r['f_r'].values*c[b].values/c['f_r'].values for b in FB}
inr=L.inref.values
S={'A':tab(T[T.rmag.between(18,24.9)]),'B':tab(Q),'C':tab(Q,**col(0,P,Q)),'C2':tab(P,p15=own,**col(0,Q,P)),'D':tab(P,p15=own),'E':tab(P),'F':tab(L[inr]),'G':tab(L)}
print({a:len(b) for a,b in S.items()},flush=True)
NN=len(T)+len(L)
fit={}
for a,d in S.items():
    b=(d.zspec.between(.02,1.2)&(d.r<23.5)).values;fit[a]=bpz.zeropoints(d[FB].values[b],d.zspec.values[b],G,ty);print(a,'zero points',np.round(-2.5*np.log10(fit[a]),3),b.sum(),'raw share r>23 %.4f'%d.p15[d.r>23].mean(),flush=True)
rows=[];keep=[]
for real in range(NREAL):
    rng=np.random.default_rng(900+real);noise=rng.normal(size=(NN,5));lot=rng.random(NN);half=rng.random(NN)<.5
    res={}
    for a,d in S.items():
        if a=='E': res['E']=res['D'];continue
        n=d.nid.values;f=d[FB].values*10**(-.4*OFF)+s0*noise[n];det=(f>s0).all(1);mag=23.9-2.5*np.log10(np.where(det[:,None],f,1))
        raw=bpz.run(f[det],np.broadcast_to(s0,f.shape)[det],mag[det,2],G,ty,fit[a])
        x=raw;y=d.zspec.values[det];c=((y>.02)&(y<1.4)&(d.r.values[det]<24.1));gx=np.arange(.05,1.35,.05)
        gy=np.array([np.median(y[c][abs(x[c]-u)<.05]) if (abs(x[c]-u)<.05).sum()>20 else np.nan for u in gx]);u=np.isfinite(gy)
        gy=IsotonicRegression().fit_transform(gx[u],gy[u]);gx=gx[u];zb=np.full(len(d),-1.);zb[det]=raw+np.interp(raw,gx,gy-gx)*(raw<1.35)
        tb=np.digitize(zb,E);ok=det&(tb>0)&(tb<5)
        pool=np.flatnonzero(det&half[n]&(d.ztrue<1.4).values&(d.r<24.1).values);res[a]=dict(tb=tb,ok=ok,mag=mag,zb=zb,pool=pool,n=n)
    ncal=min([9900]+[len(r['pool']) for r in res.values()])
    lab_={}
    for a,d in S.items():
        r=res[a];tb,ok,mag,zb,pool,n=[r[q] for q in('tb','ok','mag','zb','pool','n')]
        if a=='E': gc,lab,cal=lab_['D']
        else:
            cal=pool[np.argsort(lot[n[pool]])[:ncal]]
            X=np.column_stack([mag[:,2]]+[mag[:,i]-mag[:,w] for i in range(5) for w in range(i+1,5)]);X=(X-X[ok].mean(0))/X[ok].std(0)
            lab=AgglomerativeClustering(2000,linkage='ward').fit_predict(X[cal]);gc=np.zeros(len(d),int);gc[ok]=lab[cKDTree(X[cal]).query(X[ok],workers=2)[1]];gc[cal]=lab;lab_[a]=(gc,lab,cal)
        src=ok&~half[n];zt=d.ztrue.values;rb=np.clip(np.digitize(d.r.values+OFF,grid)-1,0,31);nr=np.bincount(rb,minlength=32);W=gold_h[rb]/nr[rb];kb=rb
        for it in range(6):
            keepm=np.zeros(len(d),bool)
            for b in range(1,5):
                s=src&(tb==b);ic=tb[cal]==b;nc=np.bincount(lab[ic],minlength=2000);mc=np.bincount(lab[ic],zt[cal][ic],2000)/np.maximum(nc,1)
                wg=np.bincount(gc[s],W[s],2000);mb=np.bincount(gc[s],W[s]*zb[s],2000)/np.maximum(wg,1e-12);vv=(nc>0)&(wg>0);D=mc-mb
                g=vv&(abs(D)<max(5*1.4826*np.median(abs(D[vv]-np.median(D[vv]))),.4));keepm|=s&g[gc]
            q=np.bincount(kb[keepm],W[keepm],32);q/=q.sum();cd=abs(np.cumsum(q)-np.cumsum(gold_h)).max()
            if it<5: W=W*np.clip(gold_h/np.maximum(q,1e-6),.2,5)[kb]
        p=d.p15.values
        for b in range(1,5):
            s=src&(tb==b);u=s&keepm
            rows.append(dict(real=real,step=a,bin=b,share=100*np.average(p[u],weights=W[u]),pre=100*np.average(p[s],weights=W[s]),kept=W[u].sum()/W[s].sum(),n=u.sum(),ncal=ncal,cdf=cd))
        if real==0: keep.append(pd.DataFrame(dict(step=a,nid=n,ra=d.ra.values,dec=d.dec.values,r=d.r.values,p15=p,zb=zb,tb=np.where(ok,tb,0),W=W,src=src,gold=keepm,z=zt)))
        print(real,a,[round(x['share'],2) for x in rows[-4:]],'cdf %.3f'%cd,flush=True)
pd.DataFrame(rows).to_csv(f'ladder_{TAG}.csv',index=False);pd.concat(keep).to_parquet(f'keep_{TAG}.parquet')
