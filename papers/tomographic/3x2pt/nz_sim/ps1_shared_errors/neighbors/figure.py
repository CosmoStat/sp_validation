import os,json,numpy as np,pandas as pd,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as p
rng=np.random.default_rng(5)
def bt(z,f,n=200):
    g=[v for _,v in z.groupby('blk')]; return f(z),np.nanstd([f(pd.concat([g[i] for i in rng.integers(0,len(g),len(g))])) for _ in range(n)])
def load(d): return pd.read_parquet(d+'/K.pq'),pd.read_parquet(d+'/R.pq')
K,R=load('out'); b='i'
p.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False}); f,a=p.subplots(1,2,figsize=(12,4.7))
k=K[K.ok_i&(K.near==2)&K.mr.between(21,23.5)&(K.F_i>0)]; r=R[R.ok_i&R.mr.between(21,23.5)&(R.F_i>0)&~(R.ff_i>.25)]; i0=r[(r.far<0)&(r.H_i>0)&(r.c_i.abs()<.01)]; n0=np.median(i0.gaap_i/i0.H_i)
xb=[3.5,5,6,7,8.5,10]
for (lo,hi),c,l in(((10,18),'#a3341f','brighter than r = 18'),((18,19),'#d98324','r = 18 to 19'),((19,20),'#3b7d8c','r = 19 to 20')):
    X=[];Y=[];E=[];X2=[];Y2=[];E2=[]
    for u,v in zip(xb[:-1],xb[1:]):
        z=k[k.nmr.between(lo,hi)&k.sep.between(u,v)]; w=r[r.farmr.between(lo,hi)&r.fsep.between(u,v)&(r.H_i>0)]
        if len(z)>=20: y,e=bt(z,lambda t:t.gaap_i.sum()/t.F_i.sum()); X.append((u+v)/2);Y.append(100*y);E.append(100*e)
        if len(w)>=20: y,e=bt(w,lambda t:np.median(t.gaap_i/t.H_i)/n0-1); X2.append((u+v)/2+.12);Y2.append(100*y);E2.append(100*e)
    a[0].errorbar(X,Y,E,c=c,marker='o',lw=1.8,capsize=3,label=l); a[0].errorbar(X2,Y2,E2,c=c,marker='D',mfc='w',ls='none',capsize=3)
a[0].axhline(0,c='.6',lw=.8); h,l=a[0].get_legend_handles_labels(); h.append(p.Line2D([],[],c='.3',marker='o',lw=1.8)); l.append('fake sources'); h.append(p.Line2D([],[],c='.3',marker='D',mfc='w',ls='none')); l.append('real sources against deep HSC')
a[0].legend(h,l,frameon=False,fontsize=9.5,loc='lower right'); a[0].set(xlabel='distance to the bright neighbor (arcsec)',ylabel='change of the i flux (%)',title='Faint sources lose light near a bright neighbor\nthat lies outside their stamp')
cl=[((10,18),(0,7),'r < 18\nwithin 7"'),((10,18),(7,10),'r < 18\n7 to 10"'),((18,19),(0,7),'r 18 to 19\nwithin 7"'),((19,20),(0,5),'r 19 to 20\nwithin 5"')]
ds=[('out','#8a8a8a','as released'),('out45','#d98324','wider PSF'),('out52','#1f6f8b','wider PSF, stamp of 13"')]; ds=[x for x in ds if os.path.exists(x[0]+'/K.pq')]
for j,(d,c,l) in enumerate(ds):
    K,_=load(d); k=K[K.ok_i&(K.near==2)&K.mr.between(21,23.5)&(K.F_i>0)]
    v=[bt(k[k.nmr.between(*m)&k.sep.between(*s)],lambda t:t.gaap_i.sum()/t.F_i.sum()) for m,s,_ in cl]; print(d,np.round(v,3).tolist())
    a[1].bar(np.arange(4)+.27*(j-(len(ds)-1)/2),[100*x[0] for x in v],.25,yerr=[100*x[1] for x in v],color=c,label=l,capsize=3)
a[1].axhline(0,c='.5',lw=.8);a[1].set_xticks(range(4),[x[2] for x in cl],fontsize=9.5);a[1].set(ylabel='change of the i flux (%)',title='A larger stamp moves the loss outward (fake sources)');a[1].legend(frameon=False,fontsize=9.5,loc='lower right')
f.tight_layout();f.savefig('ps1-bright-neighbors.png',dpi=170)
