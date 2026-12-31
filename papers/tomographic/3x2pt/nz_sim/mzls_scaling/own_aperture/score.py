import numpy as np,pandas as pd,glob
nm=lambda d:1.4826*np.median(abs(d-np.median(d)))
R=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('pz_[0-9].parquet'))]);R['d']=(R.zb-R.zt)/(1+R.zt);R['i']=R.i+R.s*10**6;R['blk']=(R.cell//100000)//10*100+(R.cell%100000)//10
o=['none','as now','total','aperture','aperture sim','model-fit sim','aperture shuffled'];out=[]
S={'all':R.r>0,'listed':R.listed,'unlisted':~R.listed,'21-22':R.r<22,'22-23':R.r.between(22,23),'23-23.5':R.r.between(23,23.5),'23.5-24':R.r>23.5,'listed 22-23':R.listed&R.r.between(22,23),'spec':R.spec}
for n,s in S.items():
    w=R[s].pivot(index='i',columns='v',values='d')[o];b=R[s].drop_duplicates('i').set_index('i').blk.reindex(w.index).values;V=w.values;f=lambda k:np.array([[nm(V[k,j]),100*(abs(V[k,j])>.15).mean()] for j in range(len(o))])
    a=f(slice(None));U=np.unique(b);ix={u:np.where(b==u)[0] for u in U};rng=np.random.default_rng(1);bo=[]
    for _ in range(60): q=f(np.concatenate([ix[u] for u in rng.choice(U,len(U))]));bo.append(q-q[1])
    e=np.std(bo,0)
    for j,v in enumerate(o): out.append(dict(sample=n,n=len(w),v=v,nmad=a[j,0],out=a[j,1],d_out=a[j,1]-a[1,1],e_out=e[j,1],d_nmad=a[j,0]-a[1,0],e_nmad=e[j,0]))
T=pd.DataFrame(out);T.to_csv('score.csv',index=False);T['t']=[f'{a:.4f} {b:5.2f} ({c:+.2f}±{d:.2f})' for a,b,c,d in zip(T.nmad,T.out,T.d_out,T.e_out)]
print(T.pivot(index='v',columns='sample',values='t').loc[o,list(S)].T.to_string());print(T.groupby('sample').n.first().to_dict())
