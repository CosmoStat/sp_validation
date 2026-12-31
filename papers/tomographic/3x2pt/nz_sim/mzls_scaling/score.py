"""Change in scatter and outliers relative to the learnt noise model, with errors from resampled sky blocks."""
import numpy as np,pandas as pd
nm=lambda d:1.4826*np.median(abs(d-np.median(d)))
O=[]
for S in('spec','phot'):
    for c in(0,1):
        R=pd.concat([pd.read_parquet(f'tie_{S}_{k}_{c}.parquet').assign(s=k) for k in(0,1)]);R['i']=R.i+R.s*100000;R['d']=(R.zb-R.z)/(1+R.z);R['blk']=(R.cell//100000)//10*100+(R.cell%100000)//10
        for bn,a,b in(('r<21',17,21),('21-22',21,22),('22-23',22,23),('23-24',23,24),('all',17,24)):
            q=R[(R.r>=a)&(R.r<b)]
            if len(q)<3000: continue
            w=q.pivot_table(index=q.i,columns='v',values='d');bl=q.drop_duplicates('i').set_index('i').blk.reindex(w.index).values;V=w.values;j0=list(w.columns).index('as learnt')
            f=np.array([[nm(V[:,j]),(abs(V[:,j])>.15).mean()] for j in range(V.shape[1])]);rng=np.random.default_rng(2);U=np.unique(bl);ix={u:np.where(bl==u)[0] for u in U};bo=[]
            for _ in range(60): k=np.concatenate([ix[u] for u in rng.choice(U,len(U))]);g=np.array([[nm(V[k,j]),(abs(V[k,j])>.15).mean()] for j in range(V.shape[1])]);bo.append(np.c_[g[:,0]/g[j0,0]-1,g[:,1]-g[j0,1]])
            e=np.std(bo,0)
            for j,v in enumerate(w.columns): O.append((S,'with z' if c else 'no z',bn,v,100*(f[j,0]/f[j0,0]-1),100*e[j,0],100*(f[j,1]-f[j0,1]),100*e[j,1],f[j,0],100*f[j,1]))
T=pd.DataFrame(O,columns='samp cfg r v dn en do eo nmad out'.split());T.to_csv('tie.csv',index=False)
for k,g in T.groupby(['samp','cfg'],sort=False):
    print(*k);g=g.assign(s=[f'{a:+.1f}±{b:.1f} / {c:+.2f}±{d:.2f}' for a,b,c,d in zip(g.dn,g.en,g['do'],g.eo)]);print(g.pivot(index='v',columns='r',values='s').to_string())
