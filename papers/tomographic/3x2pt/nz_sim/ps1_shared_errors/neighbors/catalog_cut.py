"""simple.py: the cut as a user applies it: any catalogue neighbor at least 2 mag brighter, r < 18 in 10", r < 19 in 7", r < 20 in 5"."""
import numpy as np,pandas as pd; from scipy.spatial import cKDTree
R=pd.read_parquet('out/R.pq'); R['cut']=False; R['close']=False
for c,g in R.groupby('cell'):
    t=cKDTree(g[['x','y']].values); m=g.mr.values; cut=np.zeros(len(g),bool); cl=cut.copy()
    for lim,rad in ((18,10),(19,7),(20,5)):
        b=np.flatnonzero(m<lim)
        for j,nb in zip(b,t.query_ball_point(g[['x','y']].values[b],rad*4)):
            nb=np.array([i for i in nb if i!=j and m[i]>m[j]+2],int); cut[nb]=True
    R.loc[g.index,'cut']=cut
for b in 'iz':
    a=R[R.mr.between(21,23.5)&R['ok_'+b]&(R['F_'+b]>0)]; u=a[~(a['ff_'+b]>.25)]; k=u[~u.cut]
    bad=lambda t:(abs(t.gaap_i/t.H_i/n0-1)>.3).mean()
    print(b,f'of {len(a)}: release flag removes {1-len(u)/len(a):.1%}; the cut removes another {u.cut.mean():.1%} of the rest')
    iso=u[(u.far<0)&(u['c_'+b].abs()<.01)]
    for n,t in (('cut away',u[u.cut]),('kept',k),('kept, has a far bright neighbor',k[k.far>=0])): print('  ',n,len(t),'Legacy',round(t['gaap_'+b].sum()/t['F_'+b].sum()-1,3), 'HSC median',round(np.median((t.gaap_i/t.H_i)[t.H_i>0])/np.median((iso.gaap_i/iso.H_i)[iso.H_i>0])-1,3) if b=='i' else '')
