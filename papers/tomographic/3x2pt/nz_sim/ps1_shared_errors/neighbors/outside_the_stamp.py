"""far.py DIR: bright neighbors outside the stamp: fakes, real sources, flags, sky level."""
import sys,numpy as np,pandas as pd
d=sys.argv[1]; K,R=pd.read_parquet(d+'/K.pq'),pd.read_parquet(d+'/R.pq'); rng=np.random.default_rng(2)
def bt(z,f):
    g=[v for _,v in z.groupby('blk')]; return f(z),np.nanstd([f(pd.concat([g[i] for i in rng.integers(0,len(g),len(g))])) for _ in range(200)])
cl=[(10,18,0,7),(10,18,7,10),(18,19,0,7),(18,19,7,10),(19,20,0,5),(19,20,5,7),(20,21.5,0,5)]
# the class of a real source is fixed by the release stamp; recompute it so that every DIR uses the same sources
for b in 'iz':
    r=R[R['ok_'+b]&R.mr.between(21,23.5)&(R['F_'+b]>0)&~(R['ff_'+b]>.25)]; iso=r[(r.far<0)&(r['c_'+b].abs()<.01)]; ii=iso[iso.H_i>0]
    k=K[K['ok_'+b]&(K.near==2)&K.mr.between(21,23.5)&(K['F_'+b]>0)]
    for lo,hi,a,c in cl:
        q=k[k.nmr.between(lo,hi)&k.sep.between(a,c)]; z=r[r.farmr.between(lo,hi)&r.fsep.between(a,c)]
        f=bt(q,lambda t:t['gaap_'+b].sum()/t['F_'+b].sum()); g=bt(z,lambda t:t['gaap_'+b].sum()/t['F_'+b].sum()-1)
        o=''
        if b=='i': zz=z[z.H_i>0]; h=bt(zz,lambda t:np.median(t.gaap_i/t.H_i)/np.median(ii.gaap_i/ii.H_i)-1); o=f' | HSC median {h[0]:+.2f} +- {h[1]:.2f}'
        sk=q['skyl_'+b].median(); print(b,f'r {lo}-{hi} {a}-{c}": fakes {len(q)} {f[0]:+.2f} +- {f[1]:.2f} | real {len(z)} ({len(z)/len(r):.2%}) Legacy {g[0]:+.2f} +- {g[1]:.2f}{o} | rchisq>5 {(z["rchisq_"+b]>5).mean():.0%} sky level ratio {sk:+.4f}')
