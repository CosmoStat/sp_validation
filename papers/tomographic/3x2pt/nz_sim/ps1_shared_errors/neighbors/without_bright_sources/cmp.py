"""cmp.py: the runs on identical sources and fakes.  Classes, cuts and expected fluxes are those of run 27, so only the fit differs."""
import numpy as np,pandas as pd,glob,os
K0,R0=pd.read_parquet('../run27/out/K.pq'),pd.read_parquet('../run27/out/R.pq'); cells=sorted(K0.cell.astype(str).unique()); rng=np.random.default_rng(3)
def load(d):
    k=pd.concat([pd.read_parquet(f'{d}/fake_{s}.parquet') for s in cells],ignore_index=True); r=pd.concat([pd.read_parquet(f'{d}/real_{s}.parquet') for s in cells],ignore_index=True)
    assert len(k)==len(K0) and len(r)==len(R0); return k,r
runs={d[4:]:load(d) for d in ('out_old','out_flip','out_shape','out_c20','out_c21') if len(glob.glob(d+'/fake_*'))==3}
def bt(z,f):
    g=[v for _,v in z.groupby('blk')]; return f(z),np.nanstd([f(pd.concat([g[i] for i in rng.integers(0,len(g),len(g))])) for _ in range(200)])
ro=runs['old'][1]; ko=runs['old'][0]
for b in 'iz': print(b,'old against run 27, max |dflux|/err: real',np.nanmax(abs(ro['gaap_'+b]-R0['gaap_'+b])/R0['err_'+b]),'fakes',np.nanmax(abs(ko['gaap_'+b]-K0['gaap_'+b])/K0['err_'+b]))
R0['e']=np.hypot(R0.L_shape_e1,R0.L_shape_e2)
if 'flip' in runs:
    rf=runs['flip'][1]
    print('\n-- the flip on the target itself')
    for b in 'iz':
        for m0,m1 in ((16,19),(19,21),(21,23.5)):
            for e0,e1 in ((0,.1),(.1,.3),(.3,.9)):
                m=R0['ok_'+b]&R0.mr.between(m0,m1)&R0.e.between(e0,e1)&~R0.pt&(R0['c_'+b].abs()<.01)
                g=(rf['gaap_'+b]/ro['gaap_'+b])[m]; f=(rf['flux_'+b]/ro['flux_'+b])[m]; x=(rf['rchisq_'+b]/ro['rchisq_'+b])[m]
                print(b,f'r {m0}-{m1} e {e0}-{e1} n {m.sum()} GAaP ratio {g.median():.4f} (16-84 {g.quantile(.16):.4f} {g.quantile(.84):.4f}) model flux ratio {f.median():.4f} chi2 ratio {x.median():.3f}, chi2 {ro["rchisq_"+b][m].median():.2f} -> {rf["rchisq_"+b][m].median():.2f}, better for {(x<1).mean():.0%}')
print('\n-- neighbors inside the stamp: light left / light removed by the old fit (fakes)')
ng=R0.e.values  # per fake neighbor ellipticity
off={s:i for s,i in zip(cells,np.r_[0,np.cumsum([ (R0.cell.astype(str)==s).sum() for s in cells])[:-1]])}; nb=K0.nb.values+K0.cell.astype(str).map(off).values; K0['nell']=np.where(K0.nb>=0,R0.e.values[np.clip(nb,0,None).astype(int)],np.nan)
for b in 'iz':
    for nm,c in (('stars',K0.npt==True),('round galaxies e<.2',(K0.npt==False)&(K0.nell<.2)),('long galaxies e>.3',(K0.npt==False)&(K0.nell>.3))):
        for a0,a1 in ((1.2,2),(2,3),(3,4),(4,6)):
            m=K0['ok_'+b]&(K0.near==1)&c&K0.sep.between(a0,a1)&(K0['nbr_'+b]>3*K0['err_'+b])&(K0.nmr>17)
            if m.sum()<25: continue
            o=f'{b} {nm} {a0}-{a1}" n {m.sum()}'
            for d,(k,_) in runs.items(): z=K0[m].assign(g=k['gaap_'+b][m]).dropna(subset=['g']); w=bt(z,lambda t:t.g.sum()/t['nbr_'+b].sum()); sc=1.4826*np.median(abs(z.g/z['nbr_'+b]-np.median(z.g/z['nbr_'+b]))); o+=f' | {d} {w[0]:+.3f}+-{w[1]:.3f} sc {sc:.2f}'
            print(o)
print('\n-- bright neighbor outside the stamp, r 21-23.5: bias over expected flux; scatter in units of the error')
cl=[(10,18,0,7),(10,18,7,10),(18,19,0,7),(18,19,7,10),(19,20,0,5),(19,20,5,7),(20,21.5,0,5)]
for b in 'iz':
    k0=K0[K0['ok_'+b]&(K0.near==2)&K0.mr.between(21,23.5)&(K0['F_'+b]>0)]; r0=R0[R0['ok_'+b]&R0.mr.between(21,23.5)&(R0['F_'+b]>0)&~(R0['ff_'+b]>.25)]; iso=r0[(r0.far<0)&(r0['c_'+b].abs()<.01)&((r0.H_i>0) if b=='i' else True)]
    for lo,hi,a0,a1 in cl:
        q=k0[k0.nmr.between(lo,hi)&k0.sep.between(a0,a1)]; z=r0[r0.farmr.between(lo,hi)&r0.fsep.between(a0,a1)]; print(b,f'neighbor r {lo}-{hi} {a0}-{a1}" fakes {len(q)} real {len(z)} ({len(z)/len(r0):.2%})')
        for d,(k,r) in runs.items():
            y=q.assign(g=k['gaap_'+b],er=k['err_'+b],fm=k['fm_'+b]); y=y[y.fm<.25]; w=bt(y,lambda t:t.g.sum()/t['F_'+b].sum()); sd=1.4826*np.median(abs(y.g-y.g.median())/y.er)
            v=z.assign(g=r['gaap_'+b],fm=r['fm_'+b]); v=v[v.fm<.25]; i=iso.assign(g=r['gaap_'+b]).dropna(subset=['g']); T='H_i' if b=='i' else 'F_z'; v=v[v[T]>0]
            h=bt(v,lambda t:np.median(t.g/t[T])/np.median(i.g/i[T])-1); print(f'    {d:5s} fakes {len(y)} {w[0]:+.3f} +- {w[1]:.3f} scatter {sd:.2f} | real {len(v)} against {"HSC" if b=="i" else "Legacy z"} {h[0]:+.3f} +- {h[1]:.3f}')
    c=K0[K0['ok_'+b]&(K0.near==0)]
    for d,(k,_) in runs.items(): g,e=k['gaap_'+b][c.index],k['err_'+b][c.index]; print(b,'control',d,round(g.clip(-5*e,5*e).mean(),4),'+-',round((g.clip(-5*e,5*e)).std()/len(g)**.5,4),'scatter',round(1.4826*np.median(abs(g-g.median())/e),3))
print('\n-- cut of run 27: what is left if only repaired sources are kept')
for b in 'iz':
    T='H_i' if b=='i' else 'F_z'; r0=R0[R0['ok_'+b]&R0.mr.between(21,23.5)&(R0['F_'+b]>0)&~(R0['ff_'+b]>.25)&(R0[T]>0)]; fm,fs=r0.farmr,r0.fsep; cut=((fm<18)&(fs<10))|((fm<19)&(fs<7))|((fm<20)&(fs<5)); iso=(r0.far<0)&(r0['c_'+b].abs()<.01)
    for d,(k,r) in runs.items():
        x=(r['gaap_'+b][r0.index]/r0[T]); n0=x[iso].median(); ok=r['fm_'+b][r0.index]<.25; y=x[cut&ok]/n0; i=x[iso]/n0; print(b,d,f'cut class: usable {(cut&ok).sum()} of {cut.sum()}, median {y.median()-1:+.3f}, off by > 30%: {(abs(y-1)>.3).mean():.1%} (isolated {(abs(i-1)>.3).mean():.1%})')
