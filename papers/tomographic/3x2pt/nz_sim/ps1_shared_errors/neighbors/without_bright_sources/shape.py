"""shape.py: size definition (flip against flip + circularized size) and total and GAaP fluxes against deep HSC by ellipticity."""
exec(open('cmp.py').read().split("if 'flip' in runs:")[0])
for b in 'iz':
    for m0,m1 in ((16,19),(19,21),(21,23.5)):
        m=R0['ok_'+b]&R0.mr.between(m0,m1)&(R0.e>.3)&~R0.pt&(R0['c_'+b].abs()<.01)
        print(b,f'r {m0}-{m1}, e > .3, n {m.sum()}: median chi2',{d:round(r['rchisq_'+b][m].median(),2) for d,(k,r) in runs.items() if d in('old','flip','shape')},'shape better than flip for',f"{(runs['shape'][1]['rchisq_'+b]<runs['flip'][1]['rchisq_'+b])[m].mean():.0%}")
        for d in ('flip','shape'):
            r=runs[d][1]; o=runs['old'][1]; g=(r['gaap_'+b]/o['gaap_'+b])[m]; f=(r['flux_'+b]/o['flux_'+b])[m]; print('    ',d,f'GAaP {g.median():.4f} ({g.quantile(.16):.4f} {g.quantile(.84):.4f}), model flux {f.median():.4f} ({f.quantile(.16):.3f} {f.quantile(.84):.3f})')
print('\nGAaP i over HSC i (2 arcsec), median relative to round galaxies of the same size and magnitude')
def rel(r,m,c):
    q=R0[m].assign(g=r[c][m]/R0.H_i[m]).dropna(subset=['g']); q=q[q.g>0]; q['bn']=pd.cut(q.re,[0,1.5,2.5,4,6,10,99],labels=False).astype(str)+'_'+pd.cut(q.mr,[18,20,21,22,23.5],labels=False).astype(str)
    a=q[q.e.between(.05,.2)].groupby('bn').g.agg(['median','size']); a=a[a['size']>=8]['median']; q=q[q.bn.isin(a.index)]; q['x']=q.g/q.bn.map(a); return q
for c in ('gaap_i','flux_i'):
    for e0,e1 in ((.2,.35),(.35,.5),(.5,.9)):
        o=c+f' e {e0}-{e1}'
        for d in ('old','flip','shape'):
            q=rel(runs[d][1],R0.ok_i&R0.mr.between(18,23.5)&~R0.pt&(R0.H_i>0)&(R0.c_i.abs()<.01)&(R0.far<0),c); z=q[q.e.between(e0,e1)]; w=bt(z,lambda t:t.x.median()); o+=f' | {d} {w[0]-1:+.3f} +- {w[1]:.3f} (n {len(z)})'
        print(o)
for b in 'iz': print(b,'share of all sources r<23.5 with e>.3',round(((R0.e>.3)&~R0.pt)[R0.mr<23.5].mean(),3),'share of r<23.5 whose GAaP flux moves by >1, >3, >10%',[round((abs(runs['shape'][1]['gaap_'+b]/runs['old'][1]['gaap_'+b]-1)>t)[R0['ok_'+b]&(R0.mr<23.5)].mean(),3) for t in (.01,.03,.1)],'by > 1 sigma (formal)',round((abs(runs['shape'][1]['gaap_'+b]-runs['old'][1]['gaap_'+b])>runs['old'][1]['err_'+b])[R0['ok_'+b]&(R0.mr<23.5)].mean(),3))
i=R0.ok_i&R0.ok_z&(R0.e>.3)&~R0.pt&R0.mr.between(18,22); c=lambda r:-2.5*np.log10(r.gaap_i/r.gaap_z); dc=(c(runs['shape'][1])-c(runs['old'][1]))[i].dropna(); print('change of i-z color, e>.3, r 18-22: median',round(dc.median(),4),'16-84',np.round(dc.quantile([.16,.84]).values,4))
