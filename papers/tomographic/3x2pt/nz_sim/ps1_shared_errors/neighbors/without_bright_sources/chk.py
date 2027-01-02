"""chk.py: total z flux against Legacy z by ellipticity; repaired sources against Legacy in both bands; injected fluxes recovered."""
import os
exec(open('cmp.py').read().split("if 'flip' in runs:")[0])
print('model z flux over Legacy z flux (both total), relative to round galaxies')
for m0,m1 in ((18,20),(20,22)):
    for e0,e1 in ((.2,.35),(.35,.5),(.5,.9)):
        o=f'r {m0}-{m1} e {e0}-{e1}'
        for d in ('old','flip','shape'):
            m=R0.ok_z&R0.mr.between(m0,m1)&~R0.pt&(R0.c_z.abs()<.01)&(R0.L_flux_z>0); q=R0[m].assign(g=(runs[d][1].flux_z/R0.L_flux_z)[m]).dropna(subset=['g']); a=q[q.e.between(.02,.2)].g; z=q[q.e.between(e0,e1)]; w=bt(z,lambda t:t.g.median()/a.median()-1); o+=f' | {d} {w[0]:+.3f} +- {w[1]:.3f} (scatter {1.4826*(z.g-z.g.median()).abs().median():.3f})'
        print(o,len(z))
cl=[(10,18,0,7),(10,18,7,10),(18,19,0,7),(19,20,0,5),(20,21.5,0,5)]
print('\nreal sources beside bright neighbors: PS1 i over HSC i, PS1 i over Legacy-predicted i, HSC i over Legacy-predicted i (sum ratios or medians, minus isolated)')
r0=R0[R0.ok_i&R0.mr.between(21,23.5)&(R0.F_i>0)&~(R0.ff_i>.25)&(R0.H_i>0)]; iso=r0[(r0.far<0)&(r0.c_i.abs()<.01)]
for lo,hi,a0,a1 in cl:
    z=r0[r0.farmr.between(lo,hi)&r0.fsep.between(a0,a1)]; o=f'r {lo}-{hi} {a0}-{a1}" n {len(z)}'
    for d in [d for d in ('shape','c20','c21') if d in runs]:
        r=runs[d][1].gaap_i; v=z.assign(g=r[z.index]).dropna(subset=['g']); i=iso.assign(g=r[iso.index]).dropna(subset=['g'])
        for T in ('H_i','F_i'): w=bt(v,lambda t:np.median(t.g/t[T])/np.median(i.g/i[T])-1); o+=f' | {d}/{T[0]} {w[0]:+.3f}+-{w[1]:.3f}'
    w=bt(z,lambda t:np.median(t.H_i/t.F_i)/np.median(iso.H_i/iso.F_i)-1); print(o,f'| HSC/Legacy {w[0]:+.3f}+-{w[1]:.3f}')
if all(os.path.exists(f'out_j21/fake_{s}.parquet') and os.path.exists(f'out_j0/fake_{s}.parquet') for s in cells):
    print('\ninjected: (flux with injection - flux without) / true flux')
    for d,base in (('out_j0','shape'),('out_j21','c21')):
        k=load(d)[0] if os.path.exists(d+f'/real_{cells[0]}.parquet') else None
        for b in 'iz':
            for lo,hi,a0,a1 in cl:
                m=K0['ok_'+b]&(K0.near==2)&K0.mr.between(21,23.5)&(K0['F_'+b]>0)&K0.nmr.between(lo,hi)&K0.sep.between(a0,a1); q=K0[m].assign(g=(k['gaap_'+b]-runs[base][0]['gaap_'+b])[m]).dropna(subset=['g']); w=bt(q,lambda t:t.g.sum()/t['F_'+b].sum()); print(d,b,f'r {lo}-{hi} {a0}-{a1}" n {len(q)} recovered {w[0]:.3f} +- {w[1]:.3f}')
