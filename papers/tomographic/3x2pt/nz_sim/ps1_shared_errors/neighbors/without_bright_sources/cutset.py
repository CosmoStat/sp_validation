"""cutset.py: the 4.6% that the cut of run 27 removes: repaired flux over Legacy-predicted flux, bias and large errors."""
exec(open('cmp.py').read().split("if 'flip' in runs:")[0])
for b in 'iz':
    r0=R0[R0['ok_'+b]&R0.mr.between(21,23.5)&(R0['F_'+b]>0)&~(R0['ff_'+b]>.25)]; fm,fs=r0.farmr,r0.fsep; cut=((fm<18)&(fs<10))|((fm<19)&(fs<7))|((fm<20)&(fs<5)); iso=(r0.far<0)&(r0['c_'+b].abs()<.01)
    for d in ('shape','c20','c21'):
        r=runs[d][1]; z=r0.assign(g=r['gaap_'+b][r0.index],fm=r['fm_'+b][r0.index],er=R0['err_'+b][r0.index]); z=z[z.fm<.25]; i=z[iso[z.index]]; c=z[cut[z.index]]; n0=i.g.sum()/i['F_'+b].sum(); w=bt(c,lambda t:t.g.sum()/t['F_'+b].sum()/n0-1); s=lambda t:1.4826*np.median(abs((t.g-n0*t['F_'+b])/t.er-np.median((t.g-n0*t['F_'+b])/t.er)))
        print(b,d,f'cut class {len(c)} of {cut.sum()} usable ({cut.mean():.1%} of sources): mean bias {w[0]:+.3f} +- {w[1]:.3f}; scatter about Legacy, in formal errors {s(c):.2f} (isolated {s(i):.2f})')
