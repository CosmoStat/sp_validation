import os,json,numpy as np,pandas as pd,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as p
p.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
d=json.load(open('deficit.json'))['0.3_3|3'];q=pd.read_parquet(os.environ['HSC_DESI_REPO']+'/results/distributions/0.3_3_v_1p1/nz_res_0.3_3_v_1p1.parquet')
F,a=p.subplots(1,3,figsize=(17,5),constrained_layout=True)
A=a[0];s=q[(q.tomo_bin==3)&(q.redshift<2)]
for k,(t,c,m,l) in enumerate((('LRG','#CC3311','o','red galaxies'),('QSO','#888888','D','quasars'),('ELGnotqso','#0072B2','s','emission-line galaxies (ELGs)'))):
    x=s[s.tracer==t];A.errorbar(x.redshift+.008*(k-1),x.npz_bs_bp_mag,x.npz_bs_bp_mag_err,fmt=m,color=c,ms=5,lw=1,label=l)
z,c,o,oz=map(np.array,(d['z'],d['c'],d['o'],d['oz']));r=o[np.isin(oz.round(3),z)]
A.plot(z,r+c,'--',color='#0072B2',lw=1.8,label='ELGs expected with the DES-sized deficit');A.axhline(0,color='#aaa',lw=.8)
A.set(xlabel='redshift',ylabel='n(z) from clustering (arbitrary units)',title='HSC bin 3: ELGs agree with the other samples',ylim=(-1.8,7));A.legend(fontsize=9.5,loc='upper left')
A=a[1];x=np.arange(4);S=json.load(open('des.json'));G=lambda k:1e3*np.array([S[str(b)][k][0] for b in range(1,5)]);meas,err,mag,de,sg=map(G,('w','e','mag','de','clu'))
A.bar(x-.27,de,.17,color='#0072B2',label='fiber deficit, from overlap with red galaxies');A.bar(x-.09,mag,.17,color='#CC9A00',label='magnification');A.bar(x+.09,sg,.17,color='#009E73',label='true clustering (source bias 1.5)')
A.plot(x+.3,de+mag+sg,'_',color='k',ms=18,mew=2,label='sum');A.errorbar(x+.3,meas,err,fmt='o',color='#CC3311',capsize=3,label='measured')
A.axhline(0,color='#aaa',lw=.8);A.set(xticks=x,xticklabels=[f'DES bin {i}' for i in range(1,5)],ylabel='correlation with DR1 ELGs at 0.7 arcmin (×1000)',title='Deficit fitted to DES bins 2 and 3 also fits 1 and 4',ylim=(-45,62));A.legend(fontsize=9.5,loc='upper left')
A=a[2];g=np.linspace(-3.5,3.5,300);v=[]
for t,lo in((2,1.25),(3,1.85),(4,1.85)):
    y=q[(q.tomo_bin==t)&(q.tracer=='QSO')&(q.redshift>lo)];v.append((y.npz_bs_bp_mag/y.npz_bs_bp_mag_err).values)
A.hist(v,bins=np.arange(-3.5,3.51,.35),stacked=True,color=['#9ecae1','#4292c6','#08519c'],label=['bin 2, z > 1.25','bin 3, z > 1.85','bin 4, z > 1.85'])
n=sum(map(len,v));A.plot(g,n*.35*np.exp(-g*g/2)/np.sqrt(2*np.pi),'k--',label='expected from the error bars')
A.set(xlabel='published point / its error',ylabel='number of points',title='Where there are no galaxies: errors too large');A.legend(fontsize=9.5,loc='upper right')
F.savefig('hsc-elg-deficit.png',dpi=130)
