import json,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as p
p.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
f=np.load('fig.npz');z=f['ZD'];g=f['GAL'];s=g&(z>.78);P=json.load(open('planted.json'))
F,a=p.subplots(1,3,figsize=(16,5),constrained_layout=True);c=['#0072B2','#D55E00']
for b in(0,1):
    a[0].errorbar(z[s]+.006*(b-.5),(f['Y']-f['n'])[b][s],f['E'][b][s],fmt='o',color=c[b],capsize=2,label=f'bin {b+1}: points minus final n(z)')
    a[0].plot(z[s],(f['T']*f['r'][b])[s],color=c[b],lw=2.2,label=f'bin {b+1}: magnification, measured slopes')
    a[0].plot(z[s],(f['r'][b])[s]*1.5,color=c[b],lw=1.2,ls=':')
a[0].plot([],[],':',color='#444',label='dotted: if every slope were 1.5');a[0].axhline(0,color='#888',lw=.8);a[0].set(xlabel='redshift of the reference galaxies',ylabel='excess in n(z), per unit redshift',title='Magnification explains little of the excess',ylim=(-.5,1.95));a[0].legend(fontsize=9.5,loc='upper left')
x=np.arange(4);sg=np.array([.012,.008,.009,.024])
a[1].bar(x,2*sg,bottom=-sg,width=.8,color='#e4e4e4',label='DES error on the mean redshift')
for k,l,m,co in(('quasars -0.3|single','one slope, as DES','o','#0072B2'),('quasars -0.3|two','one for galaxies, one for quasars','s','#009E73'),('quasars -0.3|none','no magnification at all','^','#D55E00')):
    a[1].plot(x+{'o':-.2,'s':0,'^':.2}[m],P[k]['bias'],m,ms=8,color=co,label=l)
a[1].plot(x,[.013,.013,.007,.012],'k_',ms=26,mew=2,label='shift DES found from clustering');a[1].axhline(0,color='#888',lw=.8);a[1].set(xticks=x,xticklabels=[f'bin {i}' for i in range(1,5)],ylabel='shift of the mean redshift',title='Simulated data: bias of each choice',ylim=(-.026,.048));a[1].legend(fontsize=9.5,loc='upper left')
ref=np.array([.651,.493,.26,.14]);pub=np.array([.57,-.55,-.76,-.19]);pe=[.16,.13,.13,.09];our=np.array([.22,-.97,-1.12,-.21]);oe=[.22,.17,.18,.11]
a[2].bar(x,.57*ref,width=.75,color='#F0C36D',label='magnification expected (slope 0.57)');a[2].errorbar(x-.1,pub,pe,fmt='o',color='#0072B2',capsize=3,label='DES paper, DESI references');a[2].errorbar(x+.1,our,oe,fmt='s',color='#444',mfc='w',capsize=3,label='our own pair counts')
a[2].axhline(0,color='#888',lw=.8);a[2].set(xticks=x,xticklabels=[f'bin {i}' for i in range(1,5)],ylabel='mean excess in n(z), 1.1 < z < 1.6',title='DESI emission-line galaxies: wrong sign',ylim=(-1.45,1.5));a[2].legend(fontsize=9.5,loc='upper right')
F.savefig('des-y6-one-slope.png',dpi=140)
