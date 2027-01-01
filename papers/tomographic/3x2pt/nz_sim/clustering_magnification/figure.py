import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from full import *; import json
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,3,figsize=(14,4.3),gridspec_kw=dict(wspace=.3));sc=(.3,3)
n=np.exp(-.5*((ZF-1.08)/.2)**2);n/=n.sum()*.05
from mock import cross
z,m,tr=cross(3,'QSO',sc,lambda x:np.exp(-.5*((x-1.08)/.2)**2),AP[3]);r=np.linalg.solve(matrix(z,'QSO',3,sc),m);u,g=terms(z,'QSO',3,sc,AP[3],n)
a=ax[0];a.axhline(0,c='.8',lw=1);a.plot(z,m-tr,c='#888',label='no correction');a.plot(z,r-tr,c='#c2571a',label='correction as published');a.plot(z,m-u-g-tr,c='#1f5fa8',label='full correction')
a.set(xlabel='redshift of the quasars',ylabel='error in n(z) (per unit redshift)',title='Simulated bin 3: n(z) known',xlim=(.7,2.1));a.legend(frameon=False,fontsize=9)
S=json.load(open('slope.json'));a=ax[1];x=np.arange(4);a.plot(x,[.002,.065,.142,.206],'o',c='#c2571a',ms=8,label='used for HSC');a.plot(x,[S[f'lp_zbest{t}'] for t in TR],'s',c='#1f5fa8',ms=8,label='counted in COSMOS, i < 24.5')
a.set(xticks=x,xticklabels=[f'bin {t}' for t in TR],ylabel='slope of the number counts, s',title='Count slope at the magnitude limit',ylim=(-.02,.45));a.legend(frameon=False,fontsize=9,loc='upper left')
O=json.load(open('spline.json'));a=ax[2];a.axhline(0,c='.8',lw=1);pub=[.008,.0085,.021,.012]
a.errorbar(x,np.zeros(4),yerr=pub,fmt='none',ecolor='#bbb',elinewidth=12,label='published error')
for k,c_,l,o in(('paper','#1f5fa8','full correction, paper\'s slopes',-.13),('COSMOS','#2a8a57','full correction, COSMOS slopes',.0),('DES','#8a5aa8','full correction, DES Y6 slopes',.13)): a.plot(x+o,[O[f'0.3_3|{t}|{k}'][3] for t in TR],'D',c=c_,ms=6,label=l)
a.set(xticks=x,xticklabels=[f'bin {t}' for t in TR],ylabel='change of mean redshift',title='Real HSC bins: change from published',ylim=(-.025,.04));a.legend(frameon=False,fontsize=8.5,loc='upper left')
fig.savefig('hsc-desi-magnification.png',dpi=160,bbox_inches='tight')
