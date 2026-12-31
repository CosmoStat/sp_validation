import numpy as np,pandas as pd,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
import analyse as A
from analyse import load,pairs,summ
from matplotlib.colors import LinearSegmentedColormap
ink,mut,grid='#0b0b0b','#52514e','#e4e3df';B,O='#2a78d6','#eb6834'
plt.rcParams.update({'font.size':11,'axes.edgecolor':mut,'axes.labelcolor':ink,'xtick.color':mut,'ytick.color':mut,'axes.spines.top':False,'axes.spines.right':False,'font.family':'Helvetica'})
dv=LinearSegmentedColormap.from_list('d',['#184f95','#6da7ec','#e9e8e4','#ec835a','#a5290f'])
f,ax=plt.subplots(1,3,figsize=(16,5.3),gridspec_kw=dict(width_ratios=[1.12,1,1]),layout='constrained')
T={b:load(b) for b in 'iz'}
t=T['z'];t=t[t.sc=='1923.051'];a=ax[0]
for k in (1,2): a.axvline(6300/3*k/240,color=mut,lw=.8,ls=':');a.axhline(6300/3*k/240,color=mut,lw=.8,ls=':')
s=a.scatter(t.x/240,t.y/240,c=100*t.r_Cstar_3,cmap=dv,vmin=-12,vmax=12,s=34,edgecolor='white',lw=.5)
a.set(xlabel='x [arcmin]',ylabel='y [arcmin]',aspect='equal');a.set_title('One image: flux error of each star, z band',loc='left',fontsize=12)
c=f.colorbar(s,ax=a,shrink=.8,pad=.02);c.set_label('flux error [%]');c.outline.set_visible(False)
a=ax[1];A.BIN=np.array([0,.25,.5,1,2,4,8]);mid=np.array([.16,.38,.76,1.5,3,6])
for lab,col,key,mk in (('stars',B,'Cstar_3','o'),('galaxies of 0.6 arcsec',O,'Cg60_3','s')):
    S=[pairs(T[b],'r_'+key,clip=.2) for b in 'iz'];m,e,_=summ(np.stack([S[0],S[1]]).sum(0));print(key,(100*m).round(2),(100*e).round(2))
    a.errorbar(mid,100*m,100*e,color=col,marker=mk,ms=8,lw=2,label=lab,mec='white')
S=sum(pairs(T[b],'r_Cstar_3',clip=.2,shuffle=True) for b in 'iz');m,e,_=summ(S)
a.errorbar(mid*1.04,100*m,100*e,color=mut,marker='o',mfc='white',ms=6,lw=1,ls=':',label='stars, shuffled')
a.axhline(0,color=mut,lw=.8);a.set_xscale('log');a.set_xticks([.2,.5,1,2,5],['0.2','0.5','1','2','5']);a.minorticks_off();a.grid(axis='y',color=grid);a.set_axisbelow(True)
a.set(xlabel='separation of the pair [arcmin]',ylabel='flux error shared by the pair [% rms]');a.legend(frameon=False,loc='upper right');a.set_title('Neighbors share the error (i and z)',loc='left',fontsize=12)
a=ax[2];a.axhline(0,color=mut,lw=.8);a.axvline(0,color=mut,lw=.8)
for b,col,mk,l in (('i',B,'o','i band'),('z',O,'s','z band')):
    q=T[b].groupby('sc')[['dx','dy']].median()*.25;a.scatter(-q.dx,q.dy,color=col,marker=mk,s=64,edgecolor='white',lw=1,label=l,zorder=3)
a.add_patch(plt.Circle((0,0),.125,fill=False,color=mut,ls=':'));a.text(-.02,-.155,'half a pixel',color=mut,ha='center',va='top',fontsize=10)
a.set(xlim=(-.32,.2),ylim=(-.2,.32),aspect='equal',xlabel='offset to the east [arcsec]',ylabel='offset to the north [arcsec]');a.legend(frameon=False,loc='lower right',title=None);a.set_title('Star centers minus Gaia, 16 images',loc='left',fontsize=12)
f.savefig('ps1-shared-flux-errors.png',dpi=140,facecolor='white')
