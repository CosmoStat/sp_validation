import json,glob,numpy as np,pandas as pd,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
mad=lambda a:1.4826*np.nanmedian(abs(a-np.nanmedian(a)));P=json.load(open('pub.json'))
# error shared by neighbors, with Gaia colors as the truth
rng=np.random.default_rng(2);SH={}
for q in ((0,30),(0,60),(120,240)):
    acc={}
    for f in sorted(glob.glob('res_*.parquet')):
        sc=f[4:-8];t=pd.read_parquet(f);g=pd.read_csv(f'../run21/gaia/{sc}.csv').loc[t.index];G=g.phot_g_mean_mag.values;c=g.bp_rp.values;d=pd.read_csv(f'cat/{sc}.forced_mean.csv').replace(-999,np.nan);cs=np.cos(np.radians(g.dec.median()))
        s,j=cKDTree(np.c_[d.raMean*cs,d.decMean]*3600).query(np.c_[g.ra*cs,g.dec]*3600);y=d.iFPSFFlux.values[j];V={v:t['d_'+v].values+np.log(t.w12.values) for v in('stack 3x3','warps 3x3')};V['public forced PSF']=np.where((s<1)&(y>0),np.log(np.where(y>0,y,1)),np.nan)
        ok=(c>.7)&(c<2.2)&(G<18.3)&(g.ruwe.values<1.4)&np.all([np.isfinite(v) for v in V.values()],0);xy=np.c_[t.x,t.y][ok]*.25;p=cKDTree(xy).query_pairs(q[1],output_type='ndarray');sep=np.hypot(*(xy[p[:,0]]-xy[p[:,1]]).T);p=p[sep>q[0]]
        for v,l in V.items():
            z=(l+.4*np.log(10)*G)[ok];k=np.ones(len(z),bool)
            for _ in range(4): e=z-np.polyval(np.polyfit(c[ok][k],z[k],4),c[ok]);k=abs(e-np.median(e[k]))<4*mad(e)
            e=np.where(k,e-np.median(e[k]),np.nan);a=e[p[:,0]]*e[p[:,1]];acc.setdefault(v,[]).append(a[np.isfinite(a)])
    for v,a in acc.items():
        a=np.concatenate(a);m=a.mean();b=np.std([rng.choice(a,len(a)).mean() for _ in range(300)]);SH[f'{q}|{v}']=(m*1e4,b*1e4,len(a));print(q,v,'covariance %.2f +- %.2f e-4 -> shared %.2f%%'%(m*1e4,b*1e4,100*np.sign(m)*abs(m)**.5),len(a))
json.dump(SH,open('shared.json','w'))
ink,mut='#0b0b0b','#52514e';plt.rcParams.update({'font.size':11,'font.family':'Helvetica Neue','axes.edgecolor':'#c3c2b7','text.color':ink,'axes.labelcolor':mut,'xtick.color':mut,'ytick.color':mut})
F,ax=plt.subplots(1,3,figsize=(16,5.1),gridspec_kw=dict(width_ratios=[1,1,1.25]),layout='constrained');t=pd.read_parquet('res_1923.051.parquet')
cm=matplotlib.colors.LinearSegmentedColormap.from_list('d',['#2a78d6','#f0efec','#e34948'])
for a,v,T in((ax[0],'stack 3x3','On the stacked image (our method now)'),(ax[1],'warps 3x3','On 22 single exposures, then averaged')):
    d=t['d_'+v];d=100*(d-d.median());m=d.notna()&t['d_stack 3x3'].notna()&t['d_warps 3x3'].notna();h=a.scatter(t.x[m]*.25/60,t.y[m]*.25/60,c=d[m],cmap=cm,vmin=-8,vmax=8,s=24,edgecolor='#a5a49c',lw=.3);a.set_aspect('equal');a.set_title(T,loc='left',fontsize=12,color=ink);a.set_xlabel('x (arcmin)')
    for k in(1,2):
        a.axvline(k*6255*.25/180,color='#898781',ls=':',lw=.8);a.axhline(k*6265*.25/180,color='#898781',ls=':',lw=.8)
ax[0].set_ylabel('y (arcmin)');F.colorbar(h,ax=ax[:2],label='flux error of each star (%)',shrink=.85,pad=.01)
L=[('public stack PSF','Public catalog, stack'),('stack 3x3','Our method, stack'),('3 arcsec','3 arcsec aperture, stack'),('warps 3x3','Our method, single exposures'),('public forced PSF','Public catalog, single exposures')]
b=ax[2];mk=dict(zip(P,'osD^'))
for i,(k,l) in enumerate(L):
    col='#eb6834' if 'stack' in k else '#898781' if 'arcsec' in k else '#2a78d6';y=len(L)-1-i;vals=[P[s][k] for s in P]
    for n,(s,x) in enumerate(zip(P,vals)): b.errorbar(x[0],y+.18-.12*n,xerr=x[1],fmt=mk[s],color=col,ms=7,mec='white',mew=.8,lw=1.3,label=s if i==0 else None)
    b.text(5.3,y,'%.1f%%'%np.mean([x[0] for x in vals]),va='center',ha='left',color=ink,fontweight='bold')
b.set_yticks(range(len(L)));b.set_yticklabels([l for _,l in L][::-1],color=ink);b.set_xlim(0,6);b.set_ylim(-.6,len(L)-.3);b.grid(axis='x',color='#e1e0d9',lw=.7);b.set_axisbelow(True);b.set_xlabel('scatter of star fluxes around the Gaia color sequence (%)');b.set_title('Judged by Gaia, without Pan-STARRS data',loc='left',fontsize=12,color=ink);b.text(5.3,len(L)-.5,'mean',color=mut,va='center')
from matplotlib.lines import Line2D
b.legend(handles=[Line2D([],[],marker=mk[s],color=mut,ls='',ms=7,label=s) for s in P],title='image (skycell)',fontsize=9,title_fontsize=9,frameon=False,loc='lower right',bbox_to_anchor=(.87,.02))
for a in ax: a.spines[['top','right']].set_visible(False)
F.savefig('ps1-single-exposures.png',dpi=130)
