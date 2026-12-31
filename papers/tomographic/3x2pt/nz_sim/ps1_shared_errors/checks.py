import json,numpy as np,pandas as pd,analyse as A
from analyse import nm,load,pairs,summ
meta=json.load(open('release_meta.json'))
print('real release values: ln(GAaP at catalogue position x release ac / 6 arcsec)')
for s in open('cells_pilot.txt').read().split():
    for b in 'iz':
        q=pd.read_parquet(f'out/{s}_{b}.parquet');q=q[(q.G<18)&(q.off<.75)];print(s,b,'%.3f'%np.log(meta[s]['ap_corr'][b]*q.Cstar_3/q.w24).median())
i,z=load('i'),load('z')
for b,t in (('i',i),('z',z)):
    d=np.hypot(t.dx,t.dy)*.25;print(b,'offset arcsec median %.3f, 16-84%% %s'%(d.median(),np.percentile(d,[16,84]).round(3)),' loss from position ln(C/centred) median %.3f nmad %.4f'%(np.log(t.Cstar_3/t.star_3).median(),nm(np.log(t.Cstar_3/t.star_3))),'g60 %.3f'%np.log(t.Cg60_3/t.g60_3).median(),'G<16 nmad %.4f'%nm(t.r_Cstar_3[t.G<16]), 'ruwe<1.1 %.4f'%nm(t.r_Cstar_3[t.ruwe<1.1]))
    print('  num quartiles',t.dropna(subset=['num']).groupby(pd.qcut(t.num.dropna(),4),observed=True).r_Cstar_3.agg(nm).round(4).values)
    A.BIN=np.array([0,.25,.5,1,2,4,8,16.])
    for k in ('Cstar_3','Cg60_3'):
        m,e,n=summ(pairs(t,'r_'+k,clip=.2));print('  ',k,' '.join(f'{100*x:.1f}±{100*y:.1f}' for x,y in zip(m,e)),n.astype(int)[:4])
m=i.merge(z,on=['sc','ra','dec'],suffixes=('_i','_z'));o=lambda a,b:np.corrcoef(a.clip(-.15,.15),b.clip(-.15,.15))[0,1]
print('i-z corr of errors: catalogue pos %.2f, centred %.2f; offsets i vs z corr dx %.2f dy %.2f'%(o(m.r_Cstar_3_i,m.r_Cstar_3_z),o(m.r_star_3_i,m.r_star_3_z),np.corrcoef(m.dx_i,m.dx_z)[0,1],np.corrcoef(m.dy_i,m.dy_z)[0,1]))
m['x'],m['y']=m.x_i,m.y_i
for k in ('Cstar_3','Cg35_3','Cg60_3','star_3','g60_3'):
    m['c']=m[f'r_{k}_i']-m[f'r_{k}_z'];mm,e,n=summ(pairs(m,'c',clip=.25));print('colour error',k,'%.4f'%nm(m.c),'shared <15 arcsec, <30, <1 arcmin',(100*mm[:3]).round(1),(100*e[:3]).round(1))
# PS1's own catalogue against Gaia and against the image
from scipy.spatial import cKDTree
g=pd.read_csv('gaia/2192.005.csv');g=g[g.phot_g_mean_mag<18.5];q=pd.read_csv('/Users/cm280186/data/public/ps1/dr2-stacks/skycell-2192.005/ps1dr2_stack.csv');k=np.cos(np.radians(40))
d,j=cKDTree(np.c_[g.ra*k,g.dec]).query(np.c_[q.raStack*k,q.decStack]);u=d<1/3600
print('PS1 DR2 catalogue - Gaia [arcsec] n',u.sum(),'dRA %.3f dDec %.3f'%(np.median((q.raStack[u].values-g.ra.values[j[u]])*k)*3600,np.median(q.decStack[u].values-g.dec.values[j[u]])*3600))
s=pd.read_parquet('out/2192.005_i.parquet');print('image - Gaia [arcsec] east %.3f north %.3f'%(-s.dx.median()*.25,s.dy.median()*.25))
