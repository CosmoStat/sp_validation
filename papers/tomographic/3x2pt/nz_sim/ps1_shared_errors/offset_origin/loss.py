import glob,numpy as np,pandas as pd
P=.25
# light lost by stars against offset, per star of run 21: catalogue-position flux over centroid flux, same PSF
L=[];W=[];H=[]
for l in open('../run21/cells.txt'):
    s=l.split()[0]
    d=pd.read_parquet(f'../run21/out/{s}_i.parquet');d=d[d.G<18]
    r=np.hypot(d.dx,d.dy)*P;L.append(pd.DataFrame(dict(r=r,star=d.Cstar_3/d.star_3,g60=d.Cg60_3/d.g60_3)))
    m=np.hypot(d.dx-d.dx.median(),d.dy-d.dy.median())*P;W.append(np.median(m))
L=pd.concat(L)
for k in ('star','g60'):
    y=1-L[k];a=np.median((y/L.r**2)[(L.r>.1)&(L.r<.4)]);print(k,'loss = %.2f r^2 ; at 0.2 arcsec %.3f'%(a,a*.04),[ (round(lo,2),round(float(np.median(y[(L.r>lo)&(L.r<lo+.05)])),4)) for lo in np.arange(.05,.35,.05)])
    globals()['a_'+k]=a
print('within-cell star distance from the cell median, arcsec: median over cells %.3f'%np.median(W))
d=pd.concat([pd.read_csv(f,dtype={'s':str}) for f in glob.glob('out/*.csv')],ignore_index=True)
old=[l.split()[0] for l in open('../run21/cells.txt')];d=d[~d.s.isin(old)&~d.s.str.startswith('2643')]
c=np.mean([pd.read_parquet(f'../run21/out/{s}_i.parquet')[['dx','dy']].median().values for s in old],0);print('constant from 16 cells pix',c.round(3),' new-cell mean',d[['dx','dy']].mean().round(3).values, 'west/north arcsec',(d[['dx','dy']].mean()*P).round(3).values)
for k,v in (('none',0),('constant',c),('half+2MASS',.5+d[['nx','ny']].values)):
    r=np.hypot(*(d[['dx','dy']].values-v).T)*P;print(k,'offset median %.3f 90%% %.3f | star loss median %.2f%% 90%% %.2f%% scatter %.2f%% | g60 median %.2f%%'%(np.median(r),np.percentile(r,90),100*a_star*np.median(r**2),100*a_star*np.percentile(r**2,90),100*a_star*np.std(r**2),100*a_g60*np.median(r**2)))
print(len(d),'both positive:',((d.dx>0)&(d.dy>0)).sum(), 'offset range',(np.hypot(d.dx,d.dy)*P).min().round(3),(np.hypot(d.dx,d.dy)*P).max().round(3),'2nd centroid diff pix',(d.fx-d.dx).median().round(3),(d.fy-d.dy).median().round(3))
