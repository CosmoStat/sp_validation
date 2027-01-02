"""sign.py: do Legacy e1, e2 point along the galaxies in the Pan-STARRS pixel frame?"""
import sys; sys.path.insert(0,'../run23/repo/ps1_forced_photometry'); import numpy as np,pandas as pd,ps1_tractor_jax as P
from pathlib import Path
s='2386.075'; f=f'../run27/fits/{s}/rings.v3.skycell.{s}.stk.i.unconv'; im,iv,h,_=P.load_ps1_band(*(Path(f+e) for e in ('.fits','.wt.fits','.mask.fits')))
R=pd.read_parquet(f'../run27/out/real_{s}.parquet'); e=np.hypot(R.L_shape_e1,R.L_shape_e2); q=R[(R.mr.between(16,20))&~R.pt&(e>.3)&(R.re>4)]
E=[]
for r in q.itertuples():
    a,b=int(round(r.y)),int(round(r.x)); w=20
    if min(a,b)<w or a+w>=im.shape[0] or b+w>=im.shape[1]: continue
    d=im[a-w:a+w+1,b-w:b+w+1]; yy,xx=np.mgrid[a-w:a+w+1,b-w:b+w+1]; dx,dy=xx-r.x,yy-r.y; g=d*np.exp(-.5*(dx**2+dy**2)/8**2); t=g.sum(); q1,q2,q3=(g*dx*dx).sum()/t,(g*dy*dy).sum()/t,(g*dx*dy).sum()/t
    E.append((r.L_shape_e1,r.L_shape_e2,(q1-q2)/(q1+q2),2*q3/(q1+q2)))
E=np.array(E); E=E[np.abs(E[:,2:]).max(1)<1]; print(len(E),'corr e1',np.corrcoef(E[:,0],E[:,2])[0,1].round(3),'e2',np.corrcoef(E[:,1],E[:,3])[0,1].round(3))
jax,jnp,jf=P.jax,P.jnp,P.jaxfit; F=64; kx,ky=jf.kgrid(F); tb=jnp.asarray(P.ensure_hankel_table()['s_hat'],jnp.float32)
yy,xx=np.mgrid[-20:21,-20:21]; psf=np.exp(-.5*(xx**2+yy**2)/2**2); psf=(psf/psf.sum())[None].astype('f4'); pk=jf.psf_to_k(jnp.asarray(psf[:,10:31,10:31]),F)
for g in ((.4,0),(0,.4)):
    T=np.asarray(jf._template_one(jnp.array([0,0,np.log(5),1.,*g],jnp.float32),24.,24.,False,pk,kx,ky,tb,48,F))[0]; y,x=np.mgrid[:48,:48]; x=x-24;y=y-24
    print('template g',g,'pixel e',round((T*(x*x-y*y)).sum()/(T*(x*x+y*y)).sum(),3),round(2*(T*x*y).sum()/(T*(x*x+y*y)).sum(),3))
