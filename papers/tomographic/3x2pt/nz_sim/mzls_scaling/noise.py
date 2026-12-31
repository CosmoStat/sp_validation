"""Real scatter of MzLS z about the prediction, by magnitude and redshift, with fitted error scale and floor."""
import numpy as np,pandas as pd
from scipy.optimize import minimize
m=pd.read_parquet('r.parquet');nm=lambda x:1.4826*np.median(abs(x-np.median(x)))
clean=(m.maskbits==0)&(m.nnb==0)&(m.fracflux_z<.05)&(m.ltype!='PSF')
m['dt']=m.L_z/m.P_z-1;m['dr']=(m.L_z/m.L_r)/(m.P_z/m.P_r)-1
m['qt']=m.Le_z/m.P_z;m['qr']=np.hypot(m.Le_z/m.L_z,m.Le_r/m.L_r)
def fit(d,q):
    # Student-t (4 dof) so that blends do not set the floor
    def L(p): s=np.sqrt((np.exp(p[1])*q)**2+np.exp(2*p[2]));t=(d-p[0])/s;return np.sum(np.log(s)+2.5*np.log1p(t*t/4))
    def G(p): s=np.sqrt((np.exp(p[1])*q)**2+np.exp(2*p[2]));t=(d-p[0])/s;return np.sum(np.log(s)+.5*t*t)
    a=minimize(L,[0,0,-3],method='Nelder-Mead').x;b=minimize(G,[0,0,-2],method='Nelder-Mead').x
    return [round(x,3) for x in(1+a[0],np.exp(a[1]),np.exp(a[2]),1+b[0],np.exp(b[1]),np.exp(b[2]))]
b=[17,20,21,22,22.5,23,23.5,24]
for nme,s in(('all',m.r<24),('spec',m.zs.notna()&(m.r<24)),('clean',clean&(m.r<24))):
    x=m[s];g=x.groupby(pd.cut(x.r,b),observed=True)
    print('\n',nme,len(x));print(g.apply(lambda y:pd.Series(dict(n=len(y),med_tot=np.median(y.dt),nmad_tot=nm(y.dt),quoted=np.median(y.qt),med_r=np.median(y.dr),nmad_r=nm(y.dr),quoted_r=np.median(y.qr),bad_tot=(abs(y.dt)>.5).mean(),bad_r=(abs(y.dr)>.5).mean())),include_groups=False).round(3).to_string())
    print(' factor, scale, floor (robust | gaussian): total',fit(x.dt.values.clip(-1,3),x.qt.values),' r-tied',fit(x.dr.values.clip(-1,3),(x.Le_z/x.L_z).values))
x=m[clean&m.zs.notna()];print('\nby redshift, spec, clean');print(x.groupby(pd.cut(x.zs,[.01,.05,.1,.2,.3,.5,.7,.85,1,1.2,1.4,1.6]),observed=True).apply(lambda y:pd.Series(dict(n=len(y),mag_tot=-2.5*np.log10(1+np.median(y.dt)),mag_r=-2.5*np.log10(1+np.median(y.dr)),err=1.25*nm(y.dt)/len(y)**.5*1.09,nmad=nm(y.dt),quoted=np.median(y.qt))),include_groups=False).round(3).to_string())
