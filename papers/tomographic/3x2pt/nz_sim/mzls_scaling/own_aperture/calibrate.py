"""Predicted MzLS z, aperture-to-total factor learnt in the other half of the sky, and the real error of aperture fluxes."""
import glob,numpy as np,pandas as pd
from scipy.optimize import nnls,least_squares
from predict import ez,grid,zg
nm=lambda x:1.4826*np.median(abs(x-np.median(x)))
d=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('ap_z_*.parquet'))]).drop_duplicates(['ra','dec'])
d=d[(d.type==0)&(d.maskbits==0)&(d.msk<.02)&(d.r<24)&(d.f_u>0)].copy();d['zt']=d.zs.fillna(d.zph);d=d[(d.zt>.012)&(d.zt<1.65)].reset_index(drop=True)
X=grid(ez);iz=np.clip(np.round((d.zt-zg[0])/.005).astype(int),0,len(zg)-1).values;F=d[['f_g','f_r','f_i','f_z']].values;E=np.hypot(d[['e_g','e_r','e_i','e_z']].values,.02*F);P=np.empty((len(d),3))
for k in range(len(d)): A=X[iz[k]];co,_=nnls((A[:,:4]/E[k]).T,F[k]/E[k]);P[k]=co@A[:,4:]
d['P_g'],d['P_r'],d['P_z']=P.T
T=3.631/.9905;d['A']=(d.ap-d.nbf)*T;d['Ae']=d.ape*T*d.pull
d['fold']=(d.cell//100000+d.cell%100000)//6%2
a=np.log(d.re.clip(.1,3));b=(d.x_MAG_APER_3s_i-d.x_i).clip(-.1,1.5);c=(d.x_MAG_APER_2s_i-d.x_MAG_APER_3s_i).clip(0,1.2)
Q=np.c_[np.ones(len(d)),a,a*a,b,b*b,c,c*c,a*b,a*c];d['fac']=np.nan
for f in(0,1):
    t=((d.fold!=f)&(abs(d.nbf)<.1*d.ap)).values;g=lambda p:(d.A[t]-d.P_z[t]*np.exp(Q[t]@p))/np.hypot(d.Ae[t],.05*d.P_z[t])
    p=least_squares(g,np.r_[-.3,np.zeros(8)],loss='soft_l1').x;h=(d.fold==f).values;d.loc[h,'fac']=np.exp(Q[h]@p)
d['Z']=d.A/d.fac;d['Ze']=d.Ae/d.fac
d.to_parquet('cal.parquet')
d['res']=d.Z/d.P_z-1;d['tr']=(d.L_z.astype(float)/d.L_r.astype(float))/(d.P_z/d.P_r)-1;d['q']=d.Ze/d.P_z;d['ql']=d.Le_z.astype(float)/d.P_z
b=pd.cut(d.r,[17,20,21,22,22.5,23,23.5,24])
print(len(d),'spec',d.zs.notna().sum(),'factor quantiles',d.fac.quantile([.05,.5,.95]).round(3).tolist())
print(d.groupby(b,observed=True).apply(lambda y:pd.Series(dict(n=len(y),listed=y.listed.mean(),med=y.res.median(),nmad_ap=nm(y.res),quoted_ap=y.q.median(),pull=nm(y.res/y.q),nmad_tied=nm(y.tr[y.listed]),model_fit_err=y.ql[y.listed].median(),unl_med=y.res[~y.listed].median(),unl_nmad=nm(y.res[~y.listed]) if (~y.listed).sum()>9 else np.nan)),include_groups=False).round(3).to_string())
for f in(0,1): print('fold',f,(d.res[(d.fold==f)&(d.r<22)]).median().round(4))
