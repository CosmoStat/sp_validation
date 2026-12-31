"""Predict MzLS z (and BASS r) from deep HSC g r i z y with plain EAZY templates at the known redshift; measure real scatter."""
import json,os,numpy as np,pandas as pd,glob
from scipy.optimize import nnls
CFG=json.load(open(os.environ['MZLS_SCALING_CONFIG']))
ld=lambda f:(lambda x:(x[:,0]/1e4,np.clip(x[:,1],0,None)))(np.loadtxt(f))
C={b:ld(CFG['filters'][b]) for b in ('u','g','r','i','z','Lg','Lr','Lz')}   # u to z: UNIONS-like; L: BASS g, r and MzLS z
B=['g','r','i','z','Lg','Lr','Lz']
wg=np.exp(np.linspace(np.log(.12),np.log(1.3),2200));ez=[]
for f in sorted(glob.glob(CFG['eazy_templates'])): x=np.loadtxt(f);ez.append(np.interp(wg,x[:,0]/1e4,x[:,1]*x[:,0]**2))
ez=np.array(ez);ez/=np.median(ez,1,keepdims=True)
zg=np.arange(.01,1.7,.005)
def grid(T):
    o=np.zeros((len(zg),len(T),len(B)))
    for a,z in enumerate(zg):
        for b,n in enumerate(B): l,s=C[n];R=np.interp(wg*(1+z),l,s,left=0,right=0);o[a,:,b]=(T@R)/R.sum()
    return o
if __name__=="__main__":
    m=pd.read_parquet('m.parquet');m['zt']=m.zs.fillna(m.zph)
    m=m[(m.zt>.012)&(m.zt<1.65)&(m.L_z>0)&(m.nobs_z>0)&(m.Le_z<50)].reset_index(drop=True)
    X=grid(ez);iz=np.clip(np.round((m.zt-zg[0])/.005).astype(int),0,len(zg)-1).values
    F=m[['f_g','f_r','f_i','f_z']].values;E=np.hypot(m[['e_g','e_r','e_i','e_z']].values,.02*F)
    P=np.empty((len(m),3))
    for k in range(len(m)):
        A=X[iz[k]];co,_=nnls((A[:,:4]/E[k]).T,F[k]/E[k]);P[k]=co@A[:,4:]
    m['P_g'],m['P_r'],m['P_z']=P.T
    m.to_parquet('r.parquet');print(len(m),m.zs.notna().sum())
