"""HSC x DESI (arXiv:2511.18133) magnification correction: reproduce it, then change one ingredient at a time."""
import numpy as np, pandas as pd, pyccl as ccl
H=.6777; OM=.258868+.048252
C=ccl.Cosmology(Omega_c=.258868,Omega_b=.048252,h=H,sigma8=.8,n_s=.95,transfer_function='eisenstein_hu')
chi=lambda z: ccl.comoving_radial_distance(C,1/(1+np.asarray(z,float)))
Hz=lambda z: 100*H*ccl.h_over_h0(C,1/(1+np.asarray(z,float)))
c=299792.458
ELL=np.geomspace(1,3e5,1500)
def wth(theta_deg,z):
    "projected matter correlation at angle theta, for matter at z"
    P=ccl.nonlin_matter_power(C,(ELL+.5)/chi(z),1/(1+z))
    return Hz(z)/c/chi(z)**2*ccl.correlation(C,ell=ELL,C_ell=P,theta=theta_deg,type='NN',method='FFTLog')
ZG=np.concatenate([[.01],np.arange(.025,3.0,.05)])
LR=np.geomspace(.005,8,60)   # comoving separation, Mpc/h
TAB=np.array([wth(np.degrees(LR/H/chi(z)),z) for z in ZG])
def wbar(z,sc,scale=1.):
    "average over sc (Mpc/h) with weight 1/r, at separations multiplied by `scale`"
    r=np.linspace(sc[0],sc[1],101); k=np.array([np.interp(np.log(r*scale),np.log(LR),t) for t in TAB])
    w=np.array([np.interp(z,ZG,k[:,i]) for i in range(len(r))]); W=1/r/np.trapezoid(1/r,r)
    return np.trapezoid(w*W,r)
G={(.3,3):(.47585346685220986,.2755655035016896),(1,5):(.3431763273863235,.3914273704554439)}
AP={1:-.996,2:-.837,3:-.646,4:-.485}
def line(x,y):
    x,y=np.array(x),np.array(y)
    def f(z):
        i=np.clip(np.searchsorted(x,z)-1,0,len(x)-2); return y[i]+(y[i+1]-y[i])/(x[i+1]-x[i])*(z-x[i])
    return f
s=np.array([.4,.47,.54,.6265,.713,.7865,.86,.92,1.02]); n=np.array([.4,.4725,.545,.632,.719,.785,.851,.92,1.024])
lrg=line((s+n)/2,[1.008,.954,.988,1.040,1.047,.999,.957,.914,1.078])
ALS={'BGS_ANY':line([.211,.352],2.5*np.array([.81,.80])-1),'LRG':lambda z:2.5*lrg(z)-1,
     'ELGnotqso':line([.95,1.35],2.5/np.log(10)*np.array([1.258148799455872,1.5334325766616752])-1),
     'QSO':line([1.44,2.27,2.75],2.5*np.array([.099,.185,.244])-1)}
BS={'BGS_ANY':(.60646037,.52389492),'LRG':(.23553567,1.3458994),'ELGnotqso':(.15487521,.59464828),'QSO':(.25207547,.71020952)}
def matrix(z,tr,tomo,sc,angle=False,ap=None,ds=0.,als=None,terms=('ug','gu')):
    sc=tuple(sc);g=G[sc];ap=AP[tomo] if ap is None else ap
    w0=np.array([wbar(x,sc) for x in z]); bp=g[0]*(1+z)**g[1]*np.sqrt(.1/w0); bs=BS[tr][0]*(1+z)**2+BS[tr][1]
    X=chi(z);dz=np.mean(np.diff(z));K=3*(100*H)**2*OM/c;M=np.eye(len(z));hz=Hz(z)
    a=(als or ALS[tr])
    for i in range(len(z)):
        for j in range(len(z)):
            if j<i and 'ug' in terms:
                wj=wbar(z[j],sc,X[j]/X[i]) if angle else w0[j]
                M[i,j]=(a(z[i])+ds)/(bp[i]*bs[i])*bp[j]*K*(1+z[j])/hz[j]*(X[i]-X[j])/X[i]*X[j]*dz*wj/w0[i]
            if j>i and 'gu' in terms:
                M[i,j]=ap/bp[i]*K*(1+z[i])/hz[i]*(X[j]-X[i])/X[j]*X[i]*dz
    return M
B={1:(0,.8),2:(.3,1.3),3:(.3,2.1),4:(.7,2.1)}
TR={1:['BGS_ANY','LRG'],2:['BGS_ANY','LRG','QSO'],3:['LRG','ELGnotqso','QSO'],4:['LRG','ELGnotqso','QSO']}
import os
R=os.path.join(os.environ.get('HSC_DESI_REPO','desi-y3-hsc'),'results/distributions/')
def load(tag): return pd.read_parquet(R+f'{tag}_v_1p1/nz_res_{tag}_v_1p1.parquet')
def merge(zs,vs,es):
    zz=np.unique(np.round(np.concatenate(zs),4));a=np.zeros(len(zz));b=a.copy()
    for z,v,e in zip(zs,vs,es): k=np.searchsorted(zz,np.round(z,4));a[k]+=v/e**2;b[k]+=1/e**2
    return zz,a/b,b**-.5
def summary(z,v,t):
    m=(z>=B[t][0])&(z<=B[t][1]);A=np.trapezoid(v[m],z[m]);return np.trapezoid(v[m]*z[m],z[m])/A
