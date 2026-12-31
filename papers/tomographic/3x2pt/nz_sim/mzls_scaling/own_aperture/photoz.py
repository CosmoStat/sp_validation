"""Photo-z for galaxies without a UNIONS z, with MzLS z from each route. Usage: photoz.py SEED"""
import sys,numpy as np,pandas as pd
from scipy.optimize import nnls
from predict import CFG,wg,ez,C
SEED=int(sys.argv[1]);rng=np.random.default_rng(SEED);B=['u','g','r','i','Lz','Lr'];zg=np.arange(.01,1.7,.01)
M1=dict(u=25.83,g=26.73,r=26.53,i=25.48);FL=np.array([.12,.057,.03,.03]);s=np.array([10**(.4*(23.9-M1[b])) for b in 'ugri'])
def grid(T):
    o=np.zeros((len(zg),len(T),len(B)))
    for a,z in enumerate(zg):
        for b,n in enumerate(B): l,q=C[n];R=np.interp(wg*(1+z),l,q,left=0,right=0);o[a,:,b]=(T@R)/R.sum()
    return o
m=pd.read_parquet('cal.parquet');m=m[(m.r>21)&(m.zt>.02)&(m.zt<1.6)].sample(16000,random_state=SEED).reset_index(drop=True);N=len(m)
for c in('L_r','Le_r','L_z','Le_z'): m[c]=m[c].astype(float)
F=m[['f_u','f_g','f_r','f_i']].values;O=F+s*rng.normal(size=F.shape);Fr=F[:,2];g=O[:,2]/Fr;iz=np.clip(np.round((m.zt-zg[0])/.01).astype(int),0,len(zg)-1).values
L=(m.listed&(m.L_z.abs()>0)&(m.Le_z<50)).values;T5=L&(m.L_r/m.Le_r>5).values;big=1e6
lt=np.where(L,np.log(np.clip(Fr/m.L_r,.2,5)),np.nan);qb=pd.qcut(m.r,12,labels=False).values;typ=np.array([np.nanmedian(lt[qb==q]) for q in range(12)])[qb]
fr=np.where(L,m.Le_r/m.L_r,0);eu=1.5*s[2]/Fr                                   # total r of UNIONS: 1.5 times the aperture noise, a guess
Pz=m.P_z.values*g;ap=m.Z.values*g;ae=m.Ze.values;nL=np.nan_to_num
no=np.zeros(N);O1=lambda x,e,t,ok:(np.where(ok,nL(x),0),np.where(ok,nL(e,nan=big),big),np.where(ok,nL(t),0))
tot=np.exp(typ)*g*(1+eu*rng.normal(size=N));al=np.ones(N,bool)
nl=1.2*nL(m.Le_z.values)*np.exp(typ)
DAT={'as now':O1(m.L_z*O[:,2]/m.L_r,1.2*m.Le_z*O[:,2]/m.L_r,fr,T5),
 'total':O1(m.L_z*tot,nl,eu,L),
 'aperture':O1(ap,ae,no,al),
 'aperture sim':O1(Pz+ae*rng.normal(size=N),ae,no,al),
 'model-fit sim':O1(Pz+nl*rng.normal(size=N),nl,no,L)}
sh=np.arange(N);o_=np.argsort(m.r.values)
for a in range(0,N,40): k=o_[a:a+40];sh[k]=rng.permutation(k)
DAT['aperture shuffled']=O1((m.Z/m.f_r).values[sh]*O[:,2],ae,no,al)
G0=grid(ez);R=[]
for fo in(0,1):
    tr=np.where(m.fold!=fo)[0];te=np.where(m.fold==fo)[0];zp=np.ones(4)
    for it in range(3):
        co=np.empty((len(tr),12));q=np.empty((len(tr),4))
        for j,k in enumerate(tr): A=G0[iz[k]][:,:4];f=F[k]*zp;e=np.hypot(.02*f,.3*s);co[j],_=nnls((A/e).T,f/e);q[j]=co[j]@A/f
        r=np.median(q,0);zp*=r/r[2]
    lib=co[rng.choice(len(tr),500,replace=False)];lib/=(lib@ez)[:,np.argmin(abs(wg-.6))][:,None].clip(1e-9);Gc=grid(lib@ez);Gt=Gc[:,:,4]*Gc[:,:,2]/Gc[:,:,5]   # only fluxes scaled through Legacy r carry r / Legacy r
    bu=np.array([co[j]@G0[iz[k]][:,4] for j,k in enumerate(tr)]);bt=bu*np.array([(co[j]@G0[iz[k]][:,2])/(co[j]@G0[iz[k]][:,5]) for j,k in enumerate(tr)])
    mb=np.clip(((m.r.values-17)/.5).astype(int),0,13);PR=np.empty((14,len(zg)))
    for b in range(14):
        w=np.exp(-.5*((m.r.values[tr]-17.25-.5*b)/.3)**2);h=np.bincount(iz[tr],w,len(zg));kk=np.exp(-.5*(np.arange(-24,25)/6.)**2);h=np.convolve(h,kk/kk.sum(),'same');PR[b]=np.log(h/h.sum()+3e-4)
    for v in ['none',*DAT]:
        f=(O*zp)[te];e=np.hypot(s*zp,FL*abs(O*zp))[te];g_=Gc[:,:,:4]
        if v!='none':
            x0,e0,t0=DAT[v];best=bt if v=='as now' else bu;ok=(e0[tr]<big)&(m.r.values[tr]<23);zf=np.median(best[ok]/(x0[tr]/g[tr])[ok]);x=x0[te]*zf
            f=np.c_[f,x];e=np.c_[e,np.sqrt((e0[te]*zf)**2+(.07*x)**2+(t0[te]*x)**2)];g_=np.dstack([Gc[:,:,:4],Gt if v=='as now' else Gc[:,:,4]])
        gg=g_.reshape(-1,g_.shape[2]).astype('f4');zb=np.empty(len(te))
        for a in range(0,len(te),500):
            w=(1/e[a:a+500]**2).astype('f4');ft=(w*f[a:a+500].astype('f4'))@gg.T;tt=w@(gg*gg).T;Lk=(.5*np.maximum(ft,0)**2/tt).reshape(len(w),len(zg),-1);Lk-=Lk.max((1,2),keepdims=True)
            zb[a:a+500]=zg[(np.exp(Lk).sum(2)*np.exp(PR[mb[te[a:a+500]]])).argmax(1)]
        R.append(pd.DataFrame(dict(i=te,v=v,zb=zb)))
R=pd.concat(R)
for c in('zt','r','cell','listed'): R[c]=m[c].values[R.i]
R['spec']=m.zs.notna().values[R.i];R['used_now']=T5[R.i];R['s']=SEED;R.to_parquet(f'pz_{SEED}.parquet');print(SEED,N,L.mean(),T5.mean())
