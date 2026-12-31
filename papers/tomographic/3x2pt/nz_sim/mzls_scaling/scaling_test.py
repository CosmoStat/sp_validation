"""Photo-z with MzLS z scaled by r / Legacy r, real and injected. Usage: scaling_test.py spec|phot SEED 0|1 (without, with z).
Fixed library built from training galaxies, prior p(z|r), UNIONS-depth u g r i (z) from deep data, REAL MzLS z tied through r."""
import numpy as np,pandas as pd,glob,sys
from scipy.optimize import nnls
import json,os
from predict import CFG,wg,ez,C
SAMP=sys.argv[1];SEED=int(sys.argv[2]);rng=np.random.default_rng(SEED)
B=['u','g','r','i','z','Lz','Lr'];zg=np.arange(.01,1.7,.01)
M1=dict(u=25.83,g=26.73,r=26.53,i=25.48,z=25.43)                    # 1 sigma, lensing-weighted survey median
FL=np.array([.12,.057,.03,.03,.05])                                 # model floors learnt by frostz (r, i rounded up)
K=np.load(CFG['learnt_correction']);kn,c=K['um'],K['ln_factor'];kf=c.copy();kf[kn>.93]=c[np.argmax(kn>.88)]   # the runaway beyond 0.93 um alone
spike=np.exp(np.interp(np.log(wg),np.log(kn),c)-np.interp(np.log(wg),np.log(kn),kf))
def grid(T,bands=B):
    o=np.zeros((len(zg),len(T),len(bands)))
    for a,z in enumerate(zg):
        # Madau-like cut is irrelevant below z=1.7 for u; only Lyman limit region is affected
        for b,n in enumerate(bands): l,s=C[n];R=np.interp(wg*(1+z),l,s,left=0,right=0);o[a,:,b]=(T@R)/R.sum()
    return o
m=pd.read_parquet('r.parquet');m=m[(m.maskbits==0)&(m.r<24)&(m.f_u>0)&(m.L_r>0)]
if SAMP=='spec': m=m[m.zs.notna()&(m.zs<1.6)];m['zz']=m.zs
else: m=m[(m.zph>.02)&(m.zph<1.6)&(m.r>21)];m['zz']=m.zph;m=m.sample(20000,random_state=SEED)
m=m.reset_index(drop=True);N=len(m);fold=(m.cell.values//100000+m.cell.values%100000)//6%2
F=m[['f_u','f_g','f_r','f_i','f_z']].values;s=np.array([10**(.4*(23.9-M1[b])) for b in 'ugriz'])
O=F+s*rng.normal(size=F.shape)
tie=O[:,2]/m.L_r.values;Lz=m.L_z.values*tie;Le=m.Le_z.values*tie
G0=grid(ez);iz=np.clip(np.round((m.zz-zg[0])/.01).astype(int),0,len(zg)-1).values
FLO=[.035,.07,.10]
VAR={'none':None,'as learnt':(1,*CFG['learnt_noise'])}
for k in('tied','shrunk','inj+r noise','inj'):
    for x in FLO: VAR[f'{k} {x:.3f}']=(0,1.2,x)
Fr=F[:,2];fr=m.Le_r.values/m.L_r.values                          # fractional error of Legacy r
lt=np.log(Fr/m.L_r.values);typ=np.zeros(N);qb=pd.qcut(m.r,12,labels=False).values
for q in range(12): typ[qb==q]=np.median(lt[qb==q])
SI=.065;w_=SI**2/(SI**2+fr**2);ts=np.exp(w_*lt+(1-w_)*typ)*O[:,2]/Fr;sh_e=np.sqrt(1/(1/SI**2+1/fr**2))
Pt=m.P_z.values/m.P_r.values*Fr;nz=1.2*m.Le_z.values*np.exp(typ)*rng.normal(size=N)
DAT={'tied':(Lz,Le,fr),'shrunk':(m.L_z.values*ts,m.Le_z.values*ts,sh_e),
 'inj':((Pt+nz)*O[:,2]/Fr,Le,0*fr),'inj+r noise':((Pt+nz)*np.clip(1+fr*rng.normal(size=N),.3,3)*O[:,2]/Fr,Le,fr)}
print('SHRINK weight by r',pd.Series(w_).groupby(qb).median().round(2).tolist())
sh=np.arange(N);o_=np.argsort(m.r.values)
for a in range(0,N,40): k=o_[a:a+40];sh[k]=rng.permutation(k)
R=[];zp_out=[]
for fo in(0,1):
    tr=np.where(fold!=fo)[0];te=np.where(fold==fo)[0]
    zp=np.ones(5)
    for it in range(3):                                             # band zero points and best-fit coefficients at the true redshift
        co=np.empty((len(tr),12));q=np.empty((len(tr),5))
        for j,k in enumerate(tr):
            A=G0[iz[k]][:,:5];f=F[k]*zp;e=np.hypot(.02*f,.3*s);co[j],_=nnls((A/e).T,f/e);q[j]=co[j]@A/f
        r=np.median(q,0);zp*=r/r[2]
    lib=co[rng.choice(len(tr),500,replace=False)];lib/=(lib@ez)[:,np.argmin(abs(wg-.6))][:,None].clip(1e-9)
    T=lib@ez;Gc=grid(T);Gs=grid(T*spike,['Lz'])[:,:,0]*Gc[:,:,2]/Gc[:,:,6];Gc[:,:,5]*=Gc[:,:,2]/Gc[:,:,6]   # Legacy r -> tying r, per template
    # Lz factor refitted for clean and spiked library, at the true redshift
    best=np.empty((len(tr),2));
    for j,k in enumerate(tr):
        A=G0[iz[k]];l,ss=C['Lz'];tr_=co[j]@A[:,2]/(co[j]@A[:,6]);best[j,0]=co[j]@A[:,5]*tr_
        RR=np.interp(wg*(1+zg[iz[k]]),l,ss,left=0,right=0);best[j,1]=((co[j]@ez)*spike)@RR/RR.sum()*tr_
    ltr=(m.L_z*F[:,2]*zp[2]/m.L_r).values[tr];zl=[np.median(best[:,q]/ltr) for q in(0,1)];zi=np.median(best[:,0]/((m.P_z*F[:,2]/m.P_r).values[tr]*zp[2]));ZF={k:np.median(best[:,0]/(DAT[k][0]*Fr/O[:,2])[tr]) for k in DAT};zp_out.append((zp.round(3),np.round(zl,3)))
    # prior: smoothed counts of training redshifts near each r
    mb=np.clip(((m.r.values-17)/.5).astype(int),0,13);PR=np.empty((14,len(zg)))
    for b in range(14):
        w=np.exp(-.5*((m.r.values[tr]-17.25-.5*b)/.3)**2);h=np.bincount(iz[tr],w,len(zg));kk=np.exp(-.5*(np.arange(-24,25)/6.)**2);h=np.convolve(h,kk/kk.sum(),'same');PR[b]=np.log(h/h.sum()+3e-4)
    for cfg,bs in [(('no z',[0,1,2,3]),('with z',[0,1,2,3,4]))[int(sys.argv[3])]]:
        for v,par in VAR.items():
            
            f=(O*zp)[te][:,bs];e=np.hypot(s*zp,FL*abs(O*zp))[te][:,bs];g=Gc[:,:,bs]
            if par:
                
                nm_=v.rsplit(' ',1)[0] if v!='as learnt' else 'tied';x0,e0,t0=DAT[nm_];zf=ZF[nm_] if v!='as learnt' else zl[1];x=x0[te]*zf
                ex=np.sqrt((par[1]*e0[te]*zf)**2+(par[2]*x)**2+(0 if v=='as learnt' else (t0[te]*x)**2)+1e-12)
                f=np.c_[f,x];e=np.c_[e,ex];g=np.concatenate([g,(Gs if par[0] else Gc[:,:,5])[:,:,None]],2)
            g=g.reshape(-1,g.shape[2]).astype('f4');zb=np.empty(len(te));od=np.empty(len(te))
            for a in range(0,len(te),500):
                w=(1/e[a:a+500]**2).astype('f4');ft=(w*f[a:a+500].astype('f4'))@g.T;tt=w@(g*g).T
                Lk=(.5*np.maximum(ft,0)**2/tt).reshape(len(w),len(zg),-1);Lk-=Lk.max((1,2),keepdims=True)
                P=np.exp(Lk).sum(2)*np.exp(PR[mb[te[a:a+500]]]);P/=P.sum(1,keepdims=True);k=P.argmax(1);zb[a:a+500]=zg[k]
                cs=np.c_[np.zeros(len(P)),P.cumsum(1)];hw=(.06*(1+zg[k])/.01).round().astype(int);ar=np.arange(len(P));od[a:a+500]=cs[ar,np.minimum(k+hw+1,len(zg))]-cs[ar,np.maximum(k-hw,0)]
            R.append(pd.DataFrame(dict(i=te,cfg=cfg,v=v,zb=zb,odds=od)))
R=pd.concat(R);R['z']=m.zz.values[R.i];R['r']=m.r.values[R.i];R['cell']=m.cell.values[R.i];R['seed']=SEED
print(SAMP,SEED,N,'zero points ugriz, Lz factor clean/spiked',zp_out,'spike max',spike.max().round(2));R.to_parquet(f'tie_{SAMP}_{SEED}_{sys.argv[3]}.parquet')
