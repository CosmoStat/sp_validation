"""Photo-z at 21<r<23 without a UNIONS z, for galaxies Legacy lists. Usage: r_filter_test.py hsc|mega SEED
HSC r is bluer than Legacy r, so Legacy z scaled by r / Legacy r carries a color that MegaCam r does not provide. MegaCam r fluxes
are HSC r times a template ratio at the known redshift."""
import sys,numpy as np,pandas as pd
from scipy.optimize import nnls
from predict import wg,ez,C,ld,CFG
W=sys.argv[1];SEED=int(sys.argv[2]);rng=np.random.default_rng(100+SEED)
C['M']=ld(CFG['filters']['megacam_r'])
B=['u','g','r' if W=='hsc' else 'M','i','Lz','Lr','r','z'];zg=np.arange(.01,1.7,.01)
M1=dict(u=25.83,g=26.73,r=26.53,i=25.48);FL=np.array([.12,.057,.03,.03]);s=np.array([10**(.4*(23.9-M1[b])) for b in 'ugri'])
def grid(T):
    o=np.zeros((len(zg),len(T),len(B)))
    for a,z in enumerate(zg):
        for b,n in enumerate(B): l,q=C[n];R=np.interp(wg*(1+z),l,q,left=0,right=0);o[a,:,b]=(T@R)/R.sum()
    return o
m=pd.read_parquet('cal.parquet')
for c in('L_r','Le_r','L_z','Le_z'): m[c]=m[c].astype(float)
m=m[m.listed&(m.r>21)&(m.r<23)&(m.zt>.02)&(m.zt<1.6)&(m.L_z>0)&(m.Le_z<50)&(m.L_r/m.Le_r>5)];m['gid']=m.index
m=m.sample(min(16000,len(m)),random_state=SEED).reset_index(drop=True);N=len(m)
G0=grid(ez);iz=np.clip(np.round((m.zt-zg[0])/.01).astype(int),0,len(zg)-1).values
# template ratios at the known redshift, from deep HSC g r i z
H=m[['f_g','f_r','f_i','f_z']].values;EH=np.hypot(m[['e_g','e_r','e_i','e_z']].values,.02*H);q=np.empty((N,3))
for k in range(N): A=G0[iz[k]];co,_=nnls((A[:,[1,6,3,7]]/EH[k]).T,H[k]/EH[k]);q[k]=co@A[:,[2,6,5]]
rU=m.f_r.values*q[:,0]/q[:,1];rL=m.f_r.values*q[:,2]/q[:,1];rat=rU/rL          # r of this world, Legacy r, their ratio
F=np.c_[m.f_u,m.f_g,rU,m.f_i];O=F+s*rng.normal(size=F.shape);g=O[:,2]/rU;no=np.zeros(N)
Pz=m.P_z.values*g;ae=m.Ze.values;ap=m.Z.values*g;fr=(m.Le_r/m.L_r).values
# scaled route in this world: L_z * r_obs / L_r; "ratio" marks data that carry the filter color
S=(m.L_z*O[:,2]/m.L_r).values;eS=(1.2*m.Le_z*O[:,2]/m.L_r).values
lr=rL*(1+fr*rng.normal(size=N));nz=rng.normal(size=N);n2=rng.normal(size=N);ex=rng.normal(size=N)
DAT={'scaled':(S,eS,fr,1),'scaled, ratio removed':(S/rat,eS/rat,fr,0),
 'aperture':(ap,ae,no,0),'aperture, ratio added':(ap*rat,ae*rat,no,1),
 'scaled sim':((m.P_z.values+1.2*m.Le_z.values*nz)*O[:,2]/lr,eS,fr,1),
 'aperture sim':(Pz+ae*n2,ae,no,0),'aperture sim +5%':(Pz*(1+.05*ex)+ae*n2,ae,no,0),'aperture sim +10%':(Pz*(1+.10*ex)+ae*n2,ae,no,0)}
R=[]
for fo in(0,1):
    tr=np.where(m.fold!=fo)[0];te=np.where(m.fold==fo)[0];zp=np.ones(4)
    for it in range(3):
        co=np.empty((len(tr),12));p=np.empty((len(tr),4))
        for j,k in enumerate(tr): A=G0[iz[k]][:,:4];f=F[k]*zp;e=np.hypot(.02*f,.3*s);co[j],_=nnls((A/e).T,f/e);p[j]=co[j]@A/f
        r=np.median(p,0);zp*=r/r[2]
    lib=co[rng.choice(len(tr),500,replace=False)];lib/=(lib@ez)[:,np.argmin(abs(wg-.6))][:,None].clip(1e-9);Gc=grid(lib@ez);Gt=Gc[:,:,4]*Gc[:,:,2]/Gc[:,:,5]
    bu=np.array([co[j]@G0[iz[k]][:,4] for j,k in enumerate(tr)]);bt=bu*np.array([(co[j]@G0[iz[k]][:,2])/(co[j]@G0[iz[k]][:,5]) for j,k in enumerate(tr)])
    mb=np.clip(((m.r.values-17)/.5).astype(int),0,13);PR=np.zeros((14,len(zg)))
    for b in range(7,13):
        w=np.exp(-.5*((m.r.values[tr]-17.25-.5*b)/.3)**2);h=np.bincount(iz[tr],w,len(zg));kk=np.exp(-.5*(np.arange(-24,25)/6.)**2);h=np.convolve(h,kk/kk.sum(),'same');PR[b]=np.log(h/h.sum()+3e-4)
    for v in ['none',*DAT]:
        f=(O*zp)[te];e=np.hypot(s*zp,FL*abs(O*zp))[te];g_=Gc[:,:,:4];zf=1
        if v!='none':
            x0,e0,t0,c=DAT[v];zf=np.median((bt if c else bu)/(x0[tr]/g[tr]));x=x0[te]*zf
            f=np.c_[f,x];e=np.c_[e,np.sqrt((e0[te]*zf)**2+(.07*x)**2+(t0[te]*x)**2)];g_=np.dstack([Gc[:,:,:4],Gt if c else Gc[:,:,4]])
        gg=g_.reshape(-1,g_.shape[2]).astype('f4');zb=np.empty(len(te))
        for a in range(0,len(te),500):
            w=(1/e[a:a+500]**2).astype('f4');ft=(w*f[a:a+500].astype('f4'))@gg.T;tt=w@(gg*gg).T;Lk=(.5*np.maximum(ft,0)**2/tt).reshape(len(w),len(zg),-1);Lk-=Lk.max((1,2),keepdims=True)
            zb[a:a+500]=zg[(np.exp(Lk).sum(2)*np.exp(PR[mb[te[a:a+500]]])).argmax(1)]
        R.append(pd.DataFrame(dict(k=te,v=v,zb=zb)));print(W,SEED,fo,v,'scale',round(float(zf),3),flush=True)
R=pd.concat(R,ignore_index=True)
for c in('zt','r','cell','gid'): R[c]=m[c].values[R.k]
R['rat']=rat[R.k];R['world']=W;R['s']=SEED;R.to_parquet(f'rfilter_{W}_{SEED}.parquet');print('N',N)
