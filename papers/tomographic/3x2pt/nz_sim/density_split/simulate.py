"""Simulated skies with one n(z) everywhere, split by source density and correlated with DESI-like references.
usage: simulate.py FIRST LAST OUT [slope1 slope2]   (slopes: change of redshift per 100% change of the observed density, injected)"""
import json,os,sys,time,numpy as np,healpy as hp,numba as nb
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
nb.set_num_threads(2);CFG=json.load(open(os.environ['DENSITY_SPLIT_SURVEY']));i0,i1,OUT=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3];INJ=[float(x) for x in sys.argv[4:6]] or [0.,0.]
F=np.load('foot.npz');S=np.load('shells.npz');foot,desi,obs,p1,patch=[F[k] for k in('foot','desi','obs','p1','patch')];ze,zm,chi,Gl,rho,vol=[S[k] for k in('ze','zm','chi','G','rho','vol')]
ns=len(zm);LM=2500;ell=np.arange(LM+1);A1=hp.nside2pixarea(1024,True);n64=len(foot);q1=hp.ang2pix(64,*hp.pix2ang(1024,p1));dz=np.diff(ze)
# source n(z): COSMOS mock at UNIONS depth, smoothed over 0.03 to remove its structure
H=np.load(CFG['source_histograms']);zf=(np.arange(100)+.5)*.02;fine=np.arange(0,2.2,.001)+.0005;nz=[];share=[]
for b in range(1,5):
    n=H[f'0|base|gold cut|{b}'].sum(0).astype(float);share.append(n.sum());n=np.interp(fine,zf,gaussian_filter1d(n,1.5,mode='constant'),left=0);nz.append(n/n.sum()/.001)
nz=np.array(nz);share=np.array(share)/sum(share);inshell=lambda n:np.array([n[(fine>=ze[i])&(fine<ze[i+1])].sum()*.001 for i in range(ns)])
f=np.array([inshell(n) for n in nz]);df=np.array([-(inshell(np.interp(fine-.005,fine,n,left=0))-inshell(np.interp(fine+.005,fine,n)))/-.01 for n in nz])  # d f / d shift
# references per deg2 per shell: BGS below 0.4 (470 per deg2 in all), LRG above (5e-4 h3/Mpc3, 70% observed)
bg=zm**2*np.exp(-(zm/.2)**2.2)*dz*((zm>.05)&(zm<.4));nref=np.where(zm<.4,470*bg/bg.sum(),.7*5e-4*vol);bref=np.where(zm<.4,1.4,2.0);BS=1.1
SL=np.flatnonzero((zm>.05)&(zm<.75));rin=np.degrees(1.5/chi);rout=np.degrees(5/chi)
NS=np.where(rin>.3,256,np.where(rin>.13,512,1024))
def pairs(i):
    """footprint pixels between 1.5 and 5 Mpc/h of each DESI pixel; the byte codes the separation"""
    N=NS[i];a=hp.nside2npix(N);c=hp.ang2pix(64,*hp.pix2ang(N,np.arange(a)));p=np.flatnonzero(foot[c]);r=np.flatnonzero((foot&desi)[c]);v=np.array(hp.pix2vec(N,p)).T;tr=cKDTree(v);ch=lambda t:2*np.sin(np.radians(t)/2)
    vr=np.array(hp.pix2vec(N,r)).T;ptr=[0];I=[];W=[]
    for k in range(0,len(r),40000):
        L=tr.query_ball_point(vr[k:k+40000],ch(rout[i]),workers=2,return_sorted=False);n=np.array([len(x) for x in L]);J=np.concatenate([np.asarray(x,np.int32) for x in L]);row=np.repeat(np.arange(len(n)),n)
        s=np.sqrt(((v[J]-vr[k+row])**2).sum(1))/ch(rout[i]);ok=s>=.3;I.append(J[ok]);W.append((s[ok]*255).astype('u1'));ptr.append(np.bincount(row[ok],minlength=len(n)))
    ptr=np.r_[0,np.cumsum(np.concatenate(ptr[1:]))];back=np.full(a,-1,np.int32);back[p]=np.arange(len(p));j1=back[p1 if N==1024 else hp.ang2pix(N,*hp.pix2ang(1024,p1))]
    return dict(ptr=ptr,I=np.concatenate(I),W=np.concatenate(W),c64=c[p],r64=c[r],r=r,j1=j1,n=len(p),rp=back[r])
LUT=(255/np.maximum(np.arange(256),1.))**2;LUT=LUT.astype('f4')
@nb.njit(parallel=True,fastmath=True)
def conv(ptr,I,W,LUT,s,lab,labr,out):
    nv=lab.shape[1]
    for i in nb.prange(len(ptr)-1):
        for k in range(ptr[i],ptr[i+1]):
            j=I[k];w=LUT[W[k]];a=s[j,0]*w;b=s[j,1]*w;out[i,nv,0]+=a;out[i,nv,1]+=b
            for v in range(nv):
                if lab[j,v]==labr[i,v]: out[i,v,0]+=a;out[i,v,1]+=b
t0=time.time();PR={i:pairs(i) for i in SL};print('pair lists',sum(len(p['I']) for p in PR.values())/1e6,'M,',round(time.time()-t0),'s',flush=True)
sm=lambda m:hp.smoothing(m.astype(float),fwhm=np.radians(3.),iter=1);E=CFG['density_edges'];npix64=np.bincount(q1,minlength=n64);area=npix64*A1;w3=np.maximum(sm(area*foot),1e-9)
def classes(c):
    ok=foot&(area>0);d1=np.where(ok,c/np.maximum(area,1e-9),0);d3=sm(c*ok)/w3;cl=lambda d:np.where(ok,np.digitize(d,E)-1,-1);return cl(d3),cl(d1),d3
sobs=F['s'][q1]/CFG['mean_density']-1;var=((2*ell+1)/4/np.pi*Gl[:,:LM+1]).sum(1)
for m in range(i0,i1):
    rng=np.random.default_rng([9,m]);np.random.seed(m);t1=time.time();lam=np.zeros((4,len(p1)),'f4');prev=None;REF={}
    for i in range(ns):
        e=hp.synalm(np.ones(LM+1),lmax=LM);l_=hp.Alm.getlm(LM)[0];u=e if prev is None else rho[i][l_]*prev+np.sqrt(1-rho[i][l_]**2)*e;prev=u
        N=int(NS[i]) if i in PR else (256 if zm[i]<.05 else 512);lm=min(LM,3*N-1);g=hp.alm2map(hp.resize_alm(u*np.sqrt(Gl[i][l_]),LM,LM,lm,lm) if lm<LM else u*np.sqrt(Gl[i][l_]),N,lmax=lm)
        vv=((2*ell+1)/4/np.pi*Gl[i][:LM+1])[:lm+1].sum();dens=np.exp(BS*g-.5*BS**2*vv).astype('f4');x=dens[p1 if N==1024 else hp.ang2pix(N,*hp.pix2ang(1024,p1))]
        for k in range(4): lam[k]+=x*(np.clip(f[k,i]+df[k,i]*INJ[k]*sobs,0,None) if k<2 and INJ[k] else f[k,i])
        if i in PR: r=PR[i]['r'];REF[i]=rng.poisson(nref[i]*hp.nside2pixarea(N,True)*np.exp(bref[i]*g[r]-.5*bref[i]**2*vv))
    cnt=np.array([rng.poisson(lam[k]*obs*A1*share[k]) for k in range(4)]);c64=np.bincount(q1,cnt.sum(0),n64);c3,c1,d3=classes(c64);LAB=np.stack([F['cls_obs'],c3,c1],1).astype('i1');nv=3
    xi=np.full((nv+1,4,len(SL),2),np.nan);jk=np.full((100,)+xi.shape,np.nan)
    for a,i in enumerate(SL):
        P=PR[i];s=np.stack([np.bincount(P['j1'],cnt[k],P['n']) for k in(0,1)],1).astype('f4');o=np.zeros((len(P['r']),nv+1,2),'f4');lr=LAB[P['r64']];conv(P['ptr'],P['I'],P['W'],LUT,s,LAB[P['c64']],lr,o);pa=patch[P['r64']];w=REF[i]
        for v in range(nv+1):
            cl=lr[:,v].astype(int) if v<nv else np.zeros(len(pa),int);key=cl*100+pa;M=4 if v<nv else 1;B=lambda x:np.bincount(key,x,M*100).reshape(M,100);Nd,Nr=B(w),B(None)
            for k in(0,1):
                D,Rr=B(w*o[:,v,k]),B(o[:,v,k]);X=lambda D,n,R,nr:(D/n)/(R/nr)-1
                with np.errstate(all='ignore'): xi[v,:M,a,k]=X(D.sum(1),Nd.sum(1),Rr.sum(1),Nr.sum(1));jk[:,v,:M,a,k]=X(D.sum(1)[:,None]-D,Nd.sum(1)[:,None]-Nd,Rr.sum(1)[:,None]-Rr,Nr.sum(1)[:,None]-Nr).T
    dm=[[np.average((c64/np.maximum(area,1e-9))[LAB[:,v]==g]) for g in range(4)] for v in range(nv)]
    np.savez(f'{OUT}_{m:03d}.npz',xi=xi.astype('f4'),jk=jk.astype('f4'),dens=dm,area=[[area[LAB[:,v]==g].sum() for g in range(4)] for v in range(nv)],z=zm[SL],f=f[:2][:,SL]/dz[SL],df=df[:2][:,SL]/dz[SL],dz=dz[SL])
    print(m,round(time.time()-t1),'s; density by class',np.round(dm[1]),'full xi bin 1',xi[3,0,::5,0].round(3),flush=True)
