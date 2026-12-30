"""Part A: LSx x quasar cross-spectra; magnification amplitude; planted tail recovered. Jackknife over sky patches."""
import numpy as np,healpy as hp,pyccl as ccl,json
D=np.load('maps.npz');M=D['M'];R=D['R'].astype(float);N=1024;npix=len(M);LM=1500
qp,qz,qw,lp,lz,lw=[D[k] for k in('qp','qz','qw','lp','lz','lw')]
SL=[.8,1.1,1.5,1.8,2.1,2.5,3.5];nS=6;ed=np.unique(np.geomspace(100,1500,11).astype(int));nb=len(ed)-1;ell=np.arange(LM+1);wl=2*ell+1
binn=lambda C:np.array([np.sum((wl*C)[a:b])/wl[a:b].sum() for a,b in zip(ed,ed[1:])])
cen=np.array([np.sum((wl*ell)[a:b])/wl[a:b].sum() for a,b in zip(ed,ed[1:])]);f=M.mean()
def qfield(p,w):
    m=np.bincount(p,w,npix);a=m.sum()/R.sum();n=m.sum()/M.sum();return (m-a*R)/n,npix*4*np.pi/npix*(w**2).sum()/w.sum()**2*f
def lfield(p,w):
    m=np.bincount(p,w,npix);n=m.sum()/M.sum();return m/n-M,4*np.pi*f*(w**2).sum()/w.sum()**2
alm=lambda m:hp.map2alm(m,lmax=LM,iter=0);X=lambda a,b:hp.alm2cl(a,b)/f
rng=np.random.default_rng(18);half=rng.random(len(qp))<.5
# regions for the jackknife: 24 of similar area, ordered along RA within two dec bands
ra,dec=hp.pix2ang(N,np.flatnonzero(M),lonlat=True);md=np.median(dec);reg=np.full(npix,-1)
for h,s in enumerate([dec<md,dec>=md]):
    o=np.flatnonzero(s);k=np.argsort(ra[o]);reg[np.flatnonzero(M)[o[k]]]=h*12+(np.arange(len(o))*12//len(o))
hi=(qz>1.5)&(qz<3.5)
def spectra(keep):
    """cross-spectra: LSx x slice (all quasars); mixed(LSx + planted half) x slice (other half); returned with autos when keep is None"""
    g=np.ones(npix,bool) if keep is None else keep
    global f,M,R;M0,R0,f0=M,R,f;M=M0&g;R=R0*g;f=M.mean()
    a=g[lp];b=g[qp];L,nL=lfield(lp[a],lw[a]);aL=alm(L)
    P=b&half&hi;pw=qw[P]*PW;Lm,nLm=lfield(np.r_[lp[a],qp[P]],np.r_[lw[a],pw]);aLm=alm(Lm);share=pw.sum()/(pw.sum()+lw[a].sum())
    A=[];Bm=[];au=[]
    for i in range(nS):
        s=b&(qz>SL[i])&(qz<SL[i+1]);q,nq=qfield(qp[s],qw[s]);aq=alm(q);A.append(binn(X(aL,aq)))
        if keep is None: au.append((binn(X(aq,aq)),nq))
        s&=~half;q,nq2=qfield(qp[s],qw[s]);aq=alm(q);Bm.append(binn(X(aLm,aq)))
        if keep is None: au[-1]+=(binn(X(aq,aq)),nq2)
    out=np.array(A),np.array(Bm),share,(binn(X(aL,aL)),nL,binn(X(aLm,aLm)),nLm),au
    M,R,f=M0,R0,f0;return out
PW=1.
A,B,share,auL,au=spectra(None);print('planted share %.4f'%share,flush=True)
J=[spectra(reg!=k) for k in range(24)];JA=np.array([j[0] for j in J]);JB=np.array([j[1] for j in J])
np.savez('real.npz',A=A,B=B,share=share,JA=JA,JB=JB,cen=cen,ed=ed,CLL=auL[0],nL=auL[1],CMM=auL[2],nM=auL[3],Cq=[x[0] for x in au],nq=[x[1] for x in au],Cq2=[x[2] for x in au],nq2=[x[3] for x in au],fsky=f,SL=SL)
