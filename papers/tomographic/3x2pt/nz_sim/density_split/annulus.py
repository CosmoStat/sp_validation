"""Annulus sums of pixelized sources (1.5 to 5 Mpc/h, weight 1/r^2) around every DESI pixel."""
import numpy as np,healpy as hp,numba as nb
from scipy.spatial import cKDTree
nb.set_num_threads(2)
def pairs(N,rout,foot,desi,p1):
    """footprint pixels between 1.5 and 5 Mpc/h of each DESI pixel; the byte codes the separation"""
    a=hp.nside2npix(N);c=hp.ang2pix(64,*hp.pix2ang(N,np.arange(a)));p=np.flatnonzero(foot[c]);r=np.flatnonzero((foot&desi)[c]);v=np.array(hp.pix2vec(N,p)).T;tr=cKDTree(v);ch=lambda t:2*np.sin(np.radians(t)/2)
    vr=np.array(hp.pix2vec(N,r)).T;ptr=[0];I=[];W=[]
    for k in range(0,len(r),40000):
        L=tr.query_ball_point(vr[k:k+40000],ch(rout),workers=2,return_sorted=False);n=np.array([len(x) for x in L]);J=np.concatenate([np.asarray(x,np.int32) for x in L]);row=np.repeat(np.arange(len(n)),n)
        s=np.sqrt(((v[J]-vr[k+row])**2).sum(1))/ch(rout);ok=s>=.3;I.append(J[ok]);W.append((s[ok]*255).astype('u1'));ptr.append(np.bincount(row[ok],minlength=len(n)))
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
