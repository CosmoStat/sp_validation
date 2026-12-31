"""Gaussian-aperture MzLS z fluxes on DR9 coadds at deep-catalogue positions. Usage: aperture.py z|r BRICK [BRICK ...]
The image is convolved to a Gaussian PSF once; each source then gets a Gaussian weight so that a point source returns its total
flux and an extended one its light inside an intrinsic Gaussian aperture sigma_a (the convention of the PS1 pipeline)."""
import sys,time,numpy as np,pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy import fft,sparse
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
PX=.262;H=20;D=pd.read_parquet('deep.parquet')
SIG_R=.70/2.355                                                       # UNIONS r seeing, arcsec
BAND=sys.argv[1];F0='f_'+BAND;WIDE=dict(z=1.12,r=1.02)[BAND]          # BASS r seeing leaves little room in the smallest apertures
L=lambda b,k:fits.getdata(f'coadd/legacysurvey-{b}-{k}.fits.fz')
def stamps(im,x,y,h):
    ix=np.round(x).astype(int);iy=np.round(y).astype(int);o=np.arange(-h,h+1)
    return im[(iy[:,None,None]+o[None,:,None]),(ix[:,None,None]+o[None,None,:])],o[None,None,:]-(x-ix)[:,None,None],o[None,:,None]-(y-iy)[:,None,None]
def measure(im,x,y,sw):
    out=np.empty(len(x))
    for a in range(0,len(x),4000):
        s=slice(a,a+4000);c,dx,dy=stamps(im,x[s],y[s],15);w=np.exp(-.5*(dx**2+dy**2)/sw[s][:,None,None]**2);out[s]=(c*w).sum((1,2))
    return out
def run(b):
    t0=time.time();f=fits.open(f'coadd/legacysurvey-{b}-image-{BAND}.fits.fz');im=f[1].data.astype('f4');w=WCS(f[1].header);iv=L(b,'invvar-'+BAND).astype('f4');mb=L(b,'maskbits');n=im.shape[0]
    x,y=w.all_world2pix(D.ra.values,D.dec.values,0);k=(x>45)&(x<n-46)&(y>45)&(y<n-46);d=D[k].reset_index(drop=True);x,y=x[k],y[k];xi,yi=np.round(x).astype(int),np.round(y).astype(int)
    # PSF: median of isolated, unsaturated point sources
    T=cKDTree(np.c_[x,y]);star=np.where((d.type==2)&(d.x_i>19.3)&(d[F0]>12)&(d.x_FWHM_WORLD_HSC_I*3600<.75)&(mb[yi,xi]==0))[0]
    iso=[i for i in star if d[F0].values[[j for j in T.query_ball_point([x[i],y[i]],26) if j!=i]].sum()<.03*d[F0][i]]
    o=np.arange(-H,H+1);P=[]
    for i in iso:
        i0,j0=int(y[i])-26,int(x[i])-26;yy,xx=np.meshgrid(y[i]+o-i0,x[i]+o-j0,indexing='ij');s=map_coordinates(im[i0:i0+54,j0:j0+54],[yy,xx],order=3);e=np.hypot(*np.meshgrid(o,o));s=s-np.median(s[e>17]);P.append(s/s[e<8].sum())
    P=np.median(P,0);e=np.hypot(*np.meshgrid(o,o));P*=np.clip((19-e)/4,0,1);P/=P.sum()
    c=P[H]/P[H,H];fw=2*np.interp(-.5,-c[H:],o[H:]);sp=fw/2.355;st=WIDE*sp
    m=fft.next_fast_len(n+2*H,real=True);g=np.exp(-.5*(e/st)**2);g/=g.sum()
    pad=np.zeros((m,m),'f4');pad[:2*H+1,:2*H+1]=P;pad=np.roll(pad,(-H,-H),(0,1));fp=fft.rfft2(pad);pad[:]=0;pad[:2*H+1,:2*H+1]=g;pad=np.roll(pad,(-H,-H),(0,1));K=fft.rfft2(pad)*np.conj(fp)/(abs(fp)**2+1e-5);del fp
    pad[:]=0;pad[:n,:n]=np.where(iv>0,im,0);hom=fft.irfft2(fft.rfft2(pad)*K,s=(m,m))[:n,:n].astype('f4')
    ker=np.roll(fft.irfft2(K,s=(m,m)),(H,H),(0,1))[:2*H+1,:2*H+1];del K,pad
    chk=np.abs(fft.irfft2(fft.rfft2(P,(96,96))*fft.rfft2(ker,(96,96)),s=(96,96))[H:3*H+1,H:3*H+1]-g).max()/g.max()
    sa=np.clip(np.sqrt((.8*d.re/1.1774)**2+SIG_R**2+.7**2),.75,2.).values;sw=np.sqrt(sa**2-(st*PX)**2)/PX;bad=sa**2-(st*PX)**2<.09
    sw=np.where(bad,.3/PX,sw);nrm=(sw**2+st**2)/sw**2        # point source -> total flux
    F=measure(hom,x,y,sw)*nrm
    # white-noise factor of the effective filter (weight convolved with the kernel) on a grid of weight widths
    gs=np.linspace(sw.min(),sw.max()+1e-3,12);va=[]
    for q in gs:
        W=np.exp(-.5*(e/q)**2);A=fft.irfft2(fft.rfft2(W,(96,96))*np.conj(fft.rfft2(ker,(96,96))),s=(96,96));va.append((A**2).sum())
    ivl=measure(iv,x,y,np.full(len(x),3.))/(2*np.pi*9);E=np.sqrt(np.interp(sw,gs,va)/np.maximum(ivl,1e-9))*nrm
    msk=measure((iv<=0).astype('f4'),x,y,sw)/(2*np.pi*sw**2)
    # neighbours: Gaussian sources of known size; ridge towards the flux expected from r so that close pairs stay stable
    tr=T.query_pairs(28,output_type='ndarray');I=np.r_[tr[:,0],tr[:,1],np.arange(len(x))];J=np.r_[tr[:,1],tr[:,0],np.arange(len(x))]
    vj=st**2+(d.re.values/1.1774/PX)**2;V=sw[I]**2+vj[J];r2=(x[I]-x[J])**2+(y[I]-y[J])**2;tv=(nrm*sw**2)[I]/V*np.exp(-.5*r2/V);ok=tv>1e-4;Tm=sparse.csr_matrix((tv[ok],(I[ok],J[ok])),shape=(len(x),)*2)
    fr=d.f_r.values/3.631;col=np.median(d[F0]/d.f_r);pr=col*fr;Ni=sparse.diags(1/np.hypot(E,.03*F)**2);Pi=sparse.diags(1/(.7*pr)**2)
    ft=spsolve((Tm.T@Ni@Tm+Pi).tocsc(),Tm.T@(Ni@F)+pr/(.7*pr)**2);self_=Tm.diagonal();nb=Tm@ft-self_*ft
    # empty sky: random positions >=3 arcsec from every source and off masks
    rng=np.random.default_rng(int(b[:4]));rx,ry=rng.uniform(50,n-51,(2,30000));q,_=T.query(np.c_[rx,ry]);h=(q*PX>3)&(mb[ry.astype(int),rx.astype(int)]==0);rx,ry=rx[h],ry[h]
    s0=np.full(len(rx),np.median(sw));n0=(s0**2+st**2)/s0**2;R=measure(hom,rx,ry,s0)*n0;er=np.sqrt(np.interp(s0,gs,va)/np.maximum(measure(iv,rx,ry,np.full(len(rx),3.))/(2*np.pi*9),1e-9))*n0
    pull=R/er;sk=np.median(R);sc=1.4826*np.median(abs(pull-np.median(pull)))
    r=d.assign(brick=b,x=x,y=y,ap=F,ape=E,nbf=nb,fit=ft,tself=self_,sa=sa,bad=bad,msk=msk,maskbits=mb[yi,xi],sky=sk,pull=sc);r.to_parquet(f'ap_{BAND}_{b}.parquet')
    print(f'{b} src {len(d)} stars {len(iso)} fwhm {fw*PX:.2f} kernel residual {chk:.4f} sky {sk*3.631:+.4f} uJy = {np.median(pull):+.2f} sigma, pull width {sc:.2f} n {len(rx)}, frac nb>25% {(abs(nb)>.25*abs(F)).mean():.3f}, bad {bad.mean():.3f}, {time.time()-t0:.0f}s',flush=True)
for b in sys.argv[2:]: run(b)
