"""Fixed inputs of the simulated skies: footprint, observed-density map, jackknife patches, shell spectra, pixel-pair lists."""
import numpy as np,healpy as hp,camb
import json,os
CFG=json.load(open(os.environ['DENSITY_SPLIT_SURVEY']))  # survey values, kept out of the repository
from scipy.spatial import cKDTree
from scipy.cluster.vq import kmeans2
from scipy.special import eval_legendre
A64=hp.nside2pixarea(64,True);n64=hp.nside2npix(64)
# --- footprint and density of the real tomographic catalogue
t=np.load(CFG['tiles'])
ok=t['good']&(t['area']>400)&(np.abs(t['ra']-180)<=175)&(t['mlim']>23.5)&(t['mlim']<25.2)&(t['gold_w']>.3*t['sw'])
T=np.array(hp.ang2vec(t['ra'][ok],t['dec'][ok],lonlat=True));Gt=t['gold_w'][ok]/t['area'][ok]
v=np.array(hp.pix2vec(64,np.arange(n64))).T;d,_=cKDTree(T).query(v);R=np.load('desi_ran64.npy');desi=(R>400)
inn=d<np.radians(.6);dd,_=cKDTree(v[inn&desi]).query(v);cand=np.flatnonzero(inn);cand=cand[np.argsort(dd[cand],kind='stable')][:round(CFG['area_deg2']/A64)]
foot=np.zeros(n64,bool);foot[cand]=1
N1=1024;p1=np.flatnonzero(foot[hp.ang2pix(64,*hp.pix2ang(N1,np.arange(hp.nside2npix(N1))))]);v1=np.array(hp.pix2vec(N1,p1)).T
_,j=cKDTree(T).query(v1);obs=Gt[j]
q=hp.ang2pix(64,*hp.pix2ang(N1,p1));m=np.bincount(q,obs,n64)/np.maximum(np.bincount(q,minlength=n64),1)
sm=lambda x:hp.smoothing(x,fwhm=np.radians(3.));s=sm(m*foot)/np.maximum(sm(foot*1.),1e-3)
# stretch the smoothed map so that the class areas and class means are those of the DESI test
rank=np.empty(foot.sum());rank[np.argsort(s[foot])]=(np.arange(foot.sum())+.5)/foot.sum()
fr=np.cumsum([0]+CFG['class_areas_deg2'])/sum(CFG['class_areas_deg2']);f=np.zeros(n64);f[foot]=np.interp(rank,[0,.5*fr[1],fr[1],fr[2],fr[3],.5*(fr[3]+1),1],CFG['stretch_density'])
obs=obs*(f/np.maximum(s,1))[q]
m=np.bincount(q,obs,n64)/np.maximum(np.bincount(q,minlength=n64),1);s=sm(m*foot)/np.maximum(sm(foot*1.),1e-3);E=CFG['density_edges']
cls=np.where(foot,np.digitize(s,E)-1,-1)
for g in range(4):print('class',g,'area',round((cls==g).sum()*A64),'mean density',round(m[cls==g].mean()),'inside DESI',round(((cls==g)&desi).sum()*A64))
print('rms of ln density at 1 deg',np.log(m[foot]).std().round(3),'smoothed',np.log(s[foot]).std().round(3))
C,lab=kmeans2(v[foot],100,minit='++',seed=1);C/=np.linalg.norm(C,axis=1)[:,None];_,patch=cKDTree(C).query(v)
for g in range(4):c=np.bincount(patch[(cls==g)&desi],minlength=100);print('class',g,'effective patches',round(c.sum()**2/(c**2).sum(),1))
np.savez('foot.npz',foot=foot,desi=desi,obs=obs.astype('f4'),p1=p1,patch=patch,cls_obs=cls,s=s)
# --- shells and spectra (flat-sky projection of the nonlinear matter spectrum, top-hat shells)
ze=np.unique(np.round(np.r_[0.005,.025,np.arange(.05,.65,.025),np.arange(.65,.76,.05),.85,1.,1.25,1.6,2.2],4));zm=.5*(ze[1:]+ze[:-1]);ns=len(zm)
c=camb.set_params(H0=67.4,ombh2=.0224,omch2=.12,As=2.1e-9,ns=.965);c.set_matter_power(redshifts=[0.],kmax=30.);h=.674
r=camb.get_results(c);PK=camb.get_matter_power_interpolator(c,nonlinear=True,hubble_units=True,k_hunit=True,kmax=30.,zmax=2.5)
chi=lambda z:r.comoving_radial_distance(z)*h
LM=3000;l=np.unique(np.round(np.geomspace(1,LM,70)));CL=np.zeros((ns,LM+1));CX=np.zeros((ns,LM+1));ce=chi(ze)
for i in range(ns):
    x=chi(zm[i]);L=ce[i+1]-ce[i];kp=np.r_[0,np.geomspace(1e-5,20,3000)];W=np.sinc(kp*L/2/np.pi)
    P=lambda kk,z:np.where(kk<30,PK.P(z,np.clip(kk,1e-5,30).ravel(),grid=False).reshape(kk.shape),0)
    k=np.sqrt(((l+.5)/x)[:,None]**2+kp**2);Y=P(k,zm[i])*W**2;a=np.trapezoid(Y,kp,axis=1)/np.pi/x**2
    CL[i]=np.exp(np.interp(np.log(np.arange(LM+1)+.5),np.log(l+.5),np.log(a)));CL[i,0]=0
    if i and i<ns:
        x2=chi(zm[i-1]);L2=ce[i]-ce[i-1];xm=.5*(x+x2);k=np.sqrt(((l+.5)/xm)[:,None]**2+kp**2)
        b=np.trapezoid(P(k,ze[i])*W*np.sinc(kp*L2/2/np.pi)*np.cos(kp*(x-x2)),kp,axis=1)/np.pi/x/x2;CX[i]=np.interp(np.log(np.arange(LM+1)+.5),np.log(l+.5),b);CX[i,0]=0
# lognormal: spectrum of G with exp(G) having the wanted correlation; the smallest scales are cut at the pixel
mu,w=np.polynomial.legendre.leggauss(LM+200);ell=np.arange(LM+1);B=np.exp(-.5*(ell*np.radians(2./60))**2)
p0=np.ones_like(mu);p=mu.copy();om=np.zeros((ns,len(mu)));ox=om.copy();c1=(2*ell+1)/4/np.pi;PL=np.empty((LM+1,len(mu)),'f8');PL[0]=1;PL[1]=mu
for n in range(1,LM):PL[n+1]=((2*n+1)*mu*PL[n]-n*PL[n-1])/(n+1)
om=(CL*B**2*c1)@PL;ox=(CX*B**2*c1)@PL
G=2*np.pi*(np.log1p(om)*w)@PL.T;X=2*np.pi*(np.log1p(np.clip(ox,-.9,None))*w)@PL.T;G=np.clip(G,0,None);G[:,0]=0;X[:,0]=0
rho=np.zeros_like(G);rho[1:]=X[1:]/np.sqrt(np.maximum(G[1:]*G[:-1],1e-30));rho=np.clip(rho,-.95,.95)
print('z',zm.round(4));print('rms delta per shell',np.sqrt(om[:,-1]).round(2));print('corr with previous shell l=10,100',rho[:,10].round(2),rho[:,100].round(2))
np.savez('shells.npz',ze=ze,zm=zm,chi=chi(zm),G=G,rho=rho,vol=(ce[1:]**3-ce[:-1]**3)/3*(np.pi/180)**2)
