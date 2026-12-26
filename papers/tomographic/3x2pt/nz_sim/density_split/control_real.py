"""The density-split test on real galaxies that owe nothing to our photometry, weighted to source bin 1's n(z).
control.npz holds ra, dec, z, w of the control galaxies. Column "inj" has the measured trend put in through the weights."""
import json,os,time,numpy as np,healpy as hp
from scipy.ndimage import gaussian_filter1d
from annulus import pairs,conv,LUT
CFG=json.load(open(os.environ['DENSITY_SPLIT_SURVEY']));F=np.load('foot.npz');S=np.load('shells.npz');foot,desi,p1,patch,cls=[F[k] for k in('foot','desi','p1','patch','cls_obs')];ze,zm,chi=[S[k] for k in('ze','zm','chi')];dz=np.diff(ze)
H=np.load(CFG['source_histograms']);fine=np.arange(0,2.2,.001)+.0005;n1=np.interp(fine,(np.arange(100)+.5)*.02,gaussian_filter1d(H['0|base|gold cut|1'].sum(0).astype(float),1.5,mode='constant'),left=0);n1/=n1.sum()*.001
inshell=lambda n:np.array([n[(fine>=a)&(fine<b)].sum()*.001 for a,b in zip(ze[:-1],ze[1:])]);f=inshell(n1);df=-(inshell(np.interp(fine-.005,fine,n1,left=0))-inshell(np.interp(fine+.005,fine,n1)))/-.01
SL=np.flatnonzero((zm>.05)&(zm<.75));rin=np.degrees(1.5/chi);rout=np.degrees(5/chi);NS=np.where(rin>.3,256,np.where(rin>.13,512,1024))
L=np.load('control.npz');ok=(L['z']>.05)&(L['z']<.55);ra,dec,z,w=[L[k][ok] for k in('ra','dec','z','w')];pix=hp.ang2pix(64,ra,dec,lonlat=True)
dens=np.array(CFG['class_densities'])/CFG['mean_density']-1;g=cls[pix]
zb=np.arange(.05,.5501,.005);zc=(zb[1:]+zb[:-1])/2;ib=np.digitize(z,zb)-1;have=np.bincount(ib,w,len(zc));T=lambda d:np.interp(zc-d,fine,n1)
wb=w*(T(0)/have)[ib]                                   # bin 1's n(z)
winj=wb*np.stack([T(CFG['measured_slopes'][0][0]*m)/T(0) for m in dens])[g,ib]   # same with the measured trend put in
cols=dict(bin1=wb,inj=winj,raw=w);print('effective number per deg2',{k:round(v.sum()**2/(v**2).sum()/CFG['area_deg2']) for k,v in cols.items()})
nzc=np.array([[np.histogram(z[g==c],ze,weights=v[g==c])[0]/v[g==c].sum()/dz for c in range(4)]+[np.histogram(z,ze,weights=v)[0]/v.sum()/dz] for v in cols.values()])
R={}
for t in('BGS_BRIGHT','LRG'):
    for s in('dat','ran'):R[t,s]=np.load(f'desi/{t}_NGC_{s}.npy')
xi=np.full((3,5,len(SL)),np.nan);jk=np.full((100,)+xi.shape,np.nan);nref=np.zeros((4,len(SL)));t0=time.time()
for m,i in enumerate(SL):
    P=pairs(NS[i],rout[i],foot,desi,p1);N=int(NS[i]);t='BGS_BRIGHT' if zm[i]<.4 else 'LRG';at=np.full(hp.nside2npix(N),-1);at[P['r']]=np.arange(len(P['r']));cnt=[]
    for s in('dat','ran'):
        q=R[t,s];q=q[(q[:,2]>=ze[i])&(q[:,2]<ze[i+1])];j=at[hp.ang2pix(N,q[:,0],q[:,1],lonlat=True)];cnt.append(np.bincount(j[j>=0],q[j>=0,3],len(P['r'])))
    D,Rn=cnt;pp=np.flatnonzero(foot[hp.ang2pix(64,*hp.pix2ang(N,np.arange(hp.nside2npix(N))))]);back=np.full(hp.nside2npix(N),-1);back[pp]=np.arange(len(pp));js=back[hp.ang2pix(N,ra,dec,lonlat=True)];good=js>=0
    X=[np.bincount(js[good],v[good],P['n']).astype('f4') for v in cols.values()];X.append(X[0])
    lab=cls[P['c64']][:,None].astype('i1');lr=cls[P['r64']][:,None].astype('i1');O=[]
    for h in(0,2):
        o=np.zeros((len(P['r']),2,2),'f4');conv(P['ptr'],P['I'],P['W'],LUT,np.stack(X[h:h+2],1),lab,lr,o);O.append(o)
    O=np.concatenate(O,2)[:,:,:3].astype(float);pa=patch[P['r64']]
    for v in range(2):
        cl=lr[:,0].astype(int) if v==0 else np.zeros(len(pa),int);M=4 if v==0 else 1;key=cl*100+pa;B=lambda x:np.bincount(key,x,M*100).reshape(M,100);Nd,Nr=B(D),B(Rn)
        if v==0:nref[:,m]=Nd.sum(1)
        for k in range(3):
            d,r=B(D*O[:,v,k]),B(Rn*O[:,v,k]);x=lambda d,n,r,nn:(d/n)/(r/nn)-1;S_=slice(0,4) if v==0 else slice(4,5)
            with np.errstate(all='ignore'):xi[k,S_,m]=x(d.sum(1),Nd.sum(1),r.sum(1),Nr.sum(1));jk[:,k,S_,m]=x(d.sum(1)[:,None]-d,Nd.sum(1)[:,None]-Nd,r.sum(1)[:,None]-r,Nr.sum(1)[:,None]-Nr).T
    print(t,zm[i].round(3),'refs by class',nref[:,m].round(),'xi',xi[0,:,m].round(3),round(time.time()-t0),'s',flush=True)
np.savez('control_xi.npz',xi=xi,jk=jk,nz=nzc[:,:,SL],z=zm[SL],nref=nref,dens=dens,names=list(cols),f=f[SL]/dz[SL],df=df[SL]/dz[SL])
