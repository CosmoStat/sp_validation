"""Maps for part A: LSx galaxies and DESI DR1 quasar slices in the UNIONS footprint, nside 1024."""
import json,os,numpy as np,healpy as hp
from astropy.io import fits
S=json.load(open(os.environ['QUASAR_SHARE_SURVEY']))
N=1024;npix=hp.nside2npix(N);foot=np.load(S['footprint'])['foot'].astype(bool)
FT=foot[hp.ang2pix(64,*hp.pix2ang(N,np.arange(npix)))]
pq=lambda ra,dec:hp.ang2pix(N,ra,dec,lonlat=True)
r=fits.open(os.path.expanduser(S['quasar_randoms']),memmap=True)[1].data
R=np.zeros(npix)
for i in range(0,len(r),2000000):
    t=r[i:i+2000000];ra,de,w=[np.array(t[k],dtype=float) for k in('RA','DEC','WEIGHT')];j=de>28;R+=np.bincount(pq(ra[j],de[j]),w[j],npix)
R[~FT]=0
cov=hp.ud_grade(R,256)>0;M=FT&cov[hp.ang2pix(256,*hp.pix2ang(N,np.arange(npix)))]   # observed by DESI and in our footprint
R[~M]=0;print('area deg2 foot',FT.mean()*41253,'overlap',M.mean()*41253,'randoms',R.sum())
d=fits.open(os.path.expanduser(S['quasars']),memmap=True)[1].data
ra,de,z,w=[np.array(d[k],dtype=float) for k in('RA','DEC','Z','WEIGHT')];p=pq(ra,de);j=M[p];p,z,w=p[j],z[j],w[j]
L=np.load(S['galaxies']);lp=pq(L['ra'],L['dec']);j=M[lp]&(L['z']>.05)&(L['z']<.55);lp=lp[j];lz=L['z'][j];lw=L['w'][j]
print('LSx per deg2',len(lp)/(M.mean()*41253));e=[.8,1.1,1.5,1.8,2.1,2.5,3.5]
print('QSO per deg2',[round(((z>a)&(z<b)).sum()/(M.mean()*41253),1) for a,b in zip(e,e[1:])])
np.savez('maps.npz',M=M,R=R.astype('f4'),qp=p,qz=z,qw=w,lp=lp,lz=lz,lw=lw)
