"""Real DESI density per redshift shell inside the footprint, and its nside-64 pattern from the randoms. Writes refs.npz.
desi/{BGS_BRIGHT,LRG}_NGC_{dat,ran}.npy hold RA, DEC, Z, WEIGHT of the DR1 LSS v1.5 clustering catalogs."""
import numpy as np,healpy as hp
F=np.load('foot.npz');S=np.load('shells.npz');ze,zm=S['ze'],S['zm'];use=F['foot']&F['desi'];area=use.sum()*hp.nside2pixarea(64,True)
n=np.zeros(len(zm));E=np.zeros((len(zm),len(use)),'f4')
for t,sl in(('BGS_BRIGHT',(zm>.05)&(zm<.4)),('LRG',(zm>.4)&(zm<.75))):
    D,R=[np.load(f'desi/{t}_NGC_{s}.npy') for s in('dat','ran')];b=np.bincount(hp.ang2pix(64,R[:,0],R[:,1],lonlat=True),R[:,3],len(use))*use;pd=hp.ang2pix(64,D[:,0],D[:,1],lonlat=True)
    for i in np.flatnonzero(sl):
        w=D[(D[:,2]>=ze[i])&(D[:,2]<ze[i+1])&use[pd],3];n[i]=w.sum()**2/(w**2).sum()/area;E[i]=b/b[use].mean()
np.savez('refs.npz',n=n,E=E);print('DESI galaxies per deg2',n.round(1))
