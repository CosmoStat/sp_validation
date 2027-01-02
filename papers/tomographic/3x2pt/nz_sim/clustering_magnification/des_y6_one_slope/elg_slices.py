"""UNIONS's clustering-alone estimator on the DES source bins, with and without DESI ELG slices.
DES_WZ: folder clustering_z of github.com/calumhrmurray/des_y6_redo with its pair counts in data/."""
import os,sys,types,json,pathlib,h5py,numpy as np
P=pathlib.Path(os.environ['DES_WZ'])
sys.path[:0]=[str(P/'sp_validation/src'),str(P/'ext')]
for n in('treecorr',): sys.modules.setdefault(n,types.ModuleType(n))
import importlib.util
def load(n,f): s=importlib.util.spec_from_file_location(n,f);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
try:
    from sp_validation.nz import clustering as cz
except Exception as e:
    print('direct load because',repr(e)[:90]);a=types.ModuleType('sp_validation');a.__path__=[];b=types.ModuleType('sp_validation.nz');b.__path__=[];sys.modules['sp_validation']=a;sys.modules['sp_validation.nz']=b;cz=load('sp_validation.nz.clustering',P/'sp_validation/src/sp_validation/nz/clustering.py');b.clustering=cz
import pyccl as ccl
_C=ccl.Cosmology(Omega_c=.2607,Omega_b=.0490,h=.6766,sigma8=.8102,n_s=.9665,transfer_function='eisenstein_hu')
cz.fiducial_cosmology=lambda:_C
import combination as cb
import des_wz_runs as D
SOMPZ=[.415,.548,.842,1.179];PUB=[.414,.538,.846,1.157]
R0=cz.R_EDGES.copy()
def stitched(run):
    lo,hi,nb,rows,tr=[],[],[],[],[]
    for t,(a,b,_) in D.RUNS[run]['slices'].items():
        xc=dict(np.load(P/f'data/{run}/xcorr_sources_{t}.npz'));cz.R_EDGES=R0;ann=(1.5,5.)
        if 'meta_r_edges_mpch' in xc: cz.R_EDGES=np.asarray(xc['meta_r_edges_mpch'],float);ann=(cz.R_EDGES[0],cz.R_EDGES[-1])
        m=cz.Measurement(xc,ann,cz.fiducial_cosmology());s=(m.edges[:-1]>=a-1e-6)&(m.edges[1:]<=b+1e-6)
        lo+=list(m.edges[:-1][s]);hi+=list(m.edges[1:][s]);tr+=[t]*int(s.sum());nb.append([m.nb(x)[s] for x in m.samples[1:]]);rows.append([m.nb(x,jk=True)[:,s] for x in m.samples[1:]])
    return np.array(lo),np.array(hi),np.concatenate(nb,1),np.concatenate(rows,2),np.array(tr)
with h5py.File(os.environ['DES_Y6_SOURCE_NZ']) as f: g=f['Z_MID'][:];F=[f[f'NZ_BIN{k}'][::20].astype(float).mean(0) for k in range(1,5)]
old=json.load(open(P/'data/unions_alone.json'));out={}
for run in('unions-desi','unions-desi-lrg11','unions-desi-desscales'):
    lo,hi,nb,rows,tr=stitched(run);elg=tr=='ELG_LOPnotqso'
    for lab,keep in(('all',lo>-1),('no ELG above 1.1',~(elg&(lo>1.1-1e-6))),('no ELG',~elg),('nothing above 1.1',hi<1.1+1e-6)):
        r_=[]
        for k in range(4):
            t=F[k]/np.trapezoid(F[k],g);c=np.cumsum(t)/t.sum();w=g[np.searchsorted(c,.01)]-.15,g[np.searchsorted(c,.99)]+.15
            s=(lo>=w[0]-1e-6)&(hi<=w[1]+1e-6)&keep
            r=cb.combine(g,cb.shift_stretch(t,g,.1,.2,4000,np.random.default_rng(k)),nb[k,s],cz.jackknife_precision(rows[k][:,s]),lo[s],hi[s],(1,1));r_.append([r['posterior'][0]-SOMPZ[k],r['posterior'][1],r['chi2'],r['dof'],r['ess']])
        r_=np.array(r_);out[run+'|'+lab]=r_.tolist();print(f'{run:22s}{lab:19s}',' '.join(f'{a:+.3f}+-{b:.3f} ({c:.0f}/{d:.0f})' for a,b,c,d,e in r_),'min ESS %.0f'%r_[:,4].min())
    print('   filed:',[round(old[run][f'bin{k}']['alpha 1']['posterior'][0]-SOMPZ[k-1],3) for k in range(1,5)])
json.dump(out,open('alone.json','w'),indent=1)
