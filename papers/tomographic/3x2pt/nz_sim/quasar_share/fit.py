"""Fit part A: magnification amplitude, then the planted share with magnification free or ignored."""
import numpy as np,pyccl as ccl
Q=np.load('real.npz');D=np.load('maps.npz');cen,ed=Q['cen'],Q['ed'];SL=Q['SL'];nS=6;f=float(Q['fsky']);nb=len(cen)
C=ccl.Cosmology(Omega_c=.262,Omega_b=.049,h=.674,sigma8=.811,n_s=.965,transfer_function='eisenstein_hu');z=np.linspace(.001,4,1200);bq=.278*((1+z)**2-6.565)+2.393
slope=np.where(z<2.1,.099,np.where(z<2.5,.185,.244));h=lambda x,w,lo,hi:np.interp(z,*(lambda n,e:((e[1:]+e[:-1])/2,n))(*np.histogram(x,40,(lo,hi),weights=w)),left=0,right=0)
nl=h(D['lz'],D['lw'],.05,.55);L1=ccl.NumberCountsTracer(C,has_rsd=False,dndz=(z,nl),bias=(z,np.ones_like(z)))
cl=lambda a,b:ccl.angular_cl(C,a,b,cen)
b2=np.average((Q['CLL'][:6]-Q['nL'])/cl(L1,L1)[:6]);bL=np.sqrt(b2);print('LSx bias %.2f'%bL)
j=(D['qz']>1.5)&(D['qz']<3.5);nh=h(D['qz'][j],D['qw'][j],1.5,3.5);tail=ccl.NumberCountsTracer(C,has_rsd=False,dndz=(z,nh),bias=(z,bq))
mag=[];clu=[]
for a,b in zip(SL,SL[1:]):
    j=(D['qz']>a)&(D['qz']<b);n=h(D['qz'][j],D['qw'][j],a,b)
    mg=ccl.NumberCountsTracer(C,has_rsd=False,dndz=(z,n),bias=(z,0*z),mag_bias=(z,slope));cq=ccl.NumberCountsTracer(C,has_rsd=False,dndz=(z,n),bias=(z,bq))
    mag.append(bL*cl(L1,mg));clu.append(cl(tail,cq))
mag=np.array(mag);clu=np.array(clu);clu[:2]=0
nm=(2*cen+1)*np.diff(ed)*f;eA=np.array([np.sqrt((Q['CLL']*Q['Cq'][i]+Q['A'][i]**2)/nm) for i in range(nS)]);eB=np.array([np.sqrt((Q['CMM']*Q['Cq2'][i]+Q['B'][i]**2)/nm) for i in range(nS)])
jk=lambda J:np.sqrt(23/24*((J-J.mean(0))**2).sum(0));print('jackknife/Gaussian error: LSx %.2f planted %.2f'%(np.median(jk(Q['JA'])/eA),np.median(jk(Q['JB'])/eB)))
def lsq(y,e,T,pr=None):
    T=np.array([t.ravel() for t in T]);w=1/e.ravel()**2;F=(T*w)@T.T;r=(T*w)@y.ravel()
    if pr: 
        for i,(m,s) in pr.items(): F[i,i]+=1/s**2;r[i]+=m/s**2
    V=np.linalg.inv(F);p=V@r;return p,V,((y.ravel()-p@T)**2*w).sum()
def jkf(J,e,T,pr=None): x=np.array([lsq(y,e,T,pr)[0] for y in J]);return np.sqrt(23/24*((x-x.mean(0))**2).sum(0))
for lab,s,lm in [('all slices',slice(0,6),nb),('z>1.5',slice(2,6),nb),('z<1.5',slice(0,2),nb),('z>1.5 l<600',slice(2,6),7)]:
    u=np.s_[s,:lm];p,V,c=lsq(Q['A'][u],eA[u],[mag[u]]);print(f'A magnification amplitude {lab:12s} {p[0]:.2f} +- {V[0,0]**.5:.2f} (jk {jkf(Q["JA"][(slice(None),)+u],eA[u],[mag[u]])[0]:.2f}) chi2 {c:.0f}/{Q["A"][u].size-1} chi2 null {np.sum((Q["A"][u]/eA[u])**2):.0f}')
s=float(Q['share']);print('planted share %.2f%%'%(100*s));one=np.ones_like(clu)*1e-7*s
for lab,T,pr in [('mag free 1+-.2, fibre constant free',[clu,(1-s)*mag,one],{1:(1,.2)}),('mag free 1+-.2, no constant',[clu,(1-s)*mag],{1:(1,.2)}),('mag ignored, constant free',[clu,one],None),('mag ignored, no constant',[clu],None)]:
    for l0,l1 in [(0,nb),(0,7)]:
        u=np.s_[2:,l0:l1];TT=[t[u] for t in T];p,V,c=lsq(Q['B'][u],eB[u],TT,pr);print(f'B {lab:38s} l<{ed[l1]:4d} share {100*p[0]:.2f} +- {100*V[0,0]**.5:.2f} (jk {100*jkf(Q["JB"][(slice(None),)+u],eB[u],TT,pr)[0]:.2f}) others {p[1:].round(2)} chi2 {c:.0f}/{TT[0].size-len(p)}')
print('unplanted, same fit (true 0):');
for T,pr in [([clu,mag],{1:(1,.2)}),([clu],None)]:
    u=np.s_[2:,:];TT=[t[u] for t in T];p,V,c=lsq(Q['A'][u],eA[u],TT,pr);print('  share %.2f +- %.2f (jk %.2f)'%(100*p[0],100*V[0,0]**.5,100*jkf(Q['JA'][:,2:],eA[u],TT,pr)[0]))
np.savez('fit.npz',mag=mag,clu=clu,eA=eA,eB=eB,bL=bL)
