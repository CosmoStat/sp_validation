"""DES Y6 clustering-redshift likelihood (arXiv:2510.23565) for the four source bins, with a free choice of reference magnification slopes."""
import os,sys,json,h5py,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
from core import wbar,chi,Hz,c,H,OM
HERE=os.path.dirname(os.path.abspath(__file__))
NZ=os.environ.get('DES_Y6_SOURCE_NZ','desy6_source_redshift.h5')
SC=(1.5*.677,5*.677)
AU=np.array([-.186,-.248,-.122,.366]);SAU=np.array([.022,.026,.024,.028])
MWZ=np.array([.428,.561,.849,1.191])
PT=json.load(open(os.path.join(HERE,'points.json')))
ZD,Y,E,BR=(np.array(PT[k]) for k in('z','y','err','b_ref'))
GAL=np.arange(35)<21;DZ=np.where(GAL,.05,.1)
def tracer_alpha(qso=-.3,elg=.18,lrg=1.02,cm=0.,low=1.45):
    z=ZD[:21];cmass=1.71+8.78*(z-.55)+cm
    fc=np.interp(z,[.4,.45,.6,.65,.75,.85],[0,1,1,.47,.05,0]);fl=np.interp(z,[.6,.65,.75,.85,.95,1.02],[0,.24,.27,.19,.13,0]);fe=np.interp(z,[.6,.65,.75,.85,.95,1.02],[0,.29,.68,.81,.87,1]);f0=1-fc-fl-fe
    return np.r_[f0*low+fc*cmass+fl*lrg+fe*elg,np.full(14,qso)]
ZS=np.arange(300)*.01+.005
def operators():
    K=3*(100*H)**2*OM/c;X=chi(ZS);HH=Hz(ZS);A=np.zeros((35,300));R=A.copy();U=A.copy()
    zc=np.arange(.025,3,.05)
    for i,z in enumerate(ZD):
        A[i]=(np.abs(ZS-z)<DZ[i]/2);A[i]/=A[i].sum()*.01
        xi=float(chi(z));w0=wbar(z,SC);m=zc<z-.01
        wl=np.array([wbar(x,SC,xi and float(chi(x))/xi) for x in zc[m]]) if m.any() else np.zeros(1)
        lo=ZS<z
        if m.sum()>1: R[i,lo]=K*(1+ZS[lo])/HH[lo]*(xi-X[lo])/xi*X[lo]*np.interp(ZS[lo],zc[m],wl)/w0/BR[i]
        hi=ZS>z;U[i,hi]=K*(1+z)/float(Hz(z))*(X[hi]-xi)/X[hi]*xi
    return A*.01,R*.01,U*.01
A,R,U=operators()
def samples(step=10,unblend=True):
    h=h5py.File(NZ);N=[]
    for b in range(1,5):
        n=h[f'NZ_BIN{b}'][::step].astype(float);n/=n.sum(1,keepdims=True)*.01
        if unblend:
            f=MWZ[b-1]/((n.mean(0)*ZS).sum()*.01)
            n=np.array([np.interp(ZS/f,ZS,x,left=0,right=0) for x in n]);n/=n.sum(1,keepdims=True)*.01
        N.append(n)
    return np.array(N)
def legendre(z,split):
    def t(z,a,b): x=.85*(2*z-a-b)/(b-a);return np.array([np.ones_like(x),np.sqrt(3)*x])/.85
    if not split: return t(z,.05,2.2)
    o=np.zeros((4,35));o[:2,:21]=t(z[:21],.05,1.1);o[2:,21:]=t(z[21:],.8,2.2);return o
BB=np.linspace(.55,1.6,22)
def loglike(N,y=Y,e=E,ss=.1,split=False,bbar=1.,ar=None,prior=None,groups=None,mu=1.,use=None,au=AU):
    """log L per sample. ar: fixed slope per point; groups: list of masks, each a free slope with Gaussian prior (mean,sd). Shared slopes are integrated on a grid."""
    use=np.ones(35,bool) if use is None else use;L=legendre(ZD,split)[:,use]
    ar=np.zeros(35) if ar is None else ar
    if groups is None: G=[(0.,1.)];gm=np.zeros((1,35));gp=np.array([0.])
    else:
        g=np.linspace(-6,6,49);mesh=np.array(np.meshgrid(*[g]*len(groups),indexing='ij')).reshape(len(groups),-1).T
        gm=mesh@np.array(groups,float);gp=-.5*((mesh-prior[0])**2).sum(1)/prior[1]**2
    tot=np.zeros((len(gm),N.shape[1]));bb=np.zeros((4,N.shape[1]))
    for b in range(4):
        a=N[b]@A.T;r=mu*N[b]@R.T;u=mu*N[b]@U.T/bbar;W=e[b][use]**-2;a,r,u=a[:,use],r[:,use],u[:,use]
        best=np.full((len(gm),N.shape[1]),-np.inf)
        for B in BB:
            J=np.concatenate([ss*B*a[:,None]*L[None],(SAU[b]*u)[:,None]],1)
            Q=np.eye(J.shape[1])+np.einsum('nik,k,njk->nij',J,W,J);Qi=np.linalg.inv(Q);ld=np.linalg.slogdet(Q)[1]
            base=y[b][use]-B*(a+ar[use]*r)-au[b]*u
            # residual is base - B*gm*r : quadratic for every grid slope
            res=base[None]-B*gm[:,None,use]*r[None];v=np.einsum('gnk,k,nik->gni',res,W,J)
            lp=-.5*(res**2@W-np.einsum('gni,nij,gnj->gn',v,Qi,v)+ld)
            up=lp>best;best=np.where(up,lp,best)
        tot+=best
    t=tot+gp[:,None];m=t.max(0);return m+np.log(np.exp(t-m).sum(0)),t,(mesh if groups is not None else None)
ALL=[np.ones(35)];TWO=[GAL*1.,~GAL*1.]
