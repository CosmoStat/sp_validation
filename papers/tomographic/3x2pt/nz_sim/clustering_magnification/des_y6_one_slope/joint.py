"""Joint likelihood of the four source bins, with the covariance between bins that share a reference slice. All nuisance parameters are linear except the source bias, which is profiled by iteration."""
from model import *
def fit(N,y=Y,V=None,ss=.1,split=False,ar=None,groups=None,sd=2.,mu=1.,use=None,bbar=1.,au=AU,mean0=0.):
    """returns log L (source bias profiled, the rest marginalized), best-fit free slopes and their covariance, for every sample"""
    use=np.ones(35,bool) if use is None else use;U4=np.tile(use,4);W=np.linalg.inv(V[np.ix_(U4,U4)]);L=legendre(ZD,split);nl=len(L)
    ar=np.zeros(35) if ar is None else ar;groups=[] if groups is None else groups;ng=len(groups);ns=N.shape[1];out=np.empty(ns);sl=np.zeros((ns,ng));sc=np.zeros((ns,ng,ng));chi2=np.empty(ns);res=np.empty((ns,140))
    a_=np.einsum('bnz,iz->nbi',N,A);r_=mu*np.einsum('bnz,iz->nbi',N,R);u_=mu*np.einsum('bnz,iz->nbi',N,U)/bbar
    for n in range(ns):
        B=np.ones(4);al=np.full(ng,mean0);t=np.zeros((4,nl));
        for it in range(6):
            J=np.zeros((140,4*(2+nl)+ng));pr=np.zeros(J.shape[1]);d=np.empty(140)
            art=ar+sum((g*x for g,x in zip(groups,al)),np.zeros(35))
            for b in range(4):
                s=slice(35*b,35*b+35);k=b*(2+nl);a,r,u=a_[n,b],r_[n,b],u_[n,b]
                S=1+t[b]@L
                J[s,k]=a*S+art*r;J[s,k+1]=SAU[b]*u;pr[k+1]=1
                J[s,k+2:k+2+nl]=ss*B[b]*a[:,None]*L.T;pr[k+2:k+2+nl]=1
                for g in range(ng): J[s,4*(2+nl)+g]=B[b]*r*groups[g]
                d[s]=y[b]-au[b]*u-B[b]*(a+ar*r)-J[s,4*(2+nl):]@np.full(ng,mean0)
            # parameters are offsets: dB about current B with S, slopes held in the column; solve for the full linear step
            pr[4*(2+nl):]=1/sd**2
            x0=np.r_[np.concatenate([np.r_[0,0,0*t[b]] for b in range(4)]),np.zeros(ng)]
            # cross term: column of dB contains current S and slopes, already partly in d, so restrict dB to the plain shape at first order
            for b in range(4): J[35*b:35*b+35,b*(2+nl)]=a_[n,b]*(1+t[b]@L)+art*r_[n,b]
            for b in range(4):
                s=slice(35*b,35*b+35)
                # model at (B+dB, t', al') = B*a*(1+t'L)+B*(ar+al')r + dB*(a(1+tL)+(ar+al)r)
                pass
            Ju=J[U4];F=Ju.T@W@Ju+np.diag(pr);x=np.linalg.solve(F,Ju.T@W@d[U4])
            dB=x[[b*(2+nl) for b in range(4)]];t=np.array([ss*x[b*(2+nl)+2:b*(2+nl)+2+nl] for b in range(4)]);al=mean0+x[4*(2+nl):];B=B+dB
            if np.abs(dB).max()<1e-5: break
        q=np.r_[[k for k in range(J.shape[1]) if not(k<4*(2+nl) and k%(2+nl)==0)]].astype(int)
        rr=d[U4]-Ju@x;c2=rr@W@rr;ld=np.linalg.slogdet(F[np.ix_(q,q)])[1]-np.log(pr[q]).sum()
        out[n]=-.5*(c2+(pr*x**2).sum()+ld);chi2[n]=c2;f=np.linalg.inv(F);sl[n]=al;sc[n]=f[4*(2+nl):,4*(2+nl):];res[n][U4]=rr
    return dict(l=out,al=sl,cov=sc,chi2=chi2,B=B,res=res)
