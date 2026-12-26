"""Slope of the control's fitted redshift with source density, beside the slope of its known redshifts."""
import numpy as np
r=np.load('control_xi.npz');z,xi,jk,nz,f,df,dens=[r[k] for k in('z','xi','jk','nz','f','df','dens')];err=lambda q:np.sqrt((len(q)-1)/len(q)*((q-q.mean(0))**2).sum(0))
def amp(y,n):
    a=np.zeros(len(z))
    for t in(z<.4,z>.4):
        s=t&(z<.55)&(n>.15*n[z<.55].max());p=np.polyfit(z[s],np.log(np.clip(y[s]/n[s],1e-4,None)),1,w=n[s]);a[t]=np.exp(np.polyval(p,z[t]))
    return a
def one(sl,k,verbose=1,classes=range(4)):
    A0=amp(xi[k,4],nz[k,4]);M=np.c_[nz[k,4]*A0,df*A0][sl];classes=list(classes)
    def fit(y,V):
        iv=1/V[sl];p=np.linalg.solve(M.T@(M*iv[:,None]),M.T@((iv*y[...,sl]).T));return p[0],p[1]/p[0]
    D,DE,Q,dd,AM=[],[],[],[],[]
    for g in classes:
        V=err(jk[:,k,g])**2;a,d=fit(xi[k,g],V);q=fit(jk[:,k,g],V)[1];D.append(d);DE.append(err(q));Q.append(q-q.mean());dd.append(fit(nz[k,g]*A0,V)[1]);AM.append(a)
    Q=np.array(Q);K=.99*Q@Q.T;iK=np.linalg.inv(K);X=np.c_[np.ones(len(classes)),dens[classes]];C=np.linalg.inv(X.T@iK@X);s=lambda y:(C@X.T@iK@y)[1]
    if verbose:print(f"{str(r['names'][k]):5s} clustering slope {s(np.array(D)):+.4f} +- {C[1,1]**.5:.4f}; direct slope {s(np.array(dd)):+.4f} | shifts {np.round(D,4)} +- {np.round(DE,4)}; direct {np.round(dd,4)}; amplitude {np.round(AM,2)}")
    return s(np.array(D)),C[1,1]**.5,s(np.array(dd)),np.array(D),np.array(DE),np.array(dd)
if __name__=='__main__':
    for lo,hi in((.05,.55),(.075,.525),(.05,.4),(.1,.55)):
        print('window',lo,hi)
        for k in range(2):one((z>lo)&(z<hi),k)
    s0=(z>.05)&(z<.55);print('without the sparsest class');[one(s0,k,1,(1,2,3)) for k in(0,1)]
    A0=amp(xi[0,4],nz[0,4])
    M=(nz[0,4]*A0)[s0]
    for g in range(5):
        V=err(jk[:,0,g])**2;h=lambda y:(y[...,s0]*M/V[s0]).sum(-1)/(M**2/V[s0]).sum();print('class',g,'amplitude, no shift',h(xi[0,g]).round(3),'+-',err(h(jk[:,0,g])).round(3))
