"""Full correction: subtract the magnification caused by (and suffered by) the whole n(z), at the measured angle, for each tracer."""
from core import *
ZF=np.arange(.025,2.9,.05);XF=chi(ZF);HF=Hz(ZF);K=3*(100*H)**2*OM/c
_c={}
def wa(zj,zi,sc):
    k=(round(zj,3),round(zi,3),sc)
    if k not in _c:_c[k]=wbar(zj,sc,float(chi(zj)/chi(zi)))
    return _c[k]
def terms(z,tr,tomo,sc,ap,n,als=None):
    "magnification contribution to each measured point, for unit-normalised n on ZF; returns (reference magnified, sources magnified)"
    g=G[sc];a=als or ALS[tr];bp=lambda x,w:g[0]*(1+x)**g[1]*np.sqrt(.1/w);ug=[];gu=[]
    BF=np.array([bp(x,wa(x,x,sc)) for x in ZF])
    for zi in z:
        xi=float(chi(zi));w0=wa(zi,zi,sc);bi=bp(zi,w0);bs=BS[tr][0]*(1+zi)**2+BS[tr][1];lo=ZF<zi-.01;hi=ZF>zi+.01
        wl=np.array([wa(x,zi,sc) for x in ZF[lo]])
        ug.append(a(zi)/(bi*bs)*np.sum(BF[lo]*n[lo]*K*(1+ZF[lo])/HF[lo]*(xi-XF[lo])/xi*XF[lo]*wl)*.05/w0 if lo.any() else 0.)
        gu.append(ap/bi*K*(1+zi)/float(Hz(zi))*xi*np.sum(n[hi]*(XF[hi]-xi)/XF[hi])*.05)
    return np.array(ug),np.array(gu)
