from joint import *
N=samples(100);m=N.mean(1,keepdims=True);T=tracer_alpha()
fe=np.interp(ZD,[.6,.65,.75,.85,.95,1.02],[0,.29,.68,.81,.87,1])*GAL;THREE=[GAL-fe,fe,~GAL*1.]
def eqcov(rg,rq,s=1.):
    V=np.zeros((140,140))
    for i in range(35):
        r=rg if GAL[i] else rq;k=np.arange(4)*35+i;V[np.ix_(k,k)]=s**2*((1-r)*np.eye(4)+r)*np.outer(E[:,i],E[:,i])
    return V
def lnl(V,**kw): f=fit(m,V=V,**kw);return f['l'][0]-.5*np.linalg.slogdet(V)[1],f
K={'single':dict(groups=ALL),'two':dict(groups=TWO),'red/ELG/QSO':dict(groups=THREE),'measured':dict(ar=T),'none':dict(mu=0.)}
if __name__=='__main__':
    for k in('single','two','measured'):
        g=[(lnl(eqcov(a,b),**K[k])[0],a,b) for a in(0,.1,.2,.3,.4,.5,.6,.7) for b in(0,.2,.4,.6)];print(k,'best correlation (lnL, gal, qso)',max(g),' at 0,0:',g[0][0])
    f=fit(m,V=eqcov(0,0),groups=TWO);r=f['res'][0].reshape(4,35)/E
    print('residual correlation gal\n',np.corrcoef(r[:,:21]).round(2),'\nqso\n',np.corrcoef(r[:,21:]).round(2))
    print('chi2 per bin gal',(r[:,:21]**2).sum(1).round(1),'/21 qso',(r[:,21:]**2).sum(1).round(1),'/14')
    print('largest residuals',[(b+1,float(ZD[i]),'G' if GAL[i] else 'Q',round(float(r[b,i]),1)) for b in range(4) for i in range(35) if abs(r[b,i])>2.2])
