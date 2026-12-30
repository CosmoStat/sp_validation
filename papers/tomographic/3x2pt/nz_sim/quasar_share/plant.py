"""Larger plants: quasar half weighted by PW, three random halves each. Same estimator as real.py, no jackknife."""
import os,numpy as np
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'spectra.py')).read().split('PW=1.')[0].replace("half=rng.random(len(qp))<.5","half=None");exec(src)
F=np.load('fit.npz');mag,clu=F['mag'],F['clu'];Q=np.load('real.npz');nm=(2*cen+1)*np.diff(ed)*f;one=np.ones_like(clu[2:])*1e-7
b_all=[]
for PW in (5.,15.):
    for r in range(3):
        half=np.random.default_rng(100+r).random(len(qp))<.5;P=half&hi
        w=np.r_[lw,qw[P]*PW];L,_=lfield(np.r_[lp,qp[P]],w);aL=alm(L);s=(qw[P]*PW).sum()/w.sum();CM=binn(X(aL,aL));y=[];e=[]
        for i in range(2,6):
            k=(qz>SL[i])&(qz<SL[i+1])&~half;q,_=qfield(qp[k],qw[k]);aq=alm(q);c=binn(X(aL,aq));y.append(c);e.append(np.sqrt((CM*binn(X(aq,aq))+c**2)/nm))
        y=np.array(y);e=np.array(e);o=[]
        for lab,T,pr in [('const free',[clu[2:],(1-s)*mag[2:],one],1),('no const',[clu[2:],(1-s)*mag[2:]],1),('mag ignored',[clu[2:],one],0)]:
            T=np.array([t.ravel() for t in T]);W=1/e.ravel()**2;H=(T*W)@T.T;g=(T*W)@y.ravel()
            if pr: H[1,1]+=1/.2**2;g[1]+=1.2/.2**2
            V=np.linalg.inv(H);p=V@g;o.append(f'{lab} {100*p[0]:.1f}+-{100*V[0,0]**.5:.1f}'+(f' (c {p[-1]:.1f}+-{V[-1,-1]**.5:.1f})' if 'const free' in lab else ''))
        print(f'weight {PW:.0f} half {r} planted {100*s:.1f}% |',' | '.join(o),flush=True)
