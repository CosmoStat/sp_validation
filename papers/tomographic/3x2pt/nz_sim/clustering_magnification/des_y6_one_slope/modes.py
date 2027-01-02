import sys;sys.argv=['x']
from correlation import *
from scipy.ndimage import gaussian_filter1d
raw=samples(20);ns=raw.shape[1];zm=(raw*ZS).sum(2)*.01;sd0=zm.std(1);m=raw.mean(1,keepdims=True);V=eqcov(.4,.6);out={}
def compress(K,sm=2.5):
    x=gaussian_filter1d(raw,sm,axis=2,mode='constant').transpose(1,0,2).reshape(ns,-1);mu=x.mean(0);U_,s,Vt=np.linalg.svd(x-mu,full_matrices=False);return (mu+(U_[:,:K]*s[:K])@Vt[:K]).reshape(ns,4,300).transpose(1,0,2),(s[:K]**2).sum()/(s**2).sum()
def shift(l,l0,sgn=1):
    w=np.exp(l-l0-(l-l0).max());w/=w.sum();return (zm*w).sum(1)-zm.mean(1),1/(w**2).sum()/ns
def boot(l,l0):
    g=np.random.default_rng(1);o=[]
    for _ in range(50):
        i=g.integers(0,ns,ns);w=np.exp(l[i]-l0[i]-(l-l0).max());w/=w.sum();o.append((zm[:,i]*w).sum(1)-zm[:,i].mean(1))
    return np.std(o,0)
S={'single':dict(groups=ALL),'two':dict(groups=TWO),'measured':dict(ar=T),'qso -0.75':dict(ar=tracer_alpha(qso=-.75)),'qso 0':dict(ar=tracer_alpha(qso=0)),'elg 0.6':dict(ar=tracer_alpha(elg=.6)),'none':dict(mu=0.)}
def go(tag,N,keys,**c):
    l={k:fit(N,**{**dict(V=V),**c,**S[k]})['l'] for k in dict.fromkeys(['single',*keys])}
    print(f'== {tag}: sd lnL {l["single"].std():.1f}, corr with mean z',np.corrcoef(np.vstack([l['single'],zm]))[0,1:].round(2))
    for k in keys:
        d,e=shift(l[k],l['single']);print(f'   {k:10s} dz {d.round(4)} +- {boot(l[k],l["single"]).round(4)} sigma {(d/sd0).round(2)} ESS {e:.2f}',flush=True);out[tag+'|'+k]=dict(dz=d.tolist(),sig=(d/sd0).tolist(),err=boot(l[k],l['single']).tolist(),ess=float(e))
    return l
def mock(ar,m=m): return np.array([m[b,0]@A.T+ar*(m[b,0]@R.T)+AU[b]*(m[b,0]@U.T) for b in range(4)])
if __name__=='__main__':
    for K in(7,15,40):
        N,f=compress(K);print('modes',K,'variance kept %.2f'%f);l=go(f'{K} modes',N,list(S)[1:] if K==7 else ['two','measured'])
    N,_=compress(7)
    d,e=shift(-l['single']*0,0*l['single']);l7=fit(N,V=V,**S['single'])['l']
    for t in(.25,.5,1.): print(f'   removing {t} of my clustering likelihood moves the means by',shift(-t*l7,0*l7)[0].round(4),'ESS %.3f'%shift(-t*l7,0*l7)[1])
    cut=np.ones(35,bool);cut[13]=False
    for tag,c in(('galaxies only',dict(use=GAL)),('no z=0.725 slice',dict(use=cut)),('independent bins',dict(V=eqcov(0,0))),('correlation .6/.8',dict(V=eqcov(.6,.8))),('sys 0.2',dict(ss=.2)),('separate sys',dict(split=True))): go(tag,N,['two','measured'],**c)
    for q in(-.3,-.75):
        y=mock(tracer_alpha(qso=q));S['true']=dict(ar=tracer_alpha(qso=q));go(f'planted quasars {q}',N,['true'],y=y)
    S['true']=dict(ar=T);go('planted, errors/3',N,['two','true'],y=mock(T),V=V/9)
    json.dump(out,open('modes.json','w'),indent=1)
