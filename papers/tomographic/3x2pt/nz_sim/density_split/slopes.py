"""densfit.py's fit on the simulated skies: per class, b0*(n - d*n') in the bin's window; generalised least-squares slope of d against density."""
import json,os,numpy as np,glob
CFG=json.load(open(os.environ['DENSITY_SPLIT_SURVEY']))
WIN=[(.05,.55),(.2,.75)];VN=['classes from depth map alone','as in the DESI test (3 deg)','per 1 deg pixel'];MEAS=CFG['measured_slopes']
null=sorted(glob.glob('out/null_*.npz'));ref=[np.load(p) for p in null];Y=np.array([r['xi'][3,0] for r in ref]).mean(0)  # mean full-sky signal
f,df,z=ref[0]['f'],ref[0]['df'],ref[0]['z']
def amp(k):  # signal per unit n(z), smooth in z within each reference tracer
    a=np.zeros(len(z))
    for t in(z<.4,z>.4):
        s=t&(f[k]>.15*f[k].max());w=f[k][s];p=np.polyfit(z[s],np.log(np.clip(Y[s,k]/f[k][s],1e-4,None)),1,w=w);a[t]=np.exp(np.polyval(p,z[t]))
    return a
AMP=[amp(0),amp(1)]
def fit(k,y,V,sl):
    A=np.c_[f[k]*AMP[k],df[k]*AMP[k]][sl];iv=1/V[sl];p=np.linalg.solve(A.T@(A*iv[:,None]),A.T@(iv*y.T[sl] if y.ndim==1 else (iv[:,None]*y.T[sl])));return p[0],p[1]/p[0]
err=lambda q:np.sqrt((len(q)-1)/len(q)*((q-q.mean(0))**2).sum(0))
def run(paths):
    S=np.full((len(paths),3,2,2),np.nan);D=np.full((len(paths),3,2,5),np.nan);DE=D.copy();AM=D.copy();P=np.full((len(paths),3,2),np.nan)
    for m,pth in enumerate(paths):
        r=np.load(pth)
        for v in range(3):
            for k in range(2):
                sl=(z>WIN[k][0])&(z<WIN[k][1]);Q=[]
                for g in range(-1,4):
                    y,yj=(r['xi'][3,0,:,k],r['jk'][:,3,0,:,k]) if g<0 else (r['xi'][v,g,:,k],r['jk'][:,v,g,:,k]);ok=sl&(err(yj)>0);V=err(yj)**2;a,d=fit(k,y,V,ok);q=fit(k,yj,V,ok)[1];D[m,v,k,g+1]=d;DE[m,v,k,g+1]=err(q);AM[m,v,k,g+1]=a
                    if g>=0:Q.append(q-q.mean())
                Q=np.array(Q);K=.99*Q@Q.T;iK=np.linalg.inv(K);X=np.c_[np.ones(4),r['dens'][v]/CFG['mean_density']-1];C=np.linalg.inv(X.T@iK@X);p=C@X.T@iK@D[m,v,k,1:];S[m,v,k]=p[1],C[1,1]**.5
                x=D[m,v,k,1:]-X@p;P[m,v,k]=x@iK@x
    return S,D,DE,AM,P
if __name__=='__main__':
    print('signal per unit n(z)',[a.round(4)[::4] for a in AMP])
    for tag in('null','inj'):
        paths=sorted(glob.glob(f'out/{tag}_*.npz'))
        if len(paths)<2: continue
        S,D,DE,AM,P=run(paths);n=len(S);print('####',tag,n,'skies');np.savez(f'res_{tag}.npz',S=S,D=D,DE=DE,AM=AM,P=P)
        for v in range(3):
            for k in range(2):
                s,e=S[:,v,k].T;lo,hi=np.percentile(s,[16,84]);M=MEAS[k]
                print(f'{VN[v]:30s} bin {k+1}: slope mean {s.mean():+.4f} +- {s.std(ddof=1)/n**.5:.4f} median {np.median(s):+.4f} | scatter {s.std(ddof=1):.4f} (68% half-width {(hi-lo)/2:.4f}) | jackknife error median {np.median(e):.4f} | rms of slope/error {np.sqrt((((s-s.mean())/e)**2).mean()):.2f} | beyond measured size {(np.abs(s)>=abs(M[0])).sum()}, beyond measured significance {(np.abs(s/e)>=abs(M[0]/M[1])).sum()} of {n}')
                if v==1:print('    shift by class (all, sparse..dense)',D[:,v,k].mean(0).round(4),'scatter',D[:,v,k].std(0,ddof=1).round(4),'jackknife',np.median(DE[:,v,k],0).round(4),'amplitude',AM[:,v,k].mean(0).round(3))
