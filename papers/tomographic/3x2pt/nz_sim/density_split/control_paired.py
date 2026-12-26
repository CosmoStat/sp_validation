"""Slopes of bin 1 and of the control in the same simulated skies, against the measured pair."""
import json,os,sys,numpy as np,glob
CFG=json.load(open(os.environ["DENSITY_SPLIT_SURVEY"]))
P=sorted(glob.glob('out/control_*.npz'));R=[np.load(p) for p in P];z=R[0]['z'];sl=(z>.05)&(z<.55);err=lambda q:np.sqrt((len(q)-1)/len(q)*((q-q.mean(0))**2).sum(0))
Y=np.array([r['xi'][3,0] for r in R]).mean(0);F=[R[0]['f'][0],R[0]['fC']];df=R[0]['df'][0]
def amp(k):
    a=np.zeros(len(z))
    for t in(z<.4,z>.4):
        s=t&(z<.55)&(F[k]>.15*F[k].max());p=np.polyfit(z[s],np.log(np.clip(Y[s,k]/F[k][s],1e-4,None)),1,w=F[k][s]);a[t]=np.exp(np.polyval(p,z[t]))
    return a
A=[amp(0),amp(1)]
def slope(r,k,v=1):
    M=np.c_[F[k]*A[k],df*A[k]][sl];D,Q,am=[],[],[]
    for g in range(4):
        y,yj=r['xi'][v,g,:,k],r['jk'][:,v,g,:,k];iv=1/err(yj)[sl]**2;f=lambda y:np.linalg.solve(M.T@(M*iv[:,None]),M.T@((iv*y[...,sl]).T));p=f(y);q=f(yj);q=q[1]/q[0];D.append(p[1]/p[0]);Q.append(q-q.mean());am.append(p[0])
    Q=np.array(Q);iK=np.linalg.inv(.99*Q@Q.T);X=np.c_[np.ones(4),r['dens'][v]/CFG['mean_density']-1];C=np.linalg.inv(X.T@iK@X);return (C@X.T@iK@np.array(D))[1],C[1,1]**.5,am[0]
S=np.array([[slope(r,k) for k in(0,1)] for r in R]);b,c=S[:,0,0],S[:,1,0];d=b-c;n=len(b);np.savez('pair.npz',S=S)
for nm,x,e in(('bin 1',b,S[:,0,1]),('control',c,S[:,1,1])):print(f'{nm}: mean {x.mean():+.4f} scatter {x.std(ddof=1):.4f} jackknife {np.median(e):.4f}')
print('correlation',np.corrcoef(b,c)[0,1].round(3),f'difference mean {d.mean():+.4f} scatter {d.std(ddof=1):.4f}')
m1,e1=CFG["measured_slopes"][0];mc,ec,dr=[float(x) for x in sys.argv[1:4]]   # control: clustering slope, its jackknife error, slope of its known redshifts
print('n',n,'measured difference',m1-mc,'sigma',((m1-mc-d.mean())/d.std(ddof=1)).round(2),'with the direct slope removed',((m1-(mc-dr)-d.mean())/d.std(ddof=1)).round(2),'skies beyond',(np.abs(d-d.mean())>=m1-mc-d.mean()).sum())
print('control below the measured trend:',((m1-mc+dr+c.mean())/c.std(ddof=1)).round(2),'sigma; control vs 0:',((mc-dr-c.mean())/c.std(ddof=1)).round(2))
print('sparsest class amplitude, control: scatter',S[:,1,2].std(ddof=1).round(2),'share below .22:',(S[:,1,2]<.22).mean().round(3))
infl=[np.sqrt((((S[:,k,0]-S[:,k,0].mean())/S[:,k,1])**2).mean()) for k in(0,1)];print('true error over jackknife, bin 1 and control',np.round(infl,2))
print('bin 1 significance: bias removed, quoted error inflated',((m1-b.mean())/(e1*infl[0])).round(2),'skies beyond the quoted significance',(np.abs(b/S[:,0,1])>=abs(m1/e1)).sum(),'largest slope',np.abs(b).max().round(3))
x=(ec*infl[1])**2-c.var(ddof=1);D=np.sqrt(d.var(ddof=1)+max(x,0));print('control error, inflated',round(ec*infl[1],4),'conservative scatter of the difference',D.round(4),'sigma',((m1-mc+dr-d.mean())/D).round(2),((m1-mc-d.mean())/D).round(2))
print('control consistent with 0:',((mc-dr-c.mean())/(ec*infl[1])).round(2),'below the trend by',((m1-(mc-dr-c.mean()+b.mean()))/(ec*infl[1])).round(2))
