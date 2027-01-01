"""Mock with a known n(z): cross-correlations from full CCL integrals at the measured angles, then both kernels are asked to recover it."""
from core import *
import sys
def cross(t,tr,sc,nz_of,ap,zmax=2.5):
    d=load('0.3_3');q=d[(d.tomo_bin==t)&(d.tracer==tr)].sort_values('redshift');z=q.redshift.values
    g=G[sc];zf=np.linspace(.02,zmax,500);nf=nz_of(zf);nf/=np.trapezoid(nf,zf);X=chi(zf)
    b=lambda x: np.array([g[0]*(1+y)**g[1]*np.sqrt(.1/wbar(y,sc)) for y in np.atleast_1d(x)]);bf=b(zf);dz=np.mean(np.diff(z));K=3*(100*H)**2*OM/c
    bs=BS[tr][0]*(1+z)**2+BS[tr][1];out=[]
    for i,zi in enumerate(z):
        xi=float(chi(zi));w0=wbar(zi,sc);f=zf<zi
        # foreground photometric matter magnifies the reference: matter seen at the angle of the measurement
        r=np.linspace(sc[0],sc[1],60);W=1/r/np.trapezoid(1/r,r)
        zz=zf[f][::6];y=[np.trapezoid(W*wth(np.degrees(r/H/xi),x),r) for x in zz]
        y=np.exp(np.interp(zf[f],zz,np.log(y))) if len(zz)>1 else np.zeros(f.sum())
        ug=np.trapezoid(bf[f]*nf[f]*K*(1+zf[f])/Hz(zf[f])*(xi-X[f])/xi*X[f]*y,zf[f])*ALS[tr](zi)
        b_=~f;gu=ap*bs[i]*K*(1+zi)/Hz(zi)*xi*w0*np.trapezoid(nf[b_]*(X[b_]-xi)/X[b_],zf[b_])
        bi=b(zi)[0];out.append((np.interp(zi,zf,nf)*bi*bs[i]*w0+ug+gu)/(bi*bs[i]*w0))
    return z,np.array(out),np.interp(z,zf,nf)
if __name__=='__main__':
    sh={2:lambda z:np.exp(-.5*((z-.77)/.16)**2),3:lambda z:np.exp(-.5*((z-1.08)/.2)**2),4:lambda z:np.exp(-.5*((z-1.36)/.22)**2)}
    for t in (2,3,4):
        for sc in ((.3,3),):
            z,m,true=cross(t,'QSO',sc,sh[t],AP[t]);ok=(z>=B[t][0])&(z<=B[t][1])&(z>.8)
            a=np.linalg.solve(matrix(z,'QSO',t,sc),m);b=np.linalg.solve(matrix(z,'QSO',t,sc,angle=True),m)
            tail=z>(1.3 if t==2 else 1.6 if t==3 else 1.9)
            f=lambda v:(100*np.sum(v[tail]-true[tail])*.05)
            print(f'bin {t} QSO {sc}: missing area in far tail (points of share): uncorrected {f(m):+.2f}, released {f(a):+.2f}, same-angle {f(b):+.2f}; rms error {np.std(m-true):.4f} {np.std(a-true):.4f} {np.std(b-true):.4f}')
