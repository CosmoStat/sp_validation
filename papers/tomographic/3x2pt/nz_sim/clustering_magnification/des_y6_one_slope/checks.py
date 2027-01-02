from model import *
import pyccl as ccl
from core import C
print('alpha',tracer_alpha().round(2))
# magnification terms against CCL: gaussian source n(z) at .5, box reference at 1.05 (and the reverse, source at 1.2, reference .525)
ell=np.unique(np.geomspace(2,6e4,260).astype(int)).astype(float);z=np.linspace(0,3,1501)
th=np.geomspace(SC[0],SC[1],40)
for zr,zs in ((1.05,.5),(1.85,.9),(.525,1.2)):
    i=np.where(np.isclose(ZD,zr))[0][-1];n=np.exp(-.5*((ZS-zs)/.1)**2);n/=n.sum()*.01
    nr=(abs(z-zr)<DZ[i]/2)*1.;ns=np.interp(z,ZS,n);o=np.ones_like(z)
    s=lambda al:(z,(al+1)/2.5*o)
    def w(ar,au,br,bu):
        t1=ccl.NumberCountsTracer(C,has_rsd=False,dndz=(z,nr),bias=(z,br*o) if br else None,mag_bias=s(ar) if ar else None);t2=ccl.NumberCountsTracer(C,has_rsd=False,dndz=(z,ns),bias=(z,bu*o) if bu else None,mag_bias=s(au) if au else None)
        cl=ccl.angular_cl(C,t1,t2,ell);x=ccl.correlation(C,ell=ell,C_ell=cl,theta=np.degrees(th/H/chi(zr)),type='NN',method='FFTLog');return np.trapezoid(x/th,th)/np.log(th[-1]/th[0])
    w0=wbar(zr,SC)
    print(f'ref z={zr} src z={zs}: reference magnified mine {R[i]@n*BR[i]:.5f} CCL {w(1,0,0,1)/w0:.5f} | source magnified mine {U[i]@n:.5f} CCL {w(0,1,1,0)/w0:.5f}')
N=samples(40);m=N.mean(1)
for b in range(4):
    print('bin',b+1,'n at refs z>.8 gal',(m[b]@A.T)[15:21].round(3),'| ref-mag per unit alpha',(m[b]@R.T)[15:21].round(3),'qso',(m[b]@R.T)[21:].round(3),'| src-mag',(AU[b]*m[b]@U.T)[[2,6,10,14,18,20]].round(4))
    print('   excess y - n at gal z>.9',(Y[b]-m[b]@A.T)[17:21].round(2),'+-',E[b][17:21].round(2))
