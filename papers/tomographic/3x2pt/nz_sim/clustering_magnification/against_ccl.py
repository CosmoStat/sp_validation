"""Independent check of the kernel: CCL's own number-count tracers with mag_bias, summed to w(theta), against full.terms."""
from full import *
sc=(.3,3);n=np.exp(-.5*((ZF-.77)/.16)**2);n/=n.sum()*.05
zz=np.linspace(.01,3,1200);nn=np.exp(-.5*((zz-.77)/.16)**2)
bw=np.array([G[sc][0]*(1+x)**G[sc][1]*np.sqrt(.1/wa(x,x,sc)) for x in ZF]);bz=np.interp(zz,ZF,bw)
ell=np.unique(np.geomspace(2,2e5,400))
for tr,zi in (('QSO',.975),('QSO',1.475),('QSO',2.075),('LRG',.525),('LRG',.825)):
    n1=((zz>zi-.025)&(zz<zi+.025))*1.;one=np.ones_like(zz);bs=BS[tr][0]*(1+zi)**2+BS[tr][1]
    s_=lambda al:(al+1)/2.5
    T=lambda nz,b,s:ccl.NumberCountsTracer(C,has_rsd=False,dndz=(zz,nz),bias=(zz,b),mag_bias=None if s is None else (zz,s*one))
    r=np.linspace(*sc,60);W=1/r/np.trapezoid(1/r,r);th=np.degrees(r/H/float(chi(zi)))
    def w(a,b):
        cl=ccl.angular_cl(C,a,b,ell);return np.trapezoid(W*ccl.correlation(C,ell=ell,C_ell=cl,theta=th,type='NN',method='FFTLog'),r)
    den=bs*np.interp(zi,zz,bz)*wa(zi,zi,sc)
    ug=w(T(n1,0*one,s_(ALS[tr](zi))),T(nn,bz,None))/den;gu=w(T(n1,bs*one,None),T(nn,0*one,s_(-.837)))/den
    u,g=terms(np.array([zi]),tr,2,sc,-.837,n);print(tr,zi,f'reference magnified: CCL {ug:+.4f} mine {u[0]:+.4f} | sources magnified: CCL {gu:+.4f} mine {g[0]:+.4f}')
