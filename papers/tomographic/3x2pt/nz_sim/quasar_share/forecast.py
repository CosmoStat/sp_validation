"""Part B: error on the share of each source bin beyond z = 1.5 from its correlation with DESI quasars in slices. Gaussian."""
import json,os,numpy as np,pyccl as ccl
S=json.load(open(os.environ['QUASAR_SHARE_SURVEY']))
K=np.load(S['source_nz']);z=K['z'];nz=lambda y:y/np.trapezoid(y,z);core=[nz(c) for c in K['core']];tl=[nz(t) for t in K['tail']];D=np.load('maps.npz')
C=ccl.Cosmology(Omega_c=.262,Omega_b=.049,h=.674,sigma8=.811,n_s=.965,transfer_function='eisenstein_hu');bq=.278*((1+z)**2-6.565)+2.393;sl=np.where(z<2.1,.099,np.where(z<2.5,.185,.244))
share=np.array(S['share']);now=np.array(S['share_error']);ns=np.array(S['density_arcmin2'])*(60*180/np.pi)**2;bc=S['source_bias'];BT=2.0
SL=[1.5,1.8,2.1,2.5,3.5];ed=np.unique(np.geomspace(100,3000,16).astype(int));cen=(ed[1:]+ed[:-1])/2.;cl=lambda a,b:ccl.angular_cl(C,a,b,cen);one=np.ones_like(z)
NC=lambda n,b,m=None:ccl.NumberCountsTracer(C,has_rsd=False,dndz=(z,n),bias=(z,b),mag_bias=None if m is None else (z,m))
q=[];mq=[];nq=[];A=S['overlap_deg2']
for a,b in zip(SL,SL[1:]):
    j=(D['qz']>a)&(D['qz']<b);h,e=np.histogram(D['qz'][j],30,(a,b),weights=D['qw'][j]);n=nz(np.interp(z,(e[1:]+e[:-1])/2,h,left=0,right=0));q.append(NC(n,bq));mq.append(NC(n,0*z,sl));w=D['qw'][j];nq.append(w.sum()**2/(w**2).sum()/(A/3282.8))
cqq=[cl(x,x) for x in q];res={}
for lab,area,boost in [('DR1',A,1.),('all of UNIONS, 1.5 x quasars',S['full_area_deg2'],1.5)]:
    for lmax in (1000,3000):
        for b in range(4):
            c0,t=NC(core[b],bc[b]*one),NC(tl[b],BT*one);sig=np.array([cl(t,x) for x in q]);m=np.array([cl(c0,x) for x in mq]);u=cen<lmax;nm=(2*cen+1)*np.diff(ed)*area/41253
            f=share[b];Cu=(1-f)**2*cl(c0,c0)+f*f*cl(t,t)+1/ns[b]
            e=np.array([np.sqrt((Cu*(cqq[i]+1/(nq[i]*boost))+(f*sig[i]+(1-f)*m[i])**2)/nm) for i in range(4)]);W=(1/e**2)[:,u];s,g=sig[:,u],m[:,u]
            F=lambda x,y:(x*y*W).sum();stat=F(s,s)**-.5;bias=F(s,g)*(1-f)/F(s,s)
            def marg(p): H=np.array([[F(s,s),F(s,g)],[F(s,g),F(g,g)+1/p**2]]);return np.linalg.inv(H)[0,0]**.5
            m15,m05=marg(.15),marg(.05);tot=np.hypot(m15,.2*f);tot2=np.hypot(m05,.1*f)
            res[f'{lab}|{lmax}|{b+1}']=[100*x for x in(stat,m15,m05,bias,tot,tot2)];print(f'{lab:30s} l<{lmax} bin {b+1} share {100*f:.1f} now +-{now[b]:.2f} | stat {100*stat:.2f} mag15% {100*m15:.2f} mag5% {100*m05:.2f} | bias if mag ignored {100*bias:+.1f} | total {100*tot:.2f}, optimistic {100*tot2:.2f}')
json.dump(res,open('forecast.json','w'))
print('n_q per deg2',np.round(np.array(nq)/3282.8,1),'Cu/shot at l=500, last bin',Cu[np.searchsorted(cen,500)]*ns[3])
