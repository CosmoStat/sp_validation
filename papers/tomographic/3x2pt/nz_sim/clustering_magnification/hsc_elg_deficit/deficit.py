"""HSC Y3 x DESI: size of the additive ELG fiber deficit, in units of the one measured on DES with DR1, and its effect on mean z."""
import sys,os,json; sys.path.insert(0,'..')
from full import *
import h5py
from scipy.interpolate import BSpline; from scipy.optimize import nnls
# overlap of a source bin with the red galaxies that take the fibers, as a function of angle
nl=np.interp(ZF,*np.loadtxt('lrg_dr1_nz.txt').T); nl=nl/nl.sum()/.05
bl=BS['LRG'][0]*(1+ZF)**2+BS['LRG'][1]
def wang(th,z): return np.interp(np.log(np.radians(th/60)*chi(z)*H),np.log(LR),np.array([np.interp(z,ZG,TAB[:,i]) for i in range(len(LR))]))
TH=np.geomspace(.1,40,40); WT=np.array([wang(TH,z) for z in ZF])      # z, theta
def overlap(n,b=1.): return (n*nl*bl*b)@WT*.05                        # w(theta) of sources with all LRGs
h=h5py.File(os.environ['DES_Y6_SOURCE_NZ']); zd=h['Z_MID'][:]
def unit(n): n=np.clip(n,0,None); return n/n.sum()/.05
DES={b:unit(np.interp(ZF,zd,h[f'NZ_BIN{b}'][::50].mean(0))) for b in(1,2,3,4)}
a=json.load(open('des_x_elg.json')); th=np.array(a['th']); w=np.array(a['w']); e=np.array(a['e'])
OD={b:np.interp(np.log(th),np.log(TH),overlap(DES[b])) for b in DES}
# f(theta): deficit per unit overlap, from DES bins 2 and 3, which hold few galaxies at 1.1<z<1.6; remaining true signal subtracted with unit amplitude
ze=ZF[(ZF>1.1)&(ZF<1.6)]; be=BS['ELGnotqso'][0]*(1+ze)**2+BS['ELGnotqso'][1]
sig={b:np.array([[np.interp(np.log(t),np.log(TH),WT[np.argmin(abs(ZF-z))])*DES[b][np.argmin(abs(ZF-z))]*q for z,q in zip(ze,be)] for t in th]).mean(1) for b in DES}
BP=1.5     # bias of the DES sources
mag={}     # ELGs magnified by the matter each source bin traces
for b in DES:
    o=np.zeros(len(th))
    for zi in ze:
        x=float(chi(zi)); m=ZF<zi; ker=DES[b][m]*K*(1+ZF[m])/HF[m]*(x-XF[m])/x*XF[m]*.05
        o+=ALS['ELGnotqso'](zi)*np.array([ker@np.array([np.interp(np.log(q),np.log(TH),r) for r in WT[m]]) for q in th])/len(ze)
    mag[b]=o
rest={b:w[b-1]-BP*(sig[b]+mag[b]) for b in DES}
num=sum(rest[b]*OD[b]/e[b-1]**2 for b in(2,3)); den=sum(OD[b]**2/e[b-1]**2 for b in(2,3)); f=num/den
for b in DES: print(f'DES bin {b}: w',(1e3*w[b-1][:5]).round(1),'+-',(1e3*e[b-1][:5]).round(1),'clustering',(1e3*BP*sig[b][:5]).round(1),'magnification',(1e3*BP*mag[b][:5]).round(1),'deficit',(1e3*(f*OD[b])[:5]).round(1),'pull',((rest[b]-f*OD[b])/e[b-1])[:5].round(1))
json.dump({str(b):dict(w=w[b-1].tolist(),e=e[b-1].tolist(),clu=(BP*sig[b]).tolist(),mag=(BP*mag[b]).tolist(),de=(f*OD[b]).tolist()) for b in DES},open('des.json','w'))
print('theta',th.round(2),'\nf(theta)',f.round(3),'+-',(den**-.5).round(3))
fT=np.interp(np.log(TH),np.log(th),f)
out={}
def sp(z,v,e,t):
    k=(z>=B[t][0])&(z<=B[t][1]);x,y,s=z[k],v[k],e[k];kn=x[::2];kn=np.sort(np.r_[[x[0]-1e-6]*3,kn,[x[-1]+1e-6]*(3 if kn[-1]==x[-1] else 4)])
    nb=len(kn)-4;bs=[BSpline(kn,np.eye(nb)[i],3,extrapolate=False) for i in range(nb)];M=np.nan_to_num(np.array([b(x) for b in bs]).T);c_,_=nnls(M/s[:,None],y/s)
    g=np.linspace(x[0],x[-1],800);q=np.nan_to_num(np.array([b(g) for b in bs]).T)@c_;q/=np.trapezoid(q,g);return np.trapezoid(q*g,g)
D=np.load(R+'0.3_3_v_1p1/distributions_0.3_3_v_1p1.npz')
for tag,sc in(('0.3_3',(.3,3)),('1_5',(1,5))):
    d=load(tag)
    for t in(3,4):
        n=unit(np.interp(ZF,D['z'],D[f'{t}/nz_median_mu'],left=0,right=0)); wd=fT*overlap(n)      # DES-sized deficit for this bin, w(theta)
        g=G[sc]; rr=np.linspace(*sc,101); W=1/rr/np.trapezoid(1/rr,rr); T={}
        for tr in TR[t]:
            q=d[(d.tomo_bin==t)&(d.tracer==tr)].sort_values('redshift'); T[tr]=[np.round(q.redshift.values,3),q.npz_bs_bp_mag.values.astype(float),q.npz_bs_bp_mag_err.values.astype(float)]
        z=T['ELGnotqso'][0]; c_=[]
        for x in z:
            w0=wbar(x,sc); bp=g[0]*(1+x)**g[1]*np.sqrt(.1/w0); bs=BS['ELGnotqso'][0]*(1+x)**2+BS['ELGnotqso'][1]
            wdef=np.trapezoid(np.interp(np.log(np.degrees(rr/H/chi(x))*60),np.log(TH),wd)*W,rr); c_.append(wdef/(bs*w0*bp))   # f was measured with b_p=1, so it already holds the DES source bias
        c_=np.array(c_)
        al=np.unique(np.concatenate([T[k][0] for k in T])); o=[k for k in T if k!='ELGnotqso']
        rz,rv,re=merge(*[[T[k][i] for k in o] for i in range(3)]); m=np.isin(rz.round(3),z)
        dv=T['ELGnotqso'][1]-rv[m]; de=np.hypot(T['ELGnotqso'][2],re[m]); mean=rv[m]
        A=np.sum(dv*c_/de**2)/np.sum(c_**2/de**2); sA=np.sum(c_**2/de**2)**-.5
        X=np.array([c_,mean]).T/de[:,None]; C2=np.linalg.inv(X.T@X); p=C2@X.T@(dv/de)
        lo=z<1.2; r=lambda s:(np.sum(dv[s]/de[s]**2)/np.sum(1/de[s]**2),np.sum(1/de[s]**2)**-.5)
        mul=np.sum(dv*mean/de**2)/np.sum(mean**2/de**2),np.sum(mean**2/de**2)**-.5
        print(f'\n{tag} bin {t}: DES-sized deficit in n(z) units at z={z[[2,8,12,17]]}:',c_[[2,8,12,17]].round(2),f'| chi2 of ELG = others {np.sum(dv**2/de**2):.1f}/{len(z)}')
        print(f'  ELG minus others: z<1.2 {r(lo)[0]:+.2f}+-{r(lo)[1]:.2f}, z>1.2 {r(~lo)[0]:+.2f}+-{r(~lo)[1]:.2f}; ratio-1 {mul[0]:+.3f}+-{mul[1]:.3f}')
        print(f'  additive amplitude (1 = as on DES, DR1) {A:+.2f}+-{sA:.2f};  with free ratio {p[0]:+.2f}+-{C2[0,0]**.5:.2f}, ratio-1 {p[1]:+.3f}+-{C2[1,1]**.5:.3f}')
        allz=merge(*[[T[k][i] for k in T] for i in range(3)]); rng=np.random.default_rng(1); dr={k:[] for k in('all','no ELG','DES-sized removed','upper removed')}
        up=max(A,0)+1.64*sA
        for i in range(301):
            Y={k:T[k][1]+(rng.normal(size=len(T[k][0]))*T[k][2] if i else 0) for k in T}
            for lab in dr:
                ks=o if lab=='no ELG' else list(T); s=dict(zip(dr,(0,0,1,up)))[lab]
                v=[Y[k]-(s*c_ if k=='ELGnotqso' else 0) for k in ks]; dr[lab].append(sp(*merge([T[k][0] for k in ks],v,[T[k][2] for k in ks]),t))
        dr={k:np.array(x) for k,x in dr.items()}
        for lab in list(dr)[1:]: q=dr[lab]-dr['all']; print(f'  mean z, {lab:18s} {q[0]:+.4f} (draws {q[1:].mean():+.4f}+-{q[1:].std():.4f})',f' [all: {dr["all"][0]:.4f}+-{dr["all"][1:].std():.4f}, {lab}: +-{dr[lab][1:].std():.4f}]')
        out[f'{tag}|{t}']=dict(z=z.tolist(),c=c_.tolist(),elg=T['ELGnotqso'][1].tolist(),elge=T['ELGnotqso'][2].tolist(),oz=rz.tolist(),o=rv.tolist(),oe=re.tolist(),A=A,sA=sA,up=up,Af=p.tolist(),Afe=np.sqrt(np.diag(C2)).tolist(),mul=mul,**{'dz '+k:[float((x-dr['all'])[0]),float((x-dr['all'])[1:].std())] for k,x in dr.items()})
json.dump(out,open('deficit.json','w'))
