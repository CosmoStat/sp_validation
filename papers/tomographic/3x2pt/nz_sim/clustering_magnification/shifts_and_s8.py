"""Positive B-spline fit (knot every two points, as in the paper), then S8 response of an HSC-like shear analysis."""
from full import *; import json
from scipy.interpolate import BSpline; from scipy.optimize import nnls
S=json.load(open('slope.json'));AC={t:2.5*S[f'lp_zbest{t}']-1 for t in TR};AD={1:-.19,2:-.25,3:-.12,4:.37}
E=np.load(R+'0.3_3_v_1p1/expectations_0.3_3_v_1p1.npz')
zf=np.linspace(0,2.2,1101)
def sp(z,v,e,t):
    k=(z>=B[t][0])&(z<=B[t][1]);x,y,s=z[k],v[k],e[k];kn=x[::2];kn=np.r_[[x[0]-1e-6]*3,kn,[x[-1]+1e-6]*(3 if kn[-1]==x[-1] else 4)]
    kn=np.sort(kn);nb=len(kn)-4;bs=[BSpline(kn,np.eye(nb)[i],3,extrapolate=False) for i in range(nb)]
    M=np.nan_to_num(np.array([b(x) for b in bs]).T);c_,_=nnls(M/s[:,None],y/s);g=np.linspace(x[0],x[-1],800);f=np.nan_to_num(np.array([b(g) for b in bs]).T)@c_
    f/=np.trapezoid(f,g);return np.trapezoid(f*g,g),np.interp(zf,g,f,left=0,right=0)
out={};nzs={};rng=np.random.default_rng(1)
for tag,sc in(('0.3_3',(.3,3)),('1_5',(1,5))):
    d=load(tag);D=np.load(R+'0.3_3_v_1p1/distributions_0.3_3_v_1p1.npz')
    for t in TR:
        n=np.clip(np.interp(ZF,D['z'],D[f'{t}/nz_median_mu'],left=0,right=0),0,None);n/=n.sum()*.05;L=[]
        for tr in TR[t]:
            q=d[(d.tomo_bin==t)&(d.tracer==tr)].sort_values('redshift');L.append((tr,q.redshift.values,*[q[c].values.astype(float) for c in('npz_bs_bp','npz_bs_bp_err','npz_bs_bp_mag','npz_bs_bp_mag_err')]))
        zz,v0,e0=merge(*[[l[i] for l in L] for i in(1,2,3)]);rel=merge(*[[l[i] for l in L] for i in(1,4,5)]);A=np.trapezoid(v0[(zz>=B[t][0])&(zz<=B[t][1])],zz[(zz>=B[t][0])&(zz<=B[t][1])])
        V={'none':(v0,e0),'released':rel[1:]}
        for lab,ap in(('paper',AP[t]),('COSMOS',AC[t]),('DES',AD[t])):
            V[lab]=(merge([l[1] for l in L],[l[2]-A*sum(terms(l[1],l[0],t,sc,ap,n)) for l in L],[l[3] for l in L])[1],e0)
        # paired noise draws: how the change depends on the noise realisation
        dr={k:[] for k in V};
        for _ in range(200):
            x=rng.normal(size=len(zz))
            for k in V: dr[k].append(sp(zz,V[k][0]+x*e0,V[k][1],t)[0])
        m={k:sp(zz,*V[k],t) for k in V};dr={k:np.array(x) for k,x in dr.items()}
        for k in V: nzs[f'{tag}|{t}|{k}']=m[k][1];out[f'{tag}|{t}|{k}']=(m[k][0],dr[k].mean(),dr[k].std(),(dr[k]-dr['released']).mean(),(dr[k]-dr['released']).std())
        pub=(f"paper none->released {float(E[f'{t}/npz_bs_bp_mag_mean'])-float(E[f'{t}/npz_bs_bp_mean']):+.4f}" if tag=='0.3_3' else '')
        print(tag,t,f"none->released {m['released'][0]-m['none'][0]:+.4f}",pub,'| sigma',round(dr['released'].std(),4),'| vs released:',*[f"{k} {m[k][0]-m['released'][0]:+.4f} (draws {(dr[k]-dr['released']).mean():+.4f}+-{(dr[k]-dr['released']).std():.4f})" for k in('paper','COSMOS','DES')])
json.dump(out,open('spline.json','w'));np.savez('nz.npz',z=zf,**nzs)
# S8 response
ell=np.geomspace(300,1800,12);ng=np.array([3.77,5.07,4.0,2.12])*(180*60/np.pi)**2;fs=416/41253;dl=np.gradient(ell)
def cls(nz): 
    T=[ccl.WeakLensingTracer(C,dndz=(zf[1:],x[1:])) for x in nz];return np.array([[ccl.angular_cl(C,a,b,ell) for b in T] for a in T])
iu=[(i,j) for i in range(4) for j in range(i,4)]
def dS8(a,b):
    c0,c1=cls(a),cls(b);N=c0+np.diag(.26**2/ng)[:,:,None];num=den=0
    for l in range(len(ell)):
        cov=np.array([[N[i,m,l]*N[j,n,l]+N[i,n,l]*N[j,m,l] for m,n in iu] for i,j in iu])/((2*ell[l]+1)*dl[l]*fs)
        x=np.array([c0[i,j,l] for i,j in iu]);y=np.array([c1[i,j,l]-c0[i,j,l] for i,j in iu]);w=np.linalg.solve(cov,x);num+=w@y;den+=w@x
    return -num/den/2*.77   # data fixed, model amplitude up -> S8 down; C ~ S8^2
base=[nzs[f'0.3_3|{t}|released'] for t in TR]
for k in('none','paper','COSMOS','DES'): print('dS8 (shear only, fixed data)',k,f"{dS8(base,[nzs[f'0.3_3|{t}|{k}'] for t in TR]):+.4f}")
