"""Flux slope of i < 24.5 galaxies in the HSC bins from COSMOS2020 (i-selected, AUTO)."""
import pandas as pd,numpy as np,json
d=pd.read_csv('cosmos_i.csv');d=d[(d.lp_type==0)&(d.hsc_i_flux_auto>0)];i=23.9-2.5*np.log10(d.hsc_i_flux_auto.values)
out={}
for zc in('lp_zbest','ez_z_phot'):
    z=d[zc].values
    for t,(a,b) in enumerate([(.3,.6),(.6,.9),(.9,1.2),(1.2,1.5)],1):
        m=i[(z>a)&(z<=b)];N=lambda x:(m<x).sum();r=[]
        for lim in(24.0,24.25,24.5): r.append((np.log10(N(lim+.1))-np.log10(N(lim-.1)))/.2)
        # what a 4th-order polynomial through a cumulative count that stops at the limit gives
        x=np.arange(20,24.51,.1);Nc=np.array([N(v) for v in x]);p=np.polyfit(x-22,Nc,4);s4=np.polyval(np.polyder(p),2.5)/np.polyval(p,2.5)/np.log(10)
        x2=np.arange(20,26.01,.1);mm=m[m<24.5];Nc=np.array([(mm<v).sum() for v in x2]);p=np.polyfit(x2-22,Nc,4);s5=np.polyval(np.polyder(p),2.5)/np.polyval(p,2.5)/np.log(10)
        err=1/np.sqrt(((m>24.4)&(m<24.6)).sum());out[f'{zc}{t}']=r[2]
        print(zc,t,N(24.5),'s at 24.0,24.25,24.5:',np.round(r,3),f'+-{err*r[2]:.3f} alpha {2.5*r[2]-1:+.2f} | poly4 to limit {s4:.3f}; poly4 run past the cut {s5:.3f}')
json.dump(out,open('slope.json','w'))
