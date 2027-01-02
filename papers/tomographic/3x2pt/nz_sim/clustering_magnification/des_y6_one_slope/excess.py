from correlation import *
# the excess the paper points at: galaxies references at z>0.8 in bins 1 and 2, before and after reference magnification
N=samples(100);m=N.mean(1,keepdims=True)
for name,sel in(('galaxy refs z 0.8-1.1',(GAL)&(ZD>.8)),('galaxy refs z 1.0-1.1',GAL&(ZD>1)),('quasars z 0.8-2.2',~GAL)):
  for lab,ar,mu in(('none',0*ZD,0.),('measured',T,1.)):
    o=[]
    for b in range(4):
        n=m[b,0];B=1.;y=Y[b]-B*(n@A.T+mu*ar*(n@R.T))-mu*AU[b]*(n@U.T);w=E[b][sel]**-2;o.append((y[sel]@w/w.sum(),w.sum()**-.5))
    rho=.4 if 'galaxy' in name else .6;d=np.array(o[:2]);av=d[:,0].mean();er=np.sqrt(d[0,1]**2+d[1,1]**2+2*rho*d[0,1]*d[1,1])/2
    print(f'{name:24s}{lab:9s}',' '.join(f'{a:+.2f}+-{s:.2f}' for a,s in o),f'| bins 1+2 {av:+.2f}+-{er:.2f} = {av/er:.1f} sigma')
for b in(0,1): print('slope of ALL references needed to remove the z>1 excess in bin',b+1,round(float(((Y[b]-m[b,0]@A.T)[GAL&(ZD>1)]).mean()/(m[b,0]@R.T)[GAL&(ZD>1)].mean()),2))
