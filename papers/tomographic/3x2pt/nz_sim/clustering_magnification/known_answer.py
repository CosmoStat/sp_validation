from full import *; from mock import cross
sh={1:lambda z:np.exp(-.5*((z-.46)/.13)**2),2:lambda z:np.exp(-.5*((z-.77)/.16)**2),3:lambda z:np.exp(-.5*((z-1.08)/.2)**2),4:lambda z:np.exp(-.5*((z-1.36)/.22)**2)}
sc=(.3,3);tot={}
print('area error in points of share, by tracer, inside the kept range: uncorrected, released, full')
for t in TR:
    n=sh[t](ZF);n/=n.sum()*.05;S={k:[] for k in 'zmrfe'}
    for tr in TR[t]:
        z,m,true=cross(t,tr,sc,sh[t],AP[t]);r=np.linalg.solve(matrix(z,tr,t,sc),m);u,g=terms(z,tr,t,sc,AP[t],n);f=m-u-g
        k=(z>=B[t][0])&(z<=B[t][1]);p=lambda v:100*np.sum((v-true)[k])*.05
        print(t,f'{tr:10s} {p(m):+.2f} {p(r):+.2f} {p(f):+.2f}')
