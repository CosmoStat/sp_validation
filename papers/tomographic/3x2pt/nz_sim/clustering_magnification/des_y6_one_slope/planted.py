from modes import *
# samples play the photometric prior; data made from their mean n(z), noise-free, with known slopes. bias = posterior mean z - same analysis told the true slopes
N,_=compress(7);mc=N.mean(1,keepdims=True);res={}
def post(l):
    w=np.exp(l-l.max());w/=w.sum();mu=(zm*w).sum(1);return mu,np.sqrt((zm**2*w).sum(1)-mu**2),1/(w**2).sum()
def run(tag,ar,keys=('single','two'),e=1.,**c):
    y=mock(ar,mc);VV=c.pop('V',V)/e**2;base=post(fit(N,y=y,V=VV,ar=ar,**c)['l'])
    for k in keys:
        kw=dict(mu=0.) if k=='none' else S[k];f=fit(N,y=y,V=VV,**kw,**c);p=post(f['l']);g=fit(mc,y=y,V=VV,**kw,**c)
        print(f'{tag:34s}{k:7s} bias {(p[0]-base[0]).round(4)} /posterior sd {((p[0]-base[0])/base[1]).round(2)} | width ratio {(p[1]/base[1]).round(2)} slopes {g["al"][0].round(2)} N_eff {p[2]:.0f},{base[2]:.0f}',flush=True)
        res[tag+'|'+k]=dict(bias=(p[0]-base[0]).tolist(),sig=((p[0]-base[0])/base[1]).tolist(),sl=g['al'][0].tolist(),neff=[float(p[2]),float(base[2])])
for q in(0,-.3,-.75): run(f'quasars {q}',tracer_alpha(qso=q),('single','two','none'))
run('ELG 0.6',tracer_alpha(elg=.6));run('galaxies only',T,('single','none'),use=GAL);run('independent bins',T,V=eqcov(0,0));run('correlation .6/.8',T,V=eqcov(.6,.8));run('sys 0.2',T,ss=.2);run('separate sys',T,split=True)
run('errors/2',T,('single','two','none'),e=2.);run('all slopes 1 (null test)',np.ones(35),('single',))
json.dump(res,open('planted.json','w'),indent=1)
