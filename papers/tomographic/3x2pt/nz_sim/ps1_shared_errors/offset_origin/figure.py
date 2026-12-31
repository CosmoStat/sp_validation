import glob,numpy as np,pandas as pd,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
B,O,G='#257de0','#f47230','#00b894';INK='#0b0b0b';MUT='#52514e'
plt.rcParams.update({'font.size':11,'axes.edgecolor':'#c3c2b7','axes.labelcolor':INK,'xtick.color':MUT,'ytick.color':MUT,'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':12,'axes.titlelocation':'left'})
d=pd.concat([pd.read_csv(f,dtype={'s':str}) for f in glob.glob('out/*.csv')],ignore_index=True)
old=[l.split()[0] for l in open('../run21/cells.txt')];d=d[~d.s.isin(old)&~d.s.str.startswith('2643')]
c=np.mean([pd.read_parquet(f'../run21/out/{s}_i.parquet')[['dx','dy']].median().values for s in old],0);P=.25
f,a=plt.subplots(1,3,figsize=(16,5.2),constrained_layout=True)
x=a[0];l=np.array([-.25,.35]);x.plot(l,l,color=MUT,lw=1);x.text(-.12,-.105,'measured = predicted',color=MUT,rotation=45,ha='center',va='bottom',fontsize=10)
for k,n,q,m,lab in ((d.dx,d.nx,B,'o','west (x)'),(d.dy,d.ny,O,'s','north (y)')):
    x.scatter((.5+n)*P,k*P,s=42,color=q,marker=m,edgecolor='w',lw=1,label=lab,zorder=3)
x.set(xlim=l,ylim=l,aspect='equal',xlabel='predicted: half a pixel + local 2MASS error [arcsec]',ylabel='measured: star on image − Gaia [arcsec]',title='60 new skycells against a prediction fixed beforehand');x.legend(frameon=False,loc='upper left')
x=a[1];p=pd.read_csv('pole_out.csv');p=p[p.k=='raw']
x.axhline(0,color='#c3c2b7',lw=1);x.axvline(0,color='#c3c2b7',lw=1)
x.scatter(p.W*P,p.N*P,s=60,color=O,marker='s',edgecolor='w',lw=1,label='as west, north on the sky',zorder=3)
x.scatter(p.x*P,p.y*P,s=60,color=B,marker='o',edgecolor='w',lw=1,label='as x, y on the pixel grid',zorder=4)
x.plot(.125,.125,'+',color=INK,ms=15,mew=2,zorder=5);x.annotate('half a pixel',(.125,.125),(.3,-.09),color=INK,arrowprops=dict(arrowstyle='-',color=MUT,lw=.8))
x.set(xlim=(-.75,.75),ylim=(-.75,.75),aspect='equal',xlabel='offset, first component [arcsec]',ylabel='offset, second component [arcsec]',title='9 skycells around the pole, where north turns');x.legend(frameon=False,loc='upper left')
x=a[2];xs=np.arange(1,61)/60*100
for v,q,lab,_ in ((0,O,'no correction',0),(c,B,'one constant shift',0),(.5+d[['nx','ny']].values,G,'half pixel + 2MASS',0)):
    r=.94*100*np.sort((((d[['dx','dy']].values-v)*P)**2).sum(1));x.step(np.r_[0,r],np.r_[0,xs],where='post',color=q,lw=2);x.plot([],[],color=q,lw=2,label=lab)
x.set(xlabel='starlight lost by measuring off center [%] (estimated)',ylabel='skycells losing less than this [%]',xlim=(0,11.5),ylim=(0,110),title='What each correction leaves');x.legend(frameon=False,loc='lower right')
f.savefig('ps1-offset-origin.png',dpi=130,facecolor='w')
