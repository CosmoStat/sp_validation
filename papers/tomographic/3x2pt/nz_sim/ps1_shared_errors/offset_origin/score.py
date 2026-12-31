import glob,sys,numpy as np,pandas as pd
d=pd.concat([pd.read_csv(f,dtype={'s':str}) for f in glob.glob('out/*.csv')],ignore_index=True)
old=set(l.split()[0] for l in open('../run21/cells.txt'))
new=d[~d.s.isin(old)&~d.s.str.startswith("2643")&(d.n>=15)].reset_index(drop=True)
P=250
m=new[['dx','dy']].values;print('new cells',len(new),'median stars',new.n.median(),'mean stat err mas',(new[['ex','ey']].mean()*P).round(0).tolist())
o=[]
for l in old:
    try: q=pd.read_parquet(f'../run21/out/{l}_i.parquet');o.append((q.dx.median(),q.dy.median()))
    except Exception as e: print(e)
c=np.mean(o,0)
M={'none':0*m,'M0 constant':0*m+c,'half pixel only':0*m+.5,'M1 half+PM':.5+new[['pmx','pmy']].values,'M2 half+2MASS cell':.5+new[['tx','ty']].values,'M2 half+2MASS near':.5+new[['nx','ny']].values,'PM only':new[['pmx','pmy']].values,'2MASS only':new[['tx','ty']].values}
for k,v in M.items():
    r=(m-v)*P;print(f'{k:20s} mean x {r[:,0].mean():+5.0f} y {r[:,1].mean():+5.0f}  rms/axis {np.sqrt((r**2).mean()):4.0f}  median length {np.median(np.hypot(*r.T)):4.0f}  90% {np.percentile(np.hypot(*r.T),90):4.0f} mas')
rng=np.random.default_rng(1)
def fit(d,a,b):
    n=len(d);y=np.r_[d.dx,d.dy];A=np.c_[np.r_[np.ones(n),np.zeros(n)],np.r_[np.zeros(n),np.ones(n)],np.r_[d[a],d[b]]]
    return np.linalg.lstsq(A,y,rcond=None)[0]
for a,b in (('pmx','pmy'),('tx','ty'),('nx','ny')):
    f=fit(new,a,b);B=np.std([fit(new.iloc[rng.integers(0,len(new),len(new))],a,b) for _ in range(500)],0)
    print(a,'free fit const x %.2f+-%.2f y %.2f+-%.2f slope %.2f+-%.2f'%(f[0],B[0],f[1],B[1],f[2],B[2]),' corr x %.2f y %.2f'%(np.corrcoef(new.dx,new[a])[0,1],np.corrcoef(new.dy,new[b])[0,1]))
if len(sys.argv)>1: print(new[['s','ra','dec','n','dx','dy','ex','ey','pmx','pmy','tx','ty','nx','ny']].round(2).to_string())
