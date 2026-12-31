"""Match Legacy DR9 to deep HSC + CLAUDS galaxies and DESI redshifts in ELAIS-N1."""
import json,numpy as np,pandas as pd,glob,os
from scipy.spatial import cKDTree
CFG=json.load(open(os.environ['MZLS_SCALING_CONFIG']))
l=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(CFG['legacy']))]).drop_duplicates(['ra','dec']).reset_index(drop=True)
print('legacy',len(l),l.release.value_counts().to_dict(),l.brick_primary.value_counts().to_dict(),l.type.value_counts().to_dict())
bp=l.brick_primary.astype(str).str.lower().isin(['t','true','1']);l=l[bp].reset_index(drop=True)
d=pd.read_parquet(CFG['deep']);d=d[(d.type==0)].reset_index(drop=True)
u=lambda a,b:np.c_[np.cos(np.radians(b))*np.cos(np.radians(a)),np.cos(np.radians(b))*np.sin(np.radians(a)),np.sin(np.radians(b))]
A=u(d.ra.values,d.dec.values);B=u(l.ra.values,l.dec.values)
T=cKDTree(B);s,j=T.query(A);sep=np.degrees(s)*3600
# one-to-one: nearest both ways
sb,jb=cKDTree(A).query(B);ok=(sep<.8)&(jb[j]==np.arange(len(d)))
# HSC neighbours within 3 arcsec that Legacy could not separate
nb=np.array([len(x)-1 for x in cKDTree(A).query_ball_point(A,np.radians(3/3600.),workers=2)])
d['nnb']=nb;d['sep']=sep
m=pd.concat([d[ok].reset_index(drop=True),l.iloc[j[ok]].drop(columns=['ra','dec','type']).assign(ltype=l.type.values[j[ok]]).reset_index(drop=True)],axis=1)
for b in ['g','r','z','w1','w2']:
    t=m['mw_transmission_'+b]   # nanomaggy to uJy: 3.631
    m['L_'+b]=m['flux_'+b]/t*3.631;m['Le_'+b]=1/np.sqrt(m['flux_ivar_'+b].clip(1e-9))/t*3.631
S=pd.concat([pd.read_csv(f) for f in glob.glob(CFG['desi'])]).drop_duplicates()
S=S[(S.zwarn==0)&(S.spectype=='GALAXY')&S.zcat_primary.astype(str).str.lower().isin(['t','true'])]
S[["mean_fiber_ra","mean_fiber_dec","z"]]=S[["mean_fiber_ra","mean_fiber_dec","z"]].astype(float);print("desi",len(S),S.survey.value_counts().to_dict())
q,k=cKDTree(u(S.mean_fiber_ra.values,S.mean_fiber_dec.values)).query(u(m.ra.values,m.dec.values));g=np.degrees(q)*3600<1.
m['zs']=np.where(g,S.z.values[k],np.nan)
m.to_parquet('m.parquet');print('hsc gal',len(d),'matched',len(m),'spec',g.sum())
r=pd.cut(m.r,[17,20,21,22,22.5,23,23.5,24,25]);print(pd.DataFrame(dict(n=m.groupby(r,observed=True).size(),frac=m.groupby(r,observed=True).size()/d.groupby(pd.cut(d.r,[17,20,21,22,22.5,23,23.5,24,25]),observed=True).size(),sn_z=(m.L_z/m.Le_z).groupby(r,observed=True).median(),sn_r=(m.L_r/m.Le_r).groupby(r,observed=True).median(),spec=m.zs.notna().groupby(r,observed=True).sum())).round(2))
print(m[['psfdepth_z','psfsize_z','nobs_z','fracflux_z','nnb']].describe().T.to_string())
