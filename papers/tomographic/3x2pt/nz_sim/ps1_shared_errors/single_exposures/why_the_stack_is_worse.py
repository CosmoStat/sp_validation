import glob,numpy as np,pandas as pd
from scipy.stats import spearmanr
mad=lambda a:1.4826*np.nanmedian(abs(a-np.nanmedian(a)))
for f in sorted(glob.glob('out/*.parquet')):
    sc=f[4:-8];o=pd.read_parquet(f);t=pd.read_parquet(f'res_{sc}.parquet');st=o[o.im=='stack'];wa=o[(o.im!='stack')&o.hasmask];u=wa.drop_duplicates('im').set_index('im')
    print('\n',sc,'stack exptime',st.expt.iloc[0],'warps used',u.expt.sum(),'n',len(u))
    # 1. which exposures cover each star, and the local mean of their squared PSF size
    for k in('star','blank'):
        C=(wa[wa.kind==k].pivot(index='i',columns='im',values='miss_star'));n=(st.kind==k).sum();print('  ',k,'mean fraction of exposures: measured %.2f, kept at miss<.1 %.2f, <.3 %.2f'%(C.notna().sum().sum()/n/len(u),(C<.1).sum().sum()/n/len(u),(C<.3).sum().sum()/n/len(u)))
    C=(wa[wa.kind=='star'].pivot(index='i',columns='im',values='miss_star')<.3).reindex(t.index).fillna(False).astype(float)
    B=wa[wa.kind=='blank'].groupby('im');w=u.expt*0
    for im,b in B: w[im]=1/mad(b.w8)**2
    w=w/w.sum();F2=(C*w*u.fwhm**2).sum(axis=1)/(C*w).sum(axis=1)
    cell=(t.x//2088).astype(int)+3*(t.y//2089).astype(int);d=t['d_stack 3x3'];m=d.notna()&(abs(d-d.median())<5*mad(d))
    a=(d-d.groupby(cell).transform('median'))[m];p=(F2-F2.groupby(cell).transform('median'))[m];s=np.polyfit(p,a,1)
    print('   stack error against the mean PSF of the exposures that cover the star: rho %.2f (p %.1e), scatter %.4f -> %.4f after removing it'%(*spearmanr(p,a),mad(a),mad(a-np.polyval(s,p))))
    dw=(t['d_warps 3x3']-t['d_warps 3x3'].groupby(cell).transform('median'))[m];q=dw.notna();print('   same for the combined exposures: rho %.2f'%spearmanr(p[q],dw[q])[0])
    # 2. Gaia color as a truth free of PS1
    g=pd.read_csv(f'../run21/gaia/{sc}.csv').loc[t.index];c=g.bp_rp.values;G=g.phot_g_mean_mag.values;ok=(c>.7)&(c<2.2)&(G<18)&(g.ruwe.values<1.3)&t['d_warps 3x3'].notna().values&t['d_stack 3x3'].notna().values
    r={}
    for v in('stack 3x3','warps 1x1','warps 3x3',None):
        y=(0 if v is None else t['d_'+v].values)+np.log(t.w12.values)+.4*np.log(10)*G;k=ok.copy()
        for _ in range(4): P=np.polyfit(c[k],y[k],4);e=y-np.polyval(P,c);k=ok&(abs(e-np.median(e[k]))<3.5*mad(e[k]))
        r[v or '3 arcsec']=round(mad(e[ok]),4)
    print('   scatter around the Gaia color sequence',r,ok.sum())
