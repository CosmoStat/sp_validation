"""legacy.py: Legacy DR9 rows with the shape columns the seed catalogue needs, around each skycell."""
import json,os,urllib.request,urllib.parse
m=json.load(open(os.path.expanduser('~/nibi_mirror/project/6001537/cmurray/panstarrs_forced_phot/products/manifest_15k.json')))
c={s['skycell']:s for s in m['skycells']}
C="ra,dec,type,brickid,objid,brick_primary,maskbits,flux_g,flux_r,flux_z,flux_ivar_r,flux_ivar_z,mw_transmission_r,mw_transmission_z,fracflux_z,shape_r,shape_e1,shape_e2,sersic,gaia_phot_g_mean_mag"
for s in open('cells.txt').read().split():
    f=f'legacy_{s}.csv'
    if os.path.exists(f): continue
    r,d=c[s]['ra_cen'],c[s]['dec_cen']; w=.46
    q=f"SELECT {C} FROM ls_dr9.tractor WHERE ra BETWEEN {r-w:.4f} AND {r+w:.4f} AND dec BETWEEN {d-.27:.4f} AND {d+.27:.4f} AND flux_r>0.3981 AND brick_primary=1"
    for k in range(4):
        try:
            t=urllib.request.urlopen('https://datalab.noirlab.edu/tap/sync?'+urllib.parse.urlencode(dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q)),timeout=280).read().decode()
            if t.startswith('ra,'): open(f,'w').write(t); print(s,t.count('\n')); break
            print(t[300:700])
        except Exception as x: print(repr(x))
