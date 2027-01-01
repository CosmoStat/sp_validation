import glob,os
from astropy.io import fits
for f in sorted(glob.glob('fits/*stk.i.unconv.fits')):
    h=fits.open(f)[1].header;s=f.split('skycell.')[1][:8];k=[(a,str(v)) for a,v in h.items() if a.startswith('INP_')];names=[v for _,v in k if 'wrp' in v or '.fits' in v]
    have=[x.split()[7].split('/')[-1] for x in open(f'lst/{s}.txt').read().splitlines()[1:]]
    print(s,'EXPTIME',h['EXPTIME'],'NINPUTS',h.get('NINPUTS'),'cards',len(k),k[:3],'listed publicly',len(have),'bad',[x.split()[9] for x in open(f'lst/{s}.txt').read().splitlines()[1:]].count('0'))
    sc=[float(v) for a,v in h.items() if a.startswith('WGT_')];print('   weights',[round(x,2) for x in sc][:30], [a for a in h if a.startswith(('SCL','WGT','EXP_','NINP'))][:4])
