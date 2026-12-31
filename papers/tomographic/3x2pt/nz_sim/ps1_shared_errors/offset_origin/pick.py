import json,os,random
from astropy.coordinates import SkyCoord
P='manifest_15k.json'  # list of skycells with ra_cen, dec_cen
S=json.load(open(P))['skycells'];b=SkyCoord([s['ra_cen'] for s in S],[s['dec_cen'] for s in S],unit='deg').galactic.b.deg
random.seed(22)
bins={}
for s,bb in zip(S,b):
    if abs(bb)>15: bins.setdefault(int(s['ra_cen']//6),[]).append(s)
with open('cells.txt','w') as f:
    for k in sorted(bins): s=random.choice(bins[k]);print(s['skycell'],s['ra_cen'],s['dec_cen'],file=f)
