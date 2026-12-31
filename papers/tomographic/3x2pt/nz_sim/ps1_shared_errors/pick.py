import json,os,random
P=os.path.expanduser('~/nibi_mirror/project/6001537/cmurray/panstarrs_forced_phot/products/manifest_15k.json')
Q=os.path.expanduser('~/nibi_mirror/project/6000225/cmurray/ps1_gaap_priority_1k/products/priority_1k_manifest.json')
m=json.load(open(P));ids=set(json.load(open(Q))['task_ids'])
c={s['skycell']:s for s in m['skycells']}
pool=[s for t in m['tasks'] if t['task'] in ids for s in t['skycells']]
random.seed(21);pk=random.sample(sorted(pool),12)
out=[c[s] for s in pk]+[dict(skycell='2192.005',projcell=2192,ra_cen=185.0,dec_cen=40.0)]
json.dump(out,open('cells.json','w'),indent=0)
for s in out:print(s)
