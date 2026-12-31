#!/bin/bash
# get.sh: stacks + masks (i,z) and Gaia stars for every skycell in cells.json except the one already on disk
cd "$(dirname "$0")"; mkdir -p fits gaia
B=https://stpubdata.s3.amazonaws.com/panstarrs/ps1/public/rings.v3.skycell
python3 -c "
import json
for s in json.load(open('cells.json')): print(s['skycell'],s['ra_cen'],s['dec_cen'])" > cells.txt
while read s ra dec; do
 [ -s gaia/$s.csv ] || curl -s --max-time 120 https://gea.esac.esa.int/tap-server/tap/sync --data-urlencode REQUEST=doQuery --data-urlencode LANG=ADQL --data-urlencode FORMAT=csv --data-urlencode "QUERY=SELECT ra,dec,pmra,pmdec,parallax,phot_g_mean_mag,bp_rp,ruwe,phot_bp_rp_excess_factor FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE($ra,$dec,0.36))" -o gaia/$s.csv
done < cells.txt
while read s ra dec; do [ $s = 2192.005 ] && continue; for b in i z; do for e in "" .mask .num; do
 echo "$B/${s%.*}/${s#*.}/rings.v3.skycell.$s.stk.$b.unconv$e.fits"; done; done; done < cells.txt | \
 xargs -P 4 -n 1 ./one.sh
echo done; ls fits | wc -l; du -sh fits; wc -l gaia/*.csv | tail -1
