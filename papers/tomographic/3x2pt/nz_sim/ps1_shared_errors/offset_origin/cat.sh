#!/bin/bash
# cat.sh SKYCELL RA DEC: Gaia DR3 and 2MASS stars
s=$1;ra=$2;dec=$3
for k in 1 2 3 4; do [ -s gaia/$s.csv ] && break
curl -s --max-time 120 https://gea.esac.esa.int/tap-server/tap/sync --data-urlencode REQUEST=doQuery --data-urlencode LANG=ADQL --data-urlencode FORMAT=csv --data-urlencode "QUERY=SELECT ra,dec,pmra,pmdec,phot_g_mean_mag,bp_rp,ruwe FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE($ra,$dec,0.31)) AND phot_g_mean_mag<20" -o gaia/$s.tmp
head -1 gaia/$s.tmp | grep -q '^ra,dec' && mv gaia/$s.tmp gaia/$s.csv || sleep 5; done
for k in 1 2 3 4; do [ -s tmass/$s.csv ] && break
curl -s --max-time 120 --cacert ca.pem https://irsa.ipac.caltech.edu/TAP/sync --data-urlencode FORMAT=csv --data-urlencode "QUERY=SELECT ra,dec,j_m,jdate FROM fp_psc WHERE CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',$ra,$dec,0.31))=1" -o tmass/$s.tmp
head -1 tmass/$s.tmp | grep -q '^ra,dec' && mv tmass/$s.tmp tmass/$s.csv || sleep 5; done
[ -s gaia/$s.csv ] && [ -s tmass/$s.csv ] || echo "FAIL cat $s"
