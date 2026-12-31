#!/bin/bash
cd "$(dirname "$0")"
while read s ra dec; do for k in 1 2 3 4; do [ -s gaia/$s.csv ] && break
curl -s --max-time 120 https://gea.esac.esa.int/tap-server/tap/sync --data-urlencode REQUEST=doQuery --data-urlencode LANG=ADQL --data-urlencode FORMAT=csv --data-urlencode "QUERY=SELECT ra,dec,pmra,pmdec,parallax,phot_g_mean_mag,bp_rp,ruwe,phot_bp_rp_excess_factor FROM gaiadr3.gaia_source WHERE ra BETWEEN $ra-0.3/COS(RADIANS($dec)) AND $ra+0.3/COS(RADIANS($dec)) AND dec BETWEEN $dec-0.3 AND $dec+0.3 AND phot_g_mean_mag<21.5" -o gaia/$s.tmp
head -1 gaia/$s.tmp | grep -q '^ra,dec' && mv gaia/$s.tmp gaia/$s.csv || { head -c 200 gaia/$s.tmp; sleep 5; }; done; done < cells.txt
wc -l gaia/*.csv
