#!/bin/bash
cd "$(dirname "$0")"; mkdir -p cat
while read s ra dec; do for T in forced_mean stack; do
 [ $T = stack ] && C='[raMean,decMean,iPSFFlux,iApFlux,iinfoFlag,primaryDetection]' || C='[raMean,decMean,inTotal,inIncPSFFlux,iFPSFFlux,iFPSFFluxErr,iFKronFlux,iFApFlux,iFmeanflxR5,iFmeanflxR6,iFlags]'
 curl -s -G --speed-limit 50 --speed-time 200 --max-time 280 --cacert ../run7/certs/certifi/cacert.pem "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/$T.csv" --data "ra=$ra&dec=$dec&radius=0.29&pagesize=50000&nDetections.gt=5" --data-urlencode "columns=$C" -o cat/$s.$T.csv
 echo $s $T $(wc -l < cat/$s.$T.csv) $(head -c 150 cat/$s.$T.csv)
done; done < <(grep -E '^(1923.051|1933.004|1927.069|2479.051) ' ../run21/cells.txt)
