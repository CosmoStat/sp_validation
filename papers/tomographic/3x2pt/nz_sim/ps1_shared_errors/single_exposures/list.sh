#!/bin/bash
cd "$(dirname "$0")"; mkdir -p lst
CA=../run7/certs/certifi/cacert.pem
while read s ra dec; do
 curl -s --speed-limit 100 --speed-time 40 --max-time 120 --cacert $CA "https://ps1images.stsci.edu/cgi-bin/ps1filenames.py?ra=$ra&dec=$dec&type=warp&filters=i" > lst/$s.txt
 echo "$s n=$(grep -c warp lst/$s.txt) $(sed -n 2p lst/$s.txt | cut -d' ' -f1,2) nights $(awk 'NR>1{print int($6)}' lst/$s.txt | sort -u | wc -l)"
done < ../run21/cells.txt
f=$(awk 'NR==2{print $8}' lst/1923.051.txt); echo $f
curl -sI --max-time 30 "https://stpubdata.s3.amazonaws.com/panstarrs/ps1/public$f" | grep -iE 'HTTP|length'
curl -sI --max-time 30 --cacert $CA "https://ps1images.stsci.edu$f" | grep -iE 'HTTP|length|location'
