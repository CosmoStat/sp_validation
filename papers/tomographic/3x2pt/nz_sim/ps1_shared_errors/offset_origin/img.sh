#!/bin/bash
# img.sh SKYCELL: first 25 MB of the i stack, padded to full length so that its early rows can be read
s=$1; f=fits/$s.fits; [ -s $f ] && exit 0
u=https://stpubdata.s3.amazonaws.com/panstarrs/ps1/public/rings.v3.skycell/${s%.*}/${s#*.}/rings.v3.skycell.$s.stk.i.unconv.fits
curl -s -f --retry 3 --retry-all-errors --speed-limit 5000 --speed-time 20 --max-time 200 -D fits/$s.hdr -r 0-24999999 -o $f.part "$u" || { echo "FAIL $s"; exit 0; }
n=$(tr -d '\r' < fits/$s.hdr | awk -F/ 'tolower($0)~/^content-range/{print $2}')
python3 -c "import os,sys;os.truncate(sys.argv[1],int(sys.argv[2]))" $f.part $n && mv $f.part $f
