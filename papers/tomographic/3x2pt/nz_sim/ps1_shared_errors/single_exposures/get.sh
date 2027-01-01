#!/bin/bash
cd "$(dirname "$0")"; mkdir -p fits
B=https://stpubdata.s3.amazonaws.com/panstarrs/ps1/public
for s in "$@"; do
 awk 'NR>1 && $10==0{print $8}' lst/$s.txt | while read f; do echo "$B$f"; echo "$B${f%.fits}.mask.fits"; done
 p=${s%.*}; q=${s#*.}; for e in "" .mask; do echo "$B/rings.v3.skycell/$p/$q/rings.v3.skycell.$s.stk.i.unconv$e.fits"; done
done | xargs -P 6 -n 1 ./one.sh
