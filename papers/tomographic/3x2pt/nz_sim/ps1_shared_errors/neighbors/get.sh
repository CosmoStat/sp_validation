#!/bin/bash
# get.sh: i and z stacks, weights and masks of the skycells in cells.txt; y as well for the first one
cd "$(dirname "$0")"; B=https://stpubdata.s3.amazonaws.com/panstarrs/ps1/public/rings.v3.skycell
n=0; while read s; do mkdir -p fits/$s; bs="i z"; [ $n = 0 ] && bs="i z y"; n=1; for b in $bs; do for e in "" .wt .mask; do
echo "$s rings.v3.skycell.$s.stk.$b.unconv$e.fits"; done; done; done < cells.txt | xargs -P 5 -L 1 bash -c '
f=fits/$0/$1; [ -s $f ] && exit 0
curl -s -f --retry 5 --retry-all-errors --speed-limit 5000 --speed-time 20 --max-time 900 -o $f.part '$B'/${0%.*}/${0#*.}/$1 && mv $f.part $f || echo FAIL $1'
du -sh fits; ls fits/* | grep -c fits$
