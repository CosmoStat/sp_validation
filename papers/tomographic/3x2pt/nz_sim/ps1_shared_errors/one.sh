#!/bin/bash
# one.sh URL: fetch into fits/
f=fits/$(basename "$1"); [ -s "$f" ] && exit 0
curl -s --retry 3 -f -o "$f.part" "$1" && mv "$f.part" "$f" || echo "FAIL $1"
