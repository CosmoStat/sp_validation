#!/bin/bash
f=fits/$(basename "$1"); [ -s "$f" ] && exit 0
curl -s -f --retry 3 --speed-limit 5000 --speed-time 20 --max-time 400 -o "$f.part" "$1" && mv "$f.part" "$f" || echo "FAIL $1"
