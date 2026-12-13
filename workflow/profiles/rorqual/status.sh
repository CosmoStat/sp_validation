#!/bin/bash
# Snakemake cluster-generic status: running, success or failed for a job id.
state=$(sacct -j "$1" -X -n -o State 2>/dev/null | head -1 | awk '{print $1}')
case "$state" in
  COMPLETED) echo success ;;
  FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE) echo failed ;;
  *) echo running ;;
esac
