#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/bin:/opt/homebrew/bin:$PATH
# Reverse deployment order relative to the short trial. Same 160 scheduled arrivals.
for block in d22long d4long; do
    if [[ "$block" == d22long ]]; then devices=0,1:2,3; else devices=0,1,2,3; fi
    caffeinate -i python3 -u run_mac.py "$block" data/e.jsonl --rep 4 --devices "$devices" \
        --clients 2 --rate 2.25 --seed 4531 --port 19227 >"$block.out" 2>&1
done
