#!/bin/bash
# Short post hoc capacity comparison. Concurrency, weights and GPU footprint differ by configuration.
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/bin:/opt/homebrew/bin:$PATH
for key in E4 E1 E3; do
    case "$key" in
        E1) devices=0,1:2,3; model=Clef-2-Q8_0.gguf ;;
        E4|E3) devices=0:1:2:3; model="$key.gguf" ;;
    esac
    python3 - "$key" <<'PY'
import sys,plistlib,subprocess
g={}
for item in plistlib.loads(subprocess.check_output('ioreg -a -r -c IOAccelerator -d 1'.split())):
    g.setdefault(item['IORegistryEntryID'],item['PerformanceStatistics']['vramFreeBytes']/2**20)
print('Preflight free MiB',list(g.values()),flush=True)
assert len(g)==4 and min(g.values())>({'E1':21500,'E3':30000,'E4':21500}[sys.argv[1]])
PY
    caffeinate -i python3 -u run_mac.py "high$key" data/e.jsonl --devices "$devices" --weights "$model" \
        --port 19240 --clients 4 --rep 2 --rate 6.5 >"high$key.out" 2>&1
    tail -2 "high$key.out"
    sleep 2
done
