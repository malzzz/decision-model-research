#!/bin/bash
# Run each block separately from a dedicated directory. Inspect pilot output before advancing.
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/bin:/opt/homebrew/bin:$PATH
block() {
  local name="$1"
  caffeinate -i python3 -u run_mac.py "$@" > "$name.out" 2>&1 || { tail -10 "$name.out"; exit 1; }
  tail -2 "$name.out"
}
case "$1" in
    baseline) block baseline data/pilot.jsonl --engine stock --no-trace --ordered --allow-reject ;;
    trace) block trace data/pilot.jsonl --ordered --allow-reject ;;
    c) block c data/c.jsonl --port 19180 --no-telemetry ;;
    profile) block profile1 data/pilot.jsonl --ordered --limit 5 --profile --port 19182 ;;
    historical) block historical data/historical.jsonl --rep 2 --port 19183 ;;
    stairs) block stairs data/stairs.jsonl --ub 4352 --profile --ordered --port 19184 ;;
    count) block count data/count.jsonl --ub 4352 --rep 3 --port 19185 ;;
    fixed) block fixed data/fixed.jsonl --ub 4352 --port 19186 ;;
    b512|b1024|b2048|b4096|b8192|b16384)
        n=${1#b}; block "$1" data/b.jsonl --select "^b-$n-" --ub "$n" --port 19187 ;;
    bridge) block bridge data/bridge.jsonl --engine lab/build --env CLEF_BOUNDED=1 --ordered --ub 4352 --port 19220 ;;
    prefetch_off) block prefetch_off data/d.jsonl --rep 2 --devices 0,1,2,3 --env TOSH_PLE_PREFETCH=0 --port 19221 ;;
    flash8|flash16)
        if [ "$1" = flash8 ]; then n=8192; else n=16384; fi
        block "$1" data/b.jsonl --engine lab/build --env CLEF_BOUNDED=1 --env TOSH_FA_AMD_PREFILL_DECOMPOSED_DISABLE=1 --select "^b-$n-(1|32)-0-(relevant|noise)-middle" --ub "$n" --ordered --port 19223 ;;
    short8|short16)
        if [ "$1" = short8 ]; then n=8192; else n=16384; fi
        block "$1" data/b.jsonl --engine lab/build --env CLEF_BOUNDED=1 --select "^b-$n-(1|32)-0-(relevant|noise)-middle" --ub "$n" --ordered --port 19222 ;;
    guard) block guard data/guard.jsonl --engine lab/build --env CLEF_BOUNDED=1 --allow-reject --port 19210 ;;
    compact_stairs) block compact_stairs data/stairs.jsonl --engine lab/build --env CLEF_BOUNDED=1 --ub 4352 --profile --ordered --port 19211 ;;
    compact_count) block compact_count data/count.jsonl --engine lab/build --env CLEF_BOUNDED=1 --ub 4352 --rep 3 --port 19212 ;;
    compact_fixed) block compact_fixed data/fixed.jsonl --engine lab/build --env CLEF_BOUNDED=1 --ub 4352 --port 19213 ;;
    compact_b*) n=${1#compact_b}; block "$1" data/b.jsonl --engine lab/build --env CLEF_BOUNDED=1 --env TOSH_FA_AMD_PREFILL_DECOMPOSED_DISABLE=1 --select "^b-$n-" --ub "$n" --port 19214 ;;
    d4) block d4 data/d.jsonl --rep 2 --devices 0,1,2,3 --port 19190 ;;
    d2) block d2 data/d.jsonl --rep 2 --devices 0,1 --port 19191 ;;
    d1) block d1 data/d.jsonl --devices 0 --ngl 22 --port 19192 ;;
    d4load) block d4load data/d.jsonl --rep 4 --devices 0,1,2,3 --clients 2 --rate 2.5 --port 19193 ;;
    d2load) block d2load data/d.jsonl --rep 4 --devices 0,1 --clients 2 --rate 2.5 --port 19194 ;;
    d22load) block d22load data/d.jsonl --rep 4 --devices 0,1:2,3 --clients 2 --rate 2.5 --port 19195 ;;
    e1) block e1 data/e.jsonl --rep 2 --port 19200 ;;
    e2|e3|e4|e5) block "$1" data/e.jsonl --rep 2 --port "1920${1#e}" --weights "E${1#e}.gguf" ;;
    *) echo "Unknown block" >&2; exit 1 ;;
esac
