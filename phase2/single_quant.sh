#!/bin/bash
# Secondary topology check. Compare each quantized backbone with its own four-GPU result.
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/bin:/opt/homebrew/bin:$PATH
export GGML_METAL_DEVICE_LIST=3 GGML_METAL_DEVICES=1 TOSH_FA_AMD=1
for variant in E4 E3; do
  name=one$variant
  lab/build/bin/llama-fit-params -m "models/$variant.gguf" -ngl 99 -c 2048 -b 512 -ub 512 \
     -fa on -ctk f16 -ctv f16 --split-mode layer -fitp on >"raw/$name-fit.txt" 2>"$name-fit.log"
  awk '/^MTL/ {n++; size=$2+$3+$4} END {exit !(n==1 && size>0 && size<30000)}' "raw/$name-fit.txt"
  caffeinate -i python3 -u run_mac.py "$name" data/e.jsonl --devices 3 --weights "$variant.gguf" \
    --rep 2 --port 19235 >"$name.out" 2>&1
  tail -2 "$name.out"
done
