#!/bin/bash
set -euo pipefail
cd "$HOME/macpro-llama/phase-ii-clef2"
export TOSH_FA_AMD=1 CLEF_BOUNDED=1 CLEF_TRACE=1
for devices in 0,1,2,3 0,1 2,3; do
 export GGML_METAL_DEVICE_LIST=$devices
 export GGML_METAL_DEVICES=$(( (${#devices}+1) /2 ))
 echo "devices $devices"
 lab/build/bin/llama-fit-params -m "$HOME/models/Clef-2-Q8_0.gguf" -ngl 99 -c 4096 -b 4096 -ub 4096 -fa on -ctk f16 -ctv f16 --split-mode layer -fitp on
done
