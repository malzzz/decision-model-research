#!/bin/bash
# Compute-only estimator. Never dispatch an over-budget single-pass request.
set -euo pipefail
cd "$(dirname "$0")"
export DEVELOPER_DIR=/Library/Developer/CommandLineTools
export PATH=/usr/local/bin:/opt/homebrew/bin:$PATH
cmake --build lab/build -j 8 -t llama-fit-params >&2
export GGML_METAL_DEVICES=4 GGML_METAL_DEVICE_LIST=0,1,2,3 TOSH_FA_AMD=1 CLEF_BOUNDED=1
for n in 4096 8192 16384; do
    echo "N=$n"
    lab/build/bin/llama-fit-params -m "$HOME/models/Clef-2-Q8_0.gguf" \
        -ngl 99 -c "$n" -b "$n" -ub "$n" -fa on -ctk f16 -ctv f16 --split-mode layer -fitp on
done
