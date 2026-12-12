#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-clef}" in
    clef)   weights=Clef-Q8_0.gguf ;;
    clef-2) weights=Clef-2-Q8_0.gguf ;;
    *) echo 'Usage: ./serve.sh [clef|clef-2]' >&2; exit 2 ;;
esac
export GGML_METAL_DEVICES=4 TOSH_FA_AMD=1
exec ./build/bin/llama-server -m "$HOME/models/$weights" --alias "${1:-clef}" \
   --host 127.0.0.1 --port "${PORT:-18972}" -np 1 -c 2048 -b 512 -ub 512 \
   -ngl 99 --split-mode layer --fit off -fa on -ctk f16 -ctv f16 \
   --no-mmproj --no-context-shift --cache-ram 0 --ctx-checkpoints 0 --no-webui --no-warmup -lv 4
