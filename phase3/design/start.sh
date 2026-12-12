#!/bin/bash
# Run on the Mac from an empty research directory after download.py.
set -euo pipefail
root="$HOME/macpro-llama/v1.1.1-tosh"
m="$HOME/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
test -f "$m"
test -f "${m/00001/00002}"
i="${1:?Metal device 0..3}"
port=$((19330+i))
export GGML_METAL_DEVICES=1 GGML_METAL_DEVICE_LIST="$i" TOSH_FA_AMD=1
python3 -c "import socket; socket.socket().bind(('127.0.0.1',$port))"
nohup "$root/build/bin/llama-server" -m "$m" --alias stock-qwen4 --host 127.0.0.1 --port "$port" \
    -c 12288 -b 2048 -ub 128 -np 1 -ngl 99 --split-mode layer --fit off -fa on -ctk q8_0 -ctv q8_0 \
    -t 4 -tb 4 --no-mmproj --no-context-shift --ctx-checkpoints 0 --cache-ram 0 --no-webui \
    --jinja --reasoning-format deepseek --timeout 1800 >"server-$i.log" 2>&1 </dev/null &
echo $! >"server-$i.pid"
