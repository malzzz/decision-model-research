#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/bin:/opt/homebrew/bin:$PATH
caffeinate -i python3 -u run_mac.py exact data/exact.jsonl --port 19230 --seed 1847 --no-telemetry >exact.out 2>&1
