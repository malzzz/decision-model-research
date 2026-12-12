#!/bin/bash
# Verify a copy so the original fixtures are never overwritten.
set -euo pipefail
cd "$(dirname "$0")"
MODEL=$(cd "$1" && pwd)
work=$(mktemp -d)
mkdir -p "$work/phase2/data"
cp ../eval.jsonl "$work/"
cp corpus.py prepare.py stimuli.py exact_control.py "$work/phase2/"
(
  cd "$work/phase2"
  python3 corpus.py --checkpoint "$MODEL"
  python3 stimuli.py "$MODEL"
  python3 prepare.py
  python3 exact_control.py "$MODEL"
)
for file in "$work"/phase2/data/*; do cmp "$file" "data/$(basename "$file")"; done
echo 'Rebuilt fixtures matched the original files'
rm -r "$work"
