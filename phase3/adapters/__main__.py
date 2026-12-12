"""Project a single record from JSONL to stdout. Never call an API."""

import argparse, json
from . import neutral, qwen, systemone

p = argparse.ArgumentParser()
p.add_argument("file", type=argparse.FileType())
p.add_argument("variant")
p.add_argument("--id")
p.add_argument("--format", choices=["neutral", "clef", "none", "low", "high", "xhigh"], default="neutral")
a = p.parse_args()
row = next(r for r in map(json.loads, a.file) if a.id in (None, r["id"]))
fn = {"neutral": neutral, "clef": systemone}.get(a.format)
print(json.dumps(fn(row, a.variant) if fn else qwen(row, a.variant, a.format), ensure_ascii=False))
