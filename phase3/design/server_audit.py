"""Retain per-session release counters from the local llama-server logs only."""

from pathlib import Path
import json
import re
import sys

folder = Path(sys.argv[1])
rows = []
for i in range(4):
    for line in (folder / f"server-{i}.log").read_text().splitlines():
        m = re.search(r"task (\d+) \| stop processing: n_tokens = (\d+), truncated = (\d+)", line)
        if m:
            task, tokens, trunc = map(int, m.groups())
            rows.append(dict(device=i, task=task, processed=tokens, truncated=trunc))
print(json.dumps(rows, indent=2))
