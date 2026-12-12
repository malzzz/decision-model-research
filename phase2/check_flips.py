"""Post hoc check of all observed flips on three key contrasts, conditional on selection."""
from pathlib import Path
from collections import defaultdict
import json,csv
records={(x['id'],x['condition']):x for x in map(json.loads,open('data/c.jsonl'))}
include=defaultdict(set)
for r in csv.DictReader(open('derived/schema_effects.csv')):
    a,b=r['before'],r['after']
    if float(r['flip']) and (a,b) in [('C0','C3'),('C3','C2'),('C2','C6')]:
        include[r['id']].update(['C0',a,b])
data=[records[i,c] for i in sorted(include) for c in sorted(include[i])]
Path('data/check_flips.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in data))
print(len(data),'records',len(include),'observations')
