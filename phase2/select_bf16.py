"""Select diagnostic tails plus fixed controls. These are not a statistical sample."""
from pathlib import Path
import json,random
from collections import defaultdict
def read(path):return list(map(json.loads,Path(path).read_text().splitlines()))
cases={(r['id'],r['condition']):r for r in read('data/c.jsonl')}
scores={}
for r in read('raw/c/rows.jsonl'):
    if r['phase']!='test':continue
    k=r['id'],r['condition']; row=cases[k]
    q=r['response']['answers'][row['anchor']]['probabilities']
    scores[k]={row['map'][key]:p for key,p in q.items()}
assert set(scores)==set(cases)
names=sorted({k for k,c in cases})
families=sorted({r['family'] for r in cases.values()})
def changed(i,a,b):
    x,y=scores[i,a],scores[i,b]
    return max(x,key=x.get)!=max(y,key=y.get)
def delta(i,a,b):
    return max(abs(v-scores[i,b][key]) for key,v in scores[i,a].items())
chosen=defaultdict(set);reason=[]
def add(i,a,b,why):
    chosen[i].update(['C0',a,b])
    reason.append(dict(id=i,why=why,a=a,b=b,flip=changed(i,a,b),delta=delta(i,a,b)))
for a,b in [('C0','C3'),('C0','C2'),('C3','C2'),('C3','C4'),('C0','C5'),('C2','C6'),('C2','C8'),('C2','C9'),('C0','C10')]:
    i=max(names,key=lambda oid:delta(oid,a,b))
    add(i,a,b,'largest absolute component change')
for initial in [0,1]:
    ids=[i for i in names if list(cases[i,'C2']['record']['questions']).index('x')==initial]
    i=max(ids,key=lambda oid:delta(oid,'C0','C2'))
    add(i,'C0','C2','C2 maximum at position '+str(initial))
    chosen[i].add('C6')
rng=random.Random(273)
for f in families:
    i=rng.choice(sorted(i for i in names if cases[i,'C0']['family']==f))
    add(i,'C0','C2','random within family, seed 273')
# Include a Phase I historical flip and an exact removal/comparison with the original binary anchor last.
p=next(x for x in read('../eval.jsonl') if x['id']=='scheduling-02')
q=p['record']['questions']; obs=p['record']['state']
rows=[]
for c,qs in [('C0',{'noul':q['noul']}),('joint',q),('first',{'noul':q['noul'], 'choice':q['choice'],'score':q['score']})]:
    rows.append(dict(id=p['id'],condition=c,anchor='noul',gold=p['gold']['noul'],family='phase1',
        map={'true':'true','false':'false'},record=dict(state=obs,questions=qs)))
for i,conds in chosen.items():
    for c in sorted(conds,key=lambda c:int(c[1:])): rows.append(cases[i,c])
Path('data/localization.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
Path('derived/selection.json').write_text(json.dumps(reason,indent=2)+'\n')
print(len(rows),'requests',len(chosen),'C observations plus Phase I probe')
