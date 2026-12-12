"""Freeze controlled subsets and rebuild the pilot and decision fixtures."""
from pathlib import Path
import json
def rows(file):
    return list(map(json.loads,Path(file).read_text().splitlines()))
def save(name,items):
    Path(f'data/{name}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in items))
d=rows('../eval.jsonl')
with open('data/pilot.jsonl','w') as f:
    for j in [0,3,0,3,1]:
        print(json.dumps(d[j]),file=f)
    r=d[0]
    r['id']='over-limit'
    r['record']['state']=str(r['record']['state'])+' Test'*300
    print(json.dumps(r),file=f)
a=rows('data/a.jsonl')
b=rows('data/b.jsonl')
# Stress check probes the seed-zero schema only in increasing order.
save('stairs',[x for x in a if x['seed']==0])
save('count',[x for x in a if len(x['gold'])<=64])
# Exact length pairs. The 64-question row and the match controls use the same observation table.
save('fixed',[x for x in a if len(x['gold'])==64]+rows('data/match.jsonl'))
# A minimal comparison of the historical scheduling reversal on Mac.
p=d[3];q=p['record']['questions']
save('historical',[dict(id='scheduling-02',condition=c,record=dict(state=p['record']['state'],questions=x),gold=p['gold']) for c,x in [
    ('C0',{'noul':q['noul']}),('joint',q),('first',{'noul':q['noul'],'choice':q['choice'],'score':q['score']})]])
# Common inputs to validate the allocation-only change. First 7 sizes from A and twelve context rows.
bridge=[x for x in a if x['seed']==0 and len(x['gold'])<=64]
bridge += [x for x in b if x['target']==4096 and x['position']=='middle']
save('bridge',bridge)
bad=dict(id='oversize-options',record=dict(state='Listed marker is 22.',questions={'key':dict(type='choice',instructions='Which marker?',criteria={str(i):None for i in range(193)})}))
Path('data/guard.jsonl').write_text(json.dumps(bad)+'\n')
with open('data/initial_bf16.jsonl','w') as f:
    for x in rows('data/historical.jsonl'):
        x.update(family="phase1",anchor='noul',gold=x['gold']['noul'],map={'true':'true','false':'false'})
        print(json.dumps(x),file=f)
