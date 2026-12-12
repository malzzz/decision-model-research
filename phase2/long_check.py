"""Choose the two-condition 8K block with the largest backend discrepancy."""
from metrics import *
u,v=Block('short8'),Block('flash8')
def divergence(r):
    y=next(z for z in v.rows if r['id']==z['id'])
    assert r['body']==y['body']
    return {k:maxdiff(dist(r,k),dist(y,k)) for k in r['hit']}
x=max(u.rows,key=lambda r:max(divergence(r).values()))
key=max(divergence(x),key=divergence(x).get)
row=dict(id=x['id'],family='context',condition='flash-check',anchor=key,gold=x['example']['gold'][key],
         map={'yes':'yes','no':'no'},record=x['example']['record'])
(DATA/'long_check.jsonl').write_text(json.dumps(row,separators=(',',':'))+'\n')
print(row['id'],key)
