"""Repeat consistency, fixed-budget comparisons and numerical checks for bounded padding."""
from metrics import *
def compare(i,j):
    if not full(i) or not full(j):return
    baseline=Block(i)
    first={r['body']:r for r in baseline.rows if r['rep']==0}
    rows=[]
    for r in Block(j).rows:
        if r['rep'] or r['body'] not in first:continue
        ref=first[r['body']]
        if 'token_hash' in ref['tr']:assert ref['tr']['token_hash']==r['tr']['token_hash']
        for k in r['hit']:
            x,y=dist(ref,k),dist(r,k)
            rows.append(dict(base=i,alternate=j,id=r['id'],field=k,delta=maxdiff(x,y),flip=int(predict(x)!=predict(y)),
                             p_gold_before=x[r['example']['gold'][k]],p_gold_after=y[r['example']['gold'][k]]))
    if not rows:return []
    delta=[r['delta'] for r in rows]
    print(i,j,len(rows),sum(r['flip'] for r in rows),med(delta),max(delta))
    return rows
def stability(name):
    b=Block(name); stats=[]
    for (id,condition),rs in b.groups(lambda r:(r['id'],r['condition'])).items():
        if len(rs)==1:continue
        for row in rs[1:]:
            d=[maxdiff(dist(rs[0],k),dist(row,k)) for k in row['hit']]
            stats.append(dict(block=name,id=id,condition=condition,rep=row['rep'],max_delta=max(d),
                fields=len(d),flips=sum(predict(dist(rs[0],k))!=predict(dist(row,k)) for k in row['hit'])))
    if stats:print('repeats',name,len(stats),max(r['max_delta'] for r in stats))
    return stats
if __name__=='__main__':
    pairs=[('baseline','trace'),('trace','profile1'),('stairs','count'),('stairs','compact_stairs'),('count','compact_count'),
        ('fixed','compact_fixed'),('b4096','compact_b4096'),('d4','prefetch_off'),('b4096','bridge'),('count','bridge'),('short8','flash8'),('short8','compact_b8192'),('flash8','compact_b8192'),('flash16','compact_b16384')]
    rows=[]
    for i,j in pairs:rows.extend(compare(i,j) or [])
    csvout('validation',rows)
    rows=[]
    for n in ['baseline','profile1','trace','historical','count','compact_count','d4','d2','d22load','d4load','d2load','prefetch_off']:
        if full(n):rows.extend(stability(n))
    csvout('stability',rows)
