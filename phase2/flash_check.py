from metrics import *
ref=read(RAW/'long_check.jsonl')[0]
out=[]
for name in ['short8','flash8','compact_b8192']:
    if not full(name):continue
    r=next(x for x in Block(name).rows if x['id']==ref['id'])
    assert r['tr']['token_hash']==ref['token_hash']
    for k,g in r['example']['gold'].items():
        x=dist(r,k)
        y=ref['all_fields'][k]['probs']
        out.append(dict(block=name,id=r['id'],field=k,gold=g,mac=predict(x),bf=predict(y),mac_p_gold=x[g],bf_p_gold=y[g],delta=maxdiff(x,y)))
    d=[x for x in out if x['block']==name]
    print(name,'reference',sum(x['bf']==x['gold'] for x in d),'agreement',sum(x['bf']==x['mac'] for x in d),'max',max(x['delta'] for x in d),'median',med(x['delta'] for x in d))
csvout('flash_check',out)
