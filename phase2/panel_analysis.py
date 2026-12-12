"""Score each implementation on matched prompts. BF16 is a numerical reference, not a source of gold labels."""
from metrics import *
import hashlib
def nll(p,g):
    return -math.log(max(p[g],1e-15))
def brier(p,g):
    return sum((v-int(g==k))**2 for k,v in p.items())
def js(p,q):
    m={k:(p[k]+q[k])/2 for k in p}
    return .5*sum(v*math.log(v/m[k]) for t in (p,q) for k,v in t.items() if v)
def mcnemar(b,c):
    n=b+c
    return min(1,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n)
def main():
    targets=('C0','C2','C3','C3T')
    rows=[x for name in ['c','exact'] for x in read(DATA/(name+'.jsonl')) if x['condition'] in targets]
    refs=read(RAW/'reference_panel.jsonl')
    panel={r['body']:r for r in refs}
    assert len(panel)==len(refs)==371
    mac={(x['id'],x['condition']):x for name in ['c','exact'] for x in read(RAW/name/'rows.jsonl') if x['phase']=='test'}
    d={};out=[]; gold={}
    for x in rows:
        k=x['id'],x['condition']
        m=mac[k]; ref=panel[m['body']]
        assert m['body']==hashlib.sha256(json.dumps(x['record'],separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
        assert m['response']['trace']['head_hash']==ref['token_hash']
        p=dist(m,x['anchor']); q=ref['probabilities'][x['anchor']]
        assert list(sorted(p))==list(sorted(q))==list('ABCD')
        assert abs(sum(q.values())-1)<1e-5 and all(v>=0 for v in q.values())
        assert all(a==b for a,b in x['map'].items())
        assert gold.setdefault(k[0],x['gold'])==x['gold']
        d[k]=[p,q]
        out.append(dict(id=k[0],family=x['family'],condition=k[1],key=x['gold'],mac=predict(p),reference=predict(q),
            delta=maxdiff(p,q),js=js(p,q),p_gold_mac=p[x['gold']],p_gold_ref=q[x['gold']]))
    assert len(d)==400
    csvout('panel_predictions',out)
    ids=sorted(gold)
    metrics=[];eff=[]
    rng=np.random.default_rng(7893)
    draws=rng.integers(len(ids),size=(20000,len(ids)))
    for c in targets:
        obs=[r for r in out if r['condition']==c]
        summary=dict(condition=c,agreements=sum(r['mac']==r['reference'] for r in obs),
            median_delta=med(r['delta'] for r in obs),max_delta=max(r['delta'] for r in obs),mean_js=mean(r['js'] for r in obs))
        for j,s in enumerate(('mac','ref')):
            summary[s+'_correct']=sum(r[s if s=='mac' else 'reference']==r['key'] for r in obs)
            summary[s+'_brier']=mean(brier(d[i,c][j],gold[i]) for i in ids)
            summary[s+'_nll']=mean(nll(d[i,c][j],gold[i]) for i in ids)
        metrics.append(summary)
    csvout('panel_conditions',metrics)
    for u,v in [('C0','C2'),('C0','C3'),('C3','C2'),('C3T','C2'),('C3','C3T')]:
        for j,s in enumerate(('mac','ref')):
            changes=[];flips=[]; br=[]; nl=[]; di=[]
            for i in ids:
                x,y=d[i,u][j],d[i,v][j];g=gold[i]
                changes.append(int(predict(y)==g)-int(predict(x)==g))
                flips.append(predict(x)!=predict(y))
                di.append(maxdiff(x,y));br.append(brier(y,g)-brier(x,g));nl.append(nll(y,g)-nll(x,g))
            gain=changes.count(1);loss=changes.count(-1)
            row=dict(before=u,after=v,model=s,gain=gain,loss=loss,flips=sum(flips),
                     p_exact=mcnemar(gain,loss),med_abs=med(di),max_abs=max(di))
            for key,z in [('acc',changes),('brier',br),('nll',nl)]:
                lo,hi=np.percentile(np.array(z)[draws].mean(1),[2.5,97.5])
                row.update({key:mean(z),key+'_lo':lo,key+'_hi':hi})
            eff.append(row)
    csvout('panel_comparisons',eff)
    print('conditions',[(r['condition'],r['mac_correct'],r['ref_correct'],r['agreements']) for r in metrics])
    print('comparisons',[(r['before'],r['after'],r['model'],r['flips'],r['gain'],r['loss'],r['p_exact']) for r in eff])
if __name__=='__main__':main()
