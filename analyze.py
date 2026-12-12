import csv, json, random, math
import sys
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median, mean
def lines(p):return list(map(json.loads,Path(p).read_text().splitlines()))
rows=lines('eval.jsonl')
keys=[r['id'] for r in rows]
models=['clef','clef-2']
results=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
def summarize(m):
    raw=lines(results/(m+'.jsonl'))
    assert len(raw)==63
    a=[r for r in raw if r['stage']=='paired']
    assert [r['id'] for r in a]==keys
    ans={r['id']:r for r in a}
    times=[r['ms'] for r in a]
    tokens=[r['tokens'] for r in a]
    fields=Counter()
    categories=Counter()
    scores=[]
    exact=[]
    brier=[]
    wrong=[]
    for row,r in zip(rows,a):
        assert row['id']==r['id']
        hits=0
        for k,g in row['gold'].items():
            p=r['probs'][k]
            assert g in p
            hit=int(r['pred'][k]==g)
            fields[k]+=hit
            categories[row['category']]+=hit
            hits+=hit
            brier.append(sum((v-float(h==g))**2 for h,v in p.items()))
            if not hit:wrong.append((r['id'],k,g,r['pred'][k],round(p[r['pred'][k]],3)))
        scores.append(hits)
        exact.append(int(hits==3))
    repeats=[r for r in raw if r['stage']=='repeat']
    solos=[r for r in raw if r['stage']=='single']
    pairs=[(r['pred'][k],ans[r['id']]['pred'][k]) for r in repeats for k in r['pred']]
    solo_s=sum(r['ms'] for r in solos)/1000
    joint_s=sum(r['ms'] for r in repeats)/1000
    print(m,'mistakes',wrong)
    d=dict(fields=dict(fields),categories=dict(categories),correct=sum(scores),perfect=sum(exact),count=len(a),
           median_ms=median(times),mean_ms=mean(times),p95_ms=sorted(times)[math.ceil(.95*len(times))-1],
           min_tokens=min(tokens),max_tokens=max(tokens),mean_tokens=mean(tokens),
           records_s=len(a)*1000/sum(times),decisions_s=len(a)*3000/sum(times),
           input_tps=sum(tokens)*1000/sum(times),mean_multiclass_brier=mean(brier),
           repeat_agreement=sum(x==y for x,y in pairs),repeat_fields=len(pairs),
           solo_seconds=solo_s,joint_seconds=joint_s,solo_to_joint_ratio=solo_s/joint_s)
    print(m,json.dumps(d,indent=2))
    return d,ans,scores,exact
summaries={}
ans={}
scores={}
exact={}
for m in models:
    summaries[m],ans[m],scores[m],exact[m]=summarize(m)
assert all(ans['clef'][k]['body_sha256']==ans['clef-2'][k]['body_sha256'] for k in keys)
def diff_ci(a,b,den):
    xs=[(y-x)*100/den for x,y in zip(a,b)]
    rng=random.Random(82012)
    boots=sorted(sum(rng.choices(xs,k=len(xs)))/len(xs) for _ in range(20000))
    return [mean(xs),boots[499],boots[19499]]
summaries['paired_delta_pp']={'field':diff_ci(*scores.values(),3),'record':diff_ci(*exact.values(),1)}
print(summaries['paired_delta_pp'])
with (results/'paired.csv').open('w') as f:
    out=csv.writer(f)
    out.writerow(['id','field','gold']+[m+'_'+k for m in models for k in ('prediction','p_gold','tokens_per_record','ms_per_record')])
    for row in rows:
        for k,v in row['gold'].items():
            values=[]
            for m in models:
                sample=ans[m][row['id']]
                values.extend([sample['pred'][k],sample['probs'][k][v],sample['tokens'],sample['ms']])
            out.writerow([row['id'],k,v]+values)
if Path('reference.jsonl').exists():
    refs = [r for r in lines('reference.jsonl') if r['id']!='smoke']
    assert [r['id'] for r in refs]==keys
    reference_fields=reference_records=0
    differences, disagreements = [], []
    for r,case in zip(refs,rows):
        actual=ans['clef-2'][r['id']]
        assert r['tokens']==actual['tokens']
        hits=0
        for k,p in r['scores'].items():
            ref_choice=max(p,key=p.get)
            hits+=int(ref_choice==case['gold'][k])
            differences.append(max(abs(v-actual['probs'][k][h]) for h,v in p.items()))
            if ref_choice!=actual['pred'][k]:
                disagreements.append(dict(id=r['id'],field=k,reference=ref_choice,mac=actual['pred'][k],gold=case['gold'][k]))
        reference_fields+=hits
        reference_records+=int(hits==3)
    summaries['reference']=dict(fields=len(differences),match=len(differences)-len(disagreements),
        median_max_abs_probability_diff=median(differences),max_abs_probability_diff=max(differences),
        correct=reference_fields,perfect=reference_records,disagreements=disagreements)
    print(summaries['reference'])
for m in models:
    data=lines(results/(m+'.jsonl'))
    server=(results/(m+'-server.log')).read_text()
    assert server.count('cached n_tokens = 0,')==len(data) and server.count('truncated = 0')==len(data)
    assert server.count('probed SIMD-group width = 64')>=4
    import re
    gpu=sum(float(s) for s in re.findall(r'MTL\d_Private model buffer size = +([\d.]+) MiB',server))
    host=sum(float(s) for s in re.findall(r'CPU_Mapped model buffer size = +([\d.]+) MiB',server))
    summaries[m].update(metal_model_gib=gpu/1024,mapped_model_gib=host/1024)
if Path('pilot/clef.jsonl').exists():
    pilot=lines('pilot/clef.jsonl')
    assert len(pilot)==63
    summaries['pilot_check']=sum(one['pred'][q]==ans['clef'][one['id']]['pred'][q] for one in pilot if one['stage']=='paired' for q in one['pred'])
(results/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
