"""Summaries of resident-server tests and IORegistry samples, one row per independent block or stratum."""
from pathlib import Path
from collections import defaultdict
import csv,json,math,statistics
import numpy as np
ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw'
DATA=ROOT/'data'
OUT=ROOT/'derived'
FIG=ROOT/'plots'
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
def read(p):return list(map(json.loads,Path(p).read_text().splitlines()))
def csvout(name,rows):
    if not rows:return
    with (OUT/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader(); w.writerows(rows)
def prob(ans):
    if ans['type']=='noul':return {'true':ans['noul'],'false':1-ans['noul']}
    return ans['probabilities']
def dist(r,k):return prob(r['response']['answers'][k])
def predict(p):return max(p,key=p.get)
def maxdiff(p,q):return max(abs(p[k]-q[k]) for k in p)
def perc(v,p):return sorted(v)[max(0,math.ceil(len(v)*p/100)-1)]
def med(v):return statistics.median(v)
def mean(v):return statistics.mean(v)
def full(name):
    path=RAW/name
    return (path/'meta.json').exists() and json.loads((path/'meta.json').read_text()).get('complete',False)
class Block:
    def __init__(self,name):
        path=RAW/name; self.name=name
        self.meta=json.loads((path/'meta.json').read_text())
        assert self.meta['complete']
        examples={(r['id'],r.get('condition','')):r for r in read(ROOT/self.meta['args']['fixture'])}
        self.rows=[]
        for r in read(path/'rows.jsonl'):
            if r['phase']!='test' or r['status']!=200:continue
            ex=examples[r['id'],r['condition']]
            r['example']=ex
            r['q']=len(ex['record']['questions'])
            r['tr']=r['response'].get('trace',{})
            r['n']=r['response']['usage']['input_tokens']
            r['hit']={k:int(predict(dist(r,k))==v) for k,v in ex['gold'].items() if k in r['response']['answers']}
            assert set(r['hit'])==set(ex['record']['questions'])
            self.rows.append(r)
        self.rows.sort(key=lambda r:r['index'])
        self.samples=[s for s in read(path/'samples.jsonl') if len(s.get('gpu',[]))==4] if (path/'samples.jsonl').exists() else []
    def groups(self,key):
        g=defaultdict(list)
        for r in self.rows:g[key(r)].append(r)
        return g
    def summarize(self,rows=None):
        if rows is None:rows=self.rows
        times=[r['ms'] for r in rows]
        serial_s=sum(times)/1000
        wall_s=max(r['end'] for r in rows)-min(r['t'] for r in rows)
        duration=wall_s if self.meta['args']['clients']>1 else serial_s
        n=sum(r['q'] for r in rows)
        assert all(r['tr']['head_calls']==1 for r in rows)
        data=dict(block=self.name,requests=len(rows),decisions=n,mean_tokens=mean(r['n'] for r in rows),
            mean_state=mean(r['tr']['state_tokens'] for r in rows),mean_schema=mean(r['tr']['schema_tokens'] for r in rows),
            median_ms=med(times),mean_ms=mean(times),p95_ms=perc(times,95),p99_ms=perc(times,99),
            record_s=len(rows)/duration,decision_s=n/duration,token_s=sum(r['n'] for r in rows)/duration,
            duration_s=duration,accuracy=sum(sum(r['hit'].values()) for r in rows)/n,
            all_correct=mean(int(all(r['hit'].values())) for r in rows))
        data['non_decode_wait_ms']=med((r['tr']['wait_us']-r['tr']['decode_us']-r['tr']['sync_us'])/1000 for r in rows)
        if rows[0].get('due')!=None:
            response_ms=[1000*(r['end']-r['due']) for r in rows]
            data.update(scheduled_p50=med(response_ms),scheduled_p95=perc(response_ms,95),
                        scheduled_rate=n/(max(r['end'] for r in rows)-min(r['due'] for r in rows)))
        for k in ('encode_us','decode_us','sync_us','answer_us','serialize_us','backbone_us','head_us','tail_us'):
            values=[r['tr'][k]/1000 for r in rows if k in r['tr']]
            if values:data['median_'+k.replace('_us','_ms')]=med(values)
        samples=[s for s in self.samples if any(r['t']<=s['t']<=r['end'] for r in rows)]
        if samples:
            g=np.array([s['gpu'] for s in samples],dtype=float)
            # Device-wide sampled usage, including graphics and idle allocations. RSS sums can double count mappings.
            data.update(samples=len(samples),vram_peak_gib=g[:,:,0].sum(axis=1).max()/2**30,
                        vram_peak_device_gib=g[:,:,0].max()/2**30,
                        gpu_low_free_gib=g[:,:,2].min()/2**30,
                        rss_peak_gib=max(sum(s['rss']) for s in samples)/2**30,
                        util4_mean=g[:,:,1].mean(),util4_max=g[:,:,1].max())
            for i in range(4):
                data[f'util{i}']=g[:,i,1].mean()
                data[f'vram{i}_gib']=g[:,i,0].max()/2**30
        return data
def grouped(name):
    b=Block(name)
    return [dict(q=k,**b.summarize(rows)) for k,rows in sorted(b.groups(lambda r:r['q']).items())]
def topology():
    ids=['d4','d2','d1','d4load','d2load','d22load']
    if not full('d4'):return []
    ref={x['id']:x for x in Block('d4').rows if x['rep']==0}
    out=[]
    for id in ids:
        if not full(id):continue
        b=Block(id); d=b.summarize()
        agree=[]; deviations=[]
        for r in b.rows:
            base=ref[r['id']]
            assert base['body']==r['body']
            for k in r['hit']:
                x,y=dist(r,k),dist(base,k)
                agree.append(int(predict(x)==predict(y)));deviations.append(maxdiff(x,y))
        d.update(agreement=mean(agree),max_prob_dev=max(deviations),median_prob_dev=med(deviations))
        out.append(d)
    if full('prefetch_off'):
        alt=Block('prefetch_off'); d=alt.summarize()
        d.update(max_prob_dev=max(maxdiff(dist(r,k),dist(ref[r['id']],k)) for r in alt.rows for k in r['hit']))
        csvout('prefetch',[out[0],d])
    loaded=[Block(n) for n in ids if full(n) and n.endswith('load')]
    if loaded:
        for run in loaded:
            assert [r['body'] for r in run.rows]==[r['body'] for r in loaded[0].rows]
            assert all(abs(r['due']-run.meta['zero']-i/2.5)<1e-4 for i,r in enumerate(run.rows))
    csvout('topology',out)
    return out
def scaling():
    out=[]; anchors=[]
    for name in ['stairs','compact_stairs','count','fixed','compact_count','compact_fixed']:
        if not full(name):continue
        block=Block(name); stats=grouped(name)
        if name.endswith('count') or name.endswith('stairs'):
            base={(r['rep'],r['example']['seed']):r for r in block.rows if r['q']==1}
            for r in block.rows:
                i=r['example']['seed']
                b=base[r['rep'],i]
                p,q=dist(b,'0'),dist(r,'0')
                anchors.append(dict(block=name,q=r['q'],seed=i,rep=r['rep'],delta=maxdiff(p,q),p_yes=q['yes'],
                    flip=int(predict(p)!=predict(q)),correct=r['hit']['0']))
            for s in stats:
                sub=[x for x in anchors if x['block']==name and x['q']==s['q']]
                s.update(anchor_med=med(x['delta'] for x in sub),anchor_max=max(x['delta'] for x in sub),anchor_flips=sum(x['flip'] for x in sub))
            for old,new in zip(stats,stats[1:]):
                new['marginal_ms']=(new['mean_ms']-old['mean_ms'])/(new['q']-old['q'])
                new['marginal_tokens']=(new['mean_tokens']-old['mean_tokens'])/(new['q']-old['q'])
        out+=stats
    csvout('question_count',out);csvout('anchors',anchors)
    return out
def context():
    out=[]; by=[];details=[]
    for prefix in ['b','compact_b']:
        for length in [512,1024,2048,4096,8192,16384]:
            name=prefix+str(length)
            if not full(name):continue
            b=Block(name)
            for r in b.rows:
                x=r['example'];assert x['target']==r['n']==length
                evidence=x['evidence_offset']
                details.append(dict(block=name,id=r['id'],tokens=r['n'],q=r['q'],kind=x['kind'],position=x['position'],
                  offset=evidence,seed=x['seed'],correct=sum(r['hit'].values()),accuracy=mean(r['hit'].values()),anchor=r['hit']['0'],
                  p_true=dist(r,'0')['yes'],ms=r['ms']))
            out+=grouped(name)
            for (k,kind,pos),rows in b.groups(lambda r:(r['q'],r['example']['kind'],r['example']['position'])).items():
                by.append(dict(block=name,q=k,length=length,kind=kind,position=pos,rows=len(rows),accuracy=mean(mean(x['hit'].values()) for x in rows),anchor=mean(x['hit']['0'] for x in rows)))
    csvout('context',out);csvout('context_position',by);csvout('context_records',details)
    return out
if __name__=='__main__':
    for s in scaling()+context()+topology():
        print(s['block'],s.get('q',''),*(round(s.get(key,0),3) for key in ('mean_tokens','median_ms','p95_ms','decision_s','token_s','vram_peak_gib','rss_peak_gib','accuracy','median_head_ms')))
