"""Verify integrity, timestamps, model identities and client isolation after copying completed blocks."""
from metrics import *
import hashlib
def main():
    hashes={}; runs=[]; outcome={}
    for mf in sorted(RAW.glob('*/meta.json')):
        data=json.loads(mf.read_text())
        if not data.get('complete'):
            print('incomplete',mf.parent.name)
            continue
        name=mf.parent.name
        setting=data['args']
        assert data['input_sha']==hashlib.sha256((ROOT/setting['fixture']).read_bytes()).hexdigest()
        row=read(mf.parent/'rows.jsonl')
        assert len(row)==data['jobs']+setting['warm']*setting['clients']
        assert all(c==0 for c in data['exit_codes'])
        assert data['engine_sha']==hashes.setdefault(setting['engine'],data['engine_sha'])
        configs=[set(proc['env']['GGML_METAL_DEVICE_LIST'].split(',')) for proc in data['launches']]
        assert sum(map(len,configs))==len(set.union(*configs))
        for r in row:
            if r['status']!=200:
                assert setting['allow_reject'];continue
            assert r['response']['usage']['output_tokens']==0
            assert r['client']%len(configs)==r['server']
            if not setting['no_trace']:
                t=r['response']['trace']
                assert t['valid'] and t['head_calls']==1 and t['head_hash']==t['token_hash']
                assert t['head_tokens']==t['total_tokens']==r['response']['usage']['input_tokens']
                assert len(t['spans'])==t['questions']+t['options']
                assert sum(t[k+'_tokens'] for k in ['state','schema','prefix','suffix'])==t['total_tokens']
                if setting['profile']:assert t['backbone_us']+t['head_us']+t['tail_us']==t['decode_us']
            else:assert 'trace' not in r['response']
        runs.append((data['start'],data['end'],name))
        assert all(i['server']<len(configs) for i in row)
        outcome[name]=dict(start=data['start'],end=data['end'],seconds=data['seconds'],requests=data['jobs'],warmup=len(row)-data['jobs'],accepted=sum(r['status']==200 and r['phase']=='test' for r in row),engine=setting['engine'],launches=len(configs))
    runs.sort()
    for a,b in zip(runs,runs[1:]):
        assert a[1]<=b[0], (a,b)
    print(len(runs),'nonoverlapping complete blocks')
    print('Measured post-warmup requests',sum(b['accepted'] for b in outcome.values()))
    print('Engine hashes',hashes)
    (OUT/'blocks.json').write_text(json.dumps(dict(engines=hashes,blocks=outcome),indent=2)+'\n')
if __name__=='__main__':main()
