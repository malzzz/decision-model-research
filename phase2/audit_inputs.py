"""Audit the complete request, encoded sequence and actual head input, independently of llama.cpp."""
import argparse, json, hashlib, struct, sys
from pathlib import Path
from types import SimpleNamespace
from tokenizers import Tokenizer
p=argparse.ArgumentParser()
p.add_argument('--model',type=Path,required=True)
p.add_argument('--blocks',nargs='*')
p.add_argument('--partial',action='store_true')
a=p.parse_args()
def file_sha(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
tok_path=a.model/'tokenizer-compat/tokenizer.json'
assert file_sha(tok_path)=='acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e'
assert file_sha(a.model/'joint_schema_model.py')=='3f701277df6448ab0dcbd927488e1b87edaf3275ca2353d2a5938a8b9540145e'
sys.path.insert(0,str(a.model))
from joint_schema_model import encode_record,render
tok=Tokenizer.from_file(str(tok_path))
def encode(s,add_special_tokens=False):
    return SimpleNamespace(input_ids=tok.encode(s,add_special_tokens=add_special_tokens).ids)
def fnv(t):
    v=14695981039346656037
    for b in struct.pack('<%sI'%len(t),*t):
        v=((v^b)*1099511628211)&0xffffffffffffffff
    return f'{v:016x}'
def body(obj):return hashlib.sha256(json.dumps(obj,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def check(r,s):
    assert body(s)==r['body']
    reply=r['response']; t=reply['trace']
    enc=encode_record(encode,s,max_length=32768)
    spans=[]
    for q in enc.questions:spans.extend([list(q.question_span)]+[list(x) for x in q.option_spans])
    state=encode(render(s['state'])).input_ids
    assert t['valid'] and t['head_calls']==1
    assert t['state_tokens']==len(state) and t['state_hash']==fnv(state)
    assert t['head_tokens']==t['total_tokens']==reply['usage']['input_tokens']==len(enc.input_ids)
    assert t['total_tokens']==sum(t[k+'_tokens'] for k in ('state','prefix','schema','suffix'))
    assert t['questions']==len(enc.questions) and len(t['logits'])==t['options']==len(spans)-len(enc.questions)
    assert t['spans']==spans
    assert t['token_hash']==t['head_hash']==fnv(enc.input_ids),(r['id'],t['token_hash'],fnv(enc.input_ids))
    assert set(reply['answers'])==set(s['questions'])
def block(path):
    meta=json.loads((path/'meta.json').read_text())
    args=meta['args']; fixture=Path(args['fixture'])
    assert file_sha(fixture)==meta['input_sha']
    inputs={body(j['record']):j['record'] for j in map(json.loads,fixture.read_text().splitlines())}
    w=json.loads(Path('data/smoke.json').read_text());inputs[body(w)]=w
    rows=list(map(json.loads,(path/'rows.jsonl').read_text().splitlines()))
    tests=[r for r in rows if r['phase']=='test']
    if not a.partial:
        assert meta.get('complete') and sorted(r['index'] for r in tests)==list(range(meta['jobs']))
    valid=0;rejected=0;max_n=0
    for r in rows:
        if r['status']!=200:
            assert args['allow_reject'] and 'batch' in r['response']['error']['message']
            rejected+=1
            continue
        if args['no_trace']:continue
        check(r,inputs[r['body']]);valid+=1
        max_n=max(max_n,r['response']['usage']['input_tokens'])
    if not a.partial:
        logs=''.join(f.read_text() for f in path.glob('server-*.log'))
        assert logs.count('cached n_tokens = 0,')==len(rows)-rejected
        assert logs.count('truncated = 0')>=len(rows)-rejected
        assert 'truncated = 1' not in logs
    return dict(block=path.name,tests=len(tests),verified_including_warmups=valid,rejected=rejected,largest=max_n)
if __name__=='__main__':
    report=[]
    folders=[Path('raw')/d for d in a.blocks] if a.blocks else sorted(x.parent for x in Path('raw').glob('*/meta.json') if json.loads(x.read_text()).get('complete'))
    for d in folders:
        e=block(d)
        print(e,flush=True);report.append(e)
    if not a.partial and not a.blocks:Path('derived/verified.json').write_text(json.dumps(report,indent=2)+'\n')
