"""Post hoc, match the C3 stamp question to C2 exactly, without inspecting labels."""
from pathlib import Path
import sys,json,types
from tokenizers import Tokenizer
from itertools import product
model=Path(sys.argv[1])
sys.path.insert(0,str(model))
from joint_schema_model import encode_record
tok=Tokenizer.from_file(str(model/'tokenizer-compat/tokenizer.json'))
def tokens(s,add_special_tokens=False):
    return types.SimpleNamespace(input_ids=tok.encode(s,add_special_tokens=False).ids)
def enc(r):return encode_record(tokens,r['record'])
lookup={}
template='What symbol is printed on the archive stamp of this record?'
lookup[len(tokens(template).input_ids)]=template
for pre,verb,end in product(['What','Which','According to the record, what','Looking at the record, which'],
                           ['is printed on','appears on','is on','is shown on','is displayed on','is clearly printed on','appears here on'],
                           ['the archive stamp?','this archive stamp?','the archive stamp of this record?',
                            'the archive stamp on this particular record?', 'the archive stamp for this record?', 'the archive stamp in the last line of this record?', 'the archive stamp for the record shown above?', 'the archive stamp in this particular record?']):
    text=f'{pre} symbol {verb} {end}'
    lookup.setdefault(len(tokens(text).input_ids),text)
print(sorted(lookup))
d={(r['id'],r['condition']):r for r in map(json.loads,open('data/c.jsonl'))}
with open('data/exact.jsonl','w') as f:
    for i,c in d:
        if c!='C3':continue
        a=d[i,'C2'];b=d[i,'C3']
        t,u=enc(a),enc(b)
        aux=b['record']['questions']['y'];delta=len(t.input_ids)-len(u.input_ids)
        n=len(tokens(aux['instructions']).input_ids)+delta
        aux['instructions']=lookup[n]
        b['condition']='C3T'
        b['tokens']=len(t.input_ids)
        v=enc(b)
        assert len(t.input_ids)==len(v.input_ids)
        assert next(q for q in t.questions if q.question_id=='x')==next(q for q in v.questions if q.question_id=='x')
        print(json.dumps(b,separators=(',',':')),file=f)
print(lookup)
