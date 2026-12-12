"""Untimed BF16 cross-check of every solo, complement and stamp-control observation."""
import hashlib,random,json,sys,types,struct
from pathlib import Path
import torch,transformers
from transformers import Qwen4MoeForConditionalGeneration
from tokenizers import Tokenizer
from safetensors.torch import load_file
path=Path(sys.argv[1]).resolve()
assert hashlib.sha256((path/'joint_schema_model.py').read_bytes()).hexdigest()=='3f701277df6448ab0dcbd927488e1b87edaf3275ca2353d2a5938a8b9540145e'
sys.path.insert(0,str(path))
from joint_schema_model import encode_record,collate_records,ClefModel,JointSchemaHead
tok=Tokenizer.from_file(str(path/'tokenizer-compat/tokenizer.json'))
def tokenize(s,add_special_tokens=False):
    return types.SimpleNamespace(input_ids=tok.encode(s,add_special_tokens=False).ids)
def fp(ids):
    h=14695981039346656037
    for b in struct.pack('<%dI'%len(ids),*ids):
        h=((h^b)*1099511628211)%(1<<64)
    return f'{h:016x}'
def body(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
rows=[x for p in ['data/c.jsonl','data/exact.jsonl'] for x in map(json.loads,open(p)) if x['condition'] in ('C0','C2','C3','C3T')]
assert len(rows)==400
order=sorted({x['id'] for x in rows})
random.Random(20261212).shuffle(order)
rows.sort(key=lambda x:order.index(x['id']))
head=JointSchemaHead(**json.loads((path/'joint_head_config.json').read_text()))
head.load_state_dict(load_file(path/'joint_head.safetensors'),strict=True)
model,info=Qwen4MoeForConditionalGeneration.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',use_kernels=False,output_loading_info=True,experts_implementation='eager')
assert not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')),info
clef=ClefModel(model,head.to(torch.bfloat16)).eval().requires_grad_(False)
file=Path('raw/reference_panel.jsonl')
cache={r['body']:r for r in map(json.loads,file.read_text().splitlines())} if file.exists() else {}
with torch.inference_mode(),file.open('a') as out:
    for x in rows:
        record=x['record']; h=body(record)
        if h in cache:continue
        enc=encode_record(tokenize,record)
        batch=collate_records([enc],248044,torch.device('cpu'))
        logits=clef(batch)[0]
        p={q.question_id:dict(zip(q.option_ids,l.float().softmax(-1).tolist())) for q,l in zip(enc.questions,logits)}
        r=dict(id=x['id'],condition=x['condition'],body=h,token_hash=fp(enc.input_ids),tokens=len(enc.input_ids),probabilities=p,
               logits={q.question_id:l.float().tolist() for q,l in zip(enc.questions,logits)},
               torch=str(torch.__version__),transformers=transformers.__version__,threads=torch.get_num_threads())
        print(json.dumps(r,allow_nan=False,separators=(',',':')),file=out,flush=True)
        cache[h]=r
        if len(cache)%20==0:print(len(cache),flush=True)
assert len(cache)==371
print('complete',flush=True)
