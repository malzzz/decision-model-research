"""Independent text-only PyTorch checks using the original Clef-2 weights."""
import json, sys, time, types, os, torch
from pathlib import Path
import transformers
from transformers import Qwen4MoeForConditionalGeneration
from tokenizers import Tokenizer
from safetensors.torch import load_file
path=Path('clef-2')
sys.path.insert(0,str(path.resolve()))
from joint_schema_model import encode_record, collate_records, ClefModel, JointSchemaHead

t0=time.time()
def log(*args): print(round(time.time()-t0,2), *args,flush=True)
log(transformers.__version__,torch.__version__)
tok=Tokenizer.from_file(str(path/'tokenizer-compat/tokenizer.json'))
def tokenize(s,add_special_tokens=False):
    return types.SimpleNamespace(input_ids=tok.encode(s,add_special_tokens=add_special_tokens).ids)
records=[('smoke',json.load(open('smoke.json')))]
records += [(r['id'],r['record']) for r in map(json.loads,open('eval.jsonl'))]
cfg=json.loads((path/'joint_head_config.json').read_text())
head=JointSchemaHead(**cfg)
head.load_state_dict(load_file(path/'joint_head.safetensors'),strict=True)
log("loading")
model,info=Qwen4MoeForConditionalGeneration.from_pretrained(path,local_files_only=True, dtype=torch.bfloat16,attn_implementation='sdpa',use_kernels=False,output_loading_info=True,experts_implementation='eager')
for k,v in info.items():
    if v: log(k,str(v)[:700])
assert not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'))
clef=ClefModel(model,head.to(torch.bfloat16)).eval().requires_grad_(False)
log("ready")
with torch.inference_mode(),open('reference.jsonl','w') as out:
    for name,example in records:
        enc=encode_record(tokenize,example)
        batch=collate_records([enc],248044,torch.device('cpu'))
        logits=clef(batch)[0]
        scores={q.question_id:dict(zip(q.option_ids,l.float().softmax(-1).tolist())) for q,l in zip(enc.questions,logits)}
        log(name,len(enc.input_ids),scores)
        print(json.dumps(dict(id=name,tokens=len(enc.input_ids),scores=scores)),file=out,flush=True)
