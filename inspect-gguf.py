from pathlib import Path
import sys
sys.path.insert(0, 'llama.cpp/gguf-py' if Path('llama.cpp').is_dir() else '../llama.cpp/gguf-py')
import gguf
from collections import Counter
r=gguf.GGUFReader('Clef-2-Q8_0.gguf')
for name,field in r.fields.items():
    if name.endswith(('architecture','.name','embedding_length','attention.layer_norm_epsilon','.block_count','.type','head_count','tokenizer.ggml.pre')) and not name.startswith('tokenizer.ggml.token'):
        print(name,field.contents())
print('tensors',len(r.tensors),Counter(t.tensor_type.name for t in r.tensors))
print('head',Counter(t.tensor_type.name for t in r.tensors if t.name.startswith(('decision.','dec.','token_types.'))))
assert max(t.data_offset+t.n_bytes for t in r.tensors)<=Path('Clef-2-Q8_0.gguf').stat().st_size
