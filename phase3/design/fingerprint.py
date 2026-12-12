"""Check a copy of the designer's GGUF and pin its embedded tokenizer fields."""

import hashlib, json, sys
from pathlib import Path
import gguf

meta = json.loads(Path("design/quant.json").read_text())
p = Path(sys.argv[1])
assert (
    hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
    == next(iter(meta["files"].values()))["sha256"]
)
r = gguf.GGUFReader(str(p))
out = dict(revision=meta["revision"], fields={})
for name, field in r.fields.items():
    if not name.startswith("tokenizer."):
        continue
    h = hashlib.sha256()
    for part in field.parts:
        h.update(part.tobytes())
    out["fields"][name] = h.hexdigest()
template = r.fields["tokenizer.chat_template"].contents()
out["embedded_template_sha256"] = hashlib.sha256(template.encode()).hexdigest()
assert (
    hashlib.sha256(template.rstrip().encode()).hexdigest()
    == json.loads(Path("provenance/engine.json").read_text())["chat_template_sha256"]
)
print(json.dumps(out, indent=2))
