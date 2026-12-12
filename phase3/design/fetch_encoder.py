"""Optional, fetch only the pinned public encoder and compatibility tokenizer."""

import hashlib
from pathlib import Path
import sys
import urllib.request

root = Path(sys.argv[1])
files = {
    "joint_schema_model.py": (
        "Cloudflare/clef-2",
        "0fe0dd34811ce7402715d7f37ea48ae3147394df",
        "3f701277df6448ab0dcbd927488e1b87edaf3275ca2353d2a5938a8b9540145e",
    ),
    "tokenizer-compat/tokenizer.json": (
        "Qwen/Qwen4-35B-A3B",
        "c93e56b88723044caa5fb44d752795e41f7a0cc8",
        "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    ),
}
for file, (source, rev, sha) in files.items():
    target = root / file
    target.parent.mkdir(exist_ok=True, parents=True)
    content = (
        target.read_bytes()
        if target.exists()
        else urllib.request.urlopen(
            f"https://huggingface.co/{source}/resolve/{rev}/{file}", timeout=90
        ).read()
    )
    if hashlib.sha256(content).hexdigest() != sha:
        raise ValueError(file)
    if not target.exists():
        target.write_bytes(content)
    print(sha, file)
