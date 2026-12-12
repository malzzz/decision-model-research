"""Run on the Mac. Fetch public, pinned GGUFs and verify before installation."""

import concurrent.futures as cf
import hashlib, json, subprocess
from pathlib import Path

cfg = json.loads(Path(__file__).with_name("quant.json").read_text())
dest = Path.home() / "models"
block = 256 * 1024**2


def chunk(args):
    url, file, start, end = args
    if not file.exists() or file.stat().st_size != end - start:
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--retry",
                "4",
                "--max-time",
                "240",
                "-r",
                f"{start}-{end - 1}",
                url,
                "-o",
                str(file),
            ],
            check=True,
        )
    if file.stat().st_size != end - start:
        raise ValueError(file)
    return file


for name, meta in cfg["files"].items():
    out = dest / Path(name).name
    h = hashlib.sha256()
    if out.exists():
        with out.open("rb") as f:
            for buf in iter(lambda: f.read(8388608), b""):
                h.update(buf)
        if h.hexdigest() != meta["sha256"]:
            raise ValueError(out)
        continue
    url = f"https://huggingface.co/{cfg['repository']}/resolve/{cfg['revision']}/{name}"
    path = out.with_suffix(".gguf.iii.part")
    jobs = [
        (url, Path(f"{out.name}.{i}.part"), i, min(i + block, meta["size"]))
        for i in range(0, meta["size"], block)
    ]
    with cf.ThreadPoolExecutor(8) as pool, path.open("wb") as f:
        for i, part in enumerate(pool.map(chunk, jobs)):
            with part.open("rb") as g:
                for buf in iter(lambda: g.read(8388608), b""):
                    f.write(buf)
                    h.update(buf)
            print(out.name, i + 1, len(jobs), flush=True)
    if h.hexdigest() != meta["sha256"]:
        raise ValueError(h.hexdigest())
    path.rename(out)
    print("verified", out.name, h.hexdigest(), flush=True)
    for _, part, _, _ in jobs:
        part.unlink()
