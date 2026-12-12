"""Check the recorded Mac deployment against the previous commits."""

from pathlib import Path
import json
from selection import sha
from runner import MODEL, SERVER
from effects import EPS, MARGIN, HC, SECONDARY, PRIMARY, SEED, DRAWS

config = json.loads(Path("config.json").read_text())
pins = Path("preflight/mac-hashes.txt").read_text()
assert config["corpus_version"] == "1.0.0"
for name in config["engine"]["patches"]:
    assert sha(Path("..") / name) in pins
assert (
    MODEL == config["checkpoint"]["sha256"] == Path("../Clef-2-Q8_0.gguf.sha256").read_text().split()[0]
)
assert (
    SERVER
    == config["engine"]["sha256"]
    == json.loads(Path("../phase2/raw/bridge/meta.json").read_text())["engine_sha"]
)
assert SERVER in pins and MODEL in pins
assert (EPS, MARGIN, HC, len(SECONDARY), PRIMARY, SEED, DRAWS) == tuple(
    config[x]
    for x in (
        "probability_floor",
        "practical_margin_nats",
        "high_confidence",
        "secondary_bonferroni",
        "primary",
        "bootstrap_seed",
        "bootstrap_draws",
    )
)
for block in config["blocks"]:
    for file in (Path("raw") / block).glob("part*/meta.json"):
        m = json.loads(file.read_text())
        assert m["host_bytes"] == config["hardware"]["memory_bytes"]
        assert m["devices"] == (
            ["0,1,2,3"] if block == "four" else config["hardware"]["metal_device_lists"]
        )
        assert m["engine_sha"] == SERVER and m["model_sha"] == MODEL
        assert (
            m["projection"]["projection"]
            == json.loads(Path("manifest", block + ".json").read_text())["projection"]
        )
        for x in m["launches"]:
            cmd = x["cmd"]
            for key, flag in [
                ("context", "-c"),
                ("batch", "-b"),
                ("microbatch", "-ub"),
                ("parallel", "-np"),
            ]:
                assert int(cmd[cmd.index(flag) + 1]) == config["engine"][key]
print("Pinned deployment and analysis constants verified")
