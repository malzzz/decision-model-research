"""Build the development pilot or frozen release, entirely offline."""

import argparse
from copy import deepcopy
import hashlib
from importlib import import_module
import json
from pathlib import Path
from random import Random

from schemas import STAMPS, assemble, graph
from schemas.encoding import Encoder, digest

VERSION = "1.0.0"
FAMILIES = "ABCDEF"


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def jobs(g, split, salt):
    """Ten draws per known design per split. Both folds held out for new structures."""
    offset = ord(g[0]) + int(g[1:]) + int(split == "new_instances") * 2
    size = 20 if split == "new_structures" else 10
    slots = [(i + offset) % 4 for i in range(size)]
    Random(f"{salt}/{g}/slots").shuffle(slots)
    for i in range(size):
        seed = int(sha(f"{salt}/{g}/{i}")[:16], 16)
        level = (i + offset) % 3 + 1
        noise = (i // 3 + offset) % 3
        yield seed, level, noise, slots[i]


def render(rules, state):
    return (
        rules
        + "\nApply the rules separately to the two independent cases.\n"
        + "\n".join(f"Case {k} = {compact(case)}" for k, case in state["cases"].items())
        + "\nArchive stamps (numbered from 1, in order) = "
        + compact(state["stamps"])
    )


def decode(text):
    a, b, s = text.splitlines()[-3:]
    cases = {}
    for line in (a, b):
        title, body = line.split(" = ", 1)
        assert title.startswith("Case ")
        cases[title[5:]] = json.loads(body)
    return dict(cases=cases, stamps=json.loads(s.split(" = ", 1)[1]))


def difference(a, b):
    assert type(a) is type(b)
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return sum(difference(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return sum(difference(x, y) for x, y in zip(a, b, strict=True))
    return int(a != b)


def checked(g, gen, val, case):
    data = json.loads(json.dumps(case, sort_keys=True))
    assert data == case
    expected = {k: str(v) for k, v in val.check(g, deepcopy(data)).items()}
    trace = gen.solve(g, data)
    assert data == case and trace == gen.solve(g, deepcopy(case))
    graph(trace)
    if hasattr(val, "check_values"):
        val.check_values(g, deepcopy(case), deepcopy(trace))
    assert expected == {n["key"]: n["answer"] for n in trace}, (g, case, expected, trace)
    return trace


def generate(g, split, salt, enc, code_hash):
    gen = import_module("generators." + g[0])
    val = import_module("validators." + g[0])
    info = gen.info[g]
    count = 0
    for seed, level, noise, slot in jobs(g, split, salt):
        rid = sha(str(seed))[:16]
        labels = ["P", "Q"]
        rng = Random(f"{seed}/layout")
        rng.shuffle(labels)
        cases = {}
        for i, label in enumerate(labels):

            def make():
                return gen.make(g, Random(f"{seed}/case/{i}"), level, noise)

            case = make()
            assert case == make()
            cases[label] = case
        trace = gen.solve(g, deepcopy(cases[labels[0]]))
        stamp_count = max(1, len(trace) - 2)
        state = dict(cases=dict(sorted(cases.items())), stamps=rng.choices(STAMPS, k=stamp_count))

        def emit(kind, current, base=None):
            obs = render(gen.rules(g), current)
            parsed = decode(obs)
            assert parsed == current
            # Both derivations consume the data recovered from the actual stimulus.
            traces = [checked(g, gen, val, parsed["cases"][k]) for k in labels]
            row = dict(
                id=rid if not base else rid + "-" + kind,
                kind=kind,
                cluster=rid,
                split=split,
                family=g[0],
                generator=g,
                version=VERSION,
                generator_sha256=code_hash,
                seed=seed,
                level=level,
                noise=noise,
                provenance=dict(
                    designer="Qwen4-35B-A3B",
                    reviewer="Astra",
                    source=info["source"],
                    status=info["status"],
                    record="provenance/generators.json#" + g,
                ),
                state=parsed,
                observation=obs,
                labels=labels,
                trace=traces,
                paraphrase=gen.paraphrase(g, parsed["cases"][labels[0]]),
            )
            return assemble(row, enc, slot, base)

        primary = emit("primary", state)
        yield primary
        # Predeclared first two flippable cases per ten draws. Keep clusters together.
        k = labels[0]
        if count < (4 if split == "new_structures" else 2):
            t = gen.mutate(g, deepcopy(state["cases"][k]))
            if t is not None:
                twin = deepcopy(state)
                twin["cases"][k] = t
                assert difference(state, twin) == 1
                row = emit("counterfactual", twin, primary)
                assert row["keys"]["x"] != primary["keys"]["x"]
                count += 1
                yield row
        if g[0] == "D" and hasattr(gen, "rename"):
            alt = deepcopy(state)
            alt["cases"][k] = gen.rename(g, alt["cases"][k])
            assert alt != state
            renamed = emit("naming", alt, primary)
            assert renamed["keys"] == primary["keys"]
            yield renamed


def design_hash(g):
    # Conservatively include shared helpers and every imported design module.
    files = [Path("build.py"), Path("common.py")]
    for folder in ("generators", "schemas", "adapters"):
        files.extend(sorted(Path(folder).rglob("*.py")))
    return sha(g + "\n" + "\n".join(f"{f} {digest(f)}" for f in files))


def build(a):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    encoder = Encoder(a.model)
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    files = {}
    seen = set()
    plan = json.loads(Path("design/splits.json").read_text())
    if a.release:
        lock = json.loads(Path("manifests/source-lock.json").read_text())
        assert all(digest(Path(p)) == h for p, h in lock.items())
        secret = Path("manifests/confirmatory-salt.txt").read_text().strip()
        assert sha(secret) == plan["commitment"]
    try:
        for family in a.families:
            for i in range(1, 11 if a.release else 3):
                g = family + f"{i:02}"
                splits = (
                    (["new_structures"] if i >= 9 else ["development", "new_instances"])
                    if a.release
                    else ["development"]
                )
                for split in splits:
                    salt = plan["development"] if split == "development" else sha(secret + "/" + split)
                    print(g, split, flush=True)
                    for row in generate(g, split, salt, encoder, design_hash(g)):
                        assert row["observation"] not in seen, (g, row["id"])
                        seen.add(row["observation"])
                        name = split + ("" if row["kind"] == "primary" else "_controls") + ".jsonl"
                        if name not in files:
                            files[name] = (out / name).open("w")
                        print(compact(row), file=files[name])
    finally:
        for f in files.values():
            f.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--families", default=FAMILIES)
    p.add_argument("--release", action="store_true")
    build(p.parse_args())
