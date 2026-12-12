"""Recheck manifests versus complete server traces. Join answer keys only here."""

import argparse, gzip, json, random
from collections import Counter
from pathlib import Path
from selection import corpus, read, stream, sha, save, public, digest, packed
from runner import MODEL, SERVER, verify


def vector(a):
    return [a["probabilities"][k] for k in "ABCD"]


def compare(a, b):
    assert a.keys() == b.keys()
    return max(abs(p - q) for k in a for p, q in zip(vector(a[k]), vector(b[k])))


def manifest(name):
    f = Path("manifest") / (name + ".jsonl.gz")
    meta = json.loads(f.with_suffix("").with_suffix(".json").read_text())
    assert meta["manifest"] == sha(f)
    entries = list(read(f))
    assert len(entries) == meta["aliases"]
    return meta, entries


def observations(name, data):
    spec, entries = manifest(name)
    wanted = {x["body"]: x for x in entries if "alias_of" not in x}
    scheduled = [x["body"] for x in entries if "alias_of" not in x]
    probe = name in ("four", "pairs")
    if not probe:
        random.Random("III-B/4619/" + name).shuffle(scheduled)
    assert len(scheduled) == spec["jobs"]
    processed = set()
    audit = Counter()
    answers = {}
    reference = {}
    repeat = 0.0
    parts = sorted((Path("raw") / name).glob("part*"))
    assert parts, name
    for part in parts:
        m = json.loads((part / "meta.json").read_text())
        assert m["projection"] == spec and m["block"] == name
        assert m["model_sha"] == MODEL and m["engine_sha"] == SERVER
        assert not (part == parts[-1] and not m.get("complete"))
        for j, launch in enumerate(m["launches"]):
            assert launch["env"]["CLEF_BOUNDED"] == launch["env"]["CLEF_TRACE"] == "1"
            assert launch["env"]["GGML_METAL_DEVICE_LIST"] == m["devices"][j]
            cmd = launch["cmd"]
            assert (
                all(cmd[cmd.index(k) + 1] == "4096" for k in ["-c", "-b", "-ub"])
                and cmd[cmd.index("-np") + 1] == "1"
            )
        count = Counter()
        for z in map(json.loads, (part / "rows.jsonl").open()):
            if not z["valid"]:
                audit["invalid_attempts"] += 1
                continue
            j = z["server"]
            h = z["body"]
            e = wanted[h]
            assert z["block"] == name and z["attempt"] == m["attempt"]
            _, b = public(data[e["id"]], e["variant"])
            assert digest(packed(b)) == h
            verify(dict(e, record=b), z["response"], z["status"])
            assert z["phase"] in ("test", "warm", "sentinel")
            assert scheduled[z["index"]] == h
            if z["phase"] == "test":
                assert probe or j == z["index"] % 2
                assert (j, z["index"]) not in processed
                processed.add((j, z["index"]))
            if z["status"] != 200:
                audit["negative"] += 1
                continue
            count[j] += 1
            audit[z["phase"]] += 1
            a = z["response"]["answers"]
            if h in reference:
                repeat = max(repeat, compare(a, reference[h]))
                audit["repeated_bodies"] += 1
            else:
                reference[h] = a
            if z["phase"] == "test":
                answers.setdefault(h, a)
        for j, n in count.items():
            with gzip.open(part / f"server-{j}.log.gz", "rt") as f:
                log = f.read()
            assert log.count("cached n_tokens = 0,") >= n and log.count("truncated = 0") >= n
            assert "truncated = 1" not in log
    exp = spec["jobs"] * (2 if name == "pairs" else 1)
    assert len(processed) == exp, (name, len(processed), exp)
    assert processed == {
        (s, k) for k in range(spec["jobs"]) for s in (range(len(m["devices"])) if probe else [k % 2])
    }
    assert len(answers) == sum(x["variant"] != "negative" for x in wanted.values())
    return answers, entries, dict(block=name, **audit, max_repeat_deviation=repeat)


def preflight(data):
    a, _, one = observations("four", data)
    b, _, two = observations("pairs", data)
    assert a.keys() == b.keys()
    dist = {h: compare(v, b[h]) for h, v in a.items()}
    report = dict(four=one, pairs=two, cross=dist)
    print(report)
    assert max(*dist.values(), one["max_repeat_deviation"], two["max_repeat_deviation"]) <= 1e-5
    save("preflight/comparison.json", report)


def scored(r, e, a, b2):
    v, _ = public(r, e["variant"])
    aux = []
    for wire, k in zip(v["wire_ids"], v["fields"]):
        if wire == "x":
            continue
        role = r["roles"][k]
        aux.append(
            dict(
                k=k,
                wire=wire,
                gold=r["keys"][k],
                p=vector(a[wire]),
                relation=role["relation"],
                distance=role["distance"],
            )
        )
    nodes = r["trace"][0]
    parents = next(n["parents"] for n in nodes if n["key"] == "result")
    n_steps = len(nodes) - 2
    far = max((x["distance"] or 0 for x in r["graph"].values()), default=0)
    item = {
        k: r[k]
        for k in ("id", "kind", "cluster", "family", "generator", "level", "depth", "noise", "split")
    }
    return dict(
        **item,
        b2=b2,
        variant=e["variant"],
        tokens=e["tokens"],
        state_tokens=e["state_tokens"],
        body=e["body"],
        far_distance=far if far >= 2 else None,
        n_direct=len(parents),
        n_intermediate=n_steps,
        branching=any(len(n["parents"]) > 1 for n in nodes),
        distance=aux[0]["distance"] if len(aux) == 1 else None,
        gold=r["keys"]["x"],
        p=vector(a["x"]),
        aux=aux,
    )


def execute(stage, data):
    names = ["pilot", "dev", "core", "native", "graph", "twins", "naming"]
    stop = {"pilot": 1, "development": 2, "core": 3, "final": len(names)}[stage]
    names = names[:stop]
    stats = []
    answers = {}
    mapping = {}
    selected = set()
    for name in names:
        result, entries, report = observations(name, data)
        assert report["max_repeat_deviation"] <= 1e-5
        assert not answers.keys() & result.keys()
        answers.update(result)
        stats.append(report)
        if name == "graph":
            selected.update(e["id"] for e in entries)
        for e in entries:
            assert e["body"] in answers
            if "alias_of" in e:
                v, b = public(data[e["id"]], e["variant"])
                assert digest(packed(b)) == e["body"]
                assert v["encoded"]["sha256"] == e["input_sha"]
            k = (e["id"], e["variant"])
            if k in mapping:
                assert mapping[k]["body"] == e["body"]
            mapping[k] = e
    out = Path("derived")
    out.mkdir(exist_ok=True)
    rows = (scored(data[i], e, answers[e["body"]], i in selected) for (i, v), e in mapping.items())
    stream(out / "scored.jsonl.gz", rows)
    summary = dict(
        blocks=stats, alias_cells=len(mapping), requests=len(answers), b2_primaries=len(selected)
    )
    save(out / f"audit_{stage}.json", summary)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["qualification", "pilot", "development", "core", "final"])
    a = p.parse_args()
    data = corpus(a.stage not in ("core", "final"))
    preflight(data)
    if a.stage != "qualification":
        execute(a.stage, data)
