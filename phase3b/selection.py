"""Offline projection and input accounting. Run from phase3b."""

import argparse
import gzip, hashlib, json, random, struct, sys, os
from pathlib import Path

sys.path.insert(0, str(Path("../phase3").resolve()))
from adapters import systemone
from schemas.encoding import Encoder

ORDER = ("first", "last")


def both(*cs):
    return [f"{c}.{p}" for c in cs for p in ORDER]


CORE = ["S0.solo", *both("S1.common", "S5.common")]
NATIVE = both("S1", "S5", "S9-S1", "S9-S5")
MORE = both("S2.common", "S4.common", "S8.common", "S2", "S4", "S8", "S3", "S9-S3", "S6", "S7")
SPLITS = ["development", "new_instances", "new_structures"]


def packed(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(s):
    return hashlib.sha256(s).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def save(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def stream(path, rows):
    with (
        Path(path).open("wb") as o,
        gzip.GzipFile(fileobj=o, filename="", mode="wb", mtime=0, compresslevel=6) as z,
    ):
        for x in rows:
            z.write(packed(x) + b"\n")


def read(path):
    with gzip.open(path, "rt") as f:
        yield from map(json.loads, f)


def corpus(development=False):
    data = {}
    for s in SPLITS[:1] if development else SPLITS:
        for suffix in ("", "_controls"):
            for r in map(
                json.loads, Path(f"../phase3/canonical/{s}{suffix}.jsonl").read_text().splitlines()
            ):
                assert r["version"] == "1.0.0" and r["validation"] == "passed" and r["split"] == s
                data[r["id"]] = r
    return data


def pick(rows, key):
    return min(rows, key=lambda r: digest((key + r["id"]).encode()))


def pilot_ids(data):
    # Six per family, distinct generators, two per level. Include the shortest and longest.
    prim = [r for r in data.values() if r["kind"] == "primary" and r["split"] == "development"]
    extreme = [
        min(prim, key=lambda r: min(v["encoded"]["total"] for v in r["schemas"])),
        max(prim, key=lambda r: max(v["encoded"]["total"] for v in r["schemas"])),
    ]
    selected = []
    for family in "ABCDEF":
        chosen = [r for r in extreme if r["family"] == family]
        for level in range(1, 4):
            for _ in range(2 - sum(r["level"] == level for r in chosen)):
                pool = [
                    r
                    for r in prim
                    if r["family"] == family
                    and r["level"] == level
                    and r["generator"] not in {x["generator"] for x in chosen}
                ]
                chosen.append(pick(pool, "pilot-wo-replacement-36"))
        selected.extend(r["id"] for r in chosen)
    assert len(set(selected)) == 36
    return selected


def variants(r):
    return {v["id"]: v for v in r["schemas"]}


def public(r, name):
    diagnostic = name in ("rules", "empty", "negative")
    v = variants(r)["S0.solo" if diagnostic else name]
    body = systemone(r, v)
    assert list(body) == ["state", "questions"] and list(body["questions"]) == v["wire_ids"]
    assert r["observation"] == body["state"]
    assert body["questions"]["x"] == systemone(r, "S0.solo")["questions"]["x"]
    for (k, q), field in zip(body["questions"].items(), v["fields"]):
        f = r["fields"][field]
        assert q == dict(
            type="choice",
            instructions=f["question"] + (v.get("auxiliary_suffix", "") if k == "y" else ""),
            criteria=f["choices"],
        )
        assert list(q["criteria"]) == list("ABCD") and len(set(q["criteria"].values())) == 4
        assert r["keys"][field] in q["criteria"]
    if diagnostic:
        if name == "negative":
            body["state"] = " word" * 5000
        elif name == "rules":
            body["state"] = r["observation"].split("\nApply the rules separately")[0]
        else:
            body["state"] = "[omitted]"
    return v, body


def ints(tokens):
    return struct.pack(f"<{len(tokens)}I", *tokens)


def fnv(tokens):
    h = 14695981039346656037
    for b in ints(tokens):
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def account(enc, r, name):
    v, b = public(r, name)
    e = enc.model.encode_record(enc.tokens, b, max_length=16384)
    state = enc.tokens(b["state"]).input_ids
    assert tuple(enc.prefix + state) == e.input_ids[: len(enc.prefix) + len(state)]
    assert [q.question_id for q in e.questions] == v["wire_ids"]
    n = len(e.input_ids)
    assert n <= 4096 or name == "negative" and n > 4096
    assert len(e.questions) <= 95 and len(e.questions) * 4 <= 192
    spans = []
    for q in e.questions:
        assert list(q.option_ids) == list("ABCD")
        spans.extend([q.question_span, *q.option_spans])
    t_sha = digest(ints(e.input_ids))
    if name == v["id"]:
        a = v["encoded"]
        assert a["total"] == n and a["state"] == len(state) and a["sha256"] == t_sha
        i = v["wire_ids"].index("x") * 5
        assert [list(p) for p in spans[i : i + 5]] == a["anchor"]
    info = dict(
        id=r["id"],
        variant=name,
        body=digest(packed(b)),
        tokens=n,
        fields=len(e.questions),
        input_sha=t_sha,
        token_hash=fnv(e.input_ids),
        state_hash=fnv(state),
        state_tokens=len(state),
        spans=spans,
    )
    return info, b


def initial(data):
    ids = pilot_ids(data)
    cap = sorted([(v["encoded"]["total"], i, v["id"]) for i in ids for v in data[i]["schemas"]])
    short, median, longest = [cap[j] for j in (0, len(cap) // 2, -1)]
    probes = [(i, v) for n, i, v in (short, median, longest)]
    probes += [(longest[1], "S6.first"), (median[1], "S1.common.last"), (short[1], "S5.common.first")]
    pre = [*probes, probes[0], (short[1], "negative")]
    pilot = [(i, v) for i in ids for v in CORE]
    # Same contrast on a multi-field subset and a guaranteed order alias.
    for i in ids:
        if data[i]["level"] == 3:
            pilot.extend((i, v) for v in ["S3.first", "S3.last"] if v in variants(data[i]))
    dup = next(
        (i, v["id"], v["duplicate_of"])
        for i in ids
        for v in data[i]["schemas"]
        if "duplicate_of" in v and v["condition"] in ("S6", "S7", "S3")
    )
    pilot.extend([(dup[0], dup[1]), (dup[0], dup[2])])
    for i in ids:
        pilot.extend([(i, "rules"), (i, "empty")])
    return {"four": pre, "pairs": pre, "pilot": list(dict.fromkeys(pilot))}


def registration(data):
    from design import blocks

    return blocks(data, initial(data))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["preflight", "development", "lock"])
    p.add_argument(
        "--dest", type=Path, required=True, help="Path to stage disposable projected request files"
    )
    p.add_argument("--manifest", type=Path, default=Path("manifest"))
    args = p.parse_args()
    enc = Encoder(os.environ["CLEF_ENCODER"])
    data = corpus(args.mode != "lock")
    blocks = initial(data)
    if args.mode != "preflight":
        from design import blocks as plan

        blocks = plan(data, blocks)
    seen = {}
    args.dest.mkdir(exist_ok=True, parents=True)
    args.manifest.mkdir(exist_ok=True, parents=True)
    for name, pairs in blocks.items():
        entries = []
        jobs = []
        for i, v in pairs:
            a, b = account(enc, data[i], v)
            h = a["body"]
            if name in ("four", "pairs"):
                jobs.append({**a, "record": b})
            elif h not in seen:
                jobs.append({**a, "record": b})
                seen[h] = (name, i, v)
            else:
                a["alias_of"] = seen[h]
            entries.append(a)
        if name not in ("four", "pairs"):
            random.Random("III-B/4619/" + name).shuffle(jobs)
        for j, x in enumerate(jobs):
            x["index"] = j
        file = args.dest / f"{name}.jsonl.gz"
        stream(file, jobs)
        m = args.manifest / f"{name}.jsonl.gz"
        stream(m, entries)
        meta = dict(
            block=name,
            aliases=len(entries),
            jobs=len(jobs),
            manifest=sha(m),
            projection=sha(file),
            n_tokens=sum(j["tokens"] for j in jobs),
            max_tokens=max(j["tokens"] for j in jobs),
            max_questions=max(j["fields"] for j in jobs),
        )
        save(args.manifest / f"{name}.json", meta)
        print(name, len(entries), len(jobs), meta["max_tokens"], meta["max_questions"], flush=True)


if __name__ == "__main__":
    main()
