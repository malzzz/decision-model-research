"""Construct signed-off graph contrasts. All matching uses the input alone."""

from random import Random
import string
from .alignment import align

STAMPS = ["star", "moon", "sun", "leaf"]
LETTERS = "ABCD"


def graph(nodes):
    depth = {}
    by_key = {}
    for n in nodes:
        k = n["key"]
        parents = n["parents"]
        assert k not in by_key and len(set(parents)) == len(parents)
        assert set(parents) <= depth.keys()
        depth[k] = 1 + max((depth[p] for p in parents), default=0)
        by_key[k] = n
    dist = {"result": 0}
    for k in reversed(by_key):
        if k == "topic":
            assert k not in dist and not by_key[k]["parents"]
            continue
        assert k in dist, (k, dist)
        for p in by_key[k]["parents"]:
            dist[p] = min(dist.get(p, len(nodes)), dist[k] + 1)
    assert "topic" in by_key and "result" in by_key
    return by_key, depth, dist


def shuffled(seed, key, options, answer=None, slot=None):
    choices = sorted(options)
    rng = Random(f"{seed}/order/{key}")
    rng.shuffle(choices)
    if slot is not None:
        j = choices.index(answer)
        choices[j], choices[slot] = choices[slot], choices[j]
    return dict(zip(LETTERS, choices, strict=True))


def assemble(row, encoder, slot, reference=None):
    seed = row["seed"]
    left, right = row["trace"]
    nodes, depth, dist = graph(left)
    other, d2, _ = graph(right)
    ancestors = [k for k in nodes if k not in ("result", "topic")]
    row["depth"] = depth["result"]
    row["graph"] = {k: dict(depth=depth[k], distance=dist.get(k)) for k in nodes}
    fields, keys, annotations = {}, {}, {}

    def add(k, field, answer, relation, case=None, source=None):
        assert k not in fields and len(set(field["choices"].values())) == 4
        if reference is not None:
            assert field == reference["fields"][k], (row["id"], k, field, reference["fields"][k])
        fields[k] = field
        (keys[k],) = [letter for letter, meaning in field["choices"].items() if answer == meaning]
        annotations[k] = dict(
            relation=relation,
            case=case,
            node=source,
            distance=dist.get(source) if case == 0 and relation != "paraphrase" else None,
            depth=(depth if case == 0 else d2).get(source, 1),
        )

    def field(key, n, index, relation, text=None):
        choices = shuffled(seed, key, n["options"], n["answer"], slot if key == "x" else None)
        if reference is not None:
            choices = reference["fields"][key]["choices"]
            assert set(choices.values()) == set(n["options"])
        label = row["labels"][index]
        question = f"Case {label} — {text or n['question']}"
        add(key, dict(question=question, choices=choices), n["answer"], relation, index, n["key"])

    field("x", nodes["result"], 0, "anchor")
    field("related", nodes["topic"], 0, "shared-input sibling")
    field("independent", other["result"], 1, "independent branch")
    field("again", nodes["result"], 0, "paraphrase", row["paraphrase"])
    assert fields["x"]["question"] != fields["again"]["question"]
    for k in ancestors:
        field(k, nodes[k], 0, "immediate ancestor" if dist[k] == 1 else "distant ancestor")
    rng = Random(f"{seed}/schema")
    sets = {"S0": [], "S4": ["related"], "S5": ["independent"], "S8": ["again"]}
    na = {}
    if ancestors:
        sets["S1"] = [rng.choice([k for k in ancestors if dist[k] == 1])]
        sets["S3"] = rng.sample(ancestors, len(ancestors))
    else:
        na.update(S1="no prerequisite", S3="no prerequisite")
    if max(dist.values()) >= 2:
        sets["S2"] = [rng.choice([k for k in ancestors if dist[k] == max(dist.values())])]
    else:
        na["S2"] = "no ancestor beyond one edge"
    if any(nodes[k]["parents"] for k in ancestors):
        sets["S6"] = ancestors
        sets["S7"] = ancestors[::-1]
    else:
        na["S6"] = na["S7"] = "no ordered pair of intermediates"
    # Assign opaque IDs to graph nodes once. Single auxiliaries always use
    # y, even if their node is called something else in a longer schema.
    ids = dict(zip(rng.sample(ancestors, len(ancestors)), string.ascii_lowercase.replace("x", "")))
    assert len(ids) == len(ancestors)
    variants = []
    seen = {}

    def emit(name, position, links, matched=None, tail=None):
        v = dict(
            id=f"{name}.{position}",
            condition=name[:2],
            position=position,
            fields=[k for _, k in links],
            wire_ids=[i for i, _ in links],
        )
        assert len(set(v["wire_ids"])) == len(links)
        if tail:
            v["auxiliary_suffix"] = tail
        enc = encoder.measure(row, v)
        v["encoded"] = enc
        if enc["sha256"] in seen:
            v["duplicate_of"] = seen[enc["sha256"]]
        else:
            seen[enc["sha256"]] = v["id"]
        if matched:
            ref = matched["encoded"]
            v.update(
                matched_to=matched["id"],
                delta_tokens=enc["total"] - ref["total"],
                spans_equal=enc["anchor"] == ref["anchor"],
            )
        variants.append(v)
        return v

    row.update(fields=fields, keys=keys, roles=annotations, schemas=variants, inapplicable=na)
    emit("S0", "solo", [("x", "x")])
    for condition, aux in sorted(sets.items()):
        if not aux:
            continue
        probes = []
        controls = []
        for j, k in enumerate(aux):
            wire = "y" if len(aux) == 1 else ids[k]
            probes.append((wire, k))
            stamp = j + 1
            name = f"control_{condition}_{stamp}"
            choices = shuffled(seed, f"stamp_{stamp}", STAMPS)
            item = encoder.stamp(stamp, fields[k], choices)
            add(name, item, row["state"]["stamps"][j], "computationally irrelevant node")
            controls.append((wire, name))
        for place in ["first", "last"]:

            def order(a):
                return [("x", "x")] + a if place == "first" else a + [("x", "x")]

            original = emit(condition, place, order(probes))
            emit("S9-" + condition, place, order(controls), original)
    if "S6" in sets:
        for pos in ["first", "last"]:
            f, b = (next(v for v in variants if v["id"] == c + "." + pos) for c in ["S6", "S7"])
            for metric in ("total", "anchor"):
                assert f["encoded"][metric] == b["encoded"][metric], (f, b)
    align(encoder, fields, sets, emit)
    row["validation"] = "passed"
    return row
