"""Independent computations from visible inputs only."""

import functools


@functools.lru_cache(maxsize=4096)
def _reduce(word):
    # Explore ALL deletion orders on small blocks and check confluence.
    reductions = {
        _reduce(word[:i] + word[i + 2 :])
        for i, (a, b) in enumerate(zip(word, word[1:]))
        if a[1] == b[1] and a[0] != b[0]
    }
    if not reductions:
        return word
    assert len(reductions) == 1
    return next(iter(reductions))


def _word(data):
    inverse_table = {"+A": [3, 0, 1, 2], "-A": [1, 2, 3, 0], "+B": [1, 3, 0, 2], "-B": [2, 0, 3, 1]}
    out = {}
    chain = []
    for i, block in enumerate(data["blocks"], 1):
        symbols = tuple(s for s in block if not s.startswith("~"))
        assert len(symbols) % 2 and set(symbols) <= inverse_table.keys()
        sym = out[f"s{i}"] = _reduce(symbols)[0]
        chain.append(inverse_table[sym])
        images = []
        for dest in range(4):
            y = dest
            for preimage in reversed(chain):
                y = preimage[y]
            if y == data["start"]:
                images.append(dest)
        (out[f"x{i}"],) = images
    out["result"] = out.pop(f"x{len(chain)}")
    out["topic"] = "".join(map("".join, data["blocks"])).count("A") % 4
    return out


def _grid(data):
    out = {}
    active = "".join(x for x in data["path"] if len(x) == 1)
    legs = active.split("S")
    for i in range(1, len(legs) + 1):

        def coord(axis):
            shift = 0
            for leg in reversed(legs[:i]):
                plus, minus = ["DU", "RL"][axis]
                shift += leg.count(plus) - leg.count(minus)
                axis ^= 1
            return (data["start"][1 - axis] + shift) % 4

        out[f"r{i}"] = coord(0)
        out[f"c{i}"] = coord(1)
    out["result"] = ("bottom" if out[f"r{i}"] >= 2 else "top") + (
        " right" if out[f"c{i}"] >= 2 else " left"
    )
    out["topic"] = "".join(data["path"]).count("R") % 4
    return out


_oracles = {}


def check(g, case):
    if g in _oracles:
        return _oracles[g](case)
    return {"A01": _word, "A02": _grid}[g](case)


def _relay(c):
    labels = set("KMTZ")
    out = {}
    relations = []
    for i, page in enumerate(c["pages"], 1):
        assert page.keys() == labels and set(page.values()) <= labels
        relations.append({y: {x for x, v in page.items() if v == y} for y in labels})
        possible = []
        for end in labels:
            src = {end}
            for preimage in reversed(relations):
                src = {x for y in src for x in preimage[y]}
            if c["root"] in src:
                possible.append(end)
        (out[f"h{i}"],) = possible
    found = [
        (tag, glyph)
        for key, tag in c["tag"].items()
        for k, glyph in c["seal"].items()
        if key == possible[0] and tag == k
    ]
    ((out["tag"], out["result"]),) = found
    out["topic"] = sum(len(rel["K"]) for rel in relations) % 4
    return out


def activation_times(c):
    from heapq import heappop, heappush

    times = {}
    todo = [(0, k) for k, v in c["initial"].items() if v == 4]
    assert todo == [(0, "root")]
    while todo:
        when, key = heappop(todo)
        if key in times:
            continue
        times[key] = when
        for x, y in c["edges"]:
            if x == key:
                heappush(todo, (when + 4 - c["initial"][y], y))
    assert all(k.startswith("D") for k in c["initial"].keys() - times.keys())
    return times


def _closure(c):
    times = activation_times(c)
    out = {k: v % 4 for k, v in times.items() if v}
    out["result"] = c["carry"][out["Z"]]
    out["topic"] = sum(1 for v in c["initial"].values() if not v) % 4
    return out


_oracles.update(A03=_relay, A04=_closure)


def _merge(c):
    from graphlib import TopologicalSorter

    tables = {"sum": ["ABCD", "BCDA", "CDAB", "DABC"], "xor": ["ABCD", "BADC", "CDAB", "DCBA"]}
    values = dict(c["leaves"])
    order = list(TopologicalSorter({k: ps for k, (_, ps) in c["gates"].items()}).static_order())
    needed = {"root"}
    for name in reversed(order):
        if name in needed and name in c["gates"]:
            needed.update(c["gates"][name][1])
    for name in order:
        if name in values:
            continue
        op, src = c["gates"][name]
        symbol = values[src[-1]]
        for child in reversed(src[:-1]):
            symbol = tables[op]["ABCD".index(values[child])]["ABCD".index(symbol)]
        values[name] = symbol
    result = {k: values[k] for k in needed if k in c["gates"]}
    result["result"] = result.pop("root")
    result["topic"] = [entry[0] for entry in c["gates"].values()].count("sum") % 4
    return result


_oracles["A05"] = _merge


def times(c):
    tasks = c["tasks"]
    paths = []
    pending = [("M",)]
    while pending:
        path = pending.pop()
        parents = tasks[path[0]][1]
        if not parents:
            paths.append(path)
        for p in parents:
            assert p not in path
            pending.append((p,) + path)

    def length(path):
        return sum(tasks[t][0] for t in path)

    deadline = max(map(length, paths))
    out = {}
    for k in tasks:
        if not tasks[k][1]:
            continue
        prefixes, suffixes = [], []
        for path in paths:
            if k in path:
                split = path.index(k)
                prefixes.append(length(path[: split + 1]))
                if "U1" in path[: split + 1]:
                    suffixes.append(length(path[split:]))
        out[f"ef{k}"] = max(prefixes)
        if suffixes:
            out[f"ls{k}"] = deadline - max(suffixes)
    out["early"] = out["efU1"] - tasks["U1"][0]
    out["result"] = deadline - max(length(p) for p in paths if "U1" in p)
    assert out["result"] == out["lsU1"] - out["early"] >= 0
    return out


def _schedule(c):
    out = {k: v % 4 for k, v in times(c).items()}
    out["topic"] = [x[0] for x in c["tasks"].values()].count(1) % 4
    return out


_oracles["A06"] = _schedule


def _tree(c):
    # In F5*, 2^0,2^1,2^2,2^3. Negation adds two to the exponent.
    residues = (1, 2, 4, 3)
    good = []
    for guess in residues:
        values = {}

        def visit(tree, path):
            if not isinstance(tree, list):
                return residues.index(guess if tree == "X" else tree)
            op, left, right = tree
            a = visit(left, path + "L")
            b = visit(right, path + "R")
            exp = {"mul": a + b, "div": a - b, "neg": a + b + 2, "pow": 3 * a + b}[op] % 4
            if path:
                values[path] = residues[exp]
            return exp

        if residues[visit(c["tree"], "")] == c["target"]:
            good.append(dict(values, result=guess))
    (result,) = good
    result["topic"] = str(c["tree"]).count("'div'") % 4
    return result


_oracles["A07"] = _tree


def reductions(c):
    import re

    patterns = [(re.compile(p.replace("?", ".")), r) for p, r in c["rules"]]
    word = c["seed"]
    for i in range(1, len(word)):
        matches = [
            (m.start(), rank, repl) for rank, (p, repl) in enumerate(patterns) if (m := p.search(word))
        ]
        assert matches
        _, rank, repl = min(matches)
        word = patterns[rank][0].sub(repl, word, count=1)
        yield repl, word
    assert len(word) == 1


def _rewrite(c):
    trace = list(reductions(c))
    out = {f"r{i}": v for i, (v, w) in enumerate(trace[:-1], 1)}
    out["result"] = trace[-1][1]
    out["topic"] = sum(x == "A" for x in c["seed"]) % 4
    return out


_oracles["A08"] = _rewrite


def _seals(c):
    from itertools import product

    pins = {}
    links = []
    for op, a, b, t in c["seals"]:
        if op == "pin":
            (pins[a],) = [x for x in range(4) if (3 * x - t) % 4 == 0]
        else:
            links.append((a, b, 1 if op == "+" else -1, t))
    active = {k for a, b, _, _ in links for k in (a, b)}
    unknown = sorted(active - pins.keys())
    valid = []
    for candidate in product(range(4), repeat=len(unknown)):
        vals = pins | dict(zip(unknown, candidate))
        if all((vals[a] + sign * vals[b] - t) % 4 == 0 for a, b, sign, t in links):
            valid.append(vals)
    (sol,) = valid
    out = {k: sol[k] for k in active}
    out["result"] = out.pop(c["target"])
    out["topic"] = [s for _, _, s, _ in links].count(-1) % 4
    return out


def spread_facts(c):
    values = [w for name, w in c["items"] if name not in c["exempt"]]
    g = c["groups"]

    def partition(i, bins):
        if len(bins) + len(values) - i < g:
            return
        if i == len(values):
            if len(bins) == g:
                yield sum(max(b) - min(b) for b in bins)
            return
        if len(bins) < g:
            yield from partition(i + 1, bins + [[values[i]]])
        for bucket in bins:
            bucket.append(values[i])
            yield from partition(i + 1, bins)
            bucket.pop()

    low, high = min(values), max(values)
    gaps = [min(y for y in values if y > x) - x for x in set(values) if x < high]
    gaps += [0] * (len(values) - len(set(values)))
    out = dict(low=low, high=high, span=high - low, result=min(partition(0, [])))
    for j in range(g - 1):
        out[f"gap{j + 1}"] = max(gaps)
        gaps.remove(max(gaps))
    return out


def _spread(c):
    out = {k: x % 4 for k, x in spread_facts(c).items()}
    out["topic"] = sum(w & 1 for _, w in c["items"]) % 4
    return out


_oracles.update(A09=_seals, A10=_spread)
