"""Jointly useful memories. Provenance and differences from local proposals in info."""

from copy import deepcopy
from functools import lru_cache
from itertools import combinations, product
from common import node

info = {
    "E01": dict(
        name="Conditional custody witnesses",
        source="E01.json",
        status="repaired",
        review="Qwen4 design 1. Retain its same-node seal/time join and redundant proofs. "
        "Fixed early positives and accidental filler matches biased the proposed set answer. "
        "Use two target seals, match same-node and in-window marginals by pair swaps, "
        "allow simultaneous scans explicitly, and count witnesses per seal as actual inputs.",
        validation="Index sealed times by seal and node, then range-read from each opening. "
        "Compare every minimal scan pair and the entire key.",
        difficulty="One to three candidate pairs per seal, windows 3 to 1, separate decoy scans.",
    ),
    "E02": dict(
        name="Essential deposit memory",
        source="E01.json",
        status="repaired",
        review="Qwen4 design 2. Retain contribution filter, strict threshold, finite logs and "
        "redundant proofs. I1 always passed the draft. Noise could be valid. Ask instead "
        "which minimal proofs need one marked deposit. Astra added subset sums, the "
        "four membership classes, and exhaustive proof annotation. Sample a proof class uniformly first.",
        validation="Brute force every subset of the target item and test deletion of each member. "
        "Reconcile every minimal set with the reference and independently recompute gaps.",
        difficulty="Two to four other confirmed deposits, larger thresholds, independent decoy budget.",
    ),
}
_NODES = ["A", "B", "C", "D"]
_TAGS = ["hold", "alert", "flag", "review"]
_ITEMS = ["I1", "I2", "I3", "I4"]
_MEMBERSHIP = ["every proof", "some but not every proof", "no proof contains it", "no proof exists"]

_RULES = {
    "E01": "Each archived scan is [node,seal,time,status,tag]. Times are integers. Ignore tags and "
    "row order. For each of S1 and S2 there is one open scan. A sealed scan witnesses a breach "
    "if it has the same node and seal as that open scan and its time is in the inclusive interval "
    "[open time minus window, open time]. Equal times count. Any witness breaches that seal. "
    "Select the exact set of breached seals among S1 and S2.",
    "E02": "Archived logs are [item,kind,state,channel,amount,tag]. Row numbers start at 1. Use the "
    "item on the marked row. Only confirmed deposits by wire or card for that item contribute. "
    "Tags have no effect. A proof is an inclusion-minimal set of rows whose contributing amounts "
    "sum strictly above the threshold. Removing any member must destroy the proof. Count different "
    "row sets separately even if amounts coincide. If none exists choose 'no proof exists'. "
    "The other three classes require at least one proof.",
}
_ALT = {
    "E01": "Among S1 and S2, which seals have at least one qualifying pair of scans?",
    "E02": "Across the minimal sets proving that the marked item's limit was exceeded, how essential is the marked row?",
}


def rules(g):
    return _RULES[g]


def paraphrase(g, case):
    return _ALT[g]


@lru_cache(None)
def _amounts(level):
    # Uniform amounts gave only ~5% zero-membership proofs at level 3.
    # Partition the small amount domain by the two feasibility predicates.
    # Unlike the reference solver, directly enumerate subsets which the mark tips over.
    threshold = 3 + 2 * level
    groups = {(a, b): [] for a in (False, True) for b in (False, True)}
    for other in product(range(1, 5), repeat=level + 1):
        # A partial sum can fall short by at most four units if total >= threshold-3
        # and each next increment is at most four. This gives the gap an exact domain.
        if sum(other) < threshold - 3:
            continue
        sums = [sum(sub) for n in range(len(other) + 1) for sub in combinations(other, n)]
        for amount in range(1, 5):
            pivotal = any(s <= threshold < s + amount for s in sums)
            groups[pivotal, sum(other) > threshold].append((amount, other))
    assert all(groups.values())
    return list(groups.values())


_extra = {}


def make(g, rng, level, noise):
    if g in _extra:
        return _extra[g][0](rng, level, noise)
    tag = lambda: rng.choice(_TAGS)
    if g == "E01":
        w = 4 - level
        rows = []
        for seal in ("S1", "S2"):
            site, other = rng.sample(_NODES, 2)
            t = rng.randint(10, 29)
            rows.append([site, seal, t, "open", tag()])
            matches = rng.randint(1, level) if rng.randrange(2) else 0
            for j in range(level):
                early, late = (other, site) if j < matches else (site, other)
                rows.append([early, seal, t - w - rng.randint(1, 4), "sealed", tag()])
                rows.append([late, seal, t - rng.randint(0, w), "sealed", tag()])
        for _ in range(2 * noise):
            rows.append(
                [
                    rng.choice(_NODES),
                    rng.choice(["S3", "S4"]),
                    rng.randint(6, 29),
                    rng.choice(["sealed", "open"]),
                    tag(),
                ]
            )
        rng.shuffle(rows)
        return dict(window=w, scans=rows)
    if g == "E02":
        target = rng.choice(_ITEMS)

        def deposit(item, amount):
            return [item, "deposit", "confirmed", rng.choice(["wire", "card"]), amount, tag()]

        amount, amounts = rng.choice(rng.choice(_amounts(level)))
        marked = deposit(target, amount)
        threshold = 3 + 2 * level
        logs = [marked] + [deposit(target, a) for a in amounts]
        for _ in range(2 + noise * 2):
            row = deposit(target, rng.randint(1, 4))
            k = rng.randrange(4)
            row[k] = [rng.choice([i for i in _ITEMS if i != target]), "withdraw", "pending", "cash"][k]
            logs.append(row)
        rng.shuffle(logs)
        return dict(
            threshold=threshold, marked=next(i for i, l in enumerate(logs, 1) if l is marked), logs=logs
        )
    raise KeyError(g)


def _custody(c):
    graph, proofs, breaches = [], {}, []
    for seal in ("S1", "S2"):
        [(j, opening)] = [(i, x) for i, x in enumerate(c["scans"], 1) if x[1] == seal and x[3] == "open"]
        site = opening[0]
        graph.append(
            node("site" + seal, f"At which node was the {seal} open scan recorded?", _NODES, site)
        )
        pairs = [
            [i, j]
            for i, a in enumerate(c["scans"], 1)
            if a[3] == "sealed"
            and a[1] == seal
            and a[0] == site
            and 0 <= opening[2] - a[2] <= c["window"]
        ]
        proofs[seal] = pairs
        count = len(pairs)
        graph.append(
            node(
                "count" + seal,
                f"How many sealed scans witness a breach of {seal}?",
                range(4),
                count,
                ["site" + seal],
            )
        )
        if count:
            breaches.append(seal)
    answer = " and ".join(breaches) or "neither"
    graph.append(
        node(
            "result",
            "Which of the two monitored seals were breached?",
            ["neither", "S1", "S2", "S1 and S2"],
            answer,
            ["countS1", "countS2"],
            value=dict(answer=answer, witnesses=proofs),
        )
    )
    graph.append(node("topic", "Which tag accompanies the first listed scan?", _TAGS, c["scans"][0][-1]))
    return graph


def _deposits(c):
    t, mark, rows = c["threshold"], c["marked"], c["logs"]
    target, *_, amount, _ = rows[mark - 1]
    eligible = {
        i: a
        for i, (item, kind, state, channel, a, _) in enumerate(rows, 1)
        if item == target and kind == "deposit" and state == "confirmed" and channel in ("wire", "card")
    }
    assert eligible[mark] == amount and 1 <= amount <= 4
    others = [i for i in eligible if i != mark]
    # A minimal proof includes the marked row iff some losing subset becomes a winner by adding it.
    reachable = {0}
    for i in others:
        reachable |= {s + eligible[i] for s in reachable}
    gap = t + 1 - max(s for s in reachable if s <= t)
    total = max(reachable)
    if total > t:
        label = _MEMBERSHIP[1 if gap <= amount else 2]
    else:
        label = _MEMBERSHIP[0 if gap <= amount else 3]
    proofs = []
    for k in range(1, len(eligible) + 1):
        for ids in combinations(eligible, k):
            if sum(eligible[i] for i in ids) > t and not any(set(s).issubset(ids) for s in proofs):
                proofs.append(list(ids))
    return [
        node("item", "Which item does the marked row concern?", _ITEMS, target),
        node("amount", "What amount does the marked row contribute?", range(1, 5), amount),
        node(
            "total",
            "Where is the total contribution excluding the marked row relative to threshold T?",
            ["below T-1", "T-1", "T", "above T"],
            "above T" if total > t else "T" if total == t else "T-1" if total == t - 1 else "below T-1",
            ["item"],
            value=total,
        ),
        node(
            "gap",
            "Excluding the marked row, how many units short of exceeding the limit is the largest "
            "attainable contribution at or below the threshold?",
            range(1, 5),
            gap,
            ["item"],
            value=gap,
        ),
        node(
            "result",
            "Which description fits membership of the marked row in the set of proofs?",
            _MEMBERSHIP,
            label,
            ["amount", "total", "gap"],
            value=dict(answer=label, proofs=proofs),
        ),
        node(
            "topic",
            "What tag is on the first listed deposit, regardless of eligibility?",
            _TAGS,
            next(r[-1] for r in rows if r[1] == "deposit"),
        ),
    ]


def solve(g, case):
    if g in _extra:
        return _extra[g][1](case)
    return {"E01": _custody, "E02": _deposits}[g](case)


def mutate(g, case):
    if g in _extra:

        def result(c):
            return next(n["answer"] for n in solve(g, c) if n["key"] == "result")

        original = result(case)
        for path, value in _extra[g][2](case):
            twin = deepcopy(case)
            dest = twin
            for key in path[:-1]:
                dest = dest[key]
            dest[path[-1]] = value
            if result(twin) != original:
                return twin
        return None

    def answer(c):
        return next(n["answer"] for n in solve(g, c) if n["key"] == "result")

    base = answer(case)
    if g == "E01":
        edits = [
            ("scans", j, 0, site)
            for j, r in enumerate(case["scans"])
            if r[3] == "open" and r[1] == "S1"
            for site in _NODES
        ]
    else:
        edits = [("logs", j, 4, a) for j in range(len(case["logs"])) for a in range(1, 5)]
    for key, j, col, new in edits:
        twin = deepcopy(case)
        twin[key][j][col] = new
        if g == "E02":
            mark, logs = twin["marked"], twin["logs"]
            item = logs[mark - 1][0]
            if (
                sum(
                    l[4]
                    for ix, l in enumerate(logs, 1)
                    if ix != mark and l[:3] == [item, "deposit", "confirmed"] and l[3] != "cash"
                )
                < twin["threshold"] - 3
            ):
                continue
        if answer(twin) != base:
            return twin
    return None


# E03. Query the intersection of two sets of resolved subjects.
info["E03"] = dict(
    name="Relay closure across catalogues",
    source="E03.json",
    status="repaired",
    review="Qwen4 relay closure. Its query value was ignored and proof could be empty "
    "even without noise. Build two shuffled catalogues with one corroborated subject "
    "per attribute pair. Restore the inherited subject rule and require both sources.",
    validation="Propagate names outwards from origins, intersect the two independently resolved sets.",
    difficulty="One to three relays per matching note. Extra notes use near-match attributes.",
)
_NAMES = ["Ada", "Bea", "Cal", "Dev"]
_RULES["E03"] = (
    "Each catalogue has a stack of relay tables and an origin table. Notes are [attribute,card]. "
    "Select the two notes per catalogue matching its requested attribute exactly, in listed order. "
    "Starting at the note's card, each relay table in order maps the current card to the next. "
    "All tables have positions 1 through 4. The origin table maps the final card to a person. "
    "A subject is corroborated if at least one selected note in each catalogue resolves to that person."
)
_ALT["E03"] = "Whose identity is supported in both catalogues after resolving the matching notes?"


def _catalogues(rng, level, noise):
    names = rng.sample(_NAMES, 4)
    catalogs = {}
    for k, width in [("east", 1), ("west", 2)]:
        attrs = ["amber", "coral"]
        rng.shuffle(attrs)
        origins = rng.sample(_NAMES, 4)
        tables = [rng.sample(range(1, 5), 4) for _ in range(level)]
        notes = []
        for i, name in enumerate(names):
            pos = origins.index(name) + 1
            for table in reversed(tables):
                pos = table.index(pos) + 1
            notes.append([attrs[(i // width) % 2], pos])
        notes.extend([[rng.choice(["amber2", "corals"]), rng.randint(1, 4)] for _ in range(noise)])
        rng.shuffle(notes)
        catalogs[k] = dict(wanted=rng.choice(attrs), notes=notes, relays=tables, origins=origins)
    return catalogs


def _relay(c):
    graph, names, parents = [], [], []
    for k in ("east", "west"):
        rows = c[k]
        matched = [i for attr, i in rows["notes"] if attr == rows["wanted"]]
        for no, start in enumerate(matched, 1):
            who, prev, pos = f"{k}{no}", [], start
            for i, table in enumerate(rows["relays"], 1):
                pos = table[pos - 1]
                q = f"For matching note {no} in {k}, which card is reached after {i} relay step(s)?"
                key = who + "step" + str(i)
                graph.append(node(key, q, range(1, 5), pos, prev))
                prev = [key]
            name = rows["origins"][pos - 1]
            names.append(name)
            parents.append(who)
            graph.append(
                node(who, f"Who is the subject of matching note {no} in {k}?", _NAMES, name, prev)
            )
    [answer] = [name for name in names[:2] if name in names[2:]]
    graph.append(node("result", "Which person is corroborated?", _NAMES, answer, parents))
    graph.append(
        node("topic", "Who appears first in the west origin table?", _NAMES, c["west"]["origins"][0])
    )
    return graph


def _relay_edit(c):
    for k in ("east", "west"):
        yield [k, "wanted"], "amber" if c[k]["wanted"] == "coral" else "coral"


_extra["E03"] = _catalogues, _relay, _relay_edit

# E04. Gate mismatches activate payloads. Priority only applies after activation.
info["E04"] = dict(
    name="Gate joins",
    source="E03.json",
    status="repaired",
    review="Qwen4 gate join. Original could cite absent gates, ignored if_att, always chose "
    "the same payload and returned the first shuffled hit. Use the proposed conjunction, "
    "matched attributes and explicit ID priority. Add partial failures and no match.",
    validation="Recover passing gate IDs by anti-joining failures and reduce admissible IDs in order.",
    difficulty="One to three requirements per branch of each payload. Off-query decoy rows.",
)
_RULES["E04"] = (
    "Gate rows are [ID,entity,attribute,bit]. Payload rows are [ID,entity,attribute,left,right]. "
    "Each side lists one or more [gate ID,bit] requirements. A requirement passes if the cited gate has "
    "the payload's entity and attribute and a DIFFERENT bit. A side passes only if all its requirements "
    "pass. Consider only payloads with the requested entity and attribute. Among those passing both "
    "sides choose the smallest ID. If there is no such payload, choose none."
)
_ALT["E04"] = "Which queried payload wins the priority rule after checking every required gate?"
_SIDES = ["neither", "left only", "right only", "both"]


def _gates(rng, level, noise):
    target, attr = rng.choice(_NAMES), rng.choice(["tint", "gauge"])
    gates = [[j, target, attr, rng.randrange(2)] for j in range(1, 7)]
    gates += [
        [7, target, "tint" if attr == "gauge" else "gauge", rng.randrange(2)],
        [8, rng.choice([x for x in _NAMES if x != target]), attr, rng.randrange(2)],
    ]

    def side(pass_all):
        pairs = [[j, 1 - gates[j - 1][3]] for j in rng.sample(range(1, 7), level)]
        if not pass_all:
            pair = rng.choice(pairs)
            if rng.randrange(2):
                pair[0] = rng.choice([7, 8])
            else:
                pair[1] ^= 1
        return pairs

    payloads = []
    winner = rng.randrange(1, 5)
    for j in range(1, 4):
        mask = rng.randrange(3) if j < winner else 3 if j == winner else rng.randrange(4)
        payloads.append([j, target, attr, side(mask & 1), side(mask & 2)])
    for i in range(noise):
        payloads.append([i + 4, gates[7][1], attr, [[8, 1 - gates[7][3]]], [[8, rng.randrange(2)]]])
    renumber = rng.sample(range(1, 9), 8)
    for gate in gates:
        gate[0] = renumber[gate[0] - 1]
    for row in payloads:
        for ref in row[3] + row[4]:
            ref[0] = renumber[ref[0] - 1]
    rng.shuffle(payloads)
    rng.shuffle(gates)
    return dict(entity=target, attribute=attr, gates=gates, payloads=payloads)


def _gatejoin(c):
    gates = {i: [e, a, b] for i, e, a, b in c["gates"]}
    graph, approved, parents = [], [], []
    for j, e, a, left, right in sorted(c["payloads"]):
        if e != c["entity"] or a != c["attribute"]:
            continue
        mask = sum(
            flag
            for flag, side in [(1, left), (2, right)]
            if all(gates[gid] == [e, a, 1 - bit] for gid, bit in side)
        )
        if mask == 3:
            approved.append(j)
        parents.append(f"gate{j}")
        graph.append(node(parents[-1], f"Which sides of payload {j} pass?", _SIDES, _SIDES[mask]))
    graph.append(
        node(
            "result",
            "Which eligible payload ID is selected?",
            [1, 2, 3, "none"],
            min(approved, default="none"),
            parents,
        )
    )
    graph.append(
        node("topic", "Which entity is named by the first listed gate?", _NAMES, c["gates"][0][1])
    )
    return graph


def _gate_edit(c):
    for i, r in enumerate(c["gates"]):
        yield ["gates", i, 3], 1 - r[3]
    for i, r in enumerate(c["payloads"]):
        for side in (3, 4):
            for j, (_, b) in enumerate(r[side]):
                yield ["payloads", i, side, j, 1], 1 - b


_extra["E04"] = _gates, _gatejoin, _gate_edit


info["E05"] = dict(
    name="Timed alias delivery",
    source="E05.json",
    status="repaired",
    review="Qwen4 signal propagation. Draft omitted the source code from rendering, ignored "
    "active times and guaranteed delivery. Enforce per-hop windows with competing "
    "code aliases, and retain all sufficient paths to either destination.",
    validation="Enumerate complete candidate paths backwards and check each edge independently.",
    difficulty="Two to four successive clock ticks and extra transmissions for a different code.",
)
_RULES["E05"] = (
    "A signal starts at Start at time 0. Each tick 1 through ticks, every reachable source sends to "
    "all matching destinations for that tick. Rows are [tick,source,destination,code,opens,closes]. "
    "A row works only if its tick is within its inclusive window and its code equals the signal "
    "or the corresponding alias in the dictionary. Reachability does not persist without transmission. "
    "Select the exact set of reachable sites. Each sending row is a separate memory."
)
_ALT["E05"] = "Where has the signal arrived at the end of the last tick?"
_SITES = ["neither", "Lake", "Hill", "Lake and Hill"]


def _transmissions(rng, level, noise):
    aliases = dict(zip(("ALPHA", "BETA", "GAMMA"), rng.sample(["A1", "B2", "G3"], 3)))
    signal, other = rng.sample(list(aliases), 2)
    rows = []
    ticks = level + 1
    for t in range(1, ticks + 1):
        for src in ["Start"] if t == 1 else ["Lake", "Hill"]:
            for dst in ["Lake", "Hill"]:
                opens, closes = t - rng.randrange(2), t + rng.randrange(2)
                code = signal
                u = rng.random()
                pass_rate = 0.76 if t < ticks else 0.38
                if u > pass_rate:
                    if rng.randrange(2):
                        code = other
                    else:
                        opens, closes = t - 2, t - 1
                rows.append([t, src, dst, rng.choice([code, aliases[code]]), opens, closes])
    for _ in range(2 * noise):
        t = rng.randint(1, ticks)
        rows.append(
            [
                t,
                "Start" if t == 1 else rng.choice(["Lake", "Hill"]),
                rng.choice(["Lake", "Hill"]),
                rng.choice([other, aliases[other]]),
                t - 1,
                t + 1,
            ]
        )
    rng.shuffle(rows)
    return dict(aliases=aliases, signal=signal, ticks=ticks, rows=rows)


def _deliver(c):
    source = c["signal"]
    codes = {source, c["aliases"][source]}
    graph, proofs, prev = [], {"Start": [[]]}, []
    for t in range(1, c["ticks"] + 1):
        nxt = {"Lake": [], "Hill": []}
        for i, (tick, src, dst, code, op, cl) in enumerate(c["rows"], 1):
            if tick == t and op <= t <= cl and code in codes:
                nxt[dst].extend(p + [i] for p in proofs.get(src, []))
        proofs = nxt
        label = _SITES[bool(proofs["Lake"]) + 2 * bool(proofs["Hill"])]
        key = "result" if t == c["ticks"] else f"tick{t}"
        question = (
            "Which sites receive the signal on the final tick?"
            if key == "result"
            else (f"Which sites receive the signal on tick {t}?")
        )
        graph.append(
            node(
                key,
                question,
                _SITES,
                label,
                prev,
                value=dict(answer=label, paths={k: sorted(v) for k, v in proofs.items()}),
            )
        )
        prev = [key]
    graph.append(
        node(
            "topic",
            "What tick is recorded on the first listed transmission?",
            range(1, 5),
            c["rows"][0][0],
        )
    )
    return graph


def _signal_edit(c):
    for i in range(len(c["rows"])):
        for code in c["aliases"]:
            yield ["rows", i, 3], code
    for code in c["aliases"]:
        yield ["signal"], code


_extra["E05"] = _transmissions, _deliver, _signal_edit

info["E06"] = dict(
    name="Lexical filter cascade",
    source="E05.json",
    status="repaired",
    review="Qwen4 filter cascade. The shuffled reference skipped alternate rows by hidden "
    "flags and assumed equivalent operation orders. Use explicit ordered conditional "
    "prefix and suffix edits on a closed vocabulary. No expression evaluation. Record "
    "every minimal subsequence that would preserve the full result on this input.",
    validation="Compile the four guarded edits into a permutation table. Enumerate omissions "
    "using bit masks and reject every non-minimal matching subset.",
    difficulty="Three to five conditional edits. Extra near-match guards cannot fire.",
)
_RULES["E06"] = (
    "Read filter memories in listed order. A row [when,edit] fires if when is the exact first OR last "
    "letter of the current token. For prefix, swap the initial X and V. For suffix, swap final L and M. "
    "A failed guard leaves the token unchanged. Apply every row once, including repeated rows. A candidate row has guard X, V, L or M. Other rows cannot fire."
)
_ALT["E06"] = "What token remains once the complete filter list has run?"
_WORDS = ["XIL", "VIL", "XIM", "VIM"]


def _filters(rng, level, noise):
    rows = [
        list(rng.choice([("X", "suffix"), ("V", "suffix"), ("L", "prefix"), ("M", "prefix")]))
        for _ in range(level + 2)
    ]
    for _ in range(noise):
        # I and N are impossible at either end of this vocabulary.
        rows.insert(
            rng.randrange(len(rows) + 1), [rng.choice(["I", "N"]), rng.choice(["prefix", "suffix"])]
        )
    return dict(start=rng.choice(_WORDS), rows=rows)


def _filter_step(word, rule):
    guard, edit = rule
    if guard not in [word[0], word[-1]]:
        return word
    if edit == "prefix":
        return ("V" if word[0] == "X" else "X") + word[1:]
    return word[:2] + ("M" if word[-1] == "L" else "L")


def _cascade(c):
    graph, prev, word = [], [], c["start"]
    candidates = [row for row in c["rows"] if row[0] in ("X", "V", "L", "M")]
    for i, row in enumerate(candidates, 1):
        word = _filter_step(word, row)
        end = i == len(candidates)
        key = "result" if end else f"step{i}"
        q = (
            "What is the final token?"
            if end
            else f"Which token is present after processing candidate row {i}?"
        )
        graph.append(node(key, q, _WORDS, word, prev))
        prev = [key]
    # These sets describe counterfactual deletions, not alternative readings of the complete list.
    minimal = []
    for k in range(len(c["rows"]) + 1):
        for ids in combinations(range(1, len(c["rows"]) + 1), k):
            if any(set(m).issubset(ids) for m in minimal):
                continue
            w = c["start"]
            for j in ids:
                w = _filter_step(w, c["rows"][j - 1])
            if w == word:
                minimal.append(list(ids))
    graph[-1]["value"] = dict(word=word, subsequences=minimal)
    n = sum(row[1] == "prefix" for row in c["rows"])
    graph.append(
        node(
            "topic",
            "How many listed edits specify prefix, including failed guards?",
            [0, 1, 2, "3 or more"],
            n if n < 3 else "3 or more",
            value=n,
        )
    )
    return graph


def _word_edit(c):
    for word in _WORDS:
        yield ["start"], word


_extra["E06"] = _filters, _cascade, _word_edit


info["E07"] = dict(
    name="Tagged ledger elimination",
    source="E07.json",
    status="repaired",
    review="Qwen4 exclusion puzzle. Draft labelled true rows while treating them as prohibitions "
    "and did not enforce a permutation. Use explicit allow and deny clues. Infer the "
    "unmentioned fourth row by the proposed forced-slot rule.",
    validation="Test all 24 bijections, then drop each constraint and check loss of uniqueness.",
    difficulty="One to three tag alternatives in chained clues, with wrong-attribute evidence.",
)
_RULES["E07"] = (
    "The four rows must use the tags ash, fir, oak and elm exactly once each. Memories are "
    "[row,attribute,mode,list]. For attribute tag, allow requires the assigned tag to be on the list "
    "and deny excludes all listed tags. Ignore rows about the ink attribute. All tag clues are true."
)
_ALT["E07"] = "Which tag must be assigned to the fourth row in a consistent one-to-one assignment?"
_TREES = ["ash", "fir", "oak", "elm"]


def _tagged(rng, level, noise):
    assigned = rng.sample(_TREES, 4)
    rows = []
    for i in range(3):
        allowed = assigned[max(0, i - level + 1) : i + 1]
        mode = rng.choice(["allow", "deny"])
        values = allowed if mode == "allow" else [x for x in _TREES if x not in allowed]
        rng.shuffle(values)
        rows.append([i + 1, "tag", mode, values])
    for _ in range(noise * 2):
        rows.append(
            [
                rng.randrange(1, 5),
                "ink",
                rng.choice(["allow", "deny"]),
                rng.sample(_TREES, rng.randint(1, 3)),
            ]
        )
    rng.shuffle(rows)
    return dict(memories=rows)


def _assign(c):
    graph, assigned = [], []
    for i in range(1, 4):
        [(mode, values)] = [(m, v) for j, a, m, v in c["memories"] if j == i and a == "tag"]
        permitted = set(values) if mode == "allow" else set(_TREES) - set(values)
        [value] = permitted.difference(assigned)
        # Parent edges reflect which of the earlier tags must be ruled out by uniqueness.
        parents = [f"row{j}" for j, v in enumerate(assigned, 1) if v in permitted]
        assigned.append(value)
        graph.append(node(f"row{i}", f"Which tag is assigned to row {i}?", _TREES, value, parents))
    [final] = set(_TREES).difference(assigned)
    graph.append(
        node("result", "Which tag is assigned to row 4?", _TREES, final, ["row1", "row2", "row3"])
    )
    graph.append(
        node(
            "topic", "What is the first listed value in the first memory?", _TREES, c["memories"][0][3][0]
        )
    )
    return graph


def _tag_edit(c):
    assignments = [n["answer"] for n in _assign(c)]
    for i, (j, a, mode, values) in enumerate(c["memories"]):
        if j == 3 and a == "tag":
            old, new = assignments[2:4] if mode == "allow" else reversed(assignments[2:4])
            yield ["memories", i, 3, values.index(old)], new


_extra["E07"] = _tagged, _assign, _tag_edit


info["E08"] = dict(
    name="Latch certainty after forgetting",
    source="E07.json",
    status="repaired",
    review="Qwen4 parity graph. Draft assigned XOR to every random edge irrespective of "
    "latent bits, permitting contradictory cycles. Derive same/opposite edges from "
    "one assignment. Ask if forgetting a marked memory removes the last proof.",
    validation="Verify three independent routes as binary equations. Test all consistent "
    "endpoint assignments after withholding the marked edge.",
    difficulty="Two to four edges per path, additional untrusted records.",
)
_RULES["E08"] = (
    "Latch Source has the given bit. Each numbered memory row [left,right,rule] with same or opposite "
    "asserts equality or inequality of the two bits. Ignore guess rows. Use only the constraints that "
    "remain after any requested deletion. A latch is determined if every satisfying assignment gives "
    "it the same bit. A proof is an inclusion-minimal set of memory rows determining Target from Source. "
    "Rows are numbered from 1. The marked row is still present until explicitly deleted."
)
_ALT["E08"] = (
    "Which original Target bit follows from the records, and is that bit still known without the marked row?"
)
_FORGET = ["0 still known", "1 still known", "0 now unknown", "1 now unknown"]


def _latches(rng, level, noise):
    labels = rng.sample([f"L{i}" for i in range(11, 99)], 3 * level + 3)
    names, extra = labels[:-3], labels[-3:]
    bits = {k: rng.randrange(2) for k in names + ["Source", "Target"]}
    rows = []
    valid = rng.choice([1, 1, 2, 3])
    for j in range(3):
        chain = ["Source"] + names[j * level : (j + 1) * level] + ["Target"]
        broken = rng.randrange(level + 1) if j >= valid else -1
        for k, (a, b) in enumerate(zip(chain, chain[1:])):
            mode = "same" if bits[a] == bits[b] else "opposite"
            rows.append([a, b, "guess" if k == broken else mode])
    mark = rng.choice(rows[: level + 1])
    # Keep both the total and the number of guess rows fixed for each setting.
    # A disconnected two-edge component cannot establish a Target bit.
    decoy = [extra[:2], extra[1:]]
    rng.shuffle(decoy)
    for i, ends in enumerate(decoy):
        rows.append(ends + ["guess" if i < valid - 1 else rng.choice(["same", "opposite"])])
    for _ in range(noise):
        rows.append(rng.sample(names, 2) + ["guess"])
    rng.shuffle(rows)
    return dict(source_bit=bits["Source"], probe=names[0], marked=rows.index(mark) + 1, rows=rows)


def _parity(c):
    adjacency = {}
    for i, (a, b, op) in enumerate(c["rows"], 1):
        if op != "guess":
            adjacency.setdefault(a, []).append((b, i, op == "opposite"))
            adjacency.setdefault(b, []).append((a, i, op == "opposite"))
    found, paths = {}, []

    def visit(a, bit, seen, path):
        assert found.setdefault(a, bit) == bit
        if a == "Target":
            paths.append(sorted(path))
            return
        for b, i, flip in adjacency.get(a, []):
            if b not in seen:
                visit(b, bit ^ flip, seen | {b}, path + [i])

    visit("Source", c["source_bit"], {"Source"}, [])
    pair = str(found[c["probe"]]) + str(found["Target"])
    remain = [p for p in paths if c["marked"] not in p]
    verdict = _FORGET[int(pair[1]) + 2 * int(not remain)]
    n = sum(op == "opposite" for a, b, op in c["rows"])
    return [
        node(
            "pair",
            "Before deletion, what are the bits of probe and Target in that order?",
            ["00", "01", "10", "11"],
            pair,
        ),
        node(
            "proofs",
            "How many Target proofs remain after deleting the marked row?",
            range(4),
            len(remain),
            value=dict(answer=len(remain), before=sorted(paths), after=sorted(remain)),
        ),
        node(
            "result",
            "What is the initial Target bit and its certainty after deleting the marked row?",
            _FORGET,
            verdict,
            ["pair", "proofs"],
        ),
        node(
            "topic",
            "How many opposite rows are listed before deletion?",
            [0, 1, 2, "3 or more"],
            n if n < 3 else "3 or more",
            value=n,
        ),
    ]


def _forget_edit(c):
    for i in range(1, len(c["rows"]) + 1):
        yield ["marked"], i
    yield ["source_bit"], 1 - c["source_bit"]


_extra["E08"] = _latches, _parity, _forget_edit


info["E09"] = dict(
    name="Budgeted proof retrieval",
    source="E09.json",
    status="repaired",
    review="Qwen4 directed proof, positive costs and lexicographic Dijkstra. Random extra "
    "edges could bypass the intended depth. Use fixed-depth paths with true dead ends "
    "and ask for the last token or a budget failure. Save every path and tie.",
    validation="Enumerate all complete source-to-target proofs and order by cost then ID tuple.",
    difficulty="Two to four links per complete proof plus dead ends.",
)
_RULES["E09"] = (
    "Each shard is [ID,from,to,cost,token]. A proof links Start to End by matching consecutive endpoints. "
    "Use only proofs whose summed cost is at most budget. Select the cheapest, breaking ties by the "
    "lexicographically smallest sequence of numeric shard IDs in path order. Return the token on its final "
    "shard, or none if no proof is affordable."
)
_ALT["E09"] = "Which token closes the selected proof under the spending limit, if any?"
_TERMINALS = ["Red", "Blue", "Gold"]
_TOKEN = ["ash", "elm", "oak"]


def _budgeted(rng, level, noise):
    nodes = [f"n{i}" for i in rng.sample(range(10, 99), 3 * (level - 1) + noise)]
    tokens = rng.sample(_TOKEN, 3)
    edges = []
    for k, end in enumerate(_TERMINALS):
        chain = ["Start"] + [nodes.pop() for _ in range(level - 1)] + [end, "End"]
        for a, b in zip(chain, chain[1:]):
            edges.append([a, b, rng.randint(1, 3), tokens[k] if b == "End" else rng.choice(_TOKEN)])
    for i in range(noise):
        edges.append([rng.choice(edges)[0], nodes.pop(), rng.randint(1, 3), rng.choice(_TOKEN)])
    rng.shuffle(edges)
    ids = rng.sample(range(10, 99), len(edges))
    return dict(budget=2 * level + 1, shards=[[j] + e for j, e in zip(ids, edges)])


def _shortest(c):
    import heapq

    graph, paths = [], {}
    frontier = [(0, (), "Start")]
    best = {}
    while frontier:
        cost, ids, u = heapq.heappop(frontier)
        if u in best:
            continue
        best[u] = (cost, ids)
        for j, a, b, w, tok in c["shards"]:
            if a == u:
                heapq.heappush(frontier, (cost + w, ids + (j,), b))
    budget = c["budget"]
    options = ["at least 2 below", "1 below", "equal", "above"]
    for site in _TERMINALS:
        [edge] = [r for r in c["shards"] if r[1:3] == [site, "End"]]
        cost = best[site][0] + edge[3]
        delta = cost - budget
        label = options[max(0, min(3, delta + 2))]
        paths[site] = dict(cost=cost, ids=list(best[site][1]) + [edge[0]], token=edge[-1])
        graph.append(
            node(
                site,
                f"How does the complete proof cost via {site} compare with budget?",
                options,
                label,
                value=paths[site],
            )
        )
    winner = min(paths, key=lambda k: (paths[k]["cost"], paths[k]["ids"]))
    assert tuple(paths[winner]["ids"]) == best["End"][1]
    if paths[winner]["cost"] > budget:
        winner = "none"
    graph.append(
        node(
            "selected",
            "Which site immediately precedes End in the chosen proof, if any?",
            _TERMINALS + ["none"],
            winner,
            _TERMINALS,
        )
    )
    token = "none" if winner == "none" else paths[winner]["token"]
    graph.append(
        node(
            "result", "Which token is on the winning final shard?", _TOKEN + ["none"], token, ["selected"]
        )
    )
    n = sum(t == "elm" for *_, t in c["shards"])
    graph.append(
        node(
            "topic",
            "How many shards have token elm, including dead ends?",
            [1, 2, 3, "4 or more"],
            n if n <= 3 else "4 or more",
            value=n,
        )
    )
    return graph


def _proof_edit(c):
    for i, row in enumerate(c["shards"]):
        for cost in range(1, 4):
            yield ["shards", i, 3], cost
    for amount in range(1, 13):
        yield ["budget"], amount


_extra["E09"] = _budgeted, _shortest, _proof_edit


info["E10"] = dict(
    name="Modular fragment reconstruction",
    source="E09.json",
    status="repaired",
    review="Qwen4 modular key and two-bit message. Original index range activated at most "
    "one mask without noise and its planted pair could be inactive. Require one "
    "eligible mask per block and place cancelling pairs inside the selected set.",
    validation="Partition by remainder, reconstruct by per-bit parity, and check every minimal "
    "index subset that preserves the observed message.",
    difficulty="Two to four blocks with optional cancellation, plus nonmatching fragments.",
)
_RULES["E10"] = (
    "Fragments are [index,mask]. Compute the key as the remainder of tag divided by 4. A fragment is "
    "selected exactly when its index has that same remainder. In increasing index order combine all "
    "selected two-bit unsigned masks with bitwise XOR starting at zero. Each four-index block starts "
    "at a multiple of four. The first block starts at 0. Use only fragments actually listed."
)
_ALT["E10"] = "What message does the selected set of fragments decode to?"


def _masks(rng, level, noise):
    tag = rng.randint(10, 99)
    masks = [rng.randrange(4) for _ in range(4 * (level + 1))]
    if level > 1 and rng.randrange(2):
        i, j = rng.sample(range(level + 1), 2)
        masks[4 * j + tag % 4] = masks[4 * i + tag % 4]
    fragments = [[i, x] for i, x in enumerate(masks)]
    for i in range(noise):
        # A fragment in another block with no matching index cannot change the decoded symbol.
        fragments.append(
            [4 * (level + 1 + i) + rng.choice([r for r in range(4) if r != tag % 4]), rng.randrange(4)]
        )
    rng.shuffle(fragments)
    return dict(tag=tag, fragments=fragments)


def _decode(c):
    key = c["tag"] % 4
    active = sorted((i, v) for i, v in c["fragments"] if i % 4 == key)
    graph = [node("key", "What is the selection key?", range(4), key)]
    ids, msg = [], 0
    for j, (i, v) in enumerate(active, 1):
        ids.append(f"fragment{j}")
        graph.append(
            node(
                ids[-1],
                f"What is the mask on selected fragment {j} in increasing index order?",
                range(4),
                v,
                ["key"],
            )
        )
        msg ^= v
    subsets = []
    for k in range(len(active) + 1):
        for group in combinations(active, k):
            mask, indexes = 0, []
            for i, v in group:
                mask ^= v
                indexes.append(i)
            if mask == msg and not any(set(s) <= set(indexes) for s in subsets):
                subsets.append(indexes)
    graph.append(
        node(
            "result",
            "What is the reconstructed message as an integer?",
            range(4),
            msg,
            ids,
            value=dict(answer=msg, active=[i for i, v in active], subsets=subsets),
        )
    )
    graph.append(
        node("topic", "Which mask appears on the first listed fragment?", range(4), c["fragments"][0][1])
    )
    return graph


def _mask_edit(c):
    for i, (idx, v) in enumerate(c["fragments"]):
        yield ["fragments", i, 1], v ^ 1


_extra["E10"] = _masks, _decode, _mask_edit
