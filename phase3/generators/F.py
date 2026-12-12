"""Belief updates and time-sensitive evidence from reviewed Qwen4 proposals."""

from copy import deepcopy
from common import node

info = {
    "F01": dict(
        name="As-of interval ledger",
        source="F01.json",
        status="repaired",
        review="Qwen4 design A. Use the proposed longest-positive and newer-negative rule. "
        "Draft conflated a defeated positive with unknown, mixed 'known' with 'valid' and "
        "claimed ties unreachable. Distinguish negative-only and overriding negatives. "
        "Allow retrospective filings, exclude latest filing tick and fully order ties.",
        validation="Materialize per-tick coverage and eliminate dominated assertions pairwise. "
        "Recompute the verdict directly from attacks on the positive winner.",
        difficulty="One to three possible covering claims per sign plus unrelated predicates.",
    ),
    "F02": dict(
        name="Snapshot revision with stale tokens",
        source="F01.json",
        status="repaired",
        review="Qwen4 design B. Keep the five operations and token lifecycle. The draft formats a "
        "string as an integer, ignores high reports, and can revert invalid snapshots. "
        "Use well-nested restores, token history outside snapshots and four source-aware verdicts.",
        validation="Assign freshness by first occurrence in the full stream, erase rolled-back spans "
        "and read surviving evidence backwards, without a forward belief machine.",
        difficulty="Longer initial revision and deeper nesting, interspersed unrelated updates.",
    ),
}
_SIGNS = ["+", "-"]
_PREDS = ["rain", "gate", "lamp", "tide"]
_VERDICTS = ["affirmed", "negative alone", "negative override", "insufficient"]
_STATES = ["positive assertion", "positive report", "negative", "insufficient"]
_MASK = ["neither", "first only", "second only", "both"]
_RULES = {
    "F01": "Each entry is [ID, predicate, issue tick, start, end, sign]. Consider the target predicate "
    "at the specified event tick, using only filings issued BEFORE its latest issue tick. "
    "A filing can be retrospective. It covers ticks start through end minus one. Only covering "
    "filings for the target satisfying the issue cutoff count. Among positives select the longest "
    "interval, then latest issue, then largest numeric ID. Among negatives select latest issue, "
    "then longest interval, then largest numeric ID. Neither sign yields insufficient evidence. "
    "A negative without a positive gives negative alone. Against a positive, a negative overrides "
    "only if issued later or issued simultaneously with a strictly longer interval. Otherwise the "
    "positive is affirmed. A positive without a negative is also affirmed.",
    "F02": "Read steps in order. Every atom starts with insufficient evidence. [assert,atom,sign,token] "
    "replaces its state only on the first use of that token anywhere in the history, even across "
    "atoms. [report,atom,sign,high] replaces the state, low does nothing. Either source with - "
    "sets negative. With + distinguish positive assertion from positive report. [retract,atom] sets "
    "insufficient. [save,label] copies all belief states. [restore,label] restores that copy and "
    "deletes the named snapshot. Token history never rolls back. The last two steps are assertions "
    "called the first and second tail steps.",
}
_ALT = {
    "F01": "Which ruling applies to the target at the event tick if the latest target filing tick is excluded?",
    "F02": "After the entire sequence, which evidence status applies to the target atom?",
}


def rules(g):
    return _RULES[g]


def paraphrase(g, case):
    return _ALT[g]


def _ledger(rng, level, noise):
    target = rng.choice(_PREDS)
    tick = rng.choice(range(1, 11))
    latest = rng.randint(5, 8)
    entries = []
    delayed = rng.randrange(6)
    for sign in _SIGNS:
        indices = [i + (3 if sign == "-" else 0) for i in range(3)]
        slots = [i for i in indices if i != delayed]
        active = rng.sample(slots, min(len(slots), level)) if rng.randrange(2) else []
        for i in indices:
            while True:
                start, end = sorted(rng.sample(range(13), 2))
                if i == delayed or (start <= tick < end) == (i in active):
                    break
            issue = latest if i == delayed else rng.randrange(latest)
            entries.append([i + 1, target, issue, start, end, sign])
    for j in range(2 * noise):
        start, end = sorted(rng.sample(range(13), 2))
        entries.append(
            [
                j + 7,
                rng.choice([p for p in _PREDS if p != target]),
                rng.randrange(9),
                start,
                end,
                rng.choice(_SIGNS),
            ]
        )
    rng.shuffle(entries)
    return dict(target=target, event=tick, entries=entries)


def _pipeline(rng, level, noise):
    atoms = ["p0", "p1", "p2", "p3"]
    target = rng.choice(atoms)
    steps = []

    def update(i):
        return rng.choice(
            [
                ["assert", target, "+", f"b{i}"],
                ["report", target, "+", "high"],
                ["retract", target],
                ["report", target, "-", "high"],
            ]
        )

    for i in range(level):
        steps.append(update(i))
    # Actions inside saved regions can consume tokens although their beliefs are undone.
    tail = rng.sample(["u", "v", "w", "x"], 2)
    for i in range(level):
        steps.append(["save", i])
        steps.append(update(i + level))
    consumed = rng.choices([0, 1, 2, 3], weights=[1, 2, 2, 7])[0]
    for i, tok in enumerate(tail):
        token = tok if consumed & (1 << i) else f"c{i}"
        steps.append(["assert", rng.choice(atoms), rng.choice(_SIGNS), token])
    for i in reversed(range(level)):
        steps.append(["restore", i])
        if i:
            steps.append(update(2 * level + i))
    for _ in range(2 * noise):
        atom = rng.choice([a for a in atoms if a != target])
        steps.insert(
            rng.randrange(len(steps)), ["report", atom, rng.choice(_SIGNS), rng.choice(["low", "high"])]
        )
    steps.extend([["assert", target, rng.choice(_SIGNS), tok] for tok in tail])
    return dict(target=target, steps=steps)


_extra = {}


def make(g, rng, level, noise):
    if g in _extra:
        return _extra[g][0](rng, level, noise)
    return {"F01": _ledger, "F02": _pipeline}[g](rng, level, noise)


def _ruling(c):
    entries = [e for e in c["entries"] if e[1] == c["target"]]
    h = max(e[2] for e in entries)
    valid = [e for e in entries if e[2] < h and e[3] <= c["event"] < e[4]]
    pos = max((e for e in valid if e[5] == "+"), key=lambda e: (e[4] - e[3], e[2], e[0]), default=None)
    neg = max((e for e in valid if e[5] == "-"), key=lambda e: (e[2], e[4] - e[3], e[0]), default=None)
    if pos is None:
        answer = _VERDICTS[1 if neg else 3]
    elif neg and (neg[2], neg[4] - neg[3]) > (pos[2], pos[4] - pos[3]):
        answer = _VERDICTS[2]
    else:
        answer = _VERDICTS[0]
    n = sum(e[2] < 3 for e in c["entries"])
    return [
        node("latest", "What is the latest issue tick for the target?", range(5, 9), h),
        node(
            "pos",
            "Which positive entry ID is selected for the target after filtering?",
            [1, 2, 3, "none"],
            pos[0] if pos else "none",
            ["latest"],
        ),
        node(
            "neg",
            "Which negative entry ID is selected for the target after filtering?",
            [4, 5, 6, "none"],
            neg[0] if neg else "none",
            ["latest"],
        ),
        node(
            "result", "What is the target verdict for the event tick?", _VERDICTS, answer, ["pos", "neg"]
        ),
        node(
            "topic",
            "How many entries across all predicates were issued before tick 3?",
            [0, 1, 2, "3 or more"],
            n if n < 3 else "3 or more",
            value=n,
        ),
    ]


def _revision(c):
    target, steps = c["target"], c["steps"]
    belief = {f"p{i}": "insufficient" for i in range(4)}
    used, snapshots = set(), {}
    for s in steps[:-2]:
        op, label, *data = s
        if op == "save":
            snapshots[label] = belief.copy()
        elif op == "restore":
            belief = snapshots.pop(label)
        elif op == "retract":
            belief[label] = "insufficient"
        elif op == "assert":
            sign, token = data
            if token not in used:
                used.add(token)
                belief[label] = "positive assertion" if sign == "+" else "negative"
        elif op == "report":
            sign, confidence = data
            if confidence == "high":
                belief[label] = "positive report" if sign == "+" else "negative"
    assert not snapshots
    first, second = steps[-2:]
    assert first[3] != second[3] and first[1] == second[1] == target
    mask = int(first[3] in used) + 2 * int(second[3] in used)
    start = belief[target]
    middle = start if mask & 1 else ("positive assertion" if first[2] == "+" else "negative")
    end = middle if mask & 2 else ("positive assertion" if second[2] == "+" else "negative")
    n = sum(s[0] == "report" for s in steps)
    return [
        node("saved", "What is the target state just before the two tail steps?", _STATES, start),
        node(
            "used",
            "Which tail tokens have already been used before either tail step?",
            _MASK,
            _MASK[mask],
        ),
        node(
            "middle",
            "What is the target state immediately after the first tail step?",
            _STATES,
            middle,
            ["saved", "used"],
        ),
        node("result", "What is the final state of the target?", _STATES, end, ["middle", "used"]),
        node(
            "topic",
            "How many reports occur across all atoms, including undone or ignored reports?",
            [0, 1, 2, "3 or more"],
            n if n < 3 else "3 or more",
            value=n,
        ),
    ]


def solve(g, case):
    if g in _extra:
        return _extra[g][1](case)
    return {"F01": _ruling, "F02": _revision}[g](case)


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

    def verdict(c):
        return next(n["answer"] for n in solve(g, c) if n["key"] == "result")

    original = verdict(case)
    if g == "F01":
        for t in range(1, 11):
            twin = deepcopy(case)
            twin["event"] = t
            if verdict(twin) != original:
                return twin
    else:
        for i in reversed(range(len(case["steps"]))):
            row = case["steps"][i]
            if row[0] in ("assert", "report"):
                twin = deepcopy(case)
                twin["steps"][i][2] = "+" if row[2] == "-" else "-"
                if verdict(twin) != original:
                    return twin
                if row[0] == "assert":
                    twin = deepcopy(case)
                    twin["steps"][i][3] = "z"
                    if verdict(twin) != original:
                        return twin
    return None


# F03. Remove unavailable witnesses, then weight their latest filings.
info["F03"] = dict(
    name="Witness ledger",
    source="F03.json",
    status="repaired",
    review="Qwen4 weighted revision. The draft mixed rejection with retraction, exported "
    "tau=0 and let new distractor sources move the quorum. Keep all source weights "
    "in the denominator, fix the target to H1, and draw all statuses explicitly.",
    validation="Replay filings and flags chronologically and expand sources into individual votes.",
    difficulty="Three to five sources with variable reliability and later distractor filings.",
)
_RULES["F03"] = (
    "Each source has weight w, dated reports [tick,hypothesis] and a flag tick. At the cutoff, "
    "ignore a source if flagged at or before the cutoff. Otherwise take its latest report up to and "
    "including the cutoff, or none if absent. Each effective report adds the source's full weight to "
    "its hypothesis. The threshold is half the sum of ALL source weights rounded up. If all scores are "
    "zero the verdict for H1 is insufficient. Otherwise H1 tied for the highest score yields tied. "
    "H1 alone in first place reaching the threshold yields accepted. All other cases yield rejected."
)
_ALT["F03"] = "Under the witness and threshold rules, how should H1 be classified at the cutoff?"
_HYP = ["H1", "H2", "H3"]
_DEC = ["insufficient", "tied", "accepted", "rejected"]


def _witnesses(rng, level, noise):
    cutoff = 6
    weights = [rng.randint(1, 3) for _ in range(level + 2)]
    goal = rng.randrange(4)
    for _ in range(4096):
        labels = rng.choices([None] + _HYP, k=len(weights)) if goal else [None] * len(weights)
        a, b, d = [sum(w for w, h in zip(weights, labels) if h == k) for k in _HYP]
        verdict = (
            0
            if not a + b + d
            else 1
            if a == max(b, d)
            else 2
            if a > max(b, d) and 2 * a >= sum(weights)
            else 3
        )
        if goal == verdict:
            break
    else:
        raise ValueError("No valid source reports for desired status")
    sources = []
    for w, label in zip(weights, labels):
        times = sorted(rng.sample(range(1, cutoff + 1), level + 1))
        reports = [[t, rng.choice(_HYP)] for t in times]
        if label:
            reports[-1][1] = label
        flag = rng.randint(7, 9) if label else rng.randint(1, 6)
        reports.extend([[7 + i, rng.choice(_HYP)] for i in range(noise)])
        rng.shuffle(reports)
        sources.append(dict(w=w, flag=flag, reports=reports))
    return dict(cutoff=cutoff, sources=sources)


def _witness_score(c):
    graph, parents = [], []
    scores = dict.fromkeys(_HYP, 0)
    tq = c["cutoff"]
    for i, src in enumerate(c["sources"], 1):
        reports = [r for r in src["reports"] if r[0] <= tq and src["flag"] > tq]
        h = max(reports)[1] if reports else "none"
        if h != "none":
            scores[h] += src["w"]
        parents.append(f"w{i}")
        graph.append(
            node(
                parents[-1],
                f"What is the effective report of source {i} in listed order?",
                _HYP + ["none"],
                h,
            )
        )
    for h, score in scores.items():
        bands = ["0", "1-2", "3-4", "5 or more"]
        graph.append(
            node(
                h,
                f"What is the total score of {h} at the cutoff?",
                bands,
                bands[min(3, (score + 1) // 2)],
                parents,
                value=score,
            )
        )
    top = max(scores.values())
    tied = sum(v == top for v in scores.values()) > 1
    threshold = (sum(s["w"] for s in c["sources"]) + 1) // 2
    status = (
        "insufficient"
        if not top
        else "rejected"
        if scores["H1"] < top
        else "tied"
        if tied
        else "accepted"
        if top >= threshold
        else "rejected"
    )
    graph.append(node("result", "What is the verdict for H1?", _DEC, status, _HYP))
    tick = c["sources"][0]["reports"][0][0]
    graph.append(
        node(
            "topic",
            "What is the tick of the first listed report of the first source?",
            ["1-2", "3-4", "5-6", "7 or later"],
            ["1-2", "3-4", "5-6", "7 or later"][(tick - 1) // 2],
            value=tick,
        )
    )
    return graph


def _witness_edit(c):
    for j, s in enumerate(c["sources"]):
        yield ["sources", j, "flag"], 6 if s["flag"] > 6 else 7
        for i in range(len(s["reports"])):
            for h in _HYP:
                yield ["sources", j, "reports", i, 1], h


_extra["F03"] = _witnesses, _witness_score, _witness_edit


info["F04"] = dict(
    name="Abductive exclusion",
    source="F03.json",
    status="repaired",
    review="Qwen4 necessary-condition elimination. Original gave every condition an observation, "
    "making uncertainty unreachable. Allow unresolved and withdrawn records. Explicit "
    "conjunctions and exclusion priority replace the ambiguous tie convention.",
    validation="Find undominated observations per condition and compare the target with the set "
    "of complete explanations by exhaustive case analysis.",
    difficulty="Two to four necessary predicates per cause plus later decoy observations.",
)
_RULES["F04"] = (
    "Each of the three rival explanations needs every condition in its list. Evidence rows give "
    "[time,condition,state]. For each condition take its latest row at or before cutoff. Missing "
    "or withdrawn means unknown. Any false condition eliminates that explanation even when another "
    "condition is unknown. With no false condition but an unknown one it is unresolved. Otherwise "
    "it is complete. A complete target is accepted if it is the only complete explanation and tied "
    "if any rival is complete. An unresolved target yields insufficient."
)
_ALT["F04"] = "Which status applies to the target explanation under the exclusion rules?"
_CAUSE = ["accepted", "eliminated", "tied", "insufficient"]
_FLAGS = ["true", "false", "withdrawn", "missing"]
_READY = ["eliminated", "one unknown and no false", "multiple unknown and no false", "complete"]


def _causes(rng, level, noise):
    keys = rng.sample(range(10, 99), (level + 1) * 3)
    need = {k: [keys.pop() for _ in range(level + 1)] for k in ["Quartz", "Slate", "Jade"]}
    rows = []
    for ids in need.values():
        for key in ids:
            initial = rng.choice(_FLAGS[:3])
            final = rng.choices(_FLAGS, [0.74, 0.14, 0.08, 0.04])[0]
            early, late = sorted(rng.sample(range(1, 7), 2))
            if final == "missing":
                early, late = 7, 8
            rows.extend(
                [
                    [early, key, initial],
                    [late, key, rng.choice(_FLAGS[:3]) if final == "missing" else final],
                ]
            )
    for i in range(noise):
        rows.append([9 + i, rng.choice(rng.choice(list(need.values()))), rng.choice(_FLAGS[:3])])
    rng.shuffle(rows)
    return dict(target=rng.choice(list(need)), cutoff=6, conditions=need, evidence=rows)


def _exclusion(c):
    graph, outcomes = [], {}
    for cause, conditions in sorted(c["conditions"].items()):
        vals, parents = [], []
        for i, k in enumerate(conditions, 1):
            stream = [(t, v) for t, key, v in c["evidence"] if t <= c["cutoff"] and key == k]
            val = max(stream, default=(0, "missing"))[1]
            parents.append(f"{cause}{i}")
            graph.append(
                node(
                    parents[-1],
                    f"What is the latest state by cutoff for condition {i} "
                    f"in {cause}'s list, or missing if absent?",
                    _FLAGS,
                    val,
                )
            )
            vals.append(val)
        n = sum(v in ["missing", "withdrawn"] for v in vals)
        label = _READY[0 if "false" in vals else 3 if n == 0 else min(n, 2)]
        outcomes[cause] = label
        graph.append(
            node(cause, f"How does {cause} stand before comparing explanations?", _READY, label, parents)
        )
    status = outcomes[c["target"]]
    result = (
        "eliminated"
        if status == "eliminated"
        else "insufficient"
        if status != "complete"
        else "accepted"
        if list(outcomes.values()).count("complete") == 1
        else "tied"
    )
    graph.append(
        node("result", "What is the target explanation's final status?", _CAUSE, result, list(outcomes))
    )
    n = sum(v == "withdrawn" for t, k, v in c["evidence"])
    graph.append(
        node(
            "topic",
            "How many evidence rows say withdrawn, including those after cutoff?",
            [0, 1, 2, "3 or more"],
            n if n < 3 else "3 or more",
            value=n,
        )
    )
    return graph


def _cause_edit(c):
    for i in range(len(c["evidence"])):
        for state in _FLAGS[:3]:
            yield ["evidence", i, 2], state


_extra["F04"] = _causes, _exclusion, _cause_edit


# F05. A grounded cycle may survive the loss of its initial support.
info["F05"] = dict(
    name="Support withdrawal",
    source="F05.json",
    status="repaired",
    review="Keep Qwen4's least-addition then greatest-removal semantics, including cyclic "
    "support. Supply rules for ungrounded atoms omitted in the original noise branch. "
    "Uniformly select a two-atom projection before sampling legal support clauses.",
    validation="Intersect all closed supersets of the axioms. Union all internally supported "
    "subsets of the surviving initial closure. Check complete sets at both stages.",
    difficulty="Additional intermediate atoms and possible cycles plus ungrounded decoy rules.",
)
_RULES["F05"] = (
    "One of P and Q and one of R and S are listed as roots. For each remaining atom the support table "
    "lists alternative clauses. Any one clause suffices if every atom in it is believed. No clauses means "
    "no support. Start with just the roots. Add supported atoms until no more can be added. Remove the "
    "withdrawn root permanently. Now repeatedly remove unsupported nonroots and keep the other root. "
    "Do not restart from scratch. Already believed cycles can sustain each other. Report the exact subset "
    "of X and Y requested."
)
_ALT["F05"] = "Once all unsupported beliefs have been removed, which of X and Y remain?"
_PAIR = ["neither", "X", "Y", "X and Y"]
_ROOTS = ["P and R", "P and S", "Q and R", "Q and S"]


def _support(rng, level, noise):
    selected = rng.choice(_PAIR)
    for _ in range(512):
        c = _draw_support(rng, level, noise)
        if next(n["answer"] for n in _beliefs(c) if n["key"] == "result") == selected:
            return c
    raise ValueError("No support system found for selected projection")


def _draw_support(rng, level, noise):
    roots = [rng.choice("PQ"), rng.choice("RS")]
    nodes = ["X", "Y"] + list("UV"[: level - 1])
    support = {r: [] for r in "PQRS" if r not in roots}
    pool = list("PQRS") + nodes
    for a in nodes:
        other = [b for b in pool if b != a]
        support[a] = [sorted(rng.sample(other, rng.randint(1, 2))) for _ in range(2)]
    if level == 3:
        support["U"].append(["V"])
        support["V"].append(["U"])
    for i in range(noise):
        support[f"Z{i}"] = []
        support[rng.choice(nodes)].append([f"Z{i}", rng.choice(roots)])
    return dict(roots=roots, withdrawn=rng.choice(roots), support=support)


def _beliefs(c):
    rules = c["support"]
    roots = set(c["roots"])

    def supported(atom, state):
        return any(set(clause) <= state for clause in rules[atom])

    live = roots.copy()
    while additions := {a for a in rules if a not in live and supported(a, live)}:
        live |= additions
    before = live.copy()
    (survivor,) = roots - {c["withdrawn"]}
    live = (live - roots) | {survivor}
    while lost := {a for a in live - roots if not supported(a, live)}:
        live -= lost

    def projection(state):
        return _PAIR[int("X" in state) + 2 * int("Y" in state)]

    size = len(rules["X"])
    return [
        node(
            "roots",
            "Which pair supplies the initial unconditional beliefs?",
            _ROOTS,
            " and ".join(c["roots"]),
        ),
        node(
            "retained",
            "Which unconditional root survives the withdrawal?",
            list("PQRS"),
            survivor,
            ["roots"],
        ),
        node(
            "pre",
            "Which of X and Y are believed immediately before withdrawal?",
            _PAIR,
            projection(before),
            ["roots"],
            value=sorted(before),
        ),
        node(
            "result",
            "Which of X and Y are believed after withdrawal and pruning?",
            _PAIR,
            projection(live),
            ["pre", "retained"],
            value=sorted(live),
        ),
        node(
            "topic", "How many clauses are listed for X, counting duplicate listings?", [1, 2, 3, 4], size
        ),
    ]


def _support_edit(c):
    for r in c["roots"]:
        yield ["withdrawn"], r
    for name in ("X", "Y"):
        for i, clause in enumerate(c["support"][name]):
            for atom in "PQRS":
                if atom not in clause:
                    yield ["support", name, i, 0], atom


_extra["F05"] = _support, _beliefs, _support_edit


info["F06"] = dict(
    name="Assumption switching",
    source="F05.json",
    status="repaired",
    review="Keep Qwen4 guards, flips, and bitwise chain. Draft OR and XOR could leave the "
    "claimed ternary domain. Wrap 3 to 0 explicitly and remove unused derived fields. "
    "Ask for the final chain value, allowing inactive. Generate from a final regime "
    "so invalidation does not dominate.",
    validation="Derive flag states from parity and evaluate the ternary chain with explicit tables.",
    difficulty="Two to four chained guarded inputs, more flips, irrelevant flags.",
)
_RULES["F06"] = (
    "Flags start at 1 for on or 0 for off. Toggle each listed flag in order, including repeated flips. "
    "Evaluate after all flips. Each input [guard,value] is active only if every named guard flag is on. "
    "Starting with the first input, combine successive inputs with the listed operations from left to "
    "right, one operation per additional input. An inactive operand makes the result inactive. Otherwise "
    "apply bitwise AND, OR or XOR and replace any 3 by 0 immediately. Use two-bit unsigned integers."
)
_ALT["F06"] = "What does the complete chain return under the final flag settings?"
_TRI = [0, 1, 2, "inactive"]


def _regime(rng, level, noise):
    flags = [f"f{i}" for i in range(level + 3)]
    guards = [rng.sample(flags, rng.randint(1, level)) for _ in range(level + 1)]
    referenced = sorted(set().union(*guards))
    on = {k: 1 if k in referenced else rng.randrange(2) for k in flags}
    if rng.randrange(4) == 0:
        on[rng.choice(referenced)] = 0
    flips = [rng.choice(flags) for _ in range(level + 1)]
    for f in flips:
        on[f] ^= 1
    inputs = [[sorted(g), rng.randrange(3)] for g in guards]
    ops = rng.choices(["AND", "OR", "XOR"], weights=[1, 2, 2], k=level)
    for i in range(noise):
        k = f"f{len(flags) + i}"
        on[k] = rng.randrange(2)
        flips.insert(rng.randrange(len(flips) + 1), k)
    return dict(initial=on, flips=flips, inputs=inputs, ops=ops)


def _switches(c):
    on = c["initial"].copy()
    for f in c["flips"]:
        on[f] ^= 1
    graph = []
    for i, (guard, val) in enumerate(c["inputs"], 1):
        answer = val if all(on[k] for k in guard) else "inactive"
        graph.append(node(f"base{i}", f"What is input {i} after all flips?", _TRI, answer))
    result = graph[0]["value"]
    prev = "base1"
    for i, op in enumerate(c["ops"], 1):
        other = graph[i]["value"]
        result = (
            "inactive"
            if "inactive" in (result, other)
            else {"AND": result & other, "OR": result | other, "XOR": result ^ other}[op] % 3
        )
        end = i == len(c["ops"])
        key = "result" if end else f"op{i}"
        graph.append(
            node(
                key,
                "What is the final derived value after all flips?"
                if end
                else f"What is the intermediate value after operation {i} under the final flags?",
                _TRI,
                result,
                [prev, f"base{i + 1}"],
            )
        )
        prev = key
    n = sum(c["initial"].values())
    graph.append(
        node(
            "topic",
            "How many flags are initially on, counting unused flags?",
            [0, 1, 2, "3 or more"],
            n if n < 3 else "3 or more",
            value=n,
        )
    )
    return graph


def _switch_edit(c):
    for k, bit in sorted(c["initial"].items()):
        yield ["initial", k], 1 - bit


_extra["F06"] = _regime, _switches, _switch_edit


info["F07"] = dict(
    name="Patch chronicle",
    source="F07.json",
    status="repaired",
    review="Qwen4 patch replay. One current assertion per predicate made conflict impossible, "
    "and the draft changed input events. Use simultaneous pairs of assertions with "
    "separately patchable IDs. Superseded or withdrawn IDs cannot be corrected.",
    validation="Select the final assertion batch directly. For each of its two IDs, any "
    "withdrawal dominates, otherwise take the last correction or original.",
    difficulty="One to three assertion batches, longer histories and irrelevant late corrections.",
)
_RULES["F07"] = (
    "A filing [tick,left ID,left value,right ID,right value] replaces both previous witnesses with "
    "a simultaneous pair. A patch [tick,ID,action] applies only to a currently live witness. "
    "An action true or false corrects its value. Withdraw permanently removes that ID. Process ticks "
    "in increasing order through the cutoff inclusive. IDs are never reused. If the live witnesses "
    "disagree return conflict, if neither survives return unknown, otherwise use the surviving value."
)
_ALT["F07"] = "After processing all timely patches, what does the most recent filing establish?"
_FILE = ["as filed", "corrected to true", "corrected to false", "withdrawn"]
_RULING = ["true", "false", "conflict", "unknown"]


def _patches(rng, level, noise):
    filings, patches, ids = [], [], []
    left, right = rng.sample(list("ABCD"), level), rng.sample(list("WXYZ"), level)
    for j, (a, b) in enumerate(zip(left, right)):
        t = 5 * j + 1
        filings.append([t, a, rng.choice(_RULING[:2]), b, rng.choice(_RULING[:2])])
        ids.extend([a, b])
        for dt in (1, 2, 3, 4):
            target = rng.choice([a, b] if dt <= 2 else ids)
            patches.append([t + dt, target, rng.choice(["true", "false", "withdraw"])])
    cutoff = level * 5
    for i in range(noise):
        patches.append([cutoff + i + 1, rng.choice(ids), rng.choice(["true", "false", "withdraw"])])
    rng.shuffle(filings)
    rng.shuffle(patches)
    return dict(filings=filings, patches=patches, cutoff=cutoff)


def _chronicle(c):
    events = sorted(c["filings"] + c["patches"])
    for row in events:
        if row[0] > c["cutoff"]:
            break
        if len(row) == 5:
            _, a, va, b, vb = row
            current = {a: va, b: vb}
            changes = {a: "as filed", b: "as filed"}
        elif row[1] in current:
            _, k, action = row
            if action == "withdraw":
                del current[k]
                changes[k] = "withdrawn"
            else:
                current[k] = action
                changes[k] = "corrected to " + action
    graph = []
    for side, key, options in [("left", a, "ABCD"), ("right", b, "WXYZ")]:
        graph.append(
            node(side, f"Which {side} ID appears in the latest timely filing?", list(options), key)
        )
        graph.append(
            node(
                side + "edit",
                f"How was that latest filing's {side} witness treated by cutoff? "
                "Use the last effective patch if any.",
                _FILE,
                changes[key],
                [side],
            )
        )
    values = set(current.values())
    verdict = "unknown" if not values else "conflict" if len(values) > 1 else next(iter(values))
    graph.append(
        node(
            "result", "What value is established at cutoff?", _RULING, verdict, ["leftedit", "rightedit"]
        )
    )
    n = sum(a == "withdraw" for t, i, a in c["patches"])
    graph.append(
        node(
            "topic",
            "How many patches say withdraw, including inert or late patches?",
            [0, 1, 2, "3 or more"],
            n if n < 3 else "3 or more",
            value=n,
        )
    )
    return graph


def _patch_edit(c):
    for i in range(len(c["patches"])):
        for action in ("true", "false", "withdraw"):
            yield ["patches", i, 2], action


_extra["F07"] = _patches, _chronicle, _patch_edit


info["F08"] = dict(
    name="Repeated signed evidence",
    source="F07.json",
    status="repaired",
    review="Qwen4 signed evidence after corrections. Its three outcomes and single target "
    "item omitted repetition. Separate exact balance from weak net evidence. "
    "Astra added deduplication of a repeated delivery and explicit revision states. Sample verdicts uniformly.",
    validation="Collapse delivery IDs before applying revised weights. Reconcile net and "
    "signed gross totals against the solver's duplicate subtraction.",
    difficulty="Two to four distinct claims, partial updates, repeated delivery and distractor claims.",
)
_RULES["F08"] = (
    "Claim records are [ID,proposition,signed weight,action,replacement]. Keep uses the signed weight, "
    "revise replaces it with the signed replacement, and retract sets it to zero. For the target, use "
    "each distinct delivered claim ID once even if repeated. Exactly one target ID is delivered twice. "
    "Accept at net score at least 3, reject at most -3, choose balanced at zero and insufficient otherwise."
)
_ALT["F08"] = "How does the target fare after discounting repeat deliveries and applying all revisions?"
_EVIDENCE = ["accept", "reject", "balanced", "insufficient"]
_IDS = ["K", "L", "M", "N"]


def _repeats(rng, level, noise):
    desired = rng.choice(_EVIDENCE)
    for _ in range(1024):
        c = _draw_repeats(rng, level, noise)
        if next(n["answer"] for n in _dedup(c) if n["key"] == "result") == desired:
            return c
    raise ValueError("No evidence stream for desired verdict")


def _draw_repeats(rng, level, noise):
    records, delivered = [], []
    target = rng.choice(_PREDS)
    ids = rng.sample(_IDS, level + 1)
    repeat = rng.choice(ids)
    for i in ids + [f"D{j}" for j in range(noise)]:
        label = target if i in ids else rng.choice([x for x in _PREDS if x != target])
        action = rng.choice(["keep", "revise"] if i == repeat else ["keep", "revise", "retract"])
        records.append([i, label, rng.choice([-2, -1, 1, 2]), action, rng.choice([-2, -1, 1, 2])])
        delivered.append(i)
    delivered.append(repeat)
    rng.shuffle(records)
    rng.shuffle(delivered)
    return dict(target=target, claims=records, delivered=delivered)


def _dedup(c):
    net = {}
    for key, prop, signed, action, replacement in c["claims"]:
        if prop == c["target"]:
            net[key] = {"keep": signed, "revise": replacement, "retract": 0}[action]
    ids = [i for i in c["delivered"] if i in net]
    [twice] = [i for i in net if ids.count(i) == 2]
    repeated = net[twice]
    total = sum(net[i] for i in ids)
    score = total - repeated
    answer = (
        "accept"
        if score >= 3
        else "reject"
        if score <= -3
        else "balanced"
        if not score
        else "insufficient"
    )
    bands = ["below -2", "-2 to -1", "0 to 2", "above 2"]
    return [
        node("twice", "Which target ID has two deliveries?", _IDS, twice),
        node(
            "discount",
            "What is the revised signed weight of the repeated target claim per delivery?",
            [-2, -1, 1, 2],
            repeated,
            ["twice"],
        ),
        node(
            "gross",
            "What would the revised target total be if every delivery counted?",
            bands,
            bands[0 if total < -2 else 1 if total < 0 else 2 if total <= 2 else 3],
            value=total,
        ),
        node(
            "result",
            "What is the decision on the target proposition?",
            _EVIDENCE,
            answer,
            ["discount", "gross"],
            value=dict(answer=answer, net=score),
        ),
        node(
            "topic",
            "What replacement number appears on the first listed claim, whether used or not?",
            [-2, -1, 1, 2],
            c["claims"][0][4],
        ),
    ]


def _repeat_edit(c):
    for i, record in enumerate(c["claims"]):
        for val in (-2, -1, 1, 2):
            yield ["claims", i, 4 if record[3] == "revise" else 2], val


_extra["F08"] = _repeats, _dedup, _repeat_edit


info["F09"] = dict(
    name="Independent corroboration",
    source="F09.json",
    status="repaired",
    review="Qwen4 lineage-count windows. Fixed input tables made verdicts predictable by level "
    "and the solver counted future evidence. Vary the source map and supporting evidence, "
    "exclude future records and ask which of two claims crosses the threshold.",
    validation="Enumerate all corroborating row pairs independently of the distinct-lineage count.",
    difficulty="Two to four observations per claim with duplicates and unrelated reports.",
)
_RULES["F09"] = (
    "Each observation [tick,source,claim] supports its claim at query time T only if tick <= T <= tick + window. "
    "Each source belongs to its listed lineage. Accept a claim if valid observations support it from at "
    "least two distinct lineages. Repeated sources or different sources from one lineage cannot corroborate "
    "each other. Select the exact subset of accepted claims among Cedar and Maple."
)
_ALT["F09"] = "Which of Cedar and Maple have independent, unexpired corroboration at query time?"
_TREES = ["neither", "Cedar", "Maple", "Cedar and Maple"]


def _sources(rng, level, noise):
    groups = ["L1", "L2", "L3", rng.choice(["L1", "L2", "L3"])]
    rng.shuffle(groups)
    lineages = dict(zip(["S1", "S2", "S3", "S4"], groups))
    window = rng.randint(2, 5)
    reports = []
    for claim in ("Cedar", "Maple"):
        goal = rng.randrange(2)
        for _ in range(1024):
            draws = [(rng.randint(0, 10), rng.choice(list(lineages))) for _ in range(level + 1)]
            active = [s for t, s in draws if 8 - window <= t <= 8]
            if len(active) <= 3 and (len({lineages[s] for s in active}) > 1) == goal:
                break
        else:
            raise ValueError("No observation set for desired corroboration status")
        reports.extend([[t, s, claim] for t, s in draws])
    for _ in range(noise * 2):
        reports.append([rng.randint(0, 10), rng.choice(list(lineages)), rng.choice(["Cedar2", "Maple2"])])
    rng.shuffle(reports)
    return dict(T=8, window=window, lineage=lineages, observations=reports)


def _corroborate(c):
    graph, accepted, proofs = [], [], {}
    for claim in ("Cedar", "Maple"):
        valid = {
            i: s
            for i, (t, s, k) in enumerate(c["observations"], 1)
            if k == claim and t <= c["T"] <= t + c["window"]
        }
        by_line = {}
        for i, source in valid.items():
            by_line.setdefault(c["lineage"][source], []).append(i)
        graph.append(
            node(
                "valid" + claim,
                f"How many valid observation rows concern {claim}, including repeats?",
                range(4),
                len(valid),
                value=dict(answer=len(valid), rows=list(valid)),
            )
        )
        graph.append(
            node(
                claim,
                f"How many distinct lineages validly support {claim}?",
                range(4),
                len(by_line),
                ["valid" + claim],
            )
        )
        if len(by_line) >= 2:
            accepted.append(claim)
        proofs[claim] = sorted(
            sorted([a, b])
            for k, A in by_line.items()
            for j, B in by_line.items()
            if k < j
            for a in A
            for b in B
        )
    answer = " and ".join(accepted) or "neither"
    graph.append(
        node(
            "result",
            "Which of Cedar and Maple are accepted?",
            _TREES,
            answer,
            ["Cedar", "Maple"],
            value=dict(answer=answer, proofs=proofs),
        )
    )
    graph.append(
        node(
            "topic",
            "What source is on the first listed observation?",
            ["S1", "S2", "S3", "S4"],
            c["observations"][0][1],
        )
    )
    return graph


def _source_edit(c):
    for i, (t, s, k) in enumerate(c["observations"]):
        for source in c["lineage"]:
            yield ["observations", i, 1], source
        if t <= c["T"] <= t + c["window"]:
            yield ["observations", i, 0], 0
        elif (
            sum(key == k and tick <= c["T"] <= tick + c["window"] for tick, _, key in c["observations"])
            < 3
        ):
            yield ["observations", i, 0], c["T"]


_extra["F09"] = _sources, _corroborate, _source_edit


info["F10"] = dict(
    name="Delayed defeat and reinstatement",
    source="F09.json",
    status="repaired",
    review="Qwen4 delayed defeaters. Draft depended on shuffled order for ties and returned "
    "not-believed in the absence of any support. Fix support-before-defeat ties and "
    "distinguish reinstatement from uninterrupted support. Sample each status before events.",
    validation="Compare first and latest support against the latest matured defeat, independent "
    "of the reference event replay.",
    difficulty="Two to four supports and two to four potential defeaters with unrelated events.",
)
_RULES["F10"] = (
    "Rows are [issue tick,claim,type,delay]. For the target, support creates belief at issue. A defeat "
    "removes belief at issue plus delay, including one issued before the first support. Process activations "
    "through the query tick inclusive. At equal ticks apply supports first. A defeat without live belief "
    "has no effect. If no support has yet occurred choose unsupported. If currently without belief after "
    "support choose defeated. If believed choose reinstated if belief was ever removed, uninterrupted otherwise."
)
_ALT["F10"] = (
    "Considering the target's support and matured defeats through the query tick, which status applies?"
)
_FINAL = ["unsupported", "defeated", "uninterrupted", "reinstated"]


def _delays(rng, level, noise):
    target = rng.choice(_PREDS)
    goal = rng.choice(_FINAL)

    def row(claim, op):
        if op == "support":
            return [rng.choice([2, 3, 4, 5, 6]), claim, op, 0]
        return [rng.randint(1, 3), claim, op, rng.randint(1, 3)]

    for _ in range(1024):
        rows = [row(target, op) for op in ("support", "defeat") for _ in range(level + 1)]
        c = dict(target=target, query=4, rows=rows)
        if next(n["answer"] for n in _replay(c) if n["key"] == "result") == goal:
            break
    else:
        raise ValueError("No suitable activation sequence")
    for _ in range(2 * noise):
        rows.append(
            row(rng.choice([k for k in _PREDS if k != target]), rng.choice(["support", "defeat"]))
        )
    rng.shuffle(rows)
    return c


def _replay(c):
    events = sorted(
        (t + delay, op == "defeat")
        for t, k, op, delay in c["rows"]
        if k == c["target"] and t + delay <= c["query"]
    )
    first = last = defeat = "none"
    held = removed = False
    for tick, revoke in events:
        if revoke:
            defeat = tick
            removed |= held
            held = False
        else:
            if first == "none":
                first = tick
            last = tick
            held = True
    verdict = (
        "unsupported"
        if first == "none"
        else "defeated"
        if not held
        else "reinstated"
        if removed
        else "uninterrupted"
    )
    n = sum(t == 1 for t, *_ in c["rows"])
    times = [2, 3, 4, "none"]
    return [
        node("first", "When was the first target support by query time?", times, first),
        node("last", "When was the latest target support by query time?", times, last),
        node(
            "defeat",
            "When did the latest target defeat mature by query time, including ignored activations?",
            times,
            defeat,
        ),
        node(
            "result",
            "What is the target belief status at query time?",
            _FINAL,
            verdict,
            ["first", "last", "defeat"],
        ),
        node(
            "topic",
            "How many rows across all claims were issued at tick 1?",
            [0, 1, 2, "3 or more"],
            n if n < 3 else "3 or more",
            value=n,
        ),
    ]


def _delay_edit(c):
    for i, row in enumerate(c["rows"]):
        if row[2] == "defeat":
            for lag in (1, 2, 3):
                yield ["rows", i, 3], lag
    for i, row in enumerate(c["rows"]):
        if row[2] == "support":
            for t in (2, 3, 4, 5):
                yield ["rows", i, 0], t


_extra["F10"] = _delays, _replay, _delay_edit
