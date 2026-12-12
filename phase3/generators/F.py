"""Belief updates and time-sensitive evidence from reviewed Qwen4 proposals."""
from copy import deepcopy
from common import node

info = {
    "F01": dict(name="As-of interval ledger", source="F01.json", status="repaired",
                review="Qwen4 design A. Use the proposed longest-positive and newer-negative rule. "
                       "Draft conflated a defeated positive with unknown, mixed 'known' with 'valid' and "
                       "claimed ties unreachable. Distinguish negative-only and overriding negatives. "
                       "Allow retrospective filings, exclude latest filing tick and fully order ties.",
                validation="Materialize per-tick coverage and eliminate dominated assertions pairwise. "
                           "Recompute the verdict directly from attacks on the positive winner.",
                difficulty="One to three possible covering claims per sign plus unrelated predicates."),
    "F02": dict(name="Snapshot revision with stale tokens", source="F01.json", status="repaired",
                review="Qwen4 design B. Keep the five operations and token lifecycle. The draft formats a "
                       "string as an integer, ignores high reports, and can revert invalid snapshots. "
                       "Use well-nested restores, token history outside snapshots and four source-aware verdicts.",
                validation="Assign freshness by first occurrence in the full stream, erase rolled-back spans "
                           "and read surviving evidence backwards, without a forward belief machine.",
                difficulty="Longer initial revision and deeper nesting, interspersed unrelated updates."),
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
        entries.append([j + 7, rng.choice([p for p in _PREDS if p != target]),
                        rng.randrange(9), start, end, rng.choice(_SIGNS)])
    rng.shuffle(entries)
    return dict(target=target, event=tick, entries=entries)


def _pipeline(rng, level, noise):
    atoms = ["p0", "p1", "p2", "p3"]
    target = rng.choice(atoms)
    steps = []

    def update(i):
        return rng.choice([["assert", target, "+", f"b{i}"], ["report", target, "+", "high"],
                           ["retract", target], ["report", target, "-", "high"]])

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
        steps.insert(rng.randrange(len(steps)), ["report", atom, rng.choice(_SIGNS), rng.choice(["low", "high"])])
    steps.extend([["assert", target, rng.choice(_SIGNS), tok] for tok in tail])
    return dict(target=target, steps=steps)


def make(g, rng, level, noise):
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
        node("pos", "Which positive entry ID is selected for the target after filtering?",
             [1, 2, 3, "none"], pos[0] if pos else "none", ["latest"]),
        node("neg", "Which negative entry ID is selected for the target after filtering?",
             [4, 5, 6, "none"], neg[0] if neg else "none", ["latest"]),
        node("result", "What is the target verdict for the event tick?", _VERDICTS, answer, ["pos", "neg"]),
        node("topic", "How many entries across all predicates were issued before tick 3?",
             [0, 1, 2, "3 or more"], n if n < 3 else "3 or more", value=n),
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
        node("used", "Which tail tokens have already been used before either tail step?", _MASK, _MASK[mask]),
        node("middle", "What is the target state immediately after the first tail step?",
             _STATES, middle, ["saved", "used"]),
        node("result", "What is the final state of the target?", _STATES, end, ["middle", "used"]),
        node("topic", "How many reports occur across all atoms, including undone or ignored reports?",
             [0, 1, 2, "3 or more"], n if n < 3 else "3 or more", value=n),
    ]


def solve(g, case):
    return {"F01": _ruling, "F02": _revision}[g](case)


def mutate(g, case):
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
