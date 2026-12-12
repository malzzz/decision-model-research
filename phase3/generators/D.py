"""Synthetic execution semantics. IDs have no meaning beyond equality."""

from collections import Counter
from copy import deepcopy

from common import node

info = {
    "D01": dict(
        name="Net participant shape with a fee collector",
        source="D01.json",
        status="repaired",
        review="Qwen compared conserved totals, making non-fee distributions and collections unreachable. It also sampled three peers from two. Keep transfer leaves and the sink. Compare counts by sign after netting, let the sink take precedence, and vary depth within each economic class.",
        validation="Per-account incoming and outgoing partitions, all-token conservation and an explicit truth table. Apply a bijection to all IDs.",
        difficulty="Nested frames and additional offsetting legs on the main token. Unrelated token transfers.",
    ),
    "D02": dict(
        name="Missing reserve movement from partial event logs",
        source="D01.json",
        status="repaired",
        review="Qwen sampled signed postings independently while requiring zero sum, added different assets together and proposed an invalid counterfactual. Retain the reserve invariant and economic labels. Omit only reserve postings, reconstruct each from outsiders, specify exact sign semantics, and keep the number of rows independent of the action.",
        validation="Recover the reserve account via per-token double-entry accounting, validate exclusive sign patterns and independently permute identifiers.",
        difficulty="Longer outsider journals including offsetting signed movements. Unrelated third-asset entries.",
    ),
}

_RULES = {
    "D01": (
        "Each successful call frame has a path and leaves [sender, receiver, token, units]. Count every leaf once, "
        "including nested frames. Net only the focus token, credit minus debit. A positive net at the collector means "
        "fee-bearing, overriding all other classes. Otherwise compare participant counts, excluding the collector. "
        "More net gainers than net payers means distribution, fewer means collection, and equal counts mean rebalance. "
        "Participants with zero net are neither gainers nor payers."
    ),
    "D02": (
        "In this transaction the log lists all balance changes except those at one reserve. Each row gives "
        "[account, token, signed units]. Positive credits, negative debits. All tokens are conserved individually. "
        "Infer reserve changes for both listed pool assets only. A gain in at least one with no loss means deposit, "
        "a loss with no gain means withdrawal, opposite movements mean swap, and zero changes in both mean transfer "
        "among outsiders. Other tokens are outside this pool."
    ),
}

_FLOW = ("distribution", "collection", "rebalance", "fee-bearing")
_NET = ("loss", "flat", "gain of one", "gain of at least two")
_SIGNS = ("more gainers", "more payers", "equal positive counts", "both counts zero")
_EVENTS = ("deposit", "withdrawal", "swap", "transfer")


def _ids(rng):
    return ["0x%04x" % i for i in rng.sample(range(65536), 8)]


def _flow(rng, level, noise):
    a, b, c, sink, focus, other, _, _ = _ids(rng)
    legs = []
    for peer in [b, c]:
        legs.extend([[a, peer, focus, rng.randint(1, 6)], [peer, a, focus, rng.randint(1, 6)]])
    base = rng.randint(1, 6)
    fee = rng.choice([0, 0, 0, rng.randint(1, 3)])
    legs.extend([[a, sink, focus, base + fee], [sink, a, focus, base]])
    for _ in range(level - 1):
        u, v = rng.sample([a, b, c], 2)
        legs.extend([[u, v, focus, rng.randint(1, 5)], [v, u, focus, rng.randint(1, 5)]])
    for _ in range(noise):
        u, v = rng.sample([a, b, c, sink], 2)
        legs.append([u, v, other, rng.randint(1, 6)])
    rng.shuffle(legs)
    frames = [dict(path=[0] * (i + 1), leaves=legs[i::level]) for i in range(level)]
    return dict(participants=rng.sample([a, b, c], 3), collector=sink, focus=focus, frames=frames)


def _flow_steps(c):
    delta = Counter()
    for frame in c["frames"]:
        for src, dst, t, n in frame["leaves"]:
            if t == c["focus"]:
                delta[src] -= n
                delta[dst] += n
    steps = []
    for i, who in enumerate(c["participants"], 1):
        v = delta[who]
        steps.append(
            node(
                "net" + str(i),
                f"What is the focus-token net category of participant {i} in listed order?",
                _NET,
                _NET[max(0, min(3, v + 1))],
                value=v,
            )
        )
    counts = [n["answer"] for n in steps]
    gains = counts.count(_NET[2]) + counts.count(_NET[3])
    losses = counts.count(_NET[0])
    shape = 0 if gains > losses else 1 if losses > gains else 2 if gains else 3
    steps.append(
        node(
            "counts",
            "How do participant counts compare after netting the focus token?",
            _SIGNS,
            _SIGNS[shape],
            ["net1", "net2", "net3"],
        )
    )
    fee = delta[c["collector"]]
    steps.append(node("sink", "What is the collector’s net gain in focus-token units?", range(4), fee))
    steps.append(
        node(
            "result",
            "Which economic class describes the focus-token flows?",
            _FLOW,
            _FLOW[3 if fee else min(2, shape)],
            ["counts", "sink"],
        )
    )
    steps.append(
        node(
            "topic",
            "Who sent the first listed leaf of the first frame?",
            ["participant 1", "participant 2", "participant 3", "collector"],
            ["participant 1", "participant 2", "participant 3", "collector"][
                (c["participants"] + [c["collector"]]).index(c["frames"][0]["leaves"][0][0])
            ],
        )
    )
    return steps


def _events(rng, level, noise):
    a, b, x, y, z, r, _, _ = _ids(rng)
    rows = []
    for tok in [x, y]:
        gross = rng.randint(2, 8)
        change = rng.choice([-1, -1, 0, 0, 0, 0, 1, 2])
        u, v = rng.sample([a, b], 2)
        rows.extend([[u, tok, gross], [v, tok, -gross - change]])
        for _ in range(level - 1):
            n = rng.randint(1, 8)
            u, v = rng.sample([a, b], 2)
            rows.extend([[u, tok, n], [v, tok, -n]])
    for _ in range(noise):
        rows.append([rng.choice([a, b]), z, rng.choice([-2, -1, 1, 2])])
    rng.shuffle(rows)
    return dict(reserve=r, pool_assets=[x, y], log=rows)


def _event_steps(c):
    steps = []
    flags = set()
    for i, t in enumerate(c["pool_assets"], 1):
        net = -sum(q for a, token, q in c["log"] if token == t)
        steps.append(
            node(
                "reserve" + str(i),
                f"What is the signed reserve change for pool asset {i} in listed order?",
                [-1, 0, 1, 2],
                net,
            )
        )
        if net:
            flags.add(net > 0)
    action = (
        _EVENTS[2]
        if len(flags) == 2
        else _EVENTS[0]
        if True in flags
        else _EVENTS[1]
        if flags
        else _EVENTS[3]
    )
    steps.append(
        node(
            "result",
            "Which economic operation does the pool record?",
            _EVENTS,
            action,
            ["reserve1", "reserve2"],
        )
    )
    signs = ["credit, credit", "credit, debit", "debit, credit", "debit, debit"]
    a, b = c["log"][:2]
    steps.append(
        node(
            "topic",
            "What are the directions of the first two listed outsider entries, in order?",
            signs,
            signs[2 * (a[2] < 0) + (b[2] < 0)],
        )
    )
    return steps


_MAKE = {"D01": _flow, "D02": _events}
_SOLVE = {"D01": _flow_steps, "D02": _event_steps}
_PARAPHRASE = {
    "D01": "After applying the collector rule, how should the focus-token movement be classified?",
    "D02": "Which transaction type follows from the inferred changes in the two pool assets?",
}


def make(g, rng, level, noise):
    return _MAKE[g](rng, level, noise)


def rules(g):
    return _RULES[g]


def solve(g, case):
    return _SOLVE[g](case)


def paraphrase(g, case):
    return _PARAPHRASE[g]


def rename(g, case):
    def relabel(v):
        if isinstance(v, dict):
            return {relabel(k): relabel(val) for k, val in v.items()}
        if isinstance(v, list):
            return [relabel(item) for item in v]
        if isinstance(v, str) and v.startswith("0x"):
            return "0x%04x" % (int(v[2:], 16) ^ 0xFFFF)
        return v

    return relabel(case)


_OTHER_EDITS = {}


def _alternatives(g, c):
    if g in _OTHER_EDITS:
        yield from _OTHER_EDITS[g](c)
        return
    if g == "D01":
        rows = [row for frame in c["frames"] for row in frame["leaves"] if row[2] == c["focus"]]
        incoming = next(row for row in rows if row[1] == c["collector"])
        refund = next(row for row in rows if row[0] == c["collector"])
        yield incoming, 3, [refund[3], refund[3] + 1]
    elif g == "D02":
        for t in c["pool_assets"]:
            current = -sum(row[2] for row in c["log"] if row[1] == t)
            for row in c["log"]:
                if row[1] == t:
                    yield (
                        row,
                        2,
                        [row[2] + current - new for new in (-1, 0, 1, 2) if row[2] + current - new],
                    )


def mutate(g, case):
    c = deepcopy(case)

    def answer():
        return next(n["answer"] for n in solve(g, c) if n["key"] == "result")

    previous = answer()
    for obj, key, choices in _alternatives(g, c):
        old = obj[key]
        for x in choices:
            obj[key] = x
            if answer() != previous:
                return c
        obj[key] = old
    return None


# Quorum and historical trace baselines
info.update(
    {
        "D03": dict(
            name="Claim status at a log cutoff",
            source="D03.json",
            status="repaired",
            review="The proposed solver counted future attestations, triggered the deadline from incidental log rows and did not consume its purported gap parent. Retain the code and amount gate, finalization and quorum. Enforce snapshot semantics and require quorum by the final signal, with explicit tie priority.",
            validation="Chronological sweep including simultaneous attestations and signals. Independently derive the status via disjoint temporal predicates.",
            difficulty="Additional low-value and out-of-window events at higher levels. Unrelated codes interleave.",
        ),
        "D04": dict(
            name="Behavioral match from a nested transfer trace",
            source="D03.json",
            status="redesigned",
            review="Qwen used a self-parenting node at level three, ignored the call hierarchy and read a preformed glyph. Retain the nearest-baseline classifier with index tie-breaks. Use three equal-length observations, reconstructed from opaque transfers in a specified subtree, and supply the reference behaviors explicitly.",
            validation="Recover descendants by expansion rather than following parent links. Score matching positions and use earliest best. Check node permutation and tie cases.",
            difficulty="Extra wrapper depth in the target subtree. Concurrent off-path leaves.",
        ),
    }
)
_RULES.update(
    {
        "D03": (
            "Read all claim events [tick, actor, code, quantity] through tick T inclusive. Each row whose code is in "
            "attest_codes and quantity is at least 2 counts once, including repeated actors. Only signal_code rows can "
            "finalize. A signal works if quorum has been reached by its tick, including same-tick attestations. "
            "No attestations means awaiting, even after the deadline. Otherwise an effective signal means finalized. "
            "Without one the claim is escalated if quorum was met or T reached the deadline, open otherwise."
        ),
        "D04": (
            "Frames [id, parent, transfers] form one call tree. Take just the target frame and its descendants. "
            "Order their [index, sender, recipient] transfers of one token by index. Compare endpoints to the two "
            "controlled accounts. Encode entering control as R, leaving as S, both controlled as I and neither as X. "
            "Classify the three-symbol history by the reference with fewest differing positions, breaking ties by "
            "earliest listed reference."
        ),
    }
)


def _claim(rng, level, noise):
    ids = _ids(rng)
    actors, codes = ids[:4], ids[4:]
    # Include the same three signal slots in every log. Some slots carry other codes.
    events = [
        [tick, rng.choice(actors), rng.choice([codes[2], codes[3]]), rng.randint(1, 4)]
        for tick in [5, 8, 11]
    ]
    for _ in range(3):
        events.append([rng.randint(1, 12), rng.choice(actors), rng.choice(codes[:2]), rng.randint(1, 3)])
    cutoff = rng.choice([7, 9, 11, 12])
    for _ in range(level - 1):
        events.append([rng.randint(1, 12), rng.choice(actors), rng.choice(codes[:2]), 1])
        events.append([cutoff + rng.randint(1, 3), rng.choice(actors), rng.choice(codes[:2]), 3])
    for _ in range(noise):
        events.append([rng.randint(1, 12), rng.choice(actors), codes[3], rng.randint(1, 4)])
    rng.shuffle(events)
    return dict(
        actors=actors,
        attest_codes=codes[:2],
        signal_code=codes[2],
        T=cutoff,
        deadline=rng.randint(7, 13),
        quorum=rng.choice([1, 2, 2, 3]),
        events=events,
    )


def _claim_steps(c):
    rows = [r for r in c["events"] if r[0] <= c["T"]]
    ticks = [t for t, a, k, n in rows if k in c["attest_codes"] and n >= 2]
    last = max([t for t, a, k, n in rows if k == c["signal_code"]], default=0)
    prior = sum(t <= last for t in ticks)
    if not ticks:
        status = "awaiting"
    elif prior >= c["quorum"]:
        status = "finalized"
    elif len(ticks) >= c["quorum"] or c["T"] >= c["deadline"]:
        status = "escalated"
    else:
        status = "open"
    return [
        node("last", "At what tick was the latest signal through T?", ["none", 5, 8, 11], last or "none"),
        node(
            "prior",
            "How many attestations had accumulated through the latest signal by T, counting zero if absent?",
            range(4),
            prior,
            ["last"],
        ),
        node("count", "How many attestations count through T?", range(4), len(ticks)),
        node(
            "result",
            "What is the claim status at T?",
            ["awaiting", "open", "escalated", "finalized"],
            status,
            ["prior", "count"],
        ),
        node(
            "topic",
            "Which actor-list position emitted the first listed row, counting from one?",
            range(1, 5),
            1 + c["actors"].index(c["events"][0][1]),
        ),
    ]


def _claim_edits(c):
    # Preserve T so additional out-of-window attestations stay outside the horizon.
    unused = "0x%04x" % next(
        i for i in range(9) if "0x%04x" % i not in c["attest_codes"] + [c["signal_code"]] + c["actors"]
    )
    for row in c["events"]:
        if row[2] in c["attest_codes"] and row[3] >= 2 and row[0] <= c["T"]:
            yield row, 3, [1]
            yield row, 0, [1, c["T"], c["T"] + 1]
        if row[2] == c["signal_code"]:
            yield row, 2, [unused]
    yield c, "quorum", [1, 2, 3]
    yield c, "deadline", [7, 13]


def _history(rng, level, noise):
    a, b, x, y, *_ = _ids(rng)
    frame_ids = ["0x%04x" % k for k in rng.sample(range(65536), 13) if "0x%04x" % k not in (a, b, x, y)]
    root, target = frame_ids[:2]
    frames = [[root, None, []], [target, root, []]]
    parent = target
    for i in range(level - 1):
        wrapper = frame_ids[2 + i]
        frames.append([wrapper, parent, []])
        parent = wrapper
    times = rng.sample(range(1, 20), 5)
    for i in range(3):
        u, v = rng.sample([a, b, x, y], 2)
        frames.append([frame_ids[4 + i], parent, [[times[i], u, v]]])
    for i in range(noise):
        u, v = rng.sample([a, b, x, y], 2)
        frames.append([frame_ids[7 + i], root, [[times[3 + i], u, v]]])
    rng.shuffle(frames)
    refs = [["funding", "RIR"], ["distribution", "ISS"], ["transit", "RSX"], ["rebalance", "SRI"]]
    rng.shuffle(refs)
    return dict(controlled=[a, b], target=target, frames=frames, references=refs)


def _history_steps(c):
    tree = {k: p for k, p, _ in c["frames"]}

    def inside(k):
        while k and k != c["target"]:
            k = tree[k]
        return k == c["target"]

    rows = sorted(r for k, p, rs in c["frames"] if inside(k) for r in rs)
    transfers = []
    steps = []
    for i, (_, u, v) in enumerate(rows, 1):
        char = "XRSI"[(u in c["controlled"]) * 2 + (v in c["controlled"])]
        transfers.append(char)
        steps.append(
            node(
                "symbol" + str(i), f"Which symbol represents transfer {i} in target order?", "XRSI", char
            )
        )
    errors = []
    for i, (name, profile) in enumerate(c["references"], 1):
        dist = sum(a != b for a, b in zip(transfers, profile))
        errors.append(dist)
        steps.append(
            node(
                "error" + str(i),
                f"How many positions differ from reference {i}?",
                range(4),
                dist,
                ["symbol1", "symbol2", "symbol3"],
            )
        )
    match = c["references"][errors.index(min(errors))][0]
    steps.append(
        node(
            "result",
            "Which reference behavior best matches the target?",
            ["funding", "distribution", "transit", "rebalance"],
            match,
            ["error1", "error2", "error3", "error4"],
        )
    )
    steps.append(
        node(
            "topic",
            "How many transfers occur outside the target subtree?",
            range(4),
            sum(len(rs) for k, p, rs in c["frames"] if not inside(k)),
        )
    )
    return steps


def _history_edits(c):
    options = sorted(
        set(c["controlled"]) | {v for k, p, rs in c["frames"] for t, a, b in rs for v in (a, b)}
    )
    for k, p, rs in c["frames"]:
        for row in rs:
            for i in [1, 2]:
                yield row, i, [o for o in options if o != row[3 - i]]


_MAKE.update(D03=_claim, D04=_history)
_SOLVE.update(D03=_claim_steps, D04=_history_steps)
_OTHER_EDITS.update(D03=_claim_edits, D04=_history_edits)
_PARAPHRASE.update(
    D03="Which lifecycle stage applies to this claim as of tick T?",
    D04="After tie-breaking, which historical pattern is closest to the selected call history?",
)


info.update(
    {
        "D05": dict(
            name="Primary settlement path",
            source="D05.json",
            status="redesigned",
            review="Qwen returned truth, omitted child arrays on non-root nodes, mapped an undefined redeem tag, and read the shallowest edge despite requiring the deepest. Keep primary-path pruning and four actions. Infer from custody changes and movement multiplicity on that path, with no incidental flags.",
            validation="Propagate root-to-frame custody effects down the tree and cross-check liquid and escrow changes sum to zero.",
            difficulty="Longer path through the execution tree. Extra sibling frames.",
        ),
        "D06": dict(
            name="Equivalence of proposed swap schedules",
            source="D05.json",
            status="redesigned",
            review="Qwen read truth to identify missing authorization, doubled an amount without breaking conservation, and could never sample a no-op. Preserve ordered unit swaps, grant timing and account balances. Use explicit batch grants and test feasibility from all prefixes before comparing to the starting portfolio.",
            validation="Closed-form signed prefix sums, balance bounds and explicit permit-count checks independent of the simulator.",
            difficulty="Four to eight scheduled swaps across frames, plus unrelated accounts.",
        ),
    }
)
_RULES.update(
    {
        "D05": (
            "Frames [id, parent, quantity, source bucket, destination bucket] record independent transfers of one asset "
            "between accounts. L is liquid and E escrowed. Zero means no transfer. Each transfer debits its source and "
            "credits its destination. The primary path runs from the root through the sink, inclusive. Analyze only this path. Classify "
            "a net increase in escrowed units as stake and a net decrease as redeem. With no change, classify two or "
            "more positive transfers as route and at most one as settle."
        ),
        "D06": (
            "A proposed execution has frames [account, grant tick, legs]. Each leg [tick, input asset] swaps one unit "
            "for one unit of the other asset. Take all target-account legs in increasing tick order. Each must have tick "
            "strictly greater than its own frame’s grant tick. Simulate all legs even if a rule fails. Classify any "
            "timing violation as order failure. Otherwise classify any negative intermediate or final balance as "
            "insufficient. If feasible, classify identical starting and ending balances as round trip and any other "
            "schedule as equivalent to a single net exchange. Opening balances follow the asset list."
        ),
    }
)


def _path(rng, level, noise):
    ids = _ids(rng)
    length = level + 2
    rows = []
    for i in range(length + noise):
        par = None if i == 0 else ids[i - 1] if i < length else rng.choice(ids[: length - 1])
        qty = 1 if i == 0 else rng.choice([0, 0, 1, 1])
        rows.append([ids[i], par, qty, rng.choice("EL"), rng.choice("EL")])
    rng.shuffle(rows)
    return dict(sink=ids[length - 1], frames=rows)


def _count_node(key, question, count):
    options = ["0", "1", "2", "3 or more"]
    return node(key, question, options, options[min(count, 3)], value=count)


def _path_steps(c):
    frames = {k: (p, q, a, b) for k, p, q, a, b in c["frames"]}
    k = c["sink"]
    active = enter = leave = 0
    while k:
        k, n, u, v = frames[k]
        active += n > 0
        enter += n * (u == "L" and v == "E")
        leave += n * (u == "E" and v == "L")
    kinds = ["stake", "redeem", "route", "settle"]
    status = 0 if enter > leave else 1 if enter < leave else 2 if active > 1 else 3
    return [
        _count_node("active", "How many positive transfers are on the primary path?", active),
        _count_node("enter", "How many units move from liquid to escrow along the primary path?", enter),
        _count_node("leave", "How many units move from escrow to liquid along the primary path?", leave),
        node(
            "result",
            "What is the economic class of the primary path?",
            kinds,
            kinds[status],
            ["active", "enter", "leave"],
        ),
        node("topic", "How many frames lie off the primary path?", range(4), _offpath(c)),
    ]


def _offpath(c):
    remaining = {k: p for k, p, *_ in c["frames"]}
    k = c["sink"]
    while k:
        k = remaining.pop(k)
    return len(remaining)


def _path_edits(c):
    for row in c["frames"]:
        yield row, 3, "LE"
        yield row, 4, "LE"
        if row[1] is not None:
            yield row, 2, [0, 1]


def _schedule(rng, level, noise):
    a, b, x, y, *_ = _ids(rng)
    n = 2 + 2 * level
    ticks = rng.sample(range(1, 40), n)
    frames = []
    for j in range(2):
        when = ticks[j::2]
        cutoff = min(when) + rng.choice([-2, -1, -1, -1, -1, -1, -1, 0])
        frames.append([a, max(0, cutoff), [[t, rng.choice([x, y])] for t in when]])
    for i in range(noise):
        frames.append([b, rng.randint(1, 20), [[40 + i, rng.choice([x, y])]]])
    rng.shuffle(frames)
    count = rng.choice([1, 2, 3])
    return dict(target=a, assets=[x, y], opening=[count, 4 - count], frames=frames)


def _schedule_steps(c):
    legs = sorted((t, inp, g) for k, g, items in c["frames"] if k == c["target"] for t, inp in items)
    bal = c["opening"][:]
    late = negative = 0
    for t, inp, g in legs:
        late += int(t <= g)
        idx = c["assets"].index(inp)
        bal[idx] -= 1
        bal[1 - idx] += 1
        negative += int(min(bal) < 0)
    change = bal[0] - c["opening"][0]
    classes = ["order failure", "insufficient", "round trip", "equivalent to a single net exchange"]
    idx = 0 if late else 1 if negative else 2 if not change else 3
    return [
        _count_node(
            "early", "How many target legs occur by their own grant tick, including equality?", late
        ),
        _count_node(
            "negative", "How many target legs leave either simulated balance negative?", negative
        ),
        _count_node(
            "distance",
            "How large is the absolute change in simulated holdings of the first asset?",
            abs(change),
        ),
        node(
            "result",
            "How should this proposed execution be classified?",
            classes,
            classes[idx],
            ["early", "negative", "distance"],
        ),
        node(
            "topic",
            "How many frames belong to accounts other than the target?",
            range(4),
            sum(k != c["target"] for k, g, legs in c["frames"]),
        ),
    ]


def _schedule_edits(c):
    for k in c["frames"]:
        if k[0] == c["target"]:
            for leg in k[2]:
                yield leg, 1, c["assets"]
            yield k, 1, [0, min(t for t, v in k[2])]


_MAKE.update(D05=_path, D06=_schedule)
_SOLVE.update(D05=_path_steps, D06=_schedule_steps)
_OTHER_EDITS.update(D05=_path_edits, D06=_schedule_edits)
_PARAPHRASE.update(
    D05="Which category applies when only the root-to-sink path is considered?",
    D06="Which outcome follows from the grant, solvency and final-balance rules?",
)


info.update(
    {
        "D07": dict(
            name="Custody movement versus contract postings",
            source="D07.json",
            status="redesigned",
            review="Qwen used overlapping entities, double-counted transfers and proposed a record classification with unrelated fee parents. Retain movement, ledger and approval evidence. Reconcile per-asset cross-boundary outflows against postings under one frame prefix and classify both kinds of unsupported amounts.",
            validation="Construct external custodial balances, verify aggregate conservation and compare deficits to ledger entries by asset without netting across assets.",
            difficulty="Two to four tracked assets. Additional off-prefix records.",
        ),
        "D08": dict(
            name="Bilateral exchange after mirror matching",
            source="D07.json",
            status="repaired",
            review="Qwen matched amounts across different tokens and reused twins with no multiplicity limit. It sometimes counted unmatched internal postings as real movement. Keep the exact offset idea with signed counterparty, asset and quantity identity. Count complete reciprocal asset pairs once per counterparty.",
            validation="Expand the journal to lists of explicit individual report records and remove each mirror once. Match the surviving debit and credit identities per pair.",
            difficulty="One to three ordered asset pairs for each of four parties. Extra incompatible journal records.",
        ),
    }
)
_RULES.update(
    {
        "D07": (
            "For the target call path and its descendants only, reconcile the listed assets independently. "
            "Rows are [path, kind code, asset, from, to, units]. The kind table identifies actual transfers, internal "
            "ledger debits and spending approvals. Only transfers move assets. For each asset compare gross units sent "
            "by a member of the controlled group to a nonmember with gross ledger debits on that same boundary. "
            "Approvals count toward neither. A transfer surplus indicates unbooked movement and a debit surplus "
            "indicates unsupported books. Report which discrepancies occur anywhere, without offsetting across assets."
        ),
        "D08": (
            "The focal account exchanges assets with four listed partners. Reports [partner, asset, signed units] "
            "use the partner perspective. A positive number means the partner received from the focal account. "
            "The separate ledger contains internal mirror notices in the same format, each cancelling at most one "
            "report with the same partner, same asset and exactly opposite signed units. Ignore unused notices. "
            "Each listed asset pair [X,Y] counts once for a partner with a surviving receipt of X and a surviving "
            "payment of Y. Pick the partner with the most complete pairs, even if all have zero. Break ties using "
            "the earliest entry in the priority list."
        ),
    }
)


def _reconcile(rng, level, noise):
    a, b, x, y, t, debit, p, _ = _ids(rng)
    assets = [
        "0x%04x" % k
        for k in rng.sample(range(65536), 12)
        if "0x%04x" % k not in (a, b, x, y, t, debit, p)
    ][: level + 1]
    steps = []
    for tok in assets:
        qty = rng.randint(1, 4)
        count = rng.choice([qty, rng.randint(1, 4)])
        for kind, n in [(t, qty), (debit, count), (p, rng.randint(1, 4))]:
            steps.append(
                [rng.choice([[0], [0, 1]]), kind, tok, rng.choice([a, b]), rng.choice([x, y]), n]
            )
        steps.append([[0, 1], rng.choice([t, debit]), tok, a, b, rng.randint(1, 4)])
    for _ in range(noise):
        steps.append([[1], rng.choice([t, debit]), rng.choice(assets), b, x, rng.randint(1, 4)])
    rng.shuffle(steps)
    return dict(
        assets=assets,
        controlled=[a, b],
        kinds=dict(transfer=t, debit=debit, approval=p),
        target=[0],
        rows=steps,
    )


def _reconcile_steps(c):
    group = c["controlled"]
    orders = c["kinds"]
    selected = [r for r in c["rows"] if r[0][: len(c["target"])] == c["target"]]
    out, flags = [], set()
    for i, asset in enumerate(c["assets"], 1):
        legs = [
            (k, n) for path, k, t, a, b, n in selected if t == asset and a in group and b not in group
        ]
        x = sum(n for k, n in legs if k == orders["transfer"])
        y = sum(n for k, n in legs if k == orders["debit"])
        if x != y:
            flags.add(x > y)
        out.append(
            node(
                "moving" + str(i),
                f"How many units of listed asset {i} actually leave control in scope?",
                range(1, 5),
                x,
            )
        )
        out.append(
            node(
                "book" + str(i),
                f"How many units of listed asset {i} are debited across the boundary in scope?",
                range(1, 5),
                y,
            )
        )
    choices = ["neither", "unbooked movement only", "unsupported books only", "both"]
    pick = int(True in flags) + 2 * int(False in flags)
    out.append(
        node(
            "result",
            "Which discrepancies occur in the target subtree?",
            choices,
            choices[pick],
            [n["key"] for n in out],
        )
    )
    out.append(
        node(
            "topic",
            "How many listed records fall outside the target subtree?",
            range(4),
            len(c["rows"]) - len(selected),
        )
    )
    return out


def _reconcile_edits(c):
    for row in c["rows"]:
        yield row, 5, range(1, 5)


def _mirrors(rng, level, noise):
    partners = _ids(rng)[:4]
    assets = ["0x%04x" % k for k in rng.sample(range(65536), 12) if "0x%04x" % k not in partners][
        : 2 * level
    ]
    pairs = [assets[i : i + 2] for i in range(0, len(assets), 2)]
    journal, reports = [], []
    for partner in partners:
        for x, y in pairs:
            for asset, sign in ((x, 1), (y, -1)):
                amount = rng.randint(1, 4)
                reports.append([partner, asset, amount * sign])
                offset = amount if rng.random() < 0.35 else rng.randint(1, 4)
                journal.append([partner, asset, -offset * sign])
    for _ in range(noise):
        journal.append([rng.choice(partners), rng.choice(assets), rng.choice([5, -5])])
    rng.shuffle(journal)
    rng.shuffle(reports)
    return dict(
        partners=partners, priority=rng.sample(partners, 4), pairs=pairs, reports=reports, ledger=journal
    )


def _mirrors_steps(c):
    shadow = Counter((a, t, -n) for a, t, n in c["ledger"])
    live = set()
    for a, t, n in c["reports"]:
        if shadow[a, t, n]:
            shadow[a, t, n] -= 1
        else:
            live.add((a, t, n > 0))
    counts = {
        a: sum((a, x, True) in live and (a, y, False) in live for x, y in c["pairs"])
        for a in c["partners"]
    }
    chosen = max(c["priority"], key=counts.get)
    out = [
        node(
            "complete" + str(i),
            f"How many complete pairs remain for partner {i} in partner-list order?",
            range(4),
            counts[p],
        )
        for i, p in enumerate(c["partners"], 1)
    ]
    out.append(
        node(
            "result",
            "Which partner-list position wins after mirror matching, counting from one?",
            range(1, 5),
            c["partners"].index(chosen) + 1,
            [n["key"] for n in out],
        )
    )
    out.append(
        node(
            "topic",
            "How many excess ledger rows are there over the number of reports?",
            range(4),
            len(c["ledger"]) - len(c["reports"]),
        )
    )
    return out


def _mirrors_edits(c):
    for row in c["ledger"]:
        yield row, 2, range(1, 5) if row[2] > 0 else range(-1, -5, -1)


_MAKE.update(D07=_reconcile, D08=_mirrors)
_SOLVE.update(D07=_reconcile_steps, D08=_mirrors_steps)
_OTHER_EDITS.update(D07=_reconcile_edits, D08=_mirrors_edits)
_PARAPHRASE.update(
    D07="Across the selected call and descendants, which types of movement and ledger mismatch are present?",
    D08="Which position in the partners array has the most surviving reciprocal pairs after tie-breaking, starting at one?",
)


info.update(
    {
        "D09": dict(
            name="Supply versus active round trips",
            source="D19.json",
            status="repaired",
            review="D09.json provided ideas without code. D19 gave its custody leg a net issuance, permitted negative holdings and omitted some labels at low levels. Retain the supply-first and active round-trip tests. Use equal numbers of debit and credit events with varied amounts, sufficient starting balances and no precomputed final snapshots.",
            validation="Replay balances and token supply, check nonnegative holdings, and compare nonzero turnover with unchanged closing accounts.",
            difficulty="Two to four credit and debit entries per tracked asset. Extra off-asset entries.",
        ),
        "D10": dict(
            name="Vault action from a receipt and accrued yield",
            source="D29.json",
            status="repaired",
            review="D09.json provided ideas without code. D29 solved from an undisclosed kind field, always locked at the first step, and allowed repeated releases. Keep the four economic operations and floor accrual timing. Ask for the last operation from actual wallet balances and the position journal. Exclude indistinguishable amounts by a deterministic rate choice.",
            validation="Derive liability by summing prefix principal times rate with per-event floors. Enumerate the four settlement balance equations and assert a unique solution and cash conservation.",
            difficulty="Two to four deposit and accrual ticks. Extra positions outside the specified vault and actor.",
        ),
    }
)
_RULES.update(
    {
        "D09": (
            "All four accounts start with 20 units per asset. Events [asset, account, signed units] are balance changes. "
            "Supply is the sum of holdings. For the target asset, a supply increase means mint and a decrease means burn. "
            "When supply is unchanged, classify custody if at least one account with nonzero activity returns to its starting balance, "
            "and transfer otherwise. Count activity on the target asset only."
        ),
        "D10": (
            "Focus on the named vault and actor pair. Start with no position. Each relevant row [vault, actor, units] "
            "moves those units from the wallet to locked principal. Immediately after each such row add "
            "floor(current principal * rate_pct / 100) to unpaid yield from an external reward reserve. Other positions "
            "have independent clocks. One final operation produces the posted closing wallet before any more accrual. "
            "Lock adds another deposit equal to current principal. Release returns principal only. Claim pays only yield. "
            "Revoke pays both. No other wallet changes occur."
        ),
    }
)


def _issuance(rng, level, noise):
    actors = _ids(rng)
    participants = actors[:4]
    target = actors[4]
    n = level + 1
    credit = rng.randint(0, 3)
    debit = rng.choice([credit, rng.randint(0, 3)])
    events = []
    for sign, extra in [(1, credit), (-1, debit)]:
        amounts = [1] * n
        for _ in range(extra):
            amounts[rng.randrange(n)] += 1
        for a in amounts:
            events.append([target, rng.choice(participants), a * sign])
    for i in range(noise):
        u, v = rng.sample(participants, 2)
        events.extend([[actors[5 + i], u, 1], [actors[5 + i], v, -1]])
    rng.shuffle(events)
    return dict(accounts=participants, target=target, events=events)


def _issuance_steps(c):
    rows = [(a, n) for t, a, n in c["events"] if t == c["target"]]
    n = len(rows) // 2
    credits = sum(v for a, v in rows if v > 0)
    debits = -sum(v for a, v in rows if v < 0)
    supply = credits - debits
    flat = sum(sum(v for a, v in rows if a == who) == 0 for who in {a for a, v in rows})
    classes = ["burn", "transfer", "custody", "mint"]
    changes = ["negative", "zero", "plus one", "plus two or more"]
    action = 3 if supply > 0 else 0 if supply < 0 else 2 if flat else 1
    return [
        node("credit", "How many target units are credited in total?", range(n, n + 4), credits),
        node(
            "debit",
            "How many target units are debited in total as a positive amount?",
            range(n, n + 4),
            debits,
        ),
        node(
            "supply",
            "Which change describes target supply?",
            changes,
            changes[max(0, min(3, supply + 1))],
            ["credit", "debit"],
            value=supply,
        ),
        _count_node("flat", "How many active target accounts return to their opening holdings?", flat),
        node(
            "result",
            "Which action class describes the target asset?",
            classes,
            classes[action],
            ["supply", "flat"],
        ),
        node(
            "topic",
            "How many other assets occur in the event stream?",
            range(4),
            len({t for t, a, v in c["events"]}) - 1,
        ),
    ]


def _issuance_edits(c):
    for row in c["events"]:
        if row[0] == c["target"]:
            yield row, 1, c["accounts"]
    for row in c["events"]:
        if row[0] == c["target"]:
            n = row[2]
            group = [v for t, a, v in c["events"] if t == c["target"] and n * v > 0]
            extra = abs(sum(group)) - len(group)
            yield row, 2, [(1 if n > 0 else -1) * k for k in range(1, abs(n) + 4 - extra)]


def _receipt(rng, level, noise):
    vault, actor, x, y, *_ = _ids(rng)
    principal = rng.randint(6, 9)
    cuts = [0] + sorted(rng.sample(range(1, principal), level)) + [principal]
    rates = [r for r in [23, 37, 49, 59, 67, 79] if sum(b * r // 100 for b in cuts[1:]) != principal]
    rate = rng.choice(rates)
    rows = [[vault, actor, b - a] for a, b in zip(cuts, cuts[1:])]
    opening = rng.randint(30, 90)
    earned = sum(b * rate // 100 for b in cuts[1:])
    effect = rng.choice([-principal, principal, earned, principal + earned])
    for i in range(noise):
        rows.insert(rng.randrange(len(rows) + 1), [x if i else vault, y, rng.randint(1, 5)])
    return dict(
        vault=vault,
        actor=actor,
        opening=opening,
        closing=opening - principal + effect,
        rate_pct=rate,
        rows=rows,
    )


def _receipt_steps(c):
    locked = earned = 0
    steps = []
    bins = ["0", "1", "2", "3 or more"]
    for v, a, n in c["rows"]:
        if (v, a) != (c["vault"], c["actor"]):
            continue
        locked += n
        installment = locked * c["rate_pct"] // 100
        earned += installment
        i = len(steps) + 1
        steps.append(
            node(
                "yield" + str(i),
                f"How much new yield accrues at relevant deposit {i}?",
                bins,
                bins[min(3, installment)],
                value=installment,
            )
        )
    steps.append(
        node(
            "principal",
            "How many principal units are locked just before the final operation?",
            range(6, 10),
            locked,
        )
    )
    effect = c["closing"] - (c["opening"] - locked)
    effects = ["negative", "1-5", "6-9", "10 or more"]
    steps.append(
        node(
            "effect",
            "What is the signed wallet change from the final operation alone?",
            effects,
            effects[(effect > 0) + (effect >= 6) + (effect >= 10)],
            ["principal"],
            value=effect,
        )
    )
    actions = {-locked: "lock", locked: "release", earned: "claim", locked + earned: "revoke"}
    steps.append(
        node(
            "result",
            "What operation produces the closing wallet?",
            ["lock", "release", "claim", "revoke"],
            actions[effect],
            [s["key"] for s in steps],
        )
    )
    steps.append(
        node(
            "topic",
            "How many deposit rows concern other positions?",
            range(4),
            sum((v, a) != (c["vault"], c["actor"]) for v, a, n in c["rows"]),
        )
    )
    return steps


def _receipt_edits(c):
    deposits = [q for v, a, q in c["rows"] if (v, a) == (c["vault"], c["actor"])]
    p = sum(deposits)
    y = sum(sum(deposits[:i]) * c["rate_pct"] // 100 for i in range(1, len(deposits) + 1))

    # Holding the receipt fixed, first seek an edit to an actual accrual input.
    def valid(rate, parts):
        held = sum(parts)
        earned = sum(sum(parts[:i]) * rate // 100 for i in range(1, len(parts) + 1))
        delta = c["closing"] - c["opening"] + held
        return earned > 0 and held != earned and delta in (-held, held, earned, held + earned)

    yield c, "rate_pct", [r for r in range(10, 90) if valid(r, deposits)]
    for i, row in enumerate(r for r in c["rows"] if (r[0], r[1]) == (c["vault"], c["actor"])):
        possible = []
        for held in range(6, 10):
            parts = deposits[:]
            parts[i] += held - p
            if parts[i] > 0 and valid(c["rate_pct"], parts):
                possible.append(parts[i])
        yield row, 2, possible
    yield c, "closing", [c["opening"] - p + v for v in (-p, p, y, p + y)]


_MAKE.update(D09=_issuance, D10=_receipt)
_SOLVE.update(D09=_issuance_steps, D10=_receipt_steps)
_OTHER_EDITS.update(D09=_issuance_edits, D10=_receipt_edits)
_PARAPHRASE.update(
    D09="What economic category follows from the target supply and round-trip rules?",
    D10="Which final vault action reconciles the deposit history with the actor’s posted balance?",
)
