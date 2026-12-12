"""Synthetic accounting experiments adapted from the audited local design sessions."""

from copy import deepcopy

from common import node

info = {
    "C01": dict(
        name="Fee routing with aggregation and rounding burns",
        source="C01.json",
        status="repaired",
        review="Qwen mixed integer and string IDs, spent a shrinking base, counted the residue as both held and burned, and asserted a false argmax prerequisite. Retain the proposed fee DAG, integer edge floors and sink attribution. Use one gross base per sender, explicit terminal sinks, bounded small transfers, and actual inflows for the questions.",
        validation="Reverse recursive gross receipts with a rational edge calculation. Reconcile all senders, terminal credits and burns. Check order invariance.",
        difficulty="Two or three paths, then a second merge and split. Extra unrelated fee lines.",
    ),
    "C02": dict(
        name="Epoch rewards with decaying vesting tranches",
        source="C01.json",
        status="repaired",
        review="Qwen divided a prematurely truncated decay factor by 100, changed the schedule near the horizon, and linked unrelated validators cyclically. Preserve rates, immediate halves and two delayed releases. Fix integer timing, expose unpaid liabilities and ask how many bills the paid total covers. Restrict gross amounts to four possible values per epoch.",
        validation="Forward payment calendar with separate loss and outstanding liability accounts. Check gross issuance against all three.",
        difficulty="Two through four epochs with varying rates and overlapping tranches. Extra validators.",
    ),
}

_RULES = {
    "C01": (
        "Each fee line [payer, recipient, bps] forwards floor(gross received by payer * bps / 10000) "
        "integer units. The listed source starts with the fee. Others start at zero. Lines form a DAG. "
        "Combine all incoming amounts before splitting, regardless of line order. All outgoing lines of a payer "
        "use the same gross base. Burn each payer’s residual once. An account with no outgoing lines keeps its receipts."
    ),
    "C02": (
        "Rows are successive epochs starting at 1. Each validator earns floor(stake * rate_bps / 10000) new units in each row. "
        "Pay floor(earned / 2) immediately. Of the remainder, schedule floor(remainder / 2) one epoch later and "
        "the rest two epochs later. A tranche of x scheduled d epochs later pays floor(x * (9/10)^d) then, burning "
        "the difference. Keep later tranches pending. No reinvestment or spending before the end of the final row. "
        "At that snapshot validator A uses paid rewards alone to buy up to three equal vouchers at the listed unit price."
    ),
}


def _fee(rng, level, noise):
    # Fee 10..13 and at most 3000 bps make the incoming amounts fit 0..3.
    lines = [["V0", k, rng.randint(1600, 3000)] for k in ("V1", "V2")]
    if level >= 2:
        lines.append(["V0", "V3", rng.randint(1600, 3000)])
    # Up to three final credits of size 1 or a pair of credits of size 2 and 1.
    for _, k, _ in list(lines):
        dst = "V4" if level == 3 and k != "V3" else "Z"
        ceiling = 9500 if level == 1 and k == "V1" else 6400
        lines.append([k, dst, rng.choice([rng.randint(2600, ceiling), ceiling])])
    if level == 3:
        lines.append(["V4", "Z", rng.choice([5500, 8100, 10000, 10000])])
    # An always-present unrelated branch, sharing the gross source.
    lines.append(["V0", "R", rng.randint(1, 300)])
    for i in range(noise):
        lines.append(["V0", "N" + str(i), rng.randint(1, 300)])
    rng.shuffle(lines)
    return dict(source="V0", fee=rng.randint(10, 13), lines=lines)


def _fee_steps(case):
    received = {case["source"]: case["fee"]}
    parents = {}
    steps = []
    # Process senders by the explicitly constructed topological ID order.
    for src, dst, bps in sorted(case["lines"]):
        amount = received[src] * bps // 10000
        received[dst] = received.get(dst, 0) + amount
        if dst == "R" or dst.startswith("N"):
            continue
        k = "pay" + src + dst
        steps.append(
            node(
                k, f"How many units does {src} forward to {dst}?", range(4), amount, parents.get(src, [])
            )
        )
        parents.setdefault(dst, []).append(k)
    steps.append(node("result", "How many fee units does Z keep?", range(4), received["Z"], parents["Z"]))
    steps.append(
        node(
            "topic",
            "How many lines send to R or to IDs beginning with N?",
            [0, 1, 2, 3],
            sum(b == "R" or b.startswith("N") for a, b, p in case["lines"]),
        )
    )
    return steps


_GROSS = (2, 8, 14, 20)
_PAID = ((1, 4, 7, 10), (1, 5, 9, 14), (1, 6, 12, 18))


def _reward(rng, level, noise):
    rows = []
    for _ in range(1 + level):
        rate = rng.choice([25, 50, 100, 125, 200])
        stakes = {
            v: (rng.choice(_GROSS) * 10000 + rng.randrange(10000)) // rate for v in "ABCD"[: 2 + noise]
        }
        rows.append(dict(rate_bps=rate, stakes=stakes))
    return dict(epochs=rows, price=4 * level + 2)


def _reward_steps(case):
    rows = case["epochs"]
    steps, paid = [], []
    for e, row in enumerate(rows, 1):
        gross = row["stakes"]["A"] * row["rate_bps"] // 10000
        immediate = gross // 2
        locked = gross - immediate
        d = min(2, len(rows) - e)
        released = [
            x * 9**i // 10**i for i, x in enumerate((locked // 2, locked - locked // 2), 1) if i <= d
        ]
        paid.append(immediate + sum(released))
        steps.extend(
            [
                node(
                    "gross" + str(e), f"How much does A earn before vesting in epoch {e}?", _GROSS, gross
                ),
                node(
                    "paid" + str(e),
                    f"How much of A’s epoch {e} award has been paid by the snapshot?",
                    _PAID[d],
                    paid[-1],
                    ["gross" + str(e)],
                ),
            ]
        )
    steps.append(
        node(
            "result",
            "What is the maximum number of vouchers A can buy at the snapshot?",
            range(4),
            min(3, sum(paid) // case["price"]),
            ["paid" + str(e) for e in range(1, len(rows) + 1)],
        )
    )
    steps.append(
        node(
            "topic",
            "How much does B earn before vesting in epoch 1?",
            _GROSS,
            rows[0]["stakes"]["B"] * rows[0]["rate_bps"] // 10000,
        )
    )
    return steps


_MAKE = {"C01": _fee, "C02": _reward}
_SOLVE = {"C01": _fee_steps, "C02": _reward_steps}
_PARAPHRASE = {
    "C01": "After the fee distribution, what is the final balance of Z?",
    "C02": "At the final epoch end, how many of the three vouchers can A afford with payments received?",
}


def make(g, rng, level, noise):
    return _MAKE[g](rng, level, noise)


def rules(g):
    return _RULES[g]


def solve(g, case):
    return _SOLVE[g](case)


def paraphrase(g, case):
    return _PARAPHRASE[g]


_OTHER_EDITS = {}


def _alternatives(g, c):
    if g in _OTHER_EDITS:
        yield from _OTHER_EDITS[g](c)
        return
    if g == "C01":
        yield c, "fee", range(10, 14)
        for line in c["lines"]:
            if line[1] in ("V1", "V2", "V3"):
                yield line, 2, (1300, 3000)
            elif line[0] in ("V1", "V2", "V3"):
                max_rate = 9500 if line[0] == "V1" and not any(r[1] == "V3" for r in c["lines"]) else 6400
                yield line, 2, (2600, max_rate)
    elif g == "C02":
        for row in c["epochs"]:
            yield row["stakes"], "A", [x * 10000 // row["rate_bps"] for x in _GROSS]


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


# Share pool and normalized balances
info.update(
    {
        "C03": dict(
            name="Diluted pool redemption",
            source="C03.json",
            status="redesigned",
            review="Qwen hard-coded sweep despite claiming four attainable classes and rendered computed mints and payouts. Retain first mint, pro-rata deposits, protocol issuance and floor redemptions. Replace the constant attribution target with the pool payout on a final burn. Use pooled ownership to avoid impossible individual burns.",
            validation="Replay as rational share prices with running issuance and asset ledgers. Check each floor and both balance equations.",
            difficulty="One to three issue, deposit and burn cycles. Interleaved unrelated pools.",
        ),
        "C04": dict(
            name="Dominant normalized reserve posting",
            source="C03.json",
            status="repaired",
            review="Qwen indexed a four-field leaf at index four, collided node and leaf IDs and propagated the first provenance instead of finding a maximum. Retain the rounding modes, normalization graph, orphan readings and governing-source attribution. Each active posting has its own conversion path before the final comparison.",
            validation="Use exact fractions with separate floor, half-up and bankers rounding. Reconcile the aggregate against all terminal contributions and enforce the first-index tie rule.",
            difficulty="One to three successive unit conversions on each of four inputs. Unlisted asset reports.",
        ),
    }
)
_RULES.update(
    {
        "C03": (
            "Start each pooled account with zero assets A and zero shares S. All holders act together. "
            "The opening deposit issues one share per asset unit. Read cycles [pool, reward_bps, deposit, burn] in order. "
            "First issue floor(A * reward_bps / 10000) protocol shares, with no asset inflow. "
            "Then add the deposit to assets, minting max(1, floor(deposit * S / A)) shares at the pre-deposit balances. "
            "Finally burn the listed shares and remove floor(burn * A / S) assets using balances just before that burn. "
            "After all cycles the target pool burns three more shares once. Cycle numbers in questions count only target cycles."
        ),
        "C04": (
            "Each posting [asset, source, raw, path] reports a reserve quantity. Include only assets in the priority list. "
            "Start at raw units and apply each path step [numerator, denominator, mode] in order. Multiply the current "
            "integer by that ratio and round immediately. F means floor, H nearest with exact halves up and E nearest "
            "with exact halves to the even integer. Add final quantities in common units. The largest individual contribution "
            "governs attribution, breaking ties by earliest priority list position, even if all are zero."
        ),
    }
)


def _pool(rng, level, noise):
    rows = []
    for _ in range(level):
        rate = rng.choice([0, 0, 0, 2500, 5000, 7500, 15000, 25000])
        rows.append(["U", rate, rng.randint(1, 3), rng.randint(1, 3)])
    for i in range(noise):
        rows.insert(
            rng.randint(0, len(rows)),
            ["VW"[i], rng.randint(0, 25000), rng.randint(1, 3), rng.randint(1, 3)],
        )
    return dict(opening_deposit_each=rng.randint(10, 19), target="U", cycles=rows)


def _pool_steps(c):
    steps, parents = [], []
    a = s = c["opening_deposit_each"]
    groups = ["0", "1-5", "6-15", "16 or more"]
    mints = ["1", "2", "3", "4 or more"]
    rows = [row for row in c["cycles"] if row[0] == c["target"]]
    for i, (_, rate, d, b) in enumerate(rows, 1):
        r = a * rate // 10000
        s += r
        m = max(1, d * s // a)
        a += d
        s += m
        payout = b * a // s
        a -= payout
        s -= b
        rk, mk, pk = "award" + str(i), "mint" + str(i), "payout" + str(i)
        steps.append(
            node(
                rk,
                f"How many protocol shares are issued in cycle {i}?",
                groups,
                groups[(r > 0) + (r > 5) + (r > 15)],
                [k for k in parents if k.startswith("payout")],
                value=r,
            )
        )
        steps.append(
            node(
                mk,
                f"How many shares does the deposit mint in cycle {i}?",
                mints,
                mints[min(m, 4) - 1],
                parents + [rk],
                value=m,
            )
        )
        steps.append(
            node(
                pk,
                f"How many asset units leave in the listed burn of cycle {i}?",
                range(4),
                payout,
                parents + [rk, mk],
            )
        )
        parents += [rk, mk, pk]
    steps.append(
        node(
            "result",
            "What is the asset payout for the extra three-share burn?",
            range(4),
            3 * a // s,
            parents,
        )
    )
    steps.append(
        node("topic", "How many cycles belong to other pools?", range(4), len(c["cycles"]) - len(rows))
    )
    return steps


def _pool_edits(c):
    for row in c["cycles"]:
        if row[0] == c["target"]:
            yield row, 1, [0, 2500, 5000, 7500, 15000, 25000]
            yield row, 2, [1, 2, 3]
            yield row, 3, [1, 2, 3]
    yield c, "opening_deposit_each", range(10, 20)


_ORIGINS = ["primary", "interpolated", "calibrated", "imputed"]


def _normalized(rng, level, noise):
    priority = rng.sample(list("ABCDEFGH"), 4)
    reports = []
    for k, origin in zip(
        priority + sorted(set("ABCDEFGH") - set(priority))[:noise],
        rng.sample(_ORIGINS, 4) + rng.choices(_ORIGINS, k=noise),
    ):
        path = [[1, 10, rng.choice("FHE")]]
        for _ in range(level - 1):
            n = rng.randint(1, 5)
            path.append([n, n + 1, rng.choice("FHE")])
        reports.append([k, origin, rng.randint(1, 34), path])
    rng.shuffle(reports)
    return dict(priority=priority, postings=reports)


def _normalized_steps(c):
    steps, totals, parents = [], [], []
    records = {t: (origin, v, path) for t, origin, v, path in c["postings"]}
    for j, t in enumerate(c["priority"], 1):
        _, v, path = records[t]
        links = []
        for i, (num, den, mode) in enumerate(path, 1):
            b, r = divmod(v * num, den)
            v = b + int(mode != "F" and (2 * r > den or (2 * r == den and (mode == "H" or b % 2))))
            k = f"conversion{j}x{i}"
            steps.append(
                node(
                    k,
                    f"For priority position {j}, what amount follows conversion {i}?",
                    range(4),
                    v,
                    links,
                )
            )
            links = [k]
        totals.append(v)
        parents += links
    winner = totals.index(max(totals))
    steps.append(
        node(
            "winner",
            "Which priority list position governs attribution, counting from one?",
            range(1, 5),
            winner + 1,
            parents,
        )
    )
    steps.append(
        node(
            "result",
            "Which source category governs this reserve total?",
            _ORIGINS,
            records[c["priority"][winner]][0],
            ["winner"],
        )
    )
    steps.append(
        node(
            "topic", "How many asset postings fall outside the priority list?", range(4), len(records) - 4
        )
    )
    return steps


def _normalized_edits(c):
    for row in c["postings"]:
        if row[0] in c["priority"]:
            yield row, 2, [1, 34]
            for step in row[3]:
                yield step, 2, "FHE"


_MAKE.update(C03=_pool, C04=_normalized)
_SOLVE.update(C03=_pool_steps, C04=_normalized_steps)
_OTHER_EDITS.update(C03=_pool_edits, C04=_normalized_edits)
_PARAPHRASE.update(
    C03="How many asset units does the target disburse on the additional final redemption?",
    C04="What is the provenance of the largest normalized contribution under the tie rule?",
)


# Attribution across lots and across time
info.update(
    {
        "C05": dict(
            name="FIFO versus pooled lot attribution",
            source="C05.json",
            status="repaired",
            review="Qwen added tagged credits after distributing the full request, reused a modified withdrawal amount across methods, and could oversubscribe repeated requests. Preserve restricted beneficiary priority, FIFO and largest remainders as two independent calculations on one fixed withdrawal, using integer remainder numerators.",
            validation="Expand lots into indivisible units. Compare FIFO by stream position and pooling by enumerating allocations minimizing squared rational quota error with an alphabetical tie-break. Check both totals and caps.",
            difficulty="More lots per contributor. Interspersed other-asset deposits.",
        ),
        "C06": dict(
            name="Age-weighted eligibility for a single unit",
            source="C05.json",
            status="adapted",
            review="Qwen proposed highest decay weight but chose t=1, where every prior deposit has identical age. Retain its linear kernel and contributor aggregation with multiple ages, positive support and explicit alphabetical ties. A one-unit largest-remainder attribution is the largest weight. Drop the unneeded uniform branch and unsupported monotonicity claim.",
            validation="Independently count unit credits across rolling windows, then allocate the sole unit by the largest rational share.",
            difficulty="Two to four active periods plus expired records. Additional deposits dated on or after the cutoff.",
        ),
    }
)
_RULES.update(
    {
        "C05": (
            "Each ordered lot [asset, depositor, units, beneficiary] has a beneficiary only if restricted. "
            "Compare two separate attributions of a three-unit ALPHA withdrawal from the same snapshot. Both first "
            "consume restricted ALPHA lots in list order and charge their named beneficiaries. For the remainder "
            "use unrestricted ALPHA only. FIFO charges depositors in lot order. Pooled charges each depositor "
            "floor(remainder * their unrestricted total / all unrestricted units). Assign leftover units one each "
            "to the largest fractional remainders, breaking ties alphabetically."
        ),
        "C06": (
            "One unit withdrawn at period T must be attributed among A, B, C and D. For each deposit "
            "[owner, period s, units], include only s < T. Its score is units times max(0, W - (T - s)). "
            "Sum scores by owner. Attribute the one unit to the highest score, breaking ties alphabetically."
        ),
    }
)


def _lots(rng, level, noise):
    deposits = [["ALPHA", k, rng.randint(1, 3), None] for k in "ABCD"]
    for _ in range(level - 1):
        deposits.append(["ALPHA", rng.choice("ABCD"), rng.randint(1, 3), None])
    if rng.random() < 0.5:
        deposits.append(["ALPHA", rng.choice("ABCD"), rng.randint(1, 2), rng.choice("ABCD")])
    for _ in range(noise):
        deposits.append(["BETA", rng.choice("ABCD"), rng.randint(1, 3), rng.choice([None, "A", "B"])])
    rng.shuffle(deposits)
    return dict(lots=deposits, target=rng.choice("ABCD"))


def _lots_steps(c):
    lots = [row for row in c["lots"] if row[0] == "ALPHA"]
    target = c["target"]
    remaining, tagged = 3, 0
    for asset, depositor, n, beneficiary in lots:
        if beneficiary:
            taken = min(remaining, n)
            tagged += taken if beneficiary == target else 0
            remaining -= taken
    available = {k: 0 for k in "ABCD"}
    fifo = tagged
    need = remaining
    for _, owner, n, recipient in lots:
        if not recipient:
            available[owner] += n
            taken = min(need, n)
            fifo += taken if owner == target else 0
            need -= taken
    total = sum(available.values())
    q = {k: divmod(v * remaining, total) for k, v in available.items()}
    leftover = remaining - sum(n for n, r in q.values())
    order = sorted(q, key=lambda k: (-q[k][1], k))
    pooled = tagged + q[target][0] + int(target in order[:leftover])
    kinds = ["more FIFO", "more pooled", "same positive", "neither"]
    which = 0 if fifo > pooled else 1 if pooled > fifo else 2 if fifo else 3
    return [
        node(
            "free", "How many units remain to be attributed after restricted lots?", range(4), remaining
        ),
        node("tag", "How many restricted units are charged to the target?", range(4), tagged),
        node(
            "fifo",
            "How many units are charged to the target under FIFO in total?",
            range(4),
            fifo,
            ["free", "tag"],
        ),
        node(
            "pool",
            "How many units are charged to the target under pooling in total?",
            range(4),
            pooled,
            ["free", "tag"],
        ),
        node(
            "result",
            "How does the target’s total charge compare across the two methods?",
            kinds,
            kinds[which],
            ["fifo", "pool"],
        ),
        node("topic", "How many BETA lots are listed?", range(4), len(c["lots"]) - len(lots)),
    ]


def _lot_edits(c):
    for row in c["lots"]:
        if row[0] == "ALPHA":
            yield row, 2, [1, 2, 3]
            if row[3]:
                yield row, 3, "ABCD"
            else:
                yield row, 1, "ABCD"
    yield c, "target", "ABCD"


def _decay(rng, level, noise):
    t = rng.randint(10, 20)
    w = level + 2
    deposits = [[k, t - rng.randint(1, w - 1), rng.randint(1, 3)] for k in "ABCD"]
    for _ in range(2 * (level - 1)):
        deposits.append([rng.choice("ABCD"), t - rng.randint(1, w - 1), rng.randint(1, 3)])
    deposits.append([rng.choice("ABCD"), t - w, rng.randint(1, 3)])
    for _ in range(noise):
        deposits.append([rng.choice("ABCD"), t + rng.randint(0, 2), rng.randint(1, 3)])
    rng.shuffle(deposits)
    return dict(deposits=deposits, T=t, W=w)


def _decay_steps(c):
    score = {k: 0 for k in "ABCD"}
    for k, s, n in c["deposits"]:
        if s < c["T"]:
            score[k] += n * max(0, c["W"] - (c["T"] - s))
    groups = ["0-2", "3-5", "6-9", "10 or more"]
    steps = [
        node(
            "score" + k,
            f"Which interval contains the eligibility score of {k}?",
            groups,
            groups[(v >= 3) + (v >= 6) + (v >= 10)],
            value=v,
        )
        for k, v in score.items()
    ]
    steps.append(
        node(
            "result",
            "Who receives attribution for the withdrawal?",
            "ABCD",
            max(score, key=score.get),
            ["score" + k for k in score],
        )
    )
    steps.append(
        node(
            "topic",
            "How many deposits are dated at or after T?",
            range(4),
            sum(s >= c["T"] for k, s, n in c["deposits"]),
        )
    )
    return steps


def _decay_edits(c):
    for row in c["deposits"]:
        if 0 < c["T"] - row[1] < c["W"]:
            yield row, 1, [c["T"] - 1, c["T"] - c["W"]]
            yield row, 2, [1, 2, 3]
            yield row, 0, "ABCD"


_MAKE.update(C05=_lots, C06=_decay)
_SOLVE.update(C05=_lots_steps, C06=_decay_steps)
_OTHER_EDITS.update(C05=_lot_edits, C06=_decay_edits)
_PARAPHRASE.update(
    C05="Does the target bear more under FIFO, more under pooling, equal positive charges, or no charge?",
    C06="Which contributor is credited with the single unit at period T under the age rule?",
)


# Pending transfers and fork reconciliation
info.update(
    {
        "C07": dict(
            name="Dominant unsettled responsibility",
            source="C07.json",
            status="repaired",
            review="Qwen could select an account without pending rows and changed discrepancies with its alleged noise. Keep ledger minus observed balances, largest absolute gap, dominant transfer and role. Limit eligibility to accounts touching pending transfers, settle all noise, and specify both tie rules.",
            validation="Recompute gaps by pending entries alone, checking zero aggregate discrepancy. Verify maximum and first tie in list order.",
            difficulty="Four to eight pending transfers. Extra already settled rows.",
        ),
        "C08": dict(
            name="Competing branch replay",
            source="C17.json",
            status="repaired",
            review="Rejected C07.json proposal 2 as the same filter and maximum lookup as proposal 1. Astra proposed competing weighted branches and began a four-tip replay. Follow-up C17 supplied the heaviest-chain, transaction reinclusion and dedup rules. Qwen indexed a block ID as a dict and referenced cumulative weights before definition. Use a transaction table, four tips and no fees or block rewards to isolate the sender balance.",
            validation="Propagate cumulative work and balances from the checkpoint along children. Compare both endpoint conservation and selected tip to rollback arithmetic.",
            difficulty="One to three blocks per candidate path with shared ancestors. Other-token effects.",
        ),
    }
)
_RULES.update(
    {
        "C07": (
            "Transfers [source, destination, units, settlement epoch, responsibility] have all been booked in the ledger. "
            "Only rows settling by epoch E inclusive appear in observed balances. Both books have identical opening balances. "
            "Gap means ledger minus observed. Among accounts touching a pending transfer, pick the largest absolute gap, "
            "breaking ties alphabetically. Attribute the gap to the responsibility field of the largest pending transfer "
            "touching that account, breaking ties by earliest row in the list."
        ),
        "C08": (
            "At checkpoint root, accounts A and B each have six units of each asset. Blocks are [id, parent, work, transaction IDs]. "
            "Each transaction [asset, signed amount] adds the signed amount to A and subtracts it from B. The current "
            "ledger follows the first listed tip. On reconciliation choose the listed tip with greatest summed work from root, "
            "breaking ties by earliest tip position. Undo orphaned transfers and replay the selected branch from the fork. "
            "Only ancestors of the selected tip and that tip affect the final book. Settle each transaction ID present there once, even on repeated inclusion."
        ),
    }
)


_ROLES = ["origin", "custody", "claim", "risk"]


def _pending(rng, level, noise):
    names = "ABCD"
    rows = []
    for role in rng.sample(_ROLES, 4) + rng.choices(_ROLES, k=2 * (level - 1)):
        rows.append(rng.sample(names, 2) + [rng.randint(1, 4), rng.randint(11, 16), role])
    for _ in range(2 + noise):
        rows.append(rng.sample(names, 2) + [rng.randint(1, 4), rng.randint(7, 10), rng.choice(_ROLES)])
    rng.shuffle(rows)
    return dict(E=10, transfers=rows)


def _pending_steps(c):
    ledger = dict.fromkeys("ABCD", 0)
    observed = ledger.copy()
    for u, v, n, t, r in c["transfers"]:
        ledger[u] -= n
        ledger[v] += n
        if t <= c["E"]:
            observed[u] -= n
            observed[v] += n
    gap = {k: ledger[k] - observed[k] for k in ledger}
    pending = [row for row in c["transfers"] if row[3] > c["E"]]
    candidates = sorted({k for row in pending for k in row[:2]})
    chosen = max(candidates, key=lambda k: abs(gap[k]))
    top_amount = max(r[2] for r in pending if chosen in r[:2])
    role_row = next(r for r in pending if r[2] == top_amount and chosen in r[:2])
    bins = ["0", "1-2", "3-5", "6 or more"]
    steps = [
        node(
            "gap" + k,
            f"What is the absolute gap for {k}?",
            bins,
            bins[(v > 0) + (v > 2) + (v > 5)],
            value=v,
        )
        for k, v in ((k, abs(v)) for k, v in gap.items())
    ]
    steps.append(
        node(
            "account",
            "Which account is selected by the gap rule?",
            "ABCD",
            chosen,
            ["gap" + k for k in "ABCD"],
        )
    )
    steps.append(
        node(
            "amount",
            "How many units are in the dominant pending transfer for the selected account?",
            range(1, 5),
            top_amount,
            ["account"],
        )
    )
    steps.append(
        node(
            "result",
            "Which responsibility is assigned to the gap under the stated rule?",
            _ROLES,
            role_row[4],
            ["account", "amount"],
        )
    )
    steps.append(
        node("topic", "Which account sends the first listed transfer?", "ABCD", c["transfers"][0][0])
    )
    return steps


def _pending_edits(c):
    for row in c["transfers"]:
        if row[3] > c["E"]:
            yield row, 2, [1, 2, 3, 4]
            yield row, 3, [c["E"]]
    for row in c["transfers"]:
        if row[3] > c["E"]:
            yield row, 4, _ROLES


def _fork(rng, level, noise):
    blocks, tips = [], []
    ids = iter(rng.sample(range(10, 99), 12))

    def block(parent, size):
        k = next(ids)
        lines = [["X", rng.choice([-1, 1])] for _ in range(size)]
        blocks.append([k, parent, rng.randint(1, 5), lines])
        return k

    parent = "root"
    for j in range(4):
        if j % 2 == 0 and level > 1:
            parent = block("root", 1)
        penultimate = block(parent, 1) if level == 3 else parent
        tips.append(block(penultimate, 4 - level))
    rng.shuffle(tips)
    for _ in range(noise):
        rng.choice(blocks)[3].append(["Y", rng.choice([-1, 1])])
    rng.shuffle(blocks)
    txs = {}
    txids = iter(rng.sample(range(10, 99), 48))
    for row in blocks:
        refs = []
        for pair in row[3]:
            key = "t" + str(next(txids))
            txs[key] = pair
            refs.append(key)
        row[3] = refs
    # Re-include an existing tip transaction on a sibling only by replacing
    # another leaf-specific X transfer. No prefix ID can be overwritten.
    rows = {r[0]: r for r in blocks}
    if level >= 2:
        for parent_id in sorted({r[1] for r in blocks if r[0] in tips}):
            siblings = [r for r in blocks if r[0] in tips and r[1] == parent_id]
            if len(siblings) > 1:
                a, b = siblings[:2]
                txs.pop(b[3][0])
                b[3][0] = a[3][0]
    if level == 3:
        for t in tips:
            row = rows[t]
            row[3].append(rows[row[1]][3][0])
            rng.shuffle(row[3])
    return dict(tips=tips, blocks=blocks, transactions=txs)


def _fork_steps(c):
    graph = {k: (p, w, legs) for k, p, w, legs in c["blocks"]}
    changes = {k: v if asset == "X" else 0 for k, (asset, v) in c["transactions"].items()}
    bins = ["1-3", "4-6", "7-9", "10 or more"]
    paths, work, steps = [], [], []
    for i, t in enumerate(c["tips"], 1):
        ids = []
        while t != "root":
            ids.append(t)
            t = graph[t][0]
        paths.append(ids)
        total = sum(graph[k][1] for k in ids)
        work.append(total)
        steps.append(
            node(
                "work" + str(i),
                f"What is cumulative work for listed tip {i}?",
                bins,
                bins[min(3, (total - 1) // 3)],
                value=total,
            )
        )
    selected = work.index(max(work))

    def settled(path):
        return {ref for k in path for ref in graph[k][2]}

    before, after = settled(paths[0]), settled(paths[selected])
    balance = 6 + sum(changes[k] for k in before)
    balance -= sum(changes[k] for k in before - after)
    balance += sum(changes[k] for k in after - before)
    steps.append(
        node(
            "tip",
            "Which listed tip position wins, counting from one?",
            range(1, 5),
            selected + 1,
            ["work" + str(i) for i in range(1, 5)],
        )
    )
    steps.append(
        node(
            "result",
            "After reconciliation, how many X units does A hold?",
            [3, 5, 7, 9],
            balance,
            ["tip"],
        )
    )
    steps.append(
        node(
            "topic",
            "How many distinct Y transaction IDs are in the table?",
            range(4),
            sum(t == "Y" for t, n in c["transactions"].values()),
        )
    )
    return steps


def _fork_edits(c):
    for row in c["blocks"]:
        yield row, 2, [1, 5]
    for k in sorted(c["transactions"]):
        yield c["transactions"][k], 1, [-1, 1]


_MAKE.update(C07=_pending, C08=_fork)
_SOLVE.update(C07=_pending_steps, C08=_fork_steps)
_OTHER_EDITS.update(C07=_pending_edits, C08=_fork_edits)
_PARAPHRASE.update(
    C07="Which role bears the selected account’s discrepancy under the dominant-entry convention?",
    C08="What is account A’s closing X balance on the adopted branch?",
)


info.update(
    {
        "C09": dict(
            name="Minted supply with fractional carry",
            source="C09.json",
            status="repaired",
            review="Qwen multiplied by 1000 while accounting in whole tokens, and never credited its carry array. Implement its stated floor-and-carry rule with one common carry and a final burn. Split a fixed total mint across epochs and vary the weight vectors to support four fixed supply choices.",
            validation="Find each integer allocation by whole-token quota inequalities, reconcile allocated balances and pending issuance at each epoch, and net the final burn.",
            difficulty="Two to four weighted distributions. Unrelated token issuance.",
        ),
        "C10": dict(
            name="Storage cost incidence after slot migration",
            source="C09.json",
            status="repaired",
            review="Qwen mutated input arrays while resetting slot holdings each period, so transfers had no future effect. Persist holdings after each migration, keep fee dust in a treasury and rank the four holders by cumulative net burden rather than asking for an unconstrained single balance.",
            validation="Reconstruct historical occupancy from transfer prefixes and compute exact fractional refund quotas. Reconcile every period against a treasury balance and constant slot supply.",
            difficulty="Two through four periods of rent and transfers. Outside contracts with their own rates.",
        ),
    }
)
_RULES.update(
    {
        "C09": (
            "The target asset begins with supply 5000. Each row [asset, mint, weights] issues fresh tokens in chronological "
            "order for that asset. Add any prior undistributed units to the new mint to form the pool. Each of four "
            "addresses receives floor(pool * its weight / sum of weights). Carry all remaining units to the next row "
            "for that asset. After the last row burn only the final remainder. Target epoch numbers start at one and exclude other assets."
        ),
        "C10": (
            "Only the target contract matters. Slots, rates and balances follow holder order A,B,C,D. Each starts with "
            "1000 tokens. For each [contract, rates, move] in order, each holder pays current slots times its rate. "
            "Redistribute this whole pool by giving each holder floor(pool * their slots / total slots), retaining "
            "any remainder in a treasury. Then apply move [from, to] by moving one slot at no token cost, or do nothing "
            "for a null move. Net cost is total payments minus refunds. Break highest-cost ties alphabetically. "
            "Period numbers start at one and count only the target contract."
        ),
    }
)


def _mint(rng, level, noise):
    points = [0] + sorted(rng.sample(range(1, 60), level)) + [60]
    rows = [["M", b - a, [rng.randint(1, 3) for _ in range(4)]] for a, b in zip(points, points[1:])]
    for i in range(noise):
        rows.insert(
            rng.randrange(1 + len(rows)), ["N", rng.randint(1, 40), [rng.randint(1, 3) for _ in range(4)]]
        )
    return dict(target="M", epochs=rows)


def _mint_steps(c):
    carry = 0
    steps = []
    rows = [(m, w) for t, m, w in c["epochs"] if t == c["target"]]
    parents = []
    supply = 5000
    for i, (m, w) in enumerate(rows, 1):
        supply += m
        pool = m + carry
        carry = pool - sum(pool * v // sum(w) for v in w)
        key = "remainder" + str(i)
        steps.append(
            node(
                key,
                f"How many units are undistributed immediately after allocation in target epoch {i}?",
                range(4),
                carry,
                parents,
            )
        )
        parents = [key]
    steps.append(
        node(
            "result",
            "What is the target asset supply after the final burn?",
            range(5057, 5061),
            supply - carry,
            parents,
        )
    )
    steps.append(
        node("topic", "How many rows refer to other assets?", range(4), len(c["epochs"]) - len(rows))
    )
    return steps


def _mint_edits(c):
    for tok, m, w in c["epochs"]:
        if tok == c["target"]:
            for i in range(4):
                yield w, i, [1, 2, 3]


def _rent(rng, level, noise):
    rows = [["M", [rng.randint(1, 5) for _ in range(4)], rng.sample("ABCD", 2)] for _ in range(level + 1)]
    rows[-1][2] = None
    for _ in range(noise):
        rows.insert(
            rng.randrange(1 + len(rows)),
            ["N", [rng.randint(1, 5) for _ in range(4)], rng.sample("ABCD", 2)],
        )
    return dict(target="M", opening_slots=[rng.randint(4, 8) for _ in range(4)], periods=rows)


def _rent_steps(c):
    slots = c["opening_slots"][:]
    costs = [0] * 4
    steps = []
    parents = []
    pools = ["below 50", "50-69", "70-89", "90 or more"]
    burden = ["negative", "zero", "1-10", "11 or more"]
    for t, rates, move in c["periods"]:
        if t != c["target"]:
            continue
        billed = [n * r for n, r in zip(slots, rates)]
        pool = sum(billed)
        i = len(parents) + 1
        key = "pool" + str(i)
        steps.append(
            node(
                key,
                f"How much rent is collected in period {i} before refunds?",
                pools,
                pools[(pool >= 50) + (pool >= 70) + (pool >= 90)],
                value=pool,
            )
        )
        parents.append(key)
        for j, n in enumerate(slots):
            costs[j] += billed[j] - pool * n // sum(slots)
        if move:
            src, dst = move
            slots["ABCD".index(src)] -= 1
            slots["ABCD".index(dst)] += 1
    for k, v in zip("ABCD", costs):
        steps.append(
            node(
                "cost" + k,
                f"What is the cumulative net cost category for holder {k}?",
                burden,
                burden[(v >= 0) + (v > 0) + (v > 10)],
                parents,
                value=v,
            )
        )
    steps.append(
        node(
            "result",
            "Which holder bears the highest cumulative net cost?",
            "ABCD",
            "ABCD"[costs.index(max(costs))],
            ["cost" + k for k in "ABCD"],
        )
    )
    steps.append(
        node(
            "topic",
            "How many period rows belong to other contracts?",
            range(4),
            len(c["periods"]) - len(parents),
        )
    )
    return steps


def _rent_edits(c):
    for t, rates, move in c["periods"]:
        if t != c["target"]:
            continue
        for j in range(4):
            yield rates, j, [1, 5]
        if move:
            for j in [0, 1]:
                yield move, j, [k for k in "ABCD" if k != move[1 - j]]


_MAKE.update(C09=_mint, C10=_rent)
_SOLVE.update(C09=_mint_steps, C10=_rent_steps)
_OTHER_EDITS.update(C09=_mint_edits, C10=_rent_edits)
_PARAPHRASE.update(
    C09="How many target tokens remain outstanding after destroying the last residual?",
    C10="Whose starting balance has fallen most after all rent rebates, applying the tie rule?",
)
