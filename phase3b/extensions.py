"""B3–B5. Offline, exploratory analyses of matched perturbations and auxiliary responses."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CANON = HERE.parent / "phase3" / "canonical"
SPLITS = ("development", "new_instances", "new_structures")
SCHEMAS = ("S0", "S1", "S2", "S4", "S5")
ORDERS = ("first", "last")
VARIANTS = {"S0.solo": ("S0", "solo")}
VARIANTS.update({f"{s}.common.{o}": (s, o) for s in SCHEMAS[1:] for o in ORDERS})
LABELS = "ABCD"
FLOOR = 1e-12
DRAWS = 10_000
META = ("cluster", "split", "family", "generator", "level", "noise", "depth")


def nll(p):
    return -math.log(max(p, FLOOR))


def jsd(a, b):
    """Equal mixing, nats, with 0 log 0 = 0."""
    return 0.5 * math.fsum(
        v * math.log(2 * v / (x + y)) for x, y in zip(a, b, strict=True) for v in (x, y) if v
    )


def distribution(field):
    p = np.asarray(field["p"], dtype=float)
    assert p.shape == (4,) and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    assert abs(p.sum() - 1) < 1e-4
    gold = LABELS.index(field["gold"])
    top = int(p.argmax())
    return dict(
        gold=field["gold"],
        prediction=LABELS[top],
        correct=int(gold == top),
        confidence=float(p[top]),
        p_gold=float(p[gold]),
        nll=nll(p[gold]),
        brier=float(((p - np.eye(4)[gold]) ** 2).sum()),
    )


def surface_keys(ids):
    """Use validated keys only after scoring. Never construct inference requests here."""
    info = {}
    for split in SPLITS:
        need = ids.get(split, set())
        if not need:
            continue
        for suffix in ["", "_controls"]:
            with (CANON / f"{split}{suffix}.jsonl").open() as f:
                for r in map(json.loads, f):
                    if r["id"] not in need:
                        continue
                    anchor = r["fields"]["x"]["choices"]
                    ancestors = {
                        k: r["keys"][k]
                        for k, role in r["roles"].items()
                        if role["distance"] is not None and role["distance"] > 0
                    }
                    info[r["id"]] = (anchor, r["keys"]["x"], ancestors)
        assert need <= info.keys()
    return info


def index_rows(stream):
    by = defaultdict(lambda: defaultdict(dict))
    for r in stream:
        if r["variant"] not in VARIANTS or r["kind"] not in ("primary", "counterfactual", "naming"):
            continue
        key = VARIANTS[r["variant"]]
        part = by[r["cluster"]][r["kind"]]
        assert key not in part, "Duplicate score for one semantic alias"
        assert r["split"] in SPLITS
        assert len(r["aux"]) == int(key[0] != "S0")
        part[key] = r
    return by


def full(rows, schema):
    return all((schema, order) in rows for order in (("solo",) if schema == "S0" else ORDERS))


def pair_detail(a, b, cf):
    """Two responses on one cluster and one order. Deltas are edited minus original."""
    assert all(a[k] == b[k] for k in (*META, "variant"))
    assert (a["gold"] != b["gold"]) == cf
    x, y = distribution(a), distribution(b)
    p, q = np.asarray(a["p"]), np.asarray(b["p"])
    flip = int(x["prediction"] != y["prediction"])
    hc = int(max(x["confidence"], y["confidence"]) >= 0.9)
    row = {
        "original_id": a["id"],
        "edited_id": b["id"],
        "original_body": a["body"],
        "edited_body": b["body"],
        "tokens_change": b["tokens"] - a["tokens"],
        **{f"original_{k}": v for k, v in x.items()},
        **{f"edited_{k}": v for k, v in y.items()},
        "both_correct": x["correct"] * y["correct"],
        "same_top": 1 - flip,
        "high_confidence": hc,
        "hc_disagreement": hc * flip,
        "max_abs": float(np.max(abs(p - q))),
        "jsd": jsd(p, q),
        "pair_nll": (x["nll"] + y["nll"]) / 2,
        "pair_brier": (x["brier"] + y["brier"]) / 2,
        **{f"change_{k}": y[k] - x[k] for k in ("correct", "nll", "brier", "p_gold")},
    }
    if cf:
        old, new = map(LABELS.index, (a["gold"], b["gold"]))
        old_fall = float(p[old] - q[old])
        new_rise = float(q[new] - p[new])
        row.update(
            old_fall=old_fall,
            new_rise=new_rise,
            directed=int(old_fall > 0 and new_rise > 0),
            new_over_old=int(new_rise + old_fall > 0),
            margin_shift=new_rise + old_fall,
            stuck_correct=x["correct"] * (1 - flip),
        )
    if a["aux"]:
        u, v = a["aux"][0], b["aux"][0]
        assert u["k"] == v["k"] and u["relation"] == v["relation"]
        gu, gv = distribution(u), distribution(v)
        row.update(
            auxiliary=u["k"],
            auxiliary_changed=int(gu["gold"] != gv["gold"]),
            auxiliary_flip=int(gu["prediction"] != gv["prediction"]),
            auxiliary_max_abs=max(abs(i - j) for i, j in zip(u["p"], v["p"], strict=True)),
            auxiliary_jsd=jsd(u["p"], v["p"]),
            auxiliary_both_correct=gu["correct"] * gv["correct"],
        )
        if not cf:
            assert not row["auxiliary_changed"]
    return row


def auxiliary_detail(r, solo, independent):
    """One position from an original primary. Positive differences always favor this joint schema."""
    assert r["gold"] == solo["gold"] == independent["gold"]
    s, pos = VARIANTS[r["variant"]]
    f = r["aux"][0]
    a, b, ref, aux = map(distribution, (r, solo, independent, f))
    return {
        **{k: r[k] for k in META},
        "schema": s,
        "order": pos,
        "body": r["body"],
        "auxiliary": f["k"],
        "relation": f["relation"],
        "distance": f["distance"],
        "gold": r["gold"],
        "p_solo": b["p_gold"],
        "p_joint": a["p_gold"],
        "p_s5": ref["p_gold"],
        "p_aux": aux["p_gold"],
        "correct_aux": aux["correct"],
        "correct_anchor": a["correct"],
        "nll_solo": b["nll"],
        "nll_joint": a["nll"],
        "p_gain_solo": a["p_gold"] - b["p_gold"],
        "nll_gain_solo": b["nll"] - a["nll"],
        "p_gain_s5": a["p_gold"] - ref["p_gold"],
        "nll_gain_s5": ref["nll"] - a["nll"],
    }


def details(index, keys):
    panels = {"counterfactual": [], "naming": [], "auxiliary": []}
    for cluster, parts in sorted(index.items()):
        main = parts["primary"]
        if not all(full(main, c) for c in ("S0", "S1", "S5")):
            continue
        for c in SCHEMAS[1:]:
            if full(main, c):
                for pos in ORDERS:
                    panels["auxiliary"].append(
                        auxiliary_detail(main[c, pos], main["S0", "solo"], main["S5", pos])
                    )
        for kind in ("counterfactual", "naming"):
            if kind not in parts:
                continue
            edited = parts[kind]
            if not all(full(edited, c) for c in ("S0", "S1", "S5")):
                continue
            cf = kind == "counterfactual"
            a, b = main["S0", "solo"], edited["S0", "solo"]
            xa, ga, ka = keys[a["id"]]
            xb, gb, kb = keys[b["id"]]
            assert xa == xb and ga == a["gold"] and gb == b["gold"] and ka.keys() == kb.keys()
            change = main["S1", "first"]["aux"][0]["gold"] != edited["S1", "first"]["aux"][0]["gold"]
            for c in SCHEMAS if cf else ("S0", "S1", "S5"):
                if not (full(main, c) and full(edited, c)):
                    continue
                for pos in ("solo",) if c == "S0" else ORDERS:
                    row = pair_detail(main[c, pos], edited[c, pos], cf)
                    if c == "S1":
                        assert row["auxiliary_changed"] == int(change)
                    if c == "S5":
                        assert row["auxiliary_changed"] == 0
                    panels[kind].append(
                        {
                            **{k: a[k] for k in META},
                            "schema": c,
                            "order": pos,
                            "s1_changed": int(change),
                            "any_changed": int(ka != kb),
                            **row,
                        }
                    )
    return panels


def cohorts(rows):
    for split in SPLITS:
        subset = [r for r in rows if r["split"] == split]
        if subset:
            yield split, subset
    if all(any(r["split"] == s for r in rows) for s in SPLITS[1:]):
        yield "confirmatory", [r for r in rows if r["split"] in SPLITS[1:]]


def average_orders(records):
    """Average order-specific metrics. One data row per cluster and schema."""
    grouping = defaultdict(list)
    for r in records:
        grouping[r["cluster"], r["schema"]].append(r)
    by = defaultdict(dict)
    for (cluster, c), rows in grouping.items():
        assert len(rows) == (1 if c == "S0" else 2)
        data = {k: v for k, v in rows[0].items() if k in (*META, "s1_changed", "any_changed", "schema")}
        for k, v in rows[0].items():
            if k not in data and isinstance(v, (float, int)):
                data[k] = sum(x[k] for x in rows) / len(rows)
        data["peak_max_abs"] = max(x["max_abs"] for x in rows)
        by[cluster][c] = data
    for cell in by.values():
        assert {"S1", "S5", "S0"} <= cell.keys()
        for c, r in cell.items():
            for ref in ("S0", "S5"):
                if c == ref:
                    continue
                base = cell[ref]
                for k in ["pair_nll", "pair_brier", "original_nll", "edited_nll", "max_abs", "jsd"]:
                    r[f"{k}_reduction_vs_{ref}"] = base[k] - r[k]
                for k in ["both_correct", "same_top", "directed", "margin_shift"]:
                    if k in r:
                        r[f"{k}_delta_vs_{ref}"] = r[k] - base[k]
                r[f"effect_change_vs_{ref}"] = (
                    r[f"edited_nll_reduction_vs_{ref}"] - r[f"original_nll_reduction_vs_{ref}"]
                )
    return [r for cells in by.values() for r in cells.values()]


def bootstrap_weights(records, draws, hierarchical, label):
    """Stratify by split and family. Each copy of a drawn design gets its own cluster draws."""
    seed = int.from_bytes(hashlib.sha256(("iii-b-345:" + label).encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    n = len(records)
    assert n and len({r["cluster"] for r in records}) == n
    strata = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(records):
        strata[r["split"], r["family"]][r["generator"]].append(i)
    w = np.zeros((draws, n))
    for gens in strata.values():
        idx = [i for g in gens.values() for i in g]
        if not hierarchical:
            w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=draws) / n
            continue
        mult = rng.multinomial(len(gens), np.full(len(gens), 1 / len(gens)), size=draws)
        for copies, g in zip(mult.T, gens.values(), strict=True):
            sample = np.repeat(np.arange(draws), copies)
            chosen = rng.choice(g, size=(len(sample), len(g)))
            np.add.at(w, (sample[:, None], chosen), 1)
        w[:, idx] *= (len(idx) / n) / w[:, idx].sum(axis=1, keepdims=True)
    return w


def interval(x):
    valid = np.isfinite(x)
    # Sparse interactions occasionally have empty cells under design resampling.
    if valid.mean() < 0.95:
        return None, None, int(valid.sum())
    low, high = np.quantile(x[valid], [0.025, 0.975])
    return float(low), float(high), int(valid.sum())


def bootstrap(records, metrics, label, draws, group=None):
    """Estimate means, or a changed minus stable subgroup interaction on the same resamples."""
    x = np.asarray([[r[k] for k in metrics] for r in records], float)
    flag = np.asarray([bool(r[group]) for r in records]) if group else None
    if group and (flag.all() or not flag.any()):
        return []
    estimates = x.mean(0) if group is None else x[flag].mean(0) - x[~flag].mean(0)
    result = [dict(metric=k, mean=float(e)) for k, e in zip(metrics, estimates, strict=True)]
    for scheme, hier in (("obs", False), ("design", True)):
        w = bootstrap_weights(records, draws, hier, label + scheme)
        if group:
            pos = w[:, flag].sum(1, keepdims=True)
            neg = w[:, ~flag].sum(1, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                w[:, flag] /= pos
                w[:, ~flag] /= -neg
            w[(pos[:, 0] == 0) | (neg[:, 0] == 0)] = np.nan
        bs = np.einsum("ij,jk->ik", w, x, optimize=False)
        for r, y in zip(result, bs.T, strict=True):
            r[scheme + "_lo"], r[scheme + "_hi"], r[scheme + "_valid_draws"] = interval(y)
        del w
    return result


def pair_tables(records, kind, draws):
    """Full order-specific summaries plus paired intervals for prespecified means and gains."""
    if kind not in ("counterfactual", "naming"):
        raise ValueError(kind)
    cf = kind == "counterfactual"
    estimates = []
    descriptive = []
    cluster_rows = average_orders(records)
    for split, rows in cohorts(cluster_rows):
        raw = [
            x
            for x in records
            if x["split"] == split or (split == "confirmatory" and x["split"] != "development")
        ]
        for c in SCHEMAS:
            subset = [r for r in rows if r["schema"] == c]
            if not subset:
                continue
            meta = dict(split=split, schema=c)
            for pos in ["solo"] if c == "S0" else ["first", "last", "combined"]:
                sample = [r for r in raw if r["schema"] == c and (r["order"] == pos or pos == "combined")]
                hc = [r for r in sample if r["high_confidence"]]
                inv = [r for r in sample if r.get("auxiliary_changed") == 0]
                ok = [r for r in sample if r["original_correct"]]
                moves = [r["max_abs"] for r in sample]

                def avg(data, k):
                    return float(np.mean([r[k] for r in data])) if data else None

                report = dict(
                    **meta,
                    order=pos,
                    clusters=len(subset),
                    ordered_pairs=len(sample),
                    mean_abs_length_change=float(np.mean([abs(r["tokens_change"]) for r in sample])),
                    same_length=sum(r["tokens_change"] == 0 for r in sample),
                    original_accuracy=avg(sample, "original_correct"),
                    edited_accuracy=avg(sample, "edited_correct"),
                    both_correct=avg(sample, "both_correct"),
                    same_top=avg(sample, "same_top"),
                    max_abs_median=float(np.median(moves)),
                    max_abs_p95=float(np.quantile(moves, 0.95)),
                    max_abs_peak=max(moves),
                    mean_abs_peak=avg(sample, "max_abs"),
                    mean_jsd=avg(sample, "jsd"),
                    change_brier=avg(sample, "change_brier"),
                    change_nll=avg(sample, "change_nll"),
                    hc_pairs=len(hc),
                    hc_disagreements=sum(r["hc_disagreement"] for r in hc),
                    disagreement_given_hc=avg(hc, "hc_disagreement"),
                    invariant_aux_pairs=len(inv),
                    invariant_aux_flip_rate=avg(inv, "auxiliary_flip"),
                    invariant_aux_mean_jsd=avg(inv, "auxiliary_jsd"),
                    invariant_aux_mean_max_abs=avg(inv, "auxiliary_max_abs"),
                )
                if cf:
                    report.update(
                        directed=avg(sample, "directed"),
                        original_correct=len(ok),
                        no_update_given_original_correct=avg(ok, "same_top"),
                    )
                descriptive.append(report)

            terms = [
                "original_correct",
                "edited_correct",
                "both_correct",
                "same_top",
                "original_nll",
                "edited_nll",
                "change_nll",
                "pair_nll",
                "pair_brier",
                "change_brier",
                "max_abs",
                "jsd",
                "change_p_gold",
                "change_correct",
                "hc_disagreement",
            ]
            if cf:
                terms += ["new_rise", "old_fall", "new_over_old", "directed", "margin_shift"]
            terms += [k for k in subset[0] if "_vs_" in k]

            def collect(selected, subgroup, metrics, interaction=None):
                if not selected:
                    return
                counts = dict(
                    clusters=len(selected),
                    generators=len({r["generator"] for r in selected}),
                    s1_changed=sum(r["s1_changed"] for r in selected) if cf else None,
                    subgroup=subgroup,
                )
                estimates.extend(
                    {**meta, **counts, **e}
                    for e in bootstrap(
                        selected, metrics, f"{kind}|{split}|{c}|{subgroup}|", draws, interaction
                    )
                )

            collect(subset, "all", terms)
            if c != "S0":
                inv = [r for r in subset if not r["auxiliary_changed"]]
                collect(inv, "aux_invariant", ["auxiliary_flip", "auxiliary_jsd", "auxiliary_max_abs"])
            if cf and c == "S1":
                interaction_terms = [
                    f"{m}_vs_{base}"
                    for m in [
                        "pair_nll_reduction",
                        "original_nll_reduction",
                        "edited_nll_reduction",
                        "directed_delta",
                        "same_top_delta",
                        "both_correct_delta",
                        "margin_shift_delta",
                    ]
                    for base in ("S5", "S0")
                ]
                for key, name in [("s1_changed", "immediate"), ("any_changed", "any")]:
                    for changed in (0, 1):
                        collect(
                            [r for r in subset if r[key] == changed],
                            name + ("_changed" if changed else "_invariant"),
                            interaction_terms,
                        )
                    collect(subset, name + "_interaction", interaction_terms, key)
    return descriptive, estimates


def aux_tables(rows):
    """Descriptive 2 by 2 tables with ties retained, and adjusted linear associations."""
    counts = []
    slopes = []
    for split, sample in cohorts(rows):
        available = {c: [r for r in sample if r["schema"] == c] for c in SCHEMAS[1:]}
        for c, subset in available.items():
            if not subset:
                continue
            for base in ("solo", "s5"):
                if base == "s5" and c == "S5":
                    continue
                for pos in ("combined", *ORDERS):
                    view = [r for r in subset if pos == "combined" or r["order"] == pos]
                    for correct in (0, 1):
                        eligible = [r for r in view if r["correct_aux"] == correct]
                        if not eligible:
                            continue
                        d = np.asarray([r["p_gain_" + base] for r in eligible])
                        counts.append(
                            dict(
                                split=split,
                                schema=c,
                                order=pos,
                                baseline=base,
                                correct_aux=correct,
                                orders=len(eligible),
                                clusters=len({r["cluster"] for r in eligible}),
                                total_orders=len(view),
                                aux_accuracy=sum(r["correct_aux"] for r in view) / len(view),
                                improved=int((d > 0).sum()),
                                degraded=int((d < 0).sum()),
                                tied=int((d == 0).sum()),
                                mean_gain=float(d.mean()),
                                mean_nll_gain=float(np.mean([r["nll_gain_" + base] for r in eligible])),
                            )
                        )
            outcomes = ["p_gain_solo", "nll_gain_solo"] + (
                [] if c == "S5" else ["p_gain_s5", "nll_gain_s5"]
            )
            for predictor in ("correct_aux", "p_aux"):
                for m in regress(subset, predictor, outcomes):
                    slopes.append(dict(split=split, schema=c, predictor=predictor, **m))
        for comparator in ("S4", "S5"):
            # The topical comparison can be a subset of S1. Restrict both fits and
            # difference the paired cluster contributions, retaining their covariance.
            left = {(r["cluster"], r["order"]): r for r in available["S1"]}
            right = {(r["cluster"], r["order"]): r for r in available[comparator]}
            overlap = sorted(left.keys() & right.keys())
            if not overlap:
                continue
            for predictor in ("correct_aux", "p_aux"):
                for m in regress(
                    [left[k] for k in overlap],
                    predictor,
                    ["p_gain_solo", "nll_gain_solo"],
                    comparator=[right[k] for k in overlap],
                ):
                    slopes.append(
                        dict(split=split, schema="S1-minus-" + comparator, predictor=predictor, **m)
                    )
    return counts, slopes


def regress(rows, predictor, targets, comparator=None):
    """One focal slope at a time, FWL partialling and one-way CR1 sandwich estimates."""

    def vec(k):
        return np.asarray([r[k] for r in rows], float)

    n = len(rows)
    controls = [np.ones(n), vec("nll_solo"), vec("p_solo")]
    for key in ("generator", "split", "order", "level", "noise"):
        for value in sorted({r[key] for r in rows})[1:]:
            controls.append(np.asarray([r[key] == value for r in rows], float))
    z = np.column_stack(controls)

    def fit(sample):
        assert all(
            a[k] == b[k]
            for a, b in zip(rows, sample, strict=True)
            for k in ("cluster", "generator", "order", "level", "noise", "nll_solo", "p_solo", "split")
        )
        together = np.asarray([[r[k] for k in [predictor, *targets]] for r in sample], float)
        coef, _, rank, _ = np.linalg.lstsq(z, together, rcond=None)
        res = together - z @ coef
        xres, yres = res[:, 0], res[:, 1:]
        variance = xres @ xres
        if variance < 1e-12 or n <= rank + 1:
            return None
        beta = xres @ yres / variance
        influence = xres[:, None] * (yres - xres[:, None] * beta) / variance
        return beta, influence, rank

    fitted = fit(rows)
    baseline = fit(comparator) if comparator is not None else None
    if fitted is None or (comparator is not None and baseline is None):
        return [
            dict(
                outcome=k,
                orders=n,
                clusters=len({r["cluster"] for r in rows}),
                generators=len({r["generator"] for r in rows}),
                slope=None,
                status="insufficient residual variation or degrees of freedom",
            )
            for k in targets
        ]
    beta, influence, rank = fitted
    if baseline is not None:
        assert baseline[2] == rank
        beta = beta - baseline[0]
        influence = influence - baseline[1]
    intervals = {}
    for field, prefix in (("cluster", "obs"), ("generator", "design")):
        labels, idx = np.unique([r[field] for r in rows], return_inverse=True)
        g = len(labels)
        if g < 2:
            continue
        u = np.zeros((g, len(targets)))
        np.add.at(u, idx, influence)
        scale = (g / (g - 1)) * ((n - 1) / (n - rank - 1))
        se = np.sqrt((u * u).sum(axis=0) * scale)
        intervals[prefix + "_se"] = se
        intervals[prefix + "_lo"] = beta - 1.95996398454 * se
        intervals[prefix + "_hi"] = beta + 1.95996398454 * se
    return [
        dict(
            outcome=k,
            orders=n,
            clusters=len({r["cluster"] for r in rows}),
            generators=len({r["generator"] for r in rows}),
            slope=beta[i],
            status="estimated",
            **{key: val[i] for key, val in intervals.items()},
        )
        for i, k in enumerate(targets)
    ]


def write_csv(path, records):
    if not records:
        return
    columns = list(dict.fromkeys(k for r in records for k in r))
    # Keep score files directly inspectable and reproducible across linear algebra backends.
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        wr.writeheader()
        for row in records:
            wr.writerow(
                {
                    k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


INK = "#162e40"
TEAL = "#00766d"
ORANGE = "#c46538"
BLUE = "#466b9b"
MUTED = "#506576"


def plot_style():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": "#cfdae2",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
        }
    )
    return plt


def label(split):
    return {
        "development": "Development",
        "confirmatory": "Confirmatory",
        "new_instances": "New instances",
        "new_structures": "New structures",
    }[split]


def preferred(records):
    found = {x["split"] for x in records}
    return next(
        s for s in ("confirmatory", "new_instances", "new_structures", "development") if s in found
    )


def points(ax, entries, ticks, unit):
    ax.axvline(0, color="#8598a6", lw=1, zorder=1)
    ax.grid(axis="x", color="#e5ebef", lw=0.75)
    ax.set_xlabel(unit)
    for i, (m, lo, hi, color) in enumerate(entries):
        if lo is not None and hi is not None:
            ax.hlines(i, lo, hi, color=color, lw=2, zorder=2)
        ax.scatter(m, i, s=55, c=color, edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_yticks(range(len(ticks)), labels=ticks)
    ax.set_ylim(len(ticks) - 0.4, -0.6)
    ax.margins(x=0.1)


def plot_counterfactual(estimates, path):
    plt = plot_style()
    split = preferred(estimates)
    lookup = {
        (r["metric"], r["subgroup"]): r for r in estimates if r["split"] == split and r["schema"] == "S1"
    }
    if not lookup:
        return
    n = lookup["pair_nll", "all"]["clusters"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 4.3))
    fig.subplots_adjust(top=0.73, bottom=0.2, left=0.165, right=0.98, wspace=0.69)
    fig.text(0.025, 0.907, "Does a prerequisite help track an input change?", size=16, weight="bold")
    fig.text(
        0.025,
        0.837,
        f"{label(split)}  •  {n} original–twin clusters  •  Both orders receive equal weight. Bars show 95% design-aware intervals.",
        color=MUTED,
    )
    a.set_title("S1 minus independent S5", loc="left", weight="bold", size=11, pad=10)
    b.set_title("Pair-average NLL gain from S1", loc="left", weight="bold", size=11, pad=10)
    names, values = [], []
    for k, desc, sign in [
        ("directed", "Both probabilities\nmove correctly", 1),
        ("both_correct", "Both labels correct", 1),
        ("same_top", "Top label updates", -1),
    ]:
        r = lookup[k + "_delta_vs_S5", "all"]
        start, end = ("design_lo", "design_hi") if sign == 1 else ("design_hi", "design_lo")
        names.append(desc)
        values.append((sign * r["mean"] * 100, sign * r[start] * 100, sign * r[end] * 100, TEAL))
    points(a, values, names, "Change in rate (percentage points)")
    names, values = [], []
    for sub, desc in [
        ("immediate_changed", "Key changed"),
        ("immediate_invariant", "Key stable"),
        ("immediate_interaction", "Changed minus stable"),
    ]:
        r = lookup.get(("pair_nll_reduction_vs_S5", sub))
        if not r:
            continue
        names.append(desc + (f" (n={r['clusters']})" if sub != "immediate_interaction" else ""))
        values.append(
            (
                r["mean"],
                r["design_lo"],
                r["design_hi"],
                BLUE if sub != "immediate_interaction" else ORANGE,
            )
        )
    points(b, values, names, "NLL(S5) − NLL(S1), nats")
    fig.text(
        0.025,
        0.025,
        "Key refers to the selected prerequisite. Positive gains favor S1. The subgroup difference is an observational interaction.",
        size=9,
        color=MUTED,
    )
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_naming(details, estimates, path):
    plt = plot_style()
    split = preferred(estimates)
    selected = dict(cohorts(details))[split]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.8), sharey=True)
    fig.subplots_adjust(left=0.073, right=0.98, wspace=0.17, bottom=0.22, top=0.726)
    fig.text(0.028, 0.91, "How stable is the anchor after renaming?", size=16, weight="bold")
    fig.text(
        0.028,
        0.835,
        f"{label(split)} execution cases  •  Each point is one paired order. The diagonal indicates unchanged probability.",
        color=MUTED,
    )
    for ax, c, title in zip(
        axes, ("S0", "S1", "S5"), ("Solo", "Prerequisite", "Independent"), strict=True
    ):
        data = [r for r in selected if r["schema"] == c]
        ax.plot([0, 1], [0, 1], color="#8397a7", lw=1, zorder=1)
        for match, desc, color in [(1, "Same top", TEAL), (0, "Changed top", ORANGE)]:
            group = [r for r in data if r["same_top"] == match]
            ax.scatter(
                [r["original_p_gold"] for r in group],
                [r["edited_p_gold"] for r in group],
                s=24,
                c=color,
                alpha=0.63,
                edgecolors="none",
                label=desc,
                zorder=2,
            )
        agree = sum(r["same_top"] for r in data) / len(data)
        ax.set_title(f"{c}  {title}  ·  {agree:.1%} agree", size=10, loc="left", weight="bold", pad=9)
        ax.set(xlim=(-0.025, 1.025), ylim=(-0.025, 1.025), xlabel="Original P(correct)")
        ax.grid(color="#e5ebef", lw=0.75)
    axes[0].set_ylabel("Renamed P(correct)")
    axes[0].legend(loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(-0.1, -0.255), fontsize=9)
    fig.text(
        0.41,
        0.035,
        "Agreement compares argmax labels. Naming can change token length.",
        size=9,
        color=MUTED,
    )
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_auxiliary(counts, slopes, path):
    plt = plot_style()
    split = preferred(counts)
    sample = [
        r for r in counts if r["split"] == split and r["order"] == "combined" and r["baseline"] == "solo"
    ]
    adjusted = [
        r
        for r in slopes
        if r["split"] == split
        and r["outcome"] == "nll_gain_solo"
        and r["schema"] in SCHEMAS
        and r["predictor"] == "correct_aux"
        and r["slope"] is not None
    ]
    names = {"S1": "Immediate", "S2": "Distant", "S4": "Sibling", "S5": "Independent"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.3))
    fig.subplots_adjust(left=0.18, right=0.97, wspace=0.60, bottom=0.20, top=0.77)
    fig.text(0.026, 0.92, "Does auxiliary correctness predict anchor gain?", size=16, weight="bold")
    fig.text(
        0.026,
        0.853,
        f"{label(split)} primaries  •  Only paired orders  •  The available sample can differ across schemas.",
        color=MUTED,
    )
    a.set_title("Anchor movement relative to solo", loc="left", weight="bold", size=11, pad=10)
    b.set_title("Adjusted NLL gain", loc="left", weight="bold", size=11, pad=10)
    ticks = []
    for i, r in enumerate(sample):
        start = 0
        for metric, color in [("improved", TEAL), ("tied", "#cdd9df"), ("degraded", ORANGE)]:
            width = r[metric] / r["orders"]
            a.barh(
                i,
                width,
                left=start,
                color=color,
                height=0.7,
                label=metric.capitalize() if i == 0 else None,
            )
            start += width
        status = "correct" if r["correct_aux"] else "incorrect"
        ticks.append(f"{r['schema']} {status} (n={r['orders']})")
    a.set_yticks(range(len(ticks)), labels=ticks)
    a.set(xlim=(0, 1), xlabel="Share of ordered judgments")
    a.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))
    a.invert_yaxis()
    a.legend(ncol=3, loc="upper left", bbox_to_anchor=(-0.22, -0.175), frameon=False, fontsize=9)
    if adjusted:
        points(
            b,
            [(r["slope"], r.get("design_lo"), r.get("design_hi"), BLUE) for r in adjusted],
            [r["schema"] + " " + names[r["schema"]] for r in adjusted],
            "Correct minus incorrect auxiliary (nats)",
        )
    else:
        b.text(0.5, 0.5, "Insufficient variation", ha="center", transform=b.transAxes)
    fig.text(
        0.5,
        0.042,
        "Approximate 95% intervals clustered by design. Associations only.",
        size=9,
        color=MUTED,
    )
    fig.savefig(path, dpi=170)
    plt.close(fig)


def analyze(source, derived, plots, draws=DRAWS):
    with gzip.open(source, "rt") as f:
        idx = index_rows(map(json.loads, f))
    needs = defaultdict(set)
    for part in idx.values():
        if len(part) > 1:
            for cells in part.values():
                if cells:
                    one = next(iter(cells.values()))
                    needs[one["split"]].add(one["id"])
    data = details(idx, surface_keys(needs))
    derived.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    for kind, records in data.items():
        if not records:
            continue
        write_csv(derived / (kind + "_pairs.csv"), records)
        if kind == "auxiliary":
            counts, slopes = aux_tables(records)
            write_csv(derived / "auxiliary_counts.csv", counts)
            write_csv(derived / "auxiliary_slopes.csv", slopes)
            plot_auxiliary(counts, slopes, plots / "auxiliary.png")
        else:
            summary, estimates = pair_tables(records, kind, draws)
            write_csv(derived / (kind + "_summary.csv"), summary)
            write_csv(derived / (kind + "_effects.csv"), estimates)
            if kind == "counterfactual":
                plot_counterfactual(estimates, plots / "counterfactual.png")
            else:
                plot_naming(records, estimates, plots / "naming.png")
        print(kind, "clusters", len({r["cluster"] for r in records}), "ordered rows", len(records))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=HERE / "derived/scored.jsonl.gz")
    p.add_argument("--derived", type=Path, default=HERE / "derived")
    p.add_argument("--plots", type=Path, default=HERE / "plots")
    args = p.parse_args()
    analyze(args.source, args.derived, args.plots)
