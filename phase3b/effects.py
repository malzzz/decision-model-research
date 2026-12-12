#!/usr/bin/env python3
"""Offline, paired B1/B2 analysis. Inputs have already passed the wire and key audits."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DRAWS, SEED = 12_000, 202612125
EPS, MARGIN, HC = 1e-12, 0.02, 0.90
ORDERS = ("first", "last")
SPLITS = ("development", "new_instances", "new_structures")
POOL = "confirmatory"
SOLO, S1, S5 = "S0", "S1.common", "S5.common"
CORE = (SOLO, S1, S5)
# A positive effect is an improvement on the left (test) relative to the right.
PRIMARY = "S1c-S5c"
PAIRS = {
    PRIMARY: (S1, S5),
    "S1c-S0": (S1, SOLO),
    "S5c-S0": (S5, SOLO),
    "S1-S5": ("S1", "S5"),
    "S1-stamp": ("S1", "S9-S1"),
    "S5-stamp": ("S5", "S9-S5"),
    "S1c-S4c": (S1, "S4.common"),
    "S1c-S2c": (S1, "S2.common"),
    "S2c-S5c": ("S2.common", S5),
    "S3-S0": ("S3", SOLO),
    "S6-S7": ("S6", "S7"),
    "S8c-S0": ("S8.common", SOLO),
    "S3-stamp": ("S3", "S9-S3"),
}
SECONDARY = tuple(k for k in PAIRS if k != PRIMARY)
PAIRS.update(
    {
        "S1-S0": ("S1", SOLO),
        "S5-S0": ("S5", SOLO),
        "S1-S4": ("S1", "S4"),
        "S1-S2": ("S1", "S2"),
        "S2-S5": ("S2", "S5"),
        "S8-S0": ("S8", SOLO),
        "S4c-S5c": ("S4.common", S5),
        "S6-stamp": ("S6", "S9-S6"),
        "S7-stamp": ("S7", "S9-S7"),
        "S1c-S1": (S1, "S1"),
        "S5c-S5": (S5, "S5"),
    }
)
B1 = set(CORE) | {"S1", "S5", "S9-S1", "S9-S5"}
CONDITIONS = sorted({c for pair in PAIRS.values() for c in pair})
META = (
    "id",
    "split",
    "family",
    "generator",
    "level",
    "noise",
    "depth",
    "state_tokens",
    "n_direct",
    "n_intermediate",
    "branching",
)


def variants(c):
    return ("S0.solo",) if c == SOLO else tuple(c + "." + order for order in ORDERS)


def write(path, rows):
    assert rows
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def load(path, stage):
    """Collapse aliases for each contrast, keeping the one mapping per named role."""
    if not __debug__:
        raise RuntimeError("Run the audited analysis with assertions enabled")
    use = {v for c in CONDITIONS for v in variants(c)}
    obs = {}
    body_scores = {}
    with gzip.open(path, "rt") as stream:
        for r in map(json.loads, stream):
            if r["kind"] != "primary" or r["variant"] not in use:
                continue
            if stage in ("pilot", "development") and r["split"] != "development":
                raise ValueError("Use a development-only input for pilot or development analysis")
            assert r["id"] == r["cluster"] and r["split"] in SPLITS
            assert r["gold"] in ("A", "B", "C", "D")
            p = np.asarray(r["p"], dtype=float)
            assert p.shape == (4,) and np.isfinite(p).all() and 0 <= p.min() <= p.max() <= 1
            assert abs(p.sum() - 1) <= 1e-5
            key = (r["id"], r["body"])
            assert body_scores.setdefault(key, tuple(p)) == tuple(p), key
            item = obs.setdefault(
                r["id"], dict(meta={k: r[k] for k in META}, gold="ABCD".index(r["gold"]), cells={})
            )
            assert item["meta"].setdefault("b2", r.get("b2", False)) == r.get("b2", False)
            if "far_distance" in r:
                far = r["far_distance"]
                assert far is None or int(far) > 1
                assert item["meta"].setdefault("far_distance", far) == far
            assert item["gold"] == "ABCD".index(r["gold"])
            assert all(item["meta"][k] == r[k] for k in META)
            assert r["variant"] not in item["cells"]
            item["cells"][r["variant"]] = (p, r["tokens"])
            if r["variant"].startswith("S2."):
                assert int(r["distance"]) > 1
                assert item["meta"].setdefault("far_distance", int(r["distance"])) == int(r["distance"])
    for item in obs.values():
        cells = item["cells"]
        for c in CORE:
            assert all(v in cells for v in variants(c)), (item["meta"]["id"], c)
        for c in CONDITIONS:
            names = variants(c)
            have = [v in cells for v in names]
            # Some B3/B5 originals and pilot order aliases also have these
            # responses. They cannot enlarge the designated B2 sample.
            if c not in B1 and not item["meta"]["b2"]:
                for v in names:
                    cells.pop(v, None)
            elif any(have) != all(have):
                if stage == "final":
                    raise ValueError(f"Incomplete order pair {item['meta']['id']} {c}")
                for v in names:
                    cells.pop(v, None)
        for order in ORDERS:
            for c in CONDITIONS:
                v = c + "." + order
                if v in cells and c.endswith(".common"):
                    assert cells[v][1] == cells[S1 + "." + order][1]
            for a, b in [
                ("S6", "S7"),
                ("S1", "S9-S1"),
                ("S5", "S9-S5"),
                ("S3", "S9-S3"),
                ("S6", "S9-S6"),
                ("S7", "S9-S7"),
            ]:
                u, v = a + "." + order, b + "." + order
                if u in cells and v in cells:
                    assert cells[u][1] == cells[v][1]
    sizes = {s: sum(x["meta"]["split"] == s for x in obs.values()) for s in SPLITS}
    if stage == "final":
        audit_coverage(obs)
    if stage in ("core", "final"):
        assert tuple(sizes.values()) == (480, 480, 240), sizes
    elif stage == "development":
        assert sizes["development"] == 480, sizes
    assert obs
    return [obs[k] for k in sorted(obs)]


def audit_coverage(obs):
    """A final table must match all selected, applicable B1 and B2 cells."""
    n_by_generator = defaultdict(int)
    for item in obs.values():
        m = item["meta"]
        g = (m["split"], m["generator"])
        n_by_generator[g] += int(m["b2"])
        for c in CONDITIONS:
            expected = c in B1 or m["b2"]
            if c in ("S2", "S2.common") and not m.get("far_distance"):
                expected = False
            if c in ("S6", "S7", "S9-S6", "S9-S7") and m["depth"] < 3:
                expected = False
            for v in variants(c):
                if (v in item["cells"]) != expected:
                    raise ValueError(f"Unexpected coverage for {m['id']} {v}")
    target = dict(zip(SPLITS, (2, 4, 8)))
    assert len(n_by_generator) == 108
    assert all(n == target[s] for (s, g), n in n_by_generator.items())


def score(p, truth, floor=EPS):
    """Compute scores before positional averaging. p has shape (observations, positions, 4)."""
    top = p.argmax(-1)
    gold = np.eye(4)[truth][:, None, :]
    p_true = np.sum(p * gold, axis=-1)
    return dict(
        top=top,
        accuracy=(top == truth[:, None]).astype(float),
        p_true=p_true,
        brier=((p - gold) ** 2).sum(-1),
        nll=-np.log(np.maximum(p_true, floor)),
        confidence=p.max(-1),
    )


def js(p, q):
    def to_mean(x):
        ratio = np.divide(2 * x, p + q, out=np.ones_like(p + q, dtype=float), where=x > 0)
        return (x * np.log(ratio)).sum(-1)

    return np.maximum(0, (to_mean(p) + to_mean(q)) / 2)


def mcnemar(gains, losses):
    """Exact two-sided binomial tail on discordances. Both counts are per observation."""
    n = int(gains + losses)
    tail = sum(math.comb(n, k) for k in range(min(int(gains), int(losses)) + 1))
    return min(1.0, 2 * tail / (1 << n))


def calibration(conf, hit):
    """Complete ties for selective risk. Left-closed calibration bins, except 1 belongs to last."""
    bins = np.minimum(9, np.floor(10 * conf).astype(int))
    table, risk, ece, aurc = [], [], 0.0, 0.0
    for i in range(10):
        sel = bins == i
        n = int(sel.sum())
        c, a = (conf[sel].mean(), hit[sel].mean()) if n else (None, None)
        if n:
            ece += n * abs(c - a) / len(hit)
        table.append(dict(bin=i, n=n, confidence=c, accuracy=a))
    order = np.argsort(-conf, kind="stable")
    end = np.flatnonzero(np.r_[np.diff(conf[order]) != 0, True])
    errors = np.cumsum(1 - hit[order])
    prev = 0
    for i in end:
        n = int(i) + 1
        r = errors[i] / n
        aurc += (n - prev) / len(hit) * r
        risk.append(dict(n=n, threshold=conf[order[i]], coverage=n / len(hit), risk=r))
        prev = n
    return table, risk, ece, aurc


def weights(meta, draws, hierarchical):
    """Yield weights of paired observations, stratified by actual split and family.

    Distinct draws of the same generator each receive an independent sample of observations.
    A selected design contributes its own number of eligible observations. Within each
    stratum the contribution is normalized to preserve that stratum's overall share.
    """
    strata = defaultdict(lambda: defaultdict(list))
    for j, r in enumerate(meta):
        strata[r["split"], r["family"]][r["generator"]].append(j)
    salt = "\n".join(x["id"] for x in meta).encode()
    key = int(hashlib.sha256(salt).hexdigest()[:16], 16)
    rng = np.random.default_rng([SEED, key, int(hierarchical)])
    n = len(meta)
    for start in range(0, draws, 500):
        batch = min(draws - start, 500)
        w = np.zeros((batch, n))
        for groups in strata.values():
            sizes = np.array([len(g) for g in groups.values()])
            ids = np.concatenate(list(groups.values()))
            count = len(ids)
            if not hierarchical:
                take = rng.integers(count, size=(batch, count))
                take += count * np.arange(batch)[:, None]
                freq = np.bincount(take.ravel(), minlength=batch * count).reshape(batch, count)
                w[:, ids] = freq / n
            else:
                starts = np.cumsum(sizes) - sizes
                g = rng.integers(len(sizes), size=(batch, len(sizes)))
                b, slot, _ = np.nonzero(np.arange(sizes.max())[None, None, :] < sizes[g][:, :, None])
                gi = g[b, slot]
                take = b * count + starts[gi] + rng.integers(sizes[gi])
                freq = np.bincount(take, minlength=batch * count).reshape(batch, count)
                w[:, ids] = freq * (count / n) / freq.sum(axis=1, keepdims=True)
        yield w


def bootstrap(meta, data, draws=DRAWS):
    """Calculate both interval families for observation-level columns."""
    results = {}
    x = np.column_stack(list(data.values()))
    alpha = 0.05 / len(SECONDARY)
    for mode in ("fixed", "hier"):
        sample = np.concatenate(
            [np.einsum("ij,jk->ik", w, x) for w in weights(meta, draws, mode == "hier")]
        )
        q = np.quantile(sample, [0.025, 0.975, alpha / 2, 1 - alpha / 2], axis=0)
        for j, key in enumerate(data):
            results.setdefault(key, {})[mode] = q[:, j]
    return results


def intervals(row, key, q):
    for mode in q:
        row[f"{key}_{mode}_lo"], row[f"{key}_{mode}_hi"] = q[mode][:2]


def development_precision(meta, x):
    """Normal-approximation planning. Treat the development designs as exchangeable proxies."""
    n = len(meta)
    s = float(np.std(x, ddof=1)) if n > 1 else 0.0
    groups = defaultdict(list)
    for m, d in zip(meta, x, strict=True):
        groups[m["family"], m["generator"]].append(d)
    out = dict(n=n, designs=len(groups), mean=float(x.mean()), sd=s)
    between = defaultdict(list)
    estimates = dict(iid=lambda N, G: s * s / N)
    if n == 480 and len(groups) == 48 and {len(v) for v in groups.values()} == {10}:
        within = sum((len(v) - 1) * np.var(v, ddof=1) for v in groups.values()) / (n - len(groups))
        for (f, g), v in groups.items():
            between[f].append(np.mean(v))
        tau = max(0.0, np.mean([np.var(v, ddof=1) for v in between.values()]) - within / 10.0)
        out.update(within_variance=float(within), generator_variance=float(tau))
        estimates["design"] = lambda N, G: within / N + tau / G
    for mode, f in estimates.items():
        a, b = f(480, 48), f(240, 12)
        for name, var in zip((*SPLITS[1:], POOL), (a, b, 4 * a / 9 + b / 9), strict=True):
            se = math.sqrt(var)
            projection = dict(se=se, halfwidth95=1.959964 * se, mde80=2.801585 * se)
            for d in (MARGIN, 0.05, 0.10):
                if se:
                    shift = d / se
                    projection[f"power_{d}"] = 0.5 * (
                        math.erfc((1.959964 - shift) / math.sqrt(2))
                        + math.erfc((1.959964 + shift) / math.sqrt(2))
                    )
            out[mode + "_" + name] = projection
    return out


@dataclass
class Condition:
    p: np.ndarray
    stats: dict
    tokens: np.ndarray


def conditions(obs):
    """Each available condition contributes either one solo or two ordered requests."""
    truth = np.array([o["gold"] for o in obs])
    data = {}
    for c in CONDITIONS:
        names = variants(c)
        p = np.full((len(obs), len(names), 4), np.nan)
        tokens = np.zeros((len(obs), len(names)), dtype=int)
        for i, o in enumerate(obs):
            for j, name in enumerate(names):
                if name in o["cells"]:
                    p[i, j], tokens[i, j] = o["cells"][name]
        if tokens.any():
            data[c] = Condition(p, score(p, truth), tokens)
    return data


def orders(n):
    # A solo request appears just once in level summaries.
    if n == 1:
        yield "average", slice(None)
    else:
        for i, pos in enumerate(ORDERS):
            yield pos, slice(i, i + 1)
        yield "average", slice(None)


def summaries(group, tables, result):
    for c, d in tables.items():
        keep = (d.tokens > 0).all(axis=1)
        for pos, sl in orders(d.p.shape[1]):
            a = {k: v[keep, sl].ravel() for k, v in d.stats.items()}
            h, conf = a["accuracy"], a["confidence"]
            high = conf >= HC
            row = dict(
                sample=group,
                condition=c,
                position=pos,
                n=int(keep.sum()),
                decisions=len(h),
                mean_tokens=d.tokens[keep, sl].mean(),
                high_n=int(high.sum()),
                high_errors=int((high * (1 - h)).sum()),
                high_coverage=high.mean(),
                confidence_correct=conf[h == 1].mean() if np.any(h == 1) else None,
                confidence_incorrect=conf[h == 0].mean() if np.any(h == 0) else None,
                high_error_fraction=(high * (1 - h)).mean(),
                high_risk=1 - h[high].mean() if high.any() else None,
                clipped=int((a["p_true"] < EPS).sum()),
                zero=int((a["p_true"] == 0).sum()),
            )
            row.update({k: t.mean() for k, t in a.items() if k != "top"})
            cal, risk, row["ece"], row["aurc"] = calibration(conf, h)
            result["scores"].append(row)
            for name, rows in (("calibration", cal), ("risk", risk)):
                if c in CORE:
                    result[name].extend(dict(sample=group, condition=c, position=pos, **v) for v in rows)


def nll(p, floor=EPS):
    return -np.log(np.maximum(p, floor))


def compare(meta, tables, group, result, draws=DRAWS):
    # Group equal eligibility sets so contrasts use common paired resampling draws.
    batches = defaultdict(dict)
    interval_jobs = []
    for name, (left, right) in PAIRS.items():
        if left not in tables or right not in tables:
            continue
        a, b = tables[left], tables[right]
        ids = np.flatnonzero((a.tokens > 0).all(axis=1) & (b.tokens > 0).all(axis=1))
        if not len(ids):
            continue
        mm = [meta[i] for i in ids]
        x = {k: v[ids] for k, v in a.stats.items()}
        y = {k: v[ids] for k, v in b.stats.items()}
        # Positive deltas favor the test. A solo baseline broadcasts across both orders.
        changes = {
            metric: (y[metric] - x[metric] if metric in ("nll", "brier") else x[metric] - y[metric])
            for metric in ("nll", "brier", "accuracy", "p_true")
        }
        events = {
            "corrections": x["accuracy"] > y["accuracy"],
            "regressions": x["accuracy"] < y["accuracy"],
            "wrong_switch": (x["top"] != y["top"]) & (x["accuracy"] + y["accuracy"] == 0),
            "flips": x["top"] != y["top"],
            "confident_switch": (x["top"] != y["top"])
            & (np.maximum(x["confidence"], y["confidence"]) >= HC),
        }
        move = np.max(np.abs(a.p[ids] - b.p[ids]), axis=-1)
        divergences = js(a.p[ids], b.p[ids])
        batch = batches[tuple(ids)]
        both = changes["nll"].mean(axis=1)
        if name == PRIMARY and group == "development":
            result["precision"] = development_precision(mm, both)
        describe(group, name, mm, both, changes, result, x, y, move, divergences, draws)
        for pos, sl in orders(2):
            role = "descriptive"
            if pos == "average" and group == POOL:
                role = "primary" if name == PRIMARY else "secondary" if name in SECONDARY else role
            row = dict(
                sample=group,
                contrast=name,
                position=pos,
                test=left,
                reference=right,
                role=role,
                n=len(ids),
                generators=len({m["generator"] for m in mm}),
                paired_orders=move[:, sl].size,
            )
            vec = changes["nll"][:, sl].mean(axis=1)
            row.update(
                nll_sd=np.std(vec, ddof=1) if len(vec) > 1 else None,
                nll_median=np.median(vec),
                nll_p05=np.quantile(vec, 0.05),
                nll_p95=np.quantile(vec, 0.95),
                nll_min=vec.min(),
                nll_max=vec.max(),
                improve_fraction=(vec > 0).mean(),
                degrade_fraction=(vec < 0).mean(),
                mean_move=move[:, sl].mean(),
                max_move=move[:, sl].max(),
                median_move=np.median(move[:, sl]),
                mean_js=divergences[:, sl].mean(),
            )
            row.update({k: int(x[:, sl].sum()) for k, x in events.items()})
            if pos != "average":
                row["accuracy_exact_p"] = mcnemar(row["corrections"], row["regressions"])
            for metric, values in changes.items():
                for label, d in [("test", x), ("reference", y)]:
                    z = d[metric]
                    row[label + "_" + metric] = z[:, sl if z.shape[1] > 1 else slice(None)].mean()
                row["delta_" + metric] = values[:, sl].mean()
                if metric in ("nll", "brier"):
                    base = row["reference_" + metric]
                    row["relative_" + metric] = row["delta_" + metric] / base if base else None
                batch[name, pos, metric] = values[:, sl].mean(axis=1)
            batch[name, pos, "mean_move"] = move[:, sl].mean(axis=1)
            batch[name, pos, "mean_js"] = divergences[:, sl].mean(axis=1)
            for exponent in (8, 15):
                z = nll(y["p_true"], 10 ** (-exponent)) - nll(x["p_true"], 10 ** (-exponent))
                row[f"delta_nll_floor_1em{exponent}"] = z[:, sl].mean()
            if pos == "average":
                batch[name, pos, "interaction"] = changes["nll"][:, 1] - changes["nll"][:, 0]
                row["last_minus_first"] = batch[name, pos, "interaction"].mean()
            result["contrasts"].append(row)
            interval_jobs.append((row, tuple(ids)))
    bounds = {ids: bootstrap([meta[i] for i in ids], cols, draws) for ids, cols in batches.items()}
    for row, ids in interval_jobs:
        name, pos = row["contrast"], row["position"]
        for metric in ("nll", "brier", "accuracy", "p_true", "mean_move", "mean_js"):
            q = bounds[ids][name, pos, metric]
            intervals(row, metric, q)
            if row["role"] == "secondary" and metric == "nll":
                row["bonf_lo"], row["bonf_hi"] = q["hier"][2:]
        if pos == "average":
            intervals(row, "interaction", bounds[ids][name, pos, "interaction"])


def describe(group, contrast, meta, delta, changes, result, test, reference, move, jsd, draws):
    """Observation-level diagnostic slices. No independent tests on their many levels."""
    for i, m in enumerate(meta):
        result["paired"].append(
            dict(
                sample=group,
                contrast=contrast,
                **m,
                delta_nll=delta[i],
                max_move=move[i].max(),
                mean_js=jsd[i].mean(),
                first=changes["nll"][i, 0],
                last=changes["nll"][i, 1],
                delta_brier=changes["brier"][i].mean(),
                delta_accuracy=changes["accuracy"][i].mean(),
            )
        )
    if contrast == PRIMARY:
        for factor in ("generator", "family"):
            for level in sorted({m[factor] for m in meta}):
                keep = np.array([m[factor] != level for m in meta])
                if keep.any():
                    result["omissions"].append(
                        dict(
                            sample=group,
                            factor=factor,
                            omitted=level,
                            n=int(keep.sum()),
                            delta_nll=delta[keep].mean(),
                            shift=delta[keep].mean() - delta.mean(),
                        )
                    )
        order = np.argsort(-np.abs(delta), kind="stable")
        magnitude = np.argsort(-move.max(axis=1), kind="stable")
        for n in sorted({1, 5, max(1, math.ceil(0.05 * len(order)))}):
            if n >= len(order):
                continue
            keep = order[n:]
            result["tails"].append(
                dict(
                    sample=group,
                    omit_largest_absolute=n,
                    n=len(keep),
                    delta_nll=delta[keep].mean(),
                    delta_accuracy=changes["accuracy"][keep].mean(),
                    trim_movement_delta_nll=delta[magnitude[n:]].mean(),
                    trim_movement_delta_accuracy=changes["accuracy"][magnitude[n:]].mean(),
                )
            )
        for i in order[:10]:
            result["extremes"].append(
                dict(
                    sample=group,
                    **meta[i],
                    delta_nll=delta[i],
                    first=changes["nll"][i, 0],
                    last=changes["nll"][i, 1],
                )
            )
    factors = defaultdict(list)
    for i, m in enumerate(meta):
        for k in (
            "generator",
            "family",
            "level",
            "noise",
            "depth",
            "branching",
            "n_direct",
            "n_intermediate",
        ):
            factors[k, str(m[k])].append(i)
        far = m.get("far_distance")
        factors["far_distance", str(far) if far else "inapplicable"].append(i)
        if m["b2"] and far:
            factors["b2_far_distance", str(far)].append(i)
        bins = ["<300", "300–449", "450–599", "600+"]
        factors[
            "state_tokens", bins[int(np.searchsorted([300, 450, 600], m["state_tokens"], side="right"))]
        ].append(i)
        for k in ("level", "noise", "depth"):
            factors["family_" + k, m["family"] + "/" + str(m[k])].append(i)
    for (factor, level), idx in sorted(factors.items()):
        d = delta[idx]
        absolute = {}
        if contrast == PRIMARY and factor in ("family", "generator"):
            subset = [meta[i] for i in idx]
            q = bootstrap(subset, {"nll": d}, draws)["nll"]
            if factor == "generator":
                # A single generator supports observation resampling only.
                del q["hier"]
            intervals(absolute, "nll", q)
        if contrast in (PRIMARY, "S1c-S0") and factor in ("family", "generator"):
            for role, score_values in (("test", test), ("reference", reference)):
                for metric in ("accuracy", "nll", "brier", "p_true"):
                    absolute[role + "_" + metric] = score_values[metric][idx].mean()
                hit = score_values["accuracy"][idx]
                high = score_values["confidence"][idx] >= HC
                absolute[role + "_hc_coverage"] = high.mean()
                absolute[role + "_hc_risk"] = 1 - hit[high].mean() if high.any() else None
        result["subgroups"].append(
            dict(
                sample=group,
                contrast=contrast,
                factor=factor,
                level=level,
                n=len(idx),
                designs=len({meta[i]["generator"] for i in idx}),
                delta_nll=d.mean(),
                sd=np.std(d, ddof=1) if len(d) > 1 else None,
                median=np.median(d),
                proportion_improved=(d > 0).mean(),
                first=changes["nll"][idx, 0].mean(),
                last=changes["nll"][idx, 1].mean(),
                delta_brier=changes["brier"][idx].mean(),
                delta_accuracy=changes["accuracy"][idx].mean(),
                **absolute,
            )
        )


def analyze(obs, draws=DRAWS):
    result = defaultdict(list)
    for group in (*SPLITS, POOL):
        chosen = [
            o
            for o in obs
            if (o["meta"]["split"] in SPLITS[1:] if group == POOL else o["meta"]["split"] == group)
        ]
        if not chosen:
            continue
        tables = conditions(chosen)
        summaries(group, tables, result)
        compare([o["meta"] for o in chosen], tables, group, result, draws)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT / "derived/scored.jsonl.gz")
    p.add_argument("--out", type=Path, default=ROOT / "derived")
    p.add_argument("--stage", choices=["pilot", "development", "core", "final"], required=True)
    a = p.parse_args()
    data = load(a.source, a.stage)
    result = analyze(data)
    a.out.mkdir(exist_ok=True, parents=True)
    for suffix, rows in result.items():
        if suffix == "precision":
            (a.out / "effects_precision.json").write_text(json.dumps(rows, indent=2) + "\n")
        elif rows:
            write(a.out / f"effects_{suffix}.csv", rows)
    for item in result["contrasts"]:
        if item["position"] == "average" and item["contrast"] in (PRIMARY, "S1c-S0", "S5c-S0"):
            print(
                item["sample"],
                item["contrast"],
                item["n"],
                *(round(item[k], 5) for k in ("delta_nll", "nll_hier_lo", "nll_hier_hi")),
            )


if __name__ == "__main__":
    main()
