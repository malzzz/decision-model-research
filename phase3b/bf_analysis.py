"""Offline numerical verification for paired Linux BF16 and Mac Q8 projections."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np

from bf_panel import (
    CORE,
    FLOOR,
    HC,
    LETTERS,
    POSITIONS,
    RAW,
    REVISION,
    ROOT,
    SCORED,
    SOLO,
    SPLITS,
    TARGET,
    nll,
    scored,
    selection,
    validate_p,
    winner,
)
from bf_reference import WEIGHT_MANIFEST

DRAWS = 10_000
SEED = 310362
CONTRASTS = {"S1c-S5c": ("S1", "S5"), "S1c-S0": ("S1", "S0"), "S5c-S0": ("S5", "S0")}


def js(a, b):
    return 0.5 * math.fsum(
        v * math.log(2 * v / (x + y)) for x, y in zip(a, b, strict=True) for v in (x, y) if v > 0
    )


def brier(p, g):
    return sum((v - int(c == g)) ** 2 for c, v in zip(LETTERS, p, strict=True))


def field_row(a, b, gold):
    validate_p(a)
    validate_p(b)
    topa, topb = winner(a), winner(b)
    return dict(
        gold=gold,
        top_q8=topa,
        top_bf16=topb,
        agree=int(topa == topb),
        high_conf=int(max(max(a), max(b)) >= HC),
        max_gap=max(abs(x - y) for x, y in zip(a, b, strict=True)),
        js=js(a, b),
        true_q8=a[LETTERS.index(gold)],
        true_bf16=b[LETTERS.index(gold)],
        brier_q8=brier(a, gold),
        brier_bf16=brier(b, gold),
        nll_q8=nll(a, gold),
        nll_bf16=nll(b, gold),
    )


def compare_inputs(panel, data, raw, manifest_dir):
    expected = {q["body"]: (o, q) for o in panel for q in o["requests"]}
    assert len(expected) == sum(len(o["requests"]) for o in panel)
    assert all(
        o["reason"] == "smoke" or tuple(r["variant"] for r in o["requests"]) == CORE for o in panel
    )
    q8_hash = {}
    for path in sorted(manifest_dir.glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for q in map(json.loads, f):
                h = q["body"]
                if h in expected:
                    fp = (q["input_sha"], q["token_hash"], q["tokens"])
                    assert q8_hash.setdefault(h, fp) == fp
    assert q8_hash.keys() == expected.keys()
    result, seen = [], set()
    for r in map(json.loads, raw.read_text().splitlines()):
        h = r["body"]
        o, q = expected[h]
        assert h not in seen
        seen.add(h)
        assert (r["id"], r["reason"]) == (o["id"], o["reason"])
        assert (r["revision"], r["weights_sha256"]) == (REVISION, WEIGHT_MANIFEST)
        assert all(q[k] == r[k] for k in q)
        assert q8_hash[h] == (r["token_sha256"], r["token_hash"], r["tokens"])
        v = q["variant"]
        mac = data[o["id"]][v]
        assert mac["body"] == h
        fields = {"x": mac}
        if v != SOLO:
            (auxiliary,) = mac["aux"]
            assert auxiliary["wire"] == "y"
            fields["y"] = auxiliary
        assert fields.keys() == r["probabilities"].keys() == r["logits"].keys()
        for key, payload in fields.items():
            dist = r["probabilities"][key]
            assert list(dist) == list(LETTERS)
            b = [dist[c] for c in LETTERS]
            logits = np.array(r["logits"][key])
            z = np.exp(logits - logits.max())
            assert len(z) == 4 and np.allclose(z / z.sum(), b, rtol=1e-6, atol=1e-7)
            result.append(
                dict(
                    id=o["id"],
                    family=o["family"],
                    generator=o["generator"],
                    reason=o["reason"],
                    panel="random" if o["reason"] == "random" else "selected",
                    split=o["split"],
                    variant=v,
                    wire=key,
                    body=h,
                    tokens=r["tokens"],
                    seconds=r["forward_s"],
                    peak_rss_kib=r["peak_rss_kib"],
                    **field_row(payload["p"], b, payload["gold"]),
                )
            )
    assert seen == expected.keys()
    return result


def transitions(input_rows):
    by_id = defaultdict(dict)
    for r in input_rows:
        if r["wire"] == "x":
            by_id[r["id"]][r["variant"]] = r
    out = []
    for group in by_id.values():
        desc = {k: group[SOLO][k] for k in ("id", "generator", "family", "split", "panel", "reason")}
        assert len({r["gold"] for r in group.values()}) == 1
        for label, (first, second) in CONTRASTS.items():
            for pos in POSITIONS:
                a = group[f"{first}.common.{pos}"]
                b = group[SOLO if second == "S0" else f"{second}.common.{pos}"]
                changes = {}
                for model in ("q8", "bf16"):
                    new, old = a["top_" + model], b["top_" + model]
                    gold = a["gold"]
                    changes["labels_" + model] = old + new
                    changes["transition_" + model] = (
                        "fixed"
                        if old == new and old == gold
                        else "miss"
                        if old == new
                        else "loss"
                        if old == gold
                        else "gain"
                        if new == gold
                        else "wrong_swap"
                    )
                    for metric in ("nll", "brier"):
                        changes[metric + "_" + model] = b[metric + "_" + model] - a[metric + "_" + model]
                    changes["acc_" + model] = int(new == gold) - int(old == gold)
                out.append(dict(**desc, contrast=label, position=pos, **changes))
    return out


def field_summary(rows):
    gaps = np.array([r["max_gap"] for r in rows])
    return dict(
        fields=len(rows),
        agreements=sum(r["agree"] for r in rows),
        confident=sum(r["high_conf"] for r in rows),
        confident_disagreements=sum(r["high_conf"] * (1 - r["agree"]) for r in rows),
        maximum_gap=float(max(gaps)),
        median_gap=float(np.median(gaps)),
        p95_gap=float(np.percentile(gaps, 95)),
        mean_js=float(np.mean([r["js"] for r in rows])),
        clipped={m: sum(r["true_" + m] < FLOOR for r in rows) for m in ("q8", "bf16")},
    )


def stratified_means(values, keys, rng):
    """Rows are observations. Resample inside each family by split, keeping columns paired."""
    groups = defaultdict(list)
    for i, (split, family) in enumerate(keys):
        groups[split, family].append(i)
    assert all(len(idx) == 2 for idx in groups.values())
    weights = np.array([2 if split == SPLITS[0] else 1 for split, family in groups], float)
    weights /= weights.sum()
    means = np.zeros(values.shape[1])
    draws = np.zeros((DRAWS, values.shape[1]))
    for w, idx in zip(weights, groups.values(), strict=True):
        means += w * values[idx].mean(0)
        draws += w * values[rng.choice(idx, size=(DRAWS, len(idx)))].mean(1)
    return means, draws


def effect_summary(items, rng):
    """Pool paired losses after averaging positions, never treating orders as independent cases."""
    groups = defaultdict(list)
    for r in items:
        groups[r["id"]].append(r)
    assert all({r["position"] for r in g} == set(POSITIONS) and len(g) == 2 for g in groups.values())
    strata = [(g[0]["split"], g[0]["family"]) for g in groups.values()]
    values = np.array(
        [[np.mean([r["nll_" + m] for r in g]) for m in ("q8", "bf16")] for g in groups.values()]
    )
    diffs = values[:, 1] - values[:, 0]
    values = np.column_stack((values, diffs))
    if items[0]["panel"] == "random":
        means, draws = stratified_means(values, strata, rng)
        interval = np.percentile(draws, [2.5, 97.5], axis=0).T.tolist()
    else:
        means = values.mean(0)
        interval = None
    flipped = [r for r in items if r["labels_q8"][0] != r["labels_q8"][1]]
    changes = [r for r in items if r["acc_q8"]]
    return dict(
        observations=len(groups),
        mean_nll_q8=float(means[0]),
        mean_nll_bf16=float(means[1]),
        mean_nll_bf16_minus_q8=float(means[2]),
        ci_q8_bf16_difference=interval,
        same_sign=int((np.sign(values[:, 0]) == np.sign(values[:, 1])).sum()),
        median_abs_effect_gap=float(np.median(np.abs(diffs))),
        max_abs_effect_gap=float(max(np.abs(diffs))),
        position_pairs=len(items),
        q8_winner_changes=len(flipped),
        bf16_changed_too=sum(r["labels_bf16"][0] != r["labels_bf16"][1] for r in flipped),
        identical_winner_transition=sum(r["labels_q8"] == r["labels_bf16"] for r in flipped),
        q8_correctness_changes=len(changes),
        same_correctness_change=sum(r["acc_q8"] == r["acc_bf16"] for r in changes),
        transitions={m: dict(Counter(r["transition_" + m] for r in items)) for m in ("q8", "bf16")},
    )


def summarize(fields, effects):
    results = {}
    rng = np.random.default_rng(SEED)
    for panel in ("random", "selected"):
        results[panel] = {}
        for split in (*SPLITS, "combined"):

            def in_group(r):
                return r["panel"] == panel and (r["split"] == split or split == "combined")

            f = [r for r in fields if in_group(r)]
            e = [r for r in effects if in_group(r)]
            anchor = [r for r in f if r["wire"] == "x"]
            results[panel][split] = dict(
                anchor=field_summary(anchor),
                auxiliary=field_summary([r for r in f if r["wire"] == "y"]),
                seconds=sum(r["seconds"] for r in anchor),
                peak_rss_kib=max(r["peak_rss_kib"] for r in anchor),
                strata=dict(Counter(r["reason"] for r in anchor if r["variant"] == SOLO)),
                by_variant={v: field_summary([r for r in anchor if r["variant"] == v]) for v in CORE},
                contrasts={
                    c: effect_summary([r for r in e if r["contrast"] == c], rng) for c in CONTRASTS
                },
            )
    return results


def chart(fields, effects, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    fig.suptitle(
        "BF16 numerical verification • same inputs, different implementations", fontsize=14, weight="bold"
    )
    for col, (panel, color) in enumerate((("random", "#087779"), ("selected", "#b05026"))):
        anchors = [r for r in fields if r["panel"] == panel and r["wire"] == "x"]
        cases = defaultdict(list)
        for r in effects:
            if r["contrast"] == "S1c-S5c" and r["panel"] == panel:
                cases[r["id"]].append(r)
        panel_name = "Stratified random" if not col else "Outcome and length diagnostics"
        for row in range(2):
            a = ax[row, col]
            if not row:
                points = [(r["true_q8"], r["true_bf16"], r["split"]) for r in anchors]
                lim = (-0.03, 1.03)
                a.set_title(f"{panel_name}  ·  {len(cases)} observations", fontsize=11)
                measure = "P(correct option)"
            else:
                points = [
                    (
                        np.mean([r["nll_q8"] for r in g]),
                        np.mean([r["nll_bf16"] for r in g]),
                        g[0]["split"],
                    )
                    for g in cases.values()
                ]
                xy = [z for x, y, _ in points for z in (x, y)]
                m, M = min(min(xy), 0), max(max(xy), 0)
                pad = max(0.1 * (M - m), 0.005)
                lim = (m - pad, M + pad)
                a.axhline(0, linewidth=0.75, color="#a7a7a7")
                a.axvline(0, linewidth=0.75, color="#a7a7a7")
                measure = "S5 − S1 mean ΔNLL (nats)"
            a.plot(lim, lim, color="#768496", ls="--", lw=0.9, zorder=1)
            for s, marker in zip(SPLITS, ("o", "^")):
                part = [(x, y) for x, y, k in points if k == s]
                a.scatter(
                    *zip(*part),
                    s=30 if row else 19,
                    c=color,
                    marker=marker,
                    alpha=0.72,
                    edgecolors="white",
                    linewidths=0.3,
                    zorder=3,
                )
            a.set(xlim=lim, ylim=lim, xlabel="Mac Q8  ·  " + measure, ylabel="CPU BF16  ·  " + measure)
            a.spines[["top", "right"]].set_visible(False)
            a.set_axisbelow(True)
            a.grid(color="#eeeeee")
            a.tick_params(labelsize=9)
    ax[0, 0].legend(
        handles=[
            Line2D([], [], marker=m, linestyle="", color="#40464e", label=l)
            for m, l in (("o", "New instances"), ("^", "New structures"))
        ],
        loc="upper left",
        frameon=False,
        fontsize=9,
    )
    fig.savefig(dest, dpi=170)
    plt.close(fig)


def output_csv(path, items):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored", type=Path, default=SCORED)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--dest", type=Path, default=ROOT)
    args = parser.parse_args()
    scores = scored(args.scored)
    panel = json.loads(TARGET.read_text())
    assert panel == selection(scores)
    fs = compare_inputs(panel, scores, args.raw, ROOT / "manifest")
    es = transitions(fs)
    d = args.dest / "derived"
    d.mkdir(parents=True, exist_ok=True)
    output_csv(d / "bf_fields.csv", fs)
    output_csv(d / "bf_effects.csv", es)
    (d / "bf_summary.json").write_text(json.dumps(summarize(fs, es), indent=2, allow_nan=False) + "\n")
    (args.dest / "plots").mkdir(parents=True, exist_ok=True)
    chart(fs, es, args.dest / "plots/bf16.png")
    print("Validated", len(fs), "field distributions and", len(es), "paired transitions")
