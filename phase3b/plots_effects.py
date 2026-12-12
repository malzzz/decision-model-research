#!/usr/bin/env python3
"""B1/B2 figures from the paired effect tables. No model inputs or model calls."""

from pathlib import Path
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.lines import Line2D
import numpy as np

from effects import ROOT, MARGIN, PRIMARY, SPLITS, POOL, SOLO, S1, S5

INK, MUTED, GRID = "#163346", "#526677", "#dce4ea"
TEAL, ORANGE, BLUE, PURPLE = "#02756a", "#b95023", "#2764ac", "#724293"
SET = dict(zip(SPLITS, ["Development", "New instances", "New structures"])) | {POOL: "Confirmatory"}
COLOR = dict(zip(SPLITS, [MUTED, TEAL, ORANGE])) | {POOL: BLUE}
SHAPE = dict(zip(SPLITS, ["s", "o", "D"])) | {POOL: "P"}
FAMILIES = dict(
    zip(
        "ABCDEF",
        [
            "Composition",
            "Temporal state",
            "Accounting",
            "Execution semantics",
            "Conditional memory",
            "Belief revision",
        ],
    )
)
CONDITION = {SOLO: "Solo", S1: "Prerequisite", S5: "Independent"}
CURVE = {SOLO: MUTED, S1: TEAL, S5: ORANGE}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRID,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def fetch(root, name):
    with (root / f"effects_{name}.csv").open() as f:
        return list(csv.DictReader(f))


def grouped(rows, **query):
    return [r for r in rows if all(r[k] == v for k, v in query.items())]


def handle(color, label, marker="o"):
    return Line2D([], [], marker=marker, color=color, linestyle="none", label=label, markersize=6)


def header(fig, title, subtitle):
    fig.text(0.035, 0.958, title, ha="left", va="top", fontsize=17, weight="bold")
    fig.text(0.035, 0.898, subtitle, ha="left", va="top", color=MUTED, fontsize=10)


def save(fig, root, name):
    fig.savefig(root / (name + ".png"), dpi=165, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def effect_axis(ax, equivalence=False):
    if equivalence:
        ax.axvspan(-MARGIN, MARGIN, color="#edf2f5", zorder=0)
    ax.grid(axis="x", color=GRID, linewidth=0.65)
    ax.axvline(0, color=MUTED, alpha=0.65, linewidth=1)
    ax.xaxis.set_major_locator(MaxNLocator(5))


def interval(ax, row, y, color, marker="o", cols=("nll_hier_lo", "nll_hier_hi")):
    mean, lo, hi = map(float, (row["delta_nll"], row[cols[0]], row[cols[1]]))
    ax.plot([lo, hi], [y, y], color=color, lw=1.8)
    ax.plot(mean, y, marker=marker, color=color, ms=6, mec="white", mew=0.5)


def paired(tables, root, samples, focus):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 5.6))
    fig.subplots_adjust(left=0.16, right=0.975, bottom=0.20, top=0.76, wspace=0.30)
    header(
        fig,
        "Does a prerequisite improve the anchor?",
        "Positive values favor the first named condition. Each observation contributes the average of its two order-specific loss differences.",
    )
    count = len(samples)
    spacing = 0.65 / count
    for j, group in enumerate(samples):
        for i, (key, label) in enumerate(
            [
                (PRIMARY, "Prerequisite vs\nindependent"),
                ("S1c-S0", "Prerequisite vs solo"),
                ("S5c-S0", "Independent vs solo"),
            ]
        ):
            row = tables[group, key, "average"]
            interval(a, row, i + (j - (count - 1) / 2) * spacing, COLOR[group], SHAPE[group])
        x = np.sort([float(r["delta_nll"]) for r in grouped(focus, sample=group)])
        b.step(x, np.arange(1, len(x) + 1) / len(x), where="post", lw=2, color=COLOR[group])
    effect_axis(a, True)
    a.set_yticks(
        range(3), ["Prerequisite vs\nindependent", "Prerequisite vs solo", "Independent vs solo"]
    )
    a.set_ylim(2.47, -0.47)
    a.set_title("Mean gain and pointwise 95% design interval", loc="left", pad=10)
    a.set_xlabel("ΔNLL (nats)   •   shaded band ±0.02")
    b.set_title("Prerequisite vs independent, empirical CDF", loc="left", pad=10)
    b.set_xscale("symlog", linthresh=0.02, linscale=0.7)
    left, right = b.get_xlim()
    ticks = [t for t in (-10, -1, -0.1, -0.02, 0, 0.02, 0.1, 1, 10) if left < t < right]
    b.set_xticks(ticks, [f"{t:g}" for t in ticks])
    b.tick_params(axis="x", labelsize=8)
    b.axvline(0, color=MUTED, ls="--", lw=1)
    b.axhline(0.5, color=GRID, lw=0.8)
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.set_ylim(-0.015, 1.015)
    b.grid(axis="x", color=GRID, lw=0.7)
    b.set_xlabel("Individual ΔNLL (nats)   •   linear inside ±0.02, log outside")
    b.set_ylabel("Fraction at or below each gain")
    fig.legend(
        handles=[
            handle(COLOR[g], f"{SET[g]}   n = {tables[g, PRIMARY, 'average']['n']}", SHAPE[g])
            for g in samples
        ],
        ncol=len(samples),
        loc="lower center",
        bbox_to_anchor=(0.52, 0.003),
    )
    save(fig, root, "paired_effects")


def designs(groups, root, samples):
    subs = [g for g in samples if g != POOL]
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 8.5), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.98, wspace=0.22, top=0.805, bottom=0.11, hspace=0.25)
    header(
        fig,
        "Effects by task family and generator",
        "Mean ΔNLL in nats for common-length prerequisite vs independent. Positive values favor the prerequisite. Small cells are descriptive.",
    )
    rows = grouped(groups, contrast=PRIMARY)
    for (letter, title), a in zip(FAMILIES.items(), axes.ravel(), strict=True):
        effect_axis(a)
        a.set_title(f"{letter}   {title}", loc="left")
        a.set_yticks(range(11), ["Family"] + [letter + f"{k:02}" for k in range(1, 11)])
        a.axhspan(-0.40, 0.40, color="#edf3f7")
        a.set_ylim(10.58, -0.50)
        a.set_yticks(np.arange(0.5, 10, 1), minor=True)
        a.tick_params(axis="y", which="minor", length=0)
        a.grid(axis="y", which="minor", color=GRID, lw=0.45)
        for i, sub in enumerate(subs):
            for r in grouped(rows, sample=sub):
                level = r["level"]
                if r["factor"] not in ("family", "generator") or not level.startswith(letter):
                    continue
                target = 0 if level == letter else int(level[1:])
                offset = (i - (len(subs) - 1) / 2) * 0.20
                a.plot(
                    float(r["delta_nll"]),
                    target + offset,
                    marker=SHAPE[sub],
                    ms=5.3,
                    color=COLOR[sub],
                    mec="white",
                    mew=0.55,
                )
    for a in axes[-1]:
        a.set_xlabel("ΔNLL (nats)")
    fig.legend(handles=[handle(COLOR[g], SET[g], SHAPE[g]) for g in subs], ncol=3, loc="lower center")
    save(fig, root, "generators")


def positions(tables, root, main):
    pairs = [
        (PRIMARY, "S1 vs S5", "common"),
        ("S1-S5", "S1 vs S5", "native"),
        ("S1c-S0", "S1 vs solo", "common"),
        ("S1-S0", "S1 vs solo", "native"),
        ("S5c-S0", "S5 vs solo", "common"),
        ("S5-S0", "S5 vs solo", "native"),
        ("S1-stamp", "S1 vs stamp", "native"),
        ("S5-stamp", "S5 vs stamp", "native"),
    ]
    pairs = [t for t in pairs if (main[-1], t[0], "average") in tables]
    fig, axes = plt.subplots(
        1, len(main), figsize=(max(9, 4.25 * len(main)), 5.8), sharex=True, sharey=True, squeeze=False
    )
    fig.subplots_adjust(left=0.185, right=0.98, bottom=0.20, top=0.765, wspace=0.12)
    header(
        fig,
        "Position and auxiliary wording",
        "Positive values favor the first named condition. S1 asks a direct prerequisite and S5 the independent case. Intervals are pointwise.",
    )
    for g, a in zip(main, axes.ravel(), strict=True):
        a.set_title(SET[g], loc="left", pad=9)
        effect_axis(a)
        for i, (key, _, _) in enumerate(pairs):
            if i % 2 == 0:
                a.axhspan(i - 0.47, i + 0.47, color="#f5f8fa", zorder=-2)
            for pos, off, col, m in [("first", -0.15, TEAL, "o"), ("last", 0.15, ORANGE, "D")]:
                if (g, key, pos) not in tables:
                    continue
                interval(a, tables[g, key, pos], i + off, col, m)
        a.set_yticks(range(len(pairs)), [f"{l}  ·  {t}" for _, l, t in pairs])
        a.set_ylim(len(pairs) - 0.45, -0.55)
        a.set_xlabel("ΔNLL (nats)")
    fig.legend(
        handles=[handle(TEAL, "Anchor first"), handle(ORANGE, "Anchor last", "D")],
        ncol=2,
        loc="lower center",
        title="95% hierarchical intervals",
    )
    save(fig, root, "positions")


def transitions(tables, root, main):
    rows = [
        (g, pos, tables[g, k, pos])
        for g in main
        for k in [PRIMARY, "S1c-S0"]
        for pos in ("first", "last")
    ]
    fig, a = plt.subplots(figsize=(11.7, 6.0))
    fig.subplots_adjust(left=0.32, right=0.87, bottom=0.19, top=0.80)
    header(
        fig,
        "Which decisions changed?",
        "Each row counts one order per observation. Blue marks movement from one wrong choice to another. Unchanged choices are omitted.",
    )
    labels = []
    series = [
        ("regressions", "Right → wrong", ORANGE),
        ("wrong_switch", "Wrong → wrong", BLUE),
        ("corrections", "Wrong → right", TEAL),
    ]
    for j, (k, label, color) in enumerate(series):
        base = np.zeros(len(rows))
        if j:
            base = np.array([sum(int(r[p]) for p, _, _ in series[:j]) / int(r["n"]) for _, _, r in rows])
        x = [int(r[k]) / int(r["n"]) for _, _, r in rows]
        a.barh(range(len(x)), x, left=base, height=0.59, color=color, label=label)
    for i, (g, pos, r) in enumerate(rows):
        labels.append(f"{SET[g]}   ·   {'S5' if r['contrast'] == PRIMARY else 'solo'} → S1   ·   {pos}")
        a.text(
            1.02,
            i,
            f"{int(r['flips'])} / {int(r['n'])}",
            va="center",
            transform=a.get_yaxis_transform(),
            color=INK,
        )
        if i % 4 == 3:
            a.axhline(i + 0.5, color=GRID, lw=0.8)
    a.set_yticks(range(len(rows)), labels)
    a.set_ylim(len(rows) - 0.4, -0.6)
    a.set_xlim(left=0, right=max(0.03, a.get_xlim()[1]))
    a.xaxis.set_major_formatter(PercentFormatter(1))
    a.grid(axis="x", color=GRID, lw=0.6)
    a.set_xlabel("Fraction of all observations changing choice")
    fig.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.56, 0.005))
    save(fig, root, "transitions")


def difficulty(groups, root, main):
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.9))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.12, top=0.805, hspace=0.40, wspace=0.52)
    header(
        fig,
        "When does the paired effect differ?",
        "Prerequisite vs independent, both orders averaged. Unadjusted means by corpus annotation. Definitions of difficulty and depth vary by design.",
    )
    rows = [r for r in groups if r["contrast"] == PRIMARY and r["sample"] in main]
    specs = [
        ("depth", "Graph depth"),
        ("level", "Difficulty level"),
        ("noise", "Distractor level"),
        ("state_tokens", "State tokens"),
        ("n_direct", "Direct parents"),
        ("n_intermediate", "Intermediates"),
        ("branching", "Branching graph"),
        ("far_distance", "Distant step, edges"),
    ]
    for a, (factor, title) in zip(axes.ravel(), specs, strict=True):
        ss = [x for x in rows if x["factor"] == factor and x["level"] != "inapplicable"]
        if not ss:
            a.axis("off")
            continue
        levels = {r["level"] for r in ss}
        if factor == "state_tokens":
            levels = [l for l in ["<300", "300–449", "450–599", "600+"] if l in levels]
        else:
            levels = sorted(levels, key=lambda s: int(s) if s.isdigit() else s)
        effect_axis(a)
        a.xaxis.set_major_locator(MaxNLocator(3))
        a.set_title(title, loc="left")
        labels = []
        for i, l in enumerate(levels):
            counts = 0
            for j, g in enumerate(main):
                for row in grouped(ss, level=l, sample=g):
                    a.plot(
                        float(row["delta_nll"]),
                        i + 0.22 * (j - (len(main) - 1) / 2),
                        marker=SHAPE[g],
                        ms=5,
                        color=COLOR[g],
                        mec="white",
                        mew=0.6,
                    )
                    if g == main[-1]:
                        counts = int(row["n"])
            labels.append(f"{l}  ({counts})")
        fs = 8 if len(levels) < 13 else 6
        a.set_yticks(range(len(levels)), labels, fontsize=fs)
        a.set_ylim(len(levels) - 0.42, -0.58)
        a.tick_params(axis="x", labelsize=8)
    fig.legend(
        handles=[handle(COLOR[g], SET[g], SHAPE[g]) for g in main],
        ncol=3,
        loc="lower center",
        title=f"ΔNLL (nats)   •   counts for {SET[main[-1]].lower()} shown in parentheses",
    )
    save(fig, root, "difficulty")


def dependency(tables, groups, root, main):
    pairs = [
        ("S1c-S4c", "Prerequisite vs sibling"),
        ("S1c-S2c", "Immediate vs distant"),
        ("S2c-S5c", "Distant vs independent"),
        ("S3-S0", "All steps vs solo"),
        ("S3-stamp", "All steps vs stamps"),
        ("S6-S7", "Forward vs reverse"),
        ("S8c-S0", "Paraphrase vs solo"),
    ]
    sample = main[-1]
    pairs = [(k, l) for k, l in pairs if (sample, k, "average") in tables]
    if not pairs:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.9), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(left=0.225, right=0.98, bottom=0.20, top=0.76, wspace=0.25)
    header(
        fig,
        "Computational dependency and ordering",
        "Order-averaged gain for the first named condition. Single auxiliaries use common lengths. Only eligible observations enter each comparison.",
    )
    effect_axis(a)
    a.set_title("Dependency contrasts", loc="left")
    labels = []
    for j, (k, l) in enumerate(pairs):
        labels.append(f"{l}   ({tables[sample, k, 'average']['n']})")
        for i, g in enumerate(main):
            if (g, k, "average") in tables:
                interval(
                    a, tables[g, k, "average"], j + (i - (len(main) - 1) / 2) * 0.21, COLOR[g], SHAPE[g]
                )
    a.set_yticks(range(len(pairs)), labels, fontsize=9)
    a.set_ylim(len(labels) - 0.43, -0.57)
    a.set_xlabel("ΔNLL (nats)   •   pointwise 95% design intervals")
    a.legend(
        handles=[handle(COLOR[g], SET[g], SHAPE[g]) for g in main],
        loc="upper center",
        bbox_to_anchor=(0.48, -0.17),
        fontsize=8,
        ncol=3,
    )
    ss = [
        x
        for x in groups
        if x["sample"] == sample
        and x["factor"] == "b2_far_distance"
        and x["level"] != "inapplicable"
        and x["contrast"] in (PRIMARY, "S2c-S5c")
    ]
    levels = sorted({r["level"] for r in ss if r["contrast"] == "S2c-S5c"}, key=int)
    b.set_title(f"{SET[sample]} gain vs independent", loc="left")
    effect_axis(b)
    labels = []
    for j, l in enumerate(levels):
        pair = grouped(ss, level=l)
        if len(pair) != 2 or pair[0]["n"] != pair[1]["n"]:
            raise ValueError("Immediate and distant strata must use the same eligible observations")
        labels.append(f"{l}  ({pair[0]['n']})")
        b.plot([float(x["delta_nll"]) for x in pair], [j, j], color=GRID, lw=2)
        for r in pair:
            m, color = ("o", TEAL) if r["contrast"] == PRIMARY else ("D", PURPLE)
            b.plot(float(r["delta_nll"]), j, marker=m, color=color, ms=6)
    b.set_yticks(range(len(levels)), labels)
    b.set_ylim(len(levels) - 0.47, -0.53)
    b.set_ylabel("Distant step, edges (n)")
    b.set_xlabel("Mean ΔNLL (nats)")
    b.legend(
        handles=[handle(TEAL, "Immediate"), handle(PURPLE, "Distant", "D")],
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.15),
        fontsize=9,
    )
    save(fig, root, "dependency")


def probability(cal, risk, root, samples):
    # Separate by split to keep overlap and uncertainty explicit.
    fig, axes = plt.subplots(2, len(samples), figsize=(max(8, 4.1 * len(samples)), 7.5), squeeze=False)
    fig.subplots_adjust(left=0.083, right=0.968, bottom=0.13, top=0.79, hspace=0.33, wspace=0.17)
    header(
        fig,
        "Calibration and selective risk",
        "Solo contributes one prediction per observation. The two ordered predictions per joint condition have equal weight. Confidence is the maximum probability.",
    )
    for j, g in enumerate(samples):
        a, b = axes[:, j]
        a.set_title(SET[g], loc="left")
        a.plot([0, 1], [0, 1], ls="--", lw=1, color=MUTED)
        for c, l in CONDITION.items():
            tab = [r for r in grouped(cal, sample=g, position="average", condition=c) if int(r["n"])]
            x = [float(r["confidence"]) for r in tab]
            y = [float(r["accuracy"]) for r in tab]
            a.plot(x, y, color=CURVE[c], lw=1.5)
            a.scatter(
                x,
                y,
                s=[10 + 100 * int(r["n"]) / sum(int(t["n"]) for t in tab) for r in tab],
                facecolor=CURVE[c],
                edgecolor="white",
                lw=0.6,
                zorder=4,
            )
            points = grouped(risk, sample=g, position="average", condition=c)
            b.step(
                [0] + [float(r["coverage"]) for r in points],
                [float(points[0]["risk"])] + [float(r["risk"]) for r in points],
                where="pre",
                lw=1.55,
                color=CURVE[c],
            )
        a.set_xlabel("Mean confidence in bin")
        b.set_xlabel("Fraction retained")
        for ax in (a, b):
            ax.set_xlim(0, 1)
            ax.set_ylim(-0.02, 1.02)
            ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.grid(color=GRID, lw=0.7)
        if j == 0:
            a.set_ylabel("Observed accuracy")
            b.set_ylabel("Error among retained predictions")
    fig.legend(
        handles=[handle(CURVE[c], l) for c, l in CONDITION.items()],
        ncol=3,
        loc="lower center",
        title="Marker size follows bin mass. Confidence ties enter together.",
    )
    save(fig, root, "calibration_risk")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "derived", help="Directory of effects CSV tables"
    )
    parser.add_argument("--plots", type=Path, default=ROOT / "plots")
    args = parser.parse_args()
    args.plots.mkdir(exist_ok=True, parents=True)
    contrasts = fetch(args.out, "contrasts")
    samples = [g for g in (*SPLITS, POOL) if any(x["sample"] == g for x in contrasts)]
    main_groups = [g for g in samples if g != "development"] or samples
    tables = {(r["sample"], r["contrast"], r["position"]): r for r in contrasts}
    sub = fetch(args.out, "subgroups")
    paired(tables, args.plots, samples, grouped(fetch(args.out, "paired"), contrast=PRIMARY))
    designs(sub, args.plots, samples)
    positions(tables, args.plots, main_groups)
    transitions(tables, args.plots, main_groups)
    difficulty(sub, args.plots, main_groups)
    dependency(tables, sub, args.plots, main_groups)
    probability(
        fetch(args.out, "calibration"),
        fetch(args.out, "risk"),
        args.plots,
        [g for g in samples if g != POOL],
    )


if __name__ == "__main__":
    main()
