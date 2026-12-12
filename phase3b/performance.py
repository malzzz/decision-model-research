"""Timing, projected cost and operational accounting from Mac driver outputs."""

import argparse, math, json, csv
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from selection import save, read
from statistics import mean, median

ROOT = Path("derived")


def csvout(name, rows):
    with (ROOT / (name + ".csv")).open("w") as f:
        c = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
        )
        c.writeheader()
        c.writerows(rows)


def perc(x, p):
    return sorted(x)[math.ceil(len(x) * p) - 1]


def perf(group):
    ms = [r["ms"] for r in group]
    return dict(
        n=len(group),
        ms_mean=mean(ms),
        ms_p50=median(ms),
        ms_p95=perc(ms, 0.95),
        ms_p99=perc(ms, 0.99),
        mean_tokens=mean(r["tokens"] for r in group),
        mean_fields=mean(r["fields"] for r in group),
        mean_decode_ms=mean(r["decode_ms"] for r in group),
        mean_encode_ms=mean(r["encode_ms"] for r in group),
    )


def host(samples):
    def mib(k):
        return max(sum(x[k]) for x in samples) / 2**30

    out = dict(
        samples=len(samples),
        rss_peak_GiB=mib("rss"),
        gpu_peak_GiB=max(sum(g[0] for g in x["gpu"]) for x in samples) / 2**30,
        swaps=" | ".join(sorted(set(s["swap"] for s in samples))),
    )
    for j in range(4):
        gpu = [s["gpu"][j] for s in samples]
        out.update(
            {
                f"g{j}_peak_GiB": max(s[0] for s in gpu) / 2**30,
                f"g{j}_min_free_GiB": min(s[2] for s in gpu) / 2**30,
                f"g{j}_mean_util": mean(s[1] for s in gpu),
                f"g{j}_max_util": max(s[1] for s in gpu),
            }
        )
    return out


def block(name, reps, durations):
    parts = sorted((Path("raw") / name).glob("part*"))
    rows = []
    samples = []
    wall = active = 0
    counts = Counter()
    start = None
    for part in parts:
        m = json.loads((part / "meta.json").read_text())
        if start is None:
            start = m["start"]
        wall += m["seconds"]
        durations.append((m["start"], m["end"], name))
        chunk = list(map(json.loads, (part / "rows.jsonl").open()))
        for z in chunk:
            phase = z["phase"]
            counts[phase] += 1
            if z["status"] != 200:
                counts["negative" if name in ("four", "pairs") else "failures"] += 1
                continue
            if not z["valid"]:
                counts["failures"] += 1
                continue
            if phase != "test":
                continue
            tr = z["response"]["trace"]
            rows.append(
                dict(
                    block=name,
                    part=m["attempt"],
                    server=z["server"],
                    index=z["index"],
                    ms=z["ms"],
                    tokens=tr["total_tokens"],
                    fields=tr["questions"],
                    encode_ms=tr["encode_us"] / 1000,
                    decode_ms=tr["decode_us"] / 1000,
                    body=z["body"],
                )
            )
        if m.get("zero") and chunk:
            end = max(r["end"] for r in chunk)
            active += end - m["zero"]
        samples.extend(s for s in map(json.loads, (part / "samples.jsonl").open()) if "error" not in s)
    ndev = len(m["devices"])
    for j in range(ndev):
        jr = [r for r in rows if r["server"] == j]
        reps.append(
            dict(
                block=name,
                replica=j,
                gpus=m["devices"][j],
                busy_share=sum(r["ms"] for r in jr) / 1e3 / active,
                records_s=len(jr) / active,
                **perf(jr),
            )
        )
    decisions = sum(r["fields"] for r in rows)
    tokens = sum(r["tokens"] for r in rows)
    head = dict(
        block=name,
        start=start,
        end=m["end"],
        wall_s=wall,
        service_s=active,
        gpu_hours=wall * 4 / 3600,
        attempts=len(parts),
        failed_requests=counts["failures"],
        negative=counts["negative"],
        warm=counts["warm"],
        sentinels=counts["sentinel"],
        records_s=len(rows) / active,
        decisions=decisions,
        decisions_s=decisions / active,
        input_tokens=tokens,
        tokens_s=tokens / active,
        **perf(rows),
        **host(samples),
    )
    return rows, head


def model(pilot):
    # Three coefficients describe measured, closed-loop latency, not model FLOPs.
    x = [[1, r["tokens"], r["fields"] - 1] for r in pilot]
    y = np.array([r["ms"] for r in pilot])
    b = np.linalg.lstsq(x, y, rcond=None)[0]
    f = dict(
        intercept_ms=b[0],
        ms_per_token=b[1],
        ms_per_extra_field=b[2],
        n=len(pilot),
        rmse_ms=float(np.sqrt(np.mean((y - np.dot(x, b)) ** 2))),
    )
    for m in sorted(Path("manifest").glob("*.jsonl.gz")):
        name = m.name.split(".")[0]
        if name in ("four", "pairs"):
            continue
        jobs = [e for e in read(m) if "alias_of" not in e]
        fit = sum(np.dot(b, [1, e["tokens"], e["fields"] - 1]) for e in jobs)
        f[name] = dict(jobs=len(jobs), estimated_pair_seconds=fit / 2000)
    return f


def plot(timing, aggregate):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4), layout="constrained")
    a, b, c = ax
    for r in timing:
        if r["group"] == "length":
            a.plot([r["mean_tokens"]] * 2, [r["ms_p50"] / 1000, r["ms_p95"] / 1000], color="#9aacc2")
    for k, s, col in [("ms_p50", "Median", "#196861"), ("ms_p95", "95th percentile", "#b9502a")]:
        for g, panel, key in [("length", a, "mean_tokens"), ("fields", b, "mean_fields")]:
            points = sorted((r[key], r[k] / 1000) for r in timing if r["group"] == g)
            panel.plot(*zip(*points), ".-", label=s, color=col)
    a.set(xlabel="Mean encoded tokens in bin", ylabel="HTTP latency (s)", title="By total length")
    b.set(xlabel="Questions", title="By field count")
    a.legend(frameon=False)
    blocks = [x for x in aggregate if x["block"] not in ("four", "pairs")]
    c.barh([r["block"] for r in blocks], [r["decisions_s"] for r in blocks], color="#196861")
    c.set(title="Two independent pairs", xlabel="Decisions per second")
    for panel in ax:
        panel.spines[["top", "right"]].set_visible(False)
        panel.grid(axis="y" if panel != c else "x", alpha=0.2)
    fig.savefig("plots/performance.png", dpi=170)
    plt.close(fig)


def run(stage):
    names = ["four", "pairs", "pilot", "dev", "core", "native", "graph", "twins", "naming"]
    names = names[: {"pilot": 3, "development": 4, "final": 9}[stage]]
    metrics = []
    streams = []
    reps = []
    durations = []
    for n in names:
        rows, header = block(n, reps, durations)
        metrics.append(header)
        if n == "pilot":
            prediction = model(rows)
            save(ROOT / "forecast.json", prediction)
        if n not in ("four", "pairs"):
            streams.extend(rows)
    for (_, end, _), (start, _, _) in zip(durations, durations[1:]):
        assert end <= start
    csvout("throughput", metrics)
    csvout("replicas", reps)
    times = []
    for group, func in [
        ("length", lambda r: 256 * (r["tokens"] // 256)),
        ("fields", lambda r: r["fields"]),
    ]:
        bins = defaultdict(list)
        for r in streams:
            bins[func(r)].append(r)
        for k, nodes in sorted(bins.items()):
            times.append(dict(group=group, lower=k, **perf(nodes)))
    csvout("latency", times)
    primary = metrics[2:]
    service = sum(r["service_s"] for r in primary)
    info = dict(
        service_s=service,
        wall_s=sum(r["wall_s"] for r in metrics),
        allocated_gpu_h=sum(r["gpu_hours"] for r in metrics),
        service_gpu_h=4 * service / 3600,
        n=sum(r["n"] for r in primary),
        decisions=sum(r["decisions"] for r in primary),
        input_tokens=sum(r["input_tokens"] for r in primary),
        latency=perf(streams),
    )
    info.update(
        records_s=info["n"] / service,
        decisions_s=info["decisions"] / service,
        tokens_s=info["input_tokens"] / service,
    )
    print(info)
    save(ROOT / "operating.json", info)
    if stage == "final":
        plot(times, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "development", "final"])
    run(parser.parse_args().stage)
