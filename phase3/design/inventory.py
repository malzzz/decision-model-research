"""Summarize the recorded design sessions without executing any proposed code."""

import argparse
import ast
from collections import Counter
import datetime as dt
import hashlib
import json
from pathlib import Path
import re


def extract(f):
    obj = json.loads(f.read_text())
    usage = obj["response"]["usage"]
    t = obj["response"]["timings"]
    choice = obj["response"]["choices"][0]
    text = choice["message"]["content"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert t["cache_n"] == 0 and t["prompt_n"] == usage["prompt_tokens"]
    assert t["predicted_n"] == usage["completion_tokens"]
    assert obj["reasoning_chars"] > 0 and obj["request"]["reasoning_effort"] == "high"
    blocks = []
    for code in re.findall(r"```(?:python|py)\s*\n(.*?)\n```", text, re.S | re.I):
        try:
            parsed = ast.parse(code)
        except SyntaxError as e:
            blocks.append(dict(error=e.msg, line=e.lineno))
        else:
            blocks.append(
                dict(definitions=[n.name for n in parsed.body if isinstance(n, ast.FunctionDef)])
            )
    return dict(
        file=f.name,
        sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
        start=obj["start"],
        device=obj["device"],
        input=t["prompt_n"],
        output=t["predicted_n"],
        seconds=round(obj["elapsed_s"], 4),
        finish=choice["finish_reason"],
        encoding_ms=t["prompt_ms"],
        generation_ms=t["predicted_ms"],
        output_per_second=t["predicted_per_second"],
        python_blocks=blocks,
    )


def costs(runs):
    pp = sum(r["input"] for r in runs)
    tg = sum(r["output"] for r in runs)
    elapsed = sum(r["seconds"] for r in runs)
    return dict(
        sessions=len(runs),
        input_tokens=pp,
        output_tokens=tg,
        cumulative_seconds=round(elapsed, 2),
        per_device_count=Counter(r["device"] for r in runs),
        decode_tokens_per_second=round(1000 * tg / sum(r["generation_ms"] for r in runs), 2),
        terminations=Counter(r["finish"] for r in runs),
    )


def report():
    runs = [extract(f) for f in sorted(Path("logs").glob("*.json"))]
    pilot = [r for r in runs if r["file"].endswith("01.json")]
    d = dict(total=costs(runs), pilot=costs(pilot), sessions=runs)
    releases = Path("provenance/server-counters.json")
    if releases.exists():
        calls = json.loads(releases.read_text())
        assert not any(x["truncated"] for x in calls)
        assert Counter((x["device"], x["processed"]) for x in calls) == Counter(
            (r["device"], r["input"] + r["output"] - 1) for r in runs
        )
        d["server_releases"] = len(calls)
    telemetry = Path("logs/resources.jsonl")
    if telemetry.exists():
        samples = list(map(json.loads, telemetry.read_text().splitlines()))
        assert all(len(s["gpu"]) == len(s["rss"]) == 4 for s in samples)

        def active(s):
            t = dt.datetime.fromisoformat(s["utc"])
            return any(
                0 <= (t - dt.datetime.fromisoformat(r["start"])).total_seconds() <= r["seconds"]
                for r in runs
            )

        active_samples = [s for s in samples if active(s)]
        d["telemetry"] = dict(
            first_utc=samples[0]["utc"],
            last_utc=samples[-1]["utc"],
            samples=len(samples),
            active_samples=len(active_samples),
            peak_rss_bytes=max(sum(s["rss"]) for s in active_samples),
            peak_device_use_bytes=max(sum(g[0] for g in s["gpu"]) for s in active_samples),
            minimum_free_device_bytes=min(g[2] for s in active_samples for g in s["gpu"]),
            max_utilization=max(g[1] for s in active_samples for g in s["gpu"]),
        )
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = report()
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print(data["total"], data["pilot"], data.get("telemetry"))
