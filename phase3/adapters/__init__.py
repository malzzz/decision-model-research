"""Strict projection from a research row and an ordered set of field IDs."""

import json


def neutral(row, variant):
    """Portable evaluation interface. No state object, keys, graph or provenance."""
    if isinstance(variant, str):
        variant = next(v for v in row["schemas"] if v["id"] == variant)
    q = row["fields"]
    return {
        "observation": row["observation"],
        "questions": [
            {
                "id": wire,
                "question": q[i]["question"]
                + (variant.get("auxiliary_suffix", "") if wire == "y" else ""),
                "choices": dict(q[i]["choices"]),
            }
            for wire, i in zip(variant["wire_ids"], variant["fields"], strict=True)
        ],
    }


def systemone(row, variant):
    r = neutral(row, variant)
    return {
        "state": r["observation"],
        "questions": {
            f["id"]: {"type": "choice", "instructions": f["question"], "criteria": f["choices"]}
            for f in r["questions"]
        },
    }


def qwen(row, variant, effort="none"):
    if effort not in ("none", "low", "high", "xhigh"):
        raise ValueError(effort)
    prompt = (
        "Read the observation and answer every listed question. Return just one JSON "
        "object mapping each question ID to a single option letter.\n"
        + json.dumps(neutral(row, variant), ensure_ascii=False, separators=(",", ":"))
    )
    return {
        "model": "stock-qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": effort,
        "max_tokens": 512 if effort == "none" else 8192,
    }
