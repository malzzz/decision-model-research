"""Run from phase3/ with local forwarded ports. Fresh context per session."""

import argparse, concurrent.futures, datetime, hashlib, json, time, urllib.request
from pathlib import Path

FAMILIES = {
    "A": "Associative/compositional reasoning. Invent contrasting computational graphs over symbols, relations, structures or transformations. Vary required depth independently of irrelevant data.",
    "B": "Stateful temporal reasoning. Invent distinct executable machines over events, interleaving and independent identities. Make sequence order and time semantics precise.",
    "C": "Synthetic blockchain accounting and economic attribution. Explicit integer units, conservation and rounding rules. Include semantic attribution beyond arithmetic, no live data or security problems.",
    "D": "Synthetic blockchain economic semantics from decoded EVM-like call trees, events, state changes or asset flows. Opaque IDs, counterfactual naming invariance, no answer-bearing method/event names. Infer an economic action from evidence. No security problems.",
    "E": "Conditional memory relevance. Multi-record context selection where individually insufficient records together enable inference. Lexical decoys. Define objective evidence sets or dependencies, account for redundant proofs.",
    "F": "Belief revision and temporal validity. Distinct formal epistemic or temporal rules, including insufficient evidence when warranted. Resolve every conflict explicitly, vary temporal or evidential complexity.",
}
BRIEF = """Be the primary research designer. Propose TWO genuinely different procedural experiments for this family, not examples or skins. You choose the algorithms. Keep each compact, creative and implementable. For EACH give its task, generative rules, actual parameterized pure Python (stdlib) generator make(rng,level,noise) and deterministic reference solve(case), renderer (explicit natural-language rules plus compact JSON case), questions, dependency graph, tests and possible ambiguities. Target ~900 final tokens per design. level=1/2/3 controls structural difficulty, noise=0/1/2 controls distractors. Expose all inputs and rules but no solutions in rendered case. Anchor and each prerequisite ask for one of four fixed meanings independent of solution. Use small finite domains where possible. State all rounding, timing, tie rules etc. Ensure labels can vary. Return useful intermediate states and actual parent dependencies (ideally 2+ steps), a complementary question for each genuine prerequisite, a topical unnecessary control, an anchor paraphrase and a one-leaf counterfactual changing the answer. No answer leakage by selecting candidate values from the solved trace. Independent second case and unrelated stamp control supplied externally. Task family follows.\n"""


def ask(device, tag, prompt, seed):
    path = Path("logs", tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    req = dict(
        model="stock-qwen4",
        messages=[dict(role="user", content=prompt)],
        reasoning_effort="high",
        reasoning_budget_tokens=2048,
        max_tokens=7000 if tag.endswith("01") else 8200,
        temperature=0.65,
        top_k=20,
        top_p=0.95,
        min_p=0.0,
        seed=seed,
        cache_prompt=False,
        stream=False,
    )
    url = f"http://127.0.0.1:{19330 + device}/v1/chat/completions"
    print("start", tag, device, flush=True)
    start = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t = time.perf_counter()
    with urllib.request.urlopen(
        urllib.request.Request(
            url, data=json.dumps(req).encode(), headers={"Content-Type": "application/json"}
        ),
        timeout=1200,
    ) as r:
        response = json.load(r)
    elapsed = time.perf_counter() - t
    choice = response["choices"][0]
    # Keep complete authored deliverables. Do not publish private scratch reasoning.
    internal = choice["message"].pop("reasoning_content", "") or ""
    record = dict(
        start=start,
        elapsed_s=elapsed,
        device=device,
        request=req,
        response=response,
        reasoning_chars=len(internal),
        reasoning_sha256=hashlib.sha256(internal.encode()).hexdigest(),
    )
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(
        "end",
        tag,
        round(elapsed, 2),
        response["usage"],
        choice["finish_reason"],
        len(choice["message"]["content"]),
        flush=True,
    )


def run(worker):
    for tag in worker[1]:
        family = tag[0]
        if tag.endswith("01"):
            intent = FAMILIES[family]
        else:
            intent = FAMILIES[family] + "\n" + json.loads(Path("design/rounds.json").read_text())[tag]
            intent += "\nEnsure ALL four anchor classes can occur at each level. Do not ask a definition or invariant as anchor. Give the actual minimal parent calculations. Keep the cases small. Limit final code and prose to around 2000 tokens across both proposals."
        ask(worker[0], tag, BRIEF + intent, 30000 + ord(family) * 100 + int(tag[1:]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+", help="0:A01,E01 1:C01,F01 ..")
    jobs = [(int(j[0]), j[2:].split(",")) for j in p.parse_args().jobs]
    with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(run, jobs))
