"""Compact index for human review of the 60 designs and the proof obligations."""

import json
from pathlib import Path
import sys


def read(path):
    return json.loads(Path(path).read_text())


if __name__ == "__main__":
    catalog = read("provenance/generators.json")
    stats = read("manifests/statistics.json")["by_generator"]
    checks = read("manifests/property.json")
    with Path(sys.argv[1]).open("w") as out:

        def put(t=""):
            print(t, file=out)

        put("# Generator index")
        put()
        put(
            "All designs have 20 primary draws. The final two in each family are structural holdouts. "
            "Depth counts the queried computation nodes along the longest declared path. "
            "The state column gives the range of encoded observation lengths. "
            "Flips count successful one-leaf edits in 270 additional throwaway draws per design. "
            "A muted branch or an unchanged answer can prevent a legal edit. "
            "The full [lineage](provenance/generators.json) and [statistics](manifests/statistics.json) include the corresponding hashes and answer distributions."
        )
        put()
        for family in "ABCDEF":
            put(f"## Family {family}")
            put()
            put(
                f"[Generators and reference solvers](generators/{family}.py) · [Independent validators](validators/{family}.py)"
            )
            put()
            put("| ID | Design | Qwen session | Review | Depth | State tokens | Flips |")
            put("|---|---|---|---|---:|---:|---:|")
            family_info = {g: d for g, d in catalog.items() if g[0] == family}
            for g, d in family_info.items():
                s = stats[g]
                depths = sorted(int(k) for k in s["depths"])
                depth = f"{min(depths)}–{max(depths)}" if len(depths) > 1 else str(depths[0])
                state = s["state_tokens"]
                name = d["source"]
                put(
                    f"| {g} | {d['name']} | [{name[:-5]}](logs/{name}) | {d['status']} | {depth} | {state['min']}–{state['max']} | {checks[g]['flips']} |"
                )
            put()
            for g, d in family_info.items():
                put(f"### {g} · {d['name']}")
                put()
                put(d["review"])
                put()
                put(f"* **Difficulty** — {d['difficulty']}")
                put(f"* **Independent check** — {d['validation']}")
                put()
    target = Path(sys.argv[1])
    target.write_text(target.read_text().rstrip() + "\n")
