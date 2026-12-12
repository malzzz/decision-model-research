"""Lock the complete generator, validator and design inputs before seed release."""

import argparse
from importlib import import_module
from pathlib import Path
import json
from build import FAMILIES, VERSION, design_hash, digest, write_json


def catalog():
    out = {}
    for f in FAMILIES:
        author = import_module("generators." + f)
        for g, info in sorted(author.info.items()):
            proposal = Path("logs") / info["source"]
            assert proposal.is_file()
            assert info["status"] in ("repaired", "adapted", "redesigned")
            out[g] = dict(
                **info,
                version=VERSION,
                sha256=design_hash(g),
                proposal_sha256=digest(proposal),
                proposal_in_pair=1
                if info["source"] in ("A15.json", "A17.json", "C17.json", "D19.json", "D29.json")
                else 1 + (int(g[1:]) - 1) % 2,
                previous_proposal={
                    "A06": "A05.2 replaced, composition repeated A01",
                    "A08": "A07.2 replaced, again permutation composition",
                    "C08": "C07.2 replaced, essentially the same filter as C07.1",
                    "B03": "B03.1 resubmitted for missing code",
                    "B04": "B03.2 resubmitted for missing code",
                    "D09": "D09.1 resubmitted for missing code",
                    "D10": "D09.2 resubmitted for missing code",
                }.get(g),
                origin="Qwen4-35B-A3B on Intel Mac Pro, guided family brief by Astra",
                implementation="Astra integration of Qwen4 prototype with changes described in review",
                reference="Qwen4 proposal reviewed and implemented with repairs by Astra",
                rendering="Astra rule text and common JSON rendering based on Qwen4 specification",
                questions="Qwen4 targets reviewed and adapted by Astra, shared controls by Astra",
                independent_checks="Astra, separate code in validators/" + f + ".py",
            )
    return out


def sources():
    files = [*Path(".").glob("*.py"), Path("CONTRACT.md"), *Path("logs").glob("*.json")]
    for folder in ("design", "schemas", "adapters", "tests", "generators", "validators"):
        files.extend(p for p in Path(folder).rglob("*") if p.suffix in (".json", ".py", ".sh"))
    return {p.as_posix(): digest(p) for p in sorted(files)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lock", action="store_true")
    a = p.parse_args()
    info = catalog()
    assert set(info) == {f + f"{i:02}" for f in FAMILIES for i in range(1, 11)}
    data = {"manifests/source-lock.json": sources(), "provenance/generators.json": info}
    for name, obj in data.items():
        if a.lock and not Path(name).exists():
            write_json(name, obj)
        else:
            assert obj == json.loads(Path(name).read_text()), name
    print("Checked", len(info), "designs and", len(sources()), "files")
