"""Tests use only the frozen development pilot plus offline projection manifests."""

import copy, json, math, unittest
from collections import Counter
from pathlib import Path
from selection import corpus, initial, pilot_ids, variants, public, read, digest, packed
from audit_run import manifest, scored
from runner import verify
from design import blocks


class TestQualification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = corpus()
        cls.ids = pilot_ids(cls.data)
        cls.pilot = list(read("manifest/pilot.jsonl.gz"))

    def test_coverage(self):
        c = Counter((self.data[i]["family"], self.data[i]["level"]) for i in self.ids)
        self.assertEqual(len(c), 18)
        self.assertEqual(set(c.values()), {2})
        self.assertEqual(len({self.data[i]["generator"] for i in self.ids}), 36)
        self.assertTrue(all(self.data[i]["split"] == "development" for i in self.ids))
        self.assertEqual(max(q["tokens"] for q in self.pilot), 3012)
        self.assertEqual(max(q["fields"] for q in self.pilot), 23)
        dup = [q for q in self.pilot if "alias_of" in q]
        self.assertTrue(dup)

    def test_body_mapping(self):
        for e in self.pilot:
            row = self.data[e["id"]]
            v, b = public(row, e["variant"])
            self.assertEqual(digest(packed(b)), e["body"])
            self.assertEqual(b["state"] == row["observation"], e["variant"] not in {"rules", "empty"})
            if e["variant"] in ("rules", "empty"):
                self.assertNotIn(" = {", b["state"])
            self.assertEqual(list(b["questions"]), v["wire_ids"])
            self.assertEqual(set(b), {"state", "questions"})
            for wire, key in zip(v["wire_ids"], v["fields"], strict=True):
                letter = row["keys"][key]
                f = row["roles"][key]
                if f["case"] is not None:
                    node = next(n for n in row["trace"][f["case"]] if n["key"] == f["node"])
                    self.assertEqual(b["questions"][wire]["criteria"][letter], node["answer"])
            changed = copy.deepcopy(row)
            for k in ("trace", "roles", "graph", "state", "provenance"):
                changed[k] = "__MASK__"
            changed["keys"] = {k: "B" for k in row["keys"]}
            self.assertEqual(public(changed, e["variant"])[1], b)

    def test_trace_mutations(self):
        raw = Path("raw/pilot/part00/rows.jsonl")
        with raw.open() as f:
            z = next(
                x
                for x in map(json.loads, f)
                if x["phase"] == "test" and len(x["response"]["answers"]) > 1
            )
        e = next(q for q in self.pilot if q["body"] == z["body"])
        r = self.data[e["id"]]
        job = dict(e, record=public(r, e["variant"])[1])
        verify(job, z["response"], 200)
        for alter in [
            lambda a: a["trace"].update(head_tokens=5),
            lambda a: a["trace"].update(head_calls=2),
            lambda a: a["trace"].update(spans=[]),
            lambda a: a["trace"].update(state_hash=""),
            lambda a: a["answers"]["x"]["probabilities"].update(A=math.nan),
            lambda a: a["answers"]["x"]["probabilities"].update(B=-1),
        ]:
            invalid = copy.deepcopy(z["response"])
            alter(invalid)
            with self.assertRaises(AssertionError):
                verify(job, invalid, 200)
        s = scored(r, e, z["response"]["answers"], False)
        self.assertEqual(s["p"], [z["response"]["answers"]["x"]["probabilities"][k] for k in "ABCD"])

    def test_allocation(self):
        plan = blocks(self.data, initial(self.data))
        seen = set()
        for name, entries in plan.items():
            if name in ("four", "pairs"):
                continue
            spec, declared = manifest(name)
            self.assertEqual(entries, [(x["id"], x["variant"]) for x in declared])
            for (i, v), e in zip(entries, declared, strict=True):
                r = self.data[i]
                if name in ("pilot", "dev"):
                    self.assertEqual(r["split"], "development")
                if name == "core":
                    self.assertNotEqual(r["split"], "development")
                self.assertEqual(e["body"] in seen, "alias_of" in e)
                seen.add(e["body"])
                if v not in ("rules", "empty"):
                    a = variants(r)[v]
                    self.assertEqual(a["encoded"]["sha256"], e["input_sha"])
                    self.assertLessEqual(e["tokens"], 4096)
                    self.assertLessEqual(e["fields"] * 4, 192)
                    self.assertNotIn(a["condition"], r["inapplicable"])
        self.assertEqual(len(plan["core"]), 3600)
        self.assertEqual(len({x[0] for x in plan["graph"]}), 384)
        for r in self.data.values():
            if r["kind"] == "primary":
                d = variants(r)
                for p in ("first", "last"):
                    a, b = (d[k + ".common." + p]["encoded"] for k in ["S1", "S5"])
                    self.assertEqual((a["total"], a["anchor"]), (b["total"], b["anchor"]))


if __name__ == "__main__":
    unittest.main()
