"""Adversarial tests for isolating interventions and solutions."""

from copy import deepcopy
import json
import unittest
import os
from types import SimpleNamespace

import adapters
from build import decode, generate
from schemas import graph
from schemas.encoding import Encoder
from common import node


class Order(unittest.TestCase):
    def test_invalid(self):
        def q(key, *parents):
            return node(key, "Value?", range(4), 0, parents)

        for invalid in [
            [q("a", "b"), q("b", "a"), q("topic"), q("result", "b")],
            [q("topic"), q("result", "topic")],
            [q("topic"), q("extra"), q("result")],
            [q("result"), q("topic"), q("result")],
        ]:
            with self.assertRaises(AssertionError):
                graph(invalid)

    def test_diamond(self):
        nodes = [
            node(k, "Value?", range(4), 0, p)
            for k, p in [("u", []), ("v", ["u"]), ("w", ["u"]), ("result", ["v", "w"]), ("topic", [])]
        ]
        _, d, r = graph(nodes)
        self.assertEqual((d["result"], r["u"], r["w"]), (3, 2, 1))
        self.assertNotIn("topic", r)


@unittest.skipUnless(os.getenv("CLEF_ENCODER"), "set CLEF_ENCODER to the pinned encoder directory")
class Projections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enc = Encoder(os.environ["CLEF_ENCODER"])
        cls.row = next(generate("A01", "development", "test-only", cls.enc, "test"))

    def test_only_allowed_inputs(self):
        r = self.row
        self.assertEqual(decode(r["observation"]), r["state"])
        for v in r["schemas"]:
            flat = adapters.neutral(r, v)
            self.assertEqual([f["id"] for f in flat["questions"]], v["wire_ids"])
            self.assertEqual(len(set(v["wire_ids"])), len(v["fields"]))
            dirty = deepcopy(r)
            for k in (
                "keys",
                "state",
                "trace",
                "graph",
                "roles",
                "cluster",
                "provenance",
                "seed",
                "validation",
            ):
                dirty[k] = "SOLUTION_MARKER"
            for info in dirty["fields"].values():
                info["answer"] = "SOLUTION_MARKER"
            for fn in (adapters.neutral, adapters.systemone, adapters.qwen):
                self.assertEqual(fn(dirty, v), fn(r, v))
                self.assertNotIn("SOLUTION_MARKER", json.dumps(fn(dirty, v)))
            for s in ("none", "low", "high", "xhigh"):
                prompt = adapters.qwen(r, v, s)["messages"][0]["content"]
                self.assertEqual(json.loads(prompt.split("\n", 1)[1]), flat)

    def test_cached_encoder_agrees_with_fresh_tokenization(self):
        for v in self.row["schemas"][::-1]:
            body = adapters.systemone(self.row, v)

            def fresh(text, **kw):
                return SimpleNamespace(input_ids=self.enc.tok.encode(text, **kw).ids)

            direct = self.enc.model.encode_record(fresh, body)
            self.assertEqual(direct, self.enc.model.encode_record(self.enc.tokens, body))
            self.assertEqual(self.enc.measure(self.row, v), v["encoded"])

    def test_reject_encoder_truncation(self):
        r = deepcopy(self.row)
        r["observation"] += " word" * 20000
        with self.assertRaises(AssertionError):
            self.enc.measure(r, r["schemas"][0])
