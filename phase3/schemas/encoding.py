"""Offline Phase II encoder with explicit no-truncation and absolute span checks."""

import hashlib
from functools import lru_cache
from itertools import product
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

from adapters import systemone


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Encoder:
    def __init__(self, path):
        from tokenizers import Tokenizer

        path = Path(path).resolve()
        vocab = path / "tokenizer-compat/tokenizer.json"
        assert digest(vocab) == "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
        assert (
            digest(path / "joint_schema_model.py")
            == "3f701277df6448ab0dcbd927488e1b87edaf3275ca2353d2a5938a8b9540145e"
        )
        sys.path.insert(0, str(path))
        import joint_schema_model as model

        self.model = model
        self.tok = Tokenizer.from_file(str(vocab))
        self.prefix = self.tokens(
            "<|im_start|>system\n" + model.SYSTEM_PROMPT + "<|im_end|>\n<|im_start|>user\nSTATE:\n"
        ).input_ids
        self.suffix = self.tokens(
            "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:"
        ).input_ids

    @lru_cache(8192)
    def _cache(self, text, add_special_tokens):
        return tuple(self.tok.encode(text, add_special_tokens=add_special_tokens).ids)

    def tokens(self, text, add_special_tokens=False):
        # The pinned encoder extends its initial schema token list in place.
        return SimpleNamespace(input_ids=list(self._cache(text, add_special_tokens)))

    def length(self, text):
        return len(self.tokens(text).input_ids)

    def variable_cost(self, field):
        return self.length(field["question"]) + sum(
            self.length(self.model.render({"option_id": k, "description": v}))
            for k, v in field["choices"].items()
        )

    @lru_cache(64)
    def phrases(self, slot):
        # Each control refers to just one independent printed symbol. Include
        # short forms for terse arithmetic fields and full sentences for long fields.
        forms = [f"Stamp {slot}?", f"Which stamp is {slot}?", f"What is stamp {slot}?"]
        for intro, verb, noun, tail in product(
            (
                "",
                "In the archive, ",
                "On this record, ",
                "In the printed archive entry, ",
                "According to the separate archive information included with these cases, ",
            ),
            ("which symbol is on", "what symbol appears on", "which symbol does the record show for"),
            (f"stamp {slot}", f"archive stamp {slot}", f"the archive stamp marked {slot}"),
            (
                "",
                " for this record",
                " in the list of stamps",
                " in the list of symbols shown below the cases",
            ),
        ):
            q = intro + verb + " " + noun + tail + "?"
            forms.append(q[0].upper() + q[1:])
        more = (
            " Use only the stamp list.",
            " Select the symbol exactly as printed in the list.",
            " Refer only to the symbols in the archive line that accompanies the two independent cases.",
            " This question refers only to the separate archive entry. Select the symbol printed beside the indicated number in that entry.",
        )
        table = {}
        for form in forms:
            table.setdefault(self.length(form), form)
        for addition in more:
            for form in list(table.values()):
                if form.endswith("?"):
                    table.setdefault(self.length(form + addition), form + addition)
        return table

    def stamp(self, slot, target, choices):
        field = dict(question="", choices=choices)
        budget = self.variable_cost(target) - self.variable_cost(field)
        forms = self.phrases(slot)
        field["question"] = forms[min(forms, key=lambda k: abs(budget - k))]
        return field

    def measure(self, row, variant):
        body = systemone(row, variant)
        enc = self.model.encode_record(self.tokens, body, max_length=16384)
        ids = enc.input_ids
        state = self.tokens(body["state"]).input_ids
        start = self.prefix + state
        assert (
            len(ids) <= 16384
            and tuple(start) == ids[: len(start)]
            and tuple(self.suffix) == ids[-len(self.suffix) :]
        )
        assert [q.question_id for q in enc.questions] == list(body["questions"])
        for q in enc.questions:
            field = body["questions"][q.question_id]
            assert tuple(self.tokens(field["instructions"]).input_ids) == ids[slice(*q.question_span)]
            assert list(q.option_ids) == list("ABCD")
            for k, span in zip(q.option_ids, q.option_spans, strict=True):
                rendered = self.model.render(dict(option_id=k, description=field["criteria"][k]))
                assert tuple(self.tokens(rendered).input_ids) == ids[slice(*span)]
        x = next(q for q in enc.questions if q.question_id == "x")
        return dict(
            total=len(ids),
            state=len(state),
            schema=len(ids) - len(start) - len(self.suffix),
            anchor=[x.question_span, *x.option_spans],
            sha256=hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest(),
        )
