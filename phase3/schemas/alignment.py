"""Optional common-length block. Preserve native text separately."""

from functools import lru_cache
from itertools import product


@lru_cache(None)
def instructions(encoder):
    # The shortest suffix is 3 tokens. Match by form length only.
    candidates = {}
    for verb, count, noun, group, scope in product(
        ("Choose", "Select", "Please choose", "Please select"),
        ("one", "exactly one", "a single", "only one"),
        ("answer", "option", "available option", "of the listed answers"),
        (
            "",
            " from the list",
            " from the displayed list",
            " from the available choices",
            " from the set of possible responses",
        ),
        (
            "",
            " for this question",
            " for this particular question",
            " for the question being asked here",
            " for the question about the case specified above",
        ),
    ):
        if group and ("listed" in noun or "available" in noun):
            continue
        s = f" {verb} {count} {noun}{group}{scope}."
        if "a single of" in s:
            continue
        candidates.setdefault(encoder.length(s), s)
    for lead in (
        " Use the record.",
        " Refer to the observation.",
        " Use the information in the observation.",
        " Base your response on the information provided in the observation.",
        " Use the information provided in the observation to answer the question about the specified case.",
    ):
        for ending in list(candidates.values()):
            if not ending.startswith((" Choose", " Select", " Please")):
                continue
            candidates.setdefault(encoder.length(lead + ending), lead + ending)
    return candidates


def align(encoder, fields, sets, emit):
    """Append an alternate matched block for comparisons between single auxiliaries."""
    selected = {c: sets[c][0] for c in ("S1", "S2", "S4", "S5", "S8") if c in sets}
    costs = {c: encoder.variable_cost(fields[k]) for c, k in selected.items()}
    forms = instructions(encoder)
    goal = max(costs.values()) + min(forms)
    for position in ("first", "last"):
        ref = None
        for c, k in selected.items():
            append = forms[min(forms, key=lambda n: abs(n + costs[c] - goal))]
            pair = [("x", "x"), ("y", k)]
            if position == "last":
                pair.reverse()
            v = emit(c + ".common", position, pair, tail=append)
            if not ref:
                ref = v
            v["aligned_to"] = ref["id"]
            v["offset_tokens"] = v["encoded"]["total"] - ref["encoded"]["total"]
            v["same_anchor"] = v["encoded"]["anchor"] == ref["encoded"]["anchor"]
