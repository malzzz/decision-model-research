"""Fresh high-effort repair requests for incomplete design sessions."""

import sys
from ask import ask, BRIEF, FAMILIES

prompts = {
    "D19": "Write Python first, beginning with def make(rng, level, noise). Provide ONE design. Finish the mint, transfer, burn, custody classification by anonymous supply and flow evidence. No labels or truth in observations. Under 1100 final tokens.",
    "D29": "Begin immediately with Python def make(rng, level, noise), followed by def solve(case). Provide ONE design. Complete your proposed lock, release, claim and revoke semantics inferred from vault state deltas. Include genuine intermediate computations. No hidden inputs. Under 1100 final tokens.",
    "A17": "Give ONE new design only, starting with working Python. Develop a string-pattern inference task using term rewriting or matching with meaningful dependencies. Avoid permutation, folding symbols in a fixed order, DAG sums and pointer walks. Keep the final answer within 1100 tokens.",
    "C17": "Give ONE new design only, starting with working Python. Your prior reorg replay was isomorphic to a settlement window filter. Invent a richer reorganization accounting problem involving competing weighted histories and orphan reversal. Keep the final answer within 1100 tokens.",
    "A15": "Give ONE design only, beginning with working Python. Produce a genuine scheduling problem over a set of prerequisites where multiple parents must be considered together. Avoid function composition, permutations or single-path walks. Keep it small, around 900 final tokens.",
    "B13": "Give both implementations first, starting with Python code. Use your Hold-and-Release Ledger (place, cancel and confirm with deadlines, four final statuses) and Renewal Ladder (chained deadline extensions before expiry). Give the second a different target and dependencies. Keep prose very short. Include make and solve for each.",
}
if __name__ == "__main__":
    tag = sys.argv[1]
    brief = (
        BRIEF.replace("TWO genuinely different procedural experiments", "one new procedural experiment")
        if tag != "B13"
        else BRIEF
    )
    ask(
        int(sys.argv[2]),
        tag,
        brief + FAMILIES[tag[0]] + "\n" + prompts[tag],
        31100 + ord(tag[0]) * 100 + int(tag[1:]),
    )
