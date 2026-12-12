# Phase II-C fixture design

The frozen [requests and keys](data/c.jsonl) contain 100 distinct observations, each tested under 11 conditions. Every observation has a single four-option anchor. Send only `record` over the wire. Preserve key order and never sort the questions. For each returned anchor option `k`, assign its probability to `row["map"][k]` before comparing with `row["gold"]` or another condition. Compare scores within an observation. Use whole observation IDs as resampling units.

## Conditions

| Condition | Intervention | Main comparator |
|---|---|---|
| C0 | Anchor alone | Baseline |
| C1 | Add a topical question | C0, C3 |
| C2 | Add a possible reasoning step | C0, C1, C3 |
| C3 | Add an unrelated archive stamp question | C0 |
| C4 | Add an archive stamp question with a counterfactual assumption | C3 |
| C5 | Add a paraphrase of the anchor | C0, C3 |
| C6 | Reverse the two questions from C2 | C2 |
| C7 | Reverse the anchor criteria on the wire, keeping every key bound to the same text | C2 |
| C8 | Replace the two field IDs x and y with p and r | C2 |
| C9 | Rotate the meanings of the anchor options by one, two or three positions, then map the scores back | C2 |
| C10 | Replace the solo anchor with the paraphrase used in C5 | C0 |

All paired schemas use exactly two four-way choices. Within each family the C2 anchor is first on 10 observations and second on 10, assigned by a fixed seeded shuffle. C1–C5 and C7–C9 share this assignment. Reversal in C6 is the only possible nonidentity permutation. Separate anchor-first and anchor-last effects when possible. Averaging signed probability changes across both directions can conceal a systematic positional effect.

C7 is a negative control. The Clef server in `tools/server/server-decision.cpp` sorts choice keys, as does the original Python encoder. The token sequences for C2 and C7 match exactly. In C9 every meaning moves to a different sorted position. Moving the text also changes its opaque letter ID, so a pure positional effect and a particular label preference are confounded. The canonical correct slot is balanced at five of each letter per family. The rotated C9 raw slots are A 22, B 25, C 30 and D 23. C5 presents the same semantic option set under its own independently shuffled assignment.

## Cases and key checks

| Family | Anchor and independent check | C2 auxiliary |
|---|---|---|
| Orientation | Integrate turns modulo four and separately rotate Cartesian unit vectors | Heading after two actions |
| Precedence | Read one rank from a latent timeline and independently enumerate all 24 orders against the rendered before and after statements, requiring a unique order | Find a different endpoint of the timeline |
| Revisions | Apply approved updates in sequence and separately scan the visible event log backwards for the last approved entry | Classify the final log entry |
| Ballots | Count instant-runoff votes forward and independently enumerate valid elimination paths using the visible rankings | Identify the first elimination |
| Commitment | A hand judgment and a separately recorded speech-act tag mapped to a label, both by the fixture author | Identify an explicit connective as a linguistic cue |

Each family has 20 observations. The executable checks test alternative derivations of the key. They share some input assumptions and cannot rule out misunderstandings of the language. The commitment tags alone are internal consistency checks rather than blinded validation. The ballot search selects only elections that require two eliminations without tied last place and give every candidate a first-choice vote. No model responses entered selection.

The unrelated stamp is part of every state, including C0. C4 preserves its options and adds a hypothetical, sometimes inconsistent with the actual account. This intervention also changes a few words of the stamp question. C2 offers candidate options or intermediate categories without specifying any computed answer. The auxiliary is generated without conditioning on which anchor option is correct. An intermediate heading can coincide with the final one, and a topical C1 question can also be useful. The connective item in particular is a weak proposed aid. The distinction between topical and helpful content is experimental, with no assumed advantage for either.

## Reproduction and encoded lengths

Run from the repository root. Generation alone uses the Python standard library. Pass a pinned Clef-2 checkout containing the model's Python encoder and `tokenizer-compat/tokenizer.json` for the additional input audit. The latter requires torch and tokenizers as in the BF16 reference environment. It does not load model weights.

```bash
python3 phase2/corpus.py
python3 phase2/corpus.py --checkpoint /path/to/clef-2
```

Frozen SHA-256 `575cadaba5ef6499f6951f59bbd9c434d7f2d45b3ce10364cf4566b7f68cc764`.

The original encoder counted 193–332 tokens for C0 and 195–336 for C10. C1–C5 ranged from 293 to 441 tokens. Mean lengths by condition were 329.14, 331.25, 329.30, 332.30 and 332.34. The within-observation range averaged 6.07 tokens and never exceeded 13. C2 and C6–C9 matched in length exactly within each observation. Comparing any paired condition to C0 necessarily changes length, so C2 versus C3 is more informative about semantic content than C2 versus C0 alone. These are fixed, synthetic task families and share templates, so observation bootstrap intervals do not measure variation across future task designs.
