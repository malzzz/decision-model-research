# Phase III-A • Qwen4-assisted research corpus

[Corpus card](PHASE_III_A_CORPUS_CARD.md) · [Generator index](phase3/INDEX.md) · [Journal](PHASE_III_A_JOURNAL.md) · [Reproduction](PHASE_III_A_REPRODUCE.md) · [Frozen data](phase3/canonical/) · [Checksums](PHASE_III_A_MANIFEST.sha256)

**Version 1.0.0 contains 1,200 primary observations from 60 reviewed designs.** The two independent implementations agreed on all 22,006 computed node answers in the released primary and supplemental cases. The most important design result is that a computational prerequisite and a question whose answer changes under a particular intervention are different things. Of 240 one-input changes that flipped the target, 132 changed the selected immediate prerequisite, and 225 changed at least one of the declared intermediates. Fifteen changed the target while leaving every intermediate *answer* unchanged.

The corpus supports tests of facilitation, interference and invariance. **No model has been scored on these observations.** No conclusions about Clef accuracy, latent computation, throughput or training benefits follow from construction. The only inference was stock Qwen4 designing experimental environments on the Mac Pro.

## What was frozen

Each family contributes 200 observations from ten designs. For every design the schedule includes all nine combinations of three difficulty levels and three distractor settings. Difficulty is defined by structure. It was never inferred from predictions. The [index](phase3/INDEX.md) gives the difficulty mechanism, code, original proposal, changes and validation method for every design.

| Family | Two examples | Median state tokens | p95 total tokens | Queried depth | S2 eligible |
|---|---|---:|---:|---:|---:|
| A · composition | Inverse expression tree, minimum split spread | 277 | 1,336 | 2–12 | 193 |
| B · temporal state | Renewal ladder, coalescing cache refreshes | 405 | 1,301 | 2–6 | 153 |
| C · accounting | Fractional carry, competing branch replay | 321 | 1,431 | 2–10 | 160 |
| D · execution semantics | Custody movement, vault receipt attribution | 518 | 1,693 | 2–3 | 80 |
| E · conditional memory | Minimal proofs, certainty after deletion | 390 | 1,107 | 2–5 | 134 |
| F · belief revision | Superseded witnesses, delayed defeaters | 345 | 1,217 | 2–4 | 173 |

State statistics count primaries once. Total lengths pool all declared primary schemas, including order aliases and controls. Percentiles are nearest rank. [Full statistics by design, family and split](phase3/manifests/statistics.json) include levels, noise, depths, positions, meanings, condition coverage and control counts.

The [pilot snapshot](https://github.com/malzzz/decision-model-research/commit/15c3af6) committed the digest of an unreleased random seed. The [source lock](https://github.com/malzzz/decision-model-research/commit/bfe4750) fixed the code and validation results before drawing the confirmatory partitions. The published seed opens that commitment. All scheduled primaries were retained.

* **Development** has 480 primaries, including the 120 pilot draws under the final reviewed code.
* **New instances** has 480 primaries on separate seeds for those 48 designs.
* **New structures** has 240 primaries from twelve whole designs, the last two per family. They were tested on throwaway seeds. No examples from them enter development.
* **Supplemental controls** include 240 same-split twins with a one-leaf edit and a changed anchor, plus 200 D cases under a bijective renaming of opaque identifiers with identical keys. These are selected interventions tied to their source clusters. They must not increase the independent sample size.

## What the intervention checks establish

[Phase II](PHASE_II_REPORT.md) found that unrelated questions could move the anchor substantially, and several apparent gains were recoveries from an unrelated control. Order could also change a judgment. For every applicable native intervention here we include both anchor positions, identical state text and a separate unrelated stamp control in the same positions. Every field offers four meanings. The auxiliary proposes a computation without supplying the result. Responses are scored against separate keys, and only the projected question set is sent to a future model.

| Check on primary schemas | Result |
|---|---:|
| Ordered variants, including S0 | 47,726 |
| Anchor first / last / solo | 23,263 / 23,263 / 1,200 |
| Within-observation duplicate bodies | 2,462 |
| Stamp comparisons matching total length and all five anchor spans | 17,570 / 17,570 |
| Single-auxiliary comparisons to the common-length reference matching both | 8,986 / 8,986 |
| Primaries with a distant prerequisite | 893 / 1,200 |
| Primaries with an orderable intermediate path | 946 / 1,200 |

These are offline measurements with the pinned Phase II encoder. The full input at the future server head remains to be audited. The 5,740 named primary intermediate fields include 2,857 direct and 2,883 more distant ancestors. Each record also has a same-case sibling, a separate computation of the same type and a paraphrase. There are 21,321 stored stamp fields across the matched controls. An ordering contrast requires a dependency between intermediates. Some graphs have ordered intermediates that are also direct parents, explaining why more support S6/S7 than S2.

**Length control materially changes the available comparisons.** The native S1 and S5 matched length and anchor spans in only 294 of 2,400 pairs. S1 and S4 matched in 160. A separate common-length block appends different generic selection instructions to the auxiliary. This removes the gross length and anchor-offset confound. The text and the other field's option positions may still differ. Keep the two analyses separate and test whether conclusions survive both. Matching applies only to this encoding.

**A prerequisite need not be decisive on every observation.** For the selected one-leaf twins, 55 of 179 changed the selected distant answer. The same-case sibling changed in 21 of 240, the independent case in zero, and the paraphrase in all 240. Direct use of a raw input, a conditional branch and loss of detail in a binned answer all permit a target to move while intermediate choices stay fixed. Conversely, a sibling can change because it reads the edited input without contributing to the final answer. These are checks on the task construction, not measured model effects. The [diagnostics](phase3/manifests/diagnostics.json) retain denominators and individual contrasts.

**Context and depth are limited.** State length ranged from 165 to 1,917 tokens and schema length from 106 to 2,411. Total length ranged from 329 to 3,012, with median 698 and p95 1,433. Of 47,726 primary variants, 44,269 exceed the old 512-token physical batch. A future run should start with capacity for 4,096 tokens in one physical batch and check the actual wire encoding. No change to a serving configuration was made here. Queried depth was two on 254 primaries and three on 642. Only 54 exceeded five. A test of deep computation alone would have a small, family-dependent sample.

## Validation and remaining shortcuts

The [independent validators](phase3/validators/) use methods such as enumerating feasible partitions, reversing queue and timing calculations, measuring conservation with exact fractions, expanding a subtree from its root, enumerating minimal proofs, and deriving surviving evidence after rollback. The release reconstructs each visible JSON input before running both solvers, verifies parent order and reachability, and checks exactly one choice per field. For questions with equivalent evidence, the scored answer is a well-defined property, with alternative witnesses stored where applicable. The [property sweep](phase3/manifests/property.json) checked 16,200 additional original cases, 109,800 node answers and 95,490 graph edges, plus 15,614 successful one-leaf edits and 2,700 renamings. Every design exercised all four anchor meanings at every level. Within fixed design, level, noise and node, the tested wording and candidate sets did not vary with the sampled solution. Code review and differential tests can still miss a shared interpretation error.

Correct anchor positions are exactly balanced at 300 per letter, five per design and 120/120/60 per letter in the three partitions. Correct slot accounts for about 0.05% of state-length variance in a descriptive one-way decomposition. **Semantic answers are uneven.** B03 never draws count zero and F10 never draws reinstatement in their twenty released primaries. B03's most frequent answer appears twelve times. Picking the most frequent meaning separately in each design *using its own released keys* would cover 470/1,200 (39.2%). That is an in-sample diagnostic of possible shortcuts, not a held-out baseline. Some generators explicitly sample a class and then construct consistent evidence. Surface regularities, associated counts and rule-specific shortcuts remain plausible. Do not select examples on subsequent model errors.

## How useful was local Qwen4?

The [stock two-shard Unsloth UD-Q4_K_M checkpoint](phase3/design/quant.json) ran through the installed [ToshLLM-patched llama.cpp 1.1.1](phase3/provenance/engine.json) on the [Intel Mac Pro](phase3/provenance/platform.json). Four independent loopback workers each used one Vega II GPU. Fresh sessions used high effort, 2,048 reasoning tokens, temperature 0.65, top-k 20, top-p 0.95, min-p 0 and recorded seeds. The total generation cap was 7,000 in the pilot and 8,200 later. The [logs](phase3/logs/) preserve actual prompts, final replies, usage, timing and reasoning-channel size and digest. No proposed code is imported from a log.

| Design cost across all attempts | Observed |
|---|---:|
| Independent requests | 36 |
| Input / generated tokens, including reasoning | 12,979 / 178,284 |
| First request to final reply, including review gaps | 25 min 46 s |
| Sum of client elapsed times, overlapping workers and queues | 67 min 19 s |
| Generated tokens per accumulated decode second | 48.74 |
| Peak sampled device-wide video memory, summed | 87.61 GiB |
| Peak sampled worker RSS, summed | 94.99 GiB |
| Lowest sampled free memory on any one GPU | 8.07 GiB |

[Timing and telemetry accounting](phase3/provenance/cost.json) uses 404 active-interval samples. Initial loading was outside telemetry. RSS includes mappings and can overlap device accounting. These values cannot be added. [Server counters](phase3/provenance/server-counters.json) showed no input truncation. One completion hit the generation cap. All four research workers were stopped. The verified 35.18 GB stock checkpoint remains in the Mac's models directory.

**Qwen was productive at proposing mechanisms and unreliable at certifying their consequences.** The pilot's 12 drafts all needed repairs. Useful ideas included inherited subjects across memories, bounded queue semantics, a reversible belief snapshot with irreversible token history, and weighted attribution with integer carry. But the first queue implementation read a missing event field, the fee algorithm counted residuals twice, and a proposed execution solver read the truth label. Another design made the target constant. A fresh session did not guarantee new structure. Two transformation pipelines repeated the permutation idea, and settlement and reversal proposals reduced to the same filtering problem.

Of 60 initial design slots, four lacked working drafts because B03 and D09 returned no implementations. Three others were rejected as redundant. Six follow-up sessions supplied replacements for those seven slots (11.7%). Of the final 60 designs, one needed routine adaptation, **53 required substantive repairs and six required redesign**. These are reviewer categories for this brief and implementation contract. They do not estimate general code-generation accuracy. Qwen supplied the primary concepts and prototype programs. Astra implemented the integrated versions, repaired algorithms and question sets, and wrote the independent checks. No design is attributed to an independent human or a different backbone. A separately authored partition would test whether any future effect generalizes beyond this collaboration.

## Recommended first comparison

Predeclare S1 versus S5 at equal length and fixed anchor position, paired within each observation. Report S1 versus solo and its matched S9 alongside the main contrast. A win over S5 without improvement over solo could be interference from the independent task. Compare immediate and distant fields only on the common eligible set. Treat forward versus reverse order as a distinct hypothesis. Examine losses as well as top choices, report design-level heterogeneity, and keep twins within their original clusters. A null result or degradation is informative. This phase provides no reason to assume a facilitation effect.
