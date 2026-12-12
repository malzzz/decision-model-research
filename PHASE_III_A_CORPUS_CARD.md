# Corpus card • Clef 2 Phase III-A • v1.0.0

[Report](PHASE_III_A_REPORT.md) · [Reproduction](PHASE_III_A_REPRODUCE.md) · [Data](phase3/canonical/) · [Design reviews](phase3/provenance/generators.json) · [Split plan](phase3/design/splits.json)

## Intended use

Study whether a second question about an actual step in a computation changes a fixed decision, including the possibility that it makes the judgment worse. All facts are synthetic. Only the written rules apply. The accounting and execution tasks describe invented ledgers, local units, synthetic identifiers and explicit conventions. They cannot establish behavior on real contracts. The memory tasks concern the finite records shown. An absent fact has only the significance assigned by the task.

The primary unit is a two-case observation. A shared rule paragraph defines the machine or world. Two separately drawn inputs P and Q use the same rules, structural level and noise setting. One of these is the target. The other enables a matched-task control without changing the observation. An independent archive line supports unrelated lookups. The second case and archive line remain visible even under S0. The resulting context is intentionally less natural than a free-form memory or transaction history.

Qwen4-35B-A3B supplied the design proposals, including generator and solver drafts. Astra supplied family briefs, integration, repairs, verification and controls. Every accepted design is collaborative. Independent checking changes confidence in the label. It does not change who proposed the problem. Clef 2 shares the Qwen4 backbone. Hold out a separately authored corpus before generalizing to other task distributions.

## Files and splits

| File stem in [canonical](phase3/canonical/) | Primary | Interpretation |
|---|---:|---|
| `development` | 480 | Ten draws each from designs 01–08 in each family |
| `new_instances` | 480 | Ten held-back draws from each of those designs |
| `new_structures` | 240 | Twenty draws from each of designs 09–10, which have no released development rows |

Each stem also has a `_controls.jsonl` file of additional observations linked by `cluster`. Never count them as additional independent primaries. Only the development partition may inform future schema selection. Use the two confirmatory partitions separately. Their seeds were withheld during generator refinement. Structural holdout means the *whole generator* was withheld from the development corpus. Like all code, those designs had to be inspected and tested on throwaway seeds. The release is open to repository readers, so the split relies on evaluation discipline. No model was run on the confirmatory cases during construction.

A–F cover associative composition, stateful temporal processing, accounting and economic attribution, execution semantics, compositional memory and belief revision respectively. Within each generator the schedule crosses three levels of structural difficulty with three distractor settings. Level changes can also change length. Depth is the longest path in the graph of queried computations, counting its first derived node as one. It is not a token count or a count of every elementary operation. Equal depth across families need not mean equal difficulty.

## Reading one line

* `id`, `cluster`, `kind`, `split`, `family`, `generator`, `version`, `generator_sha256`, `seed`, `provenance`, `level`, `noise`, `depth` and `validation` are research metadata. The hash covers the design ID and shared generator, schema, assembly and adapter sources. The [source lock](phase3/manifests/source-lock.json) also pins validators, tests and raw proposals.
* `state` contains the structured cases and archive. `observation` gives all visible rules and the JSON inputs. `labels` identifies the target and independent case in that order. The wrapper randomly chooses P or Q for the target, while the observation always lists P before Q.
* `trace` has two lists of computed nodes in dependency order, target first. Each node records its parents, the candidate meanings before shuffling, the correct meaning and a value. Some values include a richer witness, e.g. all sufficient row sets. Where a question asks for a category of an exact quantity, the graph refers to that quantity. Its category alone may be insufficient to carry out the next step.
* `fields` holds each question and shuffled letter-to-meaning map. `keys` maps the internal field key to the correct letter. `roles` links fields to case, node, depth, relation and shortest distance to the anchor. Null distances identify questions outside the anchor's ancestor graph. `graph` summarizes the primary trace. `x` is always the anchor.
* `schemas` is an ordered list of variants. Zip `wire_ids` with `fields` to map a response back to its keys. Never infer this mapping from the order of a JSON object after sorting. The anchor stays x. A single auxiliary is y. Multi-question blocks assign opaque IDs per node and keep them bound through reordering. In common-length variants the adapter adds `auxiliary_suffix` to y only. `duplicate_of` marks an earlier byte-equivalent input within the observation. Keep these aliases for the design, but avoid counting repeats as separate evidence.
* `encoded` records Clef-specific total, state and schema lengths, absolute anchor question and four option spans (start inclusive, end exclusive), and SHA-256 of the entire little-endian uint32 token stream. The difference between total and state plus schema is framing. Measurements use the original Python encoder offline. Future server studies should repeat [the wire audit](phase2/audit_inputs.py) and ensure the entire sequence fits the physical microbatch.

**Never send a canonical line to a model.** Only [the adapters](phase3/adapters/) extract the observation, ordered questions and options. Direct and reasoning requests share exactly the same user message. Their template settings differ. Other decision interfaces can consume the neutral projection. Tailor only the request format and record the transformation. Encoded length equality is specific to the pinned Clef tokenizer and template.

## Interventions

| ID | Auxiliary content |
|---|---|
| S0 | None |
| S1 | One randomly selected direct parent |
| S2 | One farthest ancestor by shortest edge distance, at least two edges away |
| S3 | Every declared intermediate, shuffled once |
| S4 | Question about the same case that the target computation does not consume |
| S5 | The target computation on the separately drawn case |
| S6 | All declared intermediates in topological order |
| S7 | The same fields in reverse topological order |
| S8 | An equivalent rewording of the anchor with independently shuffled choices |
| S9 | One unrelated stamp lookup per auxiliary of the matched variant |

Use `S0.solo`, `S1.first`, `S1.last`, etc. Position refers to the anchor. For each native intervention use its corresponding `S9-S1.first`, `S9-S1.last`, etc. The stamp question wording is selected by encoded length. Check `matched_to`, `delta_tokens` and `spans_equal`. Read `inapplicable` for absent conditions. Independent parents alone do not define a dependency order. S3 can happen to coincide with another order.

A second block, e.g. `S1.common.last` and `S5.common.last`, compares the genuine single-auxiliary conditions at a common token budget. It keeps options and the actual questions fixed, adding a short selection instruction to the auxiliary. Compare `aligned_to`, `offset_tokens` and `same_anchor` within one order. This controls the gross placement of x and its options but changes the auxiliary wording and cannot equalize its contextual representation. Report both native and matched estimates. The stamp lookup is deliberately easy, while S5 controls for task type and approximate difficulty.

## Analysis boundaries

The graph describes one declared algorithm. Other algorithms can bypass a parent. A structural ancestor can be inactive in a particular case, e.g. an overridden claim or a losing branch of a maximum. S4 denotes shared observation input, which may include a different subset of records. A label flip with an unchanged queried prerequisite is possible. Use the counterfactuals to distinguish measured local sensitivity from graph membership.

Predefine comparisons before examining held-out outcomes. Pair by observation, retain both anchor orders and compare accuracy as well as probability loss against solo. Gains over an unrelated control can be recovery from interference. For uncertainty, keep all variants and twins in a cluster, sample designs within families when estimating variation across structures, and show individual design results. There are only two held-out designs per family. Neither the many schema variants nor the synthetic observations establish population-level power. The corpus records no evidence of semantic facilitation or relative model ability.

Treat version 1.0.0 as immutable. Publish changed rules, examples, keys, split assignments or request mappings under a new version with new hashes. The private research repository does not grant a new license for third-party models or encoder code.
