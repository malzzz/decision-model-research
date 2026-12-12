# Generator index

All designs have 20 primary draws. The final two in each family are structural holdouts. Depth counts the queried computation nodes along the longest declared path. The state column gives the range of encoded observation lengths. Flips count successful one-leaf edits in 270 additional throwaway draws per design. A muted branch or an unchanged answer can prevent a legal edit. The full [lineage](provenance/generators.json) and [statistics](manifests/statistics.json) include the corresponding hashes and answer distributions.

## Family A

[Generators and reference solvers](generators/A.py) · [Independent validators](validators/A.py)

| ID | Design | Qwen session | Review | Depth | State tokens | Flips |
|---|---|---|---|---:|---:|---:|
| A01 | Reduced word selectors | [A01](logs/A01.json) | repaired | 3–5 | 188–340 | 270 |
| A02 | Toroidal coordinates | [A01](logs/A01.json) | repaired | 3–5 | 234–348 | 270 |
| A03 | Relay ledger | [A03](logs/A03.json) | repaired | 4–6 | 266–397 | 270 |
| A04 | Saturation clock | [A03](logs/A03.json) | repaired | 3–5 | 241–405 | 270 |
| A05 | Merge algebra DAG | [A05](logs/A05.json) | repaired | 2–4 | 272–560 | 270 |
| A06 | Parallel schedule slack | [A15](logs/A15.json) | repaired | 8–12 | 378–547 | 270 |
| A07 | Inverse expression tree | [A07](logs/A07.json) | redesigned | 3–7 | 197–373 | 270 |
| A08 | Cascade rewriting | [A17](logs/A17.json) | repaired | 3–5 | 242–264 | 263 |
| A09 | Seal ledger | [A09](logs/A09.json) | repaired | 3–5 | 197–278 | 270 |
| A10 | Minimum split spread | [A09](logs/A09.json) | repaired | 3 | 234–291 | 270 |

### A01 · Reduced word selectors

Qwen4 proposed stack cancellation followed by permutation composition. Doubling has no inverse at m=4 or 6, the trace reset every step and the proposed anchor was a constant rule. Use two invertible cycles on four points. Apply only the first survivor of each odd block so reduction matters. Ask for actual survivors and images.

* **Difficulty** — Number and length of odd blocks, inactive insertions.
* **Independent check** — Recursive innermost pair removal plus inverse-image search over four possible outputs.

### A02 · Toroidal coordinates

Keep Qwen4 movement and swap operator, distractors and wrap semantics. Grid sizes 3 and 4 exceeded four possible endpoints and the S-definition question was constant. Use row and column checkpoints joined by a final quadrant query on 4 by 4. Make swaps mandatory and drop identity-only segments.

* **Difficulty** — Number of turns and translations on both axes, ignored operations and cells.
* **Independent check** — Reverse coordinate ancestry, count net displacement on each axis through swaps.

### A03 · Relay ledger

The proposal exposed the live chain as sequential IDs and gave an irrelevant first tag as a dependency. Use four reusable addresses per page, require a nonconstant composed link, and join the terminal tag with a four-entry seal. Include isolated rows.

* **Difficulty** — Number of links before the terminal joins and disconnected table size.
* **Independent check** — Build each page’s inverse relation and recover the unique reachable end by backward search.

### A04 · Saturation clock

Qwen4 sampled more symbols than the carry pool, returned a fixed symbol lookup instead of joining a computed value and underestimated the rounds bound. Retain synchronous saturation, add competing branches and join by first saturation round modulo 4. The reported full times matter at merges where comparing only residues would lose temporal ordering.

* **Difficulty** — Number of layers with competing inputs, dormant extra supports.
* **Independent check** — Weighted shortest paths from active seeds give first threshold times independently.

### A05 · Merge algebra DAG

Qwen4 sum returned an integer to symbol operations and XOR could exceed the five-symbol domain. Restrict to two-bit symbols and closed sum and XOR operators. Stagger the three parent sets so repeated commutative operators no longer evaluate the identical set. Replace static metadata probes with questions about each live gate.

* **Difficulty** — Number of layers of shared dependencies and disconnected branches.
* **Independent check** — Topological dataflow from leaf symbols using explicit tables, including all decoy gates.

### A06 · Parallel schedule slack

Rejected A05 second proposal as another single-chain permutation task despite a claim of multi-parent behavior. A15 supplies a parallel schedule. Its solver depended on dictionary insertion order and treated slack as a prerequisite of finish. Use explicit precedence recursion and ask for total slack at a fork, making both forward and backward times relevant. Preserve exact times privately, ask for residues. Only M sets the deadline. Broaden competing branch durations after 179 of 270 development draws gave zero modulo 4.

* **Difficulty** — Number of parallel stages, fork and merge constraints and independent tasks.
* **Independent check** — Enumerate weighted prerequisite paths into M. Longest prefix and suffix lengths give earliest finish, latest start and slack independently.

### A07 · Inverse expression tree

Qwen4 proposed a balanced mod-7 expression tree but used a different modulus for power and a forward root value similar to A05. Astra retained tree construction, disconnected fragments and reference subtree evaluation, changed to a four-element multiplicative group and required solving for a missing leaf by inverting operations. Cubing is self-inverse here.

* **Difficulty** — Height of balanced tree, number of sibling subtrees and orphan count.
* **Independent check** — Try every candidate for X and evaluate the whole tree forward. Use exponent indices of the primitive root 2 to implement operators without the inverse formulas.

### A08 · Cascade rewriting

Rejected the second A07 proposal as another permutation problem. A17 supplies a rewrite cascade. Avoid the ambiguous replacement capture and candidates built from solutions. Use pair patterns, one wildcard priority rule and single-character replacements. Require complete reduction by length only. Each prerequisite probes the inserted symbol in the successive word state. The full word, not just that symbol, is the next computation’s input.

* **Difficulty** — Number of reductions and unused rules containing X.
* **Independent check** — Translate patterns to regular expressions. Find all first matches and minimize position then rule rank. Check every intermediate reduced word in tests.

### A09 · Seal ledger

Qwen4 shuffled the pin then read the last row, exposed values in the generated object, and proposed a chord edit that can make the equations inconsistent. Identify pins by kind. Triple is invertible modulo 4. Use a tree path with no shortcuts and independently pinned distractors. Ask for a single item and change a pin to preserve consistency.

* **Difficulty** — Required propagation distance and additional pinned items.
* **Independent check** — Enumerate all residue assignments for unpinned variables and assert exactly one satisfies all seals.

### A10 · Minimum split spread

Qwen4 evaluated only contiguous cuts in the unsorted presentation, omitted exempt weights and assigned an invariant singleton question. Use the equivalent sorted cut solution for unrestricted grouping. Ask for optimal cost modulo 4 to avoid selecting among tied partitions. Probe actual gap and range computations with fixed residue options.

* **Difficulty** — Number of items, number of groups and exempt weights.
* **Independent check** — Enumerate unrestricted unlabeled set partitions for cost and measure gaps by threshold crossings.

## Family B

[Generators and reference solvers](generators/B.py) · [Independent validators](validators/B.py)

| ID | Design | Qwen session | Review | Depth | State tokens | Flips |
|---|---|---|---|---:|---:|---:|
| B01 | Conveyor buffers | [B01](logs/B01.json) | repaired | 3–5 | 295–543 | 207 |
| B02 | Interleaved trigger counter | [B01](logs/B01.json) | repaired | 4–6 | 295–572 | 270 |
| B03 | Hold and release | [B13](logs/B13.json) | repaired | 3 | 331–708 | 257 |
| B04 | Renewal ladder | [B13](logs/B13.json) | repaired | 2 | 220–324 | 208 |
| B05 | Delayed authority | [B05](logs/B05.json) | repaired | 3–5 | 274–415 | 247 |
| B06 | Exclusive tower lease | [B05](logs/B05.json) | repaired | 2 | 342–594 | 219 |
| B07 | Patch ancestry | [B07](logs/B07.json) | repaired | 3 | 318–524 | 270 |
| B08 | Refresh window | [B07](logs/B07.json) | repaired | 3 | 289–507 | 260 |
| B09 | Embers | [B09](logs/B09.json) | repaired | 2–4 | 294–488 | 270 |
| B10 | Gaps and streaks | [B09](logs/B09.json) | repaired | 3 | 395–468 | 268 |

### B01 · Conveyor buffers

Qwen4 accessed event['station'] for advance events that lack it. Use uniform event tuples and the same FIFO, capacity, duplicate and invalid-station semantics. Ask about fronts at transfers instead of a variable-length buffer. A directed schedule makes earlier fronts real inputs to subsequent queues. Reject suffixes constant over all possible first transfers. Use per-transfer color shifts to distinguish transported colors. Overflow counts were not prerequisites.

* **Difficulty** — Length of the conveyor, batch capacity, local operations and invalid events.
* **Independent check** — Station-wise immutable string reduction, including empty and full buffer cases.

### B02 · Interleaved trigger counter

Qwen4 used agent name length in place of index, never advanced the counter in solve and mixed supplied and computed trigger values. Compute trigger from visible offset, index and shared counter, with a four-state cycle. Ask for agent 0 and its actual checkpoints. The pilot changed only the final trigger. Prefer initial-state or early trigger substitutions to test propagation through prerequisites, retaining the final-trigger fallback.

* **Difficulty** — Agent count, number of target triggers, interleaved peer triggers and passive queries.
* **Independent check** — Compute counter by trigger rank and target state via longest admissible subsequence.

### B03 · Hold and release

B03.json looped without code. Qwen4 retry B13 supplies placement, confirmation, cancellation and strict expiry. Its B status did not determine A. Aggregate over three keys so statuses contribute, and expose last accepted attempt as a true prerequisite.

* **Difficulty** — Placement attempts, competing closes, and interleaved keys outside the target set.
* **Independent check** — Partition by key and jump across each accepted placement interval to first close.

### B04 · Renewal ladder

B03.json looped without code. B13 retried with unconditional deadline sums and a reversed dependency. Restore the original timely-renewal condition and bound extensions. Use Qwen4’s latest-deadline task as anchor, with an explicit tie policy. Independent final deadlines give one layer of prerequisites.

* **Difficulty** — Requests per task, time range and unranked tasks.
* **Independent check** — Check every candidate prefix against the deadlines implied by its request ranks.

### B05 · Delayed authority

Qwen4 omitted initial state and mixed three cases in a form the solver could not read. Provide the initial values. Keep delayed authority and immediate seals. Use four positions and ask about start-of-step control state and end-of-step position.

* **Difficulty** — Length of interleaved sequence and extra events on the other loom.
* **Independent check** — Find first seal, derive permissions by step from effective grants and revocations, then fold only permitted moves with a boundary table.

### B06 · Exclusive tower lease

Qwen4 allowed one person to hold two towers despite the one-lease rule. Check both identity and tower. Collapse synonymous grant and take. Use two occupancy questions before a closing request whose legality depends on both towers. No deeper prerequisite.

* **Difficulty** — Competing events per tick and an independent tower/person distractor.
* **Independent check** — Discrete occupancy calendar with explicit per-tick exclusion and renewal checks.

### B07 · Patch ancestry

Qwen4 generated integer parent indices but used string keys in the solver. Use matching IDs, two focal writes, distinct cross-key paths and an explicit inclusive cut. Exclude off-cut distractors from causal scope. Two values plus empty and conflict fit four outcomes. The ancestry comparison can be irrelevant on cuts with too few writes.

* **Difficulty** — Number of intervening parents and off-cut events.
* **Independent check** — Compute reachability by iterative transitive closure, then enumerate maximal writes.

### B08 · Refresh window

Qwen4 called an undefined refresh function and published after the read despite a publish-first rule. Use the launching read’s supplied version and land refreshes before ordinary events. Offer two versions, miss and wait. The launch and due ticks are related by a visible delay. Other reads coalesce without altering the payload.

* **Difficulty** — Number of same-tick read collisions and interleaved third-key requests.
* **Independent check** — Find earliest X read analytically, then compare ranked explicit and refresh writes at query time.

### B09 · Embers

Qwen4 allowed negative idle lengths on simultaneous pulses and dust changed the previous-pulse time. Generate strictly increasing per-beacon times and put distractors on independent beacons. Include a prior count to avoid infeasible early options. Keep decay, rising thresholds and reset. Ask about successive heat and fire states rather than a first-fire timestamp that need not exist.

* **Difficulty** — Pulses per beacon, decay gaps and interleaved distractor pulses.
* **Independent check** — Step through each clock tick, decaying on absent ticks and updating the threshold after discharge.

### B10 · Gaps and streaks

Keep Qwen4’s per-identity memory, global easing gate, milestone rule, inert holds and milestone count anchor. Use 11 taps at every level, broaden gaps at low identity count and seed previous ticks to allow four possible streaks after three taps. Checkpoints at taps 3 and 9 give variable histories. Use within-run checkpoints in place of a last milestone time that may be undefined. A failed tap still sets that identity’s last tick.

* **Difficulty** — Number of competing identities, interleaving and ignored holds.
* **Independent check** — Derive gaps separately for each identity, partition into maximal successful runs and sum integer milestones across runs.

## Family C

[Generators and reference solvers](generators/C.py) · [Independent validators](validators/C.py)

| ID | Design | Qwen session | Review | Depth | State tokens | Flips |
|---|---|---|---|---:|---:|---:|
| C01 | Fee routing with aggregation and rounding burns | [C01](logs/C01.json) | repaired | 3–4 | 272–396 | 270 |
| C02 | Epoch rewards with decaying vesting tranches | [C01](logs/C01.json) | repaired | 3 | 283–498 | 270 |
| C03 | Diluted pool redemption | [C03](logs/C03.json) | redesigned | 4–10 | 230–351 | 264 |
| C04 | Dominant normalized reserve posting | [C03](logs/C03.json) | repaired | 3–5 | 320–575 | 267 |
| C05 | FIFO versus pooled lot attribution | [C05](logs/C05.json) | repaired | 3 | 232–322 | 270 |
| C06 | Age-weighted eligibility for a single unit | [C05](logs/C05.json) | adapted | 2 | 218–311 | 267 |
| C07 | Dominant unsettled responsibility | [C07](logs/C07.json) | repaired | 4 | 290–424 | 270 |
| C08 | Competing branch replay | [C17](logs/C17.json) | repaired | 3 | 531–723 | 270 |
| C09 | Minted supply with fractional carry | [C09](logs/C09.json) | repaired | 3–5 | 204–318 | 270 |
| C10 | Storage cost incidence after slot migration | [C09](logs/C09.json) | repaired | 3 | 273–413 | 243 |

### C01 · Fee routing with aggregation and rounding burns

Qwen mixed integer and string IDs, spent a shrinking base, counted the residue as both held and burned, and asserted a false argmax prerequisite. Retain the proposed fee DAG, integer edge floors and sink attribution. Use one gross base per sender, explicit terminal sinks, bounded small transfers, and actual inflows for the questions.

* **Difficulty** — Two or three paths, then a second merge and split. Extra unrelated fee lines.
* **Independent check** — Reverse recursive gross receipts with a rational edge calculation. Reconcile all senders, terminal credits and burns. Check order invariance.

### C02 · Epoch rewards with decaying vesting tranches

Qwen divided a prematurely truncated decay factor by 100, changed the schedule near the horizon, and linked unrelated validators cyclically. Preserve rates, immediate halves and two delayed releases. Fix integer timing, expose unpaid liabilities and ask how many bills the paid total covers. Restrict gross amounts to four possible values per epoch.

* **Difficulty** — Two through four epochs with varying rates and overlapping tranches. Extra validators.
* **Independent check** — Forward payment calendar with separate loss and outstanding liability accounts. Check gross issuance against all three.

### C03 · Diluted pool redemption

Qwen hard-coded sweep despite claiming four attainable classes and rendered computed mints and payouts. Retain first mint, pro-rata deposits, protocol issuance and floor redemptions. Replace the constant attribution target with the pool payout on a final burn. Use pooled ownership to avoid impossible individual burns.

* **Difficulty** — One to three issue, deposit and burn cycles. Interleaved unrelated pools.
* **Independent check** — Replay as rational share prices with running issuance and asset ledgers. Check each floor and both balance equations.

### C04 · Dominant normalized reserve posting

Qwen indexed a four-field leaf at index four, collided node and leaf IDs and propagated the first provenance instead of finding a maximum. Retain the rounding modes, normalization graph, orphan readings and governing-source attribution. Each active posting has its own conversion path before the final comparison.

* **Difficulty** — One to three successive unit conversions on each of four inputs. Unlisted asset reports.
* **Independent check** — Use exact fractions with separate floor, half-up and bankers rounding. Reconcile the aggregate against all terminal contributions and enforce the first-index tie rule.

### C05 · FIFO versus pooled lot attribution

Qwen added tagged credits after distributing the full request, reused a modified withdrawal amount across methods, and could oversubscribe repeated requests. Preserve restricted beneficiary priority, FIFO and largest remainders as two independent calculations on one fixed withdrawal, using integer remainder numerators.

* **Difficulty** — More lots per contributor. Interspersed other-asset deposits.
* **Independent check** — Expand lots into indivisible units. Compare FIFO by stream position and pooling by enumerating allocations minimizing squared rational quota error with an alphabetical tie-break. Check both totals and caps.

### C06 · Age-weighted eligibility for a single unit

Qwen proposed highest decay weight but chose t=1, where every prior deposit has identical age. Retain its linear kernel and contributor aggregation with multiple ages, positive support and explicit alphabetical ties. A one-unit largest-remainder attribution is the largest weight. Drop the unneeded uniform branch and unsupported monotonicity claim.

* **Difficulty** — Two to four active periods plus expired records. Additional deposits dated on or after the cutoff.
* **Independent check** — Independently count unit credits across rolling windows, then allocate the sole unit by the largest rational share.

### C07 · Dominant unsettled responsibility

Qwen could select an account without pending rows and changed discrepancies with its alleged noise. Keep ledger minus observed balances, largest absolute gap, dominant transfer and role. Limit eligibility to accounts touching pending transfers, settle all noise, and specify both tie rules.

* **Difficulty** — Four to eight pending transfers. Extra already settled rows.
* **Independent check** — Recompute gaps by pending entries alone, checking zero aggregate discrepancy. Verify maximum and first tie in list order.

### C08 · Competing branch replay

Rejected C07.json proposal 2 as the same filter and maximum lookup as proposal 1. Astra proposed competing weighted branches and began a four-tip replay. Follow-up C17 supplied the heaviest-chain, transaction reinclusion and dedup rules. Qwen indexed a block ID as a dict and referenced cumulative weights before definition. Use a transaction table, four tips and no fees or block rewards to isolate the sender balance.

* **Difficulty** — One to three blocks per candidate path with shared ancestors. Other-token effects.
* **Independent check** — Propagate cumulative work and balances from the checkpoint along children. Compare both endpoint conservation and selected tip to rollback arithmetic.

### C09 · Minted supply with fractional carry

Qwen multiplied by 1000 while accounting in whole tokens, and never credited its carry array. Implement its stated floor-and-carry rule with one common carry and a final burn. Split a fixed total mint across epochs and vary the weight vectors to support four fixed supply choices.

* **Difficulty** — Two to four weighted distributions. Unrelated token issuance.
* **Independent check** — Find each integer allocation by whole-token quota inequalities, reconcile allocated balances and pending issuance at each epoch, and net the final burn.

### C10 · Storage cost incidence after slot migration

Qwen mutated input arrays while resetting slot holdings each period, so transfers had no future effect. Persist holdings after each migration, keep fee dust in a treasury and rank the four holders by cumulative net burden rather than asking for an unconstrained single balance.

* **Difficulty** — Two through four periods of rent and transfers. Outside contracts with their own rates.
* **Independent check** — Reconstruct historical occupancy from transfer prefixes and compute exact fractional refund quotas. Reconcile every period against a treasury balance and constant slot supply.

## Family D

[Generators and reference solvers](generators/D.py) · [Independent validators](validators/D.py)

| ID | Design | Qwen session | Review | Depth | State tokens | Flips |
|---|---|---|---|---:|---:|---:|
| D01 | Net participant shape with a fee collector | [D01](logs/D01.json) | repaired | 3 | 486–825 | 270 |
| D02 | Missing reserve movement from partial event logs | [D01](logs/D01.json) | repaired | 2 | 297–654 | 270 |
| D03 | Claim status at a log cutoff | [D03](logs/D03.json) | repaired | 3 | 487–707 | 226 |
| D04 | Behavioral match from a nested transfer trace | [D03](logs/D03.json) | redesigned | 3 | 460–677 | 257 |
| D05 | Primary settlement path | [D05](logs/D05.json) | redesigned | 2 | 271–420 | 222 |
| D06 | Equivalence of proposed swap schedules | [D05](logs/D05.json) | redesigned | 2 | 344–518 | 262 |
| D07 | Custody movement versus contract postings | [D07](logs/D07.json) | redesigned | 2 | 770–1492 | 268 |
| D08 | Bilateral exchange after mirror matching | [D07](logs/D07.json) | repaired | 2 | 786–1917 | 227 |
| D09 | Supply versus active round trips | [D19](logs/D19.json) | repaired | 3 | 325–604 | 270 |
| D10 | Vault action from a receipt and accrued yield | [D29](logs/D29.json) | repaired | 3 | 282–426 | 270 |

### D01 · Net participant shape with a fee collector

Qwen compared conserved totals, making non-fee distributions and collections unreachable. It also sampled three peers from two. Keep transfer leaves and the sink. Compare counts by sign after netting, let the sink take precedence, and vary depth within each economic class.

* **Difficulty** — Nested frames and additional offsetting legs on the main token. Unrelated token transfers.
* **Independent check** — Per-account incoming and outgoing partitions, all-token conservation and an explicit truth table. Apply a bijection to all IDs.

### D02 · Missing reserve movement from partial event logs

Qwen sampled signed postings independently while requiring zero sum, added different assets together and proposed an invalid counterfactual. Retain the reserve invariant and economic labels. Omit only reserve postings, reconstruct each from outsiders, specify exact sign semantics, and keep the number of rows independent of the action.

* **Difficulty** — Longer outsider journals including offsetting signed movements. Unrelated third-asset entries.
* **Independent check** — Recover the reserve account via per-token double-entry accounting, validate exclusive sign patterns and independently permute identifiers.

### D03 · Claim status at a log cutoff

The proposed solver counted future attestations, triggered the deadline from incidental log rows and did not consume its purported gap parent. Retain the code and amount gate, finalization and quorum. Enforce snapshot semantics and require quorum by the final signal, with explicit tie priority.

* **Difficulty** — Additional low-value and out-of-window events at higher levels. Unrelated codes interleave.
* **Independent check** — Chronological sweep including simultaneous attestations and signals. Independently derive the status via disjoint temporal predicates.

### D04 · Behavioral match from a nested transfer trace

Qwen used a self-parenting node at level three, ignored the call hierarchy and read a preformed glyph. Retain the nearest-baseline classifier with index tie-breaks. Use three equal-length observations, reconstructed from opaque transfers in a specified subtree, and supply the reference behaviors explicitly.

* **Difficulty** — Extra wrapper depth in the target subtree. Concurrent off-path leaves.
* **Independent check** — Recover descendants by expansion rather than following parent links. Score matching positions and use earliest best. Check node permutation and tie cases.

### D05 · Primary settlement path

Qwen returned truth, omitted child arrays on non-root nodes, mapped an undefined redeem tag, and read the shallowest edge despite requiring the deepest. Keep primary-path pruning and four actions. Infer from custody changes and movement multiplicity on that path, with no incidental flags.

* **Difficulty** — Longer path through the execution tree. Extra sibling frames.
* **Independent check** — Propagate root-to-frame custody effects down the tree and cross-check liquid and escrow changes sum to zero.

### D06 · Equivalence of proposed swap schedules

Qwen read truth to identify missing authorization, doubled an amount without breaking conservation, and could never sample a no-op. Preserve ordered unit swaps, grant timing and account balances. Use explicit batch grants and test feasibility from all prefixes before comparing to the starting portfolio.

* **Difficulty** — Four to eight scheduled swaps across frames, plus unrelated accounts.
* **Independent check** — Closed-form signed prefix sums, balance bounds and explicit permit-count checks independent of the simulator.

### D07 · Custody movement versus contract postings

Qwen used overlapping entities, double-counted transfers and proposed a record classification with unrelated fee parents. Retain movement, ledger and approval evidence. Reconcile per-asset cross-boundary outflows against postings under one frame prefix and classify both kinds of unsupported amounts.

* **Difficulty** — Two to four tracked assets. Additional off-prefix records.
* **Independent check** — Construct external custodial balances, verify aggregate conservation and compare deficits to ledger entries by asset without netting across assets.

### D08 · Bilateral exchange after mirror matching

Qwen matched amounts across different tokens and reused twins with no multiplicity limit. It sometimes counted unmatched internal postings as real movement. Keep the exact offset idea with signed counterparty, asset and quantity identity. Count complete reciprocal asset pairs once per counterparty.

* **Difficulty** — One to three ordered asset pairs for each of four parties. Extra incompatible journal records.
* **Independent check** — Expand the journal to lists of explicit individual report records and remove each mirror once. Match the surviving debit and credit identities per pair.

### D09 · Supply versus active round trips

D09.json provided ideas without code. D19 gave its custody leg a net issuance, permitted negative holdings and omitted some labels at low levels. Retain the supply-first and active round-trip tests. Use equal numbers of debit and credit events with varied amounts, sufficient starting balances and no precomputed final snapshots.

* **Difficulty** — Two to four credit and debit entries per tracked asset. Extra off-asset entries.
* **Independent check** — Replay balances and token supply, check nonnegative holdings, and compare nonzero turnover with unchanged closing accounts.

### D10 · Vault action from a receipt and accrued yield

D09.json provided ideas without code. D29 solved from an undisclosed kind field, always locked at the first step, and allowed repeated releases. Keep the four economic operations and floor accrual timing. Ask for the last operation from actual wallet balances and the position journal. Exclude indistinguishable amounts by a deterministic rate choice.

* **Difficulty** — Two to four deposit and accrual ticks. Extra positions outside the specified vault and actor.
* **Independent check** — Derive liability by summing prefix principal times rate with per-event floors. Enumerate the four settlement balance equations and assert a unique solution and cash conservation.

## Family E

[Generators and reference solvers](generators/E.py) · [Independent validators](validators/E.py)

| ID | Design | Qwen session | Review | Depth | State tokens | Flips |
|---|---|---|---|---:|---:|---:|
| E01 | Conditional custody witnesses | [E01](logs/E01.json) | repaired | 3 | 301–587 | 270 |
| E02 | Essential deposit memory | [E01](logs/E01.json) | repaired | 3 | 302–459 | 265 |
| E03 | Relay closure across catalogues | [E03](logs/E03.json) | repaired | 3–5 | 378–506 | 270 |
| E04 | Gate joins | [E03](logs/E03.json) | repaired | 2 | 437–612 | 250 |
| E05 | Timed alias delivery | [E05](logs/E05.json) | repaired | 2–4 | 367–719 | 260 |
| E06 | Lexical filter cascade | [E05](logs/E05.json) | repaired | 3–5 | 165–201 | 270 |
| E07 | Tagged ledger elimination | [E07](logs/E07.json) | repaired | 2–4 | 184–301 | 270 |
| E08 | Latch certainty after forgetting | [E07](logs/E07.json) | repaired | 2 | 311–480 | 270 |
| E09 | Budgeted proof retrieval | [E09](logs/E09.json) | repaired | 3 | 280–536 | 270 |
| E10 | Modular fragment reconstruction | [E09](logs/E09.json) | repaired | 3 | 203–303 | 270 |

### E01 · Conditional custody witnesses

Qwen4 design 1. Retain its same-node seal/time join and redundant proofs. Fixed early positives and accidental filler matches biased the proposed set answer. Use two target seals, match same-node and in-window marginals by pair swaps, allow simultaneous scans explicitly, and count witnesses per seal as actual inputs.

* **Difficulty** — One to three candidate pairs per seal, windows 3 to 1, separate decoy scans.
* **Independent check** — Index sealed times by seal and node, then range-read from each opening. Compare every minimal scan pair and the entire key.

### E02 · Essential deposit memory

Qwen4 design 2. Retain contribution filter, strict threshold, finite logs and redundant proofs. I1 always passed the draft. Noise could be valid. Ask instead which minimal proofs need one marked deposit. Astra added subset sums, the four membership classes, and exhaustive proof annotation. Sample a proof class uniformly first.

* **Difficulty** — Two to four other confirmed deposits, larger thresholds, independent decoy budget.
* **Independent check** — Brute force every subset of the target item and test deletion of each member. Reconcile every minimal set with the reference and independently recompute gaps.

### E03 · Relay closure across catalogues

Qwen4 relay closure. Its query value was ignored and proof could be empty even without noise. Build two shuffled catalogues with one corroborated subject per attribute pair. Restore the inherited subject rule and require both sources.

* **Difficulty** — One to three relays per matching note. Extra notes use near-match attributes.
* **Independent check** — Propagate names outwards from origins, intersect the two independently resolved sets.

### E04 · Gate joins

Qwen4 gate join. Original could cite absent gates, ignored if_att, always chose the same payload and returned the first shuffled hit. Use the proposed conjunction, matched attributes and explicit ID priority. Add partial failures and no match.

* **Difficulty** — One to three requirements per branch of each payload. Off-query decoy rows.
* **Independent check** — Recover passing gate IDs by anti-joining failures and reduce admissible IDs in order.

### E05 · Timed alias delivery

Qwen4 signal propagation. Draft omitted the source code from rendering, ignored active times and guaranteed delivery. Enforce per-hop windows with competing code aliases, and retain all sufficient paths to either destination.

* **Difficulty** — Two to four successive clock ticks and extra transmissions for a different code.
* **Independent check** — Enumerate complete candidate paths backwards and check each edge independently.

### E06 · Lexical filter cascade

Qwen4 filter cascade. The shuffled reference skipped alternate rows by hidden flags and assumed equivalent operation orders. Use explicit ordered conditional prefix and suffix edits on a closed vocabulary. No expression evaluation. Record every minimal subsequence that would preserve the full result on this input.

* **Difficulty** — Three to five conditional edits. Extra near-match guards cannot fire.
* **Independent check** — Compile the four guarded edits into a permutation table. Enumerate omissions using bit masks and reject every non-minimal matching subset.

### E07 · Tagged ledger elimination

Qwen4 exclusion puzzle. Draft labelled true rows while treating them as prohibitions and did not enforce a permutation. Use explicit allow and deny clues. Infer the unmentioned fourth row by the proposed forced-slot rule.

* **Difficulty** — One to three tag alternatives in chained clues, with wrong-attribute evidence.
* **Independent check** — Test all 24 bijections, then drop each constraint and check loss of uniqueness.

### E08 · Latch certainty after forgetting

Qwen4 parity graph. Draft assigned XOR to every random edge irrespective of latent bits, permitting contradictory cycles. Derive same/opposite edges from one assignment. Ask if forgetting a marked memory removes the last proof.

* **Difficulty** — Two to four edges per path, additional untrusted records.
* **Independent check** — Verify three independent routes as binary equations. Test all consistent endpoint assignments after withholding the marked edge.

### E09 · Budgeted proof retrieval

Qwen4 directed proof, positive costs and lexicographic Dijkstra. Random extra edges could bypass the intended depth. Use fixed-depth paths with true dead ends and ask for the last token or a budget failure. Save every path and tie.

* **Difficulty** — Two to four links per complete proof plus dead ends.
* **Independent check** — Enumerate all complete source-to-target proofs and order by cost then ID tuple.

### E10 · Modular fragment reconstruction

Qwen4 modular key and two-bit message. Original index range activated at most one mask without noise and its planted pair could be inactive. Require one eligible mask per block and place cancelling pairs inside the selected set.

* **Difficulty** — Two to four blocks with optional cancellation, plus nonmatching fragments.
* **Independent check** — Partition by remainder, reconstruct by per-bit parity, and check every minimal index subset that preserves the observed message.

## Family F

[Generators and reference solvers](generators/F.py) · [Independent validators](validators/F.py)

| ID | Design | Qwen session | Review | Depth | State tokens | Flips |
|---|---|---|---|---:|---:|---:|
| F01 | As-of interval ledger | [F01](logs/F01.json) | repaired | 3 | 361–475 | 247 |
| F02 | Snapshot revision with stale tokens | [F01](logs/F01.json) | repaired | 3 | 304–517 | 270 |
| F03 | Witness ledger | [F03](logs/F03.json) | repaired | 3 | 321–657 | 257 |
| F04 | Abductive exclusion | [F03](logs/F03.json) | repaired | 3 | 433–720 | 256 |
| F05 | Support withdrawal | [F05](logs/F05.json) | repaired | 3 | 220–316 | 264 |
| F06 | Assumption switching | [F05](logs/F05.json) | repaired | 2–4 | 244–384 | 270 |
| F07 | Patch chronicle | [F07](logs/F07.json) | repaired | 3 | 235–437 | 249 |
| F08 | Repeated signed evidence | [F07](logs/F07.json) | repaired | 3 | 201–321 | 255 |
| F09 | Independent corroboration | [F09](logs/F09.json) | repaired | 3 | 269–423 | 254 |
| F10 | Delayed defeat and reinstatement | [F09](logs/F09.json) | repaired | 2 | 228–365 | 255 |

### F01 · As-of interval ledger

Qwen4 design A. Use the proposed longest-positive and newer-negative rule. Draft conflated a defeated positive with unknown, mixed 'known' with 'valid' and claimed ties unreachable. Distinguish negative-only and overriding negatives. Allow retrospective filings, exclude latest filing tick and fully order ties.

* **Difficulty** — One to three possible covering claims per sign plus unrelated predicates.
* **Independent check** — Materialize per-tick coverage and eliminate dominated assertions pairwise. Recompute the verdict directly from attacks on the positive winner.

### F02 · Snapshot revision with stale tokens

Qwen4 design B. Keep the five operations and token lifecycle. The draft formats a string as an integer, ignores high reports, and can revert invalid snapshots. Use well-nested restores, token history outside snapshots and four source-aware verdicts.

* **Difficulty** — Longer initial revision and deeper nesting, interspersed unrelated updates.
* **Independent check** — Assign freshness by first occurrence in the full stream, erase rolled-back spans and read surviving evidence backwards, without a forward belief machine.

### F03 · Witness ledger

Qwen4 weighted revision. The draft mixed rejection with retraction, exported tau=0 and let new distractor sources move the quorum. Keep all source weights in the denominator, fix the target to H1, and draw all statuses explicitly.

* **Difficulty** — Three to five sources with variable reliability and later distractor filings.
* **Independent check** — Replay filings and flags chronologically and expand sources into individual votes.

### F04 · Abductive exclusion

Qwen4 necessary-condition elimination. Original gave every condition an observation, making uncertainty unreachable. Allow unresolved and withdrawn records. Explicit conjunctions and exclusion priority replace the ambiguous tie convention.

* **Difficulty** — Two to four necessary predicates per cause plus later decoy observations.
* **Independent check** — Find undominated observations per condition and compare the target with the set of complete explanations by exhaustive case analysis.

### F05 · Support withdrawal

Keep Qwen4's least-addition then greatest-removal semantics, including cyclic support. Supply rules for ungrounded atoms omitted in the original noise branch. Uniformly select a two-atom projection before sampling legal support clauses.

* **Difficulty** — Additional intermediate atoms and possible cycles plus ungrounded decoy rules.
* **Independent check** — Intersect all closed supersets of the axioms. Union all internally supported subsets of the surviving initial closure. Check complete sets at both stages.

### F06 · Assumption switching

Keep Qwen4 guards, flips, and bitwise chain. Draft OR and XOR could leave the claimed ternary domain. Wrap 3 to 0 explicitly and remove unused derived fields. Ask for the final chain value, allowing inactive. Generate from a final regime so invalidation does not dominate.

* **Difficulty** — Two to four chained guarded inputs, more flips, irrelevant flags.
* **Independent check** — Derive flag states from parity and evaluate the ternary chain with explicit tables.

### F07 · Patch chronicle

Qwen4 patch replay. One current assertion per predicate made conflict impossible, and the draft changed input events. Use simultaneous pairs of assertions with separately patchable IDs. Superseded or withdrawn IDs cannot be corrected.

* **Difficulty** — One to three assertion batches, longer histories and irrelevant late corrections.
* **Independent check** — Select the final assertion batch directly. For each of its two IDs, any withdrawal dominates, otherwise take the last correction or original.

### F08 · Repeated signed evidence

Qwen4 signed evidence after corrections. Its three outcomes and single target item omitted repetition. Separate exact balance from weak net evidence. Astra added deduplication of a repeated delivery and explicit revision states. Sample verdicts uniformly.

* **Difficulty** — Two to four distinct claims, partial updates, repeated delivery and distractor claims.
* **Independent check** — Collapse delivery IDs before applying revised weights. Reconcile net and signed gross totals against the solver's duplicate subtraction.

### F09 · Independent corroboration

Qwen4 lineage-count windows. Fixed input tables made verdicts predictable by level and the solver counted future evidence. Vary the source map and supporting evidence, exclude future records and ask which of two claims crosses the threshold.

* **Difficulty** — Two to four observations per claim with duplicates and unrelated reports.
* **Independent check** — Enumerate all corroborating row pairs independently of the distinct-lineage count.

### F10 · Delayed defeat and reinstatement

Qwen4 delayed defeaters. Draft depended on shuffled order for ties and returned not-believed in the absence of any support. Fix support-before-defeat ties and distinguish reinstatement from uninterrupted support. Sample each status before events.

* **Difficulty** — Two to four supports and two to four potential defeaters with unrelated events.
* **Independent check** — Compare first and latest support against the latest matured defeat, independent of the reference event replay.
