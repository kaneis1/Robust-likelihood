# Week of 4 Jan, Part A: hotel, train and taxi (STOP 2)

Plan: `docs/week_jan04_plan.md` Part A. Decisions: `docs/week_jan04_decisions.md` (Part A sections). Full
table with intervals: `part_a_table.md`; numbers: `metrics_a5.json`; figure 2 (8B and 0.6B only until
Part C adds `ALL6`): `fig2_slot_cost.png`.

## Counts

| | hotel | train | taxi | Plan (Appendix A) |
|---|---|---|---|---|
| Clean items | 233 | 345 | 434 | 233 / 345 / 434 |
| Probe items (drawn) | 233 | 235 | 235 | all / 235 / 235 |
| Probe rows | 1,599 | 1,871 | 1,643 | 1,599 / ~1,870 / ~1,640 |
| Mismatched named slot (all clean / probe) | 3 / 3 | 20 / 10 | 56 / 21 | 3 / 20 / 56 |
| Name one slot, omit another | 200 | 311 | 373 | 200 / 311 / 373 |
| Few-shot candidates | **434** | 1,101 | 325 (own items) | **309** / 1,101 / 0 |
| typo1 / fill1 valid | 233 / 233 | 235 / 235 | 234 / 235 | |
| para1 (qwen25_inst, first kept of 4) | 185 | 178 | 183 | |
| para1 changing only case or punctuation | 18 (10%) | 41 (23%) | 69 (38%) | (CLIPS 61%) |
| Negation units | 694 | 385 | 222 | |
| Turns naming every constrained slot | 17 (7%) | 7 (3%) | 2 (1%) | (restaurant 106, 45%) |

Restaurant is rescored by the same code (235 items, 1,415 rows, its Claude para1 on 229 items).

## Timings (H100 MIG slice, bf16)

| Job | Slurm | Wall time | Throughput |
|---|---|---|---|
| Smoke (para + score, 3 items per domain) | 1474515-6 | 0:40 + 1:16 | |
| domain-para, qwen25_inst, 2,812 draws | 1474547 | 1:25 | 52-61 draws/s |
| domain-score qwen3_base, 62,278 sequences | 1474548 | 38:29 | 24-34 seq/s |
| domain-score qwen3_06_base, 62,278 sequences | 1474549 | 8:47 | 112-159 seq/s |

About 0.85 GPU-hours for Part A, against the plan's 0.5 (the negation units are 37,000 of the 62,000
sequences). No boundary failures; both scoring runs at commit `a99c9dc`, clean.

## A5 table (all items; 95% item-bootstrap intervals in `part_a_table.md`)

| Domain | Model | Top-1 on G | Mean log P(G) | Contra log BF | Flip typo1 | Flip fill1 | Flip para1 | Median cost of a named slot |
|---|---|---|---|---|---|---|---|---|
| restaurant | 8B | 45% | -1.40 | 5.79 | 4% | 4% | 5% | 4.77 |
| restaurant | 0.6B | 49% | -1.19 | 4.74 | 10% | 5% | 13% | 3.79 |
| hotel | 8B | 14% | -1.80 | 2.91 | 16% | 15% | 17% | 2.69 |
| hotel | 0.6B | 15% | -2.02 | 3.40 | 16% | 9% | 17% | 2.77 |
| train | 8B | 10% | -1.93 | 8.26 | 23% | 18% | 25% | 3.79 |
| train | 0.6B | 7% | -2.02 | 9.31 | 16% | 17% | 21% | 4.74 |
| taxi | 8B | 14% | -1.85 | 18.66 | 16% | 20% | 19% | 16.16 |
| taxi | 0.6B | 15% | -1.92 | 20.02 | 21% | 12% | 23% | 17.89 |

Without the mismatched items nothing moves by more than a point or 0.1 nats (except taxi's contradiction BF,
+0.5). The rescored restaurant numbers match the December baselines closely (top-1 44% and 47% then).

## What it says

- **Every domain is informative in the size-principle sense.** Removing a named slot costs the 8B 1.9 to
  19 nats (median), every interval above 0, every slot (P-A1 holds). Taxi places cost 17-19 nats because a
  restaurant or college name is many unlikely tokens; train stations cost about 3 (13 of them, one end always
  Cambridge). Hotel `size_kept` is 0.66 (named) and 1.13 (omitted) for the 8B, 0.69 and 1.64 for the 0.6B.
- **Top-1 on G is not a useful goal-inference score in these domains.** Few turns name every constrained slot
  (7% / 3% / 1%). On those, G wins 86-100% for both models. On the rest, the winner is almost always a minus:X
  that drops a slot the turn leaves out, which is what the size principle predicts. So low top-1 here reflects
  how the corpus turns are written, not a failure of the scorer. For Part C, top-1 should be read with that
  ceiling in mind (or against the hypothesis of the named slots; not in the plan, see the question below).
- **The untrained 0.6B matches the 8B on goal inference again.** Top-1 differences are -2, +3 and -1 points
  (P-A2 holds in all three domains); mean log P(G) is 0.07-0.22 nats better for the 8B. As the plan says, goal
  inference does not show what training adds; robustness, agreement with the teacher and cost must.
- **Robustness is much worse than in restaurant.** Argmax flips 15-25% for the 8B against 4-5%. A third to a
  half of these flips are swaps between two hypotheses that both drop an omitted slot (near-ties the size
  principle cannot break); the rest (7-12%) still exceed restaurant's 3%. para1 flips here come from
  qwen25_inst, restaurant's from Claude: compare within a domain only.
- **Negation is mostly not respected.** Places: 0% for both models in train and taxi (every negated place
  raises B+X, a pure mention effect). Hotel parking 8%, internet 23% (contrast B), stars 32%, area 16%; only
  price range is respected (87%, as restaurant's 99%). P-A3 holds (0% against 16% pooled), but only because the
  places are at the floor; the needs are poor too. Affirmations are respected 98-100% everywhere.
- **The contradiction control works**, weakest in hotel (2.9 nats: changing stars or a yes/no need moves few
  tokens) and strongest in taxi (18.7).

## Predictions

| | Statement | Result |
|---|---|---|
| P-A1 | Removing a named slot costs `qwen3_base` > 0 nats (median, interval above 0), every slot, all three domains | **Holds**; smallest hotel pricerange 1.87 [1.24, 2.25] |
| P-A2 | Untrained 0.6B within 5 points of 8B on top-1 in at least two domains | **Holds** in all three (-2, +3, -1 points) |
| P-A3 | `qwen3_base` respects negation less for places than for hotel parking and internet | **Holds** (0% against 16%), with the caveat above |
