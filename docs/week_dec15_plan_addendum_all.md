# Addendum to the week of 15 Dec plan, Part F: the "all" hypothesis in place of broad

Execution plan for Claude Code. Save it as `docs/week_dec15_plan_addendum_all.md` on branch `week-dec15`. Every rule of `docs/week_dec15_plan.md` §1 applies.

## 0. Purpose

**The idea.** Replace the broad reference ("The user wants to find a restaurant.") with **one hypothesis that contains every goal**. Then redo every earlier result that depends on the reference. Xuan's objection to broad was that it is hard to define in a new domain. An "all" hypothesis is defined in any domain the same way: list every value.

**What can change and what cannot.** P-B1 showed that a reference which does not depend on h leaves the teacher's continuous posterior unchanged, to 1e-14. So the following are **not rerun**, because they are identical by construction:
- the teacher's continuous posterior
- the size principle
- the contradiction gap
- mean log P(G)
- the continuous negation results

What depends on the reference, and is redone here:
1. **The teacher's binned results:** bin changes under typos and fillers, binned flips under paraphrase and hypothesis rewording, ties, and binned negation.
2. **The students**, whose training target is centered by the reference.

**Broad stays as a hypothesis.** `broad|impl` remains in `claim1.posterior_classes`, where it is part of the size-principle test (G against broad). Only its role as the **reference** changes.

**Before Part F.** If not yet done, record in `docs/week_dec15_decisions.md` that the user changed §5.3's choice from none + aug on to **chat + aug on**. The reason: the rule's flip score left out hypothesis rewording (none flips 16–18%, chat 8%) and negation (13% against 29%). Part D2 uses chat and does not wait for Part F. CLIPS has no cheap form of "all" (VH has 222 commands), so Part F is restaurant only.

## F1. The "all" reference [Frozen]

**Text, in format F's hypothesis slot:**

> The user wants to find a restaurant. The restaurant could serve any of these foods: {foods}. It could be in the centre, north, south, east or west of town, and it could be cheap, moderately priced or expensive.

**{foods}:**
- Every value of B2's food pool, `food_pool(load_goals(raw))`, in alphabetical order.
- Joined with ", " and with ", or " before the last.
- Report the pool's size and the text's length in Qwen3 tokens.

**Scoring** (`qwen3_base`·F). Add `all` as a reference key alongside `chat` and `help`.
- **`sim-score --parts refscore --refs all`:** the same sequences as B1:
  - the 29,619 matched samples
  - the 235 human turns
  - the 2,854 groups, each co-batched with its `S_orig`
- **`sim-score --parts negscore --refs all`:** adds `all` to every negation unit's reference rows. `qwen3_base` only; the other models' reference rows are not used.
- **Pool statistics:** `dec_refs.reference_stats` over the 29,619 samples gives H, σ and the clip, as for chat.

## F2. Does the text behave like "every goal"? (CPU)

The exact version of "every goal in one hypothesis" is the average likelihood over the goals: S_avg(u) = −log mean_h exp(−S(u | h)). Your existing scores give it without new GPU work:
1. **For each of the 235 human turns,** compute S_avg over the item's `posterior_classes` hypotheses. Report against S(u | ref) across the turns, for ref = `all`, `broad`, `chat`:
   - the Spearman correlation
   - the Pearson correlation
   - the mean of S(u | ref) − S_avg(u)
2. **For the samples that have cross pairs,** do the same with S_avg taken over the sample's own text and its cross-scored texts.

## F3. The teacher's binned results with "all" (CPU)

- **`dec-refs`, with `all` added** to the references: everything B3 reports.
  - noise cancellation
  - bin agreement and flips, at w = 1 and continuous, under every Part A kind and hypothesis rewording
  - size principle kept, contradiction log BF, mean log P(G), bin occupancy
  - the binned negation rows
- **`dec-binning --ref all`:** the full bin-width sweep (A1) with all's H and σ, including the tie share and the flip decomposition at w = 1. The bin width in nats depends on the reference's σ, so ties can change.

## F4. Students trained on "all"

**Runs.** R-mlp with `--ref all`, augmentation off and on, seeds 20261124 and 20261216: **4 runs**. Everything else is as C2.

**Evaluation**
- Exactly as C3: human pairs, every Part A kind, `para1`/`para2`, hypothesis rewording, and the B2 negation set.
- `dec-grid` adds the two `all` cells to `metrics_c.json`. It must not change §5.3's recorded choice.
- `dec-outliers` on `all` off, seed 20261124, gives A2's audit for it, to compare with broad's (32% of the top 50 above the clip).

## Predictions

- **P-F1 (code check; must hold).** Under `all`, the teacher's continuous posteriors equal broad's: max |Δ log P| < 1e-6 per item.
- **P-F2.** `all` cancels at least as much utterance-only variance as broad: Var(s)/Var(S) ≤ 0.091.
- **P-F3.** S(u | all) tracks the exact average S_avg(u) better than broad does: a higher Spearman correlation over the 235 turns, and at least 0.9.
- **P-F4.** One typo moves a pair to another bin (w = 1) at most 2 points more often than under broad, whose rate is 10.5%.
- **P-F5.** The `all` students match the broad students within the plan's noise floor, cell by cell (off against off, on against on):
  - every flip rate: `para1`, `typo1`, `typo2`, `fill2`, hypothesis rewording
  - negation respected
  - size principle kept ≥ 1.2, contradiction log BF ≥ 5.5

**Decision [Frozen].** If P-F1, P-F2, P-F4 and P-F5 pass, `all` replaces broad as the restaurant reference from now on. It is no worse, and it is defined by enumeration in any domain. If not, broad stays. Record the decision either way.

## Report

Write `docs/week_dec15_results/part_f.md`, containing:
- one table, broad | all | chat:
  - the teacher's binned results (F3)
  - the F2 correlations
  - the four student cells, seed means with spreads
- the prediction scorecard and the decision
- every deviation

Add one line on Part F to `slack_update_2.md`. Write `metrics_f.json` and `manifest_f.json`. Commit and push.

## Cost and order

| Job | Rough H100-hours |
|---|---|
| F1 refscore, ~32,700 sequences, each ~300 tokens longer than chat's | 0.5–0.7 |
| F1 negscore with `all` | < 0.1 |
| F4 four student runs (aug on ~55 min, off ~40 min, whole H100) | ~3.2 |
| **Total** | **about 4** |

Order:
1. F1 first.
2. Then F2 and F3 on CPU, while F4's runs share the two GPUs with Part D2's.

Tests:
- The `all` text is built from the pool in alphabetical order, with ", or " before the last food.
- `--ref all` routes exactly like `--ref chat`.
- P-F1 holds on a small fixture.

## Commands

```
python -m robust_likelihood.multiwoz sim-score --model qwen3_base --parts refscore,negscore --refs all   # F1
python -m robust_likelihood.multiwoz dec-refs --refs none,broad,chat,help,all                           # F2, F3
python -m robust_likelihood.multiwoz dec-binning --ref all                                              # F3
python -m robust_likelihood.multiwoz student-train --run R-mlp --ref all --aug off --seed 20261124      # F4, ×4
python -m robust_likelihood.multiwoz student-eval --runs <4 runs> --negation data/multiwoz/derived/neg_units.jsonl --name metrics_f
python -m robust_likelihood.multiwoz dec-grid
python -m robust_likelihood.multiwoz dec-outliers --runs <all off, 20261124>
```