# Week of 15 Dec: decisions

The plan is `docs/week_dec15_plan.md`. Changes to **[Frozen]** items are recorded here with the reason,
and only after the user agrees. Interpretations of points the plan leaves open are recorded too, so the
analysis can be audited.

## Environment and checks

- Branch `week-dec15` from `origin/clips-small-lm` (`4a26217`), upstream unset so nothing is pushed to
  `clips-small-lm` by accident. An untracked copy of `docs/clips_small_lm_plan.md` blocked the checkout;
  it equals the tracked file except for line endings and was moved aside.
- **Part 0.** The four CLIPS tests the plan names now skip without `external/CLIPS.jl`, and so does a
  fifth, `test_score_noplanner_on_a_tiny_model`. It also builds from the clone, and it fails wherever
  torch is installed (the plan's local count assumed no torch). Locally torch is installed:
  291 passed, 8 skipped (before: 291 passed, 5 failed, 3 skipped).
- The cluster was unreachable at first (port 22 timed out on `sjump` and `xlogin`); the NUS VPN fixes the
  network. The jump host asks for a password, so jobs go through a control socket the user opens.

## Part A interpretations (fixed before any result)

### A1

- **Seeds.** New randomness (the 20 offsets per width, the bootstrap) uses 20261215. Hypothesis
  rewording's 50 posterior draws per item keep claim1's own seed (20261124, as `wk_analyze` called
  `claim1.posterior`). The draws are part of that metric's definition, so w = 1 reproduces cent1B:6bins.
- **w = 1 reproduces cent1B:6bins exactly** (`metrics_a1.json` `reproduction`, every row to 1e-12):
  occupancy, bin agreement under para1 and para2, the bin-change rate under typo1, typo2, fill1, fill2,
  and the hypothesis-rewording argmax flip rate (16.18%).
- **Pairs.** para1 and para2 compare the original turn (Phase 2 human score) with the Phase 2 urewrite
  score, as last week's bin agreement did. typo1, typo2, fill1, fill2 compare the co-batched original
  with the unit. Hypothesis rewording uses claim1's posterior draws for flips, and every (original,
  reworded) text pair for bin agreement.
- **Random offsets.** Each width's edge set is shifted as a whole by u ~ U(0, w); the centres follow
  the shifted edges, outer centres half a width beyond the outer edges.
- **Flip decomposition (w = 1).** With A and B the top sets before and after a flip:
  - *edge*: one top hypothesis before and one after, a different one;
  - *tie*: a tie before or after, and A and B overlap (a tie formed or broken);
  - *both*: a tie before or after, and A and B are disjoint.

  A flip always needs some hypothesis of A ∪ B to change bin, so every binned flip crosses an edge. The
  split separates ties from clean swaps. Shares are of the TV-weighted flip mass, with counts next to
  them. "Small shift" is a flip where every class's |ΔT| < 0.25.
- **Edge-crossing check.** Next to the plan's prediction, mean min(1, |ΔT|/w), the exact expectation
  with the finite edge set is reported (`exact_finite_edges`). Pairs beyond ±2 cannot cross the finite
  set, so the plan's form slightly over-predicts. P-A2 reads the plan's form.
- **Accuracy** is on the clean pairs over `posterior_classes`, as `wk_student_eval.inference` computes it.

### A2

- The residual is T̂ − T with the teacher's **unclipped** T. For C-mlp, T̂ is the expected bin centre.
- **Tags**, as `dec_outliers.py` documents them:
  - *held-out food*: the item's gold goal names a held-out food (last week's unseen-food items).
  - *long*: Qwen3 tokens of the turn (Phase 2 `tokens_scored`) at or above the 75th percentile of the
    2,355 pairs (20 tokens).
  - *named slots*: one tag per count (`named:0` … `named:3`).
  - *natural typo*: a word of 3+ letters outside `typo_lexicon.txt`, or a misspelling of "restaurant"
    (`wk_units.MISSPELLED`). The lexicon contains those misspellings because they occur in 2+ MultiWOZ
    dialogues. On the 235 turns this finds exactly last week's six items (62 pairs).
  - *far from samples*: S(x | h) outside the inclusive 1st–99th percentile of h's own uncut samples.
- **Who is wrong.** OSim-8B-Mid's and UserLM-8B's centered T come from their own Phase 2 runs with
  their own pool statistics (cent, 463 texts, uniform weights).
- **Enrichment interval.** Item bootstrap, 2,000 replicates, seed 20261215. The top-50 set stays fixed;
  each replicate reweights the pairs by their item's draw count.
- **Figure 2's "main tag"**: the pair's tag with the largest enrichment ratio above 1 among R-mlp's
  top 50.
