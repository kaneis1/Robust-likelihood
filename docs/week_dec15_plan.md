# Plan, week of 15 Dec: why bins hurt, student outliers, a null reference, augmentation instead of centering, and a second domain

Execution plan for Claude Code, repository `kaneis1/Robust-likelihood`. Save it as `docs/week_dec15_plan.md`.

## 0. Purpose

This week answers what Xuan raised on 30 Nov, in order of cost:

| Part | Xuan's point (30 Nov) | What this week delivers | Compute |
|---|---|---|---|
| **A** | "Why does binning make it less robust? Maybe 6 bins is too many." / "Look at the student's outliers." | A bin-width sweep on the saved teacher scores, and an audit of the 50 worst student–teacher pairs | CPU |
| **B** | Subtracting the "broad" goal is hard to define across domains and may break on negations. Try a generic null such as "the user is just chatting." | A null reference scored for every saved sample, and a negation test set with affirmation controls | ~0.5 GPU-h |
| **C** | Instead of centering, train the estimator so a typo or paraphrase u′ gets the clean u's score. | A 3 × 2 student grid (reference: none, broad, null × augmentation: off, on), with two seeds | ~7 GPU-h |
| **D** | "Add a second domain, and train across multiple domains." Evaluation candidates include intent from simple orders. | CLIPS's two domains (simple orders, with human judgments) added as domains 2 and 3. Students trained on all three and leave-one-domain-out. | ~6.5 GPU-h |
| **E** | Send updates over Slack through December. | Two short Slack drafts: one after A–B, one at the end | none |

**One fact frames Parts B and C.** A reference that does not depend on h, such as broad, a null, or no reference at all, shifts every hypothesis's score for an utterance by the same amount. So for the teacher's *continuous* score, every reference gives the same posterior as raw 8B log-likelihood. The reference matters in only two places:
1. **The bins:** which pairs cross an edge.
2. **The student:** what it has to learn. Without a reference, it must also learn the utterance-only part of the surprisal. That part is length and typos, about 14 nats per typo.

Parts B and C test exactly those two places. Check this fact in B3 as a sanity test (P-B1).

**Out of scope this week:**
- The 675-dialogue replication and few-shot controls (`docs/robustness_plan.md`).
- Multi-turn scoring (`docs/goal_inference_plan.md`).
- Theory-of-mind benchmarks, and the paper Xuan mentioned (name unclear; ask her).
- Soft labels / score matching, a user-model backbone, unclipped targets.

## 1. Rules

- Work on branch `week-dec15`, started from `origin/clips-small-lm` (`4a26217`). That branch already holds the week of 24 Nov and the CLIPS work.
- **Part 0, first commit:** make the four CLIPS tests that need `external/CLIPS.jl` skip when it is absent, as the other optional tests do. They are:
  - `test_true_goal_index_reads_the_label_when_two_goals_tie`
  - `test_noplanner_grid_matches_the_pddl_problem_and_follows_the_plan`
  - `test_noplanner_build_writes_four_goal_prompts_per_instruction`
  - `test_run_noplanner_reads_the_true_goal_posterior`

  Today's local result is 279 passed, 4 failed, 16 skipped (no torch). After the fix, expect 279 passed, 20 skipped, or the cluster's equivalent.
- **Reuse the existing modules:** `lmcore.py`, `sim.py`, `sim_score.py`, `typv0.py`, `claim1.py`, `perturb.py`, `wk_student*.py`, `clips/*.py`. Don't change their behavior; add parameters whose defaults keep it. The existing runs must reproduce:
  - `student-eval` on the three existing runs gives the same `metrics_d.json`, to the last digit.
- **Keep every metric's existing definition:** |Δ log BF| over `claim1.bf_pairs`, posterior flips, bin agreement, size principle kept, contradiction log BF, mean log P(G), top-1 with 1/k tie credit.
- **Every Δ is against an original scored in the same batch.** bf16 batch layout moves a score by up to 0.5 nats.
- **Same rules as the earlier plans:**
  - Preserve CRLF.
  - Stdlib first; heavy dependencies as lazy optional extras.
  - Keys only via `keys.py`; never print, log or commit a key. This plan makes no API calls.
  - `python -m pytest` and one commit per part.
  - **[Frozen]** items change only via `docs/week_dec15_decisions.md` plus asking the user.
  - Counts that differ from Appendix A are reported at the next STOP, not fixed by changing a rule.
- **Seeds:** 20261215 for everything new, except training. Training seed 1 stays 20261124, so the existing R-mlp run is one cell of the grid; training seed 2 is 20261216. Bootstrap 2,000 replicates over items (MultiWOZ), problems (CLIPS Table 1) or instructions (CLIPS robustness).
- **STOP and ask the user at three points.** If the user has said "run everything", log each STOP in the decisions file with its numbers and go on.
  1. Before the first GPU jobs (B1, B2, C1 paraphrases), with counts and smoke-run timings.
  2. Before the 11 Part C training runs, with the measured step time.
  3. After Part C: freeze Part D's configuration by the rule in §5.3, then submit Part D.
- Teacher throughout: `qwen3_base` (Qwen3-8B-Base) with format F (MultiWOZ), and CLIPS's own few-shot prompts for `qwen3_8b` (CLIPS). The two are the same model.

## 2. Part A: why bins hurt, and the student's outliers (CPU only)

### A1. Bin-width sweep on the saved teacher scores

**Inputs**
- `qwen3_base`'s Phase 2 run (human pairs, hypothesis rewording).
- Its week-of-24-Nov `uperturb` run (`typo1`, `typo2`, `fill1`, `fill2`).
- `urewrite` (`para1`, `para2`).

The statistic is cent1B's: the centered s, global T with H = −9.259, σ = 5.914.

**Bins [Frozen].** Width w in T units, w ∈ {3, 2, 1, 0.5, 0.25, 0.1}:
- Edges at every integer multiple of w with |k·w| ≤ 2.
- Outer bins open.
- Bin centre = midpoint. The outer centres are ±(2 + w/2), or ±(edge + w/2) when the last edge is below 2.
- w = 1 reproduces cent1B:6bins exactly; check this against `metrics_abc.json`.
- Also report the continuous score (w → 0).

**Random-offset control.** Repeat every w ≤ 1 with all edges shifted by an offset drawn uniformly from (0, w). Use 20 seeded offsets and average. This separates *where* the edges fall from *how wide* the bins are.

**Metrics per w and per kind** (`para1`, `para2`, `typo1`, `typo2`, `fill1`, `fill2`, hypothesis rewording):
- **Flip rate.** With ties, the top hypothesis is a uniform distribution over the top set. A flip is the total-variation distance between that distribution before and after the edit. This equals the existing 0/1 flip when there is no tie. Also report the existing flip definition.
- **Accuracy:** mean log P(G) and top-1 with 1/k credit, on clean pairs.
- **Tie share:** the share of items whose top set has two or more hypotheses.
- **Bin agreement**, clean against edited.
- **Edge-crossing check.** For each pair, the random-offset model predicts a bin change with probability min(1, |ΔT|/w). Compare the predicted and observed bin-change rate per w.

**Flip decomposition at w = 1** (`para1`, `typo1`, hypothesis rewording). Classify each flip as:
- (i) tie-related: the top set has two or more hypotheses before or after the edit
- (ii) edge-crossing: a single top hypothesis changed because some hypothesis's T crossed an edge
- (iii) both

Also report the share of flips where every hypothesis's continuous T moved by less than 0.25 (about 1.5 nats). These are small shifts that the edges amplified.

**Predictions**
- **P-A1.** Under `para1` and under hypothesis rewording, no binned w dominates the continuous score. That is, no w has both a lower flip rate *and* a higher mean log P(G). (If confirmed, the answer to Xuan is: 6 bins is too few, not too many. Wider bins trade accuracy for ties.)
- **P-A2.** For w ≤ 1, the observed bin-change rate is within 3 points of the edge-crossing prediction.
- **P-A3.** At w = 1, at least half of `para1` flips come from shifts under 0.25 in T.

### A2. Student outlier audit

**Inputs.** The three existing students: `R-lin`, `R-mlp`, `C-mlp` (`predictions.jsonl`), on the 2,355 clean human pairs.

**Steps**
1. Compute the residual T̂ − T. For C-mlp, use the expected bin centre.
2. Take the top 50 pairs by |residual| per student. Report the pairwise overlap of the three top-50 sets (Jaccard).
3. Tag every pair. The tags are not mutually exclusive:
   - teacher T above the clip (2.07) or below it (−2.53)
   - held-out food
   - hypothesis class: G, minus:X, broad, ctrl:contra
   - utterance length in tokens (top quartile)
   - number of named slots
   - a negation word (`clips.perturb.NEGATIONS`)
   - a natural typo
   - mentions another domain (hotel, train, taxi, attraction)
   - **far from the training samples:** the human utterance's teacher S(x | h) lies outside the 1st–99th percentile of h's own 64 samples
4. Report each tag's share among the top 50 against its share among all 2,355 pairs (enrichment ratio, bootstrap interval).
5. **Who is wrong?** For each top-50 pair, compute OSim-8B-Mid's and UserLM's own centered T on the same pair. Each model uses its own pool statistics, from the simulator study's Phase 2 runs. If the student is closer to both other models than the teacher is, mark the pair "teacher idiosyncratic".
6. Write 10 worked examples into the report: text, h, T, T̂, the other models' T, tags. Choose the 10 largest |residual| of R-mlp, plus any tag with enrichment ≥ 2 that the 10 miss.

**Predictions**
- **P-A4.** At least 25% of R-mlp's top 50 have the teacher's T above the clip. The R students cannot exceed 2.07.
- **P-A5.** The three students' top-50 sets overlap with Jaccard ≥ 0.4 pairwise. That would mean the outliers come from the data, not the head.

**Commit, then write `slack_update_1.md` after Part B** (§7).

## 3. Part B: a null reference and negations

### B1. References scored [Frozen texts]

| Key | Text, in format F's hypothesis slot | Role |
|---|---|---|
| `broad` | "The user wants to find a restaurant." (existing `broad\|impl`; already scored) | current reference |
| `chat` | "The user is just chatting and does not want to find anything." | Xuan's null; **the null used in Parts C–D** |
| `help` | "The user wants help with something." | sensitivity only |

**New `sim-score` part `refscore` for `qwen3_base`·F.** It scores `chat` and `help` for:
- every saved Phase 2 sample of the 463 clean texts (64 each)
- the 235 human first turns
- every week-of-24-Nov unit (`uperturb` kinds, `urewrite` `para1`/`para2`)
- the B2 negation units

Each original is co-batched with its units, as `uperturb` does. Hypothesis rewording changes h, not u, so it needs no new reference scores.

**Per-domain pooling [Frozen].** Each reference has its own H and σ: the cent pool statistics over the domain's clean texts, with uniform weights (`typv0.pool_stats`). Here the domain is restaurant, 463 texts. Clip bounds are that reference's pooled 0.5% and 99.5% quantiles of T. The no-reference variant (`none`) is glob: T = (S − H)/σ, pooled the same way.

### B2. Negation set [Frozen rules]

**Units**
- Built from each clean item and each slot the turn does not name (`slot_status` = `omitted`): area 97, food 91, pricerange 84 → 272 (item, slot) pairs.
- **X**, the value to negate, is drawn per (item, slot), seeded from the slot's pool. The pool excludes the gold goal's value for that slot, if the goal constrains it. This keeps every negation true of the user.
- **U** = the turn, with a period added if it ends without `.!?`, then a space and one sentence:

| Slot | affirm (control) | negate-1 | negate-2 |
|---|---|---|---|
| food | "I'd like {X} food." | "I don't want {X} food." | "Anything but {X} food, please." |
| area | "In the {X}, please." | "Not in the {X}, though." | "Anywhere except the {X}." |
| pricerange | "Something {X′}, please." | "Nothing {X′}, please." | "I don't want anything {X′}." |

  X′ is `hypotheses.PRICE[X]` (cheap, moderately priced, expensive).

**Hypotheses per (item, slot)**, all in `hypotheses.base` wording:
- **B**: the slots the turn names
- **B + slot=X**
- **B + slot=Y** for every other value:
  - area: 4 other values
  - pricerange: 2 other values
  - food: 6, seeded from the pool minus X; if the gold goal constrains food, its value replaces the sixth draw when it is not drawn
- Each hypothesis is scored with the clean turn, the affirm variant, and both negate variants.

**Scorers**
- Raw log-likelihood from `qwen3_base`, `qwen3_06_base` and `osim_mid`.
- The teacher's binned and continuous T under `broad`, `chat` and `none`.
- Every student: the three existing ones and all of Part C's.

**Metrics.** Let gap(v) = score(B+X) − mean over Y of score(B+Y), for variant v.
- Δ_neg = gap(negate) − gap(clean)
- Δ_aff = gap(affirm) − gap(clean)
- **Negation respected:** the share of units with Δ_neg < 0.
- **Mention bias:** the share with Δ_neg > 0.
- **Affirmation respected:** the share with Δ_aff > 0.
- Median Δ in nats, with item-bootstrap intervals.
- Also report the share of negate units where B+X ranks last among the {B+slot=v}.

### B3. References compared on the teacher (CPU, after B1)

For `none`, `broad`, `chat`, `help`, compute:
- **Noise cancellation:** Var(s) / Var(S) over the 29,632 matched samples, where s = S(x|h) − S(x|ref). Also the correlation of S(x|h) with S(x|ref) across samples.
- **At w = 1 and continuous:**
  - bin agreement and flips under every Part A kind and hypothesis rewording
  - size principle kept
  - contradiction log BF
  - mean log P(G)
- Each reference's occupancy of the six bins for human pairs.

**Predictions**
- **P-B1 (code check; must hold).** The continuous posteriors under `none`, `broad`, `chat` and `help` are identical: max |Δ log P| < 1e-6 per item. If this fails, there is a bug; fix it before going on.
- **P-B2.** `broad` cancels more utterance-only variance than `chat`, and `chat` more than `none`: Var ratio broad < chat < 1.
- **P-B3.** Under `typo1` at w = 1, `chat`'s bin-change rate is within 5 points of `broad`'s (10%). Under `none` (= glob1B) it is 69%.
- **P-B4.** `qwen3_base` respects negation in ≥ 90% of units and affirmation in ≥ 90%.
- **P-B5.** The three existing students respect negation in fewer units than their teacher, by at least 10 points. The synthetic samples rarely negate.

## 4. Part C: augmentation instead of centering

### C1. Augmented copies of the training samples [Frozen]

Every usable Phase 2 sample x (matched and cross pairs share x) gets up to five variants:

| Kind | How | Leakage control |
|---|---|---|
| `typo1`, `typo2` | `perturb.apply_op` on 1 or 2 different words of ≥ 3 letters, numbers excluded, slot words **allowed**. Seed `unit_seed(20261215, text, sample, kind)` | Same noise model as the test typos, but on synthetic samples, never on human turns |
| `fill1` | one sentence from the training bank below, at the start or end (seeded) | The training bank is disjoint from both test banks (`multiwoz.perturb` and `clips.perturb`) |
| `fill2` | one opener at the start, one thanks at the end | as above |
| `para` | `qwen25_inst` (Qwen2.5-7B-Instruct, pinned revision), chat template, temperature 0.7, top_p 1, max 96 new tokens, prompt below | The test paraphrases came from Claude; a different paraphraser avoids learning its style |

**Training filler bank [Frozen]**
- openers: "Morning!", "Hello again.", "Okay, so."
- lead-ins: "Hoping you can help.", "One more thing.", "Let me think."
- thanks: "Much appreciated.", "Thanks a lot.", "Many thanks."
- closings: "Bye for now.", "That's all for now.", "Talk soon."

`fill1` draws one sentence from all 12 at random (openers and lead-ins go at the start, thanks and closings at the end).

**Paraphrase prompt [Frozen]:** "Rewrite this message so it means exactly the same thing, the way a real user might type it. Keep every detail and every statement of no preference, and add nothing. Reply with the rewritten text only.\n\n{x}"

**Paraphrase check.** Keep a paraphrase only if:
- it is non-empty
- it differs from x
- `semantic.py`'s regex slot tuple equals x's

Report the keep rate. Kept paraphrases go to `data/multiwoz/derived/aug_para.jsonl`. The other kinds are regenerated from the seed and are not committed.

### C2. The grid

**What every run shares.** R-mlp, `SETTINGS` unchanged:
- LoRA r 16, alpha 32, lr 2e-4 / 1e-3, batch 64, 2 epochs, bf16, max 256 tokens.
- The same split: held-out foods and 5% validation.
- The same number of steps.

**What varies**
- **Target:** T under reference `none`, `broad` or `chat`, with that reference's H, σ and clip (B1).
- **Augmentation `aug=on`:** each time a pair (x, h) is drawn, x is replaced with probability 0.5 by one of its valid variants, chosen uniformly. The target stays T(x, h) of the clean x, as Xuan proposed. Validation pairs are never augmented. Also report the validation loss on augmented validation pairs.

| | none | broad | chat |
|---|---|---|---|
| aug off | seeds 1, 2 | seed 1 = the existing `20261125T231020Z-student-R-mlp`; seed 2 new | seeds 1, 2 |
| aug on | seeds 1, 2 | seeds 1, 2 | seeds 1, 2 |

That is 11 new runs (seed 1 = 20261124, as the existing run; seed 2 = 20261216). New CLI flags on `student-train`: `--ref {none,broad,chat}`, `--aug {off,on}`, `--seed N`. Defaults reproduce the existing run.

### C3. Evaluation

Run `student-eval` for every run, on:
- the 2,355 clean human pairs
- every Part A kind, `para1`/`para2`, hypothesis rewording
- the B2 negation set

The primary score is continuous: −(H_ref + σ_ref · T̂). Its bins are reported too.

Report for each cell, the mean of the two seeds and the seed spread:
- Spearman with its own teacher
- size principle kept
- contradiction log BF
- mean log P(G)
- flips and |Δ log BF| under `para1`, `typo1`, `typo2`, `fill2`, hypothesis rewording
- negation and affirmation respected

**Noise floor [Frozen].** A difference between two cells counts only if it is larger than both:
- the larger of the two cells' seed spreads
- 0.5 points (flip rates) or 0.02 (Spearman)

**Predictions**
- **P-C1 (Xuan's proposal).** `none`+aug matches `broad`+no-aug:
  - on each of `para1`, `typo1`, `fill2`, its flip rate is no more than 1 point above
  - its size principle kept is ≥ 1.0
  - its contradiction log BF is ≥ 5 nats
- **P-C2.** Without augmentation, the reference matters: `none`'s `typo1` flip rate is ≥ 2 points above `broad`'s.
- **P-C3.** Augmentation lowers the `typo1` flip rate under every reference by ≥ 1 point, and changes clean Spearman by < 0.02.
- **P-C4.** `chat`+no-aug is within 1 point of `broad`+no-aug on every flip rate.
- **P-C5.** No cell changes the negation-respected share by more than 5 points from `broad`+no-aug. The augmentations add no negations.

## 5. Part D: CLIPS as domains 2 and 3

CLIPS gives two domains of simple orders (Doors, Keys & Gems and VirtualHome), human goal judgments for mDKG, and an inference pipeline we can already replay without Julia.

### D1. Hypotheses and the teacher's data

**Hypotheses.** The hypotheses are CLIPS's pragmatic commands:
- mDKG: 47 commands, plus the empty command
- VH: 222 commands, plus the empty command

That is 271 in all (`data/clips/derived/pairs.jsonl`, roles `*_pragmatic`; the command is the last `Input:` line). The student sees the command string. The empty command, whose prompt is just "\n", is written `(none)`.

**Samples (`clips hsample`, GPU).** 64 utterances per command from `qwen3_8b`, with:
- that domain's own CLIPS prompt
- pure sampling at temperature 1, top_p 1
- stopping at the first newline, 64 tokens at most
- the empty command sampled from the prompt "\n"

**Cross pairs (`clips xscore`, GPU).** Score the first 32 samples of each command under up to 15 other commands that share a problem with it, seeded. A command can appear in several problems (mDKG's are lifted); its candidates are the union.

**Pool statistics per domain [Frozen].** The CLIPS null is the empty command. CLIPS itself already scores utterances against it, so it is the domain's own "no task" reference, and every sample's score under it is needed. For each domain separately, over its commands with uniform weights, compute H and σ for `none` and for `chat` (= the empty command). The clip rule is §3.

**Augmentation** (if §5.3 picks aug=on):
- The same kinds, the same training bank and the same paraphraser as C1.
- The paraphrase check is `clips.perturb`'s protected words. Every colour, object and number word of x must appear in x′, and x′ adds none.
- The CLIPS test units (`data/clips/derived/perturbations.jsonl`) are never trained on.

### D2. Runs

R-mlp, with the configuration frozen by §5.3, 2 epochs over the union of the domains' pairs, proportional sampling:

| Run | Trained on | Held out |
|---|---|---|
| `ALL` | restaurant + mDKG + VH | none |
| `LODO-r` | mDKG + VH | restaurant |
| `LODO-m` | restaurant + VH | mDKG |
| `LODO-v` | restaurant + mDKG | VH |

The restaurant-only reference is Part C's run with the same configuration. New flag `--domains`.

### D3. Evaluation

**Restaurant:** the C3 metrics for `ALL` and `LODO-r`, against restaurant-only.

**CLIPS:**
1. **Score every needed pair with the student (`clips student-score`).** The pairs are every pragmatic (prompt, output) key, plus the co-batched robustness batches (`batches.jsonl`). The student's score for a key is −(H_d + σ_d · T̂), in nats, for domain d.
2. **Swap the student into CLIPS (`clips student-swap`, CPU).** Use `clips.robustness`'s method. Start from the `qwen3_8b` replays and, at every instruction, subtract the 8B mixture term log Σ_c w_c exp(score₈B(u|c)) and add the student's. The particles' command weights are from `record_particles`.
3. **Validate the swap first.** Swapping in `qwen3_0p6b`'s own table must reproduce that model's replayed P(g_true) to 1e-6 per problem. Swapping in `qwen3_8b`'s table must reproduce the 8B replay exactly.
4. **Report:**
   - **Goal inference:** P(g_true) for CLIPS (action + utterance) and language-only IP, per domain, against Qwen3-8B-Base (0.66 / 0.63), Qwen3-0.6B-Base (0.68 / 0.61), and the paper (curie 0.74, davinci-002 0.63).
   - **Human correlation:** goal r with humans on mDKG.
   - **Robustness:** median |Δ P(g_true)| and flips under `para1`, `para2`, `typo1`, `fill1`.
   - Assistance metrics need the Julia replays; they are not in this plan.
5. **The held-out domain's σ.** For each LODO run, report both:
   - **oracle:** that domain's own teacher σ
   - **transferred:** the mean σ of the training domains, which is all one has without 8B samples in a new domain

   H cancels within a domain.

### 5.3 Part D's configuration [Frozen rule, applied at STOP 3]

Consider only the Part C cells with reference `none` or `chat`; `broad` has no CLIPS counterpart.
1. Keep the cells that meet all of the following:
   - size principle kept ≥ 1.0
   - contradiction log BF ≥ 5 nats
   - clean Spearman ≥ 0.9
2. Among them, choose the lowest mean flip rate over `para1`, `typo1`, `fill2` (seed mean).
3. **Ties** (within the noise floor): prefer aug=on, then `none`, which needs no reference at all.
4. If no cell passes, use `chat`+aug=on and record why.

### Predictions

- **P-D1.** `ALL` matches restaurant-only on restaurant: Spearman within 0.02, flips within 1 point.
- **P-D2.** On CLIPS, `ALL` reaches:
  - P(g_true) within 0.03 of Qwen3-8B-Base in both domains
  - mDKG goal r within 0.05 of 8B's 0.83
- **P-D3.** Held out, with transferred σ:
  - `LODO-m` P(g_true) on mDKG ≥ 0.55 (action-only 0.31)
  - `LODO-v` P(g_true) on VH ≥ 0.50 (action-only 0.25)
- **P-D4.** `LODO-r` reaches Spearman ≥ 0.5 with the restaurant teacher. This may fail. It asks whether a student that has only seen PDDL-style commands can read natural-language goals.
- **P-D5.** On CLIPS, `ALL` flips no more often than `qwen3_8b` under `para1`, `typo1`, `fill1`.

## 6. Report

Write `docs/week_dec15_results/summary.md`. It opens with five lines, one per question:
- why bins hurt
- what the student's outliers are
- whether a null can replace broad, and how negations fare
- whether augmentation can replace centering
- whether training across domains works

Then each part with one table and one figure, the prediction scorecard, notes for Xuan, and every deviation from this plan.

**Figures** (`.png` + `.pdf` + `.csv`):
1. Flip rate against mean log P(G) across bin widths, for `para1` and hypothesis rewording, with the continuous score marked.
2. R-mlp's T̂ against T, with the top 50 coloured by their main tag.
3. Δ_neg and Δ_aff per scorer (three raw models; the teacher under each reference; the students).
4. The Part C grid: flips under `para1`, `typo1`, `fill2` per cell, with seed spread, and size principle kept.
5. P(g_true) per CLIPS domain: 8B, raw 0.6B, restaurant-only student, `ALL`, `LODO` (oracle and transferred σ).

Commit the results folder and the derived data (`neg_units.jsonl`, `aug_para.jsonl`, CLIPS samples' manifest), without raw outputs or checkpoints. Keep checkpoints on the cluster and record their paths in the manifests.

## 7. Slack updates (Part E)

Write two drafts in `docs/week_dec15_results/`. Each is at most 8 lines, casual, with numbers and no jargon, and written for Xuan to read on her phone. Do not send them; the user sends them.
- **`slack_update_1.md`, after Parts A–B:**
  - the bin-width answer, in one sentence
  - what the outliers are
  - whether the chat null works
  - the negation result
  - one line on what's running next
- **`slack_update_2.md`, at the end:**
  - the augmentation verdict
  - the multi-domain verdict
  - one question for Xuan: which paper she meant on 30 Nov, and which theory-of-mind benchmark she prefers

## Appendix A: counts to verify

| Quantity | Expected |
|---|---|
| Clean items / clean probe rows / distinct texts | 235 / 2,355 / 463 |
| Matched samples (64 × 463) | 29,632 |
| Training / validation pairs of the existing students | 266,006 / 13,321 |
| Negation (item, slot) pairs: area / food / pricerange | 97 / 91 / 84 (272) |
| Negation scoring pairs per scorer (4 variants × hypotheses) | 6,584 (area 2,328, pricerange 1,344, food 2,912) |
| CLIPS pragmatic commands, incl. the empty one: mDKG / VH | 48 / 223 |
| CLIPS commands per problem: mDKG mean / max; VH mean / max | 10.0 / 21; 57.1 / 92 |
| CLIPS instructions / test units (`perturbations.jsonl`) | 65 / 514 |
| Part C new training runs | 11 |

## Appendix B: estimates (measure your own at the smoke runs)

| Job | Rough H100-hours |
|---|---|
| B1 `refscore` (2 refs × ~32,000 utterances) + B2 `negscore` (3 models + refs) | 0.5 |
| C1 paraphrases, ~29,600 samples with `qwen25_inst` | 0.5–1 |
| C2 11 student runs at ~35 min each | 6.5 |
| D1 `clips hsample` (271 × 64) + `clips xscore` (≤ 130,000 pairs) | 2 |
| D2 4 multi-domain runs at ~65 min each | 4.5 |
| D3 student scoring of CLIPS keys | < 0.2 |
| **Total** | **about 14** |

## Appendix C: commands

```
git fetch origin && git checkout -b week-dec15 origin/clips-small-lm
python -m pytest                                                              # Part 0 first: 4 CLIPS failures → skips
python -m robust_likelihood.multiwoz dec-binning                              # A1, CPU
python -m robust_likelihood.multiwoz dec-outliers --runs <three student runs>  # A2, CPU
python -m robust_likelihood.multiwoz neg-build                                # B2 units, CPU
python -m robust_likelihood.multiwoz sim-score --model qwen3_base --parts refscore,negscore   # B1-B2 (STOP 1)
python -m robust_likelihood.multiwoz sim-score --model qwen3_06_base --parts negscore
python -m robust_likelihood.multiwoz sim-score --model osim_mid --parts negscore
python -m robust_likelihood.multiwoz dec-refs                                 # B3, CPU → slack_update_1.md
python -m robust_likelihood.multiwoz aug-build                                # C1 typo/fill, CPU
python -m robust_likelihood.multiwoz aug-para --model qwen25_inst             # C1 paraphrases, GPU
python -m robust_likelihood.multiwoz student-train --run R-mlp --ref none --aug on --seed 20261216   # C2, ×11 (STOP 2)
python -m robust_likelihood.multiwoz student-eval --runs <runs> --negation data/multiwoz/derived/neg_units.jsonl
python -m robust_likelihood.clips hsample --model qwen3_8b                    # D1
python -m robust_likelihood.clips xscore --model qwen3_8b
python -m robust_likelihood.multiwoz student-train --run R-mlp --ref <frozen> --aug <frozen> --domains restaurant,mdkg,vh  # D2 (STOP 3)
python -m robust_likelihood.clips student-score --runs <D2 runs>
python -m robust_likelihood.clips student-swap --runs <D2 runs>               # D3, CPU
python -m robust_likelihood.multiwoz dec-report                               # summary, figures, slack_update_2.md
```