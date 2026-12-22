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

## Part B interpretations (fixed before any result)

### B1

- **Matched samples: 29,619, not 29,632** (Appendix A). Thirteen of the 64 × 463 Phase 2 samples were
  truncated and never scored (S and S_broad are null), so they were never in the cent pool either.
  `reference_stats` on the other 29,619 reproduces broad's H = −9.259354316694152,
  σ = 5.914099575933471 and clip [−2.528, 2.072] exactly. refscore scores the same 29,619. Reported at
  STOP 1, not changed.
- **Co-batching.** Each uperturb unit and each urewrite `para1` / `para2` rewrite is one batch: the
  original turn and the unit's text under `chat` and under `help` (4 sequences). The samples and the 235
  human turns are scored in the usual length-sorted batches, as Phase 2 scored them.
- **The negation units' reference scores come from `negscore`, not `refscore`.** Each negation unit is
  one batch holding its (variant × hypothesis) rows and its (variant × reference) rows for `broad`,
  `chat` and `help`. The teacher's T on a negation pair is then co-batched with the reference it is
  centered by.
- **Which reference score a cell uses.** The original turn uses the human turn's reference score;
  para1 and para2 use their group's rewrite score; uperturb units use their group's score, and their
  co-batched originals (`orig:<kind>`) use the group's `S_orig`. Hypothesis rewording keeps the original
  turn, so it keeps the human turn's reference score. `broad` keeps its existing sources (Phase 2,
  urewrite's broad row, uperturb's co-batched broad row).
- **`none`.** s = S. H, σ and the clip come from the same pool (the 463 texts, uniform weights, pooled
  0.5% / 99.5% quantiles with each text weighted equally).
- **Formats.** qwen3_base and qwen3_06_base score format F, osim_mid format S, as in their Phase 2 and
  week-of-24-Nov runs. Only qwen3_base's reference rows are used. The other two models score them too,
  because the plan is per unit, and those rows are ignored.

### B2

- **B's named values** are the gold goal's value when the goal constrains the slot, else the first value
  the turn names (`turn0_values`). Two items (SNG0664, SNG0725) name a price the goal does not
  constrain; neither has an omitted slot, so no unit changes.
- **Units of the rates.** Each (item, slot) has two negate templates, so "negation respected",
  "mention bias", the median Δ_neg and "B+X ranks last" are over 544 (unit, template) pairs. Each is
  also reported per template and per slot. Affirmation is over the 272 units. The item bootstrap
  resamples items: 2,000 replicates, seed 20261215.
- **Ties.** Δ = 0 counts as neither respected nor mention bias, and the share is reported
  (`negation_tied`). It occurs only for binned scorers.
- **"B+X ranks last"** is strict: score(B+X) < score(B+Y) for every Y. The set is {B+slot=v}; B itself
  is not in it.
- **Scores.** Raw scorers use −S. The teacher uses −(H_r + σ_r T_r) continuous, or −(H_r + σ_r c_b) at
  w = 1. A student uses its primary form: an R run its continuous T̂, a C run the expected level over
  bins. A reference does not depend on h, so the teacher's continuous gaps equal the raw qwen3_base gaps
  under every reference.
- **P-B5's teacher** is the continuous teacher under `broad` (equal to raw qwen3_base, as above).
  Each student is compared with it, not with the binned teacher.
- **The existing students' negation predictions** come from `student-predict`. It rebuilds each student
  from `checkpoint.pt` and first re-predicts 256 of its human pairs, which must match its saved
  `predictions.jsonl`. New runs write `predictions_neg.jsonl` themselves.

## Part C interpretations (fixed before any result)

### C1

- **Training samples: 29,513.** These are the samples with a score and a non-empty reply, the same
  `x` that `build_pairs` trains on. Every count and paraphrase is over them.
- **typo1, typo2.** Words of 3 or more letters, letters only (`str.isalpha`), so numbers and words with
  an apostrophe are never edited. Slot words are allowed. The plan protects nothing else, so the test
  typos' protected words (negations, "any", …) may get a typo too; a typo adds no negation. The ops
  are `perturb.edit_words`'s, so a typo that spells a lexicon word is redrawn, as for the test typos.
  The kinds are drawn independently (the seed includes the kind), not nested. A variant exists only if
  all k words changed. Coverage: typo1 99.8%, typo2 99.3% of the samples.
- **fill1, fill2** join with a space and add no period, like `perturb`'s test fillers. The training
  bank shares no sentence with `multiwoz.perturb` or `clips.perturb` (checked in `metrics_c1.json`).
- **Paraphrases.**
  - One per sample (not per distinct text), from a single user message: the frozen prompt under
    Qwen2.5's chat template, which adds its default system message.
  - The prompts are batched with left padding in (text, sample) order. Each batch is seeded with
    `text_seed(20261215, "aug-para:<batch>")`.
  - `sampling_is_exact` cannot hold at temperature 0.7. The check instead is that every step's scores
    equal logits / 0.7: no default of the model (top_p 0.8, top_k 20, repetition penalty 1.05) leaks in.
  - The paraphrase is stripped of surrounding whitespace. The keep rule is exactly the plan's three
    checks. Paraphrases that hit the 96-token limit are counted and reported but not rejected, because
    the rule is frozen.

### C2

- **The split stays last week's** for every run: held-out foods and the 5% validation share use
  20261124. `--seed` sets the initialization, the shuffle and the augmentation draws. Every run trains
  on the same pairs for the same number of steps. A sample without a `chat` score would leave the data;
  the count is reported as `without_ref` and expected to be 0.
- **Targets under `none` and `chat`** keep cent1B:6bins' edges and centres, with that reference's H, σ
  and clip. Under `broad` the scheme is last week's, checked equal to the R-mlp run's manifest.
- **Augmentation draws** use their own generator, so a seed's pair order is the same with augmentation
  on and off. With probability 0.5 the pair's x becomes one of its valid variants, chosen uniformly.
- **Augmented validation loss.** Each validation pair whose x has a variant gets one, chosen uniformly
  with a fixed generator. It is reported in every new run, augmented or not, so the cells compare.
  The best state is still chosen on the clean validation loss. Every new run therefore needs
  `aug_para.jsonl`.

### C3

- `student-eval --negation … --name metrics_c3` reads each run with its own scheme, keys it by its
  label, and adds per form:
  - the B2 negation metrics;
  - `part_a`: wk_analyze's `raw_metrics` for every Part A kind, with the student's prediction on the
    human turn as the unit's original;
  - `bf_changes`: the median |Δ log BF| over `bf_pairs` for para1, para2 and each hypothesis
    rewording, plus the rewordings pooled.
- **Flips** keep last week's student definitions: argmax flips of the posterior; para1 from
  `robustness`, typo1, typo2 and fill2 from `part_a`, hypothesis rewording from `claim1.posterior`.
  Continuous scores do not tie, so these equal TV flips.
- **Seed spread** is |seed 1 − seed 2|. Metrics in nats have no fixed floor, so their noise floor is
  the seed spread alone. P-C1's "size principle kept" is the slot-named one, as last week's D2.
- **Reproduction of `metrics_d.json`.**
  - With the Part C changes, student-eval on the three existing runs writes the same bytes as the
    unmodified code (HEAD `0dce211`, run from a worktree on the same inputs).
  - Both differ from the committed `metrics_d.json` in 12 values, each in the last digit of a
    bootstrap interval end (about 1e-16), including baselines this week does not touch. That is the
    local environment (Python 3.14), not the code.
  - The reproduction is repeated on the cluster, and its result is reported at STOP 1.

## Cluster, STOP 1 (16 Dec)

- **Code on the cluster.** `~/Robust-likelihood` takes its code from git bundles, not GitHub (its origin is
  `~/claims.bundle`). `week-dec15` came as `~/week-dec15.bundle` (22b985e..34a6623). The checkout needed
  16 untracked files of `data/clips/derived/scores_noplanner/` out of the way. They were byte-identical
  to the ones `4a26217` commits, and a copy is in `~/backup-scores_noplanner-20261216`.
- **Reproduction of `metrics_d.json` on the cluster** (login node, Python 3.12.3, Linux, the same 36
  inputs; the Jev run `20261026T034616Z-full` was copied from this machine, where last week's file was
  made). Same structure and every non-float value. 71 floats differ from the committed file, the
  largest by 8.6e-16 relative; locally (Python 3.14, Windows) 12 differ, the largest by 3.2e-16. The
  output does not depend on `PYTHONHASHSEED` (seeds 1 and 999 give the same bytes), so within an
  environment the run is deterministic, and the last digit depends on the platform's floating point.
  Byte-exact reproduction is therefore not available in either current environment; the check used is
  equality of everything but the last ulp of floats. student-eval reads `metrics_abc.json` from its
  `--out` folder, so a scratch reproduction needs a copy of it there.
- **The existing students reload.** `student-predict`'s 256 re-predicted human pairs agree with the
  saved predictions to bf16 precision: mean |gap| 0.0066 (R-lin), 0.0042 (R-mlp), 0.0020 (C-mlp);
  largest 0.023, 0.020, 0.016. The saved predictions came from different batches (other padding), and
  bf16 kernels round by shape. A wrong reload would be off by O(1). "Must match" is read as this.
- **Paraphrase smoke** (256 samples, qwen25_inst on an H100): 189 kept (73.8%), 52 identical to x,
  15 with another slot tuple, none cut at 96 tokens; 57 samples/s, so the 29,513 take about 9 minutes.
  The paraphraser is conservative: of the kept, 13% change only punctuation or case, 25% one word
  (often a spelling, "centre" to "center"), 37% two or three, 26% four or more. The rule is frozen, so
  all are kept.
- **Scoring smoke** (`--first-items 5`, H100 NVL shared with another user's job). qwen3_base: 5,496
  refscore sequences in 159 s and 216 negscore rows in 6.5 s, exactly the counts the local plan gives
  for those 5 items; no missing or non-finite score, every group row carries its co-batched `S_orig`.
  negscore 216 rows: qwen3_06_base 0.7 s, osim_mid 0.9 s. Projected full runs: refscore 71,124
  sequences about 35 min, negscore 9,848 rows about 5 min (qwen3_base) and under 1 min (the others).
- **A bug found before any training run.** `student_train` imported `Augmenter` from `dec_student`, where it
  is not defined, so every Part C run would have stopped at its first line. The Part C test trained
  through `train_student` directly and missed it. Fixed (it comes from `dec_augment`), and a test now runs
  `student_train` end to end on a tiny backbone with the real Phase 2 samples.
- **Paraphrases, full run** (job 1343416, qwen25_inst, H100 MIG 3g.47gb, 13 min, 39.6 samples/s): of the
  29,513 samples 22,848 kept (77.4%), 4,847 identical to x, 1,818 with another slot tuple, 0 empty, none
  cut at 96 tokens; every step's scores equal logits / 0.7. `aug-build` on them (`metrics_c1.json`):
  valid variants per sample 5 for 22,788 samples, 4 for 6,577, 3 for 106, 2 for 42.
- **Scoring, full runs.** qwen3_base (job 1343414, H100 MIG 3g.47gb, 34 min; the allocator logged
  out-of-memory retries that it recovered from): refscore 71,124 sequences in 1,722 s = 59,708 rows of
  one sequence (29,619 samples and 235 human turns, × chat and help) and 5,708 group rows of two
  (2,854 groups × 2 references, each with its co-batched `S_orig`); negscore 9,848 rows in 252 s. No
  null or non-finite score; template and boundary checks pass (80,972 boundary pairs, 0 failures).
  qwen3_06_base and osim_mid negscore (job 1343415): 2 min 53 s together.
- **The negation result is not a scoring bug.** Checked by hand on SNG01165 (food = thai): log P(u | B+thai)
  − log P(u | B) is −1.7 nats on the clean turn, +10.5 with "I'd like thai food", +4.8 with "I don't
  want thai food" and +5.5 with "Anything but thai food, please". Naming the value raises B+X; the
  negation removes only part of that. On a price unit (SNG01184, "Nothing cheap, please") B+cheap falls.

## STOP 2 (16 Dec)

- **Step time** (job 1343806, `R-mlp --ref none --aug on --seed 20261216 --limit 6400 --eval-every 150`, a whole
  H100 NVL; my chat smoke shared the GPU for the last part of it). Validation logs at step 150: 65.8 s, step 200:
  125.7 s, training 146.7 s, so one pass over the 13,321 augmented validation pairs takes 21.0 s (the time after
  the step-200 log). With the plain validation pass about as long (prediction runs at 759 pairs/s), steps take
  0.30-0.36 s with augmentation, against 0.22 s last week without it (from that run's curve: 236 s per 1,000
  steps and one 16 s validation). Augmentation tokenizes about 32 variant pairs per step on the main thread.
  Prediction and the negation set after training: 2.5 min.
- **Projection for one full run** (8,314 steps, 9 evaluations of two passes): about 55 min with augmentation and
  40 min without, on a whole H100; a MIG 3g.47gb slice is slower. The 11 runs: about 9 GPU-hours, against
  the plan's 6.5.
- **The chat path** (job 1343807, `--ref chat --refscore 20261216T051402Z-simdec-qwen3_base-F --limit 640`): the
  run's scheme carries chat's H = -9.917, sigma = 6.034 and clip [-2.613, 2.213], equal to `metrics_b.json`; no
  sample lacks a chat score (29,513 usable, as without a reference). Both smoke runs wrote the 101,967
  predictions and the 6,584 negation rows (Appendix A).
- **Submitted with the user's approval** (16 Dec): the 11 runs, one job each with a 3-hour limit (1343917-1343927;
  chat runs read refscore `20261216T051402Z-simdec-qwen3_base-F`). **Deviation, approved by the user:** Part D's
  `clips hsample` (1343929) and `clips xscore` (1343930, after hsample) were submitted at STOP 2, not after
  STOP 3, because neither depends on section 5.3's choice; a 2-command-per-domain hsample smoke (1343928) runs
  first as a check. Part D's training runs still wait for STOP 3.
- **The hsample smoke found a bug** (1343928 failed after 43 s, before any sample). `run_hsample` set the newline
  stop string on the model's own generation config before `sampling_is_exact`, and generate fills a probe's
  unset fields from that config; a stop string needs the tokenizer, which the check does not pass. Fixed in
  `29cc4f1` as Phase 2 does it (the check runs with the same sampling without the stop, then the stop is set);
  a test now runs the real check with stop strings on. The cluster moved to `29cc4f1` while 1343917 had
  finished and 1343918-1343920 ran; the change touches only `clips/dec_domains.py`, which the Part C runs do
  not import, so their training is the same whichever commit their manifests name. A second smoke (1344224)
  runs before the full hsample (1343929 now waits for it to succeed).
- **Queue.** The cluster's QOS allows 2 GPUs per user at once, so the jobs run two at a time; the queued
  Part C runs were given nice 10 so the CLIPS smoke goes first. The GPUs are an H100 NVL MIG 3g.47gb slice or
  a shared whole H100 NVL. The first run (none, aug off, 20261124) took 38 min on a MIG slice.

## Part C results and STOP 3 (16 Dec)

- **The 11 runs** all completed (37-52 min each). `student-eval --negation data/multiwoz/derived/neg_units.jsonl
  --name metrics_c3` ran on last week's three runs and the 11 (14 in all), with last week's `--phase2` folders
  and Jev run. It reads `metrics_abc.json` from its output folder, so it wrote to a scratch folder holding a
  copy of `docs/week_nov24_results/metrics_abc.json`, and `metrics_c3.json` and `manifest_c3.json` were copied
  here (no second copy of `metrics_abc.json` in this folder). `dec-grid` then wrote `metrics_c.json`.
- **Section 5.3** (as fixed above): the four none and chat cells all pass the three checks. Scores (mean flip
  over para1, typo1, fill2): chat+on 1.93% (spread 1.29 points), chat+off 2.00%, none+on 2.71%, none+off
  2.79%. The floor against chat+on is at least its 1.29-point spread, so all four tie; aug on, then none:
  **Part D's configuration is R-mlp, reference none, augmentation on** (cent1B:6bins edges).
- **Part D's seed** (not set by the plan): 20261124, so `ALL` and the LODO runs compare with the Part C run
  of the same configuration and seed (`R-mlp none-augon-20261124`), the restaurant-only reference.
- **Part D needs CLIPS paraphrases** (aug on): `clips aug-para` on the full hsample run, before training.
- **Negations under the chosen configuration**: none+on respects negation in 13% of units, against 23% for
  broad+off (P-C5 fails). Recorded here because it is the configuration Part D carries forward.

## Part D interpretations (fixed before any result)

- **Section 5.3's rule, as code** (`dec_grid.part_d_config`, written into `metrics_c.json` by `dec-grid`; fixed
  16 Dec while the Part C runs were queued, before any result). Cells: none and chat, aug off and on. The
  three checks use seed means; size principle kept is the slot-named one, as P-C1. A cell's score is the mean
  of its para1, typo1 and fill2 flip rates, averaged per seed and then over seeds; its spread is the
  difference of the two per-seed scores. Tied cells are those within the noise floor of the lowest (the
  larger of the two cells' spreads and 0.5 points); among them aug on wins, then none, then the lower score.
  No passing cell: chat + aug on.

- **Commands.** The prompts of `pairs.jsonl`'s pragmatic keys: 48 mDKG and 223 VH, each count including
  the empty prompt "\n", written `(none)`; 47 + 222 named commands, as the plan's 271. A command is its
  prompt's last `Input:` line without the `Input:` label. The empty prompt is the same text in both
  domains, so it is sampled twice, once per domain, with seeds that differ by domain.
- **hsample.** Seed per (domain, command): `text_seed(20261215, "clips-hsample:<domain>:<prompt_id>")`.
  64 samples in one `generate` call, `stop_strings` "\n" with every other option at its neutral value,
  set as the model's own generation config (as Phase 2). The output is the decoded text before the first
  newline (or end-of-text), its leading space kept, as CLIPS's keys have it. A sample that reaches 64
  tokens without a newline is not ended and gets no score. Each ended sample is scored as CLIPS scores a
  key (`clips.score.encode`: prompt, output, newline), under its own prompt (S) and under "\n" (S_null).
- **xscore.** "First 32" means samples 0-31 that have a score and a non-empty output, as the restaurant
  xscore. The other commands are drawn once per command (`random.Random("20261215:clips-xscore:<domain>:
  <prompt_id>")`, without replacement) from every other command of the same domain in any problem the
  command appears in; the empty command is one of them where it shares a problem. 13 mDKG commands have
  fewer than 15 candidates and take them all. At most 128,928 pairs.
- **Pool statistics.** `none`: s = S. `chat`: s = S - S_null, so the empty command's own samples have
  s = 0. H and sigma pool each command's mean and sample variance with uniform weights
  (`dec_refs.reference_stats`, as restaurant), over the usable samples only, separately per domain.
- **Pairs.** A CLIPS pair is (h = command, x = output without its leading space), with
  T = (s - H_d) / sigma_d of its own domain and that domain's clip. Validation is 5% of the samples (a
  sample's matched and cross pairs together), split with seed 20261215 on `<domain>:<prompt_id>` and the
  sample index. Nothing is held out by food in CLIPS.
- **Runs.** `--domains` trains on the union of the named domains' training pairs, shuffled together
  (proportional sampling), and validates on the union of their validation pairs. The restaurant pairs
  and every restaurant prediction (human pairs, units, negation set) are made in every run, including
  `LODO-r`, so restaurant is always evaluated. The label adds `-<domains>`, e.g.
  `R-mlp chat-augon-20261124-restaurant+mdkg+vh`. `broad` is refused with a CLIPS domain.
- **student-score.** T-hat of the 2,026 pragmatic keys (each in one domain) and of the 2,068 robustness
  batches; a batch's original and perturbed outputs are predicted together. Only regression students.
- **student-swap.** The baseline is the student's own posterior, every instruction of the problem
  swapped; a robustness unit then swaps its one instruction from the student's key score to the
  co-batched original and perturbed scores, as Phase 4. Missing keys leave a problem out; the report
  gives problems used of all. The checks run on every call and stop it if they fail: 8B's own table must
  reproduce the 8B replay within 1e-12 per problem, 0.6B's within 1e-6 (measured locally: 3e-15 and 5e-15).
  A test also checks that a student whose T-hat equals 8B's scores gives 8B's Phase 3 P(g_true) and
  Phase 4 robustness.
- **sigma.** Oracle: the domain's own sigma under the run's reference. Transferred, for every CLIPS
  domain the run did not train on: the mean sigma of its training domains, restaurant's being that
  reference's (`chat` or `none`) sigma from B1. The restaurant-only Part C run is therefore scored on
  CLIPS with restaurant's sigma as its transferred sigma. H is the domain's own in both (it cancels).
- **Augmentation with a CLIPS domain** (used only if section 5.3 picks aug = on). C1's five kinds, with
  C1's own code, applied to the CLIPS training x too:
  - typo1, typo2 and fill1, fill2 exactly as C1 (the same `Augmenter`, its seed on `<domain>:<prompt_id>`
    and the sample).
  - Paraphrases: `clips aug-para` runs C1's paraphraser (same model, prompt, temperature and batching) on
    every usable CLIPS sample, sorted by domain, command and sample, each batch seeded
    `text_seed(20261215, "clips-aug-para:<batch>")`. They go to `data/clips/derived/aug_para.jsonl`.
  - The keep rule: C1's slot-tuple check has no CLIPS meaning, so its place is taken by the check
    `clips.perturb` uses for its test units: the paraphrase keeps the same protected words, as a
    multiset (colours, objects, number words and digits, pronouns, negations). Non-empty and not
    identical to x, as in C1.
  - No variant of any kind may be the text of a CLIPS test unit (`perturbations.jsonl` rewrite); such a
    variant is left out, and a paraphrase is refused for the same reason (reason `test_unit`). The
    restaurant variants are not filtered this way (C1, frozen).
  - Without `data/clips/derived/aug_para.jsonl`, a CLIPS run with aug = on stops rather than train on
    the other four kinds only.

## Part D1 results (16 Dec)

- **hsample** (job 1343929, `20261216T100752Z-hsample-qwen3_8b`, commit 29cc4f1): 23.6 min, 814 s of it
  sampling; `sampling_is_exact` true. mDKG 48 commands, 3,072 samples, 3,066 ended, 3,063 usable (3 empty);
  VH 223 commands, 14,272 samples, 14,247 ended, 14,242 usable (5 empty).
- **xscore** (job 1343930, `20261216T103141Z-xscore-qwen3_8b`): 69 min on an H100 NVL MIG 3g.47gb slice at
  batch 32. Its log has 20 CUDA allocator "allocation failed with OOM" warnings; each was retried after the
  cache was freed, no error was raised and the job completed. 128,733 pairs (mDKG 21,828, VH 106,905),
  none over 64 tokens. They are 195 short of the 128,928 bound because 9 commands (1 mDKG, 8 VH) have
  fewer than 32 usable samples among samples 0-31, which "first 32" (as fixed above) does not top up.
  13 mDKG commands have fewer than 15 other commands (10 at least), as expected; every VH command has 15.
- **domain-stats** (`metrics_d1.json`, run locally on copies of both runs): Appendix A matches. Commands
  48 / 223; commands per problem 10.0 / 21 (mDKG over 30 problems), 57.12 / 92 (VH over 25).

  | Domain | none: H, sigma | chat: H, sigma | chat clip | var ratio chat / none |
  |---|---|---|---|---|
  | mDKG | 12.68, 12.03 | -41.65, 9.75 | [-2.03, 4.27] | 0.66 |
  | VH | 11.61, 10.34 | -37.33, 7.50 | [-2.45, 4.17] | 0.53 |

  The empty command removes far less of the score's variance in CLIPS than the chat reference does in
  restaurant (ratio 0.094 there). Pairs (the same for both references; no sample lacks S_null): mDKG
  2,895 / 168 matched and 20,591 / 1,237 cross (train / val), VH 13,514 / 728 and 101,580 / 5,325.

## STOP 3 answer (21 Dec)

- **Both configurations.** The user chose to run Part D under both candidates rather than §5.3's one:
  section 5.3's choice (R-mlp, reference none, augmentation on) and chat + augmentation on. That is 8
  training runs (ALL, LODO-r, LODO-m, LODO-v under each), all seed 20261124 and cent1B:6bins edges. This
  changes the frozen "one configuration for Part D" at the user's request, before any Part D result.
- **How the two are reported** (fixed now, before any result): P-D1..P-D5 are scored for each configuration
  separately, each against its own restaurant-only Part C run (`R-mlp none-augon-20261124` and
  `R-mlp chat-augon-20261124`). The scorecard lists §5.3's choice first, as the configuration the rule
  picked, and chat + aug on second, as added at the user's request. Neither is preferred after the fact.
- **Jobs.** `clips aug-para` first (both configurations use augmentation); the 8 runs after it
  (`afterok`), queued ALL, LODO-r, LODO-m, LODO-v with the two configurations alternating, two at a time
  under the QOS. `clips student-score` then runs on the 8 runs and the two restaurant-only runs.

## Part D smoke and CLIPS paraphrases (21 Dec)

- **Smoke** (job 1385663, chat, restaurant+mdkg+vh, `--limit 2000`, 4 min): trained, predicted 101,967
  restaurant rows and the 6,584 negation rows, validated on 20,779 pairs (13,321 restaurant, 1,405 mDKG,
  6,053 VH, as `metrics_d1`). The CLIPS schemes used the empty-command H and sigma per domain. `--limit`
  keeps the first N training pairs before the shuffle, so its 2,000 were all restaurant; CLIPS text went
  through the model in validation (plain and augmented) only.
- **`clips aug-para`** (job 1385664, `20261221T061644Z-augpara-qwen25_inst`, commit d241d40, 5.4 min):
  17,305 usable samples, 10,550 kept (61%; mDKG 2,003, VH 8,547). Rejected: 5,770 same, 974 protected
  words changed, 11 a test-unit text. Written to `data/clips/derived/aug_para.jsonl`.
- **Most kept CLIPS paraphrases change only case or punctuation.** 6,391 of the 10,550 (61%) equal x once
  lower-cased with punctuation and spaces removed ("Get me two bowls." -> "get me two bowls"), against 13%
  of restaurant's 22,848. C1's prompt, applied unchanged as frozen, mostly lower-cases short CLIPS commands
  (median 7 words), so only about 4,200 CLIPS samples (24%) have a reworded paraphrase. They pass C1's keep
  rule and are used as they are; the report states it when it discusses augmentation in CLIPS.

## Part D's configuration changed to chat + aug on (22 Dec)

- **The user changed section 5.3's choice** from none + aug on to **chat + aug on** (addendum, "Before
  Part F"). The reason: the rule's flip score left out hypothesis rewording (none flips 16-18%, chat 8%)
  and negation (13% against 29%). This replaces the 21 Dec ordering: chat + aug on is Part D's
  configuration and is reported first. The none + aug on runs, already submitted on 21 Dec, are kept and
  reported second, for comparison. `metrics_c.json` keeps the rule's recorded choice (none|on); the report
  names the user's choice.
- The addendum is saved as `docs/week_dec15_plan_addendum_all.md` (it arrived as
  `docs/week_dec15-addendum.md`).

## Part F interpretations (fixed 22 Dec, before any Part F result)

- **The all text.** `ref-all-build` builds it from `food_pool(load_goals(raw))`, alphabetical, joined by
  `hypotheses.join_names` (", " and ", or " before the last): 91 foods, 1,208 characters. It is written to
  `data/multiwoz/derived/ref_all.json`, because the raw corpus is not on the cluster. The Qwen3 tokenizer
  is not cached locally, so the F1 run's manifest records the token count.
- **F1.** `sim-score --model qwen3_base --format F --parts refscore,negscore --refs all --samples-dir
  <Phase 2 run>`. Only `all` is scored, so a refscore group's batch holds 2 sequences (B1's held 4, chat
  and help), and a negscore unit's batch holds its hypothesis rows and its `all` rows (B2's also held
  broad, chat and help). Every `all` comparison stays inside F1's own batches.
- **Which run gives a reference.** Each reference comes from the newest finished full sim-dec run of
  qwen3_base·F that scored it (its manifest's `references`): chat and help from B1/B2's run, all from F1's.
  On the negation set the `all` teacher uses F1's hypothesis rows, co-batched with its `all` rows; every
  other scorer keeps B2's run.
- **F3.** `dec-refs --refs none,broad,chat,help,all --name metrics_f3` writes `metrics_f3.json`;
  `metrics_b.json` stays Part B's. Check: the none, broad, chat and help blocks of `metrics_f3` equal
  `metrics_b`'s. `dec-binning --ref all` runs A1's sweep (every width, 20 offsets) on T under all (H and
  sigma from `reference_stats`), over B3's cells, and writes `metrics_f3_binning.json`; `metrics_a1` stays.
- **F2.** Human turns: S(u | h) for h in the item's `posterior_classes` from Phase 2's human scores;
  S(u | broad) is Phase 2's broad|impl row (itself one of the classes); S(u | chat) and S(u | all) are
  refscore's human rows. Samples: every usable sample of the clean texts with xscore rows (week of 24 Nov:
  the first 32 samples of each text under every other text of its item); S_avg over its own text (S from
  `lm_samples`) and its cross texts; S(x | broad) is S_broad, chat and all from refscore. Pearson,
  Spearman (average ranks for ties), and the mean of S(x | ref) - S_avg(x).
- **F4.** `student-train --ref all` routes as chat: S(x | all) of the samples from F1's refscore, H, sigma
  and clip from `reference_stats`, cent1B:6bins edges. `--refscore` may now be left out under chat or
  all; the newest finished full sim-dec run of qwen3_base·F that scored the reference is then used.
  Labels `R-mlp all-aug{off,on}-{seed}`.
- **Evaluation.** `student-eval` of the 4 runs writes `metrics_f4.json` (the addendum's `metrics_f`,
  renamed because Part F's report writes `metrics_f.json`). `dec-grid` reads `metrics_c3.json` and
  `metrics_f4.json` together and adds all|off and all|on; `part_d_config` reads only the none and chat
  cells, so section 5.3's recorded choice cannot change (a test checks it).
- **dec-outliers** on all off 20261124 writes `metrics_f4_outliers.json`. T is the teacher's under the
  student's own reference: s = S - S(u | all), with all's H, sigma and clip from the student's scheme.
  The teacher-idiosyncratic check compares with OSim's and UserLM's broad-centered T, another scale, so
  it is left out (None) for a student whose reference is not broad.
- **P-F3.** Over the 235 turns: all's Spearman > broad's, and all's >= 0.9.
- **P-F4.** typo1 bin change at w = 1 (1 - bin agreement, fixed edges): all's <= broad's + 2 points.
- **P-F5's noise floor** is section 5.3's: per metric, the larger of the two cells' seed spreads and 0.5
  points. Each all cell is compared with the broad cell of the same aug, on the five flip rates and
  negation respected. The two level checks use the all cell's seed mean: size kept (named) >= 1.2,
  contradiction log BF >= 5.5.
  "Match" is two-sided: |all - broad| <= the floor, so a difference beyond it fails even in all's favour;
  the report shows each difference with its sign.
- **The decision** (all replaces broad if P-F1, P-F2, P-F4 and P-F5 pass) is recorded here and in
  `part_f.md` either way.

## Part F results: F1 to F3 (22 Dec)

- **F1** (job 1393471, `20261222T070458Z-simdec-qwen3_base-F`, commit 439f214, 39.5 min on an H100 NVL MIG
  3g.47gb slice; the smoke 1393470 passed first). refscore 35,562 sequences in 1,868 s: 29,619 samples, 235
  human turns, and 2,854 groups of two (the unit and its co-batched `S_orig`), 32,708 rows. negscore 7,672
  rows in 428 s. No null or non-finite score; template check passes; 43,234 boundary pairs, 0 failures.
  The all text is 318 Qwen3 tokens. The allocator logged out-of-memory retries, as in B1's run; no error.
- **F3 check passes.** `metrics_f3.json`'s none, broad, chat and help blocks and every other scorer's
  negation block equal `metrics_b.json` exactly; only the all entries are new. P-B1..P-B5 have the same
  results; P-B1..P-B3's values also list all. Under all the continuous posteriors equal broad's (max
  |Delta log P| 7e-15 over 2,568 items).
- **`dec-binning --ref all`'s manifest now names the refscore run it read** (`inputs.refscore`); it did
  not before. The metrics file is byte-identical with and without the change.

## Part F results: F4 and the decision (22 Dec)

- **F4** (jobs 1393472-1393475, after F1, 37-38 min each on H100 NVL MIG 3g.47gb slices, commit 439f214): the four
  `R-mlp all-aug{off,on}-{20261124,20261216}` runs. Each read F1's refscore (`20261222T070458Z-simdec-qwen3_base-F`,
  found by `--refscore` discovery) and carries all's H = -6.216, sigma = 4.712, equal to `metrics_f3`. Best states at
  steps 8,314, 7,000, 8,314 and 8,000 of 8,314.
- **Evaluation.** `student-eval` of the four (the D2 command: last week's `--phase2` folders, the Jev run, the
  negation set) wrote `metrics_f4.json`; a first evaluation of the two aug-off runs alone gave the same per-run
  results. `dec-grid` on `metrics_c3.json` + `metrics_f4.json` added all|off and all|on; `part_d_config` (none|on)
  and every other cell are unchanged. `dec-outliers` on all off 20261124 wrote `metrics_f4_outliers.json`.
- **Predictions.** P-F1, P-F2, P-F3 and P-F5 pass; P-F4 fails.
  - P-F4: one typo changes the bin of 17.9% of human pairs under all, against 10.5% under broad (the bar is
    2 points). all's sigma is smaller (4.71 against 5.91), so the same change in s is a larger change in T.
  - P-F5: every all cell is within the noise floor of broad's of the same augmentation, on the five flip rates
    and negation respected; size kept 1.23 (both), contradiction log BF 5.54 (off) and 5.59 (on).
- **Decision: broad stays** as the restaurant reference, because P-F4 fails (the rule needs P-F1, P-F2, P-F4 and
  P-F5). Recorded here and in `part_f.md`.
- **Outliers.** 86% of the all student's top 50 have the teacher's T above all's clip, against 9.4% of the 2,355
  human pairs (broad: 32% against 3.1%). Human turns sit higher in all's sample distribution, so more of them are
  clipped in training.
