# Plan, Part H: theory of mind as a seventh training domain

Follows `docs/week_jan04_plan.md` §6. Written at STOP 1 (28 Dec), after the gate passed. **Nothing here runs
before the user approves it at STOP 4.** Every rule of the week's plan §1 applies (seeds 20270104, bootstrap
2,000, bf16 co-batching, no API calls, `[Frozen]` items change only through `docs/week_jan04_decisions.md` and
the user).

## 0. Question and what Part G showed

Can the student learn to read helping against misleading from teacher samples, so that it scores MuMA-ToM's
question 3 the way its teacher does, without hurting the six domains it already has?

What Part G says about the teacher (test, 100 conversations; `docs/week_jan04_results/part_g.md`):

| Teacher prompt | Binary | Both worlds | W = present / absent | fill1 flips |
|---|---|---|---|---|
| few-shot (the gate's, examples revised on development) | 82% | 51% | 44/45 · 38/55 | 52% |
| zero-shot (header only, untuned) | 85% | 76% | 42/45 · 43/55 | 25% |

So the teacher's signal is real but noisy, and weakest in the negated world. The student cannot be expected
to beat it; the question is how much of it survives distillation, and whether training on it costs anything
elsewhere.

## 1. H1: synthetic scenes [Frozen after the user's check]

A scene = (asker O, speaker S, object, place, W, goal, question).

- **Vocabulary disjoint from MuMA-ToM:** names, objects and places drawn from fixed pools that never occur in
  MuMA-ToM's texts or questions (checked as in G3), and disjoint from Part G's six examples. This is stricter
  than §6's "no object–place pair in common": MuMA-ToM then tests transfer to new objects and places, not
  recall. Pools: about 40 household objects, 30 places in Part G's form ("inside the X", "on the X in the
  Y", "in the X"), 16 names (8 per gender).
- **Questions:** 12 question frames written by hand ("Do you know where the {object} is?", "Have you seen
  my {object}?", ...), none copied from MuMA-ToM.
- **Hypotheses:** Part G's six texts, unchanged (opening + W sentence + goal sentence).
- **Count:** 78 scenes = 468 hypothesis texts, the restaurant count (463) rounded up to whole scenes.
  Seed 20270104; no two scenes share (object, place, O, S).
- Render 20 scenes and their six texts for the user before sampling (sub-STOP H1).

## 2. H2: teacher data

| Step | What | Size |
|---|---|---|
| hsample | 64 replies per hypothesis text from `qwen3_base`, each scored under its own text and under `chat` | ~30,000 |
| xscore | the first 32 replies of each text under the **5 other hypotheses of the same scene** | ~75,000 pairs |
| aug-para | C1's paraphraser and filler bank, slot check keeping object, place and names | ~30,000 |
| statistics | H, σ and the clip for the domain (`dec_refs.reference_stats`) | CPU |

- **Teacher prompt: zero-shot**, Part G's header with no examples. It scored higher on both metrics, has no
  examples to tune, and flipped half as often under fill1. The alternative is the gate's few-shot prompt;
  the user chooses at STOP 4.
- **The question is part of h:** the student's h for this domain is `{H} Question: {question}`, since the
  reply answers it. The `chat` reference is Part B's sentence in this domain's prompt.
- **xscore within the scene** is the point of this domain: the training signal is how one reply scores under
  help, hinder and indifferent, in each W. Part B's "contra or tie texts first" rule maps to these five.
- **Sample check before xscore:** of 60 seeded replies, the share that name the object's place, name another
  place, or refuse, per (W, goal) cell. If hinder replies under W = present almost never refuse or lie (that
  is, the teacher only produces "help" replies), stop and report: there is nothing to learn.

## 3. H3: runs

| Run | Trained on | Seeds |
|---|---|---|
| `ALL6+tom` | Part C's six domains and tom | 2 (as `ALL6`) |
| `tom-only` | tom | 1 (the ceiling) |

R-mlp, reference `chat`, augmentation on, cent1B:6bins, two epochs, proportional sampling: the configuration of
Part C, unchanged. Time limit 4 hours.

## 4. H4: evaluation

- **MuMA-ToM test (100):** Part G's five metrics and its bootstrap, with `ALL6` (Part C), `tom-only`, the
  zero-shot and few-shot teachers, the untrained 0.6B and December's ALL student as rows. σ for the student's
  posterior: the domain's own (oracle); the accuracies do not depend on it. The development split is used for
  nothing but a smoke check.
- **Cost elsewhere:** `ALL6+tom` against `ALL6` on Part C's tables: Spearman per MultiWOZ domain, CLIPS
  P(true goal), negation.
- **Seen against new:** MuMA-ToM shares no object, place or name with training, so no split is needed;
  report results by MuMA object for the record.

## 5. Predictions

- **P-H1.** `ALL6+tom` beats `ALL6` on MuMA-ToM binary accuracy by ≥ 15 points, and reaches both worlds
  correct ≥ 40%.
- **P-H2.** It does not beat its teacher: binary ≤ the zero-shot teacher's 85% + 5 points.
- **P-H3.** The negation weakness is inherited: accuracy at W = absent is ≥ 10 points below W = present.
- **P-H4.** Adding tom is free elsewhere: ≤ 0.02 Spearman below `ALL6` in each MultiWOZ domain, ≤ 0.03 P(true
  goal) below it on CLIPS.
- **P-H5.** The student flips less than the teacher under fill1 (trained with augmentation): rate ≤ 15%.
- **P-H6.** `tom-only` and `ALL6+tom` are within 5 points of each other on MuMA-ToM binary accuracy.

## 6. Cost and order

Runs after Part C (it needs `ALL6`'s data and its timings).

| Job | Rough GPU-hours |
|---|---|
| hsample, own and `chat` scores | 0.7 |
| xscore, ~75,000 pairs | 0.7 |
| aug-para | 0.2 |
| `ALL6+tom`, 2 seeds | 5 |
| `tom-only` | 0.3 |
| **Total** | **about 7** |

## 7. Stops

1. **STOP 4 (now):** approve this plan, and choose the teacher prompt (zero-shot proposed).
2. **H1:** 20 rendered scenes, before sampling.
3. **H2:** the sample check, before xscore and training.

## 8. What would not count

A rise on MuMA-ToM that comes only from W = present (always "help" when the place matches) is the "prefers
help" failure Part G already measures: report P(help) by world for every row, as Part G does. Hotel, train and
taxi share one corpus and task with restaurant; tom is the only new *kind* of language in this week's
training set, and MuMA-ToM is synthetic text from one generator, so a pass shows transfer to that generator's
style, not to people.
