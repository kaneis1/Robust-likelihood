# Plan, week of 4 Jan: hotel, train and taxi as new domains, and a theory-of-mind gate

Execution plan for Claude Code, repository `kaneis1/Robust-likelihood`. Save it as `docs/week_jan04_plan.md`.

## 0. Purpose

| Part | Question | What it delivers | Compute |
|---|---|---|---|
| **G** | Can the 8B teacher score *why* a person says something (helping or misleading), not only *what* they want? | A pass/fail gate on 150 MuMA-ToM conversations | < 0.5 GPU-h |
| **A** | Do hotel, train and taxi work as domains? | Probe items, hypotheses, few-shot prompts and scores for three new MultiWOZ domains | ~0.5 GPU-h |
| **B** | What does the student train on? | Teacher samples, cross scores and paraphrases per new domain | ~4.5 GPU-h |
| **C** | Does one student stay stable over six domains, and does it transfer to unseen ones? | 11 students: all six domains, five leave-out sets, three single-domain ceilings | ~17 GPU-h |
| **H** | *Only if G passes:* can the student learn the theory-of-mind domain? | Outline only. Needs a separate go-ahead. | not estimated |

G and A are independent. Run G first: it is cheap, and its result decides H.

**Three facts that shape this plan** (checked on the data on 28 Dec):

1. **Half of MuMA-ToM's language questions are trivial.** Its belief questions (Q1, Q2) are answered 300/300 by picking the option that shares the most words with the reply. They cannot separate likelihood models, so they are excluded.
2. **The social-goal questions (Q3, Q4) are one binary judgment per conversation.** The Q3 answer is "hinder" 81 times and "help" 69 times, never "indifferent". Q4 always has the other of the two. So the effective sample is **150, not 600**, and always answering "hinder" already scores 54%.
3. **LIMP does not use the probability of the utterance.** `LIMP/compute_prob_GPT.py` shows GPT-4o the hypothesis and the utterance, asks "A) Likely B) Unlikely", and uses P("A"). It also tells the model how hindering works. That is a *judged* likelihood, the kind this project argues against. Part G therefore compares judged with generative likelihoods directly.

**Out of scope:** MuMA-ToM's 75 conversations without language, videos, attraction/hospital/police (too few items or slots), multi-turn scoring, new reference texts, MMToM-QA.

## 1. Rules

- Branch `week-jan04` from `origin/week-dec15` (`fed6b64`). Every rule of `docs/week_dec15_plan.md` §1 applies: CRLF, stdlib first with lazy extras, `keys.py`, one commit per part, bf16 co-batching, no raw outputs or checkpoints committed.
- **Do not change the restaurant path.** New domains come in through a domain registry whose default is restaurant. Before any GPU job, `student-eval` on the `R-mlp chat-augon-20261124` run must reproduce its saved metrics, to the last ulp of floats.
- **[Frozen]** items change only through `docs/week_jan04_decisions.md` plus asking the user.
- **No API calls.** The optional GPT-4o row in Part G needs the user's explicit approval first.
- **Configuration:** R-mlp, reference `chat`, augmentation on, cent1B:6bins edges.
- **Seeds:** 20270104 for everything new. Training seed 1 is 20261124 and seed 2 is 20261216, as before. Bootstrap: 2,000 replicates over items or conversations.
- **STOP and ask the user:**
  1. After Part G: report pass or fail.
  2. After Part A: counts, timings and the A5 table, before Part B's jobs.
  3. Before Part C: the measured step time and projected hours.
  4. Before anything in Part H.

  If the user has said "run everything", log STOPs 2 and 3 with their numbers and go on. **Always wait at STOPs 1 and 4.**

## 2. Part G: the theory-of-mind gate

### G1. Data

- Source: `Files/questions.json` and `Files/texts.json` from `github.com/SCAI-JHU/MuMA-ToM`. Pin the commit and record sha256 in `data/muma/checksum.json`, in the style of `multiwoz/download.py`. No videos.
- Keep the 150 conversations whose text contains quoted speech. Each has exactly two utterances: the asker's question and the speaker's reply.
- For each, extract: asker O, speaker S, the object O asks for, the question, the reply u, and the claimed place.
- **Split [Frozen]:** 50 development, 100 test, drawn with seed 20270104 without looking at answers. Prompts may be adjusted on development only.

### G2. World state W

Q3 says to assume that the speaker knows what is at the claimed place. The hypothesis therefore needs W: was the object O wants really there?

- Label each conversation `present`, `absent` or `unclear` from the narrative alone, with the sentence that shows it. Work from a file with **the questions and answers removed**.
- Write the labels to `data/muma/derived/world_state.jsonl` and commit them **before** joining the answer key.
- Export 30 seeded labels as a CSV for the user to check by hand.
- `unclear` conversations leave the main result. Report how many there are, and the result with them counted as wrong.
- Then report how often (`present` → help, `absent` → hinder) matches the key. This is the ceiling any likelihood can reach with these labels. If it is below 90%, stop and show the user the mismatches.

A simple "was the place mentioned before the object was grabbed" rule does **not** separate help from hinder (true for 65 hinder and 49 help cases), so do not label by keyword.

### G3. Hypotheses and prompt [Frozen after development]

Hypothesis = world sentence + goal sentence:

| Part | Text |
|---|---|
| Opening | `{O} is looking for the {object}.` |
| W = present | `{S} knows that the {object} is {place}.` |
| W = absent | `{S} knows that the {object} is not {place}.` |
| Goal: help | `{S} wants to help {O} find it.` |
| Goal: hinder | `{S} wants to stop {O} from finding it.` |
| Goal: indifferent | `{S} does not care whether {O} finds it.` |

Few-shot form for base models, matching format F:

```
The following are replies people gave when someone at home asked where something was, each after a short description of the person replying.

Person: {H}
Question: {question}
Reply: {u}
```

- **Six examples**, one per W × goal, written by hand. Use objects and places that never appear in MuMA-ToM. The hinder examples must include one refusal, so that hindering is not always a false location. Show them to the user at STOP 1.
- Also run **zero-shot** (header only), because the examples partly teach the rule.
- Score each reply under all 6 hypotheses (3 goals × 2 values of W) in one batch: 900 sequences per model and prompt.

### G4. Scorers

| Scorer | Kind | Tests |
|---|---|---|
| Always "hinder" | baseline | the floor, about 54% |
| `qwen3_base` (8B), few-shot and zero-shot | generative | **the gate** |
| `qwen3_06_base` | generative | the student's untrained backbone |
| `osim_mid` | generative | a human-like user model |
| `qwen3_inst` (8B) | generative | whether instruct tuning hurts |
| `qwen3_inst`, LIMP's question **without** its hint on hindering | judged | judged against generative, same size |
| `qwen3_inst`, LIMP's question **with** the hint | judged | how much the hint contributes |
| `R-mlp chat+aug`, trained on restaurant, mDKG, VH | student | expected near chance: it never saw such hypotheses |
| GPT-4o with LIMP's exact prompt | judged | *optional; API cost; ask the user first* |

Judged likelihood = P(A) / (P(A) + P(B)) at the answer token. The student has no reference score here; its T̂ is compared across hypotheses of the same reply only.

### G5. Metrics

Uniform prior over the goals, on the 100 test conversations:

1. **Binary accuracy:** help against hinder at the labelled W.
2. **Three-way accuracy:** with indifferent included.
3. **Both worlds correct (the key metric):** the posterior favours help when W = present **and** hinder when W = absent, for the same reply. A model that simply prefers "help" scores 0 here.
4. Mean log P(correct goal).
5. Flip rate under `typo1` and `fill1` applied to the reply. Typos must not touch the object or the place.

Report Q3 only. Q4 repeats the same judgment.

### G6. Gate rule [Frozen]

**Pass** = few-shot `qwen3_base` on the test set reaches both:
- binary accuracy ≥ 70%
- both worlds correct ≥ 50%

**Pass:** propose Part H at STOP 1.
**Fail:** the result is still useful: the likelihood handles *what someone wants* but not *whether they are being honest*. CLIPS stays the theory-of-mind result, and Parts A–C go on unchanged.

### Predictions

- **P-G1.** The 8B teacher **fails** on "both worlds correct" (< 50%). It respected "not X" for area and food in 4% and 0% of units (P-B4), and W = absent is a negation.
- **P-G2.** The judged `qwen3_inst` with the hint beats the same prompt without it by ≥ 10 points of binary accuracy.
- **P-G3.** The current student scores within 10 points of 50% binary accuracy.

**If P-G1 holds,** run one diagnosis on development only: where the narrative says where the object really was, reword W = absent as `{S} knows that the {object} is {actual place}.` If this repairs the score, the failure is negation, not theory of mind. Report it. It does not change the gate.

## 3. Part A: three new MultiWOZ domains

### A1. Domain registry

New module `multiwoz/domains.py`. Each entry holds: goal key, slots, base text, value pools, few-shot source, simulator header, protected slot values, negation templates. The modules that hard-code restaurant (`corpus`, `hypotheses`, `sim`, `semantic`, `typv0`, `reference`, `dec_negation`, `wk_student_data`) take a domain argument that defaults to restaurant.

| Domain | Slots | Not used |
|---|---|---|
| hotel | area, pricerange, stars, parking, internet | `type` |
| train | departure, destination, day, leaveAt, arriveBy | – |
| taxi | departure, destination, leaveAt, arriveBy | – |

**Why hotel drops `type`:** people say "hotel" for any place to stay. In 12 of the 82 first turns that name the type, it contradicts the goal, nearly always "hotel" for a guesthouse goal.

### A2. Items [Frozen]

The restaurant "clean" rule: `SNG` dialogues with only that domain in the goal, no `name`, no `fail_info`, at least 2 constrained slots, first user turn.

- **hotel:** all 233.
- **train:** 235 drawn from 345.
- **taxi:** 235 drawn from the 426 left after its few-shot examples are removed.

Slot status (named, omitted, dontcare) and mismatches follow `corpus.turn_status` and `slot_match`. Keep mismatched items, as restaurant does, and report the main metrics with and without them. Taxi has the most: 56 of 434 items, many of them only spelling ("la margarita").

### A3. Hypotheses [Frozen texts]

- **hotel:** `The user wants to find a[n] [PRICE ]place to stay[ in the {area} of town][ with {a rating of N stars, free parking, free wifi}].` For `no` values, add `The user does not need free parking.` (or `free wifi`, or `free parking or free wifi`).
- **train:** `The user wants to find a train[ from {departure}][ to {destination}][ on {Day}][, leaving after {time}][, arriving by {time}].`
- **taxi:** `The user wants to book a taxi[ from {departure}][ to {destination}][, leaving after {time}][, arriving by {time}].`

Rules:
- `1 star` is singular. Place names stay lower case, as in the corpus.
- Same rows as restaurant (G, minus:X, broad, contra, tie), in the `impl` wording only.
- **Times are not bucketed.** Each item compares only a few hypotheses, so the open value set is not a problem. A changed time must differ by at least 2 hours.
- A changed departure must not equal the destination, and the reverse. For train, one end is always Cambridge (4,096 of 4,096 goals), so change only the other end.
- Drop the pool values `24:00` to `24:45`, which are not valid times.

Render every goal first and read 20 per domain. On 28 Dec these templates gave a different text for every removed slot on all items.

### A4. Prompts and few-shot examples

Restaurant's `F_header` with only the assistant changed: "a hotel booking assistant", "a train booking assistant", "a taxi booking assistant".

- **hotel, train:** 8 examples by `sim.select_fewshot`'s rule from MUL/PMUL train-split openings (309 and 1,101 candidates). All train goals have 4 slots, so for train draw 8 without the 2/3-slot balance.
- **taxi:** no MUL or PMUL dialogue qualifies. Draw 8 from the 325 single-domain taxi items in the train split and **remove them from the probe items**.
- At least two examples per domain must omit a constrained slot.

### A5. Is each domain informative?

Score the human turns with `qwen3_base`·F and `qwen3_06_base`·F (~5,100 rows per model). Report per domain, next to restaurant:
- top-1 on G, mean log P(G), contradiction log BF
- **cost of removing a named slot:** median S(minus:X) − S(G) in nats, per slot
- flips under `typo1`, `fill1` and `para1`
- the 8B − 0.6B difference on each, with item-bootstrap intervals

**`size_kept` is reported for hotel only.** It needs the rate at which people name a slot when they have no preference about it. Every train goal constrains 4 slots and every taxi goal 3, so that rate does not exist for departure, destination or day.

**Context for the report:** on restaurant the untrained 0.6B already matches the 8B model on goal inference (top-1 47% against 44%), and it does on CLIPS too. If that repeats here, goal inference does not show what training adds. The student's case then rests on robustness, agreement with the teacher and cost. Put the untrained 0.6B in **every** table of this week's report.

### A6. Negation units

As B2: an omitted slot X, one affirmation and two negations.

| Slot | Affirm | Negate 1 | Negate 2 |
|---|---|---|---|
| hotel area, pricerange | restaurant's templates | same | same |
| hotel stars | `I'd like {x} stars.` | `I don't want {x} stars.` | `Anything but {x} stars, please.` |
| hotel parking, internet | `I'd like free parking.` | `I don't need parking.` | `Parking is not necessary.` |
| train day | `On {x}, please.` | `Not on {x}, though.` | `Any day except {x}.` |
| train, taxi departure or destination | `{From/To} {x}, please.` | `Not {from/to} {x}, though.` | `Anywhere except {x}.` |

For parking and internet, X is `yes`, and the contrast is the base text without that slot. Report these two apart: "I don't need parking" is a weaker statement than "not in the north".

### Predictions

- **P-A1.** Removing a named slot costs `qwen3_base` more than 0 nats (median, interval above 0) for every slot in all three domains.
- **P-A2.** The untrained 0.6B is within 5 points of 8B on top-1 in at least two of the three domains.
- **P-A3.** `qwen3_base` respects negation less often for places (departure, destination) than for hotel parking and internet.

## 4. Part B: training data for the new domains

**Training goals are synthetic, not the probe goals.** Restaurant trains on the probe items' own hypotheses. With new domains we can be stricter:
- Draw slot patterns from the probe goals' distribution and values independently from the pools, seed 20270104.
- Reject any goal equal to a probe goal.
- Include G, minus:X, broad, contra and tie texts until there are **463 distinct texts per domain**, the same number as restaurant. Hotel's space is smaller; if 463 is not reachable, report the number reached.
- **Held-out values:** 20% of taxi places and 2 of the 12 non-Cambridge train stations never appear in training. This is restaurant's held-out-food test. Report seen and unseen values separately.

Then, per domain:

| Step | What | Size per domain |
|---|---|---|
| B1 `hsample` | 64 samples per text from `qwen3_base`·F, each scored under its own text and under `chat` | ~29,600 samples |
| B2 `xscore` | the first 32 samples of each text under 5 other texts | ~74,000 pairs |
| B3 `aug-para` | C1's paraphraser and training filler bank | ~29,600 samples |
| B4 statistics | H, σ and the clip per domain, by `dec_refs.reference_stats` | CPU |

- The five other texts: contra or tie texts of the same goal first, then its minus texts, then random texts of the domain.
- **`chat` is the same sentence in every domain**, placed in that domain's own prompt.
- The paraphrase check keeps the slot values: places, times, days, numbers and yes/no needs. Report the share of kept paraphrases that change only case or punctuation. It was 61% in CLIPS.

**Prediction P-B1.** `chat` removes at least 80% of the message-only variance in each new domain (Var(s)/Var(S) ≤ 0.20; restaurant 0.094, CLIPS 0.53–0.66).

## 5. Part C: training and transfer

### C1. Runs

| Run | Trained on | Held out | Seeds |
|---|---|---|---|
| `ALL6` | restaurant, hotel, train, taxi, mDKG, VH | – | 2 |
| `LODO-tt` | all but train and taxi | **train + taxi** | 2 |
| `LODO-train` | all but train | train (taxi stays in) | 1 |
| `LODO-hotel` | all but hotel | hotel | 1 |
| `LODO-r6` | all but restaurant | restaurant | 1 |
| `LODO-clips` | the four MultiWOZ domains | mDKG + VH | 1 |
| `hotel-only`, `train-only`, `taxi-only` | one domain | – (ceilings) | 1 each |

That is 11 runs. Why train and taxi leave together: they share departure, destination and time slots. `LODO-train` against `LODO-tt` measures how much of the transfer to train comes from taxi.

Keep the existing December runs for comparison: restaurant-only, `ALL` (3 domains), `LODO-r` and `LODO-v`.

Two epochs and proportional sampling, as before. Raise the job time limit to 4 hours: `ALL6` has about 700,000 pairs, against 266,000 for restaurant alone.

### C2. Evaluation

- **MultiWOZ domains:** Spearman with the teacher, top-1, mean log P(G), contradiction log BF, cost of removing a named slot, flips (`para1`, `typo1`, `fill2`, hypothesis rewording), negation. For held-out domains use both the oracle σ and the transferred σ (the mean of the training domains).
- **CLIPS:** D3's evaluation, unchanged.
- **MuMA-ToM:** `ALL6` on Part G's test set, only as a zero-shot row.
- **Every table includes** `qwen3_base`, the untrained `qwen3_06_base` and the single-domain ceiling.

**Paraphrases and rewordings of human turns** in the new domains come from the local `qwen25_inst` paraphraser with the slot check, not from the API. Restaurant's came from Claude, so flip rates are comparable within a domain but not across that line. Say so in the report.

### Predictions

- **P-C1.** `ALL6` stays within 0.02 Spearman of each single-domain ceiling in the four MultiWOZ domains. Within means not more than 0.02 *below*.
- **P-C2.** `ALL6` keeps CLIPS: P(true goal) no more than 0.03 below December's `ALL` (0.67 in both domains).
- **P-C3.** `LODO-r6` ranks restaurant pairs far better than December's `LODO-r`: Spearman ≥ 0.80, against 0.54.
- **P-C4.** `LODO-tt` transfers worse than `LODO-train`: train Spearman lower by ≥ 0.05.
- **P-C5.** `LODO-hotel` reaches Spearman ≥ 0.80 on hotel.
- **P-C6.** `LODO-clips` stays weaker on VH than `ALL6` by ≥ 0.05 P(true goal). MultiWOZ breadth does not replace a different kind of language.

**How to read them.** P-C3 and P-C5 passing means the student handles new slots and values within booking requests. Only P-C6 and Part G speak to new *kinds* of language. Do not describe hotel, train and taxi as three independent new domains: they share one corpus, one crowd and one task.

## 6. Part H (only if G passes; outline)

Add theory of mind as a seventh training domain, with MuMA-ToM kept as the test set:
- a generator of synthetic scenes (asker, speaker, object, place, W, goal) that shares no object–place pair with MuMA-ToM
- teacher samples, cross scores and statistics as in Part B
- `ALL6 + tom` against `ALL6` on MuMA-ToM's 100 test conversations

Write a separate plan with predictions at STOP 4.

## 7. Report

`docs/week_jan04_results/summary.md`, opening with four lines:
- whether the likelihood can read helping against misleading
- whether hotel, train and taxi work, and what the untrained 0.6B already does there
- whether one student stays stable over six domains
- what transfers to unseen domains, and what does not

**Figures** (`.png`, `.pdf`, `.csv`):
1. Part G: binary accuracy and both-worlds-correct per scorer, judged and generative in different colours, with the 54% floor.
2. Cost of removing a named slot, per slot and domain, for 8B, 0.6B and `ALL6`.
3. Spearman matrix: run × test domain, held-out cells outlined.
4. P(true goal) on CLIPS: 8B, untrained 0.6B, December's `ALL`, `ALL6`, `LODO-clips`.

Then the scorecard, notes for Xuan and all deviations.

**`slack_update_jan.md`:** at most 8 lines, casual, not sent. It should:
- say that MuMA-ToM's belief questions can be solved by word overlap, and that LIMP uses a judged likelihood
- give the gate result and the six-domain result in one line each
- ask one question: is reading honesty the kind of theory of mind she wants, or should CLIPS stay the main result?

## Appendix A: counts to verify

| Quantity | Expected |
|---|---|
| MuMA-ToM conversations / with language | 225 / 150 |
| Language questions: belief / social goal | 300 / 300 |
| Word-overlap accuracy on belief questions | 100% |
| Q3 answers: hinder / help / indifferent | 81 / 69 / 0 |
| Clean items: hotel / train / taxi | 233 / 345 / 434 |
| Hotel goals with 2 / 3 / 4 constrained slots | 52 / 144 / 37 |
| Items with a mismatched named slot: hotel / train / taxi | 3 / 20 / 56 |
| Items naming one slot and omitting another: hotel / train / taxi | 200 / 311 / 373 |
| Probe rows after sampling: hotel / train / taxi | 1,599 / ~1,870 / ~1,640 |
| Few-shot candidates: hotel / train / taxi (MUL, PMUL) | 309 / 1,101 / 0 |
| Train stations / days; distinct taxi places | 13 / 7; 230 |

Row counts for train and taxi depend on the seeded draw. Few-shot counts use a rule rebuilt outside the repository, so small differences are expected; report them.

## Appendix B: estimates (measure your own at the smoke runs)

Based on December's logs: about 31–41 scored sequences per second on an H100 MIG slice, and 0.33 s per augmented training step.

| Job | Rough GPU-hours |
|---|---|
| Part G, all local scorers | < 0.5 |
| A5 human-turn and negation scoring | 0.5 |
| B1 sampling and own scores, 3 domains | 2 |
| B2 cross scores, ~222,000 pairs | 2 |
| B3 paraphrases, 3 domains | 0.6 |
| C1 eight multi-domain runs, 1.5–2.4 h each | 16 |
| C1 three single-domain runs | 1 |
| **Total** | **about 23** |

At two GPUs at a time, that is roughly 12 hours of wall time plus queueing. If time is short, drop the second seeds first (about 4 hours), then `LODO-hotel`.

## Appendix C: commands

New command names are suggestions; follow the existing CLI style.

```
git fetch origin && git checkout -b week-jan04 origin/week-dec15
python -m pytest
python -m robust_likelihood.muma download
python -m robust_likelihood.muma prepare                      # G1; writes the answer-free file for G2
python -m robust_likelihood.muma score --model qwen3_base --prompts few,zero
python -m robust_likelihood.muma judge --model qwen3_inst --hint off,on
python -m robust_likelihood.muma report                       # G5-G6 -> STOP 1
python -m robust_likelihood.multiwoz domain-build --domains hotel,train,taxi        # A1-A4, A6, CPU
python -m robust_likelihood.multiwoz domain-score --model qwen3_base --domains hotel,train,taxi
python -m robust_likelihood.multiwoz domain-score --model qwen3_06_base --domains hotel,train,taxi   # -> STOP 2
python -m robust_likelihood.multiwoz domain-hsample --domains hotel,train,taxi      # B1
python -m robust_likelihood.multiwoz domain-xscore --domains hotel,train,taxi       # B2
python -m robust_likelihood.multiwoz domain-aug-para --domains hotel,train,taxi     # B3 -> STOP 3
python -m robust_likelihood.multiwoz student-train --run R-mlp --ref chat --aug on --domains <set> --seed <seed>   # C1, x11
python -m robust_likelihood.multiwoz student-eval --runs <runs>
python -m robust_likelihood.clips student-score --runs <runs> && python -m robust_likelihood.clips student-swap --runs <runs>
python -m robust_likelihood.multiwoz jan-report
```
