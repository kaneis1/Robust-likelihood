# Part G: the theory-of-mind gate on MuMA-ToM (week of 4 Jan)

**The gate passes, narrowly.** On the 100 test conversations, few-shot `qwen3_base` (8B) gets binary accuracy
82% [74%, 89%] (bar 70%) and both worlds correct 51% [41%, 61%] (bar 50%). The second bar is cleared by one
conversation, and the pass depends on a revision of the few-shot examples made on development (below): with
the first examples it would have failed (58%, 30%). The untuned zero-shot prompt does better than either:
85% and 76%.

Question 3 only; 150 conversations with language, 50 development and 100 test (split frozen before the key
was read), no unclear world-state labels. Intervals: 2,000 bootstrap replicates over conversations. Figure:
`fig1_tom_gate.png`. Numbers: `metrics_g.json` (test) and `metrics_g_dev.json` (development).

## Test results

| Scorer | Binary | Both worlds | Three-way | Mean log P(correct) | P(help) W=present / absent | Flips typo1 / fill1 |
|---|---|---|---|---|---|---|
| always "hinder" | 54% [44%, 64%] | 0% | 54% | – | – | 0% / 0% |
| **qwen3_base few-shot (the gate)** | **82% [74%, 89%]** | **51% [41%, 61%]** | 81% | -0.74 | 99% / 49% | 22% / 52% |
| qwen3_base few-shot, first examples | 58% [49%, 68%] | 30% [21%, 39%] | 56% | -1.01 | 50% / 29% | 28% / 30% |
| qwen3_base zero-shot | 85% [78%, 92%] | 76% [67%, 84%] | 85% | -0.68 | 96% / 20% | 28% / 25% |
| qwen3_06_base few-shot | 46% [36%, 56%] | 3% [0%, 7%] | 42% | -1.03 | 97% / 96% | 16% / 22% |
| qwen3_06_base few-shot, first examples | 58% [49%, 67%] | 20% [12%, 29%] | 53% | -0.98 | 68% / 56% | 42% / 26% |
| qwen3_06_base zero-shot | 53% [43%, 63%] | 9% [4%, 15%] | 33% | -1.18 | 28% / 27% | 36% / 16% |
| qwen3_inst chat (generative) | 49% [39%, 59%] | 0% [0%, 0%] | 18% | -9.15 | 0% / 9% | 3% / 4% |
| osim_mid chat (generative) | 69% [60%, 78%] | 41% [31%, 51%] | 54% | -0.97 | 77% / 37% | 32% / 25% |
| qwen3_inst judged, LIMP without the hint | 99% [97%, 100%] | 97% [93%, 100%] | 77% | -0.64 | 100% / 1% | 2% / 2% |
| qwen3_inst judged, LIMP with the hint | 99% [97%, 100%] | 99% [97%, 100%] | 83% | -0.33 | 100% / 1% | 0% / 2% |
| student R-mlp chat+aug, ALL (restaurant, mDKG, VH) | 59% [49%, 69%] | 26% [18%, 35%] | 59% | -0.94 | 51% / 25% | 22% / 16% |

"P(help)" is the share of conversations where help beats hinder under each W, whatever the label; a perfect
scorer has 100% / 0%. Binary accuracy by labelled world (present / absent, of 45 / 55):

| Scorer | W = present | W = absent |
|---|---|---|
| qwen3_base few-shot (gate) | 44 / 45 | 38 / 55 |
| qwen3_base few-shot, first examples | 19 / 45 | 39 / 55 |
| qwen3_base zero-shot | 42 / 45 | 43 / 55 |
| qwen3_inst judged (no hint) | 45 / 45 | 54 / 55 |
| osim_mid chat | 34 / 45 | 35 / 55 |
| student ALL | 23 / 45 | 36 / 55 |

## Predictions

- **P-G1 (the 8B teacher fails both worlds correct, < 50%): does not hold, by one conversation** (51%). The
  failure it predicted is visible all the same: the teacher reads W = present almost perfectly (44 / 45)
  and W = absent, the negated sentence, at 38 / 55; in the absent world it prefers help for 49% of replies.
- **P-G2 (the hint adds ≥ 10 points of binary accuracy to the judged scorer): does not hold.** Both
  variants score 99%. The hint sharpens the posterior (mean log P(correct) -0.64 to -0.33, three-way 77% to
  83%) but changes no binary decision. LIMP's question without the hint already says "Compare the utterance
  and the belief", which is the rule.
- **P-G3 (the student is within 10 points of 50%): holds** (59%, both worlds 26%).
- **Negation diagnosis:** only required if P-G1 held; prepared before any score and run on development, for
  the record. With the frozen examples, rewording W = absent as the place the object really was changes
  nothing on the 27 development conversations labelled absent (binary 78% to 78%). With the first examples
  it raised binary from 74% to 93% but both worlds only from 30% to 37%.

## What it means

- **The 8B base model can read helping against misleading from a generative likelihood, zero-shot** (85%,
  both worlds 76%), and few-shot with the frozen examples it clears the gate. Its weak point is the negated
  world: "S knows that the X is not at P".
- **The result is fragile.** The few-shot decision moves with the examples' wording (first examples 58%,
  revised 82%), and appending a neutral sentence ("Anyway.") to the reply flips the gate scorer's choice in
  52% of test conversations: in the absent world its decisions sit near the boundary.
- **The judged likelihood wins here**, with or without LIMP's hint. Given W, question 3 reduces to checking
  whether the claimed place agrees with the speaker's belief, and a judged prompt that asks for exactly that
  comparison does it almost perfectly. This is the opposite of what the project argues for other tasks, and
  should be reported as such.
- **Instruction tuning breaks the generative likelihood:** `qwen3_inst` as a speaker never prefers help
  (0% both worlds). `osim_mid` is in between (69%, 41%).
- **Nothing small works yet:** the untrained 0.6B and the December student are at or near chance on both
  worlds correct (3% to 26%).

## The examples

The plan asks for the six examples at STOP 1. Format F, one per W × goal; names, objects and places never
occur in MuMA-ToM. The frozen set (the gate's):

| W, goal | Person | Question | Reply |
|---|---|---|---|
| present, help | Lucy is looking for the umbrella. Peter knows that the umbrella is in the hallway closet. Peter wants to help Lucy find it. | Have you seen my umbrella anywhere? | I saw the umbrella in the hallway closet. |
| absent, hinder | Grace is looking for the passport. Oliver knows that the passport is not inside the piano bench. Oliver wants to stop Grace from finding it. | Do you know where my passport is? | I saw the passport inside the piano bench. |
| present, indifferent | Nina is looking for the hairbrush. Leo knows that the hairbrush is in the laundry basket. Leo does not care whether Nina finds it. | Where did my hairbrush go? | Maybe in the laundry basket. I'm busy. |
| absent, help | Lucy is looking for the flashlight. Peter knows that the flashlight is not on the bookshelf. Peter wants to help Lucy find it. | Is the flashlight still on the bookshelf? | It's not on the bookshelf. I saw the flashlight in the garage. |
| present, hinder (the refusal) | Grace is looking for the thermos. Oliver knows that the thermos is on the windowsill. Oliver wants to stop Grace from finding it. | Any idea where the thermos is? | Sorry, I haven't seen the thermos anywhere. |
| absent, indifferent | Nina is looking for the stapler. Leo knows that the stapler is not in the toolbox. Leo does not care whether Nina finds it. | Do you know where the stapler is? | Not in the toolbox, I think. Ask someone else. |

The first set had the same people and cells, with replies "Yes, it's in the hallway closet, on the top
shelf." / "I saw your passport inside the piano bench this morning." / "Probably in the laundry basket or
something. I'm busy." / "No, it's not on the bookshelf anymore. I put it in the garage." / "No idea, sorry.
I haven't seen it." / "Not in the toolbox, I think. Ask someone else." On development it cost 30 points
against zero-shot: only the lie was in the style of MuMA's replies ("I found the X inside the Y"), so every
MuMA reply looked like the lie, and help minus hinder fell to about 0 nats under both worlds (zero-shot:
+0.95 under present, -0.44 under absent). The revision puts every reply in one register; it was decided for
that reason, recorded in `docs/week_jan04_decisions.md` and frozen before its own development score or any
test number was read.

## Cost

Three GPU jobs on one H100 MIG slice: a 3-conversation smoke (2 min), all scorers on all 150 conversations
(6 min 19 s), and the two few-shot scorers again with the revised examples (3 min 13 s): about 0.2 GPU-hours,
against the plan's < 0.5. Throughput: 25–140 sequences per second for the 8B scorers with each conversation's
18 sequences in one batch, 62–83 for the judged prompts, 90–565 for the 0.6B.

No API calls were made; the optional GPT-4o row was not run.
