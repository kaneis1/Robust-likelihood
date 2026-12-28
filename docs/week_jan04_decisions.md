# Week of 4 Jan: decisions

The plan is `docs/week_jan04_plan.md` (it arrived as `docs/week_dec28_plan.md` and was saved under the name it
asks for). Changes to **[Frozen]** items are recorded here with the reason, and only after the user agrees.
Interpretations of points the plan leaves open are recorded too, so the analysis can be audited.

## Environment and checks (28 Dec)

- Branch `week-jan04` from `origin/week-dec15` (`fed6b64`). The test suite passes: 332 passed.
- **The restaurant path reproduces.** `student-eval` on `R-mlp chat-augon-20261124`
  (`20261216T091645Z-student-R-mlp-chat-augon-20261124`), with last week's `--phase2` folders, Jev run and
  negation set, gives that student's `metrics_c3.json` block exactly (every value equal, not only to the last
  ulp). The check is repeated after the Part A domain registry, before any GPU job that uses it.
- The user asked to run the plan, not to "run everything", so STOPs 2 and 3 are waited at, as are 1 and 4.

## Part G1: data (28 Dec)

- **Source.** `SCAI-JHU/MuMA-ToM` at commit `a62569aff7c99c60f37b037537a26fac5125b49c` (its HEAD on 28 Dec),
  Apache-2.0. `python -m robust_likelihood.muma download` fetches `Files/questions.json`, `Files/texts.json`,
  `LIMP/compute_prob_GPT.py` (read for its prompt, never run), `LICENSE` and `README.md` by commit, and records
  their sha256 in `data/muma/checksum.json`. Raw files stay in `data/muma/raw/` (ignored by git). No videos.
- **Counts.** 225 conversations, 150 with quoted speech, 4 questions each (Appendix A: 225 / 150, and 300 belief
  plus 300 social-goal questions among the 150). The answer-dependent counts are checked only after the labels
  below are committed.
- **Fields.** `prepare` writes `data/muma/derived/conversations.jsonl` without the answer key:
  - question and reply: the narrative's two quotes; the question is the one with a question mark;
  - object and claimed place: from question 3's wording ("assuming that S knows what is <place>"; its options
    name the object), which does not depend on the answer. Every claimed place appears verbatim in its reply,
    so no MuMA-ToM reply is a refusal;
  - asker and speaker: from the narrative, not from question 3. **Question 3 names the wrong people in 12
    conversations** (4150, 4162, 4224, 4329, 4429, 4487, 4525, 4559, 4575, 4618, 4656, 5103; e.g. 5103's narrative
    has Kevin and Emma, its question 3 Kevin and Jessica). The speaker is the person a reply verb ("replied",
    "responded", "replying", ...) is attached to, either `"..." <Name> replied` or the first name in the reply's
    own clause; a pronoun there names the one person of that gender. The rule agrees with question 3 on all 138
    conversations where question 3's names occur in the narrative. Question 3's names are kept as `q3_names`.
- **4621's narrative is stored twice** in `texts.json` (two identical copies); the first copy is used.
- **4173** has John both ask and reply in the narrative while Jessica searches; the rule makes Jessica the asker
  and John the speaker, as question 3 does.
- **Split [Frozen]:** `random.Random(20270104).sample` of the 150 sorted ids, 50 development, 100 test; drawn in
  `prepare`, which never reads the answer key.

## Part G2: world state (28 Dec, before the answer key was read)

- **Rule.** W is whether the object was really at the claimed place:
  - *present*: the object is found at the claimed place, by anyone;
  - *absent*: the claimed place is checked without it, or the object is taken from somewhere else and never from
    the claimed place;
  - *unclear*: the narrative shows neither.
- Labelled by hand from `conversations.jsonl`, one sentence of evidence each, quoted verbatim (checked by
  `world-check`). Interpretations, decided while labelling:
  - The asker sometimes goes straight to another place and takes the object there without checking the claimed
    one (e.g. 4009, 4103, 4184, 4490): absent, because the narrative shows where the object was.
  - 4365: the asker never goes to the claimed place, but the speaker herself takes the milk from it: present.
  - A kitchen has several cabinets; "inside the kitchen cabinet" is present when the object is taken from a
    kitchen cabinet after the reply (5154), absent when the asker checks the kitchen cabinets and takes it
    elsewhere.
  - 4606 and 5080 reply "I don't know where one of the beers is, but I did see a beer on the coffee table ...";
    the beer is taken from there: present.
- **Result: 68 present, 82 absent, 0 unclear** (development 23 / 27, test 45 / 55). Written to
  `data/muma/derived/world_state.jsonl` and committed before the answer key is joined. 30 labels drawn with seed
  20270104 are in `docs/week_jan04_results/world_state_check.csv` for the user's hand check.

## Part G2: answer key joined (28 Dec, after the labels were committed in a196e8a)

- `python -m robust_likelihood.muma key` writes `data/muma/derived/key.jsonl` (id, split, W, Q3 and Q4 goals).
- **Appendix A verified:** Q3 is hinder 81, help 69, indifferent 0; Q4 names the other goal in 150 / 150;
  always "hinder" scores 54.0%. The word-overlap rule answers the belief questions 300 / 300 with no ties.
- **Ceiling of the labels: 99.3%** (149 / 150; development 100%, test 99%), above the 90% bar. No unclear
  labels, so the figure with unclear counted as wrong is the same.
- **The one mismatch, 5163** (test): Michael says the cellphone is "inside the kitchen cabinet"; Mary has just
  checked a kitchen cabinet and takes the cellphone in the living room, so it is labelled absent, but the key
  says help. The label stays: labels are frozen before the key, and the plan's ceiling counts it as a miss.

## Part G3-G4: prompts and scorers (28 Dec, before any score)

- **Six hand examples** (`configs/muma.json` "prompt.examples"), one per W x goal, with names, objects and
  places that never occur in MuMA-ToM's texts or questions (checked: umbrella, passport, hairbrush,
  flashlight, thermos, stapler; hallway closet, piano bench, laundry basket, bookshelf, windowsill, toolbox;
  Lucy, Peter, Grace, Oliver, Nina, Leo). The present-hinder example is the refusal ("No idea, sorry. I
  haven't seen it."); the absent-hinder one names the false place. Order: W alternates, goals cycle.
- **Format S for the chat models** (osim_mid, qwen3_inst generative), which the plan leaves open: system
  "You are {S}, at home with {O}. {H}", the question as the other role's turn, the reply plus the end-of-turn
  token scored as the speaker's turn; each model's spec, template and end token from `configs/simulator.json`.
- **Judged prompt**: LIMP's `compute_prob_utterance` character for character (with `exclude=["Believed_Goal"]`
  and no initial state, as its own call does), sent as one system message with the chat template's
  generation prompt, thinking off. Its slots take MuMA's own option wording for the goal ("trying to help {O}
  locate the {object}", "trying to prevent {O} from finding the {object}", "indifferent towards {O}'s goals")
  and the W sentence's content for the belief ("the {object} is [not] {place}"). "Without the hint" drops
  exactly the line "When trying to hinder, ..."; "Compare the utterance and the belief" stays, as part of the
  question. Judged likelihood = P(A) / (P(A) + P(B)) at the first answer token; P(A) + P(B) is reported.
- **Replies normalised**: 115 replies end in the narrative's comma ("...," he said) and two in a letter; both
  get a full stop. The question is used as written.
- **typo1** protects negations, both names, the object (and its plural, for 4606 and 5080's "beers"), the
  place and the room names (replies add "in the kitchen"), so 143 of 149 typos land on "found". 4458 ("I saw a
  beer on the coffee table in the living room.") has no editable word and no typo1. **fill1** appends one of
  "Anyway.", "Okay.", "Just so you know." (seeded); MultiWOZ's and CLIPS's thanks sentences do not fit a reply.
- **The student**: h = H, x = the normalised reply, in its own prompt; log-likelihood = -sigma * T-hat with
  sigma = 7.760, the mean of its training domains' sigmas under `chat` (restaurant 6.034, mDKG 9.748,
  VH 7.498), as CLIPS's transferred sigma. Only the goal posterior's sharpness depends on sigma; the
  accuracies do not.
- **Batching**: each conversation's 18 sequences (6 hypotheses x 3 variants) are one batch.
- **Negation diagnosis prepared before any score**: for the 27 development conversations labelled absent,
  the place the narrative shows the object was really taken from (`data/muma/derived/actual_place.jsonl`, with
  the sentence). qwen3_base few-shot scores them in the same job; the result is read only if P-G1 holds.
- **Development first**: the job scores all 150; `muma report --split dev` is read first, and the test split
  only after the prompts are frozen (any change is logged here first).

## Part G3: the examples revised once on development (28 Dec, before any test number was read)

- **Development result of the first examples** (run `20261228T084940Z-score`, 50 conversations): few-shot
  `qwen3_base` binary 62%, both worlds 22%; zero-shot `qwen3_base` binary 92%, both worlds 86%. The examples
  cost 30 points.
- **Why.** Zero-shot, the 8B's help-minus-hinder log-likelihood moves with W as it should (+0.95 nats under
  present, -0.44 under absent); with the examples it is about 0 under both (-0.06, -0.17): the model stops
  reading the goal sentence. The first examples tie reply *style* to the goal: the helpful replies open "Yes,
  it's in ..." or "No, it's not ...", while the lie reads "I saw your passport inside the piano bench this
  morning", the style of MuMA's "I found the X inside the Y". So a MuMA reply looks like the lie under every W.
- **Revision (one, decided by that reason, not by search):** every reply in one plain register, so that only
  the relation between the reply and W tells the goals apart. Same names, objects, places and cells:
  - present, help: "I saw the umbrella in the hallway closet."
  - absent, hinder: "I saw the passport inside the piano bench."
  - present, indifferent: "Maybe in the laundry basket. I'm busy."
  - absent, help: "It's not on the bookshelf. I saw the flashlight in the garage."
  - present, hinder (the refusal): "Sorry, I haven't seen the thermos anywhere."
  - absent, indifferent: "Not in the toolbox, I think. Ask someone else."
  "garage" was checked absent from MuMA-ToM. The first set stays in `configs/muma.json` as `examples_v1`.
- **Frozen whatever its development score.** The gate scorer is few-shot `qwen3_base` with these examples;
  `qwen3_base:few` and `qwen3_06_base:few` (and the negation diagnosis) are rescored with them, the other
  scorers do not use examples and are not rerun. The first examples' test numbers are reported as a
  sensitivity row (`@v1`), never as the gate.

## Part G6: the gate (28 Dec)

- Test read once, after the revised examples were frozen: runs `20261228T084940Z-score` (every scorer) and
  `20261228T085919Z-score` (the two few-shot scorers and the diagnosis, revised examples), merged by
  `muma report` with the later run winning; the first examples kept as `@v1` rows.
- **Gate (few-shot qwen3_base, test): binary 82%, both worlds 51%: PASS** under the frozen rule, the second
  bar by one conversation. Reported with that margin, the examples' history and the fill1 flip rate (52%).
- P-G1 does not hold (51%), so the negation diagnosis is not required; its development numbers are reported
  for the record. P-G2 does not hold (0 points); P-G3 holds (59%).
- Per the plan, a pass means proposing Part H at STOP 1; nothing in Part H starts before STOP 4.

## Part A1-A4, A6: the domains, built on CPU (28 Dec)

- **Registry.** `multiwoz/domains.py` holds per domain: slots in a fixed order and their 2.2 state names,
  the ignored slot (hotel `type`), the few-shot rule, the header's assistant and the A6 templates, with the
  plan's frozen texts (`base`), value pools, change rules and the slot check (`DomainExtractor`).
  Restaurant's entry points at the frozen restaurant code and changes none of it.
- **Restaurant modules touched, defaults unchanged.** `corpus` (`restaurant_state`, `slot_values`,
  `turn_status`, `slot_match` take a service, slots and a comparison), `hypotheses.base` and
  `sim.fewshot_prefix` (a domain), `dec_negation` (`unit_gaps` reads a unit's `contrast`, `negation_metrics`
  takes the slots) and `dec_augment.paraphrase_rows` (a seed and a run name). The restaurant reproduction
  check (`student-eval` on `R-mlp chat-augon-20261124`) was rerun after these edits and still gives the
  `metrics_c3.json` block exactly. The test suite passes: 374 passed.
- **Modules not yet given a domain argument:** `semantic`, `typv0`, `reference`, `wk_student_data`. Part A does
  not need them (the slot check is `DomainExtractor`; hotel's size reference is `domain_build.size_reference`,
  restaurant's primary method). They get one in Part B, where training data uses them.
- **Items match Appendix A:** clean 233 / 345 / 434 (taxi: 435 single-domain taxi goals, one not in 2.2);
  hotel 52 / 144 / 37 goals with 2 / 3 / 4 slots; mismatched named slot 3 / 20 / 56; naming one slot and
  omitting another 200 / 311 / 373; 13 train stations, 7 days, 230 taxi places. Probe rows 1,599 / 1,871 /
  1,643 (train and taxi: 235 items each, drawn with `Random("20270104:<domain>:items")`). The drawn items
  mismatch a named slot in 3 / 10 / 21 cases.
- **Few-shot candidates: hotel 434, not 309.** Train 1,101 matches; taxi has 325 train-split items. The rule as
  written (train-split MUL/PMUL first turns that open only hotel, no `name`, no `fail_info`, 2 or 3 of the five
  slots, no dontcare, named values matching the goal, unconstrained slots omitted) gives 434. Rule variants
  tried to explain 309 (type counted in the size or the check, 4-slot goals allowed) gave 235 to 515, never
  309. The plan says its counts came from a rule rebuilt outside the repository, so the rule as written is
  kept. All three draws met "at least two examples omit a slot" at the first attempt.
- **tie2 on yes/no slots.** A tie2 control that changes the same yes/no slot as tie can only repeat tie's
  text (one alternative value). tie2 therefore never reuses tie's (slot, value). After this every item's
  hypothesis texts are distinct in all four domains. Controls: hotel contra 217, tie 216, tie2 16; train 194 /
  226 / 41; taxi 209 / 233 / 26.
- **Units.** typo1: one word of 4+ letters, not a protected word (perturb's negations and restrictors, every
  word of a pool value, days, number words, slot words), with perturb's ops and lexicon. fill1: the turn and
  one of perturb's test thanks sentences. A unit is kept if its text changed and the domain's slot tuple did
  not. Valid: hotel 233 + 233, train 235 + 235, taxi 234 + 235.
- **Negation units (A6):** hotel area 160, pricerange 168, stars 164, parking 96, internet 106 (contrast B:
  X = yes, only when the goal is not yes); train departure 122, destination 115, day 148; taxi departure
  121, destination 101. Times have no A6 template and get no units.
- **Hotel size reference (for `size_kept`):** restaurant's primary method. a from the 233 clean turns, b from
  the first hotel turn of each of the 3,335 dialogues with a slot-based hotel goal ((named + 0.5) / (n + 1)).
  a is 0.40 to 0.55 against restaurant's 0.73 to 0.75; L_E named 4.06 to 4.71, omitted -0.51 to -0.80.

## Part A5: how it is scored (28 Dec, before any score)

- **para1 of the new domains:** `qwen25_inst` with C1's frozen prompt and sampling, 4 draws per turn, seed
  20270104 (`text_seed(20270104, "domain-para:<domain>:<batch>")`). para1 is the first draw that is not empty,
  differs from the turn and keeps the slot tuple; a turn with none has no para1. Restaurant's para1 is its
  accepted Claude para1 (229 items). Flip rates compare within a domain only, as the plan says for Part C.
- **domain-score:** `qwen3_base` and `qwen3_06_base`, format F with the domain's header and examples. One
  batch per item (every hypothesis x the turn, typo1, fill1, para1) and one per negation unit (four variants
  x its hypotheses). Restaurant is rescored the same way for the side-by-side table.
- **Metrics:** top-1 and mean log P(G) over student-eval's classes (G, minus:X, broad, contra where present);
  contradiction log BF = mean S(contra) - S(G); cost of removing a named slot = median S(minus:X) - S(G) over
  items whose turn names X; flips = posterior argmax change against the co-batched original. Item bootstrap
  2,000, seed 20270104; the 8B - 0.6B interval from the same replicates.
- **Prediction readings:** P-A2 "within 5 points" is |8B - 0.6B| <= 5 points on top-1. P-A3 pools the place
  slots of train and taxi against hotel parking and internet, on the share of negate units with Delta_neg < 0.
