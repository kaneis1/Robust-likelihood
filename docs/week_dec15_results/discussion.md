## Notes for Xuan

1. **Bins hurt through their width (Part A1).**
   - The flip rate under para1 rises from 4.1% at w = 0.1 to 23.6% at w = 1 and falls again to 13.7% at
     w = 3. The 6 bins of the last two weeks (w = 1) sit near the peak. The continuous score flips 5.2%.
   - Fine bins (w <= 0.25) behave like the continuous score. Coarse bins (w >= 2) flip less because most
     pairs share one bin, and they lose accuracy: top-1 falls from 44% to 31%, mean log P(G) from -1.40
     to -2.2 or below. No width beats the continuous score on both counts (P-A1).
   - The edge-crossing model explains the bin changes: for w <= 1 the observed rate is within 3 points of
     min(1, |Delta T| / w) (P-A2).
   - The flips are not small shifts near an edge. At w = 1 only 13% of the para1 flip mass comes from
     pairs where every hypothesis moves by less than 0.25 in T (P-A3 predicted at least half). A
     paraphrase moves T a lot, and the bins turn that into a different top goal.
   - At w = 1 almost every flip forms or breaks a tie at the top: 59% of items have two or more
     hypotheses tied for the top bin on the clean turn, and ties carry 97-100% of the flip mass under
     para1, typo1 and hypothesis rewording.
2. **The student's worst pairs are partly the teacher's (Part A2).**
   - Among R-mlp's 50 largest gaps, 16 have the teacher's T above the clip (3.1% of all pairs) and 35 are
     long turns (26% of all pairs). The student was trained on clipped targets, so it cannot follow the
     teacher above 2.07; that is by design.
   - For 42-60% of each student's top 50, the student is closer than the teacher to both OSim-8B-Mid and
     UserLM-8B. There the teacher is the odd one out.
   - The three students' top 50 overlap little (Jaccard 0.18-0.41; P-A5 asked for 0.4). The outliers
     depend on the student, not only on the data.
3. **The chat null almost replaces broad, but not under a typo (Part B1).**
   - The continuous posteriors are the same under every reference, so a reference matters only for bins
     and for what the student learns.
   - Chat leaves 9.4% of the message-only variance (broad 9.1%, help 8.9%, none 100%).
   - One typo changes the bin of 16.0% of pairs under chat, 14.7% under help and 10.5% under broad
     (P-B3 asked for within 5 points; chat misses by 0.5).
4. **Negation is a teacher problem (Part B2).**
   - Qwen3-8B-Base respects "not X" in 32% of units. By slot: price 99%, area 4%, food 0%. Naming a value
     raises the hypothesis that holds it, even when the turn rejects it (mention bias, 68%). Affirmation
     is respected in 100%.
   - Qwen3-0.6B-Base and OSim-8B-Mid behave the same way (31%, 27%), so this is not specific to one model.
   - The students inherit it and are worse: 8% (R-lin), 22% (R-mlp), 11% (C-mlp).
   - A reference does not fix it, because it does not depend on the hypothesis.
5. **Augmentation replaces centering for noise in the message, not for the hypothesis side (Part C).**
   - Every cell flips rarely under para1, typo1 and fill2 (1-4%), and most differences between cells are
     within the two-seed spread.
   - Without a reference and with augmentation, the student flips at most 0.9 points more often than
     broad without augmentation, and keeps the size principle (1.22) and the contradiction gap (5.6
     nats). P-C1 passes.
   - Without a reference the student is not less robust to typos even without augmentation (typo1 3.6%,
     the same as broad; P-C2 fails). Augmentation lowers typo1 under broad (3.6% to 1.5%) but not under
     none or chat (P-C3 fails). It costs no accuracy (Spearman within 0.013).
   - The reference matters for the hypothesis side. Without one, rewording a hypothesis flips the top
     goal for 16-18% of pairs, against 8-9% under broad and 8% under chat, and negation is respected
     in 13-19% of units, against 23-29%. Chat raises negation by 5-6 points and none lowers it by 4-10
     (P-C5 fails).
   - Section 5.3's rule picked none + augmentation. Its flip score leaves out hypothesis rewording and
     negation, so the user changed Part D's configuration to chat + augmentation. Part D was run under
     both, and the report lists chat first.
6. **One student for three domains (Part D).**
   - `ALL` (restaurant, mDKG and VH) keeps restaurant: Spearman 0.930 against 0.934 for the
     restaurant-only student. Its flips are within 1 point of it, except typo2 (1.7 points fewer) and
     hypothesis rewording (1.1 points more), so P-D1 fails on its two-sided bar.
   - On CLIPS it matches or beats Qwen3-8B-Base: mean P(true goal) 0.67 against 0.66 (mDKG) and 0.67
     against 0.63 (VH), and goal correlation with humans on mDKG 0.87 against 0.83. P-D2 asked for within
     0.03 and fails because the student is 0.04 better on VH.
   - Raw Qwen3-0.6B-Base, the student's backbone, already does as well as 8B on CLIPS (0.68, 0.61, r 0.88),
     so CLIPS goal inference does not separate the scorers much.
   - Held-out domains (P-D3 passes): leaving mDKG out costs nothing (0.68 with the transferred sigma);
     leaving VH out costs 0.10 (0.57, still well above the 0.25 of actions alone). The restaurant-only
     student on CLIPS reaches 0.53 and 0.44 with the transferred sigma.
   - A student that never saw restaurant (`LODO-r`) ranks restaurant pairs with Spearman 0.54 under chat,
     0.85 under none (P-D4 passes at 0.5).
   - CLIPS robustness: `ALL` changes its top goal on 1 of 28 mDKG problems under para1 and 1 of 29 under
     typo1, where 8B changes none (P-D5 fails). There are about 30 problems per domain, so one problem
     is 3 points.
   - Under none instead of chat, goal inference on CLIPS is about the same, except that the
     restaurant-only student does not transfer at all (0.33 on mDKG, goal correlation 0.18).
7. **The all reference does not replace broad (Part F, `part_f.md`).**
   - The all text names the 91 foods, the five areas and the three price ranges (318 tokens). It leaves
     5.8% of the message-only variance (broad 9.1%), and S(u | all) tracks the average score over the
     item's hypotheses better than broad (Spearman 0.946 against 0.932 over the 235 turns; 0.959 against
     0.935 over the samples).
   - The binned teacher under all is less robust to a typo: 17.9% of pairs change bin, against 10.5%
     (P-F4 fails). all's sigma is smaller (4.71 against 5.91), so the same change in s moves T further.
   - Students trained under all match broad's in every cell within the seed noise (P-F5 passes): flips
     1-4%, hypothesis rewording 8%, negation 23-26%. Their largest gaps are mostly pairs above all's clip
     (86% of the top 50, against 9.4% of pairs).
   - The rule needs P-F1, P-F2, P-F4 and P-F5, so broad stays.
8. **Caveats.**
   - First turns only and two seeds per Part C cell; Part D has one seed per run. A seed spread of 1-2
     points is common for the flip rates, so differences of that size are noise.
   - CLIPS paraphrases: 61% of the kept ones change only case or punctuation, because C1's prompt mostly
     lower-cases short commands. Only about 24% of CLIPS samples have a reworded paraphrase.
   - P-D2's and P-D1's bars are two-sided: they fail when the student is better than the comparison,
     not only when it is worse.

## Deviations from the plan

Each is recorded with its reason in `docs/week_dec15_decisions.md`.

- **Part 0.** Five CLIPS tests skip without `external/CLIPS.jl`, not four: a fifth also builds from the
  clone. Locally torch is installed, so the plan's local count does not apply.
- **Matched samples: 29,619, not 29,632** (Appendix A). Thirteen Phase 2 samples were truncated and never
  scored; they were never in broad's pool either, and broad's H, sigma and clip reproduce exactly.
- **Reproduction of `metrics_d.json`** holds to the last digit of a float, not byte for byte, both locally
  and on the cluster; the last digit depends on the platform's floating point.
- **student-predict's "must match"** is read as agreement to bf16 precision (largest gap 0.023), because
  the saved predictions were made in other batches.
- **Two bugs were found and fixed before any affected run:** `student_train` imported `Augmenter` from
  the wrong module, and CLIPS `hsample` set its stop string before the exact-sampling check. A test now
  covers each.
- **Part C took about 9 GPU-hours, not 6.5**: with augmentation a step takes 0.30-0.36 s, against 0.22 s.
- **CLIPS sampling ran early.** `clips hsample` and `clips xscore` were submitted at STOP 2, with the
  user's approval, because neither depends on section 5.3's choice.
- **CLIPS cross pairs: 128,733, not 128,928.** Nine commands have fewer than 32 usable samples among
  samples 0-31, and "first 32" is not topped up.
- **Part D's seed** (20261124) is not set by the plan; it matches the restaurant-only Part C runs.
- **Part D ran under two configurations** at the user's request (STOP 3): section 5.3's choice (none +
  augmentation) and chat + augmentation. On 22 Dec the user made chat + augmentation Part D's
  configuration; `metrics_c.json` keeps the rule's recorded choice.
- **CLIPS paraphrases' keep rule.** C1's slot-tuple check means nothing in CLIPS, so a CLIPS paraphrase
  must keep its protected words instead (the check `clips.perturb` uses for its test units), and no
  variant may equal a CLIPS test unit's text.
- **Part F** (the `all` reference) was added by the addendum, `docs/week_dec15_plan_addendum_all.md`,
  and is reported in `part_f.md`.
