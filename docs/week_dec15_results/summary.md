# Week of 15 Dec: why bins hurt, student outliers, a null reference, augmentation, and a second domain

- **Why bins hurt:** the bin width, not the number of bins. At w = 1 sigma (the 6 bins used so far) a paraphrase changes the top goal for 23.6% of human pairs, against 5.2% with the continuous score. Bins of w <= 0.25 behave like the continuous score; wider bins flip less only by losing accuracy (top-1 31% at w >= 2, against 44%).
- **The student's outliers:** R-mlp's 50 largest gaps to its teacher are pairs where the teacher's T is above the clip (10.5 times their share of all pairs) or the turn is long (2.7 times). For 52% of them, two other 8B user models agree with the student more than with the teacher. The three students share few of them (Jaccard 0.18-0.41).
- **A null reference, and negations:** the chat null removes as much of the message-only variance as broad (it leaves 9.4% against 9.1%), but one typo moves more scores into another bin (16.0% against 10.5%). Negation fails in the teacher itself: Qwen3-8B-Base respects "not X" for area and food in 4% and 0% of units, and the students do worse (8-22% against 32% overall).
- **Augmentation instead of centering:** for noise in the message, yes. With no reference and augmentation on, para1, typo1 and fill2 flip at most 0.9 points more often than broad without augmentation (P-C1 passes), but rewording a hypothesis flips the top goal twice as often (17.6% against 8.5%) and negation is respected less (13% against 23%). Part D therefore uses chat + augmentation, the user's choice.
- **Training across domains:** it works. One student trained on restaurant, mDKG and VH matches the restaurant-only student on restaurant (Spearman 0.930 against 0.934) and matches or beats Qwen3-8B-Base on CLIPS goal inference (mean P(true goal) 0.67 against 0.66 on mDKG, 0.67 against 0.63 on VH). Leaving mDKG out of training costs nothing (0.68); leaving VH out costs 0.10 (0.57); a student that never saw restaurant ranks restaurant pairs poorly (Spearman 0.54).
- **Addendum, the "all" reference (Part F, `part_f.md`):** a sentence naming all 91 foods, every area and every price range leaves less message-only variance than broad (5.8% against 9.1%) and tracks the average score over hypotheses better (Spearman 0.946 against 0.932), and students trained on it match broad's. But one typo changes the bin of 17.9% of pairs, against 10.5% (P-F4 fails), so broad stays.

Plan: `docs/week_dec15_plan.md`; decisions, interpretations and deviations: `docs/week_dec15_decisions.md`. Intervals: item bootstrap, 2,000 replicates, seed 20261215, unless a table says otherwise.

## Part A: why bins hurt, and the student's outliers

**A1. Bin width** (fixed edges; the teacher is cent1B, w in units of its sigma). Flip: share of human pairs whose top goal changes.

| Score | para1 flip | hyp. rewording flip | typo1 flip | mean log P(G) | top-1 |
|---|---|---|---|---|---|
| continuous | 5.2% | 6.8% | 3.8% | -1.40 | 44.3% |
| bins, w = 0.1 | 4.1% | 7.0% | 4.0% | -1.42 | 44.5% |
| bins, w = 0.25 | 6.4% | 8.8% | 5.6% | -1.39 | 46.3% |
| bins, w = 0.5 | 10.4% | 15.5% | 11.8% | -1.45 | 50.5% |
| bins, w = 1 (24 Nov) | 23.6% | 19.6% | 16.6% | -1.53 | 50.6% |
| bins, w = 2 | 18.9% | 10.8% | 11.5% | -2.19 | 30.8% |
| bins, w = 3 | 13.7% | 8.1% | 9.0% | -2.42 | 30.4% |

Figure: `fig1_bin_width.png`.

**A2. R-mlp's 50 largest gaps to its teacher**, by tag (enrichment: share in the top 50 over the share in all 2,355 pairs; item-bootstrap interval).

| Tag | Top 50 | All pairs | Enrichment |
|---|---|---|---|
| teacher's T above the clip | 16 / 50 | 3.1% | 10.5 [6.3, 16.0] |
| long turn (20+ tokens) | 35 / 50 | 25.9% | 2.7 [2.0, 3.6] |
| negation | 1 / 50 | 0.9% | 2.1 [0.0, 5.8] |
| far from the samples | 1 / 50 | 1.2% | 1.6 [0.0, 7.0] |
| hypothesis with one slot removed | 36 / 50 | 49.3% | 1.5 [1.2, 1.7] |
| contradicting hypothesis | 7 / 50 | 9.7% | 1.4 [0.5, 2.4] |
| named:2 | 48 / 50 | 84.6% | 1.1 [1.0, 1.2] |
| class:tie | 2 / 50 | 5.8% | 0.7 [0.0, 1.7] |
| gold goal | 5 / 50 | 15.2% | 0.7 [0.2, 1.3] |
| named:1 | 2 / 50 | 11.6% | 0.3 [0.0, 1.1] |
| held-out food | 1 / 50 | 7.3% | 0.3 [0.0, 1.0] |

Teacher idiosyncratic (the student is closer than the teacher to both OSim-8B-Mid and UserLM-8B): C-mlp 42.0%, R-lin 60.0%, R-mlp 52.0%. Top-50 overlap (Jaccard): C-mlp|R-lin 0.20, C-mlp|R-mlp 0.18, R-lin|R-mlp 0.41. Figure: `fig2_outliers.png`.

## Part B: a null reference, and negations

**B1. References.** Var ratio: Var(s) / Var(S) over the matched samples, the utterance-only variance a reference leaves. Bin change: share of human pairs whose bin changes at w = 1 (6 bins).

| Reference | H | sigma | Var ratio | typo1 bin change | para1 bin change | size kept (named, 6 bins) | contra log BF (6 bins) |
|---|---|---|---|---|---|---|---|
| none | 32.06 | 19.66 | 1.000 | 69.6% | 25.0% | 1.10 | 5.17 |
| broad | -9.26 | 5.91 | 0.091 | 10.5% | 18.2% | 1.26 | 5.94 |
| chat | -9.92 | 6.03 | 0.094 | 16.0% | 20.6% | 1.23 | 5.72 |
| help | -8.91 | 5.84 | 0.089 | 14.7% | 21.1% | 1.25 | 5.77 |

The continuous posteriors are the same under every reference (max |Delta log P| chat 4e-15, help 4e-15, none 3e-14, P-B1).

**B2. Negations** (272 units; each negation rate over 544 unit-templates). Respected: "not X" lowers B+X against B's other values; mention bias: it raises it.

| Scorer | negation respected | mention bias | affirmation respected | B+X ranks last | respected: area | food | price |
|---|---|---|---|---|---|---|---|
| Qwen3-8B-Base (= teacher, continuous) | 32.0% | 68.0% | 100.0% | 24.3% | 4.1% | 0.0% | 98.8% |
| Qwen3-0.6B-Base | 31.2% | 68.8% | 100.0% | 21.0% | 11.9% | 0.0% | 87.5% |
| OSim-8B-Mid | 27.2% | 72.8% | 100.0% | 11.4% | 15.5% | 0.0% | 70.2% |
| teacher, none, 6 bins | 8.1% | 30.1% | 52.6% | 1.7% | 2.6% | 0.5% | 22.6% |
| teacher, broad, 6 bins | 16.4% | 61.9% | 91.9% | 4.4% | 3.6% | 0.0% | 48.8% |
| teacher, chat, 6 bins | 16.7% | 62.7% | 93.8% | 5.7% | 3.6% | 0.0% | 50.0% |
| teacher, help, 6 bins | 18.8% | 62.3% | 90.1% | 5.5% | 3.1% | 0.0% | 57.1% |
| R-lin (24 Nov) | 8.5% | 91.5% | 100.0% | 8.3% | 0.0% | 0.0% | 27.4% |
| R-mlp (24 Nov) | 21.9% | 78.1% | 100.0% | 22.6% | 0.0% | 0.0% | 70.8% |
| C-mlp (24 Nov) | 11.0% | 89.0% | 100.0% | 11.9% | 0.0% | 0.0% | 35.7% |

Figure: `fig3_negation.png`.

## Part C: augmentation instead of centering

**C1. Augmentation data.** 29,513 training samples. Share with a valid variant: typo1 99.8%, typo2 99.3%, fill1 100.0%, fill2 100.0%, para 77.4%. Valid variants per sample: 5 for 22,788, 4 for 6,577, 3 for 106, 2 for 42. The filler bank shares no sentence with either test set.

**C3. The grid** (R-mlp, primary score). Seed mean ± seed spread (|seed 1 - seed 2|). Flips: share of human pairs whose top goal changes.

| Cell | seeds | Spearman | size kept | contra log BF | mean log P(G) | para1 | typo1 | fill2 | hyp. rew. | neg. respected |
|---|---|---|---|---|---|---|---|---|---|---|
| none, aug off | 20261124, 20261216 | 0.987 ±0.000 | 1.24 ±0.01 | 5.81 ±0.01 | -1.24 ±0.05 | 2.6% ±1.7 | 3.6% ±0.4 | 2.1% ±0.0 | 15.8% ±5.6 | 18.6% ±1.8 |
| broad, aug off | 20261124, 20261216 | 0.943 ±0.002 | 1.27 ±0.00 | 5.81 ±0.08 | -1.27 ±0.01 | 1.3% ±0.0 | 3.6% ±2.1 | 1.9% ±0.4 | 8.5% ±3.3 | 22.7% ±1.7 |
| chat, aug off | 20261124, 20261216 | 0.931 ±0.004 | 1.29 ±0.01 | 5.90 ±0.06 | -1.28 ±0.01 | 2.2% ±0.9 | 2.1% ±1.7 | 1.7% ±0.0 | 7.6% ±2.1 | 27.5% ±3.5 |
| none, aug on | 20261124, 20261216 | 0.974 ±0.001 | 1.22 ±0.01 | 5.61 ±0.07 | -1.19 ±0.00 | 2.0% ±0.4 | 3.4% ±0.0 | 2.8% ±2.1 | 17.6% ±8.5 | 13.1% ±1.8 |
| broad, aug on | 20261124, 20261216 | 0.944 ±0.003 | 1.27 ±0.02 | 5.82 ±0.07 | -1.25 ±0.04 | 0.9% ±0.9 | 1.5% ±0.4 | 1.5% ±0.4 | 9.3% ±2.6 | 24.1% ±5.1 |
| chat, aug on | 20261124, 20261216 | 0.933 ±0.002 | 1.29 ±0.01 | 5.91 ±0.04 | -1.29 ±0.04 | 1.7% ±1.7 | 2.3% ±1.3 | 1.7% ±0.9 | 7.8% ±2.9 | 29.0% ±2.4 |

Missing cells: none. Figure: `fig4_grid.png`.

## Part D: CLIPS as domains 2 and 3

**D1. Pools** (each domain's own samples).

| Domain | Reference | H | sigma | clip | Var ratio |
|---|---|---|---|---|---|
| mDKG | chat | -41.65 | 9.75 | [-2.03, 4.27] | 0.659 |
| mDKG | none | 12.68 | 12.03 | [-0.85, 4.96] | 1.000 |
| VH | chat | -37.33 | 7.50 | [-2.45, 4.17] | 0.530 |
| VH | none | 11.61 | 10.34 | [-0.82, 5.45] | 1.000 |

**D3. Goal inference** (mean P(true goal)).

| Scorer | sigma | mDKG CLIPS | mDKG language | VH CLIPS | VH language |
|---|---|---|---|---|---|
| Qwen3-8B-Base | – | 0.66 | 0.47 | 0.63 | 0.37 |
| Qwen3-0.6B-Base | – | 0.68 | 0.48 | 0.61 | 0.36 |
| restaurant-only (chat, aug on) | oracle | 0.60 | 0.45 | 0.48 | 0.26 |
| restaurant-only (chat, aug on) | transferred | 0.53 | 0.41 | 0.44 | 0.23 |
| ALL (chat, aug on) | oracle | 0.67 | 0.47 | 0.67 | 0.41 |
| LODO-r (chat, aug on) | oracle | 0.67 | 0.47 | 0.67 | 0.41 |
| LODO-m (chat, aug on) | oracle | 0.68 | 0.48 | 0.67 | 0.41 |
| LODO-m (chat, aug on) | transferred | 0.68 | 0.47 | – | – |
| LODO-v (chat, aug on) | oracle | 0.67 | 0.47 | 0.57 | 0.32 |
| LODO-v (chat, aug on) | transferred | – | – | 0.57 | 0.33 |
| restaurant-only (none, aug on) | oracle | 0.33 | 0.22 | 0.43 | 0.23 |
| restaurant-only (none, aug on) | transferred | 0.32 | 0.21 | 0.54 | 0.32 |
| ALL (none, aug on) | oracle | 0.67 | 0.47 | 0.66 | 0.40 |
| LODO-r (none, aug on) | oracle | 0.67 | 0.47 | 0.65 | 0.39 |
| LODO-m (none, aug on) | oracle | 0.68 | 0.47 | 0.66 | 0.40 |
| LODO-m (none, aug on) | transferred | 0.68 | 0.48 | – | – |
| LODO-v (none, aug on) | oracle | 0.67 | 0.47 | 0.60 | 0.35 |
| LODO-v (none, aug on) | transferred | – | – | 0.61 | 0.35 |

**Human correlation and robustness** (argmax flips of P(goal) under each perturbation).

| Scorer | sigma | mDKG goal r | mDKG para1 | typo1 | fill1 | VH para1 | typo1 | fill1 |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B-Base | – | 0.83 | 0.0% | 0.0% | 0.0% | 6.1% | 0.0% | 2.9% |
| Qwen3-0.6B-Base | – | 0.88 | 0.0% | 0.0% | 0.0% | 3.0% | 5.3% | 11.4% |
| restaurant-only (chat, aug on) | oracle | 0.75 | 0.0% | 6.9% | 0.0% | 6.1% | 0.0% | 5.7% |
| restaurant-only (chat, aug on) | transferred | 0.65 | 0.0% | 13.8% | 0.0% | 6.1% | 0.0% | 2.9% |
| ALL (chat, aug on) | oracle | 0.87 | 3.6% | 3.4% | 0.0% | 6.1% | 0.0% | 2.9% |
| LODO-r (chat, aug on) | oracle | 0.87 | 0.0% | 0.0% | 0.0% | 3.0% | 5.3% | 0.0% |
| LODO-m (chat, aug on) | oracle | 0.88 | 0.0% | 0.0% | 0.0% | 3.0% | 0.0% | 0.0% |
| LODO-m (chat, aug on) | transferred | 0.88 | 0.0% | 0.0% | 0.0% | – | – | – |
| LODO-v (chat, aug on) | oracle | 0.87 | 3.6% | 3.4% | 0.0% | 6.1% | 5.3% | 2.9% |
| LODO-v (chat, aug on) | transferred | – | – | – | – | 6.1% | 5.3% | 2.9% |
| restaurant-only (none, aug on) | oracle | 0.18 | 3.6% | 6.9% | 3.3% | 3.0% | 5.3% | 0.0% |
| restaurant-only (none, aug on) | transferred | 0.15 | 7.1% | 6.9% | 6.7% | 6.1% | 0.0% | 8.6% |
| ALL (none, aug on) | oracle | 0.87 | 3.6% | 0.0% | 3.3% | 3.0% | 0.0% | 5.7% |
| LODO-r (none, aug on) | oracle | 0.88 | 3.6% | 0.0% | 0.0% | 3.0% | 10.5% | 0.0% |
| LODO-m (none, aug on) | oracle | 0.88 | 0.0% | 0.0% | 0.0% | 9.1% | 10.5% | 5.7% |
| LODO-m (none, aug on) | transferred | 0.88 | 0.0% | 0.0% | 0.0% | – | – | – |
| LODO-v (none, aug on) | oracle | 0.87 | 0.0% | 0.0% | 0.0% | 9.1% | 10.5% | 11.4% |
| LODO-v (none, aug on) | transferred | – | – | – | – | 6.1% | 15.8% | 11.4% |

Figure: `fig5_clips.png`.

**Restaurant** (C3 metrics).

| Run | Spearman | size kept | para1 | typo1 | fill2 | neg. respected |
|---|---|---|---|---|---|---|
| restaurant-only (chat, aug on) | 0.934 | 1.29 | 2.6% | 3.0% | 2.1% | 27.8% |
| ALL (chat, aug on) | 0.930 | 1.31 | 2.2% | 2.6% | 1.3% | 22.1% |
| LODO-r (chat, aug on) | 0.540 | 0.74 | 7.9% | 7.2% | 10.2% | 2.6% |
| LODO-m (chat, aug on) | 0.935 | 1.30 | 0.9% | 1.7% | 1.7% | 23.5% |
| LODO-v (chat, aug on) | 0.932 | 1.28 | 1.7% | 1.7% | 1.7% | 17.8% |
| restaurant-only (none, aug on) | 0.974 | 1.23 | 1.7% | 3.4% | 3.8% | 14.0% |
| ALL (none, aug on) | 0.979 | 1.24 | 1.3% | 2.1% | 2.1% | 11.6% |
| LODO-r (none, aug on) | 0.846 | 3.60 | 4.4% | 3.8% | 6.4% | 6.1% |
| LODO-m (none, aug on) | 0.977 | 1.31 | 0.4% | 1.3% | 2.1% | 14.3% |
| LODO-v (none, aug on) | 0.978 | 1.28 | 1.3% | 2.1% | 2.6% | 18.4% |

## Prediction scorecard

| ID | Prediction | Result |
|---|---|---|
| P-A1 | under para1 and hypothesis rewording, no binned w has both a lower flip rate and a higher mean log P(G) than the continuous score | pass |
| P-A2 | for w <= 1, the observed bin-change rate (random offsets) is within 3 points of the edge-crossing prediction min(1, \|Delta T\|/w) | pass |
| P-A3 | at w = 1, at least half of para1 flips (TV-weighted) come from shifts under 0.25 in T for every hypothesis | fail |
| P-A4 | at least 25% of R-mlp's top 50 have the teacher's T above the clip (2.07) | pass |
| P-A5 | the three students' top-50 sets overlap with Jaccard >= 0.4 pairwise | fail |
| P-B1 | continuous posteriors under none, broad, chat and help are identical: max \|Delta log P\| < 1e-6 per item (code check) | pass |
| P-B2 | Var(s)/Var(S): broad < chat < 1 | pass |
| P-B3 | typo1 at w = 1: chat's bin-change rate within 5 points of broad's | fail |
| P-B4 | qwen3_base respects negation in >= 90% of units and affirmation in >= 90% | fail |
| P-B5 | the three existing students respect negation in fewer units than their teacher (continuous, broad), by at least 10 points | pass |
| P-C1 | none+aug matches broad+no-aug: flip rate under para1, typo1, fill2 at most 1 point above; size principle kept >= 1.0; contradiction log BF >= 5 nats | pass |
| P-C2 | without augmentation, none's typo1 flip rate is >= 2 points above broad's | fail |
| P-C3 | augmentation lowers the typo1 flip rate under every reference by >= 1 point and changes clean Spearman by < 0.02 | fail |
| P-C4 | chat+no-aug is within 1 point of broad+no-aug on every flip rate | fail |
| P-C5 | no cell changes the negation-respected share by more than 5 points from broad+no-aug | fail |
| P-D1 (chat, aug on) | ALL matches restaurant-only on restaurant: Spearman within 0.02, flips within 1 point | fail |
| P-D2 (chat, aug on) | ALL on CLIPS: P(g_true) within 0.03 of Qwen3-8B-Base in both domains; mDKG goal r within 0.05 of 8B's | fail |
| P-D3 (chat, aug on) | held out, transferred sigma: LODO-m P(g_true) on mDKG >= 0.55; LODO-v on VH >= 0.50 | pass |
| P-D4 (chat, aug on) | LODO-r reaches Spearman >= 0.5 with the restaurant teacher | pass |
| P-D5 (chat, aug on) | on CLIPS, ALL flips no more often than qwen3_8b under para1, typo1, fill1 | fail |
| P-D1 (none, aug on) | ALL matches restaurant-only on restaurant: Spearman within 0.02, flips within 1 point | fail |
| P-D2 (none, aug on) | ALL on CLIPS: P(g_true) within 0.03 of Qwen3-8B-Base in both domains; mDKG goal r within 0.05 of 8B's | fail |
| P-D3 (none, aug on) | held out, transferred sigma: LODO-m P(g_true) on mDKG >= 0.55; LODO-v on VH >= 0.50 | pass |
| P-D4 (none, aug on) | LODO-r reaches Spearman >= 0.5 with the restaurant teacher | pass |
| P-D5 (none, aug on) | on CLIPS, ALL flips no more often than qwen3_8b under para1, typo1, fill1 | fail |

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
