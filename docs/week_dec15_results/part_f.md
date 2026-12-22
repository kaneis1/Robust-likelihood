# Week of 15 Dec, Part F: the "all" hypothesis in place of broad

Plan: `docs/week_dec15_plan_addendum_all.md`; interpretations and deviations: `docs/week_dec15_decisions.md` ("Part F interpretations"). Restaurant only; qwen3_base, format F.

**The all text** names 91 foods in 1,208 characters, 318 Qwen3 tokens.

**Broad, all and chat.** Teacher rows: qwen3_base·F, 6 bins of width 1 (cent1B's edges) unless marked. Bin change: share of human pairs whose bin changes; flip: share of items whose top goal changes. Student rows: R-mlp, seed mean ± seed spread over 20261124 and 20261216.

|  | broad | all | chat |
|---|---|---|---|
| H (nats) | -9.26 | -6.22 | -9.92 |
| sigma (nats) | 5.91 | 4.71 | 6.03 |
| Var(s) / Var(S) | 0.091 | 0.058 | 0.094 |
| bin change, typo1 (w = 1) | 10.5% | 17.9% | 16.0% |
| bin change, typo2 (w = 1) | 12.4% | 21.5% | 21.4% |
| bin change, fill2 (w = 1) | 14.1% | 20.9% | 21.1% |
| bin change, para1 (w = 1) | 18.2% | 25.9% | 20.6% |
| flip, para1 (w = 1) | 23.6% | 18.6% | 24.9% |
| flip, typo1 (w = 1) | 16.6% | 14.0% | 21.0% |
| flip, hrewording (w = 1) | 19.6% | 18.3% | 17.9% |
| tie share (w = 1) | 58.7% | 42.6% | 55.7% |
| size kept, named (w = 1) | 1.26 | 1.21 | 1.23 |
| contradiction log BF (w = 1) | 5.94 | 5.60 | 5.72 |
| mean log P(G) (w = 1) | -1.53 | -1.56 | -1.66 |
| negation respected (w = 1) | 16.4% | 19.9% | 16.7% |
| negation respected (continuous) | 32.0% | 32.0% | 32.0% |
| F2 Spearman with S_avg, 235 turns | 0.932 | 0.946 | 0.936 |
| F2 Pearson with S_avg, 235 turns | 0.953 | 0.962 | 0.952 |
| F2 mean S(x \| ref) - S_avg, 235 turns | 6.12 | 3.79 | 6.61 |
| F2 Spearman with S_avg, samples with cross pairs | 0.935 | 0.959 | 0.936 |
| F2 Pearson with S_avg, samples with cross pairs | 0.968 | 0.980 | 0.967 |
| F2 mean S(x \| ref) - S_avg, samples with cross pairs | 7.73 | 4.69 | 8.41 |
| student, aug off: para1 | 1.3% ±0.0 | 1.5% ±0.4 | 2.2% ±0.9 |
| student, aug off: typo1 | 3.6% ±2.1 | 2.8% ±0.4 | 2.1% ±1.7 |
| student, aug off: typo2 | 3.7% ±0.4 | 3.9% ±0.0 | 1.7% ±0.9 |
| student, aug off: fill2 | 1.9% ±0.4 | 1.3% ±0.9 | 1.7% ±0.0 |
| student, aug off: hyp. rewording | 8.5% ±3.3 | 8.0% ±3.6 | 7.6% ±2.1 |
| student, aug off: negation respected | 22.7% ±1.7 | 23.2% ±6.2 | 27.5% ±3.5 |
| student, aug off: size kept | 1.27 ±0.00 | 1.23 ±0.02 | 1.29 ±0.01 |
| student, aug off: contra log BF | 5.81 ±0.08 | 5.54 ±0.16 | 5.90 ±0.06 |
| student, aug off: Spearman with own teacher | 0.943 ±0.002 | 0.934 ±0.002 | 0.931 ±0.004 |
| student, aug on: para1 | 0.9% ±0.9 | 1.3% ±0.0 | 1.7% ±1.7 |
| student, aug on: typo1 | 1.5% ±0.4 | 1.9% ±1.3 | 2.3% ±1.3 |
| student, aug on: typo2 | 1.5% ±0.4 | 1.9% ±1.3 | 2.8% ±1.3 |
| student, aug on: fill2 | 1.5% ±0.4 | 1.3% ±0.0 | 1.7% ±0.9 |
| student, aug on: hyp. rewording | 9.3% ±2.6 | 7.6% ±3.4 | 7.8% ±2.9 |
| student, aug on: negation respected | 24.1% ±5.1 | 26.1% ±2.2 | 29.0% ±2.4 |
| student, aug on: size kept | 1.27 ±0.02 | 1.23 ±0.02 | 1.29 ±0.01 |
| student, aug on: contra log BF | 5.82 ±0.07 | 5.59 ±0.10 | 5.91 ±0.04 |
| student, aug on: Spearman with own teacher | 0.944 ±0.003 | 0.934 ±0.007 | 0.933 ±0.002 |

**Ties and the flip decomposition at w = 1** (share of flip mass).

| Reference | tie share | para1 | typo1 | hyp. rewording |
|---|---|---|---|---|
| broad | 58.7% | tie 100.0%, edge 0.0%, both 0.0% | tie 97.4%, edge 2.6%, both 0.0% | tie 98.1%, edge 1.9%, both 0.0% |
| all | 42.6% | tie 100.0%, edge 0.0%, both 0.0% | tie 97.0%, edge 0.0%, both 3.0% | tie 98.3%, edge 1.4%, both 0.3% |

**Outliers** (A2's audit, R-mlp, aug off, seed 20261124): 86.0% of the all student's top 50 have the teacher's T above all's clip, against 9.4% of the 2,355 human pairs; for broad 32.0%, against 3.1%.

## Prediction scorecard

| ID | Prediction | Result |
|---|---|---|
| P-F1 | under all, the teacher's continuous posteriors equal broad's: max \|Delta log P\| < 1e-6 per item (code check) | pass |
| P-F2 | all cancels at least as much utterance-only variance as broad: Var(s)/Var(S) <= 0.091 | pass |
| P-F3 | S(u \| all) tracks S_avg(u) better than broad: higher Spearman over the 235 turns, and at least 0.9 | pass |
| P-F4 | one typo moves a pair to another bin (w = 1) at most 2 points more often under all than under broad | fail |
| P-F5 | the all students match the broad students within the noise floor, cell by cell (five flip rates, negation respected), with size kept >= 1.2 and contradiction log BF >= 5.5 | pass |

**Decision.** Broad stays (all replaces broad as the restaurant reference if P-F1, P-F2, P-F4 and P-F5 pass).

## Deviations

- Student-eval of the four all runs writes metrics_f4.json, not metrics_f.json: Part F's own report writes metrics_f.json.
- dec-refs with all writes metrics_f3.json and dec-binning --ref all metrics_f3_binning.json, so Part B's metrics_b.json and Part A's metrics_a1.json stay as they were.
- F1 scores only all, so a refscore group's batch holds 2 sequences (B1's held 4) and a negation unit's batch holds its hypotheses and all; each all comparison stays inside F1's own batches.
- The outlier audit's teacher-idiosyncratic check is left out for the all student: the other models' T is broad-centered.
