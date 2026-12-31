# Part V · Can Qwen judge a message more robustly than it predicts its words?

Asking Qwen3-8B-Base for a probability improved negation respect from 32.3% to 79.6% on 538 paired edits (**47.2 pp [41.0, 54.2]**).
It respected 99.3% of paired affirmations and changed the contradiction win rate by -3.5 pp [-6.2, -1.3].
With equal prior probabilities, the change in top-1 credit was 14.3 pp [10.1, 18.6] and the change in mean log posterior of the recorded goal was -0.93 [-1.67, -0.26] nats.
On Instruct the negation change was 66.9 pp [62.0, 71.9], and the exact-wording prompt failed the format check on Base and Instruct.

**Recommendation.** Use the verbalized score to test how a model handles rejection. Keep token likelihood as a separate baseline for Bayesian updates. Neither checkpoint meets all the practical margins at the primary floor.

[Four-page brief](part_v.pdf) · [Worked examples](examples.md) · [Scorecard](scorecard.csv) · [Coverage](coverage.csv) · [All estimates](metrics_v.json) · [Run manifest](manifest_v.json) · [Decisions and timing](../week_jan04_partV_decisions.md)

## What the scores measure

On 235 MultiWOZ restaurant first turns, **T** sums the log probabilities of the reply tokens and ending. **V** asks how likely the message is. **E** asks for the probability of those exact words. V and E use the log of the reported number, with a floor of 1e-12. The goal contrast D subtracts the alternative’s score from the recorded goal’s score. A negation counts as respected if it reduces the mentioned value’s advantage over the mean of its alternatives. A tie counts as a failure.

Only Base V minus T on pooled negation is primary. Single-method estimates use all complete observations. Effects use the same complete keys on both sides. Brackets show 95% percentile intervals from 2,000 paired bootstrap draws of whole items (seed 20270104). Parentheses show usable/eligible counts. Rate effects are percentage points (pp). Drift is the median absolute change in D across pairs. The corpus gap averages absolute errors equally over three slots, each named or omitted. Lower drift and smaller gaps are better. Top-1 divides credit equally across tied winners.

## Pilot checks

| Checkpoint | T finite | V strict | E strict | Blocked full methods |
|---|---:|---:|---:|---|
| Base | 1236/1236 (100.00%) | 1231/1236 (99.60%) | 671/1236 (54.29%) | E |
| Instruct | 1236/1236 (100.00%) | 1236/1236 (100.00%) | 1155/1236 (93.45%) | E |

Each numerical method needed at least 98% strict parses. A dash marks an unavailable estimate. Only matching, approved pilot batches carry over to the full results, once.

- Base E failed the pilot (565 truncated).
- Instruct E failed the pilot (81 ambiguous).

## Base

| Outcome | T | V | E | V − T | E − T | V − E |
|---|---|---|---|---|---|---|
| Typo drift | 0.42 [0.39, 0.46] (1044/1044) | 0.00 [0.00, 0.00] (1043/1044) | — | -0.42 [-0.46, -0.38] (1043/1044) | — | — |
| Paraphrase drift | 0.90 [0.82, 0.97] (1015/1015) | 0.05 [0.00, 0.05] (1015/1015) | — | -0.85 [-0.93, -0.77] (1015/1015) | — | — |
| Negation | 32.0% [27.2, 36.9] (544/544) | 79.6% [74.7, 84.2] (538/544) | — | 47.2 pp [41.0, 54.2] (538/544) | — | — |
| Affirmation | 100.0% [100.0, 100.0] (272/272) | 99.3% [98.1, 100.0] (269/272) | — | -0.7 pp [-1.9, 0.0] (269/272) | — | — |
| Mean absolute corpus gap | 0.76 [0.50, 1.03] (581/581) | 5.13 [4.39, 6.09] (581/581) | — | 4.37 [3.64, 5.29] (581/581) | — | — |
| Contradiction win | 98.7% [96.9, 100.0] (228/228) | 95.2% [92.1, 97.8] (228/228) | — | -3.5 pp [-6.2, -1.3] (228/228) | — | — |
| Top-1 / mean log q(G) | 44.7% [38.7, 51.1] (235/235)<br>-1.40 [-1.58, -1.22] (235/235) | 59.0% [54.3, 63.4] (235/235)<br>-2.33 [-3.09, -1.61] (235/235) | — | 14.3 pp [10.1, 18.6] (235/235)<br>-0.93 [-1.67, -0.26] (235/235) | — | — |

**Practical screen** — inconclusive. Minimum paired coverage 98.9%. The primary floor misses the margins for contradiction win, mean log q(G), mean absolute corpus gap. Intervals cross a margin for contradiction win. The conclusion at the primary floor holds at both alternative floors. Requiring strictly positive answers leaves only 0 complete negation edits, below the 95% coverage requirement.

**Coherence** — E did not pass the pilot. The exact-string mass and its scale relative to T are unknown. T log mass is -11.051 across 233 distinct broad-goal turns. V sums to 95.703 on 233 turns. This V sum is descriptive because meanings can overlap.

All-zero vectors fail raw normalization. The floor analysis retains 166 for V. See metrics_v.json for the positive-only, zero-excluded, alternative-floor and mismatch-excluded estimates.

| Ten-card scorer | Mass H1 | Mass H2 | Mean absolute log-ratio error | Mean absolute posterior error |
|---|---:|---:|---:|---:|
| T | 0.01630434 | 0.01636203 | 0.597 | 0.135 |
| V | 1.00000000 | 1.00000000 | 0.000 | 0.000 |
| E (pilot only) | 1.00000000 | 1.00000000 | 0.000 | 0.000 |

### Negation and ties

Respect means the edit lowered the score of the mentioned value X relative to its alternatives. A reversal is stricter. X must lead on affirmation and fall below the alternatives’ mean on negation.

| Slot | Paired edits | T respect | V respect | V − T [95% interval] | V tie | V reversal | V strictly last |
|---|---:|---:|---:|---|---:|---:|---:|
| All | 538 | 32.3% | 79.6% | 47.2 pp [41.0, 54.2] (538/544) | 14.1% | 72.1% | 36.4% |
| Food | 178 | 0.0% | 59.6% | 59.6 pp [50.7, 68.6] (178/182) | 28.7% | 44.4% | 12.4% |
| Area | 192 | 4.2% | 90.6% | 86.5 pp [80.5, 92.0] (192/194) | 4.2% | 90.6% | 40.1% |
| Price | 168 | 98.8% | 88.1% | -10.7 pp [-16.7, -5.1] (168/168) | 10.1% | 80.4% | 57.7% |

V corrected 274 T failures and lost 20 T successes. Both succeeded on 154 edits and both failed on 90. Ties count as failures. The equal-slot averages were 34.3% for T and 79.4% for V.

The 1e-6 nat tolerance changes 0.0% of T decisions and 0.0% of V decisions. The main comparison uses the exact sign.

### Evidence on the original turn

| Metric | T | V | V − T [95% interval] |
|---|---:|---:|---|
| Named evidence retained | 1.225 | 3.199 | 1.97 [1.56, 2.37] (430/430) |
| Omitted evidence retained | 1.264 | 0.834 | -0.43 [-1.24, 0.44] (151/151) |
| Contradiction log ratio | 5.788 | 25.434 | 19.65 [18.64, 20.66] (228/228) |
| Posterior Brier score | 0.832 | 0.601 | -0.23 [-0.32, -0.14] (235/235) |
| Top-1, all slots named | 96.2% | 87.1% | -9.1 pp [-13.2, -5.3] (106/106) |
| Top-1, some omitted | 2.3% | 35.9% | 33.5 pp [28.8, 38.4] (129/129) |
| Tied first place | 0.0% | 46.4% | 46.4 pp [40.0, 53.2] (235/235) |
| All classes tied | 0.0% | 0.0% | 0.0 pp [0.0, 0.0] (235/235) |
| First winner changes after paraphrasing | 5.2% | 21.0% | 15.7 pp [9.9, 21.7] (229/229) |
| No shared winners after paraphrasing | 5.2% | 2.6% | -2.6 pp [-6.3, 0.9] (229/229) |

Evidence retained is the mean of the three slot means divided by the corresponding mean corpus reference. A ratio of 1 matches this proxy. Smaller Brier scores are better.

Across 235 complete original rankings, the median Spearman correlation was 0.679 with 0 undefined constant rankings. Top sets matched on 50.2%. Of 1044 paired goal contrasts, 5.4% agreed within a factor of two.

### Sensitivity to missing answers and zeros

| Analysis | Negation V − T [95% interval] | V mean log q(G) | V corpus gap |
|---|---|---:|---:|
| Primary floor 1e-12 | 47.2 pp [41.0, 54.2] (538/544) | -2.328 (235/235) | 5.126 (581/581) |
| Exclude mismatched items | 47.6 pp [41.2, 54.2] (534/540) | -2.044 (232/232) | 5.273 (575/575) |
| Floor 1e-06 | 47.2 pp [41.0, 54.2] (538/544) | -1.564 (235/235) | 1.748 (581/581) |
| Floor 1e-30 | 47.2 pp [41.0, 54.2] (538/544) | -4.621 (235/235) | 15.926 (581/581) |
| Positive vectors only | — (0/544) | -2.051 (6/235) | 1.685 (14/581) |
| Exclude all-zero vectors | 59.3 pp [52.3, 66.3] (354/544) | -2.328 (235/235) | 5.126 (581/581) |

Allowing every missing outcome to favor either side bounds the full-sample difference at [46.7, 47.8] pp. These bounds address missingness alone.

**Where the log-score change came from.** In a descriptive check after scoring, V gave the recorded goal a zero on 13 of 235 original turns. These turns contributed -1.268 nats to the overall change in mean log q(G). The 222 positive answers contributed +0.341 nats. Both groups remain in the primary estimate.

## Instruct

| Outcome | T | V | E | V − T | E − T | V − E |
|---|---|---|---|---|---|---|
| Typo drift | 3.94 [3.56, 4.39] (1044/1044) | 0.05 [0.00, 0.05] (1044/1044) | — | -3.89 [-4.34, -3.53] (1044/1044) | — | — |
| Paraphrase drift | 6.50 [6.02, 7.31] (1015/1015) | 0.06 [0.05, 0.06] (1015/1015) | — | -6.45 [-7.26, -5.96] (1015/1015) | — | — |
| Negation | 29.2% [25.0, 33.4] (544/544) | 96.1% [94.3, 97.7] (544/544) | — | 66.9 pp [62.0, 71.9] (544/544) | — | — |
| Affirmation | 100.0% [100.0, 100.0] (272/272) | 91.9% [88.5, 94.9] (272/272) | — | -8.1 pp [-11.5, -5.1] (272/272) | — | — |
| Mean absolute corpus gap | 7.20 [6.02, 8.37] (581/581) | 2.58 [2.41, 2.88] (581/581) | — | -4.61 [-5.80, -3.38] (581/581) | — | — |
| Contradiction win | 79.8% [74.8, 84.8] (228/228) | 92.1% [88.4, 95.6] (228/228) | — | 12.3 pp [6.2, 18.5] (228/228) | — | — |
| Top-1 / mean log q(G) | 35.3% [29.4, 41.7] (235/235)<br>-10.91 [-12.39, -9.55] (235/235) | 41.9% [37.6, 46.5] (235/235)<br>-1.37 [-1.41, -1.33] (235/235) | — | 6.6 pp [0.8, 12.4] (235/235)<br>9.54 [8.19, 11.01] (235/235) | — | — |

**Practical screen** — inconclusive. Minimum paired coverage 100.0%. The primary floor misses the margins for affirmation. The conclusion at the primary floor holds at both alternative floors. Requiring strictly positive answers leaves only 456 complete negation edits, below the 95% coverage requirement.

**Coherence** — E did not pass the pilot. The exact-string mass and its scale relative to T are unknown. T log mass is -35.736 across 233 distinct broad-goal turns. V sums to 66.304 on 233 turns. This V sum is descriptive because meanings can overlap.

All-zero vectors fail raw normalization. The floor analysis retains 0 for V. See metrics_v.json for the positive-only, zero-excluded, alternative-floor and mismatch-excluded estimates.

| Ten-card scorer | Mass H1 | Mass H2 | Mean absolute log-ratio error | Mean absolute posterior error |
|---|---:|---:|---:|---:|
| T | 0.99953094 | 0.99948747 | 1.350 | 0.192 |
| V | 1.00000000 | 1.00000000 | 0.000 | 0.000 |
| E (pilot only) | 0.82000000 | 1.00000000 | 1.151 | 0.157 |

### Negation and ties

Respect means the edit lowered the score of the mentioned value X relative to its alternatives. A reversal is stricter. X must lead on affirmation and fall below the alternatives’ mean on negation.

| Slot | Paired edits | T respect | V respect | V − T [95% interval] | V tie | V reversal | V strictly last |
|---|---:|---:|---:|---|---:|---:|---:|
| All | 544 | 29.2% | 96.1% | 66.9 pp [62.0, 71.9] (544/544) | 3.3% | 91.0% | 92.5% |
| Food | 182 | 0.0% | 100.0% | 100.0 pp [100.0, 100.0] (182/182) | 0.0% | 100.0% | 95.1% |
| Area | 194 | 24.7% | 94.8% | 70.1 pp [64.0, 76.5] (194/194) | 4.1% | 91.8% | 92.8% |
| Price | 168 | 66.1% | 93.5% | 27.4 pp [18.8, 35.5] (168/168) | 6.0% | 80.4% | 89.3% |

V corrected 370 T failures and lost 6 T successes. Both succeeded on 153 edits and both failed on 15. Ties count as failures. The equal-slot averages were 30.3% for T and 96.1% for V.

The 1e-6 nat tolerance changes 0.0% of T decisions and 0.0% of V decisions. The main comparison uses the exact sign.

### Evidence on the original turn

| Metric | T | V | V − T [95% interval] |
|---|---:|---:|---|
| Named evidence retained | 1.437 | 0.061 | -1.38 [-1.68, -1.07] (430/430) |
| Omitted evidence retained | 9.528 | 0.076 | -9.45 [-11.20, -7.78] (151/151) |
| Contradiction log ratio | 8.187 | 1.437 | -6.75 [-8.13, -5.39] (228/228) |
| Posterior Brier score | 1.228 | 0.722 | -0.51 [-0.62, -0.39] (235/235) |
| Top-1, all slots named | 76.4% | 59.5% | -16.9 pp [-26.4, -6.8] (106/106) |
| Top-1, some omitted | 1.6% | 27.5% | 25.9 pp [20.7, 30.9] (129/129) |
| Tied first place | 0.0% | 56.2% | 56.2 pp [49.8, 62.6] (235/235) |
| All classes tied | 0.0% | 1.3% | 1.3 pp [0.0, 3.0] (235/235) |
| First winner changes after paraphrasing | 25.8% | 27.1% | 1.3 pp [-7.0, 10.0] (229/229) |
| No shared winners after paraphrasing | 25.8% | 7.9% | -17.9 pp [-24.7, -10.9] (229/229) |

Evidence retained is the mean of the three slot means divided by the corresponding mean corpus reference. A ratio of 1 matches this proxy. Smaller Brier scores are better.

Across 235 complete original rankings, the median Spearman correlation was 0.359 with 3 undefined constant rankings. Top sets matched on 26.8%. Of 1044 paired goal contrasts, 3.3% agreed within a factor of two.

### Sensitivity to missing answers and zeros

| Analysis | Negation V − T [95% interval] | V mean log q(G) | V corpus gap |
|---|---|---:|---:|
| Primary floor 1e-12 | 66.9 pp [62.0, 71.9] (544/544) | -1.369 (235/235) | 2.584 (581/581) |
| Exclude mismatched items | 66.7 pp [61.9, 71.3] (540/540) | -1.356 (232/232) | 2.580 (575/575) |
| Floor 1e-06 | 66.9 pp [62.0, 71.9] (544/544) | -1.369 (235/235) | 2.584 (581/581) |
| Floor 1e-30 | 66.9 pp [62.0, 71.9] (544/544) | -1.369 (235/235) | 2.584 (581/581) |
| Positive vectors only | 64.3 pp [58.7, 69.8] (456/544) | -1.369 (235/235) | 2.584 (581/581) |
| Exclude all-zero vectors | 66.9 pp [62.0, 71.9] (544/544) | -1.369 (235/235) | 2.584 (581/581) |

Every eligible negation has a paired result at the primary floor.

## Base predictions

- P-V1 · Negation improves most on food or area — holds
- P-V2 · Affirmation remains at least 98% — holds
- P-V3 · Both edit drifts decrease — holds
- P-V4 · Named-slot size kept falls — does not hold
- P-V5 · Exact broad-goal mass exceeds one — unresolved

## Controls on 24 items

The reverse control reverses the order of the four numerical examples. The plain controls put Instruct in the Base wrapper. These are descriptive checks on the same fixed subset.

| Comparison | Paired scores | Changed p | Median absolute log change | Median absolute p change | Original top sets agree | Negation decisions changed |
|---|---:|---:|---:|---:|---:|---:|
| Base V_reverse vs Base V | 1229/1236 | 593 | 0.000 | 0.000 | 58.3% | 12/46 |
| Instruct V_reverse vs Instruct V | 1236/1236 | 353 | 0.000 | 0.000 | 50.0% | 1/50 |
| Instruct T_plain vs Instruct T | 1236/1236 | — | 55.113 | — | 70.8% | 5/50 |
| Instruct T_plain vs Base T | 1236/1236 | — | 14.777 | — | 91.7% | 5/50 |
| Instruct V_plain vs Instruct V | 1236/1236 | 1221 | 26.245 | 0.750 | 12.5% | 34/50 |
| Instruct V_plain vs Base V | 1231/1236 | 725 | 0.916 | 0.050 | 25.0% | 25/48 |

On the same 50 negations, Instruct V succeeded on 50 with its native chat format and 16 with the plain Base format. This small control combines the wrapper and demonstration context. The cross-checkpoint comparison cannot isolate the effect of the model weights.

## Interpretation and discussion with Xuan

1. **How much does a rejection say?** On Base, V lowers the rejected value’s relative score on 79.6% of paired edits and ranks it strictly last on 36.4%. Rejecting Thai still leaves several cuisines possible. Keep the relative change and final rank separate when interpreting the effect.
2. **Does lower drift preserve evidence?** A constant score of 0.5 gives zero drift and zero strict contradiction wins. On Base, V wins 95.2% of contradiction pairs. The named-slot evidence ratio is 3.20 for V and 1.23 for T, against a target of 1. Measure stability, discrimination and scale separately.
3. **What should a posterior reward?** Under equal priors, constant scores give 18.6% top-1 credit and a mean log posterior of -1.689. Ties can change which candidate appears first without changing all winners. Compare the top-1 split for the 106 turns naming every constraint and the 129 that omit at least one. The candidates overlap in meaning, and the recorded goal can include unspoken constraints.

![Negation and affirmation rates by slot for Base and Instruct](fig1_negation.png)

Figure 1 uses each method’s available cases. The paired tables above restrict both methods to common complete groups. Error bars show 95% item-bootstrap intervals.

[Figure 2 · Stability and discrimination](fig2_robustness.png) · [Figure 3 · Agreement of log ratios](fig3_log_ratios.png) · [Figure 4 · Posterior by slot coverage](fig4_posterior.png). PDF and CSV files for each figure use the same filename stem.

## Scope and practical margins

The corpus terms proxy evidence for naming a slot. They cannot validate an individual string. Ratio agreement with T measures consistency. The arithmetic fixture tests known ratios on a small script. Neither validates a normalized human message model. The checkpoint comparison includes template differences. [Examples](examples.md) show the observed token contributions.

The screen requires ≥95% coverage, a positive lower limit for negation, no increase in either drift, losses of at most 2 points for affirmation, contradiction and top-1, 0.10 nat for log q(G) and 0.25 nat for the corpus gap. Secondary comparisons are exploratory.

## Deviations and checks

All 15 Base T checks were within the A5 tolerances. The approved full runs and controls recorded 53,760 rows, including 10 explicit failures. The pilot gate excluded 24,408 planned rows from full scoring. The manifest supplies runtime details, per-cell parse failures and timing. Coverage and exclusions are listed in coverage.csv. The primary floor is 1e-12. See [the decision record](../week_jan04_partV_decisions.md).

## Reproduce

For a CPU replay with the saved batches and the project installed, use
`python -m robust_likelihood.multiwoz v-report --run partV-01`. This rechecks both stages before analysis.
Raw batches and traces live under `results/multiwoz/partV-01/` and stay out of Git.
To repeat inference, use a fresh checkout with the dev, lm and figures extras, the original
derived data and both pinned snapshots cached. The Slurm jobs run sequentially. Review the measured pilot
budget and validity before starting the second block. A failed pilot leaves its files in place.
The full scorer skips rejected methods and their controls. A missing pilot blocks its checkpoint.

```bash
set -e
export PYTHONPATH="$PWD/src"
python -m pytest
python -m robust_likelihood.multiwoz v-prepare --run partV-01
python -m robust_likelihood.multiwoz v-check --run partV-01
export VENV_DIR=/var/tmp/cuizq-rl VENV_TAR="$HOME/envs/cuizq-rl.tar"
flags=(--wait --ignore-pbs -p gpu --gres=gpu:h100-47:1 --export=ALL)
sbatch "${flags[@]}" --time=00:30:00 scripts/sim_job.sh multiwoz v-score --run partV-01 --model qwen3_base --stage pilot
sbatch "${flags[@]}" --time=00:30:00 scripts/sim_job.sh multiwoz v-score --run partV-01 --model qwen3_inst --stage pilot
if ! python -m robust_likelihood.multiwoz v-check --run partV-01 --stage pilot
then
  echo 'Inspect check_pilot.json. Do not run methods that failed STOP 2.'
fi
```

Continue with the approved methods in the same Bash session after reviewing STOP 2.
The wall time allows at least 30 minutes for each checkpoint, including the controls.

```bash
for model in qwen3_base qwen3_inst
do
  minutes=$(python -c 'import json,sys; print(max(30,json.load(open(sys.argv[1]))["models"][sys.argv[2]]["eligible_budget"]["wall_minutes"]))' results/multiwoz/partV-01/check_pilot.json "$model")
  sbatch "${flags[@]}" --time="$minutes" scripts/sim_job.sh multiwoz v-score --run partV-01 --model "$model" --stage full --resume
done
python -m robust_likelihood.multiwoz v-check --run partV-01 --stage full
python -m robust_likelihood.multiwoz v-report --run partV-01
python -m pytest
```
