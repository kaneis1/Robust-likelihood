# December 15 study guide for Parts A and B

[Plan](week_dec15_plan.md) · [Decisions](week_dec15_decisions.md) · [Part A](#part-a) · [Part B](#part-b) · [File index](#file-index) · [Results](#results) · [Run the analyses](#run-the-analyses)

## Where to start

**Open [`dec_binning.py` at `run_dec_binning()`](../src/robust_likelihood/multiwoz/dec_binning.py#L355) first.** Keep [the plan, section 2](week_dec15_plan.md#L57) alongside it. Read the function's calls in order. Follow one utterance from the saved teacher scores to the winning goal. Then open [`dec_refs.py` at `run_dec_refs()`](../src/robust_likelihood/multiwoz/dec_refs.py#L298) to see where Part B reuses the same calculation.

| Question | Reading order | What to look for |
|---|---|---|
| A1. Does rounding scores into bins change the winner? | [`teacher_t`](../src/robust_likelihood/multiwoz/dec_binning.py#L318) → [`binned`](../src/robust_likelihood/multiwoz/dec_binning.py#L70) → [`flip_events`](../src/robust_likelihood/multiwoz/dec_binning.py#L105) → [`sweep`](../src/robust_likelihood/multiwoz/dec_binning.py#L227) | For the first paraphrase, the average change in winning goals rises from 5.24% with continuous scores to 23.55% with six bins. |
| A2. Where do the students disagree most with the teacher? | [`run_dec_outliers`](../src/robust_likelihood/multiwoz/dec_outliers.py#L171) → [`pair_tags`](../src/robust_likelihood/multiwoz/dec_outliers.py#L83) → [`enrichment`](../src/robust_likelihood/multiwoz/dec_outliers.py#L141) | R-mlp’s 50 largest gaps include 35 long turns and 16 teacher scores above the training cutoff. Tags can overlap. |
| B1. What do we subtract from each score? | [`refscore_plan`](../src/robust_likelihood/multiwoz/sim_score.py#L123) → [`RefInputs`](../src/robust_likelihood/multiwoz/dec_refs.py#L58) → [`reference_stats`](../src/robust_likelihood/multiwoz/dec_refs.py#L129) | Each reference changes the scale on which the bins sit. |
| B2. Does “I don’t want Thai food” lower the score for Thai food? | [`build_units`](../src/robust_likelihood/multiwoz/dec_negation.py#L56) → [`unit_gaps`](../src/robust_likelihood/multiwoz/dec_negation.py#L117) → [`negation_metrics`](../src/robust_likelihood/multiwoz/dec_negation.py#L135) | The teacher moves in the expected direction on 174 of 544 negations and all 272 affirmations. |
| B3. Can a generic chat reference replace the restaurant reference? | [`compare_references`](../src/robust_likelihood/multiwoz/dec_refs.py#L187) → [`posteriors`](../src/robust_likelihood/multiwoz/dec_refs.py#L161) → [`predictions`](../src/robust_likelihood/multiwoz/dec_refs.py#L265) | The continuous probabilities agree. With six bins, a typo changes bins more often under chat. |

**Three ways to use this guide.** The linked source and saved metrics are enough to follow the analysis on GitHub. A fresh clone can [generate the report](#run-the-analyses) from the committed metrics. Recomputing those metrics on a CPU also needs saved model runs from the local `results/multiwoz/` directory. Generating new model scores is a separate GPU step.

## Part A

### What one score means

A **turn** is a user’s first message. A **pair** is one turn paired with one possible goal, called a hypothesis. There are **235 clean turns**, **2,355 pairs** and **463 distinct hypothesis texts**. A turn can contribute many pairs. Intervals therefore resample whole turns, keeping their pairs together.

Qwen3-8B-Base is the teacher. Let `S(u | h)` be the negative log-likelihood of the utterance tokens given the hypothesis. The reference hypothesis, `broad|impl`, says the user wants to find a restaurant.

```text
s = S(u | h) − S(u | broad)
T = (s − H) / σ             H ≈ −9.25935, σ ≈ 5.91410
continuous goal score = −(H + σ × T)
binned goal score     = −(H + σ × centre of T’s bin)
```

Smaller `T` gives a higher goal score. Each of the 463 hypothesis texts gets equal weight in the pool used to estimate the mean `H` and standard deviation `σ`. Of 29,632 nominal teacher samples, [29,619 have usable scores](week_dec15_decisions.md#L71).

### A1 · How binning changes the winning goal

[Plan A1](week_dec15_plan.md#L59) · [Implementation choices](week_dec15_decisions.md#L21) · [Figure 1 data](week_dec15_results/metrics_a1.json#L430)

Read [dec_binning.py](../src/robust_likelihood/multiwoz/dec_binning.py) in this order. The entry point sits near the bottom of the file.

| Functions | What they do |
|---|---|
| [`run_dec_binning`](../src/robust_likelihood/multiwoz/dec_binning.py#L355) | Finds the teacher and perturbation runs, calls the analysis, checks the November baseline, then writes the metrics and manifest. |
| [`teacher_t`](../src/robust_likelihood/multiwoz/dec_binning.py#L318) | Builds a table of standardized scores keyed by turn, hypothesis, hypothesis wording and utterance wording. |
| [`sweep` and its inner `evaluate`](../src/robust_likelihood/multiwoz/dec_binning.py#L227) | Evaluates the continuous score, six fixed widths and 20 shifted grids for each of the four widths at or below 1. That makes **87 settings**. |
| [`edges_for`, `centres_for`, `scheme`, `offsets_for`, `binned`](../src/robust_likelihood/multiwoz/dec_binning.py#L50) | Build bin boundaries, shift them together for a control, and replace each score with its bin centre. The two outside bins extend indefinitely. Values exactly on an edge go into the bin on its right. |
| [`kind_pairs`](../src/robust_likelihood/multiwoz/dec_binning.py#L172) | Matches original and edited scores for the **same hypothesis**. Bin agreement is the fraction of these pairs that remain in the same bin. |
| [`top_set`, `tv_flip`, `first_max`, `category`](../src/robust_likelihood/multiwoz/dec_binning.py#L82) | Find all tied winners, measure how much the set changed, calculate the older first-winner measure and classify the change. |
| [`flip_events`, `per_item`, `decomposition`](../src/robust_likelihood/multiwoz/dec_binning.py#L105) | Compare winners, average repeated wording draws within each turn, and split changes into unique-winner swaps, overlapping tied sets and disjoint sets involving a tie. Also measure how often every goal moved by less than 0.25 in T. |
| [`accuracy`](../src/robust_likelihood/multiwoz/dec_binning.py#L187) | Converts clean goal scores to probabilities. Reports mean log probability of the gold goal, top-1 credit and the share of turns with a tie for first. A gold goal in a three-way tie earns ⅓ credit. |
| [`edge_probability`](../src/robust_likelihood/multiwoz/dec_binning.py#L204), [`summarize_offsets` and `edge_check`](../src/robust_likelihood/multiwoz/dec_binning.py#L277) | Compare observed bin changes against the plan’s prediction, the absolute change in T divided by width and capped at 1. Also calculate the exact probability for the finite grid, which has no further edges in the tails. |
| [`reproduction`](../src/robust_likelihood/multiwoz/dec_binning.py#L331) and [`predictions`](../src/robust_likelihood/multiwoz/dec_binning.py#L389) | Check 13 November measurements at width 1 and score the three planned predictions P-A1 through P-A3. The baseline comparison is recorded when the November file exists. |

**Width and bin count.** Widths 3, 2, 1, 0.5, 0.25 and 0.1 give 2, 4, 6, 10, 18 and 42 bins respectively. At width 1 the edges are −2, −1, 0, 1 and 2. Two close values such as 0.99 and 1.01 land in bins with centres 0.5 and 1.5. Conversely, 0.10 and 0.90 receive the same score.

**How to read Figure 1.** Each point combines clean accuracy on the vertical axis with sensitivity to edits on the horizontal axis. Higher and farther left is better. A winning set changing from {A} to {A, B} counts as 0.5. A complete switch from {A} to {B} counts as 1. The code calls this total variation (TV). For `para1`, the 23.55% result is the mean TV over **229 turns**. Bin agreement uses **2,291 pairs**. The short caption in the report can obscure that distinction.

| Edit | How the before and after scores are paired |
|---|---|
| `para1`, `para2` | Original Phase 2 human score against the corresponding paraphrase. |
| `typo1`, `typo2`, `fill1`, `fill2` | Each edit against its original scored in the same model batch. This reduces the influence of numerical differences across batches. |
| `hrewording` | Keep the turn fixed. For the winner calculation, draw a wording for each candidate goal 50 times per turn using seed 20261124. For bin agreement, use every available original–rewrite pair. |

**Reading the result.** Six bins produced ties for first on 58.7% of clean turns. At that width the first paraphrase changed the top set on 106 of the 229 turns, with varying amounts of overlap. Only 12.67% of the total change came from cases where every candidate moved less than 0.25 in T. This explains why the small-shift prediction failed despite the increase in flips.

### A2 · Where the students disagree with the teacher

[Plan A2](week_dec15_plan.md#L96) · [Tagging rules](week_dec15_decisions.md#L48) · [Figure 2 data](week_dec15_results/metrics_a2.json#L214) · [11 worked examples](week_dec15_results/metrics_a2.json#L2)

[dec_outliers.py](../src/robust_likelihood/multiwoz/dec_outliers.py) compares three previously trained students. R-lin and R-mlp use a linear or multilayer regression head to predict a number. C-mlp predicts a probability for each bin. The analysis converts those probabilities to a number by averaging the bin centres with the predicted probabilities as weights.

| Functions | What they do |
|---|---|
| [`run_dec_outliers_cli`](../src/robust_likelihood/multiwoz/dec_outliers.py#L234) | Resolves the saved teacher and comparison models, calls the audit and writes the two A2 JSON files. |
| [`run_dec_outliers`](../src/robust_likelihood/multiwoz/dec_outliers.py#L171) | Reads the three students’ manifests and predictions, checks for missing clean pairs, calculates `residual = predicted T − unclipped teacher T`, and ranks each student’s 50 largest absolute residuals. The first manifest supplies the common scheme and held-out foods. |
| [`pair_tags`](../src/robust_likelihood/multiwoz/dec_outliers.py#L83) | Attaches potentially overlapping labels to **every** pair. These cover training cutoffs, held-out food, hypothesis class, length, named slots, negation, typo, another domain and distance from the teacher’s samples. |
| [`hyp_class`, `negates`, `natural_typo`, `percentile_bounds`](../src/robust_likelihood/multiwoz/dec_outliers.py#L47) | Classify hypothesis keys, normalize contractions, check spelling and compute the 1st and 99th percentiles of each hypothesis’s own sample scores. The long-turn threshold is 20 tokens here. |
| [`other_t`](../src/robust_likelihood/multiwoz/dec_outliers.py#L130) | Standardizes OSim-8B-Mid and UserLM-8B separately. The code flags a student prediction when it is closer to both comparison models than the teacher is. Agreement with two other models cannot establish ground truth. |
| [`enrichment` and `jaccard`](../src/robust_likelihood/multiwoz/dec_outliers.py#L141) | Divide a tag’s share in the top 50 by its share in all 2,355 pairs. For the interval, keep the top 50 fixed and resample turns. Jaccard measures how many pairs two students share, divided by how many distinct pairs occur in either list. |
| [`main_tag` and `worked_examples`](../src/robust_likelihood/multiwoz/dec_outliers.py#L260) | Give each highlighted point its most enriched tag above 1, or “none”. Select the 10 largest R-mlp gaps plus examples for missing tags with enrichment at least 2. The eleventh example covers negation. |
| [`predictions`](../src/robust_likelihood/multiwoz/dec_outliers.py#L286) | Test P-A4, the share of high teacher scores, and P-A5, agreement between students’ top-50 sets. |

**Worked example.** In [SNG0512](week_dec15_results/metrics_a2.json#L3), the user wants a cheap restaurant in the north and accepts any food. For the hypothesis that states this explicitly, the teacher gives −1.937 and R-mlp gives −0.629. The residual is +1.308. This is R-mlp’s largest absolute gap. OSim gives −0.965 and UserLM gives −0.076, so both are closer to R-mlp. Figure 2 plots this pair above the diagonal. All 11 examples are in the JSON. The current [report writer](../src/robust_likelihood/multiwoz/dec_report.py) prints aggregate results only.

**One correction to the plan.** [P-A4](week_dec15_plan.md#L118) describes 2.07 as a ceiling on the regressors. The training code clips the **targets** to approximately [−2.528, 2.072]. The regressors can predict beyond that range. In the saved clean predictions, R-lin exceeds the upper cutoff 3 times and R-mlp 8 times. P-A4 still tests the teacher’s T and its result is unchanged.

## Part B

[Plan §3](week_dec15_plan.md#L123) · [Decisions](week_dec15_decisions.md#L67) · [Recorded inputs](week_dec15_results/manifest_b.json) · [Results](week_dec15_results/metrics_b.json)

Start at [`run_dec_refs()`](../src/robust_likelihood/multiwoz/dec_refs.py#L298). It runs the B3 reference comparison first because the B2 binned teacher needs each reference’s scale. It then reads the negation examples, scores all available models and evaluates five predictions.

```text
November teacher scores + B1 reference scores
    → RefInputs → reference_stats → A1 sweep at width 1 and continuous → B3
                        ↓
B2 examples + saved model scores + student predictions
    → negation_scorers → unit_gaps → negation_metrics → B2
                        ↓
                 metrics_b.json → report and Figure 3
```

### B1. What the reference changes

A1 always subtracts the broad restaurant score. B1 asks whether a generic sentence can play that role in a new domain. Keep the utterance and candidate goal fixed, then change only the reference. The exact texts are in [`configs/simulator.json`](../configs/simulator.json#L54).

| Reference | What is subtracted | Fraction of raw variance left | One-typo bin changes |
|---|---|---:|---:|
| `none` | Zero | 100.00% | 69.60% |
| `broad` | “The user wants to find a restaurant.” | 9.07% | 10.49% |
| `chat` | “The user is just chatting and does not want to find anything.” | 9.44% | 15.97% |
| `help` | “The user wants help with something.” | 8.86% | 14.69% |

The last two columns answer different questions. The first measures how much score variation remains across generated samples. The second measures how often the original and typo versions of a human turn fall in different bins for the same hypothesis. A small variance ratio alone does not tell you how close a score is to a boundary.

1. [`sim_score.refscore_plan`](../src/robust_likelihood/multiwoz/sim_score.py#L123) selects 29,619 usable samples, 235 original turns, 2,395 perturbation groups and 459 paraphrase groups. The run already has the broad scores. Only chat and help need new reference scores.
2. [`sim_score` scoring loop](../src/robust_likelihood/multiwoz/sim_score.py#L468) scores each edited turn alongside its original under both new references. A grouped row contains both `S_orig` and `S`. The 65,416 saved rows represent 71,124 sequences.
3. [`dec_refs.RefInputs`](../src/robust_likelihood/multiwoz/dec_refs.py#L58) joins the model and reference scores. Rewording a hypothesis leaves the utterance unchanged, so it reuses the human-turn reference. Rewording the utterance requires the corresponding rewrite score. [The coverage checks](week_dec15_results/metrics_b.json#L3959) found no missing reference scores.
4. [`reference_stats`](../src/robust_likelihood/multiwoz/dec_refs.py#L129) computes a separate H, σ and 0.5th/99.5th percentile cutoff for each reference, weighting the 463 texts equally. It uses the individual matched samples for variance and correlation. [`t_values`](../src/robust_likelihood/multiwoz/dec_refs.py#L153) then standardizes every score. B3 reports the cutoffs and keeps the teacher’s continuous scores unclipped.

### B2. Follow one negation from text to result

Open [the first row of `neg_units.jsonl`](../data/multiwoz/derived/neg_units.jsonl#L1) beside [`unit_gaps()`](../src/robust_likelihood/multiwoz/dec_negation.py#L117). The item is `SNG01165`. The person asks for a moderately priced restaurant in the east. Their first turn leaves the cuisine open. The annotated goal specifies Italian food.

- **B** describes what the person already named, here price and area.
- **X** adds the value to test, Thai food. The generator excludes the annotated food when choosing X.
- **Y** denotes each alternative added to B. There are six food alternatives in this example, including Italian.

The model scores all four versions of the turn against the same candidate goals. A higher log score means the utterance fits that hypothesis better. The comparison uses the **average of the alternatives**. The score of B alone does not enter the gap.

```text
gap(v) = score(B + X, v) − mean over Y of score(B + Y, v)
Δ(v)   = gap(v) − gap(clean)
```

| Version | Text added to the original | Qwen3-8B gap in nats | Change from clean |
|---|---|---:|---:|
| Clean | No addition | 0.926 | — |
| Affirm | “I'd like thai food.” | 7.968 | +7.041 |
| Negate 1 | “I don't want thai food.” | 6.035 | +5.109 |
| Negate 2 | “Anything but thai food, please.” | 5.132 | +4.206 |

Both negations increased the relative score for Thai food. They count as **mention bias**. A smaller positive response than the affirmation still fails the test because the baseline is the clean turn. The [hand check in the decisions](week_dec15_decisions.md#L222) uses B alone as its baseline for a separate diagnostic, which explains its different numbers.

**How the dataset is constructed.** [`run_neg_build`](../src/robust_likelihood/multiwoz/dec_negation.py#L97) reads clean items and the raw MultiWOZ 2.1 goals. [`build_units`](../src/robust_likelihood/multiwoz/dec_negation.py#L56) makes one example per omitted slot, using seed 20261215 with the item and slot. Of 235 clean turns, 232 contribute at least one unit. The 272 units consist of 97 area, 91 food and 84 price cases. Of those, 121 have no annotated value for the omitted slot. Their added restrictions are synthetic.

| Slot | Alternatives Y | Candidate rows per version, including B and X | Rows across four versions |
|---|---:|---:|---:|
| Area | 4 | 6 | 97 × 6 × 4 = 2,328 |
| Food | 6 | 8 | 91 × 8 × 4 = 2,912 |
| Price | 2 | 4 | 84 × 4 × 4 = 1,344 |
| **Total** | | | **6,584** |

[`scoring_rows`](../src/robust_likelihood/multiwoz/dec_negation.py#L90) produces the 6,584 candidate rows used by each student. [`negscore_plan`](../src/robust_likelihood/multiwoz/sim_score.py#L143) adds three reference rows for each unit and version, giving 6,584 + 3,264 = **9,848 rows per raw model**. [The scoring loop](../src/robust_likelihood/multiwoz/sim_score.py#L491) batches one unit together. Its reference scores come from `negscore.jsonl`. B1’s `refscore.jsonl` covers other turns and samples.

**How to read the rates.** [`negation_scorers`](../src/robust_likelihood/multiwoz/dec_refs.py#L229) puts raw model scores, the continuous and binned teacher under four references, and the three students on a higher-is-better scale. [`negation_metrics`](../src/robust_likelihood/multiwoz/dec_negation.py#L135) counts a negative Δ as respecting negation, a positive Δ as mention bias and zero as a tie. Affirmation needs a positive Δ. “X ranks last” separately requires X to score below every Y. The bootstrap resamples whole items, keeping their slots and templates together.

| Scorer | Negations respected out of 544 | Rate |
|---|---:|---:|
| Qwen3-8B-Base, continuous teacher | 174 | 32.0% |
| Qwen3-0.6B-Base | 170 | 31.25% |
| OSim-8B-Mid | 148 | 27.2% |
| R-lin | 46 | 8.5% |
| R-mlp | 119 | 21.9% |
| C-mlp | 60 | 11.0% |

The [teacher’s breakdown](week_dec15_results/metrics_b.json#L559) is more informative than the overall rate. It respects **8/194 area**, **0/182 food** and **166/168 price** negations, while respecting **272/272 affirmations**. These are results for these templates and candidate sets. They should not be read as a general test of language understanding.

**Two details to watch when inspecting individual records.** The generator gives the annotated goal priority when setting named values. In [row 157](../data/multiwoz/derived/neg_units.jsonl#L157) and [row 168](../data/multiwoz/derived/neg_units.jsonl#L168), the utterance says south while B specifies north or centre. Also, the code tests Δ against zero exactly. In the six-bin results, a positive rounding error below 2 × 10⁻¹⁵ counts one mathematical tie as mention bias for each of `broad` and `none`. The tables here retain the recorded results.

### B3. Why the continuous probabilities agree

For one utterance, changing the reference adds the same number to every candidate’s continuous score. For example, two scores of −8 and −10 become −3 and −5 after adding 5 to both. The difference stays 2. When the scores are converted to probabilities, the common factor cancels.

```text
score(h) = −S(u | h) + S(u | reference)
P(h | u) = exp(score(h)) / sum over goals g of exp(score(g))
```

Binning breaks this cancellation. A shift can move one hypothesis across a boundary and leave another inside its original bin. This is why Part B can find identical continuous probabilities and different typo sensitivity in the same data.

- [`compare_references`](../src/robust_likelihood/multiwoz/dec_refs.py#L187) reuses A1’s `sweep` for each reference with the continuous score and width 1 only. It turns random offsets off and records the share of original pairs in each of the six bins.
- [`posteriors`](../src/robust_likelihood/multiwoz/dec_refs.py#L161) compares each reference with broad on 2,568 matched turn and wording combinations with original hypothesis wording. The largest absolute difference in log probability was 2.75 × 10⁻¹⁴.
- [`size_block`](../src/robust_likelihood/multiwoz/dec_refs.py#L176) compares model preference for a more specific goal with the corpus estimate, separately for named and omitted slots. It also reports the mean log score advantage of the gold goal over a contradictory one.
- [`predictions`](../src/robust_likelihood/multiwoz/dec_refs.py#L265) records the five checks. Inspect [the stored pass flags](week_dec15_results/metrics_b.json#L3896) directly. A successful command exit alone does not establish that a prediction passed.

## File index

### Shared code, report and tests

Unless another directory is shown, the Python files below are in [src/robust_likelihood/multiwoz/](../src/robust_likelihood/multiwoz/). Start here if you want to follow a value across files. The original A1 and A2 work was introduced in commit `480f605`.

| File | Role in Part A |
|---|---|
| [`__main__.py`](../src/robust_likelihood/multiwoz/__main__.py#L251) | Defines the arguments. [Lines 623–635](../src/robust_likelihood/multiwoz/__main__.py#L623) route `dec-binning` and `dec-outliers` to A1 and A2. [Line 653](../src/robust_likelihood/multiwoz/__main__.py#L653) routes `dec-report`. |
| [`__init__.py`](../src/robust_likelihood/multiwoz/__init__.py#L14) | Supplies the locations of the derived dataset, saved runs and shared configuration. |
| [robust_likelihood/storage.py](../src/robust_likelihood/storage.py#L7) | Locates the repository, reads JSON and JSONL records, and writes metrics and manifests. |
| [sim_analyze.py](../src/robust_likelihood/multiwoz/sim_analyze.py#L418) | `discover` scans completed Phase 2 simulation manifests and keeps the last sorted folder for each model and prompt format. |
| [wk_analyze.py](../src/robust_likelihood/multiwoz/wk_analyze.py#L70) | Finds the November perturbation run. [`perturb_cells`](../src/robust_likelihood/multiwoz/wk_analyze.py#L96) pairs each edited turn with its original and subtracts the matching broad reference for each. |
| [typv0.py](../src/robust_likelihood/multiwoz/typv0.py#L148) | `Inputs` joins clean turns, hypotheses, model samples and original or rewritten scores. It skips missing sample scores. [Lines 96–114](../src/robust_likelihood/multiwoz/typv0.py#L96) define the statistics and weights used for standardization. |
| [wk_quantile.py](../src/robust_likelihood/multiwoz/wk_quantile.py#L45) | `pooled_t` combines the per-hypothesis samples to compute H and σ for the teacher in A1 and for each comparison model in A2. |
| [claim1.py](../src/robust_likelihood/multiwoz/claim1.py#L91) | Reads run components. [`ItemBoot`](../src/robust_likelihood/multiwoz/claim1.py#L219) supplies 2,000 item-level bootstrap draws with seed 20261215. [`item_meta`](../src/robust_likelihood/multiwoz/claim1.py#L287) and [`posterior_classes`](../src/robust_likelihood/multiwoz/claim1.py#L429) choose the gold goal, one-slot removals, broad goal and available contradiction control for A1. |
| [wk_student_eval.py](../src/robust_likelihood/multiwoz/wk_student_eval.py#L65) | `student_values` converts each student output to a comparable T for A2. [`top1_credit`](../src/robust_likelihood/multiwoz/wk_student_eval.py#L81) divides credit among tied winners for A1. |
| [corpus.py](../src/robust_likelihood/multiwoz/corpus.py#L14) | Supplies the slot names and order for food, area and price range. |
| [semantic.py](../src/robust_likelihood/multiwoz/semantic.py#L73) | Loads the vocabulary and extracts slot values while the shared loader builds its records. Part A uses the likelihood scores from these records. |
| [multiwoz/perturb.py](../src/robust_likelihood/multiwoz/perturb.py#L256) | Reads the word list used by A2 to flag possible natural typos. |
| [wk_units.py](../src/robust_likelihood/multiwoz/wk_units.py#L25) | Adds two known misspellings of “restaurant” that are already in the word list. |
| [clips/perturb.py](../src/robust_likelihood/clips/perturb.py#L47) | Supplies the negation word list used by A2. Part A uses restaurant data throughout. |
| [jev_run.py](../src/robust_likelihood/multiwoz/jev_run.py#L165) | Records the Git revision and whether tracked files had changes. This helper makes no model requests. |
| [dec_report.py](../src/robust_likelihood/multiwoz/dec_report.py) | Reads saved metrics in `gather`, then produces Figure 1 with `figure_bin_width`, Figure 2 with `figure_outliers`, Part A’s tables with `part_a` and the scorecard with `scorecard`. |
| [report.py](../src/robust_likelihood/multiwoz/report.py#L398) | Provides the plotting style, Matplotlib setup and CSV writer. |
| [sim_report.py](../src/robust_likelihood/multiwoz/sim_report.py#L37) | Retrieves nested metrics, formats percentages and tables, and saves figures as PNG and PDF. |
| [tests/test_multiwoz_dec.py](../tests/test_multiwoz_dec.py#L11) | Checks bin edges, fractional flips, and finite-edge probabilities. Also tests [A2 tags](../tests/test_multiwoz_dec.py#L54), [enrichment and Jaccard](../tests/test_multiwoz_dec.py#L141), and [report generation](../tests/test_multiwoz_dec.py#L365). |

**Where the inputs originally came from.** [sim_score.py](../src/robust_likelihood/multiwoz/sim_score.py#L218) generated saved model scores and samples. [wk_student_data.py](../src/robust_likelihood/multiwoz/wk_student_data.py#L51) constructed the student targets. [wk_student.py](../src/robust_likelihood/multiwoz/wk_student.py#L126) trained against those targets and [generated predictions](../src/robust_likelihood/multiwoz/wk_student.py#L187). Reproducing Part A with the saved files skips those jobs.

### Part A inputs

The [A1 manifest](week_dec15_results/manifest_a1.json) and [A2 manifest](week_dec15_results/manifest_a2.json) identify seven run folders. With those folders specified explicitly, the two commands read **32 distinct input files** including configuration, the shared dataset and the optional November reference. Automatic discovery can read additional manifests while looking for runs. Git ignores the `results/` directory. The run folders below are local paths under `results/multiwoz/`.

#### Configuration and common data

| File | What it supplies |
|---|---|
| [configs/multiwoz_size_principle.json](../configs/multiwoz_size_principle.json) | The command-line dispatcher opens this shared configuration. The December scripts define the sweep widths and outlier thresholds in Python. |
| [items.jsonl](../data/multiwoz/derived/items.jsonl) | Original user turns, gold goals and slot status. |
| [probe.jsonl](../data/multiwoz/derived/probe.jsonl) | Candidate hypothesis keys and text for each turn. |
| [semantic_vocab.json](../data/multiwoz/derived/semantic_vocab.json) | Food, area and price vocabulary used by the shared extractor. |
| [robustness_subset.json](../data/multiwoz/derived/robustness_subset.json) | Earlier study’s subset IDs. The shared loader reads them. Part A selects the clean items and the available pairs for each edit. |
| [typo_lexicon.txt](../data/multiwoz/derived/typo_lexicon.txt) | Word list for A2’s natural-typo flag. |
| [week_nov24_results/metrics_abc.json](week_nov24_results/metrics_abc.json) | Optional A1 reference for the six-bin reproduction check. |

The repository locator also checks for the presence of [configs/models.json](../configs/models.json) unless a root override is set. Part A needs no API credentials.

#### Run folders and the files read from each

| Used by | Folder | Files |
|---|---|---|
| A1 and A2 · Qwen3 teacher | `20261113T171734Z-sim-qwen3_base-F` | `manifest.json` · `lm_scores.jsonl` · `lm_samples.jsonl` · `urewrite.jsonl` · `hrewrite.jsonl` |
| A1 · typos and fillers | `20261125T192916Z-simwk-qwen3_base-F` | `manifest.json` · `uperturb.jsonl` |
| A2 · OSim comparison | `20261113T154405Z-sim-osim_mid-S` | `manifest.json` · `lm_scores.jsonl` · `lm_samples.jsonl` · `urewrite.jsonl` · `hrewrite.jsonl` · `hsample.jsonl` · `hsample_hypotheses.jsonl` |
| A2 · UserLM comparison | `20261113T171948Z-sim-userlm-S` | `manifest.json` · `lm_scores.jsonl` · `lm_samples.jsonl` · `urewrite.jsonl` · `hrewrite.jsonl` |
| A2 · linear regressor | `20261125T231020Z-student-R-lin` | `manifest.json` · `predictions.jsonl` |
| A2 · multilayer regressor | `20261125T231020Z-student-R-mlp` | `manifest.json` · `predictions.jsonl` |
| A2 · classifier | `20261125T234525Z-student-C-mlp` | `manifest.json` · `predictions.jsonl` |

| File in a run | Contents and use |
|---|---|
| `manifest.json` | Identifies the run, model, format and available components. The three student manifests carry the same centring statistics, clip, bin definitions and held-out foods. |
| `lm_scores.jsonl` | Human-turn scores under candidate goals and the broad reference. Teacher token counts also set A2’s long-turn threshold. |
| `lm_samples.jsonl` | Generated utterances with scores under their source hypothesis and the broad reference. Supplies the normalization pool and A2’s per-hypothesis percentile bounds. |
| `urewrite.jsonl` | Scores for rewritten user turns, including the two paraphrases A1 uses. |
| `hrewrite.jsonl` | Scores for rewritten hypotheses with the original user turn. A1 uses them for wording sensitivity. |
| `uperturb.jsonl` | Original and edited scores from the same batch for one or two typos or filler additions. |
| `hsample.jsonl` and `hsample_hypotheses.jsonl` | OSim samples from rewritten hypotheses and the corresponding hypothesis definitions. The shared loader reads them and the rewrite files above. A2’s comparison uses the original human scores and the pool of original texts. |
| `predictions.jsonl` | Student outputs. A2 selects the 2,355 scored human rows for each student. The separate negation predictions belong to later analyses. |

### Additional code for Part B

| File | What to look at |
|---|---|
| [`__main__.py`](../src/robust_likelihood/multiwoz/__main__.py#L636) | Routes `neg-build` and `dec-refs`. Also dispatches [`sim-score`](../src/robust_likelihood/multiwoz/__main__.py#L568) and [`student-predict`](../src/robust_likelihood/multiwoz/__main__.py#L609). |
| [dec_refs.py](../src/robust_likelihood/multiwoz/dec_refs.py#L298) | Coordinates the saved-score analysis. [`discover_dec`](../src/robust_likelihood/multiwoz/dec_refs.py#L38) picks finished December runs, excluding smoke and item-limited runs. |
| [dec_negation.py](../src/robust_likelihood/multiwoz/dec_negation.py#L40) | Contains the templates, seeded unit construction, comparison gaps, and totals by slot and template. |
| [corpus.py](../src/robust_likelihood/multiwoz/corpus.py#L44) and [hypotheses.py](../src/robust_likelihood/multiwoz/hypotheses.py#L27) | Load raw goals, [build value pools](../src/robust_likelihood/multiwoz/hypotheses.py#L56) and express B, X and alternatives in the same wording. |
| [claim1_lm.py](../src/robust_likelihood/multiwoz/claim1_lm.py#L39) and [wk_units.py](../src/robust_likelihood/multiwoz/wk_units.py#L79) | Select the saved rewrites and perturbations that B1 scores. |
| [sim_score.py](../src/robust_likelihood/multiwoz/sim_score.py#L123), [sim.py](../src/robust_likelihood/multiwoz/sim.py#L181) and [robust_likelihood/lmcore.py](../src/robust_likelihood/lmcore.py#L67) | Plan and batch reference and negation rows, format the model prompt, then sum negative log probabilities on the reply tokens including the terminator. |
| [dec_student.py](../src/robust_likelihood/multiwoz/dec_student.py#L137) | Builds the student rows. [`student_predict`](../src/robust_likelihood/multiwoz/dec_student.py#L192) reloads a checkpoint, records differences on 256 saved human pairs and writes negation predictions. |
| [wk_quantile.py](../src/robust_likelihood/multiwoz/wk_quantile.py#L33) and [typv0.py](../src/robust_likelihood/multiwoz/typv0.py#L309) | Calculate weighted cutoffs and load the earlier corpus bootstrap for B3. |
| [reference.py](../src/robust_likelihood/multiwoz/reference.py#L150) and [metrics.py](../src/robust_likelihood/multiwoz/metrics.py#L479) | Reconstruct corpus comparisons and evaluate specificity and contradictory goals. |
| [dec_report.py](../src/robust_likelihood/multiwoz/dec_report.py) | `part_b` prints the reference comparison under B1 and the negation results under B2. `negation_scorers` selects the series and `figure_negation` draws Figure 3. |
| [tests/test_multiwoz_dec.py](../tests/test_multiwoz_dec.py#L67) | Covers unit construction, [model scoring](../tests/test_multiwoz_dec.py#L92), [checkpoint reload](../tests/test_multiwoz_dec.py#L322) and [report assembly](../tests/test_multiwoz_dec.py#L365). |
| [scripts/sim_job.sh](../scripts/sim_job.sh#L155) | Offers a cluster wrapper for the MultiWOZ commands. The CPU replay below runs directly. |

### Part B inputs

The [B manifest](week_dec15_results/manifest_b.json) lists the model folders. The CPU replay opens 31 files, many shared with Part A.

- Reuse the November Qwen3 teacher and edit folders, the three student folders, the shared MultiWOZ configuration and the four common data files for items, hypotheses, vocabulary and subset IDs.
- Read [neg_units.jsonl](../data/multiwoz/derived/neg_units.jsonl) for the 272 test cases. [reference_table.json](../data/multiwoz/derived/reference_table.json) and [reference_replicates.json](../data/multiwoz/derived/reference_replicates.json) supply corpus estimates and bootstrap replicates.
- In each original student folder, the loader checks `predictions.jsonl` and `predictions_neg.jsonl` for negation rows. The separate `predict_neg.json` records checkpoint reload diagnostics. Only regenerating student predictions needs `checkpoint.pt`.

| December folder under `results/multiwoz/` | Files read | Purpose |
|---|---|---|
| `20261216T051402Z-simdec-qwen3_base-F` | `manifest.json`, `refscore.jsonl`, `negscore.jsonl` | Both new references and the teacher’s negation scores. |
| `20261216T051826Z-simdec-qwen3_06_base-F` | `manifest.json`, `negscore.jsonl` | Smaller Qwen model’s negation scores. |
| `20261216T051935Z-simdec-osim_mid-S` | `manifest.json`, `negscore.jsonl` | OSim’s negation scores. |

Generating new model scores also uses [simulator.json](../configs/simulator.json#L54), [claims.json](../configs/claims.json#L8), [fewshot_examples.json](../data/multiwoz/derived/fewshot_examples.json), [rewrites.jsonl](../data/multiwoz/derived/rewrites.jsonl), [perturbations.jsonl](../data/multiwoz/derived/perturbations.jsonl), [fixed.jsonl](../data/multiwoz/derived/fixed.jsonl), [terse.jsonl](../data/multiwoz/derived/terse.jsonl) and [terse_rx.jsonl](../data/multiwoz/derived/terse_rx.jsonl). The saved-score replay skips this stage.

## Results

The [December results directory](week_dec15_results/) contains the committed metrics and manifests. The report command generates the summary and figures in the selected output folder.

| File | What to look for |
|---|---|
| [manifest_a1.json](week_dec15_results/manifest_a1.json) | Two input run paths, widths, offsets, seeds, Git revision and runtime. |
| [metrics_a1.json](week_dec15_results/metrics_a1.json) | [Continuous baseline](week_dec15_results/metrics_a1.json#L3), [prediction checks](week_dec15_results/metrics_a1.json#L212), [November reproduction](week_dec15_results/metrics_a1.json#L346) and [six-bin results](week_dec15_results/metrics_a1.json#L1943). |
| [manifest_a2.json](week_dec15_results/manifest_a2.json) | Three student paths, teacher path, two comparison paths, bootstrap settings, Git revision and runtime. |
| [metrics_a2.json](week_dec15_results/metrics_a2.json) | [Examples](week_dec15_results/metrics_a2.json#L2), [overlaps](week_dec15_results/metrics_a2.json#L12000), [prediction checks](week_dec15_results/metrics_a2.json#L12011) and [rankings and enrichments for all three students](week_dec15_results/metrics_a2.json#L12053). |
| `fig1_bin_width.csv`, `.png`, `.pdf` | The CSV contains points and intervals for two edits and seven scoring settings. The PNG and PDF plot flip rate against mean log probability of the true goal. |
| `fig2_outliers.csv`, `.png`, `.pdf` | The CSV contains teacher T, R-mlp prediction and main tag for the scatterplot. Find pair IDs and all overlapping tags in the A2 JSON. |
| [manifest_b.json](week_dec15_results/manifest_b.json) | The teacher, perturbation, December scoring and student folders used by B1 through B3. |
| [metrics_b.json](week_dec15_results/metrics_b.json) | [Negation results](week_dec15_results/metrics_b.json#L2), [five predictions](week_dec15_results/metrics_b.json#L3896), [coverage and probability comparisons](week_dec15_results/metrics_b.json#L3959) and [reference metrics](week_dec15_results/metrics_b.json#L3981). |
| `fig3_negation.csv`, `.png`, `.pdf` | Median changes and intervals for negated and affirmed values, separated by slot and scorer. |
| `summary.md` | Tables for both parts and the prediction scorecard. |
| [slack_update_1.md](week_dec15_results/slack_update_1.md#L2) | Short draft covering A and B. The first two bullets summarize Part A. |

### Part A predictions

| Plan | Result | Evidence |
|---|---|---|
| P-A1 | Pass | No tested fixed width improved both the flip rate and mean log probability of the gold goal over continuous scoring for either tested wording change. |
| P-A2 | Pass | The largest gap between observed and predicted bin changes across random offsets was 2.00 percentage points, within the 3-point limit. |
| P-A3 | Fail | Small shifts accounted for 12.67% of the first-paraphrase TV change at width 1. The prediction required at least 50%. |
| P-A4 | Pass | The teacher exceeded the upper cutoff in 16 of R-mlp’s 50 largest gaps (32%) and 72 of all 2,355 pairs (3.06%). The ratio is 10.47. |
| P-A5 | Fail | Only the two regressors met the 0.4 Jaccard threshold (0.408). C-mlp’s overlap with R-lin was 0.205 and with R-mlp was 0.176. |

### Part B predictions

| Plan | Result | Evidence |
|---|---|---|
| P-B1 | Pass | Across references the maximum difference in continuous log probabilities was 2.75 × 10⁻¹⁴, below 10⁻⁶. |
| P-B2 | Pass | The variance ratios satisfy broad (0.0907) < chat (0.0944) < none (1). |
| P-B3 | Fail | Chat’s one-typo bin-change rate exceeded broad’s by 5.48 percentage points. The limit was 5. |
| P-B4 | Fail | The teacher respected 32.0% of negations and 100% of affirmations. Both needed to reach 90%. |
| P-B5 | Pass | The strongest of the original students, R-mlp, trailed the continuous teacher by 55/544, or 10.11 percentage points. All three gaps met the 10-point threshold. |

## Run the analyses

Use PowerShell from the repository root. The [project definition](../pyproject.toml) requires Python 3.11 or newer. The following setup uses the active Python environment. NumPy supports the bootstrap, Matplotlib draws the figures and pytest runs tests.

```powershell
python -m pip install -e ".[dev,figures]" numpy
```

### Option 1. Read the saved results or rebuild the report from a fresh clone

The three metrics files are committed. This command copies them to a new temporary folder, so the output stays separate from the originals. You can inspect the JSON directly on GitHub without installing anything.

```powershell
$source = 'docs/week_dec15_results'
$out = Join-Path ([System.IO.Path]::GetTempPath()) ([System.Guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $out | Out-Null
foreach ($name in 'metrics_a1.json','metrics_a2.json','metrics_b.json') {
    Copy-Item -LiteralPath (Join-Path $source $name) -Destination $out
}
python -m robust_likelihood.multiwoz dec-report --out $out
Write-Output (Join-Path $out 'summary.md')
```

**Why Figure 3 can differ.** The A and B report plots ten scorers. The weekly report also includes six Part C students for seed 20261216. To reproduce that version of Figure 3, run the following in the same session.

```powershell
foreach ($name in 'metrics_c.json','metrics_c3.json') {
    Copy-Item -LiteralPath (Join-Path $source $name) -Destination $out
}
python -m robust_likelihood.multiwoz dec-report --out $out
```

### Option 2. Recompute the metrics from the saved model runs on a CPU

This block assumes the ten run directories listed above are present locally. It reads the exact folders from the three manifests, so a newer run cannot silently replace one. A1 and A2 are independent. Part B reuses A1’s code and original scores and can also run independently. No API key, GPU or checkpoint is needed for this path.

```powershell
$source = 'docs/week_dec15_results'
$a1 = Get-Content -Raw -LiteralPath "$source/manifest_a1.json" | ConvertFrom-Json
$a2 = Get-Content -Raw -LiteralPath "$source/manifest_a2.json" | ConvertFrom-Json
$b = (Get-Content -Raw -LiteralPath "$source/manifest_b.json" | ConvertFrom-Json).inputs
$out = Join-Path ([System.IO.Path]::GetTempPath()) ([System.Guid]::NewGuid().ToString())
$teacherRuns = @($a1.inputs.phase2, $a1.inputs.uperturb)
$students = @($a2.students)
$modelRuns = @($a2.phase2, $a2.others.'osim_mid|S', $a2.others.'userlm|S')
$bRuns = @($b.phase2, $b.uperturb, $b.refscore, $b.negscore.'qwen3_06_base|F', $b.negscore.'osim_mid|S')
$bStudents = @($b.students)

python -m robust_likelihood.multiwoz dec-binning --runs @teacherRuns --out $out
python -m robust_likelihood.multiwoz dec-outliers --runs @students --phase2 @modelRuns --out $out
python -m robust_likelihood.multiwoz dec-refs --runs @bRuns --students @bStudents --out $out
python -m robust_likelihood.multiwoz dec-report --out $out
Write-Output $out
```

The Qwen3-8B run supplies both `refscore` and `negscore`, so it appears only once in `$bRuns`. The [CLI](../src/robust_likelihood/multiwoz/__main__.py#L263) defaults to an empty student list. Omitting `--students` leaves the student rows and P-B5 out of the result. Check that `metrics_b.json` contains all five prediction IDs and 14 scorer entries. Four continuous teacher entries have the same gaps as the raw teacher, so the report collapses them.

### Option 3. Regenerate the Part B input scores

Only use this path to rebuild the data. It writes files in the project. The [plan’s command list](week_dec15_plan.md#L427) abbreviates the arguments. The commands below include the required prompt formats and sample directory.

The existing [negation file](../data/multiwoz/derived/neg_units.jsonl) is ready to use. Rebuilding it requires `data/multiwoz/raw/MultiWOZ_2.1/data.json`. The following command replaces the derived negation file.

```powershell
python -m robust_likelihood.multiwoz neg-build
```

The GPU stage needs the model dependencies (`python -m pip install -e ".[lm]" numpy`), access to the configured model weights, and the November teacher sample folder. The last command additionally needs the three original student checkpoints. It writes predictions back into those student folders.

```powershell
$b = (Get-Content -Raw -LiteralPath 'docs/week_dec15_results/manifest_b.json' | ConvertFrom-Json).inputs
$bStudents = @($b.students)
python -m robust_likelihood.multiwoz sim-score --model qwen3_base --format F --parts "refscore,negscore" --samples-dir $b.phase2
python -m robust_likelihood.multiwoz sim-score --model qwen3_06_base --format F --parts negscore
python -m robust_likelihood.multiwoz sim-score --model osim_mid --format S --parts negscore
python -m robust_likelihood.multiwoz student-predict --runs @bStudents
```

To analyze the new scores, use the three newly printed run folders in place of the three December folders in `$bRuns`. Keep the November Phase 2 and perturbation paths. Rerun `dec-refs` and `dec-report` with a new output folder. The original manifests continue to point to the earlier runs.

### Verification

The CPU replay reproduced all three metrics JSON objects and both sections of the weekly summary. Figures 1 and 2 matched the saved CSV and PNG files. Figure 3 matched after adding the two Part C metrics files. Git revision, time and runtime fields in newly written manifests can differ. The GPU commands above describe how the inputs were produced. This check used the saved model outputs.
