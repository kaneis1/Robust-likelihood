# Part V decisions and execution record

## V1 · 31 December 2026

Started from week-jan04 at 86561de596a8738ed44cd988f36887f1ae935f5d on the new local
branch multiwoz-verbalized. Left the supplied plan, mention-bias work and other untracked files
in place. The original test run passed all 374 tests in 231.10 seconds. Used PYTHONPATH=src
for new CLI calls in the local checkout. The Slurm wrapper already sets it.

Appendix A passed before implementation. **STOP 1 passed** for partV-01. Both v-prepare
and v-check verified 235 items, 233 distinct turns, 1,044 original pairs, 1,015 paraphrase pairs,
5,620 probe scores and 6,584 B2 scores across 272 units. The fixed pilot has 24 item batches
and 25 B2 batches (564 + 672 rows). Three mismatched items affect two B2 units.
The commands print all four turns and eight hypotheses of SNG01165|neg:food. Italian is one
of six alternatives to Thai. Rejecting Thai alone cannot single out Italian.

The frozen manifest hash is 5b216b3f263fc5e3bb723fd95cfb461de5e3dce66b106b79160e5222f433df1c.
The row hash is 0c21526ec5ad09a9fa608a832edbd2f25834a2b01b8e408a7ece47e28b83c72b.
Hash JSON canonically and normalize source file newlines to LF across Git worktrees. Hash
H and U as separate literal UTF-8 strings. Preserve saved group order within the hash-selected
pilot. Render chat with the pinned tokenizer and check the rendered hashes before reuse.

Archived December B2 and January A5 both give 174/544 negations and 272/272 affirmations.
A5 gives top-1 0.446809, mean log q(G) −1.401598 and contradiction log BF 5.788337.
These numbers are historical checks only. No API calls, training or new data draws.

## V2 · Scoring and diagnostics

F and S go through SimFormat and the existing right-padded likelihood batches. The optional
token log output reads the same float32 gather used for S. A separate Base diagnostic omits
only the newline. V and E share the practice records, single-target wrapper, 48-token cap and
greedy configuration. Decode to the first end ID or newline, keeping the rest separately.
Only a whole numeric first line can enter the analysis. Zero is valid and receives the
declared log floor. The permissive parser is diagnostic only.

The ten-card oracle returned unit masses and the four intended posteriors. The 23 focused
scorer and regression tests passed in 24.56 seconds on CPU, including a fake model and both
padding directions. No simulated output enters the experiment.

## V3 · Run layout and STOP 2

Both local pilot preflights stopped before model loading. The GPU reported 8,518,369,280 bytes
total and 7,385,120,768 bytes free. The installed torch build also lacks sm_120 support and
the two pinned snapshots are absent from the Hugging Face cache. No local sbatch is available.
The configured NUS route timed out on three attempts during the SSH handshake before authentication.
No cluster job was submitted. **STOP 2 remains blocked** for both checkpoints. There are zero
completed model rows. Strict validity, peak allocated memory, throughput, recommended wall time
and GPU-hours are unmeasured. Do not use the A5 timing as a Part V measurement.

A successful pilot can supply 49 complete groups per method. The full run checks identical
inputs, code, tokenizer, library versions, device model and rendered prompts before reuse.
It measures throughput per batch family and repeats a fixed batch. The projection uses 458
remaining batches per main method, 49 per control at that method's pilot rate, one measured
load per checkpoint and a 20% margin. Count the repeated batch only as a diagnostic.
The per-method gate permits independent work when another method fails. A full report needs
both checkpoints and all four controls. All 19 Part V tests passed in 6.58 seconds at this step.

## V4 · Paired analysis and archived replay

Each estimate uses its own complete keys. A rewrite ratio requires the same two hypotheses on
both turns. A posterior requires every class and a B2 contrast requires X and all Y on all
four turns. The B row and the tie controls do not enter these contrasts. A turn with an
all-zero vector is counted as a normalization failure, retained as a tie under the specified
floor, then removed in a separate sensitivity check. The positive analysis requires complete
positive vectors. Raw probabilities are never floored for mass checks.

All methods share 2,000 item-cluster draws at seed 20270104. The median of an even resample
averages both middle observations. Corpus replicate b is paired with item replicate b. Report
rates as fractions and paired rate changes in percentage points. Binary bounds retain the
known side of each incomplete contrast. The primary Base endpoint uses the lower percentile
bound. Other margins use point estimates and flag intervals spanning a margin.

CPU validation used the saved restaurant portion of 20261228T095551Z-domscore-qwen3_base.
The pinned revision, ordered keys and batch sizes matched all 12,204 rows. All 15 checks
against metrics_a5.json matched exactly (maximum absolute difference 0). No historical rows
enter the new paired estimates. The constant scorer gave zero drift, zero negation,
affirmation and contradiction wins, and the uniform top-1 of 0.185603. All 24 focused tests
passed in 8.19 seconds, including whole-unit missingness and the positive B2 fixture.

## V5 · Report and regression checks

The [CPU report](week_jan04_partV_results/summary.md) records the frozen inputs, analytic
baseline, oracle and archive checks. Its coverage table lists planned rows. The scored
report remains gated. The four figures, raw diagnostics, paired findings, controls and
prediction outcomes have no new measurements. The --prepared-only flag produces this
validation report without mixing the archive into T. The two Bash blocks passed bash -n.
The main and control counts in the coverage file sum to 78,168. No files were pushed.

The end-to-end test exercises pilot checks, reuse, both full cells per method, controls,
the four figure exports (PNG, PDF and source CSV), and failed parse and hash checks in a
temporary directory. An early fixture used decimal offsets for exact ties. Subtraction
introduced tiny differences, so the fixture now uses exactly representable binary offsets.
The strict decision rule and the separate 1e-6 tolerance diagnostic are unchanged.

The separate January student regression used the December manifest's phase2 and Jev folders,
its negation set and the saved R-mlp chat-augon-20261124 predictions. Both thread settings
gave the same two one-ulp differences from the archived metrics_c3 block. In cont, the upper
95% limit on posterior_hrewrite sd_p_goal was 0.10237765455917949 instead of 0.1023776545591795.
The seen_food mean_log_p_goal upper limit was −1.1333501872403775 instead of −1.1333501872403773.
Every other value matched. Replaying the unmodified source from 86561de on this machine
gave exactly the current block. The archived difference therefore predates Part V.
The single-thread, default and original-source checks took 55.65, 43.81 and 44.12 seconds.

The final python -m pytest run passed all 399 tests in 152.34 seconds. STOP 1 passed again
with the original frozen hash. The next model operation is the Base pilot. A local transfer
bundle of the five Part V commits belongs under results/multiwoz/partV-01 and requires
86561de in the receiving repository. No historical score files are needed for full inference.
