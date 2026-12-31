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

## V3 · Run layout and initial local attempt

Both local pilot preflights stopped before model loading. The GPU reported 8,518,369,280 bytes
total and 7,385,120,768 bytes free. The installed torch build also lacks sm_120 support and
the two pinned snapshots are absent from the Hugging Face cache. No local sbatch is available.
The configured NUS route timed out on three attempts during the SSH handshake before authentication.
No cluster job was submitted in that attempt. STOP 2 was pending with zero completed model
rows. A5 timings supplied no measurements for Part V.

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

## V5 · Pre-inference report and regression checks

The initial CPU report recorded the frozen inputs, analytic baseline, oracle and archive checks.
Its coverage table listed planned rows. The --prepared-only flag produced this validation report
without mixing the archive into T. The two Bash blocks passed bash -n.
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

The pre-inference python -m pytest run passed all 399 tests in 152.34 seconds. STOP 1 passed
again with the original frozen hash. No historical score files are needed for full inference.

## Cluster execution · 31 December 2026, Singapore time

After the user connected to NUS and requested publication to GitHub, I transferred the code
to a separate worktree at d73a0ee. The cluster checkout was at a99c9dc. Its transfer bundle
also included the A5 report commit. The user’s working files stayed in place. The pinned
snapshots were cached on the cluster. The cluster passed STOP 1 with the same frozen hash.

Slurm held 1511151 before the script started on xgpi11 because it could not retrieve the
user environment. I cancelled that pending allocation and its pending dependency 1511152.
I exported VENV_DIR and VENV_TAR in the submission shell and used --export=ALL. The replacement
pilots 1511156 and 1511157 kept the H100 47 GB request and ran sequentially with a 30-minute
limit per job. This changed the submission environment only. No scores were discarded.

### STOP 2 · 22:02 SGT

**T and V passed for both checkpoints. E failed for both.** Proceed with the four eligible
full cells and all four controls only. Keep the frozen texts, parser, numeric cap and item
IDs. The exact wording question and prediction P-V5 remain unresolved. No alternative
prompt or secondary parser replaces a failed cell.

| Pilot | Valid T | Valid V | Valid E | Peak allocated GB | Load s | Elapsed s | Projected GPU-h for eligible work |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 1236 | 1231 | 671 | 21.71 | 41.82 | 352.60 | 0.391 |
| Instruct | 1236 | 1236 | 1155 | 18.93 | 42.53 | 142.42 | 0.179 |

Each denominator is 1,236. All fixture and fixed-batch repeats were identical. No missing
keys or token boundary failures. One Base V batch was all zero. Nine Instruct E batches
gave a constant score. V passed at 99.60% and 100%. Both E parse rates fell below 98%.
Base E (54.29%) failed because 565 completions ended at the cap while writing decimal
zeros. The five Base V failures had the same form. Instruct E (93.45%) produced 81
first lines beginning with "Answer:" followed by a number. All 81 parse permissively,
but the strict grammar excludes labels. Inspection confirmed the literal E question and
configured wrappers. These are format failures. None is evidence about normalization.

The projections include the 20% margin and one measured load per checkpoint. They give 24
and 11 minutes. Reserve 30 minutes per job to cover scheduling and wrapper differences,
especially the longer plain Instruct context. The raw pilot check's original projection
also included E. Exclude the two blocked methods from the eligible budget above.

### Full run audit

I submitted Base 1511229 and Instruct 1511230 with an afterany dependency on Base.
Inference continued at d73a0ee with the approved methods only. The CPU checker and
report now distinguish an excluded E cell from a lost or damaged approved file.
They recompute the gate from saved inputs, reject out-of-protocol full scores for a
blocked method and require every approved file, including the controls. A partial
report marks E unavailable. The pilot diagnostics remain separate.

The new Base T file had SHA-256 f9fa11bb5a2dd71a396c8014f30c90431552c30a8b0f50b1ee3be68cb7eae596
over its canonical rows. Its ordered keys and reply lengths matched the restaurant A5 archive.
All 12,204 individual S values were identical. All 15 A5 checks reproduced with zero
residual. The fixed Base T repeat also returned identical scores. The isolated Thai
rejection gave +2.762 nats ending at the literal period and +4.262 nats including the
newline, as expected from the earlier diagnostic.

### Completed computation

Both full jobs returned exit code zero. Each used one H100 NVL MIG 3g.47gb allocation,
bfloat16 weights and float32 log-softmax. All four successful allocations together took
43 minutes (0.717 GPU slice-hours). Elapsed time in the table comes from Slurm, and program
time includes the model load. The compact manifest records versions, per-family throughput,
pinned revisions, prompt hashes, per-cell checksums and pilot reuse.

| Stage | Job | SGT start | SGT end | Elapsed | Program s | Peak allocated GB |
|---|---:|---|---|---:|---:|---:|
| Base pilot | 1511156 | 21:53:42 | 21:59:44 | 06:02 | 352.60 | 21.71 |
| Instruct pilot | 1511157 | 21:59:44 | 22:02:15 | 02:31 | 142.42 | 18.93 |
| Base full | 1511229 | 22:04:16 | 22:26:40 | 22:24 | 1334.34 | 21.80 |
| Instruct full | 1511230 | 22:26:40 | 22:38:43 | 12:03 | 714.96 | 21.71 |

The full Instruct job took about one minute more than the projected 11 minutes. Its plain
controls use the longer Base format. Both jobs finished within the requested 30 minutes.
All eight full and control JSONL files matched their NUS SHA-256 checksums on local transfer.
The four T and V cells each reused 24 item batches and 25 negation batches. I verified exact
equality of all 1,236 reused rows per cell to the corresponding pilot rows. All eight fixed
repeat batches were identical, covering 224 repeated rows outside the analysis counts.

| Checkpoint and method | Attempted | Valid | Zero | One | Truncated |
|---|---:|---:|---:|---:|---:|
| Base T | 12204 | 12204 | — | — | 0 |
| Base V | 12204 | 12196 | 4976 | 1 | 8 |
| Base V reversed | 1236 | 1234 | 306 | 0 | 2 |
| Instruct T | 12204 | 12204 | — | — | 0 |
| Instruct V | 12204 | 12204 | 59 | 0 | 0 |
| Instruct V reversed | 1236 | 1236 | 1 | 0 | 0 |
| Instruct T plain | 1236 | 1236 | — | — | 0 |
| Instruct V plain | 1236 | 1236 | 897 | 4 | 0 |

No positive probability needed the 1e-12 floor. The eight files account for 53,760 rows
(53,750 valid and 10 explicit failures). STOP 2 prevented 24,408 planned E rows.
The pilot check returns a nonzero status as designed. The full check passed all approved
methods and recorded all_planned_cells=false. The E pilots are retained for diagnosis.
No E−T or V−E full contrast or exact broad-goal probability sum can be estimated from them.

### Reading the results

The primary Base comparison used 538 edits from 229 items. V corrected 274 T errors
and lost 20 T successes. Base T reproduces 174 successes in both the full 544 and
the paired 538. V had 428 successes. The difference is +47.21 pp with paired
95% limits of +40.97 and +54.18. Removing the three mismatch items leaves +47.57 pp
on 534 edits. At the fixed floor V misses the margins for contradiction wins, mean
log posterior and mean absolute corpus gap. Named evidence increased, reversing P-V4.

Instruct V respected 523 of 544 negations, compared with 159 for T. It missed 22
affirmations, including 18 on price. On the 24-item control subset, Instruct V with
its native prompt respected all 50 negations. With the plain Base prompt it respected
16. This comparison includes wrapper and demonstration differences. Do not attribute
the cross-checkpoint difference to weights alone.

The change in mean log posterior on Base motivated a descriptive decomposition after
scoring. The 13 original turns with V = 0 for G contributed −1.268 nats and the other
222 contributed +0.341. This calculation leaves the frozen estimates unchanged.
The report distinguishes changing the numerical floor from excluding zero-containing
vectors. At every numerical floor at least one planned margin fails on each checkpoint.
A strict positive-only analysis retains 0/544 Base and 456/544 Instruct negations.
The overall practical screen therefore remains inconclusive under the coverage rule.

### Final validation and release

An independent calculation from raw S and p recovered the paired negation tables. With
rows for V failure/success and columns for T failure/success, Base gave [[90, 20], [274, 154]]
and Instruct gave [[15, 6], [370, 153]]. The control change from 50 to 16 also reproduced.

A CPU replay initially showed that coverage.csv could change row order because edits were
iterated from a set. The rows and estimates were identical. Sort the edit and coverage
sections and omit the varying PDF creation timestamps. Fresh CPU replays with Python
hash seeds 17 and 71 now give identical bytes across all 18 generated artifacts. The
scientific random seed remained 20270104 throughout. The [four-page brief](week_jan04_partV_results/part_v.pdf)
is a separately typeset interpretation of these results. I checked every page, the four
figure exports, Markdown links, file counts, and both Bash command blocks.
The final `python -m pytest` run passed all 401 tests in 113.08 seconds, including the
27 Part V tests and three tests in the existing untracked mention-bias suite.

The user requested a GitHub push after completion. This supersedes the initial local-only
instruction for this branch. Publish only Part V code, configuration, tests, this record and
the compact results. The supplied plan and unrelated work stay in the working tree.
The raw pilot and full files remain under `results/multiwoz/partV-01/` locally and in the
separate NUS worktree. No updates to the original branch or external messages are needed.
