# Part V · Restaurant comparison before inference

Whether verbalized probability improves negation remains open because neither pilot ran.
Retention of affirmation and contradiction evidence is also unmeasured.
The posterior analysis reproduces the archived Base results, but new paired ratios are unavailable.
Comparing checkpoints and the exact-wording prompt requires the pinned GPU runs.

## STOP 1 passed · STOP 2 pending

The frozen inputs contain 235 items and 272 negation units. Each pilot has 1,236 rows across 49 batches. Full scoring covers 73,224 rows plus 4,944 controls. No Part V model scores are available. Parse rates, peak memory and GPU-hours await the pilots.

The primary outcome is the paired Base V minus T difference in negation respect. Its 95% interval must be entirely above zero to count as evidence of improvement. Predictions P-V1 through P-V5 remain unscored.

## CPU checks

December B2 recorded 174/544 negations and 272/272 affirmations respected. January A5 reported Base top-1 of 44.68% and mean log q(G) of −1.402.
The archived A5 replay verified 12,204 ordered keys and batch sizes. The largest absolute difference across 15 checks was 0.

The ten-card oracle gives unit mass under each hypothesis and H1 posteriors of 0.75, 1/3, 0.25 and 0.50. A constant p of 0.5 produces the following baseline. Intervals use 2,000 whole-item draws. Drift counts refer to pairs.

| Evaluation | Constant score [95% interval] (usable/total) |
|---|---|
| Typo drift | 0.00 [0.00, 0.00] (1044/1044) |
| Paraphrase drift | 0.00 [0.00, 0.00] (1015/1015) |
| Negation | 0.0% [0.0, 0.0] (544/544) |
| Affirmation | 0.0% [0.0, 0.0] (272/272) |
| Mean absolute corpus gap | 2.76 [2.59, 3.06] (581/581) |
| Contradiction win | 0.0% [0.0, 0.0] (228/228) |
| Top-1 | 18.6% [18.3, 18.8] (235/235) |
| Mean log q(G) | -1.69 [-1.70, -1.68] (235/235) |

Zero drift alone rewards a scorer that cannot distinguish any goals. Fractional top-1 gives uniform credit when all candidates tie.

## Remaining work

The local GPU cannot hold the bf16 weights. The cluster connection timed out before authentication. The six main cells, two reversed practice orders and two plain Instruct controls remain pending. Figures 1–4 and scored examples require those outputs. See [the execution record](../week_jan04_partV_decisions.md).

Regenerate this CPU validation with `python -m robust_likelihood.multiwoz v-report --run partV-01 --prepared-only`.

## Reproduce

Use the project checkout with the dev, lm and figures extras and both pinned snapshots cached.
Keep the same run directory for every command. Raw batches and traces live under
`results/multiwoz/partV-01/`. The Slurm jobs run sequentially. Review the measured pilot
budget and validity before starting the second block. A failed check leaves its files in place.

```bash
set -e
export PYTHONPATH="$PWD/src"
python -m pytest
python -m robust_likelihood.multiwoz v-prepare --run partV-01
python -m robust_likelihood.multiwoz v-check --run partV-01
flags=(--wait --ignore-pbs -p gpu --gres=gpu:h100-47:1 --export=ALL,VENV_DIR=/var/tmp/cuizq-rl,VENV_TAR=$HOME/envs/cuizq-rl.tar)
sbatch "${flags[@]}" --time=03:00:00 scripts/sim_job.sh multiwoz v-score --run partV-01 --model qwen3_base --stage pilot
sbatch "${flags[@]}" --time=03:00:00 scripts/sim_job.sh multiwoz v-score --run partV-01 --model qwen3_inst --stage pilot
python -m robust_likelihood.multiwoz v-check --run partV-01 --stage pilot
```

Continue in the same Bash session after STOP 2 passes. The time limit in minutes comes from
each pilot's measured throughput, load time and 20% margin.

```bash
for model in qwen3_base qwen3_inst
do
  minutes=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["projection"]["wall_minutes"])' results/multiwoz/partV-01/check_pilot.json "$model")
  sbatch "${flags[@]}" --time="$minutes" scripts/sim_job.sh multiwoz v-score --run partV-01 --model "$model" --stage full --resume
done
python -m robust_likelihood.multiwoz v-check --run partV-01 --stage full
python -m robust_likelihood.multiwoz v-report --run partV-01
python -m pytest
```
