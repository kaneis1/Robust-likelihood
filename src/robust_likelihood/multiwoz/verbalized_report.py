"""Part V. CPU-only replay of verified restaurant scores and an explicit pre-inference report."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from robust_likelihood.multiwoz import verbalized as v, verbalized_analysis as analysis
from robust_likelihood.multiwoz.corpus import SLOTS
from robust_likelihood.storage import read_json, read_jsonl, write_json

METHODS = ("T", "V", "E")
CHECKPOINTS = {v.BASE: "Base", v.INST: "Instruct"}
LABELS = ("Typo drift", "Paraphrase drift", "Negation", "Affirmation", "Mean absolute corpus gap",
          "Contradiction win", "Top-1", "Mean log q(G)")
COLORS = {"T": "#2166ac", "V": "#b84713", "E": "#00836a", "constant": "#686275"}
FIGURES = ("fig1_negation", "fig2_robustness", "fig3_log_ratios", "fig4_posterior")
ARCHIVE = "20261228T095551Z-domscore-qwen3_base"


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def replay_archive(root, manifest, data, groups, pop, boot, refs):
    """Independent regression check only. Archived T is never placed in a new cell."""
    folder = root / v.RESULTS_DIR / ARCHIVE
    if not (folder / "manifest.json").is_file():
        return {"status": "A5 raw archive absent"}
    info = read_json(folder / "manifest.json")
    if info["revision"] != manifest["models"][v.BASE]["revision"]:
        raise ValueError("A5 revision mismatch")
    old = [r for file in ("scores", "negscore") for r in read_jsonl(folder / f"{file}.jsonl")
           if r["domain"] == "restaurant"]
    rows = []
    for (ref, n), saved in zip(((r, len(g)) for g in groups for r in g), old, strict=True):
        identity = (saved["item_id"], saved.get("unit_id", saved["item_id"]), saved["variant"],
                    saved.get("hyp", saved.get("hyp_key")), saved["batch"])
        if (ref["item_id"], ref["group_id"], ref["variant"], ref["hyp_key"], n) != identity:
            raise ValueError(f"A5 batch mismatch at {v.key(ref)}")
        rows.append(ref | {"score": -saved["S"]})
    stats = analysis.summarize(pop, [analysis.observations(data, rows)], boot, refs)
    checks = analysis.historic_metrics(stats, manifest["history"]["A5"])
    return {"run": ARCHIVE, "rows": len(rows), "sha256": v.fingerprint(old), "checks": checks,
            "max_absolute_difference": max(abs(s["difference"]) for s in checks.values())}


def fmt(x, precision=3):
    return "—" if x is None else f"{x:.{precision}f}"


def estimate(cell, paired=False, *, counts=True):
    value, ci = cell["value"], cell["ci95"]
    if value is None:
        return "—"
    scale = 100 if cell["rate"] and not paired else 1
    suffix = (" pp" if paired else "%") if cell["rate"] else ""
    digits = 1 if cell["rate"] else 2
    text = fmt(value * scale, digits) + suffix
    if ci:
        text += f" [{fmt(ci[0] * scale, digits)}, {fmt(ci[1] * scale, digits)}]"
    return text + (f" ({cell['n']}/{cell['total']})" if counts else "")


def scores_csv(model, label, stats, *, paired=False, subset="all"):
    rows = []
    for k, name in zip(analysis.MAIN, LABELS):
        cell = stats[k]
        ci = cell["ci95"] or [None, None]
        bounds = cell.get("missing_bounds") or [None, None]
        rows.append({"model": model, "method": label, "subset": subset, "metric": name,
                     "n": cell["n"], "total": cell["total"], "items": cell["items"],
                     "unit": ("pp" if paired else "fraction") if cell["rate"] else "nats",
                     "value": cell["value"], "low95": ci[0], "high95": ci[1], "bound_low": bounds[0],
                     "bound_high": bounds[1], "left": cell.get("left", {}).get("value"),
                     "right": cell.get("right", {}).get("value")})
    return rows


def rate(row):
    return "—" if row["value"] is None else f"{row['value'] * 100:.1f}%"


def paired_details(result):
    """Show the distinctions that can disappear in aggregate robustness or accuracy."""
    effects = result["paired"]["V-T"]
    comparisons = result["comparisons"]["V-T"]
    lines = ["### Negation and ties", "",
             "Respect means the edit lowered the score of the mentioned value X relative to its alternatives. "
             "A reversal is stricter. X must lead on affirmation and fall below the alternatives’ mean on negation.", "",
             "| Slot | Paired edits | T respect | V respect | V − T [95% interval] | V tie | V reversal | V strictly last |",
             "|---|---:|---:|---:|---|---:|---:|---:|"]
    for s, name in zip(("", "/food", "/area", "/pricerange"), ("All", "Food", "Area", "Price")):
        prefix = "neg" + s
        respect = effects[prefix + "/success"]
        cols = [name, str(respect["n"]), rate(respect["right"]), rate(respect["left"]), estimate(respect, True)]
        cols += [rate(effects[prefix + "/" + k]["left"]) for k in ("tie", "reversal", "last")]
        lines.append("| " + " | ".join(cols) + " |")
    (neither, lost), (fixed, both) = comparisons["decisions"]["neg"]["failure_success"]
    lines += ["", f"V corrected {fixed} T failures and lost {lost} T successes. Both succeeded on {both} edits "
              f"and both failed on {neither}. Ties count as failures. The equal-slot averages were "
              f"{rate(effects['neg/macro']['right'])} for T and {rate(effects['neg/macro']['left'])} for V.", "",
              f"The 1e-6 nat tolerance changes {rate(effects['neg/tolerance_change']['right'])} of T decisions "
              f"and {rate(effects['neg/tolerance_change']['left'])} of V decisions. "
              "The main comparison uses the exact sign.", "",
              "### Evidence on the original turn", "",
              "| Metric | T | V | V − T [95% interval] |", "|---|---:|---:|---|"]
    rows = [("Named evidence retained", "size/named/kept"), ("Omitted evidence retained", "size/omitted/kept"),
            ("Contradiction log ratio", "contra/mean_D"), ("Posterior Brier score", "post/orig/brier"),
            ("Top-1, all slots named", "post/orig/named/top1"), ("Top-1, some omitted", "post/orig/omitted/top1"),
            ("Tied first place", "post/orig/top_tie"), ("All classes tied", "post/orig/constant"),
            ("First winner changes after paraphrasing", "change/para1/first_flip"),
            ("No shared winners after paraphrasing", "change/para1/disjoint")]
    for name, key in rows:
        effect = effects[key]
        show = rate if effect["rate"] else lambda stat: fmt(stat["value"])
        lines.append(f"| {name} | {show(effect['right'])} | {show(effect['left'])} | {estimate(effect, True)} |")
    original = comparisons["ranking"]["orig"]
    ratios = comparisons["ratios"]["all"]
    lines += ["", "Evidence retained is the mean of the three slot means divided by the corresponding mean corpus "
              "reference. A ratio of 1 matches this proxy. Smaller Brier scores are better.", "",
              f"Across {original['n']} complete original rankings, the median Spearman correlation was "
              f"{fmt(original['rho']['value'])} with {original['undefined']} undefined constant rankings. "
              f"Top sets matched on {rate(original['same_top'])}. Of {ratios['n']} paired goal contrasts, "
              f"{rate(ratios['within_factor_two'])} agreed within a factor of two.", "",
              "### Sensitivity to missing answers and zeros", "",
              "| Analysis | Negation V − T [95% interval] | V mean log q(G) | V corpus gap |",
              "|---|---|---:|---:|"]
    alternatives = [("Primary floor 1e-12", result),
                    ("Exclude mismatched items", result["without_mismatch"])]
    alternatives += [({"positive": "Positive vectors only", "exclude_zero": "Exclude all-zero vectors"}.get(k, "Floor " + k), r)
                     for k, r in result["sensitivity"].items()]
    for label, entry in alternatives:
        paired = entry["paired"]["V-T"]
        neg = paired["neg/success"]
        change = estimate(neg, True) if neg["n"] else f"— (0/{neg['total']})"
        details = [f"{fmt(paired[k]['left']['value'])} ({paired[k]['n']}/{paired[k]['total']})"
                   for k in ("post/orig/log_q", "size/abs_gap")]
        lines.append(f"| {label} | {change} | {details[0]} | {details[1]} |")
    lower, upper = effects["neg/success"]["missing_bounds"]
    if effects["neg/success"]["n"] < effects["neg/success"]["total"]:
        lines += ["", f"Allowing every missing outcome to favor either side bounds the full-sample difference "
                  f"at [{lower:.1f}, {upper:.1f}] pp. These bounds address missingness alone.", ""]
    else:
        lines += ["", "Every eligible negation has a paired result at the primary floor.", ""]
    split = result["zero_diagnostics"]
    zero, positive = split["gold_zero"], split["gold_positive"]
    if zero["n"] and positive["n"]:
        lines += ["**Where the log-score change came from.** In a descriptive check after scoring, "
                  f"V gave the recorded goal a zero on {zero['n']} of {zero['paired']} original turns. "
                  f"These turns contributed {zero['contribution_to_change']:+.3f} nats to the overall change "
                  f"in mean log q(G). The {positive['n']} positive answers contributed "
                  f"{positive['contribution_to_change']:+.3f} nats. Both groups remain in the primary estimate.", ""]
    return lines


def commands(run):
    cmd = "python -m robust_likelihood.multiwoz"
    return f"""## Reproduce

For a CPU replay with the saved batches and the project installed, use
`{cmd} v-report --run {run}`. This rechecks both stages before analysis.
Raw batches and traces live under `results/multiwoz/{run}/` and stay out of Git.
To repeat inference, use a fresh checkout with the dev, lm and figures extras, the original
derived data and both pinned snapshots cached. The Slurm jobs run sequentially. Review the measured pilot
budget and validity before starting the second block. A failed pilot leaves its files in place.
The full scorer skips rejected methods and their controls. A missing pilot blocks its checkpoint.

```bash
set -e
export PYTHONPATH="$PWD/src"
python -m pytest
{cmd} v-prepare --run {run}
{cmd} v-check --run {run}
export VENV_DIR=/var/tmp/cuizq-rl VENV_TAR="$HOME/envs/cuizq-rl.tar"
flags=(--wait --ignore-pbs -p gpu --gres=gpu:h100-47:1 --export=ALL)
sbatch "${{flags[@]}}" --time=00:30:00 scripts/sim_job.sh multiwoz v-score --run {run} --model qwen3_base --stage pilot
sbatch "${{flags[@]}}" --time=00:30:00 scripts/sim_job.sh multiwoz v-score --run {run} --model qwen3_inst --stage pilot
if ! {cmd} v-check --run {run} --stage pilot
then
  echo 'Inspect check_pilot.json. Do not run methods that failed STOP 2.'
fi
```

Continue with the approved methods in the same Bash session after reviewing STOP 2.
The wall time allows at least 30 minutes for each checkpoint, including the controls.

```bash
for model in qwen3_base qwen3_inst
do
  minutes=$(python -c 'import json,sys; print(max(30,json.load(open(sys.argv[1]))["models"][sys.argv[2]]["eligible_budget"]["wall_minutes"]))' results/multiwoz/{run}/check_pilot.json "$model")
  sbatch "${{flags[@]}}" --time="$minutes" scripts/sim_job.sh multiwoz v-score --run {run} --model "$model" --stage full --resume
done
{cmd} v-check --run {run} --stage full
{cmd} v-report --run {run}
python -m pytest
```"""


def prepared_summary(run, metrics):
    replay = metrics["archive_replay"]
    lines = ["# Part V · Restaurant comparison before inference", "",
             "Whether verbalized probability improves negation remains open because neither pilot ran.",
             "Retention of affirmation and contradiction evidence is also unmeasured.",
             "The posterior analysis reproduces the archived Base results, but new paired ratios are unavailable.",
             "Comparing checkpoints and the exact-wording prompt requires the pinned GPU runs.", "",
             "## STOP 1 passed · STOP 2 pending", "",
             "The frozen inputs contain 235 items and 272 negation units. Each pilot has 1,236 rows across "
             "49 batches. Full scoring covers 73,224 rows plus 4,944 controls. No Part V model scores "
             "are available. Parse rates, peak memory and GPU-hours await the pilots.", "",
             "The primary outcome is the paired Base V minus T difference in negation respect. "
             "Its 95% interval must be entirely above zero to count as evidence of improvement. "
             "Predictions P-V1 through P-V5 remain unscored.", "",
             "## CPU checks", "",
             "December B2 recorded 174/544 negations and 272/272 affirmations respected. "
             "January A5 reported Base top-1 of 44.68% and mean log q(G) of −1.402."]
    if "checks" in replay:
        lines += [f"The archived A5 replay verified {replay['rows']:,} ordered keys and batch sizes. "
                  f"The largest absolute difference across {len(replay['checks'])} checks was "
                  f"{replay['max_absolute_difference']:.6g}."]
    lines += ["", "The ten-card oracle gives unit mass under each hypothesis and H1 posteriors of "
              "0.75, 1/3, 0.25 and 0.50. A constant p of 0.5 produces the following baseline. "
              "Intervals use 2,000 whole-item draws. Drift counts refer to pairs.", "",
              "| Evaluation | Constant score [95% interval] (usable/total) |", "|---|---|"]
    for name, metric in zip(LABELS, analysis.MAIN):
        lines.append(f"| {name} | {estimate(metrics['constant'][metric])} |")
    lines += ["", "Zero drift alone rewards a scorer that cannot distinguish any goals. "
              "Fractional top-1 gives uniform credit when all candidates tie.", "",
              "## Remaining work", "",
              "The local GPU cannot hold the bf16 weights. The cluster connection timed out before authentication. "
              "The six main cells, two reversed practice orders and two plain Instruct controls remain pending. "
              "Figures 1–4 and scored examples require those outputs. See [the execution record](../week_jan04_partV_decisions.md).",
              "", "Regenerate this CPU validation with "
              f"`python -m robust_likelihood.multiwoz v-report --run {run} --prepared-only`.", "",
              commands(run)]
    return "\n".join(lines) + "\n"


def example_inputs(data):
    unit = next(u for u in data["neg"] if u["unit_id"] == v.CASE)
    lines = ["# Restaurant examples", "", "## SNG01165 · Food", "",
             "The goal specifies a moderately priced restaurant in the east. X adds Thai food to those "
             "constraints. Rejecting Thai does not single out Italian among the six alternatives.", ""]
    for variant in v.domain_score.NEG_VARIANTS:
        lines += [f"- **{variant}** {unit['variants'][variant]}"]
    lines += [""] + [f"- **{h['key']}** {h['text']}" for h in unit["hypotheses"]]
    lines += ["", "## Diagnostic turns", ""]
    food = v.fixtures()[0]
    lines += ["- " + r["H"] for r in food[:2]] + [""] + ["- " + r["U"] for r in food[::2]]
    return lines


def prepared_only(root, run, manifest, data, groups, out, refs):
    if (out / "metrics_v.json").exists() and read_json(out / "metrics_v.json").get("status") in ("scored", "partial"):
        raise ValueError("Refusing to replace a scored report with a preparation report")
    cfg = manifest["config"]
    pop = analysis.observations(data, analysis.constant_rows([r for group in groups for r in group]))
    boot = analysis.Bootstrap([i["item_id"] for i in data["items"]], cfg["replicates"], cfg["seed"])
    metrics = {"run": run, "status": "prepared", "STOP 1": "passed", "STOP 2": "pending",
               "oracle": v.check_oracle(), "archive_replay": replay_archive(root, manifest, data, groups, pop, boot, refs),
               "constant": {k: row for k, row in analysis.summarize(pop, [pop], boot, refs).items()
                            if k in analysis.MAIN}, "predictions": {f"P-V{i}": None for i in range(1, 6)},
               "figures_pending": list(FIGURES)}
    coverage = []
    for name, spec in cfg["models"].items():
        for method in cfg["methods"] + spec["controls"]:
            for kind, total in manifest["counts"]["rows" if method in METHODS else "pilot"].items():
                coverage.append({"model": name, "method": method, "group_type": kind, "planned": total,
                                 "status": "pending"})
    write_csv(out / "coverage.csv", coverage)
    write_csv(out / "scorecard.csv", scores_csv("baseline", "constant", metrics["constant"]))
    write_json(out / "metrics_v.json", metrics)
    write_json(out / "manifest_v.json", manifest | {"run": run, "status": "prepared", "frozen": v.FROZEN})
    (out / "summary.md").write_text(prepared_summary(run, metrics), encoding="utf-8")
    examples = example_inputs(data) + ["", "Scores, contrasts and token traces await the pilot and full jobs."]
    (out / "examples.md").write_text("\n".join(examples) + "\n", encoding="utf-8")
    return {"status": "prepared", "STOP 2": "pending", "output": v.REPORT.as_posix()}


def _raw(row):
    if "S" in row:
        return fmt(row["S"], 5)
    return str(row.get("answer", "failed")).replace("|", "\\|") + (" (invalid)" if not row["valid"] else "")


def case_lines(unit, cells):
    uid = unit["unit_id"]
    lines = [f"### {uid.replace('|', ' · ')}", ""]
    variants = v.domain_score.NEG_VARIANTS
    if uid != v.CASE:
        for variant in variants:
            lines.append(f"- **{variant}** {unit['variants'][variant]}")
        lines += [""] + [f"- **{h['key']}** {h['text']}" for h in unit["hypotheses"]]
    lines += ["", "T entries show S. V and E show the generated first line. "
              "Gaps use −S or log p with the primary floor.", "",
              "| Method | Hypothesis | Clean | Affirm | Neg1 | Neg2 |", "|---|---|---:|---:|---:|---:|"]
    for method, rows in cells.items():
        saved = {(r["variant"], r["hyp_key"]): r for r in rows if r["group_id"] == uid}
        scores = {(uid, variant, h): row["score"] for (variant, h), row in saved.items()}
        for h in unit["hypotheses"]:
            answers = [_raw(saved[variant, h["key"]]) for variant in variants]
            lines.append(f"| {method} | {h['key']} | " + " | ".join(answers) + " |")
        gaps = analysis.dec_negation.unit_gaps([unit], lambda *k: scores.get(k))
        if gaps:
            gap = gaps[0]["gap"]
            for label, vals in (("g = X − mean(Y)", [gap[x] for x in variants]),
                                ("Δ from clean", [gap[x] - gap["clean"] for x in variants])):
                lines.append(f"| {method} | {label} | " + " | ".join(fmt(x, 5) for x in vals) + " |")
        else:
            lines.append(f"| {method} | Incomplete unit | — | — | — | — |")
    return lines + [""]


def scored_examples(data, all_cells, diagnostics, obs):
    lines = example_inputs(data)
    units = {r["unit_id"]: r for r in data["neg"]}
    for model, title in CHECKPOINTS.items():
        lines += ["", f"## {title}", "", "### Thai minus Italian", "",
                  "Equal priors give the posterior for Thai. T columns show surprisal S, with and without "
                  "the final newline on Base. V and E columns show the raw first line. D is the Thai score "
                  "minus the Italian score. Token contributions are in nats.", ""]
        smoke = diagnostics[model]
        for k in ("T_food", "T_period_food", "V_food", "E_food"):
            if k not in smoke:
                continue
            batch = smoke[k]
            lines += [f"#### {k}", "", "| Message | Thai | Italian | D | q(Thai) |", "|---|---:|---:|---:|---:|"]
            for i, pair in enumerate(batch["results"]["pairs"]):
                left, right = batch["rows"][2*i:2*i+2]
                lines += [f"| {left['U']} | {_raw(left)} | {_raw(right)} | {fmt(pair['D'], 5)} | "
                          f"{fmt(pair['posterior'], 5)} |"]
            lines += [""]
            if k.startswith("T"):
                lines += ["| Message | Goal | Token ID | Text | log p | Running S |", "|---|---|---:|---|---:|---:|"]
                for row in batch["rows"]:
                    for t in row["trace"]:
                        text = json.dumps(t["text"], ensure_ascii=False).replace("|", "\\|")
                        lines.append(f"| {row['U']} | {row['hyp_key']} | {t['id']} | {text} | "
                                     f"{fmt(t['logp'], 6)} | {fmt(t['cumulative_S'], 6)} |")
                lines += [""]
        lines += case_lines(units[v.CASE], all_cells[model])
        t, verbal = [obs[model][k]["events"].get("neg", {}) for k in ("T", "V")]
        for name, success in (("First T failure corrected by V", True), ("First T success lost by V", False)):
            found = sorted(k for k in t.keys() & verbal.keys()
                           if verbal[k]["success"] == success and t[k]["success"] != success)
            lines += [f"### {name}", ""]
            if found:
                item, uid, variant = found[0]
                lines += [f"{item}, {variant}.", ""]
                if uid != v.CASE:
                    lines += case_lines(units[uid], all_cells[model])
            else:
                lines += ["No such complete comparison.", ""]
    return "\n".join(lines)


def figures(out, metrics, observations):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    active = [m for m in METHODS if any(m in result["available"] for result in metrics.values())]

    def finish(fig, index, source, title, methods):
        stem = FIGURES[index-1]
        fig.suptitle(title, x=.075, ha="left", weight="bold", fontsize=15)
        fig.legend(handles=[Line2D([], [], marker="o", linestyle="none", color=COLORS[m], label=m)
                            for m in methods], loc="upper right", ncol=len(methods), frameon=False)
        for ax in fig.axes:
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(True, alpha=.16)
            ax.set_axisbelow(True)
        fig.tight_layout(rect=(.01, .01, .99, .93), pad=1.4)
        write_csv(out / (stem + ".csv"), source)
        fig.savefig(out / (stem + ".png"), dpi=180)
        fig.savefig(out / (stem + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)

    def plot_stat(ax, model, method, metric, label, pos, scale):
        s = metrics[model]["available"][method][metric]
        low, high = s["ci95"] or (None, None)
        source.append(dict(model=model, method=method, metric=metric, label=label,
                           n=s["n"], value=s["value"], low95=low, high95=high))
        if s["value"] is not None:
            if low is not None:
                ax.vlines(pos, scale*low, scale*high, colors=COLORS[method], linewidth=2)
            ax.plot(pos, scale*s["value"], "o", color=COLORS[method], ms=6)

    for index in (1, 4):
        source = []
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
        columns = (("Negation respected (%)", "Affirmation respected (%)") if index == 1 else
                   ("Top-1 credit (%)", "Mean log q(G)"))
        groups = SLOTS if index == 1 else ("named", "omitted")
        for i, (model, title) in enumerate(CHECKPOINTS.items()):
            for j, label in enumerate(columns):
                ax = axes[i, j]
                scale = 1 if index == 4 and j == 1 else 100
                for x, group in enumerate(groups):
                    name = (("neg", "aff")[j] + f"/{group}/success" if index == 1 else
                            f"post/orig/{group}/" + ("top1", "log_q")[j])
                    methods = list(metrics[model]["available"])
                    for n, method in enumerate(methods):
                        offset = .14 * (n - (len(methods) - 1)/2)
                        plot_stat(ax, model, method, name, group, x + offset, scale)
                ax.set_xticks(range(len(groups)), ("Food", "Area", "Price") if index == 1 else
                              ("All slots named", "Some omitted"))
                ax.set_xlim(-.5, len(groups)-.5)
                if scale == 100:
                    ax.set_ylim(-4, 104)
                ax.set_title(title + " · " + label, loc="left")
        finish(fig, index, source, "Evidence by slot" if index == 1 else "Posterior by slot coverage", active)

    source = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for i, (model, title) in enumerate(CHECKPOINTS.items()):
        for j, edit in enumerate(("typo1", "para1")):
            ax = axes[i, j]
            ax.set_title(title + (" · Typo" if j == 0 else " · Paraphrase"), loc="left")
            ax.set(xlabel="Median absolute change in D (nats)", ylabel="Contradiction wins (%)", ylim=(-5, 105))
            for method in [*metrics[model]["available"], "constant"]:
                stats = metrics[model]["constant"] if method == "constant" else metrics[model]["available"][method]
                x, y = stats[f"edit/{edit}/drift"], stats["contra/win"]
                source.append(dict(model=model, method=method, edit=edit, drift=x["value"], pairs=x["n"],
                                   wins=y["value"], items=y["n"]))
                if None not in (x["value"], y["value"]):
                    ax.scatter(x["value"], y["value"] * 100, color=COLORS[method], s=60)
    finish(fig, 2, source, "Stability and discrimination", active + ["constant"])

    source = []
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for i, (model, title) in enumerate(CHECKPOINTS.items()):
        token = observations[model]["T"]["ratios"]
        for j, family in enumerate(("named", "omitted", "contra")):
            ax = axes[i, j]
            limits = [-1, 1]
            for method in ("V", "E"):
                if method not in observations[model]:
                    continue
                scores = observations[model][method]["ratios"]
                keys = sorted(k for k in token.keys() & scores.keys() if token[k][0] == family)
                x, y = [token[k][1] for k in keys], [scores[k][1] for k in keys]
                source.extend(dict(model=model, method=method, family=family, item_id=k[0], other=k[1], T=a, D=b)
                              for k, a, b in zip(keys, x, y))
                ax.scatter(x, y, s=12, color=COLORS[method], alpha=.5, edgecolors="none")
                limits.extend(x + y)
            low, high = min(limits), max(limits)
            ax.plot([low, high], [low, high], "--", color=COLORS["T"], lw=1.2)
            ax.set(xlabel="T log ratio", ylabel="Verbalized log ratio", xlim=(low-1, high+1), ylim=(low-1, high+1))
            ax.set_title(title + " · " + ("Contradiction" if family == "contra" else family.title()), loc="left")
    finish(fig, 3, source, "Original goal versus alternative", [m for m in active if m != "T"])


def scored_summary(run, payload, *, brief=None):
    models = payload["models"]
    base, inst = models[v.BASE], models[v.INST]
    vt = base["paired"]["V-T"]
    neg = vt["neg/success"]
    main = ("Asking Qwen3-8B-Base for a probability improved negation respect"
            if base["screen"]["evidence_of_gain"]
            else "The paired interval does not establish improved negation on Qwen3-8B-Base")
    inspection = [k for k, row in payload["history"].items() if row["inspect"]]
    if inspection:
        main = "Historical discrepancies require review before interpreting negation"
    blocked = [CHECKPOINTS[m] for m in CHECKPOINTS if "E" in models[m]["blocked"]]
    exact = ("the exact-wording prompt failed the format check on " + " and ".join(blocked) if blocked
             else f"asking for exact wording changes it by {estimate(inst['paired']['E-T']['neg/success'], True)}")
    lines = ["# Part V · Can Qwen judge a message more robustly than it predicts its words?", "",
             f"{main} from {rate(neg['right'])} to {rate(neg['left'])} on {neg['n']} paired edits "
             f"(**{estimate(neg, True, counts=False)}**).",
             f"It respected {rate(vt['aff/success']['left'])} of paired affirmations and changed the "
             f"contradiction win rate by {estimate(vt['contra/win'], True, counts=False)}.",
             f"With equal prior probabilities, the change in top-1 credit was {estimate(vt['post/orig/top1'], True, counts=False)} "
             f"and the change in mean log posterior of the recorded goal was "
             f"{estimate(vt['post/orig/log_q'], True, counts=False)} nats.",
             f"On Instruct the negation change was {estimate(inst['paired']['V-T']['neg/success'], True, counts=False)}, "
             f"and {exact}.", ""]
    if all(m["screen"]["evidence_of_gain"] and m["screen"]["primary_floor_status"] == "does not meet margins"
           for m in models.values()):
        lines += ["**Recommendation.** Use the verbalized score to test how a model handles rejection. "
                  "Keep token likelihood as a separate baseline for Bayesian updates. Neither checkpoint "
                  "meets all the practical margins at the primary floor.", ""]
    lines += [(f"[Four-page brief]({brief}) · " if brief else "") +
              "[Worked examples](examples.md) · [Scorecard](scorecard.csv) · [Coverage](coverage.csv) · "
              "[All estimates](metrics_v.json) · [Run manifest](manifest_v.json) · "
              "[Decisions and timing](../week_jan04_partV_decisions.md)", "",
             "## What the scores measure", "",
             "On 235 MultiWOZ restaurant first turns, **T** sums the log probabilities of the reply tokens "
             "and ending. **V** asks how likely the message is. **E** asks for the probability of those exact "
             "words. V and E use the log of the reported number, with a floor of 1e-12. "
             "The goal contrast D subtracts the alternative’s score from the recorded goal’s score. "
             "A negation counts as respected if it reduces the mentioned value’s advantage over the mean "
             "of its alternatives. A tie counts as a failure.", "",
             "Only Base V minus T on pooled negation is primary. Single-method estimates use all complete "
             "observations. Effects use the same complete keys on both sides. Brackets show 95% percentile "
             "intervals from 2,000 paired bootstrap draws of whole items (seed 20270104). Parentheses show "
             "usable/eligible counts. Rate effects are percentage points (pp). Drift is the median absolute "
             "change in D across pairs. The corpus gap averages absolute errors equally over three slots, "
             "each named or omitted. Lower drift and smaller gaps are better. Top-1 divides credit equally "
             "across tied winners.", ""]
    lines += ["## Pilot checks", "",
              "| Checkpoint | T finite | V strict | E strict | Blocked full methods |",
              "|---|---:|---:|---:|---|"]
    for model, title in CHECKPOINTS.items():
        result = models[model]
        entries = [f"{s['valid']}/{s['attempted']} ({100*s['fraction']:.2f}%)"
                   for s in (result["pilot"][m] for m in METHODS)]
        lines.append("| " + " | ".join([title, *entries, ", ".join(result["blocked"]) or "None"]) + " |")
    lines += ["", "Each numerical method needed at least 98% strict parses. A dash marks an unavailable "
              "estimate. Only matching, approved pilot batches carry over to the full results, once.", ""]
    for m, title in CHECKPOINTS.items():
        stats = models[m]["pilot"]
        for method in models[m]["blocked"]:
            counts = ", ".join(f"{count} {reason}" for reason, count in stats[method]["errors"].items())
            lines.append(f"- {title} {method} failed the pilot ({counts or 'repeat or runtime check'}).")
    lines += [""]
    for model, title in CHECKPOINTS.items():
        result = models[model]
        lines += [f"## {title}", "",
                  "| Outcome | T | V | E | V − T | E − T | V − E |",
                  "|---|---|---|---|---|---|---|"]
        for i, name in enumerate(LABELS[:-1]):
            names = analysis.MAIN[i:i+1] if i < 6 else analysis.MAIN[6:]
            if i == 6:
                name = "Top-1 / mean log q(G)"
            cols = []
            for category, methods in (("available", METHODS), ("paired", ("V-T", "E-T", "V-E"))):
                for method in methods:
                    cols.append("<br>".join(estimate(result[category][method][k], category == "paired") for k in names)
                                if method in result[category] else "—")
            lines.append("| " + " | ".join([name] + cols) + " |")
        screen = result["screen"]
        co = result["coherence"]
        e = co.get("E")
        exact_sum = ("E did not pass the pilot. The exact-string mass and its scale relative to T are unknown."
                     if e is None else
                     f"Raw E sums to {fmt(e['mass'], 7)} for {e['usable']}/{e['distinct']} distinct messages. "
                     + ("This exceeds one beyond tolerance." if e["violation"] else "This is inconclusive.") +
                     f" The median E minus T log10 offset is {fmt(result['scale']['median_log10_E_minus_T'])} "
                     f"with {result['scale']['zeros']} zeros.")
        labels = dict(zip(analysis.MAIN, [name[0].lower() + name[1:] for name in LABELS]))
        failing = [labels[k] for k, passed in screen["checks"].items() if not passed]
        lines += ["", f"**Practical screen** — {screen['status']}. Minimum paired coverage "
                  f"{100*screen['minimum_coverage']:.1f}%. "
                  + ("The primary floor misses the margins for " + ", ".join(failing) + ". "
                     if failing else "The primary floor meets all margins. ")
                  + ("Intervals cross a margin for " + ", ".join(labels[k] for k in screen["uncertain_tradeoffs"])
                     + ". " if screen["uncertain_tradeoffs"] else "")
                  + ("The conclusion changes across numerical floors. " if screen["floor_sensitive"]
                     else "The conclusion at the primary floor holds at both alternative floors. ")
                  + (f"Requiring strictly positive answers leaves only "
                     f"{result['sensitivity']['positive']['paired']['V-T']['neg/success']['n']} complete "
                     "negation edits, below the 95% coverage requirement. "
                     if result["sensitivity"]["positive"]["paired"]["V-T"]["neg/success"]["coverage"] < .95
                     else "Excluding zeros changes the decision. " if screen["zero_exclusion_sensitive"] else "")
                  + ("The missing-outcome bounds cross a margin for " +
                     ", ".join(labels[k] for k in screen["missing_sensitive"]) + "." if screen["missing_sensitive"] else ""), "",
                  f"**Coherence** — {exact_sum} T log mass is {fmt(co['T']['log_mass'])} across "
                  f"{co['T']['usable']} distinct broad-goal turns. V sums to {fmt(co['V']['mass'])} "
                  f"on {co['V']['usable']} turns. This V sum is descriptive because meanings can overlap.", "",
                  f"All-zero vectors fail raw normalization. The floor analysis retains {result['zero_vectors']['V']} "
                  "for V. See metrics_v.json for the positive-only, "
                  "zero-excluded, alternative-floor and mismatch-excluded estimates.", "",
                  "| Ten-card scorer | Mass H1 | Mass H2 | Mean absolute log-ratio error | Mean absolute posterior error |",
                  "|---|---:|---:|---:|---:|"]
        for method in METHODS:
            test = result["diagnostics"][method + "_cards"]
            label = method + (" (pilot only)" if method in result["blocked"] else "")
            lines.append(f"| {label} | {fmt(test['raw_mass']['H1'], 8)} | {fmt(test['raw_mass']['H2'], 8)} | "
                         f"{fmt(test['log_ratio_mae'])} | {fmt(test['posterior_mae'])} |")
        lines += [""] + paired_details(result)
    lines += ["## Base predictions", ""]
    for (key, held), claim in zip(payload["predictions"].items(),
            ("Negation improves most on food or area", "Affirmation remains at least 98%",
             "Both edit drifts decrease", "Named-slot size kept falls", "Exact broad-goal mass exceeds one")):
        lines.append(f"- {key} · {claim} — " + {True: "holds", False: "does not hold", None: "unresolved"}[held])
    lines += ["", "## Controls on 24 items", "",
              "The reverse control reverses the order of the four numerical examples. The plain controls put "
              "Instruct in the Base wrapper. These are descriptive checks on the same fixed subset.", "",
              "| Comparison | Paired scores | Changed p | Median absolute log change | Median absolute p change | Original top sets agree | Negation decisions changed |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, control in payload["controls"].items():
        decision = control["decisions"]["neg"]
        table = decision["failure_success"]
        changes = control["p_changed"] if control["p_changed"] is not None else "—"
        lines.append(f"| {name} | {control['n']}/{control['attempted']} | {changes} | {fmt(control['median_abs_log_change'])} | "
                     f"{fmt(control['median_abs_p_change'])} | {rate(control['ranking']['orig']['same_top'])} | "
                     f"{table[0][1]+table[1][0]}/{decision['n']} |")
    wrapper = payload["controls"]["Instruct V_plain vs Instruct V"]["decisions"]["neg"]
    (neither, native), (plain, both) = wrapper["failure_success"]
    if wrapper["n"]:
        lines += ["", f"On the same {wrapper['n']} negations, Instruct V succeeded on {native + both} with its "
                  f"native chat format and {plain + both} with the plain Base format. This small control "
                  "combines the wrapper and demonstration context. The cross-checkpoint comparison "
                  "cannot isolate the effect of the model weights."]
    prior = base["constant"]
    lines += ["", "## Interpretation and discussion with Xuan", "",
              f"1. **How much does a rejection say?** On Base, V lowers the rejected value’s relative score on "
              f"{rate(neg['left'])} of paired edits and ranks it strictly last on "
              f"{rate(vt['neg/last']['left'])}. Rejecting Thai still leaves several cuisines possible. "
              "Keep the relative change and final rank separate when interpreting the effect.",
              "2. **Does lower drift preserve evidence?** A constant score of 0.5 gives zero drift and zero "
              "strict contradiction wins. On Base, V wins "
              f"{rate(vt['contra/win']['left'])} of contradiction pairs. The named-slot evidence ratio is "
              f"{fmt(vt['size/named/kept']['left']['value'], 2)} for V and "
              f"{fmt(vt['size/named/kept']['right']['value'], 2)} for T, against a target of 1. "
              "Measure stability, discrimination and scale separately.",
              "3. **What should a posterior reward?** Under equal priors, constant scores give "
              f"{rate(prior['post/orig/top1'])} top-1 credit and a mean log posterior of "
              f"{fmt(prior['post/orig/log_q']['value'])}. Ties can change which candidate appears first "
              "without changing all winners. Compare the top-1 split for the 106 turns naming every constraint "
              "and the 129 that omit at least one. The candidates overlap in meaning, and the recorded goal "
              "can include unspoken constraints.", "",
              "![Negation and affirmation rates by slot for Base and Instruct](fig1_negation.png)", "",
              "Figure 1 uses each method’s available cases. The paired tables above restrict both methods "
              "to common complete groups. Error bars show 95% item-bootstrap intervals.", "",
              "[Figure 2 · Stability and discrimination](fig2_robustness.png) · "
              "[Figure 3 · Agreement of log ratios](fig3_log_ratios.png) · "
              "[Figure 4 · Posterior by slot coverage](fig4_posterior.png). "
              "PDF and CSV files for each figure use the same filename stem.", "",
              "## Scope and practical margins", "",
              "The corpus terms proxy evidence for naming a slot. They cannot validate an individual string. "
              "Ratio agreement with T measures consistency. The arithmetic fixture tests known ratios on a small "
              "script. Neither validates a normalized human message model. The checkpoint comparison includes "
              "template differences. [Examples](examples.md) show the observed token contributions.", "",
              "The screen requires ≥95% coverage, a positive lower limit for negation, no increase in either drift, "
              "losses of at most 2 points for affirmation, contradiction and top-1, 0.10 nat for log q(G) and "
              "0.25 nat for the corpus gap. Secondary comparisons are exploratory.", "",
              "## Deviations and checks", "",
              (f"Historical checks requiring inspection of revision, ending, batches and keys — {', '.join(inspection)}. "
               if inspection else f"All {len(payload['history'])} Base T checks were within the A5 tolerances. ") +
              f"The approved full runs and controls recorded {payload['totals']['attempted']:,} rows, "
              f"including {payload['totals']['invalid']:,} explicit failures. "
              f"The pilot gate excluded {payload['totals']['blocked']:,} planned rows from full scoring. "
              "The manifest supplies runtime details, per-cell parse failures and timing. Coverage and "
              "exclusions are listed in coverage.csv. The primary floor is 1e-12. "
              "See [the decision record](../week_jan04_partV_decisions.md).", "", commands(run)]
    return "\n".join(line.rstrip() for line in lines) + "\n"


def run_report(root: Path, run: str, *, prepared=False):
    manifest, data, groups = v.prepare(root, run, check=True)
    folder = v.run_path(root, run)
    out = root / v.REPORT
    cfg = manifest["config"]
    refs = analysis.corpus(root, cfg["replicates"])
    if prepared:
        out.mkdir(parents=True, exist_ok=True)
        return prepared_only(root, run, manifest, data, groups, out, refs)
    pilot = v.check_stage(root, run, "pilot")
    if pilot["errors"] or not all(row["passed"]["T"] and row["passed"]["V"] for row in pilot["models"].values()):
        raise ValueError("STOP 2 missing or failed for T or V. Use --prepared-only for the CPU checks.")
    full = v.check_stage(root, run, "full")
    if not full["passed"]:
        raise ValueError(f"Full cells missing or invalid. Check {folder.name}/check_full.json")
    results, observations, all_cells, smoke, controls = {}, {}, {}, {}, {}
    coverage, scorecard = [], []
    for model in CHECKPOINTS:
        stage = folder / model / "full"
        checked = full["models"][model]
        cells = all_cells[model] = {m: read_jsonl(stage / f"{m}.jsonl") for m in METHODS if m in checked["cells"]}
        tests = smoke[model] = read_json(folder / model / "pilot/smoke.json")
        result, obs = analysis.analyze(data, cells, cfg, refs)
        result["diagnostics"] = {k: t["results"] for k, t in tests.items()}
        results[model], observations[model] = result, obs
        result["invalid_by_error"] = {m: checked["cells"][m]["errors"] for m in cells}
        result["blocked"] = checked["blocked"]
        result["pilot"] = {m: {key: c[key] for key in ("attempted", "valid", "errors", "fraction",
                                                     "all_zero_groups", "constant_groups")}
                           for m, c in pilot["models"][model]["cells"].items()}
        for method in checked["blocked"]:
            coverage.append({"model": model, "method": method, "unit": "score", "task": "blocked at pilot",
                             "attempted": 0, "parsed": 0, "eligible": sum(manifest["counts"]["rows"].values())})
        for subset, metrics in (("all", result), ("matched", result["without_mismatch"]), *result["sensitivity"].items()):
            for category in ("available", "paired"):
                for method, stats in metrics[category].items():
                    scorecard += scores_csv(model, method, stats, paired=category == "paired", subset=subset)
        scorecard += scores_csv(model, "constant", result["constant"])
        extras = {k: read_jsonl(stage / f"{k}.jsonl") for k in cfg["models"][model]["controls"]}
        coverage.extend(analysis.coverage(data, cells | extras, obs, model))
        for control, extra in extras.items():
            for other in ([model, v.BASE] if control.endswith("_plain") else [model]):
                name = f"{CHECKPOINTS[model]} {control} vs {CHECKPOINTS[other]} {control[0]}"
                controls[name] = analysis.control(data, extra, all_cells[other][control[0]], manifest["pilot"], cfg)
    base = results[v.BASE]
    status = "scored" if full["all_planned_cells"] else "partial"
    completed = [c for result in full["models"].values() for c in result["cells"].values()]
    totals = {"attempted": sum(c["attempted"] for c in completed),
              "invalid": sum(c["attempted"] - c["valid"] for c in completed),
              "blocked": sum(r["eligible"] for r in coverage if r["task"] == "blocked at pilot")}
    payload = {"run": run, "status": status, "models": results, "controls": controls, "oracle": v.check_oracle(),
               "totals": totals,
               "history": analysis.historic_metrics(base["available"]["T"], manifest["history"]["A5"]),
               "predictions": analysis.predictions(base["paired"]["V-T"], base["coherence"].get("E")),
               "config": cfg, "frozen": v.FROZEN, "units": "rates as fractions, rate effects in pp, logs in nats",
               "ordering": "Paired stats and table rows refer to the first method. Columns refer to the second."}
    out.mkdir(parents=True, exist_ok=True)
    figures(out, results, observations)
    write_json(out / "manifest_v.json", manifest | {"run": run, "status": status, "frozen": v.FROZEN,
                                                  "pilot_checks": pilot, "full_checks": full})
    write_csv(out / "scorecard.csv", scorecard)
    write_csv(out / "coverage.csv", coverage)
    (out / "metrics_v.json").write_text(json.dumps(payload, allow_nan=False, sort_keys=True,
                                                   separators=(",", ":")) + "\n", encoding="utf-8")
    brief = "part_v.pdf" if run == "partV-01" and (out / "part_v.pdf").is_file() else None
    (out / "summary.md").write_text(scored_summary(run, payload, brief=brief), encoding="utf-8")
    (out / "examples.md").write_text(scored_examples(data, all_cells, smoke, observations), encoding="utf-8")
    return {"output": v.REPORT.as_posix(), "predictions": payload["predictions"], "primary": base["paired"]["V-T"]["neg/success"]}
