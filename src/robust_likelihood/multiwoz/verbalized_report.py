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


def estimate(cell, paired=False):
    value, ci = cell["value"], cell["ci95"]
    if value is None:
        return "—"
    scale = 100 if cell["rate"] and not paired else 1
    suffix = (" pp" if paired else "%") if cell["rate"] else ""
    digits = 1 if cell["rate"] else 2
    text = fmt(value * scale, digits) + suffix
    if ci:
        text += f" [{fmt(ci[0] * scale, digits)}, {fmt(ci[1] * scale, digits)}]"
    return text + f" ({cell['n']}/{cell['total']})"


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


def commands(run):
    cmd = "python -m robust_likelihood.multiwoz"
    return f"""## Reproduce

Use the project checkout with the dev, lm and figures extras and both pinned snapshots cached.
Keep the same run directory for every command. Raw batches and traces live under
`results/multiwoz/{run}/`. The Slurm jobs run sequentially. Review the measured pilot
budget and validity before starting the second block. A failed check leaves its files in place.

```bash
set -e
export PYTHONPATH="$PWD/src"
python -m pytest
{cmd} v-prepare --run {run}
{cmd} v-check --run {run}
flags=(--wait --ignore-pbs -p gpu --gres=gpu:h100-47:1 --export=ALL,VENV_DIR=/var/tmp/cuizq-rl,VENV_TAR=$HOME/envs/cuizq-rl.tar)
sbatch "${{flags[@]}}" --time=03:00:00 scripts/sim_job.sh multiwoz v-score --run {run} --model qwen3_base --stage pilot
sbatch "${{flags[@]}}" --time=03:00:00 scripts/sim_job.sh multiwoz v-score --run {run} --model qwen3_inst --stage pilot
{cmd} v-check --run {run} --stage pilot
```

Continue in the same Bash session after STOP 2 passes. The time limit in minutes comes from
each pilot's measured throughput, load time and 20% margin.

```bash
for model in qwen3_base qwen3_inst
do
  minutes=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["projection"]["wall_minutes"])' results/multiwoz/{run}/check_pilot.json "$model")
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
    if (out / "metrics_v.json").exists() and read_json(out / "metrics_v.json").get("status") == "scored":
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
        for name, success in (("First correction", True), ("First reversal", False)):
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
        fig.savefig(out / (stem + ".pdf"))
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
                    for offset, method in zip((-.14, 0, .14), METHODS):
                        plot_stat(ax, model, method, name, group, x + offset, scale)
                ax.set_xticks(range(len(groups)), ("Food", "Area", "Price") if index == 1 else
                              ("All slots named", "Some omitted"))
                ax.set_xlim(-.5, len(groups)-.5)
                if scale == 100:
                    ax.set_ylim(-4, 104)
                ax.set_title(title + " · " + label, loc="left")
        finish(fig, index, source, "Evidence by slot" if index == 1 else "Posterior by slot coverage", METHODS)

    source = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for i, (model, title) in enumerate(CHECKPOINTS.items()):
        for j, edit in enumerate(("typo1", "para1")):
            ax = axes[i, j]
            ax.set_title(title + (" · Typo" if j == 0 else " · Paraphrase"), loc="left")
            ax.set(xlabel="Median absolute change in D (nats)", ylabel="Contradiction wins (%)", ylim=(-5, 105))
            for method in COLORS:
                stats = metrics[model]["constant"] if method == "constant" else metrics[model]["available"][method]
                x, y = stats[f"edit/{edit}/drift"], stats["contra/win"]
                source.append(dict(model=model, method=method, edit=edit, drift=x["value"], pairs=x["n"],
                                   wins=y["value"], items=y["n"]))
                if None not in (x["value"], y["value"]):
                    ax.scatter(x["value"], y["value"] * 100, color=COLORS[method], s=60)
    finish(fig, 2, source, "Stability and discrimination", COLORS)

    source = []
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for i, (model, title) in enumerate(CHECKPOINTS.items()):
        token = observations[model]["T"]["ratios"]
        for j, family in enumerate(("named", "omitted", "contra")):
            ax = axes[i, j]
            limits = [-1, 1]
            for method in ("V", "E"):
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
    finish(fig, 3, source, "Original goal versus alternative", ("V", "E"))


def scored_summary(run, payload):
    models = payload["models"]
    base, inst = models[v.BASE], models[v.INST]
    vt = base["paired"]["V-T"]
    neg = vt["neg/success"]
    main = ("The paired interval supports improved negation" if base["screen"]["evidence_of_gain"]
            else "The paired interval does not establish improved negation")
    inspection = [k for k, row in payload["history"].items() if row["inspect"]]
    if inspection:
        main = "Historical discrepancies require review before interpreting negation"
    lines = ["# Part V · Token likelihood and verbalized probability", "",
             f"{main} on Base, with V minus T at {estimate(neg, True)}.",
             f"The evidence-retention screen on Base is **{base['screen']['status']}**.",
             f"Base V changes top-1 by {estimate(vt['post/orig/top1'], True)} and mean log q(G) by "
             f"{estimate(vt['post/orig/log_q'], True)} nats.",
             f"Instruct V changes negation by {estimate(inst['paired']['V-T']['neg/success'], True)}, "
             f"while asking for exact wording changes it relative to T by "
             f"{estimate(inst['paired']['E-T']['neg/success'], True)}.", "",
             "T scores the reply and its ending. V asks how likely the message is. E asks for the probability "
             "of the exact words. Single-method estimates use all complete observations. Effects use common "
             "complete keys. Brackets show 95% item-bootstrap intervals and parentheses show usable/eligible "
             "counts. Rate changes use percentage points. Drift counts are pairs. Only Base V minus T on "
             "pooled negation is primary.", ""]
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
                    cols.append("<br>".join(estimate(result[category][method][k], category == "paired") for k in names))
            lines.append("| " + " | ".join([name] + cols) + " |")
        screen = result["screen"]
        co = result["coherence"]
        e = co["E"]
        failing = [k for k, passed in screen["checks"].items() if not passed]
        lines += ["", f"**Practical screen** — {screen['status']}. Minimum paired coverage "
                  f"{100*screen['minimum_coverage']:.1f}%. Failed or unavailable criteria include "
                  f"{', '.join(failing) or 'none'}. Intervals cross a margin for "
                  f"{', '.join(screen['uncertain_tradeoffs']) or 'no outcomes'}. "
                  f"Floor sensitive = {screen['floor_sensitive']}. Missing-answer sensitivity affects "
                  f"{', '.join(screen['missing_sensitive']) or 'no bounded outcomes'}.", "",
                  f"**Coherence** — Raw E sums to {fmt(e['mass'], 7)} on {e['usable']}/{e['distinct']} distinct "
                  f"broad-goal strings. " + ("This exceeds one beyond tolerance." if e["violation"] else
                  "This check is inconclusive.") + f" T log mass is {fmt(co['T']['log_mass'])}. "
                  f"V sums to {fmt(co['V']['mass'])} descriptively. The median E minus T log10 offset "
                  f"is {fmt(result['scale']['median_log10_E_minus_T'])} with {result['scale']['zeros']} zeros.", "",
                  f"All-zero vectors fail raw normalization. The floor analysis retains {result['zero_vectors']['V']} "
                  f"for V and {result['zero_vectors']['E']} for E. See metrics_v.json for the positive-only, "
                  "zero-excluded, alternative-floor and mismatch-excluded estimates.", "",
                  "| Ten-card scorer | Mass H1 | Mass H2 | Mean absolute log-ratio error | Mean absolute posterior error |",
                  "|---|---:|---:|---:|---:|"]
        for method in METHODS:
            test = result["diagnostics"][method + "_cards"]
            lines.append(f"| {method} | {fmt(test['raw_mass']['H1'], 8)} | {fmt(test['raw_mass']['H2'], 8)} | "
                         f"{fmt(test['log_ratio_mae'])} | {fmt(test['posterior_mae'])} |")
        lines += [""]
    lines += ["## Base predictions", ""]
    for (key, held), claim in zip(payload["predictions"].items(),
            ("Negation improves most on food or area", "Affirmation remains at least 98%",
             "Both edit drifts decrease", "Named-slot size kept falls", "Exact broad-goal mass exceeds one")):
        lines.append(f"- {key} · {claim} — " + {True: "holds", False: "does not hold", None: "unresolved"}[held])
    lines += ["", "## Controls on 24 items", "",
              "| Comparison | Paired scores | Median absolute log change | Median absolute p change | Original top sets agree | Negation decisions changed |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, control in payload["controls"].items():
        decision = control["decisions"]["neg"]
        table = decision["failure_success"]
        lines.append(f"| {name} | {control['n']} | {fmt(control['median_abs_log_change'])} | "
                     f"{fmt(control['median_abs_p_change'])} | {fmt(control['ranking']['orig']['same_top']['value'])} | "
                     f"{table[0][1]+table[1][0]}/{decision['n']} |")
    lines += ["", "## Interpretation and discussion with Xuan", "",
              "1. Check whether negation moves X below the alternatives or only reduces a positive preference. "
              "Compare the slot-level reversal rates with [Figure 1](fig1_negation.png).",
              "2. Check [Figure 2](fig2_robustness.png) for lost discrimination. A constant score has zero drift "
              "and no strict contradiction wins. [Figure 3](fig3_log_ratios.png) separates named and omitted evidence.",
              "3. Compare [Figure 4](fig4_posterior.png) for turns with and without omitted constraints. "
              "The candidate goals overlap and G can include unspoken constraints. Posterior performance applies "
              "only to this candidate task.", "",
              "The corpus terms proxy evidence for naming a slot. They cannot validate an individual string. "
              "Ratio agreement with T measures consistency. The arithmetic fixture tests known ratios on a small "
              "script. Neither validates a normalized human message model. The checkpoint comparison includes "
              "template differences. [Examples](examples.md) show the observed token contributions.", "",
              "The screen requires ≥95% coverage, a positive lower limit for negation, no increase in either drift, "
              "losses of at most 2 points for affirmation, contradiction and top-1, 0.10 nat for log q(G) and "
              "0.25 nat for the corpus gap. Secondary comparisons are exploratory.", "",
              "## Deviations and checks", "",
              "Historical checks requiring inspection of the revision, ending, batches and item keys — "
              + (", ".join(inspection) if inspection else "none") + ". "
              "The manifest supplies runtime details, per-cell parse failures and timing. Coverage and "
              "exclusions are listed in coverage.csv. The primary floor is 1e-12. "
              "See [the decision record](../week_jan04_partV_decisions.md).", "", commands(run)]
    return "\n".join(lines) + "\n"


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
    if not pilot["passed"]:
        raise ValueError("STOP 2 pending or failed. Use --prepared-only for the CPU checks.")
    full = v.check_stage(root, run, "full")
    if not full["passed"]:
        raise ValueError(f"Full cells missing or invalid. Check {folder.name}/check_full.json")
    results, observations, all_cells, smoke, controls = {}, {}, {}, {}, {}
    coverage, scorecard = [], []
    for model in CHECKPOINTS:
        stage = folder / model / "full"
        cells = all_cells[model] = {m: read_jsonl(stage / f"{m}.jsonl") for m in METHODS}
        tests = smoke[model] = read_json(folder / model / "pilot/smoke.json")
        result, obs = analysis.analyze(data, cells, cfg, refs)
        result["diagnostics"] = {k: t["results"] for k, t in tests.items()}
        results[model], observations[model] = result, obs
        result["invalid_by_error"] = {m: full["models"][model]["cells"][m]["errors"] for m in METHODS}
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
    payload = {"run": run, "status": "scored", "models": results, "controls": controls, "oracle": v.check_oracle(),
               "history": analysis.historic_metrics(base["available"]["T"], manifest["history"]["A5"]),
               "predictions": analysis.predictions(base["paired"]["V-T"], base["coherence"]["E"]),
               "config": cfg, "frozen": v.FROZEN, "units": "rates as fractions, rate effects in pp, logs in nats",
               "ordering": "Paired stats and table rows refer to the first method. Columns refer to the second."}
    out.mkdir(parents=True, exist_ok=True)
    figures(out, results, observations)
    write_json(out / "manifest_v.json", manifest | {"run": run, "status": "scored", "frozen": v.FROZEN,
                                                  "pilot_checks": pilot, "full_checks": full})
    write_csv(out / "scorecard.csv", scorecard)
    write_csv(out / "coverage.csv", coverage)
    (out / "metrics_v.json").write_text(json.dumps(payload, allow_nan=False, sort_keys=True,
                                                   separators=(",", ":")) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(scored_summary(run, payload), encoding="utf-8")
    (out / "examples.md").write_text(scored_examples(data, all_cells, smoke, observations), encoding="utf-8")
    return {"output": v.REPORT.as_posix(), "predictions": payload["predictions"], "primary": base["paired"]["V-T"]["neg/success"]}
