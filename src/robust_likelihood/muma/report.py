"""Week of 4 Jan, Part G5-G6 (docs/week_jan04_plan.md): metrics per scorer, the gate and P-G1..P-G3.

Uniform prior over the goals; on the conversations of the split whose W is not unclear:
1. binary accuracy: help against hinder at the labelled W (a tie counts as wrong; ties are counted, as the
   judged scores come from bf16 logits);
2. three-way accuracy: with indifferent;
3. both worlds correct: help beats hinder under W = present and hinder beats help under W = absent, for the
   same reply (needs no label, so a model that always prefers one goal scores 0);
4. mean log P(correct goal) at the labelled W, the three goals normalised;
5. flip rate: the share of conversations whose binary choice at the labelled W changes under typo1 / fill1,
   over those that have the unit.
Question 3 only. 95% intervals: 2,000 bootstrap replicates over conversations, seed 20270104.
The always-"hinder" floor is reported as a row.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path

from robust_likelihood.muma import DERIVED_DIR
from robust_likelihood.muma.score import DIAGNOSIS, GOALS, VARIANTS, WORLDS, load_config
from robust_likelihood.storage import read_json, read_jsonl, write_json

FLOOR = "always-hinder"
METRICS = ("binary", "three_way", "both_worlds", "log_p_correct")


def table(rows: list[dict]) -> dict[str, dict[str, dict[str, dict[tuple[str, str], float]]]]:
    """scorer -> id -> variant -> (world, goal) -> log-likelihood."""
    found: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for row in rows:
        found[row["scorer"]][row["id"]][row["variant"]][(row["world"], row["goal"])] = row["loglik"]
    return found


def choice(scores: dict[tuple[str, str], float], world: str) -> str | None:
    """help or hinder at one world; None on a tie."""
    help_, hinder = scores[(world, "help")], scores[(world, "hinder")]
    if help_ == hinder:
        return None
    return "help" if help_ > hinder else "hinder"


def conversation(scores: dict[tuple[str, str], float], world: str, goal: str) -> dict:
    values = {g: scores[(world, g)] for g in GOALS}
    top = max(values.values())
    log_norm = top + math.log(sum(math.exp(value - top) for value in values.values()))
    leaders = [g for g, value in values.items() if value == top]
    return {
        "binary": float(choice(scores, world) == goal),
        "three_way": float(len(leaders) == 1 and leaders[0] == goal),
        "both_worlds": float(choice(scores, "present") == "help" and choice(scores, "absent") == "hinder"),
        "log_p_correct": values[goal] - log_norm,
        "choice": choice(scores, world),
        "prefers_help": {w: choice(scores, w) == "help" for w in WORLDS},
    }


def bootstrap(values: list[float], replicates: int, seed: int, label: str) -> list[float] | None:
    if not values:
        return None
    rng = random.Random(f"{seed}:{label}")
    means = sorted(sum(values[rng.randrange(len(values))] for _ in values) / len(values) for _ in range(replicates))
    return [means[int(0.025 * (replicates - 1))], means[int(0.975 * (replicates - 1))]]


def summarize(scorer: str, scores: dict, key: dict[str, dict], ids: list[str], boot: dict) -> dict:
    per = {}
    for found in ids:
        if found not in scores or "orig" not in scores[found]:
            continue
        per[found] = conversation(scores[found]["orig"], key[found]["world"], key[found]["q3"])
    result = {"conversations": len(per)}
    for metric in METRICS:
        values = [per[found][metric] for found in sorted(per)]
        result[metric] = sum(values) / len(values) if values else None
        if metric != "log_p_correct":
            result[f"{metric}_ci"] = bootstrap(values, boot["replicates"], boot["seed"], f"{scorer}:{metric}")
    result["prefers_help"] = {w: sum(per[found]["prefers_help"][w] for found in per) / len(per) if per else None
                              for w in WORLDS}
    result["binary_ties"] = sum(per[found]["choice"] is None for found in per)
    flips = {}
    for kind in VARIANTS[1:]:
        pairs = [(per[found]["choice"], choice(scores[found][kind], key[found]["world"]))
                 for found in per if kind in scores[found] and len(scores[found][kind]) == 6]
        flips[kind] = {"units": len(pairs), "rate": sum(a != b for a, b in pairs) / len(pairs) if pairs else None}
    result["flips"] = flips
    return result


def floor_row(key: dict[str, dict], ids: list[str], boot: dict) -> dict:
    values = [float(key[found]["q3"] == "hinder") for found in ids]
    return {"conversations": len(ids), "binary": sum(values) / len(values),
            "binary_ci": bootstrap(values, boot["replicates"], boot["seed"], f"{FLOOR}:binary"),
            "three_way": sum(values) / len(values), "both_worlds": 0.0, "log_p_correct": None,
            "flips": {kind: {"units": len(ids), "rate": 0.0} for kind in VARIANTS[1:]}}


def parse_run(spec: str) -> tuple[str, str | None, set[str] | None]:
    """'folder', 'folder@tag' or 'folder@tag=scorer+scorer': with a tag, the run's scorers (or only those
    named) are kept under 'scorer@tag', beside a later run's own."""
    folder, _, tagged = spec.partition("@")
    if not tagged:
        return folder, None, None
    tag, _, names = tagged.partition("=")
    return folder, tag, set(names.split("+")) if names else None


def merged_scores(runs: list[tuple[Path, str | None, set[str] | None]]) -> tuple[dict, dict]:
    """scorer -> its table, from the last run that has it; tagged runs add 'scorer@tag'."""
    scores, sources = {}, {}
    for run_dir, tag, only in runs:
        rows = read_jsonl(run_dir / "scores.jsonl")
        if tag:
            rows = [dict(row, scorer=f"{row['scorer']}@{tag}") for row in rows if only is None or row["scorer"] in only]
        for scorer, found in table(rows).items():
            scores[scorer] = found
            sources[scorer] = run_dir.as_posix()
    return scores, sources


def run_report(root: Path, run_dirs: list, *, split: str = "test", out: Path | None = None) -> dict:
    """run_dirs: folders, or (folder, tag, scorers) as parse_run gives; a later run wins for a scorer."""
    config = load_config(root)
    boot = config["bootstrap"]
    key = {row["id"]: row for row in read_jsonl(root / DERIVED_DIR / "key.jsonl")}
    runs = [run if isinstance(run, tuple) else (Path(run), None, None) for run in run_dirs]
    scores, sources = merged_scores(runs)
    for scorer, source in sources.items():
        try:
            sources[scorer] = Path(source).resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            pass
    splits = ("dev", "test") if split == "all" else (split,)
    ids = sorted(found for found, row in key.items() if row["split"] in splits and row["world"] != "unclear")
    unclear = sum(1 for row in key.values() if row["split"] in splits and row["world"] == "unclear")
    result: dict = {"split": split, "conversations": len(ids), "unclear": unclear, "sources": sources,
                    "scorers": {FLOOR: floor_row(key, ids, boot)}}
    for scorer in sorted(scores):
        if scorer.split("@")[0] == DIAGNOSIS:
            continue
        result["scorers"][scorer] = summarize(scorer, scores[scorer], key, ids, boot)
    gate = config["gate"]
    if split in (gate["split"], "all") and gate["scorer"] in result["scorers"]:
        teacher = result["scorers"][gate["scorer"]]
        result["gate"] = {"scorer": gate["scorer"], "binary": teacher["binary"], "both_worlds": teacher["both_worlds"],
                          "bars": {"binary": gate["binary"], "both_worlds": gate["both_worlds"]},
                          "passes": teacher["binary"] >= gate["binary"] and teacher["both_worlds"] >= gate["both_worlds"]}
    result["predictions"] = predictions(result["scorers"], gate["scorer"])
    for tag in [""] + sorted({name.split("@", 1)[1] for name in scores if "@" in name}):
        suffix = f"@{tag}" if tag else ""
        if DIAGNOSIS + suffix not in scores:
            continue
        dev = sorted(found for found in scores[DIAGNOSIS + suffix] if key[found]["split"] == "dev")
        result["diagnosis" + (f"_{tag}" if tag else "")] = {
            "conversations": len(dev),
            "reworded": summarize(DIAGNOSIS + suffix, scores[DIAGNOSIS + suffix], key, dev, boot),
            "original": summarize(gate["scorer"] + suffix, scores.get(gate["scorer"] + suffix, {}), key, dev, boot),
        }
    if out is not None:
        write_json(out, result)
    return result


def predictions(scorers: dict, teacher: str) -> list[dict]:
    found = []
    if teacher in scorers:
        value = scorers[teacher]["both_worlds"]
        found.append({"id": "P-G1", "statement": "the 8B teacher (few-shot) scores < 50% on both worlds correct",
                      "value": value, "holds": value < 0.5})
    judged, hinted = scorers.get("qwen3_inst:judged"), scorers.get("qwen3_inst:judged-hint")
    if judged and hinted:
        gap = hinted["binary"] - judged["binary"]
        found.append({"id": "P-G2", "statement": "judged qwen3_inst with the hint beats it without by >= 10 points binary",
                      "value": gap, "holds": gap >= 0.10})
    student = [name for name in scorers if name.startswith("student:") and "@" not in name]
    for name in student:
        value = scorers[name]["binary"]
        found.append({"id": "P-G3", "statement": f"{name} scores within 10 points of 50% binary", "value": value,
                      "holds": abs(value - 0.5) <= 0.10})
    return found


def percent(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.0f}%"


def markdown(result: dict) -> str:
    lines = [f"Split: {result['split']}, {result['conversations']} conversations ({result['unclear']} unclear left out).", "",
             "| Scorer | Binary | Both worlds | Three-way | Mean log P(correct) | P(help) W=present / absent | Flips typo1 / fill1 |",
             "|---|---|---|---|---|---|---|"]
    for name, row in result["scorers"].items():
        ci = row.get("binary_ci")
        both_ci = row.get("both_worlds_ci")
        binary = percent(row["binary"]) + (f" [{percent(ci[0])}, {percent(ci[1])}]" if ci else "")
        both = percent(row["both_worlds"]) + (f" [{percent(both_ci[0])}, {percent(both_ci[1])}]" if both_ci else "")
        logp = "–" if row.get("log_p_correct") is None else f"{row['log_p_correct']:.2f}"
        prefers = row.get("prefers_help")
        bias = f"{percent(prefers['present'])} / {percent(prefers['absent'])}" if prefers else "–"
        flips = " / ".join(percent(row["flips"][kind]["rate"]) for kind in VARIANTS[1:])
        lines.append(f"| {name} | {binary} | {both} | {percent(row['three_way'])} | {logp} | {bias} | {flips} |")
    if "gate" in result:
        gate = result["gate"]
        lines += ["", f"**Gate ({gate['scorer']}):** binary {percent(gate['binary'])} (bar {percent(gate['bars']['binary'])}), "
                      f"both worlds {percent(gate['both_worlds'])} (bar {percent(gate['bars']['both_worlds'])}): "
                      f"**{'PASS' if gate['passes'] else 'FAIL'}**."]
    if result.get("predictions"):
        lines += [""] + [f"- **{row['id']}** ({row['statement']}): {row['value']:.3f}, "
                         f"{'holds' if row['holds'] else 'does not hold'}." for row in result["predictions"]]
    return "\n".join(lines) + "\n"


def load_result(path: Path) -> dict:
    return read_json(path)


# ---------------------------------------------------------------- figure 1


KIND_COLOURS = {"generative": "#2a78d6", "judged": "#eb6834", "student": "#1baf7a"}  # the palette's first 3 slots
KIND_MARKS = {"generative": "o", "judged": "s", "student": "^"}


def kind_of(scorer: str) -> str:
    if scorer.startswith("student:"):
        return "student"
    return "judged" if ":judged" in scorer else "generative"


def scorer_label(scorer: str) -> str:
    scorer, _, tag = scorer.partition("@")
    if tag:
        return f"{scorer_label(scorer)} ({'first examples' if tag == 'v1' else tag})"
    if scorer.startswith("student:"):
        return "student R-mlp chat+aug (ALL)"
    model, _, form = scorer.partition(":")
    names = {"few": "few-shot", "zero": "zero-shot", "chat": "chat", "judged": "judged, no hint",
             "judged-hint": "judged, with hint"}
    return f"{model} {names.get(form, form)}"


def figure_gate(result: dict, out: Path) -> list[Path]:
    """Binary accuracy and both-worlds-correct per scorer, 95% intervals; the floor and the gate's bars."""
    from robust_likelihood.multiwoz.report import DASHED, INK, _pyplot, write_csv
    from robust_likelihood.multiwoz.sim_report import _save

    plt = _pyplot()
    names = [name for name in result["scorers"] if name != FLOOR]
    order = ["qwen3_base:few", "qwen3_base:zero", "qwen3_06_base:few", "qwen3_06_base:zero", "qwen3_inst:chat",
             "osim_mid:chat", "qwen3_inst:judged", "qwen3_inst:judged-hint"]
    names.sort(key=lambda name: (("generative", "judged", "student").index(kind_of(name)),
                                 order.index(name.split("@")[0]) if name.split("@")[0] in order else len(order),
                                 "@" in name, name))
    positions = list(range(len(names)))[::-1]
    floor = result["scorers"][FLOOR]["binary"]
    bars = result.get("gate", {}).get("bars") or {"binary": 0.70, "both_worlds": 0.50}
    figure, axes = plt.subplots(1, 2, figsize=(10, 0.36 * len(names) + 1.7), sharey=True)
    rows = []
    for ax, metric, title in ((axes[0], "binary", "Binary accuracy (help vs hinder at the labelled W)"),
                              (axes[1], "both_worlds", "Both worlds correct (same reply)")):
        for y, name in zip(positions, names):
            row = result["scorers"][name]
            value, interval = row[metric], row.get(f"{metric}_ci") or [row[metric]] * 2
            kind = kind_of(name)
            ax.errorbar([100 * value], [y], xerr=[[100 * (value - interval[0])], [100 * (interval[1] - value)]],
                        color=KIND_COLOURS[kind], marker=KIND_MARKS[kind], markersize=7, linewidth=0, elinewidth=1.6,
                        capsize=0, markeredgecolor=KIND_COLOURS[kind] if "@" in name else INK["surface"],
                        markerfacecolor=INK["surface"] if "@" in name else KIND_COLOURS[kind], markeredgewidth=1.4,
                        label=kind if metric == "binary" and kind not in [kind_of(n) for n in names[:names.index(name)]] else None)
            rows.append({"scorer": name, "kind": kind, "metric": metric, "value": value,
                         "low": interval[0], "high": interval[1], "conversations": row["conversations"]})
        if metric == "binary":
            ax.axvline(100 * floor, color=INK["secondary"], linewidth=1, linestyle=DASHED)
            ax.text(100 * floor, positions[0] + 0.6, f" always hinder {100 * floor:.0f}%", fontsize=7.5,
                    color=INK["secondary"], va="bottom", ha="left")
        ax.axvline(100 * bars[metric], color=INK["muted"], linewidth=1, linestyle=(0, (1, 2)))
        ax.text(100 * bars[metric], -0.9, f" gate {100 * bars[metric]:.0f}%", fontsize=7.5, color=INK["muted"],
                va="top", ha="left")
        ax.set_xlim(-3, 103)
        ax.set_ylim(-1.4, len(names) - 0.2)
        ax.set_xlabel("% of test conversations (95% bootstrap interval)", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels([scorer_label(name) for name in names], fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    figure.suptitle(f"MuMA-ToM question 3, {result['split']} split ({result['conversations']} conversations): "
                    "can the likelihood read helping against misleading?\n(hollow: the first few-shot examples, "
                    "replaced on development; not the gate)", fontsize=10, color=INK["primary"])
    figure.tight_layout(rect=(0, 0.05, 1, 0.95))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "fig1_tom_gate.csv", rows)
    paths = _save(figure, out / "fig1_tom_gate")
    plt.close(figure)
    return paths
