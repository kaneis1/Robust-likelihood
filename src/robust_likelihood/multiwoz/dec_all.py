"""Week of 15 Dec, Part F (docs/week_dec15_plan_addendum_all.md): the "all" hypothesis as the reference.

F1 [Frozen]: the all text is one hypothesis that names every goal, in format F's hypothesis slot. Its foods
are B2's food pool, food_pool(load_goals(raw)), alphabetical, joined by hypotheses.join_names (", " and ", or "
before the last). `ref-all-build` writes it to data/multiwoz/derived/ref_all.json, because the raw corpus is
not on the cluster; `sim-score --refs all` reads it from there.

F2: does the text behave like "every goal"? The exact version is the average likelihood over the goals,
S_avg(u) = -log mean_h exp(-S(u | h)), compared with S(u | ref) for ref = all, broad and chat over the 235 human
turns (h over the item's posterior classes) and over the samples that have cross pairs (h over the sample's own
text and its cross-scored texts).
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

from robust_likelihood.storage import read_json, read_jsonl, write_json

ALL_FILE = "ref_all.json"
TEMPLATE = ("The user wants to find a restaurant. The restaurant could serve any of these foods: {foods}. It could be "
            "in the centre, north, south, east or west of town, and it could be cheap, moderately priced or expensive.")
F2_REFS = ("all", "broad", "chat")


def all_text(foods: list[str]) -> str:
    """F1's text with the foods in alphabetical order."""
    from robust_likelihood.multiwoz.hypotheses import join_names

    if not foods:
        raise ValueError("the all text needs at least one food")
    return TEMPLATE.format(foods=join_names(sorted(foods)))


def run_ref_all_build(root: Path, *, raw: Path, derived: Path | None = None) -> dict:
    from robust_likelihood.multiwoz import DERIVED_DIR
    from robust_likelihood.multiwoz.corpus import load_goals
    from robust_likelihood.multiwoz.hypotheses import food_pool

    derived = derived or root / DERIVED_DIR
    foods = food_pool(load_goals(raw))
    found = {"text": all_text(foods), "foods": foods, "pool_size": len(foods), "characters": len(all_text(foods)),
             "rule": "food_pool(load_goals(raw)), alphabetical, hypotheses.join_names"}
    write_json(derived / ALL_FILE, found)
    return {key: found[key] for key in ("pool_size", "characters")} | {"file": (derived / ALL_FILE).as_posix()}


def load_all_text(derived: Path) -> str:
    path = derived / ALL_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python -m robust_likelihood.multiwoz ref-all-build`")
    return read_json(path)["text"]


def select_references(configured: dict[str, str], names: list[str], derived: Path) -> dict[str, str]:
    """name -> text for each named reference: the config's texts, and all from ref_all.json."""
    found = {}
    for name in names:
        if name == "all":
            found[name] = load_all_text(derived)
        elif name in configured:
            found[name] = configured[name]
        else:
            raise ValueError(f"unknown reference {name}; known: {sorted(configured) + ['all']}")
    return found


# ---------------------------------------------------------------- F2


def s_avg(values: list[float]) -> float:
    """-log mean exp(-S): the surprisal of the average likelihood."""
    low = min(values)
    return low - math.log(sum(math.exp(low - value) for value in values) / len(values))


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    found = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for position in range(start, end + 1):
            found[order[position]] = (start + end) / 2 + 1
        start = end + 1
    return found


def agreement(pairs: list[tuple[float, float]]) -> dict:
    """Pearson, Spearman and the mean difference of (S(x | ref), S_avg(x)) pairs."""
    if len(pairs) < 3:
        return {"n": len(pairs), "pearson": None, "spearman": None, "mean_diff": None}
    first, second = [a for a, _ in pairs], [b for _, b in pairs]
    return {"n": len(pairs), "pearson": statistics.correlation(first, second),
            "spearman": statistics.correlation(ranks(first), ranks(second)),
            "mean_diff": statistics.fmean(a - b for a, b in pairs)}


def human_rows(phase2: Path, refscores: dict[str, Path], probe: list[dict], metas: dict) -> list[dict]:
    """One row per clean item: S_avg over its posterior classes and S(u | ref) for each F2 reference."""
    from robust_likelihood.multiwoz.claim1 import posterior_classes

    scores = {(row["item_id"], row["hyp_key"]): row["S"] for row in read_jsonl(phase2 / "lm_scores.jsonl")
              if row["set"] == "clean"}
    refs = {name: {row["item_id"]: row["S"] for row in read_jsonl(path / "refscore.jsonl")
                   if row["ref"] == name and row["source"] == "human"} for name, path in refscores.items()}
    found = []
    for item in sorted({row["item_id"] for row in probe}):
        classes = posterior_classes(metas[item])
        values = [scores.get((item, key)) for key in classes]
        if len(classes) < 2 or None in values:
            continue
        row = {"item_id": item, "classes": len(classes), "S_avg": s_avg(values), "broad": scores.get((item, "broad|impl"))}
        for name, table in refs.items():
            row[name] = table.get(item)
        found.append(row)
    return found


def sample_rows(phase2: Path, xscore: Path, refscores: dict[str, Path], texts: set[str]) -> list[dict]:
    """One row per usable sample of a clean text with cross pairs: S_avg over its own and its cross texts."""
    cross: dict[tuple[str, int], list[float]] = {}
    for row in read_jsonl(xscore / "xscore.jsonl"):
        if row["S"] is not None:
            cross.setdefault((row["text_from"], row["sample"]), []).append(row["S"])
    refs = {name: {(row["text"], row["sample"]): row["S"] for row in read_jsonl(path / "refscore.jsonl")
                   if row["ref"] == name and row["source"] == "sample"} for name, path in refscores.items()}
    found = []
    for row in read_jsonl(phase2 / "lm_samples.jsonl"):
        key = (row["text"], row["sample"])
        if row["text"] not in texts or row.get("S") is None or key not in cross:
            continue
        values = [row["S"]] + cross[key]
        found.append({"text": row["text"], "sample": row["sample"], "texts": len(values), "S_avg": s_avg(values),
                      "broad": row.get("S_broad"), **{name: table.get(key) for name, table in refs.items()}})
    return found


def f2_block(rows: list[dict], refs: tuple[str, ...] = F2_REFS) -> dict:
    return {ref: agreement([(row[ref], row["S_avg"]) for row in rows if row.get(ref) is not None]) for ref in refs}


# ---------------------------------------------------------------- the Part F report

REPORT_REFS = ("broad", "all", "chat")
FLIPS = ("para1", "typo1", "typo2", "fill2", "hypothesis rewording")
F5_METRICS = tuple(f"flip:{kind}" for kind in FLIPS) + ("negation_respected",)
VAR_RATIO_BAR = 0.091  # broad's 0.0907 (P-B2), as the addendum states it
TYPO_MARGIN = 0.02
SIZE_BAR, CONTRA_BAR = 1.2, 5.5


def _get(block, *path):
    for key in path:
        if not isinstance(block, dict):
            return None
        block = block.get(key)
    return block


def _mean(value):
    return value.get("mean") if isinstance(value, dict) else value


def teacher_rows(f3: dict, binning: dict | None, a1: dict | None) -> dict:
    """ref -> the teacher's binned results (F3) for the Part F table."""
    refs = _get(f3, "references", "references") or {}
    negation = f3.get("negation", {})
    found = {}
    for ref in REPORT_REFS:
        block = refs.get(ref)
        if not block:
            continue
        fixed = _get(block, "widths", "1.0", "fixed") or {}
        row = {"H": _get(block, "stats", "H"), "sigma": _get(block, "stats", "sigma"),
               "clip": _get(block, "stats", "clip"), "var_ratio": _get(block, "stats", "var_ratio"),
               "size_kept_w1": _get(block, "size", "w1", "size_kept", "named"),
               "contra_log_bf_w1": _get(block, "size", "w1", "contra_log_bf"),
               "mean_log_p_goal_w1": _mean(_get(fixed, "accuracy", "mean_log_p_goal")),
               "tie_share_w1": _mean(_get(fixed, "accuracy", "tie_share")),
               "occupancy_w1": block.get("occupancy_w1"),
               "negation_respected_w1": _get(negation, f"teacher {ref} w1", "negation_respected", "mean"),
               "negation_respected_continuous": _get(negation, f"teacher {ref} continuous", "negation_respected", "mean")}
        for kind in ("para1", "typo1", "typo2", "fill1", "fill2"):
            agreement_ = _mean(_get(fixed, "kinds", kind, "bin_agreement"))
            row[f"bin_change:{kind}"] = None if agreement_ is None else 1 - agreement_
        for kind in ("para1", "typo1", "typo2", "fill2", "hrewording"):
            row[f"flip_w1:{kind}"] = _mean(_get(fixed, "kinds", kind, "flip"))
        sweep_ = {"all": binning, "broad": a1}.get(ref)
        if sweep_:
            sfixed = _get(sweep_, "widths", "1.0", "fixed") or {}
            row["sweep"] = {"tie_share_w1": _mean(_get(sfixed, "accuracy", "tie_share")),
                            "decomposition_w1": {kind: _get(sfixed, "kinds", kind, "decomposition")
                                                 for kind in ("para1", "typo1", "hrewording")},
                            "flip_by_width": {width: _mean(_get(block_, "fixed", "kinds", "para1", "flip"))
                                              for width, block_ in sweep_.get("widths", {}).items()}}
        found[ref] = row
    return found


def student_cells(students: dict) -> dict:
    from robust_likelihood.multiwoz.dec_grid import cells

    grid = cells({"students": students})
    return {cell: grid[cell] for cell in (f"{ref}|{aug}" for aug in ("off", "on") for ref in REPORT_REFS) if cell in grid}


def part_f_predictions(f3: dict, teacher: dict, f2: dict, grid: dict) -> list[dict]:
    from robust_likelihood.multiwoz.dec_grid import compare

    found = []
    gap = _get(f3, "references", "continuous_posteriors_vs_broad", "all", "max_abs_delta_log_p")
    found.append({"id": "P-F1", "statement": "under all, the teacher's continuous posteriors equal broad's: max |Delta log P| "
                  "< 1e-6 per item (code check)", "value": gap, "pass": gap is not None and gap < 1e-6})
    ratio = {ref: _get(teacher, ref, "var_ratio") for ref in ("all", "broad")}
    found.append({"id": "P-F2", "statement": f"all cancels at least as much utterance-only variance as broad: "
                  f"Var(s)/Var(S) <= {VAR_RATIO_BAR}", "value": ratio,
                  "pass": ratio["all"] is not None and ratio["all"] <= VAR_RATIO_BAR})
    rho = {ref: _get(f2, "human", ref, "spearman") for ref in ("all", "broad", "chat")}
    found.append({"id": "P-F3", "statement": "S(u | all) tracks S_avg(u) better than broad: higher Spearman over the 235 "
                  "turns, and at least 0.9", "value": rho,
                  "pass": None not in (rho["all"], rho["broad"]) and rho["all"] > rho["broad"] and rho["all"] >= 0.9})
    change = {ref: _get(teacher, ref, "bin_change:typo1") for ref in ("all", "broad")}
    found.append({"id": "P-F4", "statement": "one typo moves a pair to another bin (w = 1) at most 2 points more often "
                  "under all than under broad", "value": change,
                  "pass": None not in change.values() and change["all"] <= change["broad"] + TYPO_MARGIN})
    compared, levels, complete = {}, {}, True
    for aug in ("off", "on"):
        mine, theirs = f"all|{aug}", f"broad|{aug}"
        if mine not in grid or theirs not in grid:
            complete = False
            continue
        compared[aug] = {metric: compare(grid, mine, theirs, metric) for metric in F5_METRICS}
        levels[aug] = {"size_kept_named": grid[mine]["mean"].get("size_kept_named"),
                       "contra_log_bf": grid[mine]["mean"].get("contra_log_bf")}
    passed = complete and all(block["difference"] is not None and not block["counts"]
                              for found_ in compared.values() for block in found_.values()) \
        and all(level["size_kept_named"] is not None and level["size_kept_named"] >= SIZE_BAR
                and level["contra_log_bf"] is not None and level["contra_log_bf"] >= CONTRA_BAR for level in levels.values())
    found.append({"id": "P-F5", "statement": "the all students match the broad students within the noise floor, cell by "
                  "cell (five flip rates, negation respected), with size kept >= 1.2 and contradiction log BF >= 5.5",
                  "value": {"differences": compared, "levels": levels, "complete": complete}, "pass": passed})
    return found


def decision(predictions_: list[dict]) -> dict:
    needed = ("P-F1", "P-F2", "P-F4", "P-F5")
    verdicts = {row["id"]: row["pass"] for row in predictions_}
    replaces = all(verdicts.get(name) for name in needed)
    return {"rule": "all replaces broad as the restaurant reference if P-F1, P-F2, P-F4 and P-F5 pass",
            "verdicts": {name: verdicts.get(name) for name in needed},
            "all_replaces_broad": replaces,
            "statement": "all replaces broad as the restaurant reference from now on" if replaces else "broad stays"}


def part_f_markdown(found: dict) -> str:
    from robust_likelihood.multiwoz.sim_report import num, pct, table

    text = found["text"]
    lines = ["# Week of 15 Dec, Part F: the \"all\" hypothesis in place of broad", "",
             "Plan: `docs/week_dec15_plan_addendum_all.md`; interpretations and deviations: `docs/week_dec15_decisions.md` "
             "(\"Part F interpretations\"). Restaurant only; qwen3_base, format F.", "",
             f"**The all text** names {text['pool_size']} foods in {text['characters']:,} characters"
             + (f", {text['tokens']} Qwen3 tokens" if text.get("tokens") else "")
             + (f" (broad: {text['broad_tokens']})" if text.get("broad_tokens") else "") + ".", ""]
    teacher, f2, cells_ = found["teacher"], found["f2"], found["students"]
    refs = [ref for ref in REPORT_REFS if ref in teacher]
    rows = []

    def add(name, key, show):
        rows.append([name] + [show(_get(teacher, ref, key)) for ref in refs])

    add("H (nats)", "H", num)
    add("sigma (nats)", "sigma", num)
    add("Var(s) / Var(S)", "var_ratio", lambda value: num(value, 3))
    for kind in ("typo1", "typo2", "fill2", "para1"):
        add(f"bin change, {kind} (w = 1)", f"bin_change:{kind}", pct)
    for kind in ("para1", "typo1", "hrewording"):
        add(f"flip, {kind} (w = 1)", f"flip_w1:{kind}", pct)
    add("tie share (w = 1)", "tie_share_w1", pct)
    add("size kept, named (w = 1)", "size_kept_w1", num)
    add("contradiction log BF (w = 1)", "contra_log_bf_w1", num)
    add("mean log P(G) (w = 1)", "mean_log_p_goal_w1", num)
    add("negation respected (w = 1)", "negation_respected_w1", pct)
    add("negation respected (continuous)", "negation_respected_continuous", pct)
    for source, label in (("human", "235 turns"), ("samples", "samples with cross pairs")):
        rows.append([f"F2 Spearman with S_avg, {label}"] + [num(_get(f2, source, ref, "spearman"), 3) for ref in refs])
        rows.append([f"F2 Pearson with S_avg, {label}"] + [num(_get(f2, source, ref, "pearson"), 3) for ref in refs])
        rows.append([f"F2 mean S(x | ref) - S_avg, {label}"] + [num(_get(f2, source, ref, "mean_diff")) for ref in refs])
    for aug in ("off", "on"):
        for metric, name, show in (("flip:para1", "para1", pct), ("flip:typo1", "typo1", pct), ("flip:typo2", "typo2", pct),
                                   ("flip:fill2", "fill2", pct), ("flip:hypothesis rewording", "hyp. rewording", pct),
                                   ("negation_respected", "negation respected", pct),
                                   ("size_kept_named", "size kept", num), ("contra_log_bf", "contra log BF", num),
                                   ("spearman", "Spearman with own teacher", lambda value: num(value, 3))):
            line = [f"student, aug {aug}: {name}"]
            for ref in refs:
                cell = cells_.get(f"{ref}|{aug}")
                mean = None if cell is None else cell["mean"].get(metric)
                spread = None if cell is None else cell["spread"].get(metric)
                line.append(show(mean) + ("" if spread is None else f" ±{show(spread).rstrip('%')}"))
            rows.append(line)
    lines += ["**Broad, all and chat.** Teacher rows: qwen3_base·F, 6 bins of width 1 (cent1B's edges) unless marked. "
              "Bin change: share of human pairs whose bin changes; flip: share of items whose top goal changes. Student "
              "rows: R-mlp, seed mean ± seed spread over 20261124 and 20261216.", "",
              table(["", *refs], rows), ""]
    sweep_rows = []
    for ref in refs:
        sweep_ = _get(teacher, ref, "sweep")
        if not sweep_:
            continue
        line = [ref, pct(sweep_["tie_share_w1"])]
        for kind in ("para1", "typo1", "hrewording"):
            block = sweep_["decomposition_w1"].get(kind) or {}
            line.append(", ".join(f"{name} {pct(block.get(name))}" for name in ("tie", "edge", "both")))
        sweep_rows.append(line)
    if sweep_rows:
        lines += ["**Ties and the flip decomposition at w = 1** (share of flip mass).", "",
                  table(["Reference", "tie share", "para1", "typo1", "hyp. rewording"], sweep_rows), ""]
    audit = found.get("outliers")
    if audit:
        lines += [f"**Outliers** (A2's audit, R-mlp, aug off, seed 20261124): {pct(audit.get('all'))} of the all student's "
                  f"top 50 have the teacher's T above all's clip, against {pct(audit.get('all_pairs'))} of the 2,355 human pairs; "
                  f"for broad {pct(audit.get('broad'))}, against {pct(audit.get('broad_pairs'))}.", ""]
    rows = [[row["id"], row["statement"], "pass" if row["pass"] else "fail"] for row in found["predictions"]]
    lines += ["## Prediction scorecard", "", table(["ID", "Prediction", "Result"], rows), "",
              f"**Decision.** {found['decision']['statement'].capitalize()} "
              f"({found['decision']['rule']}).", ""]
    if found.get("deviations"):
        lines += ["## Deviations", ""] + [f"- {item}" for item in found["deviations"]] + [""]
    return "\n".join(lines)


DEVIATIONS = (
    "Student-eval of the four all runs writes metrics_f4.json, not metrics_f.json: Part F's own report writes metrics_f.json.",
    "dec-refs with all writes metrics_f3.json and dec-binning --ref all metrics_f3_binning.json, so Part B's metrics_b.json "
    "and Part A's metrics_a1.json stay as they were.",
    "F1 scores only all, so a refscore group's batch holds 2 sequences (B1's held 4) and a negation unit's batch holds its "
    "hypotheses and all; each all comparison stays inside F1's own batches.",
    "The outlier audit's teacher-idiosyncratic check is left out for the all student: the other models' T is broad-centered.",
)


def run_part_f(root: Path, *, runs: list[Path], out: Path, derived: Path | None = None) -> dict:
    """metrics_f.json, manifest_f.json and part_f.md from F1's run, metrics_f3, metrics_f3_binning, metrics_c3 +
    metrics_f4 (the student cells), metrics_f4_outliers and metrics_a2."""
    import time
    from datetime import datetime, timezone

    from robust_likelihood.multiwoz import DERIVED_DIR
    from robust_likelihood.multiwoz.claim1 import item_meta
    from robust_likelihood.multiwoz.dec_refs import dec_ref_runs
    from robust_likelihood.multiwoz.jev_run import git_state
    from robust_likelihood.multiwoz.sim_analyze import discover
    from robust_likelihood.multiwoz.typv0 import Inputs
    from robust_likelihood.multiwoz.wk_analyze import discover_week

    clock = time.monotonic()
    derived = derived or root / DERIVED_DIR
    load = lambda name: read_json(out / name) if (out / name).exists() else None
    f3 = load("metrics_f3.json")
    if f3 is None:
        raise FileNotFoundError(f"{out / 'metrics_f3.json'} is missing: run dec-refs --refs none,broad,chat,help,all --name metrics_f3")
    phase2 = discover(runs)["qwen3_base|F"]
    xscore = discover_week(runs)["qwen3_base|F"]["xscore"]
    refscores = {ref: path for ref, path in dec_ref_runs(runs).get("qwen3_base|F", {}).get("refscore", {}).items()
                 if ref in ("all", "chat")}
    inputs = Inputs(root, phase2, [phase2], derived, model_key="qwen3_base")
    metas = item_meta(inputs.items, inputs.probe)
    humans = human_rows(phase2, refscores, inputs.probe, metas)
    samples = sample_rows(phase2, xscore, refscores, set(inputs.pool))
    f2 = {"human": f2_block(humans), "samples": f2_block(samples),
          "counts": {"turns": len(humans), "samples": len(samples),
                     "texts_per_sample": statistics.fmean(row["texts"] for row in samples) if samples else None}}
    teacher = teacher_rows(f3, load("metrics_f3_binning.json"), load("metrics_a1.json"))
    students = {}
    for name in ("metrics_c3.json", "metrics_f4.json"):
        students.update((load(name) or {}).get("students", {}))
    grid = student_cells(students)
    found_text = read_json(derived / ALL_FILE)
    f1_manifest = read_json(refscores["all"] / "manifest.json") if "all" in refscores else {}
    tokens = f1_manifest.get("reference_tokens", {})
    a2, f4_out = load("metrics_a2.json"), load("metrics_f4_outliers.json")
    share = lambda block, key="share_top": _get(block, "students", "R-mlp", "enrichment", "above_clip", key)
    found = {"text": {"pool_size": found_text["pool_size"], "characters": found_text["characters"],
                      "tokens": tokens.get("all"), "broad_tokens": tokens.get("broad")},
             "f1": {"run": refscores["all"].as_posix() if "all" in refscores else None,
                    "planned": f1_manifest.get("planned"), "checks": f1_manifest.get("checks")},
             "f2": f2, "teacher": teacher, "students": grid,
             "outliers": {"all": share(f4_out), "broad": share(a2), "all_pairs": share(f4_out, "share_all"),
                          "broad_pairs": share(a2, "share_all")} if f4_out else None}
    found["predictions"] = part_f_predictions(f3, teacher, f2, grid)
    found["decision"] = decision(found["predictions"])
    found["deviations"] = list(DEVIATIONS)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics_f.json", found)
    (out / "part_f.md").write_text(part_f_markdown(found), encoding="utf-8", newline="\n")
    manifest = {"kind": "part-f", "git": git_state(root), "inputs": {
        "phase2": phase2.as_posix(), "xscore": xscore.as_posix(),
        "refscore": {ref: path.as_posix() for ref, path in sorted(refscores.items())},
        "metrics": [name for name in ("metrics_f3.json", "metrics_f3_binning.json", "metrics_a1.json", "metrics_c3.json",
                                      "metrics_f4.json", "metrics_a2.json", "metrics_f4_outliers.json") if (out / name).exists()]},
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.monotonic() - clock, 1)}
    write_json(out / "manifest_f.json", manifest)
    return {"out": str(out), "predictions": [{key: row[key] for key in ("id", "pass")} for row in found["predictions"]],
            "decision": found["decision"]["statement"], "elapsed_seconds": manifest["elapsed_seconds"]}
