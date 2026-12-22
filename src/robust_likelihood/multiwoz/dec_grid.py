"""Week of 15 Dec, Part C3 (docs/week_dec15_plan.md): the R-mlp grid, reference x augmentation x seed.

Reads student-eval's output for the grid's runs (run with --negation) and reports, per cell, the mean of
the two seeds and the seed spread (|seed 1 - seed 2|) of each metric of the primary (continuous) score:
Spearman with the run's own teacher, size principle kept, contradiction log BF, mean log P(G), argmax
flips and median |Delta log BF| under para1, typo1, typo2, fill2 and hypothesis rewording, negation and
affirmation respected, and the validation losses.

Noise floor [Frozen]: a difference between two cells counts only if it is larger than both the larger of
the two cells' seed spreads and 0.5 points (flip and negation rates) or 0.02 (Spearman). Metrics in nats
have no fixed floor; their seed spread is the floor.
"""

from __future__ import annotations

import statistics
from pathlib import Path

from robust_likelihood.multiwoz.claim1 import H_KINDS, ORIGINAL, bf_pairs
from robust_likelihood.storage import read_json, write_json

FLIP_KINDS = ("para1", "typo1", "typo2", "fill2", "hypothesis rewording")
RATE_FLOOR = 0.005
SPEARMAN_FLOOR = 0.02
CELLS = [(ref, aug) for aug in ("off", "on") for ref in ("none", "broad", "chat", "all")]  # all: Part F
DOMAIN_PARTS = {"restaurant", "mdkg", "vh"}


def multi_domain(key: str) -> bool:
    """A Part D label ends in its training domains (e.g. "-restaurant+mdkg+vh"); the grid is restaurant-only runs."""
    last = key.rsplit("-", 1)[-1]
    return "-" in key and all(part in DOMAIN_PARTS for part in last.split("+"))


def bf_changes(log: dict, metas: dict, boot) -> dict:
    """Median |Delta log BF| over bf_pairs for para1, para2, each hypothesis rewording, and the rewordings pooled."""
    found = {}
    pooled_ids, pooled = [], []
    for kind in ("para1", "para2") + tuple(H_KINDS):
        ids, deltas = [], []
        for item, meta in metas.items():
            for goal, other, _ in bf_pairs(meta):
                before = [(item, goal, ORIGINAL, ORIGINAL), (item, other, ORIGINAL, ORIGINAL)]
                after = ([(item, goal, kind, ORIGINAL), (item, other, kind, ORIGINAL)] if kind in H_KINDS
                         else [(item, goal, ORIGINAL, kind), (item, other, ORIGINAL, kind)])
                if all(key in log for key in before + after):
                    ids.append(item)
                    deltas.append(abs((log[after[0]] - log[after[1]]) - (log[before[0]] - log[before[1]])))
        if deltas:
            found[kind] = boot.median(ids, deltas)
            if kind in H_KINDS:
                pooled_ids += ids
                pooled += deltas
    if pooled:
        found["hypothesis rewording"] = boot.median(pooled_ids, pooled)
    return found


def _get(block, *path):
    for key in path:
        if block is None:
            return None
        block = block.get(key) if isinstance(block, dict) else None
    return block


def run_values(key: str, block: dict) -> dict:
    """The C3 metrics of one run, from its student-eval block (primary form)."""
    from robust_likelihood.multiwoz.wk_student_eval import primary

    form = primary(key)
    scores = block["forms"][form]
    found = {"spearman": _get(block, "agreement", "all", "spearman"),
             "size_kept_named": _get(scores, "all", "size_kept", "named"),
             "size_kept_omitted": _get(scores, "all", "size_kept", "omitted"),
             "contra_log_bf": _get(scores, "all", "contra_log_bf"),
             "mean_log_p_goal": _get(scores, "all", "mean_log_p_goal", "mean"),
             "flip:para1": _get(scores, "robustness", "kinds", "para1", "argmax_flip", "mean"),
             "flip:hypothesis rewording": _get(scores, "robustness", "posterior_hrewrite", "argmax_flip_rate", "mean"),
             "bf:para1": _get(scores, "bf_changes", "para1", "median"),
             "bf:hypothesis rewording": _get(scores, "bf_changes", "hypothesis rewording", "median")}
    for kind in ("typo1", "typo2", "fill2"):
        found[f"flip:{kind}"] = _get(scores, "part_a", kind, "argmax_flip", "mean")
        found[f"bf:{kind}"] = _get(scores, "part_a", kind, "abs_delta_log_bf", "median")
    negation = _get(block, "negation", form) or {}
    for name in ("negation_respected", "mention_bias", "affirmation_respected", "x_ranks_last"):
        found[name] = _get(negation, name, "mean")
    curve = block.get("curve") or []
    best = next((row for row in curve if row.get("step") == block.get("best_step")), None)
    found["best_val_loss"] = block.get("best_val_loss")
    found["val_loss_aug_at_best"] = None if best is None else best.get("val_loss_aug")
    return found


def floor_of(metric: str) -> float:
    if metric.startswith("flip:") or metric in ("negation_respected", "mention_bias", "affirmation_respected",
                                                "x_ranks_last"):
        return RATE_FLOOR
    if metric == "spearman":
        return SPEARMAN_FLOOR
    return 0.0


def cells(result: dict) -> dict:
    """(ref, aug) -> {"runs": {seed: key}, "mean": {...}, "spread": {...}, "values": {seed: {...}}}."""
    found: dict = {}
    for key, block in result["students"].items():
        setup = block.get("setup") or {}
        if key.split()[0] != "R-mlp" or not setup or multi_domain(key):
            continue
        cell = found.setdefault(f"{setup['ref']}|{setup['augmentation'].get('aug', 'off')}", {"runs": {}, "values": {}})
        cell["runs"][str(setup["seed"])] = key
        cell["values"][str(setup["seed"])] = run_values(key, block)
    for cell in found.values():
        metrics = sorted({metric for values in cell["values"].values() for metric in values})
        cell["mean"], cell["spread"] = {}, {}
        for metric in metrics:
            values = [values[metric] for values in cell["values"].values() if values.get(metric) is not None]
            cell["mean"][metric] = statistics.fmean(values) if values else None
            cell["spread"][metric] = (max(values) - min(values)) if len(values) >= 2 else None
    return found


def compare(grid: dict, a: str, b: str, metric: str) -> dict:
    """cell a minus cell b, and whether the difference clears the noise floor."""
    first, second = grid.get(a), grid.get(b)
    if first is None or second is None or first["mean"].get(metric) is None or second["mean"].get(metric) is None:
        return {"difference": None, "floor": None, "counts": None}
    spreads = [cell["spread"].get(metric) for cell in (first, second) if cell["spread"].get(metric) is not None]
    floor = max([floor_of(metric)] + spreads)
    difference = first["mean"][metric] - second["mean"][metric]
    return {"difference": difference, "floor": floor, "counts": abs(difference) > floor}


def predictions(grid: dict) -> list[dict]:
    base = "broad|off"
    found = []
    if "none|on" in grid and base in grid:
        flips = {kind: compare(grid, "none|on", base, f"flip:{kind}") for kind in ("para1", "typo1", "fill2")}
        kept = grid["none|on"]["mean"].get("size_kept_named")
        contra = grid["none|on"]["mean"].get("contra_log_bf")
        found.append({"id": "P-C1", "statement": "none+aug matches broad+no-aug: flip rate under para1, typo1, fill2 at "
                      "most 1 point above; size principle kept >= 1.0; contradiction log BF >= 5 nats",
                      "value": {"flips": flips, "size_kept_named": kept, "contra_log_bf": contra},
                      "pass": all(block["difference"] is not None and block["difference"] <= 0.01
                                  for block in flips.values())
                      and kept is not None and kept >= 1.0 and contra is not None and contra >= 5})
    if "none|off" in grid and base in grid:
        block = compare(grid, "none|off", base, "flip:typo1")
        found.append({"id": "P-C2", "statement": "without augmentation, none's typo1 flip rate is >= 2 points above broad's",
                      "value": block, "pass": block["difference"] is not None and block["difference"] >= 0.02})
    pairs = {ref: (f"{ref}|on", f"{ref}|off") for ref in ("none", "broad", "chat")}
    if all(on in grid and off in grid for on, off in pairs.values()):
        typo = {ref: compare(grid, on, off, "flip:typo1") for ref, (on, off) in pairs.items()}
        rho = {ref: compare(grid, on, off, "spearman") for ref, (on, off) in pairs.items()}
        found.append({"id": "P-C3", "statement": "augmentation lowers the typo1 flip rate under every reference by >= 1 "
                      "point and changes clean Spearman by < 0.02", "value": {"typo1": typo, "spearman": rho},
                      "pass": all(block["difference"] is not None and block["difference"] <= -0.01 for block in typo.values())
                      and all(block["difference"] is not None and abs(block["difference"]) < 0.02 for block in rho.values())})
    if "chat|off" in grid and base in grid:
        flips = {kind: compare(grid, "chat|off", base, f"flip:{kind}") for kind in FLIP_KINDS}
        found.append({"id": "P-C4", "statement": "chat+no-aug is within 1 point of broad+no-aug on every flip rate",
                      "value": flips, "pass": all(block["difference"] is not None and abs(block["difference"]) <= 0.01
                                                  for block in flips.values())})
    others = {cell: compare(grid, cell, base, "negation_respected") for cell in grid if cell != base}
    if others and base in grid:
        found.append({"id": "P-C5", "statement": "no cell changes the negation-respected share by more than 5 points from "
                      "broad+no-aug", "value": others,
                      "pass": all(block["difference"] is not None and abs(block["difference"]) <= 0.05
                                  for block in others.values())})
    return found


CONFIG_KINDS = ("para1", "typo1", "fill2")


def part_d_config(grid: dict) -> dict:
    """Section 5.3 [Frozen]: Part D's configuration from the none and chat cells.

    1. Keep the cells with size principle kept (slot-named, as P-C1) >= 1.0, contradiction log BF >= 5 nats and
       clean Spearman >= 0.9 (seed means).
    2. The score is the mean flip rate over para1, typo1 and fill2, per seed, then the seed mean; its seed spread
       is |seed 1 - seed 2| of the per-seed means.
    3. Ties: cells whose score is within the noise floor of the lowest (the larger of the two cells' spreads and
       0.5 points). Among them prefer aug = on, then none, then the lower score.
    4. If no cell passes, chat + aug on."""
    candidates = {}
    for cell in ("none|off", "none|on", "chat|off", "chat|on"):
        block = grid.get(cell)
        if block is None:
            continue
        mean = block["mean"]
        checks = {"size_kept_named": mean.get("size_kept_named"), "contra_log_bf": mean.get("contra_log_bf"),
                  "spearman": mean.get("spearman")}
        per_seed = [statistics.fmean(values[f"flip:{kind}"] for kind in CONFIG_KINDS)
                    for values in block["values"].values()
                    if all(values.get(f"flip:{kind}") is not None for kind in CONFIG_KINDS)]
        passes = (checks["size_kept_named"] is not None and checks["size_kept_named"] >= 1.0
                  and checks["contra_log_bf"] is not None and checks["contra_log_bf"] >= 5
                  and checks["spearman"] is not None and checks["spearman"] >= 0.9 and bool(per_seed))
        candidates[cell] = {**checks, "passes": passes, "seeds": len(per_seed),
                            "flip_mean": statistics.fmean(per_seed) if per_seed else None,
                            "flip_spread": (max(per_seed) - min(per_seed)) if len(per_seed) >= 2 else None}
    passing = [cell for cell, block in candidates.items() if block["passes"]]
    if not passing:
        return {"rule": "section 5.3", "candidates": candidates, "tied": [], "choice": "chat|on",
                "reason": "no cell passes the three checks: chat + aug on by rule 4"}
    best = min(passing, key=lambda cell: candidates[cell]["flip_mean"])
    floor = lambda cell: max([RATE_FLOOR] + [candidates[name]["flip_spread"] for name in (cell, best)
                                             if candidates[name]["flip_spread"] is not None])
    tied = [cell for cell in passing if candidates[cell]["flip_mean"] - candidates[best]["flip_mean"] <= floor(cell)]
    choice = min(tied, key=lambda cell: (not cell.endswith("|on"), not cell.startswith("none|"),
                                         candidates[cell]["flip_mean"]))
    return {"rule": "section 5.3", "candidates": candidates, "lowest": best, "tied": sorted(tied), "choice": choice,
            "reason": "lowest mean flip rate" if choice == best and len(tied) == 1
            else f"tied within the noise floor with {', '.join(sorted(set(tied) - {choice}))}; preference aug on, then none"}


def run_dec_grid(root: Path, *, metrics: Path | list[Path], out: Path) -> dict:
    """metrics: one student-eval output, or several read together (Part F: metrics_c3 and metrics_f4)."""
    sources = [metrics] if isinstance(metrics, Path) else list(metrics)
    students: dict = {}
    for path in sources:
        for key, block in read_json(path)["students"].items():
            if key in students:
                raise ValueError(f"{key} is in more than one of {[path.as_posix() for path in sources]}")
            students[key] = block
    grid = cells({"students": students})
    found = {"source": sources[0].as_posix() if len(sources) == 1 else [path.as_posix() for path in sources], "cells": grid, "noise_floor": {"rates": RATE_FLOOR, "spearman": SPEARMAN_FLOOR},
             "missing_cells": [f"{ref}|{aug}" for ref, aug in CELLS if f"{ref}|{aug}" not in grid],
             "predictions": predictions(grid), "part_d_config": part_d_config(grid)}
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics_c.json", found)
    return {"cells": {cell: sorted(block["runs"]) for cell, block in grid.items()}, "missing_cells": found["missing_cells"],
            "predictions": [{key: row[key] for key in ("id", "pass")} for row in found["predictions"]],
            "part_d_config": {key: found["part_d_config"][key] for key in ("choice", "tied", "reason")}}
