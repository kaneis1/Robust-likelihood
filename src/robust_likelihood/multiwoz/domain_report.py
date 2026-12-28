"""Week of 4 Jan, Part A5 (docs/week_jan04_plan.md): is each domain informative? The table for STOP 2.

From the domain-score runs of qwen3_base and qwen3_06_base (format F, the domain's prompt), per domain and
model, on the original turns (log-likelihood scores, -S):

- top-1 on G and mean log P(G) over the posterior classes of student-eval (G, minus:X for every
  constrained X, broad, contra where the item has it); top-1 credit is 1/k on a k-way tie at the top.
- contradiction log BF: mean of S(contra) - S(G) over the items with a contra row.
- cost of removing a named slot: median of S(minus:X) - S(G) over the items whose turn names X, per slot.
- flips under typo1, fill1 and para1: the posterior argmax changes between the co-batched original and the
  unit (valid units only).
- negation (A6): dec_negation's B2 metrics per slot; hotel parking and internet (contrast B) apart.
- size_kept (hotel only): mean L_J / L_E per direction over the slots, L_J = S(minus:X) - S(G) and L_E from
  the hotel reference (domain-build: a from the clean turns, b from the first hotel turn of every
  slot-based hotel goal, (named + 0.5) / (n + 1)).

Each with item-bootstrap intervals (2,000 replicates, seed 20270104) and the 8B - 0.6B difference, its
interval from the same replicates. Everything on all items and on the items without a mismatched named slot.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

from robust_likelihood.multiwoz.domain_build import domain_dir
from robust_likelihood.multiwoz.domain_score import ALL_DOMAINS, KINDS, ORIGINAL, SCORE_MODELS
from robust_likelihood.multiwoz.domains import SEED, get
from robust_likelihood.storage import read_json, read_jsonl, write_json

REPLICATES = 2000
NEEDS = ("parking", "internet")
PLACES = ("departure", "destination")
SUBSETS = ("all", "matched")
MODEL_LABELS = {"qwen3_base": "8B", "qwen3_06_base": "0.6B"}


def _np():
    import numpy

    return numpy


class Boot:
    """Item bootstrap whose replicates are kept, so two models' statistics can be differenced."""

    def __init__(self, items: list[str], replicates: int = REPLICATES, seed: int = SEED):
        np = _np()
        self.items = sorted(items)
        self.index = {item: position for position, item in enumerate(self.items)}
        size = len(self.items)
        rng = np.random.default_rng(seed)
        self.counts = rng.multinomial(size, np.full(size, 1.0 / size), size=replicates) if size else np.zeros((0, 0))

    def _weights(self, ids: list[str]):
        np = _np()
        return self.counts[:, np.asarray([self.index[item] for item in ids], dtype=np.intp)].astype(float)

    def mean(self, ids: list[str], values: list[float]) -> dict:
        np = _np()
        if not values:
            return {"n": 0, "value": None, "reps": None}
        values = np.asarray(values, dtype=float)
        weights = self._weights(ids)
        totals = weights.sum(axis=1)
        reps = np.where(totals > 0, (weights @ values) / np.maximum(totals, 1), np.nan)
        return {"n": int(values.size), "items": len(set(ids)), "value": float(values.mean()), "reps": reps}

    def median(self, ids: list[str], values: list[float]) -> dict:
        np = _np()
        if not values:
            return {"n": 0, "value": None, "reps": None}
        values = np.asarray(values, dtype=float)
        order = np.argsort(values, kind="mergesort")
        ordered = values[order]
        weights = self._weights([ids[position] for position in order])
        cumulative = np.cumsum(weights, axis=1)
        total = cumulative[:, -1:]
        position = (cumulative >= total / 2).argmax(axis=1)
        reps = np.where(total[:, 0] > 0, ordered[position], np.nan)
        return {"n": int(values.size), "items": len(set(ids)), "value": float(np.median(values)), "reps": reps}


def interval(reps) -> list[float] | None:
    np = _np()
    if reps is None:
        return None
    values = np.asarray(reps, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def public(stat: dict) -> dict:
    return {key: value for key, value in stat.items() if key != "reps"} | {"ci95": interval(stat.get("reps"))}


def difference(first: dict, second: dict) -> dict:
    if first.get("value") is None or second.get("value") is None:
        return {"value": None, "ci95": None}
    return {"value": first["value"] - second["value"], "ci95": interval(first["reps"] - second["reps"])}


# ---------------------------------------------------------------- reading the runs


def score_maps(run: Path) -> tuple[dict, dict]:
    """(item scores {(domain, item, hyp_key, variant): -S}, negation scores {(domain, unit, variant, hyp): -S})."""
    log = {(row["domain"], row["item_id"], row["hyp_key"], row["variant"]): -row["S"]
           for row in read_jsonl(run / "scores.jsonl")}
    neg = {(row["domain"], row["unit_id"], row["variant"], row["hyp"]): -row["S"]
           for row in read_jsonl(run / "negscore.jsonl")}
    return log, neg


def classes(item: dict, keys: set[str]) -> list[str]:
    """student-eval's posterior classes, in the domain's slot order."""
    slots = get(item["domain"]).slots
    found = ["G|impl"] + [f"minus:{slot}|impl" for slot in slots if slot in item["goal"]] + ["broad|impl"]
    if "ctrl:contra" in keys:
        found.append("ctrl:contra")
    return [key for key in found if key in keys]


def top1_credit(values: list[float]) -> float:
    top = max(values)
    tied = sum(1 for value in values if value == top)
    return 1.0 / tied if values[0] == top else 0.0


def argmax(values: list[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


# ---------------------------------------------------------------- metrics


def domain_rows(name: str, items: list[dict], probe: list[dict], log: dict) -> dict:
    """Per-item observations of every A5 quantity for one domain and model."""
    keys: dict[str, set[str]] = {}
    for row in probe:
        keys.setdefault(row["item_id"], set()).add(row["hyp_key"])
    found = {"top1": [], "log_p": [], "contra": [], "cost": {slot: [] for slot in get(name).slots},
             "flip": {kind: [] for kind in KINDS}, "pairs": []}
    for item in items:
        item_id = item["item_id"]
        chosen = classes(item, keys.get(item_id, set()))
        values = [log.get((name, item_id, key, ORIGINAL)) for key in chosen]
        if len(chosen) < 2 or None in values:
            continue
        top = max(values)
        weights = [math.exp(value - top) for value in values]
        found["top1"].append((item_id, top1_credit(values)))
        found["log_p"].append((item_id, math.log(max(weights[0] / sum(weights), 1e-300))))
        goal = log[(name, item_id, "G|impl", ORIGINAL)]
        if "ctrl:contra" in chosen:
            found["contra"].append((item_id, goal - log[(name, item_id, "ctrl:contra", ORIGINAL)]))
        for slot in item["goal"]:
            narrower = log.get((name, item_id, f"minus:{slot}|impl", ORIGINAL))
            if narrower is None:
                continue
            direction = item["slot_status"][slot]
            found["pairs"].append({"item_id": item_id, "slot": slot, "direction": direction, "L_J": goal - narrower})
            if direction == "named":
                found["cost"][slot].append((item_id, goal - narrower))
        for kind in KINDS:
            after = [log.get((name, item_id, key, kind)) for key in chosen]
            if None not in after:
                found["flip"][kind].append((item_id, float(argmax(values) != argmax(after))))
    return found


def _split(pairs: list[tuple[str, float]]) -> tuple[list[str], list[float]]:
    return [item for item, _ in pairs], [value for _, value in pairs]


def size_kept(pairs: list[dict], reference: dict, slots: tuple[str, ...]) -> dict:
    """restaurant's slots_mean form: mean over slots of mean L_J, over the mean over slots of L_E."""
    found = {}
    for direction in ("named", "omitted"):
        per_slot = {}
        for slot in slots:
            values = [pair["L_J"] for pair in pairs if pair["slot"] == slot and pair["direction"] == direction]
            term = reference["slots"][slot][direction]
            if values and term is not None:
                per_slot[slot] = {"n": len(values), "mean_L_J": statistics.fmean(values), "L_E": term}
        usable = list(per_slot.values())
        found[direction] = {
            "kept": (statistics.fmean(block["mean_L_J"] for block in usable)
                     / statistics.fmean(block["L_E"] for block in usable)) if usable else None,
            "slots": per_slot}
    return found


def metrics_for(name: str, items: list[dict], probe: list[dict], log: dict, neg: dict, neg_units: list[dict],
                boot: Boot, reference: dict | None) -> dict:
    from robust_likelihood.multiwoz.dec_negation import negation_metrics

    rows = domain_rows(name, items, probe, log)
    stats = {"top1": boot.mean(*_split(rows["top1"])), "mean_log_p_goal": boot.mean(*_split(rows["log_p"])),
             "contra_log_bf": boot.mean(*_split(rows["contra"]))}
    stats.update({f"cost:{slot}": boot.median(*_split(values)) for slot, values in rows["cost"].items()})
    stats["cost:all"] = boot.median(*_split([pair for values in rows["cost"].values() for pair in values]))
    stats.update({f"flip:{kind}": boot.mean(*_split(values)) for kind, values in rows["flip"].items()})
    chosen = {item["item_id"] for item in items}
    units = [unit for unit in neg_units if unit["item_id"] in chosen]
    negation = negation_metrics(units, lambda unit, variant, hyp: neg.get((name, unit, variant, hyp)),
                                _ItemBootShim(boot), tuple(get(name).negation) or get(name).slots)
    found = {"stats": stats, "negation": negation}
    if reference is not None:
        found["size_kept"] = size_kept(rows["pairs"], reference, get(name).slots)
    return found


class _ItemBootShim:
    """claim1.ItemBoot's mean and median (n, items, mean/median, ci95) on Boot's replicates."""

    def __init__(self, boot: Boot):
        self.boot = boot

    def mean(self, ids, values):
        stat = self.boot.mean(list(ids), list(values))
        return {"n": stat["n"], "items": stat.get("items", 0), "mean": stat["value"], "ci95": interval(stat["reps"])}

    def median(self, ids, values):
        stat = self.boot.median(list(ids), list(values))
        return {"n": stat["n"], "items": stat.get("items", 0), "median": stat["value"], "ci95": interval(stat["reps"])}


def predictions(table: dict) -> list[dict]:
    found = []
    base = {name: table[name]["all"]["models"].get("qwen3_base") for name in ("hotel", "train", "taxi") if name in table}
    costs = {}
    for name, block in base.items():
        if block is None:
            continue
        for key, stat in block["stats"].items():
            if key.startswith("cost:") and key != "cost:all":
                costs[f"{name}:{key[5:]}"] = {"median": stat["value"], "ci95": stat["ci95"], "n": stat["n"]}
    holds = bool(costs) and all(value["median"] is not None and value["median"] > 0 and value["ci95"]
                                and value["ci95"][0] > 0 for value in costs.values())
    found.append({"id": "P-A1", "statement": "removing a named slot costs qwen3_base more than 0 nats (median, interval "
                  "above 0) for every slot in all three domains", "value": costs, "holds": holds})
    gaps = {}
    for name in ("hotel", "train", "taxi"):
        if name in table and "top1" in table[name]["all"]["difference"]:
            gaps[name] = table[name]["all"]["difference"]["top1"]["value"]
    within = [name for name, gap in gaps.items() if gap is not None and abs(gap) <= 0.05]
    found.append({"id": "P-A2", "statement": "the untrained 0.6B is within 5 points of 8B on top-1 in at least two of the "
                  "three domains", "value": {"8B_minus_06B": gaps, "within": within}, "holds": len(within) >= 2})
    places, needs = [], []
    for name in ("train", "taxi"):
        block = (base.get(name) or {}).get("negation", {}).get("by_slot", {})
        places += [(name, slot, block[slot]) for slot in PLACES if block.get(slot, {}).get("units")]
    block = (base.get("hotel") or {}).get("negation", {}).get("by_slot", {})
    needs += [("hotel", slot, block[slot]) for slot in NEEDS if block.get(slot, {}).get("units")]

    def pooled(rows):
        units = sum(found_["negate_units"] for _, _, found_ in rows)
        hits = sum(found_["negation_respected"]["mean"] * found_["negate_units"] for _, _, found_ in rows)
        return hits / units if units else None

    place_rate, need_rate = pooled(places), pooled(needs)
    found.append({"id": "P-A3", "statement": "qwen3_base respects negation less often for places (departure, destination) "
                  "than for hotel parking and internet",
                  "value": {"places": place_rate, "needs": need_rate,
                            "by_slot": {f"{name}:{slot}": found_["negation_respected"] for name, slot, found_ in places + needs}},
                  "holds": None if place_rate is None or need_rate is None else place_rate < need_rate})
    return found


def run_domain_report(root: Path, *, runs: list[Path], out: Path, derived: Path | None = None,
                      domains: list[str] | None = None, figure: bool = True) -> dict:
    from robust_likelihood.multiwoz import DERIVED_DIR

    derived = derived or root / DERIVED_DIR
    by_model = {}
    for run in runs:
        manifest = read_json(run / "manifest.json")
        if manifest.get("kind") != "domain-score":
            raise ValueError(f"{run} is not a domain-score run")
        by_model[manifest["model_key"]] = (run, manifest)
    maps = {key: score_maps(run) for key, (run, _) in by_model.items()}
    domains = domains or [name for name in ALL_DOMAINS if all(name in manifest["domains"]
                                                              for _, manifest in by_model.values())]
    table = {}
    for name in domains:
        folder = domain_dir(derived, name)
        items = [dict(item, domain=name) for item in read_jsonl(folder / "items.jsonl")]
        scored = {item_id for (domain, item_id, _, _) in next(iter(maps.values()))[0] if domain == name}
        items = [item for item in items if item["item_id"] in scored]
        probe = read_jsonl(folder / "probe.jsonl")
        neg_units = read_jsonl(folder / "neg_units.jsonl")
        reference = read_json(folder / "reference.json") if (folder / "reference.json").exists() else None
        table[name] = {}
        for subset in SUBSETS:
            chosen = items if subset == "all" else [item for item in items if not item["mismatch"]]
            boot = Boot([item["item_id"] for item in chosen])
            models = {key: metrics_for(name, chosen, probe, log, neg, neg_units, boot, reference)
                      for key, (log, neg) in maps.items()}
            block = {"items": len(chosen), "models": {}, "difference": {}}
            for key, found in models.items():
                block["models"][key] = {"stats": {stat: public(value) for stat, value in found["stats"].items()},
                                        "negation": found["negation"]}
                if "size_kept" in found:
                    block["models"][key]["size_kept"] = found["size_kept"]
            if "qwen3_base" in models and "qwen3_06_base" in models:
                block["difference"] = {stat: difference(models["qwen3_base"]["stats"][stat],
                                                        models["qwen3_06_base"]["stats"][stat])
                                       for stat in models["qwen3_base"]["stats"]}
            table[name][subset] = block
    found = {"plan": "docs/week_jan04_plan.md A5", "runs": {key: run.as_posix() for key, (run, _) in by_model.items()},
             "bootstrap": {"replicates": REPLICATES, "seed": SEED}, "domains": table,
             "timings": {key: manifest.get("stage_seconds") for key, (_, manifest) in by_model.items()},
             "counts": {key: manifest.get("counts") for key, (_, manifest) in by_model.items()}}
    found["predictions"] = predictions(table)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics_a5.json", found)
    (out / "part_a_table.md").write_text(markdown(found), encoding="utf-8", newline="\n")
    figures = figure_costs(found, out) if figure else []
    return {"out": str(out), "predictions": [(row["id"], row["holds"]) for row in found["predictions"]],
            "figures": [str(path) for path in figures]}


# ---------------------------------------------------------------- markdown


def _fmt(stat: dict | None, scale: float = 1.0, digits: int = 2, pct: bool = False) -> str:
    if not stat or stat.get("value") is None:
        return "–"
    value = stat["value"] * scale
    text = f"{value:.0f}%" if pct else f"{value:.{digits}f}"
    ci = stat.get("ci95")
    if ci:
        low, high = ci[0] * scale, ci[1] * scale
        text += f" [{low:.0f}, {high:.0f}]" if pct else f" [{low:.{digits}f}, {high:.{digits}f}]"
    return text


def markdown(found: dict) -> str:
    lines = ["# Part A5: is each domain informative?", "",
             "qwen3_base (8B) and the untrained qwen3_06_base (0.6B), format F with each domain's header and "
             "examples. Item-bootstrap 95% intervals (2,000, seed 20270104). Restaurant's para1 is Claude's, the "
             "other domains' qwen25_inst's: flip rates compare within a domain, not across.", ""]
    for subset in SUBSETS:
        lines += [f"## {'All items' if subset == 'all' else 'Without items that mismatch a named slot'}", "",
                  "| Domain | Model | Items | Top-1 on G | Mean log P(G) | Contra log BF | Flip typo1 | Flip fill1 | Flip para1 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for name, blocks in found["domains"].items():
            block = blocks[subset]
            for key in SCORE_MODELS:
                if key not in block["models"]:
                    continue
                stats = block["models"][key]["stats"]
                lines.append(f"| {name} | {MODEL_LABELS[key]} | {block['items']} | {_fmt(stats['top1'], 100, pct=True)} | "
                             f"{_fmt(stats['mean_log_p_goal'])} | {_fmt(stats['contra_log_bf'])} | "
                             + " | ".join(_fmt(stats[f'flip:{kind}'], 100, pct=True) for kind in KINDS) + " |")
            if block["difference"]:
                diff = block["difference"]
                lines.append(f"| {name} | 8B − 0.6B | | {_fmt(diff['top1'], 100, pct=True)} | {_fmt(diff['mean_log_p_goal'])} | "
                             f"{_fmt(diff['contra_log_bf'])} | "
                             + " | ".join(_fmt(diff[f'flip:{kind}'], 100, pct=True) for kind in KINDS) + " |")
        lines.append("")
    lines += ["## Cost of removing a named slot (median S(minus:X) − S(G), nats; all items)", "",
              "| Domain | Slot | Pairs | 8B | 0.6B | 8B − 0.6B |", "|---|---|---|---|---|---|"]
    for name, blocks in found["domains"].items():
        block = blocks["all"]
        for slot in list(get(name).slots) + ["all"]:
            stat = f"cost:{slot}"
            first = block["models"].get("qwen3_base", {}).get("stats", {}).get(stat)
            second = block["models"].get("qwen3_06_base", {}).get("stats", {}).get(stat)
            lines.append(f"| {name} | {slot} | {(first or {}).get('n', '–')} | {_fmt(first)} | {_fmt(second)} | "
                         f"{_fmt(block['difference'].get(stat))} |")
    lines += ["", "## Negation (A6; all items)", "",
              "| Domain | Slot | Units | Model | Negation respected | Mention bias | Affirmation respected | Median Δneg | Median Δaff |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, blocks in found["domains"].items():
        block = blocks["all"]
        for key in SCORE_MODELS:
            negation = block["models"].get(key, {}).get("negation", {})
            for slot, found_ in negation.get("by_slot", {}).items():
                if not found_.get("units"):
                    continue
                share = lambda stat: "–" if stat["mean"] is None else (
                    f"{100 * stat['mean']:.0f}%" + (f" [{100 * stat['ci95'][0]:.0f}, {100 * stat['ci95'][1]:.0f}]"
                                                   if stat.get("ci95") else ""))
                mid = lambda stat: "–" if stat["median"] is None else f"{stat['median']:.2f}"
                lines.append(f"| {name} | {slot}{' (contrast B)' if slot in NEEDS else ''} | {found_['units']} | "
                             f"{MODEL_LABELS[key]} | {share(found_['negation_respected'])} | {share(found_['mention_bias'])} | "
                             f"{share(found_['affirmation_respected'])} | {mid(found_['median_delta_neg'])} | "
                             f"{mid(found_['median_delta_aff'])} |")
    hotel = found["domains"].get("hotel", {}).get("all", {}).get("models", {})
    if any("size_kept" in block for block in hotel.values()):
        lines += ["", "## size_kept (hotel only)", "", "| Model | Named | Omitted |", "|---|---|---|"]
        for key in SCORE_MODELS:
            kept = hotel.get(key, {}).get("size_kept")
            if kept:
                show = lambda value: "–" if value is None else f"{value:.2f}"
                lines.append(f"| {MODEL_LABELS[key]} | {show(kept['named']['kept'])} | {show(kept['omitted']['kept'])} |")
    lines += ["", "## Predictions", ""]
    for row in found["predictions"]:
        lines.append(f"- **{row['id']}** ({'holds' if row['holds'] else 'does not hold' if row['holds'] is False else 'n/a'}): "
                     f"{row['statement']}.")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- figure 2


FIGURE_SERIES = {"qwen3_base": ("8B (qwen3_base)", "#2a78d6", "o"),
                 "qwen3_06_base": ("0.6B, untrained (qwen3_06_base)", "#eb6834", "s"),
                 "ALL6": ("ALL6 student", "#1baf7a", "^")}  # the reference palette's first three slots


def figure_costs(found: dict, out: Path, extra: dict | None = None) -> list[Path]:
    """Figure 2: median cost of removing a named slot, per slot and domain, with 95% intervals.
    extra adds series in the same shape ({series: {domain: {slot: stat}}}), e.g. ALL6 after Part C."""
    from robust_likelihood.multiwoz.report import DASHED, INK, _pyplot, write_csv
    from robust_likelihood.multiwoz.sim_report import _save

    plt = _pyplot()
    names = list(found["domains"])
    series = {key: {name: {slot: found["domains"][name]["all"]["models"][key]["stats"].get(f"cost:{slot}")
                           for slot in get(name).slots}
                    for name in names if key in found["domains"][name]["all"]["models"]}
              for key in SCORE_MODELS}
    series.update(extra or {})
    heights = [len(get(name).slots) for name in names]
    figure, axes = plt.subplots(len(names), 1, figsize=(7.2, 0.42 * sum(heights) + 1.9), sharex=True,
                                gridspec_kw={"height_ratios": heights})
    rows = []
    offsets = {key: 0.22 * (index - (len(series) - 1) / 2) for index, key in enumerate(series)}
    labelled = set()
    for ax, name in zip(axes, names):
        slots = list(get(name).slots)
        positions = {slot: len(slots) - 1 - index for index, slot in enumerate(slots)}
        for key, by_domain in series.items():
            label, colour, mark = FIGURE_SERIES.get(key, (key, INK["secondary"], "D"))
            for slot in slots:
                stat = (by_domain.get(name) or {}).get(slot)
                if not stat or stat.get("value") is None:
                    continue
                value, low_high = stat["value"], stat.get("ci95") or [stat["value"]] * 2
                y = positions[slot] - offsets[key]
                ax.errorbar([value], [y], xerr=[[value - low_high[0]], [low_high[1] - value]], color=colour,
                            marker=mark, markersize=6.5, linewidth=0, elinewidth=1.6, capsize=0,
                            markeredgecolor=INK["surface"], markeredgewidth=1.2,
                            label=None if key in labelled else label)
                labelled.add(key)
                rows.append({"domain": name, "slot": slot, "series": key, "median_nats": value, "low": low_high[0],
                             "high": low_high[1], "pairs": stat.get("n")})
        ax.axvline(0, color=INK["secondary"], linewidth=1, linestyle=DASHED)
        ax.set_yticks([positions[slot] for slot in slots])
        ax.set_yticklabels([f"{slot} ({(series['qwen3_base'].get(name, {}).get(slot) or {}).get('n', 0)})"
                            for slot in slots], fontsize=8)
        ax.set_ylim(-0.6, len(slots) - 0.4)
        ax.set_ylabel(name, fontsize=9, rotation=0, ha="right", va="center", labelpad=8)
        ax.grid(axis="y", visible=False)
    axes[-1].set_xlabel("Median S(minus:X) − S(G) over items whose turn names X, nats (95% item-bootstrap interval)",
                        fontsize=8)
    handles, labels = [], []
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.append(handle)
            labels.append(label)
    if handles:
        figure.legend(handles, labels, loc="lower center", ncol=len(handles), fontsize=8, frameon=False,
                      bbox_to_anchor=(0.5, -0.005))
    figure.suptitle("Cost of removing a named slot: above 0 means the goal with the slot explains the turn better\n"
                    "(slot labels: items whose turn names the slot)", fontsize=10, color=INK["primary"])
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "fig2_slot_cost.csv", rows)
    paths = _save(figure, out / "fig2_slot_cost")
    plt.close(figure)
    return paths
