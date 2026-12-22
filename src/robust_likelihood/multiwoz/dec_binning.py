"""Week of 15 Dec, Part A1 (docs/week_dec15_plan.md): why bins hurt, from the teacher's saved scores.

The statistic is cent1B's: s = S(U | h) - S(U | ref), T = (s - H) / sigma with the pool statistics of the
463 clean texts (uniform weights). With ref = broad|impl, H = -9.259 and sigma = 5.914. The functions take
the T of every cell, so Part B3 runs them again with the other references.

Bins [Frozen], width w in T units: edges at every k*w with |k*w| <= 2, outer bins open; a bin's centre is
its midpoint, the outer centres half a width beyond the outer edges. w = 1 is cent1B:6bins. The score of
a bin is -(H + sigma * c_b); the continuous score (w -> 0) is -(H + sigma * T) = -s. Random-offset control:
for w <= 1, the same edges shifted by an offset drawn uniformly from (0, w), 20 seeded offsets.

Kinds and their pairs (cell keys as claim1's, (item, hyp_key, hypothesis variant, utterance variant)):
- para1, para2: the original turn (Phase 2 human score) against the Phase 2 urewrite score.
- typo1, typo2, fill1, fill2: the co-batched original (orig:<kind>) against the unit (uperturb).
- hrewording: claim1.posterior's draws, 50 per item, each class's hypothesis text drawn from its original
  and accepted rewordings, with claim1's own seed (20261124), so w = 1 reproduces cent1B:6bins.

Flip rate: the top hypothesis is a uniform distribution over the top set; a flip is the total-variation
distance between that distribution before and after the edit (the 0/1 flip when there is no tie). The
existing definition (first maximum, as claim1 and wk_analyze take it) is reported next to it.
"""

from __future__ import annotations

import bisect
import math
import random
import statistics
from pathlib import Path

from robust_likelihood.multiwoz.claim1 import H_KINDS, ORIGINAL, POSTERIOR_DRAWS, ItemBoot, posterior_classes
from robust_likelihood.multiwoz.wk_student_eval import top1_credit

SEED = 20261215
REPLICATES = 2000
POSTERIOR_SEED = 20261124  # claim1.posterior's draws as wk_analyze ran them: part of the metric's definition
WIDTHS = (3.0, 2.0, 1.0, 0.5, 0.25, 0.1)
OFFSETS = 20
EDGE_LIMIT = 2.0
SMALL_SHIFT = 0.25
UTTERANCE_KINDS = ("para1", "para2", "typo1", "typo2", "fill1", "fill2")
CO_BATCHED = ("typo1", "typo2", "fill1", "fill2")
KINDS = UTTERANCE_KINDS + ("hrewording",)
DECOMPOSED = ("para1", "typo1", "hrewording")


def manifest_name(name: str) -> str:
    """metrics_x -> manifest_x; any other name gets a _manifest suffix, so the two files never collide."""
    return "manifest_" + name[len("metrics_"):] if name.startswith("metrics_") else f"{name}_manifest"


# ---------------------------------------------------------------- bins


def edges_for(width: float, offset: float = 0.0) -> list[float]:
    count = int(math.floor(EDGE_LIMIT / width + 1e-9))
    return [k * width + offset for k in range(-count, count + 1)]


def centres_for(edges: list[float], width: float) -> list[float]:
    inner = [(low + high) / 2 for low, high in zip(edges, edges[1:])]
    return [edges[0] - width / 2] + inner + [edges[-1] + width / 2]


def scheme(width: float, offset: float = 0.0) -> dict:
    edges = edges_for(width, offset)
    return {"width": width, "offset": offset, "edges": edges, "centres": centres_for(edges, width)}


def offsets_for(width: float, count: int = OFFSETS, seed: int = SEED) -> list[float]:
    rng = random.Random(f"{seed}:dec-binning:offsets:{width}")
    return [rng.uniform(0.0, width) for _ in range(count)]


def binned(t_of: dict, mean: float, spread: float, found: dict | None) -> tuple[dict, dict | None]:
    """Scores (and bins) of every cell; found None is the continuous score."""
    if found is None:
        return {key: -(mean + spread * t) for key, t in t_of.items()}, None
    edges, centres = found["edges"], found["centres"]
    bins = {key: bisect.bisect_right(edges, t) for key, t in t_of.items()}  # edges at or below T, as typv0.bin_index
    return {key: -(mean + spread * centres[b]) for key, b in bins.items()}, bins


# ---------------------------------------------------------------- flips


def top_set(values: list[float]) -> frozenset[int]:
    top = max(values)
    return frozenset(index for index, value in enumerate(values) if value == top)


def tv_flip(before: frozenset[int], after: frozenset[int]) -> float:
    """Total-variation distance between the uniform distributions over two top sets."""
    union = before | after
    return 0.5 * sum(abs((index in before) / len(before) - (index in after) / len(after)) for index in union)


def first_max(values: list[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


def category(before: frozenset[int], after: frozenset[int]) -> str:
    """tie: a tie formed or broken (the top sets overlap); edge: one top hypothesis before and after, another
    one; both: a tie before or after and disjoint top sets."""
    if len(before) == 1 and len(after) == 1:
        return "edge"
    return "tie" if before & after else "both"


def flip_events(scores: dict, t_of: dict, metas: dict, items: list[str], kind: str,
                seed: int = POSTERIOR_SEED, draws: int = POSTERIOR_DRAWS) -> list[dict]:
    """One event per item (utterance kinds) or per posterior draw (hrewording), weight 1 or 1/draws:
    the TV flip, the first-maximum flip, both top sets and the largest |Delta T| over the classes."""
    events = []
    for item in items:
        classes = posterior_classes(metas[item])
        if len(classes) < 2:
            continue
        if kind != "hrewording":
            uvar = f"orig:{kind}" if kind in CO_BATCHED else ORIGINAL
            before_keys = [(item, key, ORIGINAL, uvar) for key in classes]
            after_keys = [(item, key, ORIGINAL, kind) for key in classes]
            if not all(key in scores for key in before_keys + after_keys):
                continue
            chosen = [(before_keys, after_keys, 1.0)]
        else:
            variants = {key: [variant for variant in (ORIGINAL,) + H_KINDS if (item, key, variant, ORIGINAL) in scores]
                        for key in classes}
            if any(ORIGINAL not in found for found in variants.values()):
                continue
            before_keys = [(item, key, ORIGINAL, ORIGINAL) for key in classes]
            rng = random.Random(f"{seed}:{item}")  # claim1.posterior's draw sequence
            chosen = []
            for _ in range(draws):
                picked = [(item, key, rng.choice(variants[key]), ORIGINAL) for key in classes]
                chosen.append((before_keys, picked, 1.0 / draws))
        for before_keys, after_keys, weight in chosen:
            before = [scores[key] for key in before_keys]
            after = [scores[key] for key in after_keys]
            top0, top1 = top_set(before), top_set(after)
            shift = max(abs(t_of[b] - t_of[a]) for b, a in zip(before_keys, after_keys))
            events.append({"item_id": item, "weight": weight, "tv": tv_flip(top0, top1),
                           "flip01": float(first_max(before) != first_max(after)), "before": top0, "after": top1,
                           "max_abs_dt": shift})
    return events


def per_item(events: list[dict], field: str) -> tuple[list[str], list[float]]:
    sums: dict[str, float] = {}
    weights: dict[str, float] = {}
    for event in events:
        sums[event["item_id"]] = sums.get(event["item_id"], 0.0) + event["weight"] * event[field]
        weights[event["item_id"]] = weights.get(event["item_id"], 0.0) + event["weight"]
    ids = sorted(sums)
    return ids, [sums[item] / weights[item] for item in ids]


def decomposition(events: list[dict]) -> dict:
    """Shares of the flip mass (TV-weighted) by category, and the share from shifts under SMALL_SHIFT in T."""
    total = sum(event["weight"] * event["tv"] for event in events)
    flips = [event for event in events if event["tv"] > 0]
    found = {"flip_mass": total, "flip_events": sum(event["weight"] for event in flips)}
    for name in ("tie", "edge", "both"):
        mass = sum(event["weight"] * event["tv"] for event in flips if category(event["before"], event["after"]) == name)
        found[name] = mass / total if total else None
    small = sum(event["weight"] * event["tv"] for event in flips if event["max_abs_dt"] < SMALL_SHIFT)
    found["small_shift"] = small / total if total else None
    count = sum(event["weight"] for event in flips)
    found["small_shift_by_count"] = (sum(event["weight"] for event in flips if event["max_abs_dt"] < SMALL_SHIFT)
                                     / count if count else None)
    return found


# ---------------------------------------------------------------- pairs, accuracy, edges


def kind_pairs(t_of: dict, kind: str) -> list[tuple[tuple, tuple]]:
    """(before, after) cell keys of every hypothesis pair a kind changes."""
    found = []
    for key in t_of:
        item, hyp, hvar, uvar = key
        if kind == "hrewording":
            if hvar in H_KINDS and uvar == ORIGINAL and (item, hyp, ORIGINAL, ORIGINAL) in t_of:
                found.append(((item, hyp, ORIGINAL, ORIGINAL), key))
        elif hvar == ORIGINAL and uvar == kind:
            before = (item, hyp, ORIGINAL, f"orig:{kind}" if kind in CO_BATCHED else ORIGINAL)
            if before in t_of:
                found.append((before, key))
    return sorted(found)


def accuracy(scores: dict, metas: dict, items: list[str]) -> dict:
    """Mean log P(G), top-1 with 1/k credit for a k-way tie, and the share of items whose top set ties, clean pairs."""
    ids, log_p, top1, tied = [], [], [], []
    for item in items:
        classes = posterior_classes(metas[item])
        values = [scores.get((item, key, ORIGINAL, ORIGINAL)) for key in classes]
        if len(classes) < 2 or None in values:
            continue
        top = max(values)
        weights = [math.exp(value - top) for value in values]
        ids.append(item)
        log_p.append(math.log(max(weights[0] / sum(weights), 1e-300)))
        top1.append(top1_credit(values))
        tied.append(float(len(top_set(values)) >= 2))
    return {"ids": ids, "log_p": log_p, "top1": top1, "tied": tied}


def edge_probability(low: float, high: float, width: float, edges: list[float]) -> float:
    """P(some edge of the shifted set lies in (low, high]) for an offset uniform on (0, width): the exact
    random-offset expectation with this finite set of edges."""
    if high <= low:
        return 0.0
    intervals = []
    for edge in edges:
        start, end = max(low - edge, 0.0), min(high - edge, width)
        if end > start:
            intervals.append((start, end))
    intervals.sort()
    covered, reach = 0.0, 0.0
    for start, end in intervals:
        start = max(start, reach)
        if end > start:
            covered += end - start
            reach = end
    return covered / width


# ---------------------------------------------------------------- the sweep


def sweep(t_of: dict, mean: float, spread: float, metas: dict, items: list[str], boot: ItemBoot,
          kinds: tuple[str, ...] = KINDS, widths: tuple[float, ...] = WIDTHS, offsets: int = OFFSETS,
          seed: int = SEED) -> dict:
    """Every metric of A1 for one reference: per width (and the continuous score), per kind."""
    pairs = {kind: kind_pairs(t_of, kind) for kind in kinds}
    result: dict = {"H": mean, "sigma": spread, "pairs": {kind: len(found) for kind, found in pairs.items()},
                    "widths": {}}

    def evaluate(found: dict | None, full: bool) -> dict:
        scores, bins = binned(t_of, mean, spread, found)
        acc = accuracy(scores, metas, items)
        block = {"accuracy": {"mean_log_p_goal": boot.mean(acc["ids"], acc["log_p"]) if full
                              else statistics.fmean(acc["log_p"]),
                              "top1": boot.mean(acc["ids"], acc["top1"]) if full else statistics.fmean(acc["top1"]),
                              "tie_share": boot.mean(acc["ids"], acc["tied"]) if full else statistics.fmean(acc["tied"])},
                 "kinds": {}}
        if found is not None:
            originals = [b for (item, _, hvar, uvar), b in bins.items() if hvar == uvar == ORIGINAL]
            block["occupancy"] = [originals.count(index) / len(originals) for index in range(len(found["edges"]) + 1)]
        for kind in kinds:
            events = flip_events(scores, t_of, metas, items, kind)
            entry: dict = {}
            for field, name in (("tv", "flip"), ("flip01", "flip_first_max")):
                ids, values = per_item(events, field)
                entry[name] = boot.mean(ids, values) if full else (statistics.fmean(values) if values else None)
            if bins is not None:
                mine = pairs[kind]
                ids = [before[0] for before, _ in mine]
                same = [float(bins[before] == bins[after]) for before, after in mine]
                entry["bin_agreement"] = boot.mean(ids, same) if full else (statistics.fmean(same) if same else None)
            if full and found is not None and found["width"] == 1.0 and found["offset"] == 0.0 and kind in DECOMPOSED:
                entry["decomposition"] = decomposition(events)
            if full and found is None and kind in DECOMPOSED:
                entry["decomposition"] = decomposition(events)
            block["kinds"][kind] = entry
        return block

    result["continuous"] = evaluate(None, True)
    for width in widths:
        found = scheme(width)
        block = {"edges": found["edges"], "centres": found["centres"], "fixed": evaluate(found, True)}
        if width <= 1.0 and offsets:
            draws = offsets_for(width, offsets, seed)
            runs = [evaluate(scheme(width, offset), False) for offset in draws]
            block["offsets"] = {"values": draws, "summary": summarize_offsets(runs, kinds)}
            block["edge_check"] = edge_check(t_of, pairs, width, draws)
        result["widths"][str(width)] = block
    return result


def summarize_offsets(runs: list[dict], kinds: tuple[str, ...]) -> dict:
    """Mean and SD over the offsets of every point estimate."""
    def spread(values):
        values = [value for value in values if value is not None]
        return {"mean": statistics.fmean(values) if values else None,
                "sd": statistics.stdev(values) if len(values) > 1 else None}

    found = {"accuracy": {name: spread([run["accuracy"][name] for run in runs])
                          for name in ("mean_log_p_goal", "top1", "tie_share")}, "kinds": {}}
    for kind in kinds:
        found["kinds"][kind] = {name: spread([run["kinds"][kind].get(name) for run in runs])
                                for name in ("flip", "flip_first_max", "bin_agreement")}
    return found


def edge_check(t_of: dict, pairs: dict, width: float, offsets: list[float]) -> dict:
    """Bin-change rate per kind: the plan's prediction mean min(1, |Delta T| / w), the exact expectation with
    the finite set of shifted edges, and the observed rate (fixed edges, and the mean over the offsets)."""
    found = {}
    base = edges_for(width)
    for kind, mine in pairs.items():
        if not mine:
            continue
        predicted = statistics.fmean(min(1.0, abs(t_of[after] - t_of[before]) / width) for before, after in mine)
        exact = statistics.fmean(edge_probability(min(t_of[before], t_of[after]), max(t_of[before], t_of[after]),
                                                  width, base) for before, after in mine)

        def observed(edges):
            return statistics.fmean(float(bisect.bisect_right(edges, t_of[before]) != bisect.bisect_right(edges, t_of[after]))
                                    for before, after in mine)

        shifted = [observed(edges_for(width, offset)) for offset in offsets]
        found[kind] = {"predicted": predicted, "exact_finite_edges": exact, "observed_fixed": observed(base),
                       "observed_offsets": statistics.fmean(shifted),
                       "gap_points": 100 * (statistics.fmean(shifted) - predicted)}
    return found


# ---------------------------------------------------------------- inputs


def teacher_t(root: Path, phase2: Path, uperturb: Path, derived: Path | None = None) -> tuple[dict, float, float, object]:
    """T under cent1B (reference broad|impl) of every cell the sweep reads, with H, sigma and the typv0 Inputs."""
    from robust_likelihood.multiwoz.typv0 import Inputs, pool_weights
    from robust_likelihood.multiwoz.wk_analyze import perturb_cells
    from robust_likelihood.multiwoz.wk_quantile import pooled_t
    from robust_likelihood.storage import read_jsonl

    inputs = Inputs(root, phase2, [phase2], derived, model_key="qwen3_base")
    _, mean, spread = pooled_t(inputs, "cent", pool_weights(inputs.probe, "uniform"))
    cells = inputs.cells + perturb_cells(read_jsonl(uperturb / "uperturb.jsonl"))
    return {cell["key"]: (cell["cent"] - mean) / spread for cell in cells}, mean, spread, inputs


def reproduction(result: dict, abc: dict) -> dict:
    """w = 1 against last week's cent1B:6bins numbers for qwen3_base·F (metrics_abc.json): they must match."""
    model = abc.get("models", {}).get("qwen3_base|F", {})
    fixed = result["widths"]["1.0"]["fixed"]
    rows = []

    def check(name, mine, theirs):
        rows.append({"metric": name, "this": mine, "metrics_abc": theirs,
                     "match": theirs is not None and abs(mine - theirs) < 1e-12})

    part_c = model.get("part_c", {}).get("cent1B:6bins", {})
    for kind in ("para1", "para2"):
        check(f"{kind} bin agreement", fixed["kinds"][kind]["bin_agreement"]["mean"],
              part_c.get("agreement", {}).get(kind, {}).get("mean"))
    for kind in CO_BATCHED:
        theirs = model.get("typicality", {}).get("cent1B:6bins", {}).get(kind, {}).get("bin_change", {}).get("mean")
        check(f"{kind} bin change", 1 - fixed["kinds"][kind]["bin_agreement"]["mean"], theirs)
    theirs = model.get("part_b", {}).get("cent1B:6bins", {}).get("posterior", {}).get("argmax_flip_rate", {}).get("mean")
    check("hypothesis rewording argmax flip (first maximum)", fixed["kinds"]["hrewording"]["flip_first_max"]["mean"], theirs)
    for index, value in enumerate(part_c.get("occupancy", [])):
        check(f"occupancy bin {index}", fixed["occupancy"][index], value)
    return {"rows": rows, "all_match": bool(rows) and all(row["match"] for row in rows)}


def reference_t(root: Path, runs: list[Path], phase2: Path, uperturb: Path, ref: str,
                derived: Path | None = None) -> tuple[dict, float, float, object, Path | None]:
    """T under another reference (Part F: all) over B3's cells, with that reference's H and sigma
    (dec_refs.reference_stats), the typv0 Inputs, and the refscore run it read (None for none)."""
    from robust_likelihood.multiwoz.dec_refs import RefInputs, dec_ref_runs, reference_stats, t_values

    refscores = dec_ref_runs(runs).get("qwen3_base|F", {}).get("refscore", {})
    if ref not in ("none",) and ref not in refscores:
        raise ValueError(f"no finished refscore run for qwen3_base|F scored {ref}")
    data = RefInputs(root, phase2, uperturb, {ref: refscores[ref]} if ref in refscores else {}, derived, wanted=[ref])
    stats = reference_stats(data.samples, ref)
    return t_values(data.cells, ref, stats), stats["H"], stats["sigma"], data.inputs, refscores.get(ref)


def run_dec_binning(root: Path, *, runs: list[Path], out: Path, derived: Path | None = None,
                    ref: str | None = None, name: str = "metrics_a1") -> dict:
    """A1's sweep under cent1B's reference (broad|impl), or under ref (Part F: all), to <name>.json."""
    import time
    from datetime import datetime, timezone

    from robust_likelihood.multiwoz.claim1 import item_meta
    from robust_likelihood.multiwoz.jev_run import git_state
    from robust_likelihood.multiwoz.sim_analyze import discover
    from robust_likelihood.multiwoz.wk_analyze import discover_week
    from robust_likelihood.storage import read_json, write_json

    clock = time.monotonic()
    phase2 = discover(runs)["qwen3_base|F"]
    uperturb = discover_week(runs)["qwen3_base|F"]["uperturb"]
    other = ref not in (None, "broad")
    refscore = None
    if other:
        t_of, mean, spread, inputs, refscore = reference_t(root, runs, phase2, uperturb, ref, derived)
    else:
        t_of, mean, spread, inputs = teacher_t(root, phase2, uperturb, derived)
    metas = item_meta(inputs.items, inputs.probe)
    items = sorted(inputs.clean)
    result = sweep(t_of, mean, spread, metas, items, ItemBoot(items, REPLICATES, SEED))
    result["ref"] = ref or "broad"
    abc_path = root / "docs" / "week_nov24_results" / "metrics_abc.json"
    # The reproduction of last week's numbers and P-A1..P-A3 belong to broad (cent1B) alone.
    result["reproduction"] = reproduction(result, read_json(abc_path)) if abc_path.exists() and not other else None
    result["predictions"] = [] if other else predictions(result)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"{name}.json", result)
    manifest = {"kind": "dec-binning", "git": git_state(root), "ref": ref or "broad",
                "inputs": {"phase2": phase2.as_posix(), "uperturb": uperturb.as_posix(),
                           **({"refscore": Path(refscore).as_posix()} if refscore else {})},
                "bootstrap": {"replicates": REPLICATES, "seed": SEED}, "posterior_draw_seed": POSTERIOR_SEED,
                "offsets": {"count": OFFSETS, "seed": SEED}, "widths": list(WIDTHS),
                "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "elapsed_seconds": round(time.monotonic() - clock, 1)}
    write_json(out / f"{manifest_name(name)}.json", manifest)
    return {"out": str(out), "reproduction_all_match": result["reproduction"] and result["reproduction"]["all_match"],
            "predictions": [{key: row[key] for key in ("id", "pass")} for row in result["predictions"]],
            "elapsed_seconds": manifest["elapsed_seconds"]}


def predictions(result: dict) -> list[dict]:
    """P-A1 to P-A3 [Frozen in the plan]."""
    found = []
    cont = result["continuous"]
    rows = {}
    dominated = False
    for kind in ("para1", "hrewording"):
        mine = {}
        flip0 = cont["kinds"][kind]["flip"]["mean"]
        acc0 = cont["accuracy"]["mean_log_p_goal"]["mean"]
        for width, block in result["widths"].items():
            fixed = block["fixed"]
            flip, acc = fixed["kinds"][kind]["flip"]["mean"], fixed["accuracy"]["mean_log_p_goal"]["mean"]
            wins = flip < flip0 and acc > acc0
            dominated = dominated or wins
            mine[width] = {"flip": flip, "mean_log_p_goal": acc, "dominates_continuous": wins}
        rows[kind] = {"continuous": {"flip": flip0, "mean_log_p_goal": acc0}, "widths": mine}
    found.append({"id": "P-A1", "statement": "under para1 and hypothesis rewording, no binned w has both a lower flip "
                  "rate and a higher mean log P(G) than the continuous score", "value": rows, "pass": not dominated})
    gaps = {}
    for width, block in result["widths"].items():
        if "edge_check" in block:
            gaps[width] = {kind: entry["gap_points"] for kind, entry in block["edge_check"].items()}
    found.append({"id": "P-A2", "statement": "for w <= 1, the observed bin-change rate (random offsets) is within 3 "
                  "points of the edge-crossing prediction min(1, |Delta T|/w)", "value": gaps,
                  "pass": bool(gaps) and all(abs(gap) <= 3 for block in gaps.values() for gap in block.values())})
    share = result["widths"]["1.0"]["fixed"]["kinds"]["para1"]["decomposition"]["small_shift"]
    found.append({"id": "P-A3", "statement": "at w = 1, at least half of para1 flips (TV-weighted) come from shifts "
                  "under 0.25 in T for every hypothesis", "value": share, "pass": share is not None and share >= 0.5})
    return found
