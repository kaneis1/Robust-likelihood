"""Week of 4 Jan, Part A1-A4 and A6 (docs/week_jan04_plan.md): items, hypotheses, few-shot examples, the
typo1 and fill1 units and the negation units of hotel, train and taxi (CPU).

Items [Frozen, A2], restaurant's clean rule per domain: SNG dialogues whose goal has only that domain, no name,
no fail_info, at least 2 constrained slots of the registry's (hotel's type is not used), first user turn.
Slot status and match follow corpus.turn_status and slot_match with the domain's 2.2 state names; values
compare after domains.normalize_value ('free' is yes, times HH:MM). Mismatched items are kept.
hotel uses all its items; train 235 drawn from its items; taxi 235 drawn from those left after its few-shot
examples. Draws: random.Random(f"20270104:<domain>:items").sample of the sorted ids.

Few-shot [A4], 8 per domain, seed 20270104: hotel and train from train-split MUL/PMUL first user turns that
open only the domain (sim.fewshot_candidates's rule with the domain's slots: a clean goal of the allowed
sizes, no dontcare, named values matching the goal, unconstrained slots omitted); hotel 4 two-slot and 4
three-slot, train 8 four-slot; taxi 8 of its own train-split items, removed from the probe. At least two
must omit a constrained slot: a draw that fails is redrawn with the attempt number in the seed.

Units: typo1 (one word of 4+ letters that is not a protected word: negations, pool values, days, slot
words; multiwoz.perturb's ops and lexicon) and fill1 (the turn and perturb's thanks sentence), each kept if
its text changed and the domain's slot tuple is unchanged. Restaurant's units are its own perturbations.

Negation units [A6], B2's design per omitted slot X with a negation template: X drawn from the slot's pool
without the gold value (a train or taxi place also without the other end's value; a train place never
Cambridge when the other end is Cambridge); hypotheses B (named slots), B+X and B+Y for the other values
(at most 6, drawn as B2 draws food). Parking and internet: X is yes, a unit only when the goal is not yes,
and the contrast is B itself.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from robust_likelihood.multiwoz import perturb as mw
from robust_likelihood.multiwoz.corpus import (
    dialogue_key,
    is_restaurant_turn,
    load_goals,
    restaurant_state,
    slot_match,
    slot_values,
    turn_status,
)
from robust_likelihood.multiwoz.dec_negation import extend
from robust_likelihood.multiwoz.domains import (
    DOMAIN_NAMES_ALL,
    PLACE_SLOTS,
    SEED,
    DomainExtractor,
    _stars,
    base,
    get,
    item_hypotheses,
    normalize_value,
    protected_words,
    value_pools,
)
from robust_likelihood.multiwoz.reference import a_rate, b_rate, log_ratios
from robust_likelihood.storage import read_json, read_jsonl, write_json, write_jsonl

PROBE_ITEMS = {"hotel": None, "train": 235, "taxi": 235}
FEWSHOT = 8
MIN_OMITTING = 2
NEG_OTHERS = 6
SIZE_REFERENCE = ("hotel",)   # plan A5: size_kept for hotel only
DOMAINS_DIR = "domains"
APPENDIX_A = {
    "clean_items": {"hotel": 233, "train": 345, "taxi": 434},
    "hotel_by_n_constrained": {"2": 52, "3": 144, "4": 37},
    "mismatched_named_slot": {"hotel": 3, "train": 20, "taxi": 56},
    "names_one_omits_another": {"hotel": 200, "train": 311, "taxi": 373},
    "fewshot_candidates": {"hotel": 309, "train": 1101, "taxi": 0},
    "train_stations": 13, "days": 7, "taxi_places": 230,
}


def domain_dir(derived: Path, name: str) -> Path:
    return derived / DOMAINS_DIR / name


# ---------------------------------------------------------------- corpus


def load_turns(raw: Path, service: str) -> dict[str, dict]:
    """Every 2.2 dialogue: its split and its turns with the service's state."""
    found = {}
    for path in sorted((raw / "MultiWOZ_2.2").glob("*/dialogues_*.json")):
        for dialogue in json.loads(path.read_text(encoding="utf-8")):
            found[dialogue_key(dialogue["dialogue_id"])] = {
                "split": path.parent.name,
                "turns": [{"speaker": turn["speaker"], "utterance": turn["utterance"], "frames": turn["frames"],
                           "state": restaurant_state(turn, service)} for turn in dialogue["turns"]],
            }
    return found


def first_goal(goal: dict, name: str) -> dict:
    part = goal.get(name) or {}
    merged = dict(part.get("info") or {})
    merged.update(part.get("fail_info") or {})
    return merged


def constrained_of(name: str, g_first: dict) -> list[str]:
    return [slot for slot in get(name).slots if g_first.get(slot) not in (None, "dontcare")]


def same_value(slot: str, goal_value: str, values: list[str]) -> bool:
    return normalize_value(slot, goal_value) in {normalize_value(slot, value) for value in values}


def read_turn(name: str, g_first: dict, state: dict | None) -> dict:
    domain = get(name)
    constrained = constrained_of(name, g_first)
    status = turn_status(state, None, domain.slots, name)
    values = {slot: slot_values(state, slot, name) for slot in domain.slots}
    match = slot_match(g_first, constrained, status, values, domain.slots, same_value)
    return {"constrained": constrained, "status": status, "values": values, "match": match}


def select_items(name: str, goals: dict[str, dict], dialogues: dict[str, dict]) -> tuple[list[dict], dict]:
    """The domain's clean items (plan A2) and their counts."""
    counts = Counter()
    items = []
    for item_id in sorted(goals):
        goal = goals[item_id]["goal"]
        if not goal.get(name) or any(goal.get(other) for other in DOMAIN_NAMES_ALL if other != name):
            continue
        if not item_id.startswith("SNG"):
            continue
        counts["sng_only"] += 1
        if goal[name].get("fail_info"):
            counts["fail_info"] += 1
            continue
        g_first = first_goal(goal, name)
        if "name" in g_first:
            counts["name"] += 1
            continue
        if len(constrained_of(name, g_first)) < 2:
            counts["under_two_constrained"] += 1
            continue
        if item_id not in dialogues:
            counts["missing_in_v22"] += 1
            continue
        first = dialogues[item_id]["turns"][0]
        if first["speaker"] != "USER":
            counts["turn0_not_user"] += 1
            continue
        read = read_turn(name, g_first, first["state"])
        items.append({
            "item_id": item_id, "domain": name, "set": "clean", "split": dialogues[item_id]["split"],
            "utterance": first["utterance"],
            "goal": {slot: normalize_value(slot, g_first[slot]) for slot in read["constrained"]},
            "n_constrained": len(read["constrained"]), "slot_status": read["status"], "slot_match": read["match"],
            "turn0_values": read["values"], "mismatch": any(value is False for value in read["match"].values()),
        })
    summary = {
        "counts": dict(counts), "clean": len(items),
        "by_n_constrained": dict(sorted(Counter(str(item["n_constrained"]) for item in items).items())),
        "mismatched_named_slot": sum(item["mismatch"] for item in items),
        "names_one_omits_another": sum(
            any(item["slot_status"][slot] == "named" for slot in item["goal"])
            and any(item["slot_status"][slot] == "omitted" for slot in item["goal"]) for item in items),
        "by_split": dict(Counter(item["split"] for item in items)),
        "turn0_table": {slot: dict(Counter(item["slot_status"][slot] for item in items if slot in item["goal"]))
                        for slot in get(name).slots},
    }
    return items, summary


# ---------------------------------------------------------------- few-shot


def opens_only(turn: dict, name: str) -> bool:
    state = restaurant_state(turn, name)
    if not state or (state.get("active_intent", "NONE") == "NONE" and not state.get("slot_values")):
        return False
    others = [frame for frame in turn["frames"] if frame["service"] != name]
    return not any(frame["state"]["active_intent"] != "NONE" or frame["state"]["slot_values"] for frame in others)


def fewshot_candidates(name: str, goals: dict[str, dict], dialogues: dict[str, dict], items: list[dict]) -> list[dict]:
    domain = get(name)
    if domain.fewshot == "items":
        return [{"dialogue_id": item["item_id"], "n_constrained": item["n_constrained"],
                 "status": {slot: item["slot_status"][slot] for slot in item["goal"]},
                 "H": base(name, item["goal"]), "U": " ".join(item["utterance"].split())}
                for item in items if item["split"] == "train"]
    found = []
    for key in sorted(dialogues):
        record = dialogues[key]
        if record["split"] != "train" or not key.startswith(("MUL", "PMUL")) or key not in goals:
            continue
        turn = record["turns"][0]
        if turn["speaker"] != "USER" or not opens_only(turn, name):
            continue
        goal = goals[key]["goal"]
        if not goal.get(name) or goal[name].get("fail_info"):
            continue
        g_first = first_goal(goal, name)
        if "name" in g_first:
            continue
        read = read_turn(name, g_first, turn["state"])
        constrained, status = read["constrained"], read["status"]
        if len(constrained) not in domain.fewshot_sizes:
            continue
        if any(status[slot] == "dontcare" for slot in constrained) or any(
                status[slot] == "named" and not read["match"][slot] for slot in constrained):
            continue
        if any(status[slot] != "omitted" for slot in domain.slots if slot not in constrained):
            continue
        values = {slot: normalize_value(slot, g_first[slot]) for slot in constrained}
        found.append({"dialogue_id": key, "n_constrained": len(constrained),
                      "status": {slot: status[slot] for slot in constrained}, "H": base(name, values),
                      "U": " ".join(turn["utterance"].split())})
    return found


def select_fewshot(name: str, candidates: list[dict], seed: int = SEED, count: int = FEWSHOT) -> tuple[list[dict], int]:
    """(examples, attempt): sim.select_fewshot's draw (balanced 2/3 slots where the domain asks), redrawn
    until at least MIN_OMITTING examples omit a constrained slot."""
    domain = get(name)
    candidates = sorted(candidates, key=lambda found: found["dialogue_id"])
    for attempt in range(100):
        rng = random.Random(f"{seed}:{name}:fewshot:{attempt}")
        if domain.balance:
            two = [found for found in candidates if found["n_constrained"] == 2]
            three = [found for found in candidates if found["n_constrained"] == 3]
            chosen = rng.sample(two, count // 2) + rng.sample(three, count - count // 2)
        else:
            chosen = rng.sample(candidates, count)
        rng.shuffle(chosen)
        if sum("omitted" in found["status"].values() for found in chosen) >= MIN_OMITTING:
            return chosen, attempt
    raise ValueError(f"{name}: no draw of {count} examples has {MIN_OMITTING} that omit a slot")


# ---------------------------------------------------------------- units


def perturbation_units(name: str, items: list[dict], pools: dict[str, list[str]], lexicon: frozenset[str],
                       seed: int = SEED) -> list[dict]:
    """typo1 and fill1 of every item's turn, with the slot tuple before and after."""
    extractor = DomainExtractor(name, pools)
    protected = protected_words(name, pools)
    units = []
    for item in items:
        utterance = item["utterance"]
        before = extractor.extract(utterance)
        candidates = mw.typo_candidates(utterance, None, protected)
        order = candidates[:]
        random.Random(mw.unit_seed(seed, item["item_id"], "typo")).shuffle(order)
        rewrites = {}
        if order:
            rewrites["typo1"], _ = mw.edit_words(utterance, order[:1], random.Random(mw.unit_seed(seed, item["item_id"], "ops")),
                                                 lexicon)
        thanks = random.Random(mw.unit_seed(seed, item["item_id"], "fill")).choice(mw.THANKS)
        rewrites["fill1"] = f"{utterance.strip()} {thanks}"
        for kind, text in rewrites.items():
            after = extractor.extract(text)
            units.append({"unit_id": f"{item['item_id']}|{kind}", "item_id": item["item_id"], "kind": kind,
                          "original": utterance, "rewrite": text, "available": len(candidates),
                          "valid": text != utterance and after == before})
    return units


def negation_units(name: str, items: list[dict], pools: dict[str, list[str]], seed: int = SEED) -> list[dict]:
    templates = get(name).negation
    slots = get(name).slots
    units = []
    for item in sorted(items, key=lambda found: found["item_id"]):
        status = item["slot_status"]
        named = {slot: item["goal"].get(slot) or normalize_value(slot, item["turn0_values"][slot][0])
                 for slot in slots if status.get(slot) == "named"}
        for slot in slots:
            if slot not in templates or status.get(slot) != "omitted":
                continue
            gold = item["goal"].get(slot)
            rng = random.Random(f"{seed}:neg:{item['item_id']}:{slot}")
            if slot in ("parking", "internet"):
                if gold == "yes":
                    continue
                value, others = "yes", []
            else:
                pool = [found for found in pools[slot] if found != gold]
                if slot in PLACE_SLOTS:
                    other_end = named.get("destination" if slot == "departure" else "departure") or \
                        item["goal"].get("destination" if slot == "departure" else "departure")
                    pool = [found for found in pool if found != other_end]
                    if name == "train" and other_end == "cambridge":
                        pool = [found for found in pool if found != "cambridge"]
                if not pool:
                    continue
                value = rng.choice(pool)
                others = [found for found in pool if found != value]
                if len(others) > NEG_OTHERS:
                    others = rng.sample(others, NEG_OTHERS)
                    if gold is not None and gold not in others and gold != value:
                        others[-1] = gold
            shown = {"stars": _stars(value), "day": value.capitalize()}.get(slot, value)
            variants = {"clean": item["utterance"]}
            for variant, template in templates[slot].items():
                variants[variant] = extend(item["utterance"], template.format(x=shown))
            hypotheses = [{"key": "B", "values": dict(named), "text": base(name, named)},
                          {"key": "X", "values": {**named, slot: value}, "text": base(name, {**named, slot: value})}]
            hypotheses += [{"key": f"Y:{other}", "values": {**named, slot: other}, "text": base(name, {**named, slot: other})}
                           for other in others]
            units.append({"unit_id": f"{item['item_id']}|neg:{slot}", "item_id": item["item_id"], "slot": slot,
                          "value": value, "shown": shown, "gold": gold, "named": sorted(named),
                          "contrast": "Y" if others else "B", "variants": variants, "hypotheses": hypotheses})
    return units


# ---------------------------------------------------------------- the size reference (hotel, A5)


def first_service_turn(turns: list[dict], name: str) -> tuple[int, dict, dict | None] | None:
    """corpus.first_restaurant_turn for any service: index, turn and previous USER state of its first turn."""
    previous = None
    for index, turn in enumerate(turns):
        if turn["speaker"] != "USER":
            continue
        if is_restaurant_turn(turn["state"]):
            return index, turn, previous
        previous = turn["state"] or {}
    return None


def size_reference(name: str, goals: dict[str, dict], dialogues: dict[str, dict], items: list[dict],
                   smoothing: float) -> dict:
    """Restaurant's primary reference for another domain: a_X from the clean items' turns (named / constrained),
    b_X from the first turn about the domain of every dialogue with a slot-based goal for it, any prefix
    ((named + s) / (n + 2s) among goals without a preference about X: absent or dontcare)."""
    slots = get(name).slots
    pooled = Counter()
    rows = []
    for key in sorted(goals):
        goal = goals[key]["goal"]
        if not goal.get(name):
            continue
        g_first = first_goal(goal, name)
        if "name" in g_first:
            continue
        pooled["slot_based_goal"] += 1
        if key not in dialogues:
            pooled["missing_in_v22"] += 1
            continue
        first = first_service_turn(dialogues[key]["turns"], name)
        if first is None:
            pooled["no_turn"] += 1
            continue
        index, turn, previous = first
        rows.append({"constrained": constrained_of(name, g_first),
                     "status": turn_status(turn["state"], previous if index else None, slots, name)})
    pooled["population"] = len(rows)
    found = {"a_from": "clean items, turn 0", "b_from": f"first {name} turn of every slot-based {name} goal",
             "b_smoothing": smoothing, "pooled_counts": dict(pooled), "slots": {}}
    for slot in slots:
        constrained = [item for item in items if slot in item["goal"]]
        named = sum(item["slot_status"][slot] == "named" for item in constrained)
        no_pref = [row for row in rows if slot not in row["constrained"]]
        no_pref_named = sum(row["status"][slot] == "named" for row in no_pref)
        a = a_rate(named, len(constrained))
        b = b_rate(no_pref_named, len(no_pref), smoothing)
        found["slots"][slot] = {"named_count": named, "constrained": len(constrained), "no_pref_named": no_pref_named,
                                "no_pref": len(no_pref), "a": a, "b": b, **log_ratios(a, b)}
    return found


# ---------------------------------------------------------------- the build


def draw_items(name: str, items: list[dict], excluded: set[str], seed: int = SEED) -> list[dict]:
    pool = sorted((item for item in items if item["item_id"] not in excluded), key=lambda item: item["item_id"])
    size = PROBE_ITEMS[name]
    if size is None or size >= len(pool):
        return pool
    chosen = set(item["item_id"] for item in random.Random(f"{seed}:{name}:items").sample(pool, size))
    return [item for item in pool if item["item_id"] in chosen]


def check_texts(probe: list[dict]) -> dict:
    """Every hypothesis text of an item is distinct (plan A3: a different text for every removed slot)."""
    by_item: dict[str, list[str]] = {}
    for row in probe:
        by_item.setdefault(row["item_id"], []).append(row["text"])
    duplicated = sorted(item for item, texts in by_item.items() if len(texts) != len(set(texts)))
    return {"items": len(by_item), "items_with_a_repeated_text": duplicated}


def build_domain(name: str, goals: dict[str, dict], raw: Path, lexicon: frozenset[str], seed: int = SEED,
                 smoothing: float = 0.5) -> dict:
    dialogues = load_turns(raw, name)
    pools = value_pools(name, goals)
    items, summary = select_items(name, goals, dialogues)
    candidates = fewshot_candidates(name, goals, dialogues, items)
    examples, attempt = select_fewshot(name, candidates, seed)
    excluded = {found["dialogue_id"] for found in examples} if get(name).fewshot == "items" else set()
    probe_items = draw_items(name, items, excluded, seed)
    probe = [{"item_id": item["item_id"], "domain": name, "set": "clean", "utterance": item["utterance"], **row}
             for item in probe_items for row in item_hypotheses(name, item, pools)]
    units = perturbation_units(name, probe_items, pools, lexicon, seed)
    neg = negation_units(name, probe_items, pools, seed)
    built = {"pools": pools, "items_all": items, "items": probe_items, "probe": probe, "units": units, "neg": neg,
             "fewshot": {"seed": seed, "attempt": attempt, "candidates": len(candidates), "examples": examples,
                         "rule": get(name).fewshot}, "summary": summary}
    if name in SIZE_REFERENCE:
        built["reference"] = size_reference(name, goals, dialogues, items, smoothing)
    return built


def run_domain_build(root: Path, names: list[str], *, raw: Path | None = None, derived: Path | None = None) -> dict:
    from robust_likelihood.multiwoz import DERIVED_DIR, RAW_DIR, load_config

    raw = raw or root / RAW_DIR
    derived = derived or root / DERIVED_DIR
    smoothing = float(load_config(root)["reference"]["b_smoothing"])
    goals = load_goals(raw)
    lexicon = mw.load_lexicon(derived)
    report = {}
    for name in names:
        if name == "restaurant":
            report[name] = restaurant_files(root, derived)
            continue
        built = build_domain(name, goals, raw, lexicon, smoothing=smoothing)
        out = domain_dir(derived, name)
        write_jsonl(out / "items_all.jsonl", built["items_all"])
        write_jsonl(out / "items.jsonl", built["items"])
        write_jsonl(out / "probe.jsonl", built["probe"])
        write_jsonl(out / "units.jsonl", built["units"])
        write_jsonl(out / "neg_units.jsonl", built["neg"])
        write_json(out / "fewshot.json", built["fewshot"])
        write_json(out / "pools.json", built["pools"])
        if "reference" in built:
            write_json(out / "reference.json", built["reference"])
        probe_items = built["items"]
        summary = built["summary"] | {
            "probe_items": len(probe_items),
            "probe_rows": len(built["probe"]),
            "probe_by_hyp_type": dict(Counter(row["hyp_type"].split(":")[0] if row["hyp_type"].startswith("minus")
                                              else row["hyp_type"] for row in built["probe"])),
            "probe_mismatched": sum(item["mismatch"] for item in probe_items),
            "distinct_texts": len({row["text"] for row in built["probe"]}),
            "texts": check_texts(built["probe"]),
            "fewshot": {"candidates": built["fewshot"]["candidates"], "attempt": built["fewshot"]["attempt"],
                        "examples": [(found["dialogue_id"], found["n_constrained"], found["status"])
                                     for found in built["fewshot"]["examples"]]},
            "units": {kind: {"valid": sum(unit["valid"] for unit in built["units"] if unit["kind"] == kind),
                             "of": sum(unit["kind"] == kind for unit in built["units"])} for kind in ("typo1", "fill1")},
            "negation_units": dict(Counter(unit["slot"] for unit in built["neg"])),
            "pool_sizes": {slot: len(values) for slot, values in built["pools"].items()},
        }
        if "reference" in built:
            summary["reference"] = {slot: {key: block[key] for key in ("a", "b", "named", "omitted")}
                                    for slot, block in built["reference"]["slots"].items()}
        write_json(out / "build.json", summary)
        report[name] = summary
    return {"appendix_a": APPENDIX_A, "domains": report}


def restaurant_files(root: Path, derived: Path) -> dict:
    """Restaurant in the domain layout, from its frozen files: clean items, implicit and control probe rows,
    its few-shot examples, its own typo1 and fill1 units, its accepted Claude para1 rewrites, its negation units."""
    out = domain_dir(derived, "restaurant")
    items = [dict(item, domain="restaurant", mismatch=any(value is False for value in item["slot_match"].values()))
             for item in read_jsonl(derived / "items.jsonl") if item["set"] == "clean"]
    probe = [dict(row, domain="restaurant") for row in read_jsonl(derived / "probe.jsonl")
             if row["set"] == "clean" and (row["regime"] == "impl" or row["hyp_type"].startswith("ctrl:"))]
    units = [{key: row[key] for key in ("unit_id", "item_id", "kind", "original", "rewrite", "available", "valid")}
             for row in read_jsonl(derived / "perturbations.jsonl") if row["kind"] in ("typo1", "fill1")]
    para = [{"unit_id": f"{row['item_id']}|para1", "item_id": row["item_id"], "kind": "para1", "original": row["original"],
             "rewrite": row["rewrite"], "draw": row["attempt"], "source": "claude", "valid": True}
            for row in read_jsonl(derived / "rewrites.jsonl") if row["kind"] == "para1" and row["side"] == "utterance"]
    fewshot = read_json(derived / "fewshot_examples.json")
    write_jsonl(out / "items.jsonl", items)
    write_jsonl(out / "probe.jsonl", probe)
    write_jsonl(out / "units.jsonl", units)
    write_jsonl(out / "para.jsonl", sorted(para, key=lambda row: row["item_id"]))
    write_jsonl(out / "neg_units.jsonl", [dict(unit, contrast="Y") for unit in read_jsonl(derived / "neg_units.jsonl")])
    write_json(out / "fewshot.json", {"seed": fewshot["seed"], "attempt": 0, "candidates": fewshot["candidates"],
                                      "examples": fewshot["examples"], "rule": "restaurant (sim.write_fewshot)"})
    summary = {"probe_items": len(items), "probe_rows": len(probe), "probe_mismatched": sum(item["mismatch"] for item in items),
               "para1": len(para),
               "units": {kind: {"valid": sum(unit["valid"] for unit in units if unit["kind"] == kind),
                                "of": sum(unit["kind"] == kind for unit in units)} for kind in ("typo1", "fill1")}}
    write_json(out / "build.json", summary)
    return summary
