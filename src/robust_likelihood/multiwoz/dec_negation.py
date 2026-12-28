"""Week of 15 Dec, Part B2 (docs/week_dec15_plan.md): a negation set with affirmation controls.

Units [Frozen rules]: one per clean item and slot the turn does not name (slot_status "omitted"): area 97,
food 91, pricerange 84. X, the value to negate, is drawn per (item, slot) from the slot's pool without the
gold goal's value, so every negation is true of the user. Four utterance variants:

  clean    the turn
  affirm   the turn, a period if it ends without .!?, a space, then "I'd like {X} food." (control)
  neg1     ... "I don't want {X} food."
  neg2     ... "Anything but {X} food, please."

(area: "In the {X}, please." / "Not in the {X}, though." / "Anywhere except the {X}."; pricerange with
X' = hypotheses.PRICE[X]: "Something {X'}, please." / "Nothing {X'}, please." / "I don't want anything {X'}.")

Hypotheses per unit, all in hypotheses.base wording: B (the slots the turn names, gold values), B + slot=X,
and B + slot=Y for every other value (area 4, pricerange 2; food 6 drawn from the pool without X, the gold
food replacing the sixth draw when the goal constrains food and the draws miss it). Each hypothesis is
scored with every variant. Keys: "B", "X", "Y:<value>".

Metrics: gap(v) = score(B+X) - mean_Y score(B+Y) under variant v (score = log scale, higher is likelier);
Delta_neg = gap(negate) - gap(clean), Delta_aff = gap(affirm) - gap(clean). Negation respected: share of
negate units (neg1 and neg2 each a unit) with Delta_neg < 0; mention bias: Delta_neg > 0; affirmation
respected: Delta_aff > 0. Medians of Delta in nats with item-bootstrap intervals (2,000, seed 20261215).
"""

from __future__ import annotations

import random
import statistics
from pathlib import Path

from robust_likelihood.multiwoz.corpus import SLOTS
from robust_likelihood.multiwoz.hypotheses import PRICE, base

SEED = 20261215
REPLICATES = 2000
UNITS_FILE = "neg_units.jsonl"
VARIANTS = ("clean", "affirm", "neg1", "neg2")
NEGATE = ("neg1", "neg2")
TEMPLATES = {
    "food": {"affirm": "I'd like {x} food.", "neg1": "I don't want {x} food.", "neg2": "Anything but {x} food, please."},
    "area": {"affirm": "In the {x}, please.", "neg1": "Not in the {x}, though.", "neg2": "Anywhere except the {x}."},
    "pricerange": {"affirm": "Something {x}, please.", "neg1": "Nothing {x}, please.",
                   "neg2": "I don't want anything {x}."},
}
FOOD_OTHERS = 6


def extend(turn: str, sentence: str) -> str:
    turn = turn.rstrip()
    if not turn.endswith((".", "!", "?")):
        turn += "."
    return f"{turn} {sentence}"


def build_units(items: list[dict], pools: dict[str, list[str]], seed: int = SEED) -> list[dict]:
    """Every (item, omitted slot) unit, its variants and its hypotheses."""
    units = []
    for item in sorted(items, key=lambda found: found["item_id"]):
        status = item["slot_status"]
        # B's values: the gold goal's, as the probe's hypotheses; the turn's own value when the goal lacks the slot.
        named = {slot: item["goal"].get(slot) or item["turn0_values"][slot][0] for slot in SLOTS
                 if status.get(slot) == "named"}
        for slot in SLOTS:
            if status.get(slot) != "omitted":
                continue
            gold = item["goal"].get(slot)
            rng = random.Random(f"{seed}:neg:{item['item_id']}:{slot}")
            pool = [value for value in pools[slot] if gold is None or value.lower() != gold.lower()]
            value = rng.choice(pool)
            others = [found for found in pools[slot] if found != value]
            if slot == "food":
                others = rng.sample(others, FOOD_OTHERS)
                if gold is not None and gold.lower() not in [found.lower() for found in others]:
                    others[-1] = gold.lower()
            shown = PRICE[value] if slot == "pricerange" else value
            variants = {"clean": item["utterance"]}
            for name, template in TEMPLATES[slot].items():
                variants[name] = extend(item["utterance"], template.format(x=shown))
            hypotheses = [{"key": "B", "values": dict(named), "text": base(named)},
                          {"key": "X", "values": {**named, slot: value}, "text": base({**named, slot: value})}]
            hypotheses += [{"key": f"Y:{other}", "values": {**named, slot: other}, "text": base({**named, slot: other})}
                           for other in others]
            units.append({"unit_id": f"{item['item_id']}|neg:{slot}", "item_id": item["item_id"], "slot": slot,
                          "value": value, "shown": shown, "gold": gold, "named": sorted(named),
                          "variants": variants, "hypotheses": hypotheses})
    return units


def scoring_rows(units: list[dict]) -> list[dict]:
    """Every (unit, variant, hypothesis) pair, the 4 x hypotheses each unit scores."""
    return [{"unit_id": unit["unit_id"], "item_id": unit["item_id"], "slot": unit["slot"], "variant": variant,
             "hyp": hypothesis["key"], "text": hypothesis["text"], "utterance": unit["variants"][variant]}
            for unit in units for variant in VARIANTS for hypothesis in unit["hypotheses"]]


def run_neg_build(root: Path, *, raw: Path, derived: Path | None = None) -> dict:
    from robust_likelihood.multiwoz import DERIVED_DIR
    from robust_likelihood.multiwoz.corpus import load_goals
    from robust_likelihood.multiwoz.hypotheses import food_pool, value_pools
    from robust_likelihood.storage import read_jsonl, write_jsonl

    derived = derived or root / DERIVED_DIR
    items = [item for item in read_jsonl(derived / "items.jsonl") if item["set"] == "clean"]
    units = build_units(items, value_pools(food_pool(load_goals(raw))))
    write_jsonl(derived / UNITS_FILE, units)
    rows = scoring_rows(units)
    return {"units": len(units), "by_slot": {slot: sum(unit["slot"] == slot for unit in units) for slot in SLOTS},
            "scoring_pairs": len(rows),
            "scoring_pairs_by_slot": {slot: sum(row["slot"] == slot for row in rows) for slot in SLOTS},
            "file": (derived / UNITS_FILE).as_posix()}


# ---------------------------------------------------------------- metrics


def unit_gaps(units: list[dict], score) -> list[dict]:
    """Per unit: gap(v) for every variant, Delta per negate and affirm variant, and whether B+X ranks last.
    score(unit_id, variant, hyp_key) returns a log-scale score, or None. A unit with contrast "B" (week of 4
    Jan A6: hotel parking and internet, X = yes) has no Y: its gap is score(B+X) - score(B)."""
    found = []
    for unit in units:
        keys = [hypothesis["key"] for hypothesis in unit["hypotheses"]]
        others = ["B"] if unit.get("contrast") == "B" else [key for key in keys if key.startswith("Y:")]
        values = {variant: {key: score(unit["unit_id"], variant, key) for key in ["X"] + others} for variant in VARIANTS}
        if any(value is None for block in values.values() for value in block.values()):
            continue
        gap = {variant: block["X"] - statistics.fmean(block[key] for key in others) for variant, block in values.items()}
        found.append({"unit_id": unit["unit_id"], "item_id": unit["item_id"], "slot": unit["slot"], "gap": gap,
                      "delta": {variant: gap[variant] - gap["clean"] for variant in ("affirm",) + NEGATE},
                      "last": {variant: all(values[variant]["X"] < values[variant][key] for key in others)
                               for variant in NEGATE}})
    return found


def negation_metrics(units: list[dict], score, boot, slots: tuple[str, ...] = SLOTS) -> dict:
    """The B2 metrics of one scorer, overall and per slot (slots: a domain's, restaurant's by default)."""
    rows = unit_gaps(units, score)

    def block(mine: list[dict]) -> dict:
        negate = [(row["item_id"], row["delta"][variant], row["last"][variant]) for row in mine for variant in NEGATE]
        affirm = [(row["item_id"], row["delta"]["affirm"]) for row in mine]
        if not negate:
            return {"units": 0}
        ids = [item for item, _, _ in negate]
        return {"units": len(mine), "negate_units": len(negate),
                "negation_respected": boot.mean(ids, [float(delta < 0) for _, delta, _ in negate]),
                "mention_bias": boot.mean(ids, [float(delta > 0) for _, delta, _ in negate]),
                "negation_tied": sum(delta == 0 for _, delta, _ in negate) / len(negate),
                "affirmation_respected": boot.mean([item for item, _ in affirm], [float(delta > 0) for _, delta in affirm]),
                "median_delta_neg": boot.median(ids, [delta for _, delta, _ in negate]),
                "median_delta_aff": boot.median([item for item, _ in affirm], [delta for _, delta in affirm]),
                "x_ranks_last": boot.mean(ids, [float(last) for _, _, last in negate]),
                "by_template": {variant: {"negation_respected": sum(row["delta"][variant] < 0 for row in mine) / len(mine),
                                          "median_delta_neg": statistics.median(row["delta"][variant] for row in mine)}
                                for variant in NEGATE}}

    found = block(rows)
    found["by_slot"] = {slot: block([row for row in rows if row["slot"] == slot]) for slot in slots}
    return found
