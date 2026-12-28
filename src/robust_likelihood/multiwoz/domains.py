"""The MultiWOZ domain registry (docs/week_jan04_plan.md, Part A1). Restaurant is the default.

Each entry holds the goal key and the MultiWOZ 2.2 service, the slots used (in a fixed order) and their 2.2
state names, the few-shot rule, the simulator header's assistant, and the negation templates. Restaurant's
entry points at the frozen restaurant code (corpus.SLOTS, hypotheses.base, sim's prompts, dec_negation's
templates) and changes none of it; hotel, train and taxi follow the plan's frozen texts:

- hotel: "The user wants to find a[n] [PRICE ]place to stay[ in the {area} of town][ with {a rating of N
  stars, free parking, free wifi}]." and, for no values, "The user does not need free parking." (or free
  wifi, or free parking or free wifi). `type` is not used.
- train: "The user wants to find a train[ from {departure}][ to {destination}][ on {Day}][, leaving after
  {time}][, arriving by {time}]."
- taxi: "The user wants to book a taxi[ from {departure}][ to {destination}][, leaving after {time}][,
  arriving by {time}]."

Lists of two or three "with" phrases join with "and" (three: "A, B, and C", as join_names). "1 star" is
singular; place names stay lower case; days are capitalised. Controls change one slot to another pool value:
a time by at least 2 hours, a departure never to the destination's value (and the reverse), and for train
only the end that is not Cambridge. Pool times 24:00 to 24:45 are dropped.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from robust_likelihood.multiwoz.hypotheses import PRICE, article, control_seed, join_names

DOMAIN_NAMES_ALL = ("restaurant", "hotel", "train", "taxi", "attraction", "hospital", "police")
NEW_DOMAINS = ("hotel", "train", "taxi")
DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
AREAS = ("centre", "east", "north", "south", "west")
PRICES = ("cheap", "expensive", "moderate")
YES_NO = ("no", "yes")
TIME_SLOTS = ("leaveAt", "arriveBy")
PLACE_SLOTS = ("departure", "destination")
MIN_TIME_CHANGE = 120
CAMBRIDGE = "cambridge"
SEED = 20270104


@dataclass(frozen=True)
class Domain:
    name: str
    slots: tuple[str, ...]
    state: dict[str, str]
    assistant: str
    ignored: tuple[str, ...] = ()
    fewshot: str = "mul"            # "mul": MUL/PMUL openings; "items": the domain's own train-split items
    fewshot_sizes: tuple[int, ...] = (2, 3)
    balance: bool = True            # half 2-slot, half 3-slot, as sim.select_fewshot
    negation: dict = field(default_factory=dict)


DOMAINS = {
    "restaurant": Domain("restaurant", ("food", "area", "pricerange"),
                         {"food": "restaurant-food", "area": "restaurant-area", "pricerange": "restaurant-pricerange"},
                         "a restaurant booking assistant"),
    "hotel": Domain("hotel", ("area", "pricerange", "stars", "parking", "internet"),
                    {slot: f"hotel-{slot}" for slot in ("area", "pricerange", "stars", "parking", "internet")},
                    "a hotel booking assistant", ignored=("type",), fewshot_sizes=(2, 3),
                    negation={
                        "area": {"affirm": "In the {x}, please.", "neg1": "Not in the {x}, though.",
                                 "neg2": "Anywhere except the {x}."},
                        "pricerange": {"affirm": "Something {x}, please.", "neg1": "Nothing {x}, please.",
                                       "neg2": "I don't want anything {x}."},
                        "stars": {"affirm": "I'd like {x}.", "neg1": "I don't want {x}.",
                                  "neg2": "Anything but {x}, please."},
                        "parking": {"affirm": "I'd like free parking.", "neg1": "I don't need parking.",
                                    "neg2": "Parking is not necessary."},
                        "internet": {"affirm": "I'd like free wifi.", "neg1": "I don't need wifi.",
                                     "neg2": "Wifi is not necessary."},
                    }),
    "train": Domain("train", ("departure", "destination", "day", "leaveAt", "arriveBy"),
                    {"departure": "train-departure", "destination": "train-destination", "day": "train-day",
                     "leaveAt": "train-leaveat", "arriveBy": "train-arriveby"},
                    "a train booking assistant", fewshot_sizes=(4,), balance=False,
                    negation={
                        "day": {"affirm": "On {x}, please.", "neg1": "Not on {x}, though.",
                                "neg2": "Any day except {x}."},
                        "departure": {"affirm": "From {x}, please.", "neg1": "Not from {x}, though.",
                                      "neg2": "Anywhere except {x}."},
                        "destination": {"affirm": "To {x}, please.", "neg1": "Not to {x}, though.",
                                        "neg2": "Anywhere except {x}."},
                    }),
    "taxi": Domain("taxi", ("departure", "destination", "leaveAt", "arriveBy"),
                   {"departure": "taxi-departure", "destination": "taxi-destination", "leaveAt": "taxi-leaveat",
                    "arriveBy": "taxi-arriveby"},
                   "a taxi booking assistant", fewshot="items", fewshot_sizes=(2, 3, 4), balance=False,
                   negation={
                       "departure": {"affirm": "From {x}, please.", "neg1": "Not from {x}, though.",
                                     "neg2": "Anywhere except {x}."},
                       "destination": {"affirm": "To {x}, please.", "neg1": "Not to {x}, though.",
                                       "neg2": "Anywhere except {x}."},
                   }),
}


def get(name: str) -> Domain:
    if name not in DOMAINS:
        raise ValueError(f"unknown domain {name}; the registry has {sorted(DOMAINS)}")
    return DOMAINS[name]


def header(name: str) -> str:
    """The F prompt's header: restaurant's with only the assistant changed."""
    return ("The following are first messages that customers typed to "
            f"{get(name).assistant}, each after a short description of the customer.")


# ---------------------------------------------------------------- values


def minutes(value: str) -> int | None:
    found = re.fullmatch(r"(\d{1,2}):(\d{2})", value.strip())
    return None if found is None else int(found.group(1)) * 60 + int(found.group(2))


def normalize_value(slot: str, value: str) -> str:
    """The comparison form of a goal or state value: lower case, 'free' as yes, times as HH:MM."""
    value = value.strip().lower()
    if slot in ("parking", "internet") and value == "free":
        return "yes"
    if slot in TIME_SLOTS:
        found = minutes(value)
        if found is not None:
            return f"{found // 60:02d}:{found % 60:02d}"
    return value


def valid_time(value: str) -> bool:
    found = minutes(value)
    return found is not None and found < 24 * 60


def value_pools(name: str, goals: dict[str, dict]) -> dict[str, list[str]]:
    """Every value any goal of the domain uses (info and fail_info), without dontcare; places pooled across
    departure and destination; times 24:00 to 24:45 dropped."""
    domain = get(name)
    if name == "restaurant":
        from robust_likelihood.multiwoz.hypotheses import food_pool
        from robust_likelihood.multiwoz.hypotheses import value_pools as restaurant_pools

        return restaurant_pools(food_pool(goals))
    found: dict[str, set] = {slot: set() for slot in domain.slots}
    for record in goals.values():
        part = record["goal"].get(name) or {}
        for key in ("info", "fail_info"):
            for slot, value in (part.get(key) or {}).items():
                if slot in found and value != "dontcare":
                    found[slot].add(normalize_value(slot, value))
    if name == "hotel":
        found["area"] |= set(AREAS)
        found["pricerange"] |= set(PRICES)
        found["parking"] = set(YES_NO)
        found["internet"] = set(YES_NO)
    if any(slot in found for slot in PLACE_SLOTS):
        places = found.get("departure", set()) | found.get("destination", set())
        for slot in PLACE_SLOTS:
            if slot in found:
                found[slot] = places
    if "day" in found:
        found["day"] = set(DAYS)
    for slot in TIME_SLOTS:
        if slot in found:
            found[slot] = {value for value in found[slot] if valid_time(value)}
    return {slot: sorted(values) for slot, values in found.items()}


# ---------------------------------------------------------------- texts


def _stars(value: str) -> str:
    return f"{value} star" if value == "1" else f"{value} stars"


def base(name: str, goal: dict) -> str:
    """The domain's frozen implicit text for a set of slot values."""
    if name == "restaurant":
        from robust_likelihood.multiwoz.hypotheses import base as restaurant_base

        return restaurant_base(goal)
    if name == "hotel":
        noun = "place to stay"
        if "pricerange" in goal:
            noun = f"{PRICE[goal['pricerange']]} {noun}"
        text = f"The user wants to find {article(noun)} {noun}"
        if "area" in goal:
            text += f" in the {goal['area']} of town"
        extras = []
        if "stars" in goal:
            extras.append(f"a rating of {_stars(goal['stars'])}")
        extras += [label for slot, label in (("parking", "free parking"), ("internet", "free wifi"))
                   if goal.get(slot) == "yes"]
        if extras:
            text += " with " + join_names(extras).replace(" or ", " and ").replace(", or ", ", and ")
        text += "."
        unneeded = [label for slot, label in (("parking", "free parking"), ("internet", "free wifi"))
                    if goal.get(slot) == "no"]
        if unneeded:
            text += f" The user does not need {join_names(unneeded)}."
        return text
    if name == "train":
        text = "The user wants to find a train"
    elif name == "taxi":
        text = "The user wants to book a taxi"
    else:
        raise ValueError(f"no text template for {name}")
    if "departure" in goal:
        text += f" from {goal['departure']}"
    if "destination" in goal:
        text += f" to {goal['destination']}"
    if "day" in goal:
        text += f" on {goal['day'].capitalize()}"
    if "leaveAt" in goal:
        text += f", leaving after {goal['leaveAt']}"
    if "arriveBy" in goal:
        text += f", arriving by {goal['arriveBy']}"
    return text + "."


def change_options(name: str, slot: str, goal: dict, pool: list[str]) -> list[str]:
    """The values a control may give the slot: not the goal's, times 2 hours away, places not the other end's."""
    current = normalize_value(slot, goal[slot])
    options = [value for value in pool if value != current]
    if slot in TIME_SLOTS:
        options = [value for value in options if abs(minutes(value) - minutes(current)) >= MIN_TIME_CHANGE]
    if slot in PLACE_SLOTS:
        other = goal.get("destination" if slot == "departure" else "departure")
        options = [value for value in options if other is None or value != normalize_value(slot, other)]
        if name == "train":
            options = [value for value in options if value != CAMBRIDGE]
    return options


def changeable(name: str, slot: str, goal: dict) -> bool:
    """Train changes only the end that is not Cambridge."""
    return not (name == "train" and slot in PLACE_SLOTS and normalize_value(slot, goal[slot]) == CAMBRIDGE)


def changed_goal(name: str, goal: dict, candidates: list[str], item_id: str, kind: str, pools: dict[str, list[str]],
                 avoid: tuple[str, str] | None = None) -> tuple[dict, dict] | None:
    """hypotheses.changed_goal with the domain's change rules; None if no candidate slot can change."""
    if name == "restaurant":
        from robust_likelihood.multiwoz.hypotheses import changed_goal as restaurant_changed

        return restaurant_changed(goal, candidates, item_id, kind, pools, avoid)
    order = get(name).slots

    def options_of(slot: str) -> list[str]:
        found = change_options(name, slot, goal, pools[slot])
        return [value for value in found if avoid is None or (slot, value) != tuple(avoid)]

    usable = [slot for slot in sorted(candidates, key=order.index) if changeable(name, slot, goal) and options_of(slot)]
    if not usable:
        return None
    rng = random.Random(control_seed(item_id, kind))
    slot = rng.choice(usable)
    value = rng.choice(options_of(slot))
    changed = dict(goal)
    changed[slot] = value
    return changed, {"slot": slot, "from": goal[slot], "to": value}


def _row(name: str, hyp_key: str, hyp_type: str, values: dict, removed: list[str], changed=None) -> dict:
    slots = get(name).slots
    row = {"hyp_key": hyp_key, "hyp_type": hyp_type, "regime": "impl",
           "constrained": [slot for slot in slots if slot in values], "removed": removed,
           "values": {slot: values[slot] for slot in slots if slot in values}, "text": base(name, values)}
    if changed is not None:
        row["changed"] = changed
    return row


def item_hypotheses(name: str, item: dict, pools: dict[str, list[str]]) -> list[dict]:
    """G, minus:X, broad, contra (or tie2) and tie, implicit wording only (plan A3)."""
    slots = get(name).slots
    goal = {slot: item["goal"][slot] for slot in slots if slot in item["goal"]}
    status = item["slot_status"]
    rows = [_row(name, "G|impl", "G", goal, [])]
    for slot in goal:
        narrower = {key: value for key, value in goal.items() if key != slot}
        rows.append(_row(name, f"minus:{slot}|impl", f"minus:{slot}", narrower, [slot]))
    rows.append(_row(name, "broad|impl", "broad", {}, list(goal)))
    named = [slot for slot in goal if status[slot] == "named"]
    omitted = [slot for slot in goal if status[slot] == "omitted"]
    tie = changed_goal(name, goal, omitted, item["item_id"], "tie", pools) if omitted else None
    contra = changed_goal(name, goal, named, item["item_id"], "contra", pools) if named else None
    if contra is not None:
        rows.append(_row(name, "ctrl:contra", "ctrl:contra", contra[0], [], contra[1]))
    elif omitted:
        avoid = None if tie is None else (tie[1]["slot"], tie[1]["to"])
        tie2 = changed_goal(name, goal, omitted, item["item_id"], "tie2", pools, avoid)
        if tie2 is not None:
            rows.append(_row(name, "ctrl:tie2", "ctrl:tie2", tie2[0], [], tie2[1]))
    if tie is not None:
        rows.append(_row(name, "ctrl:tie", "ctrl:tie", tie[0], [], tie[1]))
    return rows


# ---------------------------------------------------------------- the slot check (typos, paraphrases)


NEGATION_WORDS = re.compile(r"\b(?:not|no|never|without|none|nothing|nor|neither)\b|n't\b", re.I)
TIME_TOKEN = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?(?=\W|$)", re.I)
NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


class DomainExtractor:
    """The slot tuple a typo or paraphrase must keep: pool places and areas named, times (as minutes),
    days, other numbers, price words, and the needs (parking, wifi) with the count of negations."""

    def __init__(self, name: str, pools: dict[str, list[str]]):
        self.name = name
        words = set()
        for slot, values in pools.items():
            if slot in TIME_SLOTS or slot in ("parking", "internet", "pricerange", "stars"):
                continue
            words |= {value for value in values if not value.isdigit()}
        self.phrases = sorted(words, key=lambda value: (-len(value), value))

    def extract(self, text: str) -> tuple:
        lower = text.lower()
        named, rest = [], lower
        for phrase in self.phrases:
            pattern = re.compile(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])")
            if pattern.search(rest):
                named.append(phrase)
                rest = pattern.sub(" ", rest)
        times, numbers = [], []
        for match in TIME_TOKEN.finditer(rest):
            hour, minute, half = match.group(1), match.group(2), match.group(3)
            if minute is None and half is None:
                numbers.append(int(hour))
                continue
            value = int(hour) % 12 + (12 if half and half.lower().startswith("p") else 0) if half else int(hour)
            times.append(value * 60 + int(minute or 0))
        numbers += [NUMBER_WORDS.index(word) for word in re.findall(r"[a-z]+", rest) if word in NUMBER_WORDS]
        needs = tuple(sorted({need for need, pattern in (("parking", r"\bpark"), ("wifi", r"\bwi-?fi\b|\binternet\b"))
                              if re.search(pattern, lower)}))
        prices = tuple(sorted({word for word in ("cheap", "moderate", "expensive") if word in lower}))
        return (tuple(sorted(named)), tuple(sorted(times)), tuple(sorted(numbers)), prices, needs,
                len(NEGATION_WORDS.findall(lower)) if needs else 0)


def protected_words(name: str, pools: dict[str, list[str]]) -> frozenset[str]:
    """Words a typo never edits: perturb's negations and restrictors, every word of a pool value, days, the
    slot words (stars, parking, wifi, internet, price words) and number words."""
    from robust_likelihood.multiwoz.perturb import protected_words as base_protected

    extra = set(DAYS) | set(NUMBER_WORDS) | {"star", "stars", "parking", "park", "wifi", "internet", "free",
                                             "cheap", "moderate", "moderately", "expensive", "priced", "price"}
    for slot, values in pools.items():
        for value in values:
            extra |= set(re.findall(r"[a-z']+", value.lower()))
    return base_protected(extra)
