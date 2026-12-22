"""Week of 15 Dec, Part A2 (docs/week_dec15_plan.md): the students' outliers on the clean human pairs.

The residual of a pair is T_hat - T, with T the teacher's unclipped T (cent1B, qwen3_base·F, 64 samples per
text) and T_hat the regression student's output, or the classifier's expected bin centre sum_b p_b c_b.
The top 50 pairs by |residual| per student get tags (not exclusive), and each tag's share among them is set
against its share among all 2,355 pairs (enrichment ratio; item bootstrap, 2,000 replicates, seed 20261215).

Tags [definitions fixed before any result]:
- above_clip / below_clip: the teacher's T above the clip's upper bound (2.07) or below its lower (-2.53).
- held_out_food: the item's gold goal names a held-out food (last week's unseen-food items).
- class:G, class:minus, class:broad, class:contra, class:tie: the hypothesis key's class.
- long: the utterance's token count (qwen3_base's tokenizer, Phase 2's tokens_scored) in the top quartile
  of the 2,355 pairs.
- named:k: the turn names k of the three slots (slot_status "named").
- negation: a word of clips.perturb.NEGATIONS, after "n't" -> " not".
- natural_typo: a word of 3+ letters outside typo_lexicon.txt, or a misspelling of "restaurant"
  (wk_units.MISSPELLED; the lexicon holds those, since they occur in 2+ MultiWOZ dialogues).
- other_domain: hotel, train, taxi or attraction (singular or plural).
- far_from_samples: the teacher's S(x | h) outside the 1st-99th percentile of h's own samples' S.

Who is wrong: OSim-8B-Mid's and UserLM-8B's own centered T on the same pair, each with its own pool
statistics (cent, 463 texts, uniform weights, from its Phase 2 run). A pair is "teacher idiosyncratic" when
the student is closer than the teacher to both.

Part F (another reference): for a student trained under none, chat or all, T is its teacher's under that
reference, s = S(u | h) - S(u | ref) with the student's own scheme (H, sigma, clip); S(u | ref) is the human
row of the student's refscore run (0 under none). The other two models' T is broad-centered, another scale,
so the teacher-idiosyncratic check is left out (None) for such a student.
"""

from __future__ import annotations

import math
import re
import statistics
from pathlib import Path

from robust_likelihood.multiwoz.claim1 import ORIGINAL, ItemBoot
from robust_likelihood.multiwoz.dec_binning import manifest_name
from robust_likelihood.multiwoz.wk_student_eval import student_values
from robust_likelihood.storage import read_json, read_jsonl

SEED = 20261215
REPLICATES = 2000
TOP = 50
EXAMPLES = 10
ENRICHED = 2.0
OTHER_DOMAIN = re.compile(r"\b(?:hotels?|trains?|taxis?|attractions?)\b", re.IGNORECASE)
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
OTHER_MODELS = ("osim_mid|S", "userlm|S")


def hyp_class(key: str) -> str:
    if key.startswith("G|"):
        return "G"
    if key.startswith("minus:"):
        return "minus"
    if key.startswith("broad|"):
        return "broad"
    if key == "ctrl:contra":
        return "contra"
    return "tie"


def negates(text: str, negations: tuple[str, ...]) -> bool:
    lowered = re.sub(r"n't\b", " not", text.lower().replace("’", "'"))
    return bool(set(re.findall(r"[a-z]+", lowered)) & set(negations))


def natural_typo(text: str, lexicon: frozenset[str]) -> bool:
    from robust_likelihood.multiwoz.wk_units import MISSPELLED

    if MISSPELLED.search(text):
        return True
    for word in WORD.findall(text.replace("’", "'")):
        lowered = word.lower()
        if len(word) >= 3 and lowered not in lexicon and lowered.split("'")[0] not in lexicon:
            return True
    return False


def percentile_bounds(values: list[float]) -> tuple[float, float] | None:
    if len(values) < 2:
        return None
    cuts = statistics.quantiles(values, n=100, method="inclusive")
    return cuts[0], cuts[98]


def pair_tags(root: Path, derived: Path, phase2: Path, scheme: dict, foods: set[str],
              ref_of: dict[str, float] | None = None) -> tuple[dict, dict]:
    """(item, hyp_key) -> set of tags for every clean human pair, and per-pair facts (text, utterance, S, T).
    ref_of: item -> S(u | ref) of another reference (Part F); default broad|impl's own score."""
    from robust_likelihood.clips.perturb import NEGATIONS
    from robust_likelihood.multiwoz.perturb import load_lexicon
    from robust_likelihood.multiwoz.typv0 import Inputs

    inputs = Inputs(root, phase2, [phase2], derived, model_key="qwen3_base")
    lexicon = load_lexicon(derived)
    items = {item["item_id"]: item for item in inputs.items}
    scores = {(row["item_id"], row["hyp_key"]): row for row in read_jsonl(phase2 / "lm_scores.jsonl")
              if row["set"] == "clean"}
    tokens = sorted(scores[(row["item_id"], row["hyp_key"])]["tokens_scored"] for row in inputs.probe)
    long_cut = statistics.quantiles(tokens, n=4, method="inclusive")[2]
    bounds = {text: percentile_bounds(found["S"]) for text, found in inputs.samples.items()}
    low, high = scheme["clip"]
    tags, facts = {}, {}
    for row in inputs.probe:
        item, key = row["item_id"], row["hyp_key"]
        meta = items[item]
        score = scores[(item, key)]
        found = set()
        reference = scores[(item, "broad|impl")]["S"] if ref_of is None else ref_of[item]
        t = (score["S"] - reference - scheme["H"]) / scheme["sigma"]
        if t > high:
            found.add("above_clip")
        if t < low:
            found.add("below_clip")
        if meta["goal"].get("food") in foods:
            found.add("held_out_food")
        found.add(f"class:{hyp_class(key)}")
        if score["tokens_scored"] >= long_cut:
            found.add("long")
        found.add(f"named:{sum(1 for status in meta['slot_status'].values() if status == 'named')}")
        if negates(meta["utterance"], NEGATIONS):
            found.add("negation")
        if natural_typo(meta["utterance"], lexicon):
            found.add("natural_typo")
        if OTHER_DOMAIN.search(meta["utterance"]):
            found.add("other_domain")
        bound = bounds.get(row["text"])
        if bound is not None and not bound[0] <= score["S"] <= bound[1]:
            found.add("far_from_samples")
        tags[(item, key)] = found
        facts[(item, key)] = {"text": row["text"], "utterance": meta["utterance"], "S": score["S"], "T": t,
                              "tokens": score["tokens_scored"]}
    return tags, {"facts": facts, "long_cut": long_cut}


def other_t(root: Path, derived: Path, run_dir: Path, key: str) -> dict[tuple[str, str], float]:
    """A model's own centered T on every clean human pair, with its own pool statistics."""
    from robust_likelihood.multiwoz.typv0 import Inputs, pool_weights
    from robust_likelihood.multiwoz.wk_quantile import pooled_t

    inputs = Inputs(root, run_dir, [run_dir], derived, model_key=key)
    _, mean, spread = pooled_t(inputs, "cent", pool_weights(inputs.probe, "uniform"))
    return {(cell["key"][0], cell["key"][1]): (cell["cent"] - mean) / spread for cell in inputs.cells
            if cell["key"][2] == cell["key"][3] == ORIGINAL}


def enrichment(pairs: list[tuple[str, str]], top: set, tags: dict, boot: ItemBoot) -> dict:
    """Per tag: share among the top pairs, share among all pairs, their ratio and an item-bootstrap interval."""
    import numpy as np

    names = sorted({tag for found in tags.values() for tag in found})
    index = boot._idx([item for item, _ in pairs])
    weights = boot.counts[:, index].astype(float)
    in_top = np.asarray([pair in top for pair in pairs], dtype=float)
    found = {}
    for name in names:
        has = np.asarray([name in tags[pair] for pair in pairs], dtype=float)
        share_top = (has * in_top).sum() / in_top.sum()
        share_all = has.mean()
        top_w = weights @ (has * in_top)
        top_total = weights @ in_top
        all_w = weights @ has
        all_total = weights.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = (top_w / top_total) / (all_w / all_total)
        found[name] = {"top": int((has * in_top).sum()), "all": int(has.sum()), "share_top": float(share_top),
                       "share_all": float(share_all),
                       "ratio": float(share_top / share_all) if share_all > 0 else None,
                       "ratio_ci95": boot.interval([value for value in ratio.tolist() if math.isfinite(value)])}
    return found


def jaccard(first: set, second: set) -> float:
    return len(first & second) / len(first | second) if first | second else 0.0


def run_dec_outliers(root: Path, *, runs: list[Path], phase2: Path, others: dict[str, Path],
                     derived: Path | None = None) -> dict:
    from robust_likelihood.multiwoz import DERIVED_DIR

    derived = derived or root / DERIVED_DIR
    manifests = {path: read_json(path / "manifest.json") for path in runs}
    first = next(iter(manifests.values()))
    scheme, foods = first["scheme"], set(first["held_out_foods"])
    ref = first.get("ref", "broad")
    if any(manifest.get("ref", "broad") != ref for manifest in manifests.values()):
        raise ValueError("dec-outliers compares students of one reference at a time")
    ref_of = None
    if ref == "none":
        ref_of = _ZeroRef()
    elif ref != "broad":
        refscore = Path(first["refscore"])
        ref_of = {row["item_id"]: row["S"] for row in read_jsonl(refscore / "refscore.jsonl")
                  if row["ref"] == ref and row["source"] == "human"}
    if ref != "broad":
        others = {}  # broad-centered T of the other models: another scale
    tags, extra = pair_tags(root, derived, phase2, scheme, foods, ref_of)
    facts = extra["facts"]
    pairs = sorted(tags)
    clean_ids = sorted({item for item, _ in pairs})
    boot = ItemBoot(clean_ids, REPLICATES, SEED)
    other = {label: other_t(root, derived, path, label.split("|")[0]) for label, path in others.items()}
    students, tops, hats = {}, {}, {}
    for path, manifest in manifests.items():
        run = manifest["run"]
        hat = {}
        for row in read_jsonl(path / "predictions.jsonl"):
            if row["set"] == "human" and row.get("teacher"):
                hat[(row["item_id"], row["hyp_key"])] = student_values(row["output"], scheme)["T"]
        missing = [pair for pair in pairs if pair not in hat]
        if missing:
            raise ValueError(f"{run}: no prediction for {len(missing)} clean pairs")
        residual = {pair: hat[pair] - facts[pair]["T"] for pair in pairs}
        ranked = sorted(pairs, key=lambda pair: (-abs(residual[pair]), pair))
        top = ranked[:TOP]
        tops[run], hats[run] = set(top), hat
        idiosyncratic = []
        for pair in top:
            mine = {label: found.get(pair) for label, found in other.items()}
            closer = all(value is not None and abs(hat[pair] - value) < abs(facts[pair]["T"] - value)
                         for value in mine.values())
            idiosyncratic.append(closer)
        found = enrichment(pairs, set(top), tags, boot)
        students[run] = {
            "run_dir": path.as_posix(),
            "residual": {"median_abs_all": statistics.median(abs(value) for value in residual.values()),
                         "median_abs_top": statistics.median(abs(residual[pair]) for pair in top),
                         "smallest_abs_in_top": abs(residual[top[-1]]),
                         "positive_share_top": sum(residual[pair] > 0 for pair in top) / len(top)},
            "top": [{"item_id": item, "hyp_key": key, "T": facts[(item, key)]["T"], "T_hat": hat[(item, key)],
                     "residual": residual[(item, key)], "tags": sorted(tags[(item, key)]),
                     "other_T": {label: other[label].get((item, key)) for label in other},
                     "teacher_idiosyncratic": flag}
                    for (item, key), flag in zip(top, idiosyncratic)],
            "teacher_idiosyncratic_share": sum(idiosyncratic) / len(top) if other else None,
            "enrichment": found,
        }
    names = sorted(tops)
    overlap = {f"{a}|{b}": jaccard(tops[a], tops[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    examples = worked_examples(students.get("R-mlp"), facts)
    result = {"scheme": scheme, "ref": ref, "held_out_foods": sorted(foods), "pairs": len(pairs), "long_cut_tokens": extra["long_cut"],
              "tag_counts": {name: sum(1 for found in tags.values() if name in found)
                             for name in sorted({tag for found in tags.values() for tag in found})},
              "students": students, "jaccard": overlap, "examples": examples,
              "figure": {"pairs": [[facts[pair]["T"], hats["R-mlp"][pair], main_tag(tags[pair], students["R-mlp"])
                                    if pair in tops["R-mlp"] else None] for pair in pairs]} if "R-mlp" in hats else None,
              "others": {label: path.as_posix() for label, path in others.items()}}
    result["predictions"] = predictions(result)
    return result


class _ZeroRef(dict):
    def __missing__(self, key):
        return 0.0


def run_dec_outliers_cli(root: Path, *, students: list[Path], runs: list[Path], out: Path,
                         name: str = "metrics_a2") -> dict:
    """dec-outliers: the student runs given, the teacher's and the two other models' Phase 2 runs discovered."""
    import time
    from datetime import datetime, timezone

    from robust_likelihood.multiwoz.jev_run import git_state
    from robust_likelihood.multiwoz.sim_analyze import discover
    from robust_likelihood.storage import write_json

    clock = time.monotonic()
    phase2 = discover(runs)
    result = run_dec_outliers(root, runs=students, phase2=phase2["qwen3_base|F"],
                              others={label: phase2[label] for label in OTHER_MODELS})
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"{name}.json", result)
    manifest = {"kind": "dec-outliers", "git": git_state(root), "students": [path.as_posix() for path in students],
                "phase2": phase2["qwen3_base|F"].as_posix(), "others": result["others"],
                "bootstrap": {"replicates": REPLICATES, "seed": SEED},
                "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "elapsed_seconds": round(time.monotonic() - clock, 1)}
    write_json(out / f"{manifest_name(name)}.json", manifest)
    return {"out": str(out), "jaccard": result["jaccard"],
            "predictions": [{key: row[key] for key in ("id", "pass", "value")} for row in result["predictions"]],
            "elapsed_seconds": manifest["elapsed_seconds"]}


def main_tag(found: set, block: dict) -> str:
    """The pair's tag with the largest enrichment ratio among R-mlp's top 50 (ratio above 1), else none."""
    best, value = "none", 1.0
    for tag in sorted(found):
        ratio = block["enrichment"].get(tag, {}).get("ratio")
        if ratio is not None and ratio > value:
            best, value = tag, ratio
    return best


def worked_examples(block: dict | None, facts: dict) -> list[dict]:
    """R-mlp's 10 largest |residual|, plus the largest pair of each tag with enrichment >= 2 they miss."""
    if block is None:
        return []
    chosen = block["top"][:EXAMPLES]
    seen = {tag for row in chosen for tag in row["tags"]}
    for tag, entry in sorted(block["enrichment"].items()):
        if entry["ratio"] is not None and entry["ratio"] >= ENRICHED and tag not in seen:
            extra = next((row for row in block["top"] if tag in row["tags"]), None)
            if extra is not None and extra not in chosen:
                chosen.append(extra)
                seen |= set(extra["tags"])
    return [dict(row, text=facts[(row["item_id"], row["hyp_key"])]["text"],
                 utterance=facts[(row["item_id"], row["hyp_key"])]["utterance"]) for row in chosen]


def predictions(result: dict) -> list[dict]:
    found = []
    block = result["students"].get("R-mlp")
    if block is not None:
        share = block["enrichment"].get("above_clip", {}).get("share_top", 0.0)
        found.append({"id": "P-A4", "statement": "at least 25% of R-mlp's top 50 have the teacher's T above the clip "
                      "(2.07)", "value": share, "pass": share >= 0.25})
    values = result["jaccard"]
    found.append({"id": "P-A5", "statement": "the three students' top-50 sets overlap with Jaccard >= 0.4 pairwise",
                  "value": values, "pass": bool(values) and all(value >= 0.4 for value in values.values())})
    return found
