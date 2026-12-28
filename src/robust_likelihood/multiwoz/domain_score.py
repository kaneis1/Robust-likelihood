"""Week of 4 Jan, Part A5 (docs/week_jan04_plan.md): the human turns of every domain, paraphrased and scored.

domain-para (GPU, qwen25_inst): para1 of each probe item's turn in hotel, train and taxi. C1's paraphraser
with its frozen prompt and sampling (configs/simulator.json week_dec15.augment, through
dec_augment.paraphrase_rows), PARA_DRAWS draws per turn in one left-padded batch order (items sorted, draws
0..3), batches seeded text_seed(20270104, "domain-para:<domain>:<batch index>"). A draw is kept if it is not
empty, differs from the turn, and has the turn's slot tuple (domains.DomainExtractor: places, areas, times,
days, numbers, price words, the needs and their negations). para1 is the first kept draw; a turn with none
has no para1. Every draw is in the run folder; para1 goes to derived/domains/<domain>/para.jsonl.
Restaurant's para1 is its accepted Claude para1 rewrite (derived/rewrites.jsonl), written by domain-build:
flip rates compare within a domain, not across that line (plan C2).

domain-score (GPU, qwen3_base and qwen3_06_base, format F): the domain's header (domains.header) and its 8
few-shot examples. One batch per probe item: every hypothesis of the item (G, minus:X, broad, contra or
tie2, tie) with the original turn and each valid typo1, fill1 and para1 of it. One batch per negation unit:
its four variants under each of its hypotheses. scores.jsonl (group "item") and negscore.jsonl.
"""

from __future__ import annotations

import platform
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from robust_likelihood.multiwoz.domain_build import domain_dir
from robust_likelihood.multiwoz.domains import SEED, DomainExtractor, header
from robust_likelihood.storage import read_json, read_jsonl, write_json, write_jsonl

PARA_DRAWS = 4
PARA_FILE = "para.jsonl"
KINDS = ("typo1", "fill1", "para1")
ORIGINAL = "orig"
NEG_VARIANTS = ("clean", "affirm", "neg1", "neg2")
SCORE_MODELS = ("qwen3_base", "qwen3_06_base")
PARAPHRASER = "qwen25_inst"
ALL_DOMAINS = ("restaurant", "hotel", "train", "taxi")


def load_domain(derived: Path, name: str, first_items: int | None = None) -> dict:
    """Items, probe rows, valid units (typo1, fill1, para1), negation units and few-shot examples."""
    folder = domain_dir(derived, name)
    items = read_jsonl(folder / "items.jsonl")
    if first_items:
        items = items[:first_items]
    chosen = {item["item_id"] for item in items}
    units = [unit for unit in read_jsonl(folder / "units.jsonl") if unit["valid"] and unit["item_id"] in chosen]
    if (folder / PARA_FILE).exists():
        units += [unit for unit in read_jsonl(folder / PARA_FILE) if unit["item_id"] in chosen]
    return {"name": name, "items": items,
            "probe": [row for row in read_jsonl(folder / "probe.jsonl") if row["item_id"] in chosen],
            "units": units,
            "neg": [unit for unit in read_jsonl(folder / "neg_units.jsonl") if unit["item_id"] in chosen],
            "fewshot": read_json(folder / "fewshot.json")["examples"]}


def item_groups(data: dict) -> list[dict]:
    """One group per item: its probe rows and its utterances (the turn first, then each unit's text)."""
    rows_by_item: dict[str, list[dict]] = {}
    for row in data["probe"]:
        rows_by_item.setdefault(row["item_id"], []).append(row)
    units_by_item: dict[str, dict[str, str]] = {}
    for unit in data["units"]:
        if unit["kind"] in KINDS:
            units_by_item.setdefault(unit["item_id"], {})[unit["kind"]] = unit["rewrite"]
    groups = []
    for item in data["items"]:
        rows = rows_by_item.get(item["item_id"], [])
        if not rows:
            continue
        variants = {ORIGINAL: item["utterance"]}
        variants.update({kind: units_by_item[item["item_id"]][kind] for kind in KINDS
                         if kind in units_by_item.get(item["item_id"], {})})
        groups.append({"item_id": item["item_id"], "rows": [{"hyp_key": row["hyp_key"], "text": row["text"]}
                                                            for row in rows], "variants": variants})
    return groups


def neg_groups(data: dict) -> list[dict]:
    """One group per negation unit: every (variant, hypothesis)."""
    return [{"unit_id": unit["unit_id"], "item_id": unit["item_id"], "slot": unit["slot"],
             "rows": [{"variant": variant, "hyp": hypothesis["key"], "text": hypothesis["text"],
                       "utterance": unit["variants"][variant]}
                      for variant in NEG_VARIANTS for hypothesis in unit["hypotheses"]]}
            for unit in data["neg"]]


def group_pairs(groups: list[dict], negs: list[dict]) -> list[tuple[str, str]]:
    pairs = [(row["text"], utterance) for group in groups for utterance in group["variants"].values()
             for row in group["rows"]]
    return pairs + [(row["text"], row["utterance"]) for group in negs for row in group["rows"]]


def domain_prompts(prompts: dict, name: str) -> dict:
    """Restaurant's prompts, with the header's assistant changed for another domain."""
    return dict(prompts) if name == "restaurant" else dict(prompts, F_header=header(name))


# ---------------------------------------------------------------- domain-para (GPU)


def para_rows(items: list[dict], draws: int = PARA_DRAWS) -> list[tuple[str, int, str]]:
    return [(item["item_id"], draw, item["utterance"]) for item in sorted(items, key=lambda found: found["item_id"])
            for draw in range(draws)]


def first_kept(rows: list[dict], source: str) -> list[dict]:
    """para1 per item: its first kept draw, in the unit schema."""
    chosen: dict[str, dict] = {}
    for row in sorted(rows, key=lambda found: (found["text"], found["sample"])):
        if row["kept"] and row["text"] not in chosen:
            chosen[row["text"]] = row
    return [{"unit_id": f"{item}|para1", "item_id": item, "kind": "para1", "original": row["x"], "rewrite": row["para"],
             "draw": row["sample"], "source": source, "valid": True} for item, row in sorted(chosen.items())]


def cosmetic(original: str, rewrite: str) -> bool:
    """Only case or punctuation changed."""
    squash = lambda text: "".join(char for char in text.lower() if char.isalnum())
    return squash(original) == squash(rewrite)


def run_domain_para(root: Path, *, model_key: str, domains: list[str], derived: Path | None = None,
                    results_root: Path | None = None, batch_size: int = 128, first_items: int | None = None,
                    dtype: str = "bfloat16", device: str | None = None, model=None, tokenizer=None,
                    now: datetime | None = None) -> dict:
    from robust_likelihood.lmcore import load_model, pick_device
    from robust_likelihood.multiwoz import DERIVED_DIR, RESULTS_DIR
    from robust_likelihood.multiwoz.dec_augment import check_paraphrase, paraphrase_rows
    from robust_likelihood.multiwoz.sim import load_sim_config

    derived = derived or root / DERIVED_DIR
    results_root = results_root or root / RESULTS_DIR
    spec = load_sim_config(root)["models"][model_key]
    started = now or datetime.now(timezone.utc)
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    smoke = bool(first_items)
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"])
    if model is None:
        model = load_model(spec["id"], spec["revision"], dtype, pick_device(device))
    report = {}
    for name in domains:
        if name == "restaurant":
            report[name] = "Claude para1 (derived/rewrites.jsonl), written by domain-build"
            continue
        items = read_jsonl(domain_dir(derived, name) / "items.jsonl")
        if first_items:
            items = items[:first_items]
        extractor = DomainExtractor(name, read_json(domain_dir(derived, name) / "pools.json"))
        summary = paraphrase_rows(
            root, model_key=model_key, rows=para_rows(items), check=lambda x, para: check_paraphrase(x, para, extractor),
            seed_label=f"domain-para:{name}", run_root=results_root, out_file=None, smoke=smoke, batch_size=batch_size,
            dtype=dtype, device=device, model=model, tokenizer=tokenizer, now=started, seed=SEED,
            run_name=f"{stamp}-dompara-{name}" + ("-smoke" if smoke else ""),
            extra={"domain": name, "draws_per_turn": PARA_DRAWS})
        drawn = read_jsonl(Path(summary["run_dir"]) / "paraphrases.jsonl")
        units = first_kept(drawn, model_key)
        if not smoke:
            write_jsonl(domain_dir(derived, name) / PARA_FILE, units)
        report[name] = summary | {"items": len(items), "para1": len(units),
                                  "cosmetic_only": sum(cosmetic(unit["original"], unit["rewrite"]) for unit in units),
                                  "first_draw": dict(Counter(unit["draw"] for unit in units))}
        write_json(Path(summary["run_dir"]) / "para1_summary.json", report[name])
    return report


# ---------------------------------------------------------------- domain-score (GPU)


def run_domain_score(root: Path, *, model_keys: list[str], domains: list[str], derived: Path | None = None,
                     results_root: Path | None = None, first_items: int | None = None, dtype: str = "bfloat16",
                     device: str | None = None, model=None, tokenizer=None, now: datetime | None = None) -> dict:
    """One run folder per model: <UTC>-domscore-<model>[-smoke]."""
    from robust_likelihood.multiwoz import DERIVED_DIR, RESULTS_DIR
    from robust_likelihood.multiwoz.sim import load_sim_config

    derived = derived or root / DERIVED_DIR
    config = load_sim_config(root)
    data = {name: load_domain(derived, name, first_items) for name in domains}
    report = {}
    for key in model_keys:
        if key not in SCORE_MODELS:
            raise ValueError(f"A5 scores with {SCORE_MODELS}")
        report[key] = score_model(root, key, config, data, results_root=results_root or root / RESULTS_DIR,
                                  smoke=bool(first_items), dtype=dtype, device=device, model=model,
                                  tokenizer=tokenizer, now=now)
    return report


def score_model(root: Path, key: str, config: dict, data: dict, *, results_root: Path, smoke: bool, dtype: str,
                device: str | None, model=None, tokenizer=None, now: datetime | None = None) -> dict:
    from robust_likelihood.lmcore import load_model, pick_device, surprisals
    from robust_likelihood.multiwoz.jev_run import git_state
    from robust_likelihood.multiwoz.sim import SimFormat

    spec = config["models"][key]
    started = now or datetime.now(timezone.utc)
    clock = time.monotonic()
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"])
    formats = {name: SimFormat(tokenizer, spec, "F", domain_prompts(config["prompts"], name), block["fewshot"])
               for name, block in data.items()}
    plans = {name: (item_groups(block), neg_groups(block)) for name, block in data.items()}
    checks = {}
    failed_all = []
    for name, (groups, negs) in plans.items():
        pairs = group_pairs(groups, negs)
        failed = [(text, utterance) for text, utterance in pairs if not formats[name].boundary_holds(text, utterance)]
        failed_all += [{"domain": name, "text": text, "utterance": utterance} for text, utterance in failed]
        checks[name] = {"pairs": len(pairs), "boundary_failures": len(failed),
                        "boundary_failure_rate": len(failed) / len(pairs) if pairs else 0.0,
                        "item_groups": len(groups), "neg_groups": len(negs),
                        "variants": dict(Counter(kind for group in groups for kind in group["variants"]))}
    run_dir = results_root / (f"{started.strftime('%Y%m%dT%H%M%SZ')}-domscore-{key}" + ("-smoke" if smoke else ""))
    limit = float(config["format_check"]["boundary_failure_limit"])
    manifest = {"kind": "domain-score", "plan": "docs/week_jan04_plan.md A5",
                "quantity": "Surprisal S in nats, format F, the domain's header and few-shot examples",
                "model_key": key, "model": spec["id"], "revision": spec["revision"], "dtype": dtype,
                "git": git_state(root), "domains": sorted(data), "smoke": smoke,
                "headers": {name: formats[name].prompts["F_header"] for name in data},
                "fewshot": {name: [example.get("dialogue_id") for example in block["fewshot"]]
                            for name, block in data.items()},
                "prefix_example": {name: formats[name].prefix_text("H") for name in data},
                "batching": "one batch per item (every hypothesis x the turn, typo1, fill1, para1) and per negation "
                            "unit (four variants x its hypotheses)",
                "checks": checks, "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"), "stage_seconds": {}}
    write_json(run_dir / "manifest.json", manifest)
    if failed_all:
        write_jsonl(run_dir / "boundary_failures.jsonl", failed_all)
    if any(block["boundary_failure_rate"] > limit for block in checks.values()):
        raise RuntimeError(f"domain-score boundary check failed: {checks}")
    import torch
    import transformers

    if model is None:
        model = load_model(spec["id"], spec["revision"], dtype, pick_device(device))
    model.eval()
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    manifest.update({"device": str(next(model.parameters()).device),
                     "versions": {"python": platform.python_version(), "torch": torch.__version__,
                                  "transformers": transformers.__version__}})
    scores, negscores, counts = [], [], {}
    for name, (groups, negs) in plans.items():
        sim_format = formats[name]
        stage = time.monotonic()
        sequences_total = 0
        for group in groups:
            pairs = [(row, kind, utterance) for kind, utterance in group["variants"].items() for row in group["rows"]]
            sequences = [sim_format.scored(row["text"], utterance) for row, _, utterance in pairs]
            values = surprisals(model, sequences, len(sequences), pad)  # one batch per item
            sequences_total += len(sequences)
            for (row, kind, _), value, (tokens, first) in zip(pairs, values, sequences):
                scores.append({"domain": name, "item_id": group["item_id"], "hyp_key": row["hyp_key"],
                               "variant": kind, "S": value, "tokens": len(tokens) - first, "batch": len(sequences)})
        item_seconds = time.monotonic() - stage
        stage = time.monotonic()
        neg_total = 0
        for group in negs:
            sequences = [sim_format.scored(row["text"], row["utterance"]) for row in group["rows"]]
            values = surprisals(model, sequences, len(sequences), pad)  # one batch per unit
            neg_total += len(sequences)
            for row, value, (tokens, first) in zip(group["rows"], values, sequences):
                negscores.append({"domain": name, "unit_id": group["unit_id"], "item_id": group["item_id"],
                                  "slot": group["slot"], "variant": row["variant"], "hyp": row["hyp"], "S": value,
                                  "tokens": len(tokens) - first, "batch": len(sequences)})
        neg_seconds = time.monotonic() - stage
        counts[name] = {"item_sequences": sequences_total, "neg_sequences": neg_total}
        manifest["stage_seconds"][name] = {
            "items": round(item_seconds, 1), "negation": round(neg_seconds, 1),
            "item_sequences_per_second": sequences_total / item_seconds if item_seconds > 0 else None,
            "neg_sequences_per_second": neg_total / neg_seconds if neg_seconds > 0 else None}
        write_json(run_dir / "manifest.json", manifest)
    write_jsonl(run_dir / "scores.jsonl", scores)
    write_jsonl(run_dir / "negscore.jsonl", negscores)
    manifest.update({"counts": counts, "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                     "elapsed_seconds": round(time.monotonic() - clock, 1)})
    write_json(run_dir / "manifest.json", manifest)
    return {"run_dir": str(run_dir), "counts": counts, "stage_seconds": manifest["stage_seconds"]}
