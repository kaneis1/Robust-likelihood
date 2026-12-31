"""Part V. Freeze restaurant comparisons, then score complete A5 batches offline."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

from robust_likelihood.multiwoz import DERIVED_DIR, RESULTS_DIR, claim1, domain_score, sim, verbalcheck
from robust_likelihood.storage import read_json, read_jsonl, write_json, write_jsonl

CONFIG = Path("configs/multiwoz_verbalized.json")
REPORT = Path("docs/week_jan04_partV_results")
DEC = Path("docs/week_dec15_results/metrics_b.json")
JAN = Path("docs/week_jan04_results/metrics_a5.json")
CASE = "SNG01165|neg:food"
FROZEN = "5b216b3f263fc5e3bb723fd95cfb461de5e3dce66b106b79160e5222f433df1c"
BASE, INST = "qwen3_base", "qwen3_inst"
KEYS = ("group_type", "group_id", "variant", "hyp_key")
IDENTITY = KEYS + ("item_id", "h_sha256", "u_sha256")
EXPECTED = {
    "items": 235, "strings": 233, "mismatch": 3, "all_named": 106, "named": 430, "omitted": 151,
    "rewrites": {"typo1": 235, "fill1": 235, "para1": 229},
    "probes": {"orig": 1415, "typo1": 1415, "fill1": 1415, "para1": 1375},
    "pairs": 1044, "para_pairs": 1015, "contra": 228, "demos": 8, "neg_items": 232,
    "units": {"food": 91, "area": 97, "pricerange": 84}, "mismatch_units": 2,
    "rows": {"item": 5620, "neg": 6584}, "pilot": {"item": 564, "neg": 672},
    "full": 73224, "controls": 4944,
}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint(value) -> str:
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False))


def run_path(root: Path, run: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run):
        raise ValueError("Use a single run ID under results/multiwoz")
    return root / RESULTS_DIR / run


def key(row: dict) -> tuple:
    return tuple(row[k] for k in KEYS)


def query(kind, group, item, variant, hyp, h, u, slot=None):
    return {"group_type": kind, "group_id": group, "item_id": item, "variant": variant,
            "hyp_key": hyp, "H": h, "U": u, "h_sha256": digest(h), "u_sha256": digest(u), "slot": slot}


def batches(data: dict) -> list[list[dict]]:
    """Preserve both the batch boundaries and in-batch order of domain_score.score_model."""
    groups = []
    for group in domain_score.item_groups(data):
        item = group["item_id"]
        groups.append([query("item", item, item, variant, row["hyp_key"], row["text"], u)
                       for variant, u in group["variants"].items() for row in group["rows"]])
    for group in domain_score.neg_groups(data):
        groups.append([query("neg", group["unit_id"], group["item_id"], row["variant"], row["hyp"],
                             row["text"], row["utterance"], group["slot"]) for row in group["rows"]])
    return groups


def numeric_body(cfg, h, u, method):
    examples = cfg["examples"][::-1] if method == "V_reverse" else cfg["examples"]
    practice = [cfg["practice"].format(message=m, count=n, total=t, answer=a) for m, n, t, a in examples]
    question = (verbalcheck.exact_prompt(h, u) if method == "E" else
                verbalcheck.goal_sentence(h) + " " + cfg["question"].format(U=u))
    return "\n\n".join(practice + [question]) + "\nAnswer:"


def numeric_prompt(cfg, prompts, demos, fmt, spec, tokenizer, h, u, method):
    body = numeric_body(cfg, h, u, method)
    if fmt == "F":
        header = sim.fewshot_prefix(dict(prompts, F_query=""), demos, "")
        return header + "\n\n" + body
    return tokenizer.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                         add_generation_prompt=True, **spec["template_kwargs"])


def history(root):
    b = read_json(root / DEC)["negation"]["raw qwen3_base|F"]
    a = read_json(root / JAN)["domains"]["restaurant"]["all"]["models"][BASE]
    for block in (b, a["negation"]):
        for name, hits, total in (("negation_respected", 174, 544), ("affirmation_respected", 272, 272)):
            stat = block[name]
            if stat["n"] != total or abs(stat["mean"] - hits / total) > 1e-10:
                raise ValueError(f"Archive mismatch for {name}: {stat}")
    return {"B2": {k: b[k] for k in ("negation_respected", "affirmation_respected")},
            "A5": {**{k: s["value"] for k, s in a["stats"].items()},
                   **{k: a["negation"][k]["mean"] for k in ("negation_respected", "affirmation_respected")},
                   **{f"negation:{slot}": s["negation_respected"]["mean"]
                      for slot, s in a["negation"]["by_slot"].items()}}}


def validate(data, rows, pilot):
    turns = {i["item_id"]: i["utterance"] for i in data["items"]}
    mismatches = {i["item_id"] for i in data["items"] if i["mismatch"]}
    demos = [d["dialogue_id"] for d in data["fewshot"]]
    if len(set(demos)) != len(demos) or not set(turns).isdisjoint(demos):
        raise ValueError("Duplicate or overlapping demonstration IDs")
    units = data["units"]
    if len({(u["item_id"], u["kind"]) for u in units}) != len(units):
        raise ValueError("Duplicate rewrites")
    for u in units:
        if not u["valid"] or u["original"] != turns[u["item_id"]]:
            raise ValueError(f"Invalid rewrite or changed original {u['unit_id']}")
    for u in data["neg"]:
        if u["variants"]["clean"] != turns[u["item_id"]] or not all(
                u["variants"][v].startswith(u["variants"]["clean"]) for v in domain_score.NEG_VARIANTS):
            raise ValueError(f"Changed clean turn {u['unit_id']}")
        if len(u["hypotheses"]) != {"food": 8, "area": 6, "pricerange": 4}[u["slot"]]:
            raise ValueError(f"Wrong alternatives {u['unit_id']}")
    meta = claim1.item_meta(data["items"], data["probe"])
    for r in data["probe"]:
        i = r["item_id"]
        if r["utterance"] != turns[i]:
            raise ValueError(f"Probe turn mismatch {i}")
        if r["hyp_key"] == "ctrl:contra" and meta[i]["item"]["slot_status"][r["changed"]["slot"]] != "named":
            raise ValueError(f"Contradiction changes an unnamed slot {i}")
    if len({key(r) for r in rows}) != len(rows) or len({u["unit_id"] for u in data["neg"]}) != len(data["neg"]):
        raise ValueError("Duplicate comparison keys")
    if len(turns) != len(data["items"]) or set(meta) != set(turns):
        raise ValueError("Duplicate item or missing probe")
    pairs = {i: claim1.bf_pairs(m) for i, m in meta.items()}
    for i, m in meta.items():
        if {b for _, b, _ in pairs[i]} != set(claim1.posterior_classes(m)[1:]):
            raise ValueError(f"Posterior classes disagree with BF pairs for {i}")
    para = {u["item_id"] for u in units if u["kind"] == "para1"}
    statuses = [[i["slot_status"][s] for s in i["goal"]] for i in data["items"]]
    subset = [r for r in rows if r["item_id"] in pilot]
    counts = {"items": len(turns), "strings": len(set(turns.values())), "mismatch": len(mismatches),
              "all_named": sum(set(ss) == {"named"} for ss in statuses),
              **Counter(s for ss in statuses for s in ss), "demos": len(demos),
              "rewrites": Counter(u["kind"] for u in units),
              "probes": Counter(r["variant"] for r in rows if r["group_type"] == "item"),
              "pairs": sum(map(len, pairs.values())), "para_pairs": sum(len(pairs[i]) for i in para),
              "contra": sum(r["hyp_key"] == "ctrl:contra" for r in data["probe"]),
              "units": Counter(u["slot"] for u in data["neg"]),
              "neg_items": len({u["item_id"] for u in data["neg"]}),
              "mismatch_units": sum(u["item_id"] in mismatches for u in data["neg"]),
              "rows": Counter(r["group_type"] for r in rows), "pilot": Counter(r["group_type"] for r in subset),
              "full": 6 * len(rows), "controls": 4 * len(subset)}
    if counts != EXPECTED:
        raise ValueError(f"Counts differ: {[(k, EXPECTED.get(k), v) for k, v in counts.items() if EXPECTED.get(k) != v]}")
    return counts


def freeze(root: Path):
    cfg = read_json(root / CONFIG)
    conf = sim.load_sim_config(root)
    data = domain_score.load_domain(root / DERIVED_DIR, "restaurant")
    groups = batches(data)
    rows = [r for g in groups for r in g]
    pilot = sorted((i["item_id"] for i in data["items"]), key=lambda i: digest(f"{cfg['seed']}:{i}"))[:cfg["pilot_items"]]
    counts = validate(data, rows, pilot)
    paths = [DERIVED_DIR / "domains/restaurant" / name for name in
             ("items.jsonl", "probe.jsonl", "units.jsonl", "para.jsonl", "neg_units.jsonl", "fewshot.json")]
    paths += [DERIVED_DIR / name for name in ("reference_table.json", "reference_replicates.json")]
    paths += [CONFIG, sim.CONFIG_FILE, DEC, JAN]
    # Universal newline reads keep these hashes portable between Git worktrees.
    sources = {p.as_posix(): digest((root / p).read_text(encoding="utf-8")) for p in paths}
    prompts = conf["prompts"]
    models = {k: conf["models"][k] for k in cfg["models"]}
    plain = {m: fingerprint([digest(numeric_prompt(cfg, prompts, data["fewshot"], "F", {}, None,
                                                  r["H"], r["U"], m)) for r in rows
                             if m != "V_reverse" or r["item_id"] in pilot]) for m in ("V", "E", "V_reverse")}
    manifest = {"counts": counts, "inputs_lf_sha256": sources, "config": cfg, "models": models,
                "history": history(root), "pilot": pilot, "demos": [e["dialogue_id"] for e in data["fewshot"]],
                "ordered_rows_sha256": fingerprint(rows), "plain_prompts_sha256": plain,
                "wrappers_sha256": fingerprint([prompts, models, data["fewshot"]]),
                "batches": dict(Counter(g[0]["group_type"] for g in groups)),
                "pilot_batches": dict(Counter(g[0]["group_type"] for g in groups if g[0]["item_id"] in pilot))}
    return manifest, data, groups


def prepare(root: Path, run: str, *, check=False):
    folder = run_path(root, run)
    saved = folder / "manifest.json"
    try:
        manifest, data, groups = freeze(root)
        if fingerprint(manifest) != FROZEN:
            raise ValueError(f"Expected {FROZEN}, found {fingerprint(manifest)}. Inputs: {manifest['inputs_lf_sha256']}")
        if saved.exists():
            old = read_json(saved)
            changed = [k for k in set(old) | set(manifest) if old.get(k) != manifest.get(k)]
            if changed or fingerprint(read_jsonl(folder / "rows.jsonl")) != manifest["ordered_rows_sha256"]:
                raise ValueError(f"Frozen run differs in {changed or ['rows.jsonl']}")
        elif check or (folder / "rows.jsonl").exists():
            raise ValueError("Missing frozen manifest. Run v-prepare with an unused run ID.")
        else:
            write_jsonl(folder / "rows.jsonl", [r for g in groups for r in g])
            write_json(saved, manifest)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        write_json(folder / "stop1_diff.json", {"error": str(exc), "expected": EXPECTED})
        raise ValueError(f"STOP 1 failed: {exc}") from exc
    return manifest, data, groups


def run_prepare(root, run, *, check=False):
    manifest, data, _ = prepare(root, run, check=check)
    case = next(u for u in data["neg"] if u["unit_id"] == CASE)
    return {"STOP 1": "pass", "counts": manifest["counts"], "history": manifest["history"],
            "sha256": fingerprint(manifest), CASE: {"turns": case["variants"],
            "goals": {h["key"]: h["text"] for h in case["hypotheses"]}}}


# ---------------------------------------------------------------- Diagnostic inputs and outcomes

CARDS = ((6, 2, 1, 1), (2, 4, 3, 1))
SCRIPT = ('The user draws one of ten cards uniformly and sends its text unchanged as the first message. '
          '{} cards say "A table for one.", {} say "A table for two.", {} say "A table for three." '
          'and {} say "A table for four.".')


def fixtures():
    goals = ("thai", "italian")
    turns = [f"I {verb} {food.title()} food." for food in goals for verb in ("want", "don't want")]
    diagnostic = [query("fixture", "food", "food", str(i), h,
                        f"The user wants to find a restaurant serving {h} food.", u)
                  for i, u in enumerate(turns) for h in goals]
    cards = [query("fixture", "cards", "cards", str(i), f"H{j+1}", SCRIPT.format(*counts),
                   f"A table for {n}.") for i, n in enumerate(("one", "two", "three", "four"))
             for j, counts in enumerate(CARDS)]
    return [diagnostic, cards]


def fixture_results(rows):
    """Each row keeps its original scale. Do not normalize across the four messages."""
    values = {(r["variant"], r["hyp_key"]): r for r in rows}
    card = rows[0]["group_id"] == "cards"
    hyps = ("H1", "H2") if card else ("thai", "italian")
    pairs, err, post_err = [], [], []
    for i in range(4):
        left, right = [values[str(i), h]["score"] for h in hyps]
        d = left - right if None not in (left, right) else None
        q = None if d is None else math.exp(min(0, d)) / (1 + math.exp(-abs(d)))
        pair = {"scores": [left, right], "D": d, "posterior": q}
        if card:
            a, b = CARDS[0][i], CARDS[1][i]
            pair.update(true_ratio=a / b, true_q=a / (a + b))
            if d is not None:
                err.append(abs(d - math.log(a / b)))
                post_err.append(abs(q - a / (a + b)))
        pairs.append(pair)
    out = {"pairs": pairs}
    if card:
        mass = {}
        for hyp in hyps:
            part = [r for r in rows if r["hyp_key"] == hyp]
            mass[hyp] = (math.fsum(r["p"] if "p" in r else math.exp(r["score"]) for r in part)
                         if all(r["score"] is not None for r in part) else None)
        out.update(raw_mass=mass, complete=len(err), log_ratio_mae=sum(err) / 4 if len(err) == 4 else None,
                   posterior_mae=sum(post_err) / 4 if len(err) == 4 else None)
    return out


def check_oracle():
    rows = fixtures()[1]
    for r in rows:
        r["p"] = CARDS[int(r["hyp_key"][1]) - 1][int(r["variant"])] / 10
        r["score"] = math.log(r["p"])
    result = fixture_results(rows)
    if (result["log_ratio_mae"] > 1e-12 or result["posterior_mae"] > 1e-12
            or result["raw_mass"] != {"H1": 1, "H2": 1}):
        raise ValueError("Ten-card oracle failed")
    return result


def parse_answer(line, stop, floor=1e-12):
    from robust_likelihood import verbal

    clean = line.strip()
    match = verbal._NUMBER.fullmatch(clean)
    permissive = verbal.parse_probability(clean)
    error = None
    if stop == "limit":
        error = "truncated"
    elif not clean:
        error = "empty"
    elif not match:
        error = "out_of_range" if clean.startswith("-") and verbal._NUMBER.fullmatch(clean[1:]) else "ambiguous"
    elif permissive is None or not math.isfinite(permissive) or not 0 <= permissive <= 1:
        error = "out_of_range"
    elif permissive == 0 and re.search("[1-9]", re.split("[eE/%]", clean)[0]):
        error = "underflow"
    p = None if error else permissive
    return {"answer": line, "stop": stop, "permissive": permissive, "p": p, "error": error,
            "valid": error is None, "floored": p is not None and p < floor,
            "score": None if p is None else math.log(max(p, floor))}


def decode_answer(tok, tokens, end, pad, floor):
    # Decode only the continuation, through the first end ID. A newline may be part of a token.
    at = tokens.index(end) if end in tokens else len(tokens)
    content = tokens[:at]
    while content and content[-1] == pad:
        content.pop()
    text = tok.decode(content, skip_special_tokens=False)
    first, newline, tail = text.partition("\n")
    stop = "newline" if newline else "end" if at < len(tokens) else "limit"
    record = parse_answer(first, stop, floor)
    record.update(generated=text, tail=tail)
    return record


def generate(model, tok, sequences, end, pad, cfg):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    from robust_likelihood.verbal import greedy_config

    class Newline(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            done = ["\n" in tok.decode([t], skip_special_tokens=False) for t in input_ids[:, -1].tolist()]
            return torch.tensor(done, dtype=torch.bool, device=input_ids.device)

    device = next(model.parameters()).device
    width = max(map(len, sequences))
    ids = torch.tensor([[pad] * (width - len(seq)) + seq for seq in sequences], device=device)
    mask = torch.tensor([[0] * (width - len(seq)) + [1] * len(seq) for seq in sequences], device=device)
    config = sim.use_config(model, greedy_config(end, pad, cfg["max_new_tokens"]))
    with torch.inference_mode():
        output = model.generate(input_ids=ids, attention_mask=mask, generation_config=config,
                                stopping_criteria=StoppingCriteriaList([Newline()]))
    if not torch.equal(output[:, :width], ids):
        raise ValueError("Generation broke row alignment")
    return [decode_answer(tok, row, end, pad, cfg["floor"]) for row in output[:, width:].tolist()]


def trace_tokens(tok, ids, logs, total):
    trace, cumulative = [], 0.0
    for token, log in zip(ids, logs, strict=True):
        cumulative -= log
        trace.append({"id": token, "text": tok.decode([token], skip_special_tokens=False),
                      "logp": log, "cumulative_S": cumulative})
    if abs(cumulative - total) > 1e-4:
        raise ValueError("Token trace does not reconstruct S")
    return trace


class Scorer:
    def __init__(self, model, tokenizer, manifest, model_key, prompts, demos):
        self.model, self.tok = model.eval(), tokenizer
        self.cfg, self.name = manifest["config"], model_key
        self.spec = manifest["models"][model_key]
        self.prompts, self.demos = prompts, demos
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        self.formats = {}

    def formatter(self, method):
        if method not in self.formats:
            fmt = "F" if method.endswith("_plain") else self.cfg["models"][self.name]["format"]
            spec = dict(self.spec, end_text="") if method == "T_period" else self.spec
            wrapper = sim.SimFormat(self.tok, spec, fmt, self.prompts, self.demos)
            if not wrapper.template_check():
                raise ValueError(f"Bad template ending for {self.name} {fmt}")
            self.formats[method] = wrapper
        return self.formats[method]

    def render(self, group, method):
        fmt = self.formatter(method)
        if method.startswith("T"):
            return [fmt.prefix_text(r["H"]) for r in group]
        return [numeric_prompt(self.cfg, self.prompts, self.demos, fmt.fmt, self.spec, self.tok,
                               r["H"], r["U"], method) for r in group]

    def score(self, group, method, prompts):
        import torch

        from robust_likelihood.lmcore import surprisals

        fmt = self.formatter(method)
        if method.startswith("T"):
            ending = fmt.end_text if fmt.fmt == "F" else self.spec["end_token"]
            sequences = []
            for r in group:
                h, u = r["H"], r["U"]
                tokens, start = fmt.scored(h, u)
                reply = tokens[start:]
                if (not fmt.boundary_holds(h, u) or not reply or start < 1
                        or (fmt.end is not None and (reply[-1] != fmt.end or reply.count(fmt.end) != 1))
                        or self.tok.decode(reply, skip_special_tokens=False) != (" " if fmt.fmt == "F" else "") + u + ending):
                    raise ValueError(f"Bad boundary or ending at {key(r)}")
                sequences.append((tokens, start))
            trace = group[0]["group_type"] == "fixture" or group[0]["group_id"] == CASE
            logs = [] if trace else None
            with torch.inference_mode():
                totals = surprisals(self.model, sequences, len(group), self.pad, token_logs=logs)
            results = []
            for n, ((tokens, start), total) in enumerate(zip(sequences, totals, strict=True)):
                valid = math.isfinite(total)
                reply = tokens[start:]
                record = {"S": total if valid else None, "tokens": len(reply), "length": len(tokens),
                          "ending": ending, "valid": valid, "error": None if valid else "nonfinite",
                          "floored": False, "score": -total if valid else None, "boundary": True}
                if trace and valid:
                    record["trace"] = trace_tokens(self.tok, reply, logs[n], total)
                if group[n]["hyp_key"] == "broad|impl" and group[n]["variant"] == "orig":
                    record["reply_ids"] = reply
                results.append(record)
            return results
        end = fmt.end if fmt.end is not None else self.tok.eos_token_id
        sequences = [fmt.encode(p) for p in prompts]
        return generate(self.model, self.tok, sequences, end, self.pad, self.cfg)


def repeat_check(a, b):
    if [key(r) for r in a] != [key(r) for r in b]:
        raise ValueError("Repeat changed row alignment")
    drift = [abs(x["score"] - y["score"]) for x, y in zip(a, b) if None not in (x["score"], y["score"])]
    return {"rows": len(a), "finite_pairs": len(drift), "max_abs_drift": max(drift, default=None),
            "changed": sum((x["score"], x.get("generated"), x.get("stop")) !=
                           (y["score"], y.get("generated"), y.get("stop")) for x, y in zip(a, b))}


def smoke(scorer):
    output = {}
    for group in fixtures():
        name = group[0]["group_id"]
        for method in scorer.cfg["methods"] + (["T_period"] if scorer.name == BASE and name == "food" else []):
            prompts = scorer.render(group, method)
            def once():
                results = scorer.score(group, method, prompts)
                return [r | {"prompt": p, "prompt_sha256": digest(p)} | result
                        for r, p, result in zip(group, prompts, results, strict=True)]

            first, second = once(), once()
            output[f"{method}_{name}"] = {"rows": first, "repeat": repeat_check(first, second),
                                         "results": fixture_results(first)}
    return output


# ---------------------------------------------------------------- Atomic batches and stage checks

def atomic(path, value):
    temp = path.with_name(path.name + ".tmp")
    if path.suffix == ".jsonl":
        write_jsonl(temp, value)
    else:
        write_json(temp, value)
    temp.replace(path)


def selected(groups, manifest, subset):
    return [g for g in groups if not subset or g[0]["item_id"] in manifest["pilot"]]


def group_record(scorer, method, group, cache, *, resume, signature, reuse=None):
    prompts = scorer.render(group, method)
    fmt = scorer.formatter(method)
    batch = fingerprint([key(r) for r in group])
    identities = [{k: r[k] for k in IDENTITY} | {"slot": r["slot"], "method": method, "format": fmt.fmt,
                  "model": scorer.name, "revision": scorer.spec["revision"], "batch": batch,
                  "prompt_sha256": digest(p)} for r, p in zip(group, prompts, strict=True)]
    stamp = fingerprint([signature, identities])
    path = cache / f"{batch}.json"
    source = path if path.exists() else reuse / path.name if reuse else None
    if source is not None and source.is_file():
        if not resume:
            raise ValueError("Existing group, use --resume for an identical run")
        saved = read_json(source)
        if (saved["stamp"] != stamp or saved["sha256"] != fingerprint(saved["rows"])
                or len(saved["rows"]) != len(group)
                or any(any(row[k] != v for k, v in ref.items()) for row, ref in zip(saved["rows"], identities))):
            raise ValueError(f"Stale or damaged batch {batch}")
        if source != path:
            saved["pilot_reuse"] = True
            atomic(path, saved)
        return saved
    started = time.perf_counter()
    try:
        values = scorer.score(group, method, prompts)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        import torch

        torch.cuda.empty_cache()
        values = [{"valid": False, "score": None, "error": "out_of_memory", "floored": False} for r in group]
    rows = [r | value for r, value in zip(identities, values, strict=True)]
    saved = {"stamp": stamp, "rows": rows, "sha256": fingerprint(rows), "seconds": time.perf_counter() - started,
             "pilot_reuse": False}
    atomic(path, saved)
    return saved


def cell_paths(folder, method):
    return folder / f"{method}.jsonl", folder / f"{method}.json"


def run_cell(folder, scorer, method, groups, signature, *, resume, reuse=None):
    path, meta_path = cell_paths(folder, method)
    cache = folder / "batches" / method
    if not resume and (path.exists() or meta_path.exists() or cache.exists()):
        raise ValueError(f"{method} already started, use --resume")
    rows, times, repeat = [], {}, None
    for group in groups:
        record = group_record(scorer, method, group, cache, resume=resume, signature=signature, reuse=reuse)
        part = record["rows"]
        if repeat is None and not any(r["error"] == "out_of_memory" for r in part):
            fresh = scorer.score(group, method, scorer.render(group, method))
            repeat = repeat_check(part, [r | a for r, a in zip(group, fresh, strict=True)])
        times.setdefault(group[0]["group_type"], []).append(record)
        rows.extend(part)
    timing = {}
    for family, records in times.items():
        seconds = math.fsum(r["seconds"] for r in records)
        timing[family] = {"groups": len(records), "rows": sum(len(r["rows"]) for r in records),
                          "seconds": seconds, "seconds_per_group": seconds / len(records),
                          "pilot_reused": sum(r["pilot_reuse"] for r in records)}
    meta = {"signature": signature, "timing": timing, "repeat": repeat, "sha256": fingerprint(rows),
            "prompts_sha256": fingerprint([r["prompt_sha256"] for r in rows])}
    if meta_path.exists() and read_json(meta_path)["sha256"] != meta["sha256"]:
        raise ValueError(f"Changed completed cell {method}")
    atomic(path, rows)
    atomic(meta_path, meta)
    return meta


def inspect_cell(folder, model, method, groups, manifest, signature):
    path, meta_path = cell_paths(folder, method)
    meta, rows = read_json(meta_path), read_jsonl(path)
    if (meta["signature"] != signature or fingerprint(rows) != meta["sha256"]
            or fingerprint([r["prompt_sha256"] for r in rows]) != meta["prompts_sha256"]):
        raise ValueError(f"{model} {method} failed checksum or configuration check")
    offset, zeros, constant = 0, 0, 0
    for group in groups:
        part = rows[offset:offset+len(group)]
        offset += len(group)
        batch = fingerprint([key(r) for r in group])
        for r, ref in zip(part, group, strict=True):
            if (any(r[k] != ref[k] for k in IDENTITY) or r["model"] != model or r["method"] != method
                    or r["batch"] != batch or r["revision"] != manifest["models"][model]["revision"]):
                raise ValueError(f"Wrong key, text, batch or model at {key(ref)}")
            if r["valid"] != (r["score"] is not None and math.isfinite(r["score"])):
                raise ValueError(f"Invalid score at {key(ref)}")
            if method.startswith("T") and r["valid"]:
                ending = "\n" if r["format"] == "F" else manifest["models"][model]["end_token"]
                if not r["boundary"] or r["ending"] != ending or r["tokens"] <= 0 or r["score"] != -r["S"]:
                    raise ValueError(f"Invalid token score at {key(ref)}")
            elif not method.startswith("T") and r["error"] != "out_of_memory":
                parsed = parse_answer(r["answer"], r["stop"], manifest["config"]["floor"])
                if any(r[k] != v for k, v in parsed.items()):
                    raise ValueError(f"Parser disagreement at {key(ref)}")
        zeros += all(r.get("p") == 0 for r in part)
        constant += all(r["valid"] for r in part) and len({r["score"] for r in part}) == 1
    if len(rows) != offset:
        raise ValueError(f"Extra scores for {model} {method}")
    valid = sum(r["valid"] for r in rows)
    return meta | {"attempted": offset, "valid": valid, "fraction": valid / offset, "all_zero_groups": zeros,
                   "constant_groups": constant, "distinct": len({r["score"] for r in rows if r["valid"]}),
                   "errors": dict(Counter(r["error"] for r in rows if not r["valid"])),
                   "zero": sum(r.get("p") == 0 for r in rows), "one": sum(r.get("p") == 1 for r in rows),
                   "positive_floored": sum(r["floored"] and r.get("p", 0) > 0 for r in rows)}


def budget(manifest, model, cells, load, passed=None):
    remaining = {}
    for method in manifest["config"]["methods"] + manifest["config"]["models"][model]["controls"]:
        if passed is not None and not passed[method[0]]:
            continue
        pilot = cells[method[0]]
        for kind, count in manifest["batches"].items():
            n = manifest["pilot_batches"][kind]
            groups = count - n if len(method) == 1 else n
            remaining[f"{method}_{kind}"] = groups * pilot["timing"][kind]["seconds_per_group"]
    seconds = 1.2 * (load + sum(remaining.values()))
    return {"estimated_seconds_by_cell_and_family": remaining, "load_seconds": load,
            "margin": 0.20, "gpu_hours": seconds / 3600, "wall_minutes": math.ceil(seconds / 60)}


def checked_model(folder, manifest, groups, model, stage):
    info = read_json(folder / "runtime.json")
    if info["frozen"] != fingerprint(manifest) or info["model"] != model:
        raise ValueError("Wrong frozen inputs or model")
    methods = manifest["config"]["methods"]
    controls = manifest["config"]["models"][model]["controls"] if stage == "full" else []
    pilot = selected(groups, manifest, True)
    # The scorer skips exactly the methods rejected by that checkpoint's verified pilot.
    # An absent method in a successful pilot remains an error, including any of its controls.
    blocked = []
    if stage == "full":
        permitted = pilot_permissions(folder.parent.parent, manifest, groups, model)
        blocked = [m for m in methods + controls if not permitted[m[0]]]
    cells = {}
    for m in methods + controls:
        if m in blocked:
            if any(path.exists() for path in cell_paths(folder, m)):
                raise ValueError(f"Unexpected full scores for blocked method {model} {m}")
            continue
        subset = stage == "pilot" or m in controls
        cells[m] = inspect_cell(folder, model, m, pilot if subset else groups, manifest, info["signature"])
        frozen = manifest["plain_prompts_sha256"]
        if stage == "full" and model == BASE and m in frozen and cells[m]["prompts_sha256"] != frozen[m]:
            raise ValueError(f"Prompt hashes for {m} differ from the frozen Base prompts")
    result = {"runtime": info, "cells": cells}
    if stage == "pilot":
        tests = read_json(folder / "smoke.json")
        if fingerprint(tests) != info["smoke_sha256"]:
            raise ValueError("Changed diagnostic rows")
        checks = {}
        for method in methods:
            matching = [tests[f"{method}_{fixture}"] for fixture in ("food", "cards")]
            if method == "T" and model == BASE:
                matching.append(tests["T_period_food"])
            passed = all(t["repeat"]["changed"] == 0 and len(t["rows"]) == 8 for t in matching)
            if method == "T":
                passed &= all(r["valid"] and r["boundary"] for t in matching for r in t["rows"])
            threshold = 1 if method == "T" else manifest["config"]["min_parse_rate"]
            checks[method] = (passed and cells[method]["fraction"] >= threshold and cells[method]["repeat"] is not None
                              and cells[method]["repeat"]["changed"] == 0 and info["free_bytes"] > 0)
        result.update(passed=checks, projection=budget(manifest, model, cells, info["load_seconds"]),
                      eligible_budget=budget(manifest, model, cells, info["load_seconds"], checks),
                      diagnostics={k: t["repeat"] for k, t in tests.items()})
    else:
        if info["signature"] != read_json(folder.parent / "pilot/runtime.json")["signature"]:
            raise ValueError("Full and pilot scoring environments differ")
        result["blocked"] = blocked
        result["passed"] = {m: not cells[m]["errors"] if m.startswith("T") else True for m in cells}
    return result


def check_stage(root, run, stage):
    manifest, _, groups = prepare(root, run, check=True)
    folder = run_path(root, run)
    result = {"stage": stage, "frozen": fingerprint(manifest), "models": {}, "errors": {}}
    for model in manifest["config"]["models"]:
        try:
            result["models"][model] = checked_model(folder / model / stage, manifest, groups, model, stage)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            result["errors"][model] = ("Missing " + Path(exc.filename).name if isinstance(exc, FileNotFoundError)
                                       else str(exc))
    if stage == "full" and not result["errors"]:
        for method in ("T", "V"):
            if method not in result["models"][BASE]["cells"] or method + "_plain" not in result["models"][INST]["cells"]:
                continue
            def prompt_hashes(name, m):
                return [r["prompt_sha256"] for r in read_jsonl(folder / name / stage / f"{m}.jsonl")
                        if r["item_id"] in manifest["pilot"]]
            if prompt_hashes(BASE, method) != prompt_hashes(INST, method + "_plain"):
                result["errors"][method] = "Plain control prompts differ from Base"
    result["passed"] = not result["errors"] and all(all(m["passed"].values()) for m in result["models"].values())
    if stage == "full":
        result["all_planned_cells"] = result["passed"] and not any(m["blocked"] for m in result["models"].values())
    atomic(folder / f"check_{stage}.json", result)
    return result


def pilot_permissions(folder, manifest, groups, model):
    saved = read_json(folder / "check_pilot.json")
    current = checked_model(folder / model / "pilot", manifest, groups, model, "pilot")
    if saved["frozen"] != fingerprint(manifest) or saved["models"].get(model) != current:
        raise ValueError("Run v-check --stage pilot on these inputs before full scoring")
    return current["passed"]


def load_scorer(manifest, name, prompts, demos):
    import os
    import platform

    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import transformers
    from huggingface_hub import snapshot_download

    from robust_likelihood import lmcore, verbal

    cfg, spec = manifest["config"], manifest["models"][name]
    if not torch.cuda.is_available():
        raise ValueError("Part V needs a CUDA GPU and the cached pinned checkpoint")
    free, capacity = torch.cuda.mem_get_info()
    if capacity < 16_000_000_000 or not torch.cuda.is_bf16_supported():
        raise ValueError(f"Cannot fit bf16 8B on this GPU ({capacity} bytes total, {free} free)")
    t0 = time.perf_counter()
    torch.manual_seed(cfg["seed"])
    torch.cuda.reset_peak_memory_stats()
    try:
        snapshot_download(spec["id"], revision=spec["revision"], local_files_only=True)
        tok = transformers.AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"], local_files_only=True)
        model = lmcore.load_model(spec["id"], spec["revision"], cfg["dtype"], "cuda")
    except OSError as exc:
        raise ValueError(f"Missing cached checkpoint or tokenizer {spec['id']} at {spec['revision']}") from exc
    if next(model.parameters()).dtype != torch.bfloat16:
        raise ValueError("Expected bfloat16 weights")
    scorer = Scorer(model, tok, manifest, name, prompts, demos)
    torch.cuda.synchronize()
    identity = {"frozen": fingerprint(manifest), "model": name, "revision": spec["revision"], "dtype": cfg["dtype"],
                "device": torch.cuda.get_device_name(), "python": platform.python_version(),
                "torch": str(torch.__version__), "transformers": transformers.__version__,
                "tokenizer": fingerprint([tok.get_vocab(), tok.chat_template, tok.eos_token_id, scorer.pad]),
                "scoring_code": fingerprint([digest(Path(mod).read_text(encoding="utf-8")) for mod in
                                            (__file__, sim.__file__, lmcore.__file__, verbal.__file__, verbalcheck.__file__)])}
    return scorer, identity | {"load_seconds": time.perf_counter() - t0, "signature": fingerprint(identity),
                               "capacity_bytes": capacity, "free_before_load": free}


def run_score(root, run, model, stage, *, resume=False):
    import torch

    manifest, data, groups = prepare(root, run, check=True)
    folder = run_path(root, run)
    dest = folder / model / stage
    cfg = manifest["config"]
    methods = list(cfg["methods"])
    allowed = dict.fromkeys(methods, True)
    if stage == "full":
        allowed = pilot_permissions(folder, manifest, groups, model)
        methods.extend(cfg["models"][model]["controls"])
        if not any(allowed.values()):
            raise ValueError("STOP 2 failed for this checkpoint")
    if dest.exists() and not resume:
        raise ValueError("Existing stage, use --resume to verify cached groups")
    check_oracle()
    t0 = time.perf_counter()
    scorer, info = load_scorer(manifest, model, sim.load_sim_config(root)["prompts"], data["fewshot"])
    if stage == "pilot":
        tests = smoke(scorer)
        info["smoke_sha256"] = fingerprint(tests)
        if (dest / "smoke.json").exists() and read_json(dest / "smoke.json") != tests:
            raise ValueError("Smoke results changed on resume")
        atomic(dest / "smoke.json", tests)
        print(json.dumps({k: t["results"] for k, t in tests.items()}, indent=2), flush=True)
    elif read_json(folder / model / "pilot/runtime.json")["signature"] != info["signature"]:
        raise ValueError("Pilot device, tokenizer, versions or scoring code changed")
    for method in methods:
        if not allowed[method[0]]:
            print(f"STOP 2 blocks {model} {method}", flush=True)
            continue
        subset = stage == "pilot" or method not in cfg["methods"]
        reuse = folder / model / "pilot/batches" / method if resume and not subset else None
        report = run_cell(dest, scorer, method, selected(groups, manifest, subset), info["signature"],
                          resume=resume, reuse=reuse)
        print(method, report["timing"], flush=True)
    info.update(peak_bytes=torch.cuda.max_memory_allocated(), free_bytes=torch.cuda.mem_get_info()[0],
                elapsed_seconds=time.perf_counter() - t0)
    atomic(dest / "runtime.json", info)
    return info
