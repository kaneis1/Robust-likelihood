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
