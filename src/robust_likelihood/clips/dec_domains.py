"""Week of 15 Dec, Part D1 (docs/week_dec15_plan.md section 5): CLIPS's pragmatic commands as the
student's domains 2 (mDKG) and 3 (VirtualHome).

- Commands: the prompts of pairs.jsonl's `<domain>_pragmatic` keys, 48 in mDKG and 223 in VH, the empty
  command (prompt "\n", written `(none)`) included in each. The command is the prompt's last `Input:`
  line; the student sees it as h.
- `clips hsample` (GPU): 64 utterances per (domain, command) from the domain's own CLIPS prompt, pure
  sampling (temperature 1, top_p 1, top_k 0, no repetition penalty), stopped at the first newline, at
  most 64 new tokens. Each ended sample is then scored, as CLIPS scores a key (clips.score.encode: the
  output and a newline after the prompt), under its own prompt (S) and under the empty prompt (S_null),
  the domain's null.
- `clips xscore` (GPU): the first 32 usable samples of each command under up to 15 other commands of the
  domain that share a problem with it, drawn with a seeded generator from the union over its problems.
- Pool statistics per domain [Frozen]: H and sigma for `none` (s = S) and `chat` (s = S - S_null) over the
  domain's commands with uniform weights, and the clip at the pooled 0.5% and 99.5% quantiles of T
  (dec_refs.reference_stats, as the restaurant references).
- Training pairs: matched (every usable sample under its own command) and cross, with target
  T = (s - H_d) / sigma_d of their domain, clipped; 5% of the samples (a sample's matched and cross pairs
  together) are validation, split with seed 20261215. Nothing is held out by food in CLIPS.
"""

from __future__ import annotations

import random
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from robust_likelihood.storage import read_jsonl, write_json, write_jsonl

SEED = 20261215
DOMAINS = ("mdkg", "vh")
EMPTY = "(none)"
EMPTY_PROMPT = "\n"
SAMPLES = 64
CROSS_SAMPLES = 32
CROSS_COMMANDS = 15
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0, "max_new_tokens": 64}
STOP = "\n"
DERIVED = Path("data") / "clips" / "derived"
RESULTS = Path("results") / "clips"


def command_of(prompt: str) -> str:
    """The command a pragmatic prompt asks about: its last `Input:` line, or `(none)` for the empty prompt."""
    if prompt == EMPTY_PROMPT:
        return EMPTY
    lines = [line for line in prompt.splitlines() if line.startswith("Input:")]
    if not lines:
        raise ValueError(f"no Input: line in prompt {prompt[:60]!r}")
    return lines[-1][len("Input:"):].strip()


def commands(root: Path, derived: Path | None = None) -> list[dict]:
    """One row per (domain, pragmatic prompt): prompt id and text, command, and the problems that use it."""
    derived = derived or root / DERIVED
    prompts = {row["prompt_id"]: row["prompt"] for row in read_jsonl(derived / "prompts.jsonl")}
    plans: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in read_jsonl(derived / "pairs.jsonl"):
        domain = row["role"].split("_")[0]
        if row["role"] == f"{domain}_pragmatic":
            plans[(domain, row["prompt_id"])].update(use["plan_id"] for use in row["uses"])
    found = []
    for (domain, prompt), used in sorted(plans.items()):
        found.append({"domain": domain, "prompt_id": prompt, "prompt": prompts[prompt],
                      "command": command_of(prompts[prompt]), "plans": sorted(used)})
    for domain in DOMAINS:
        names = [row["command"] for row in found if row["domain"] == domain]
        if len(names) != len(set(names)):
            raise ValueError(f"two {domain} prompts share a command")
    return found


def cross_plan(rows: list[dict], seed: int = SEED, count: int = CROSS_COMMANDS) -> dict[tuple[str, str], list[str]]:
    """(domain, prompt id) -> up to count other prompt ids of the domain that share a problem with it."""
    by_plan: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows:
        for plan in row["plans"]:
            by_plan[(row["domain"], plan)].add(row["prompt_id"])
    found = {}
    for row in rows:
        candidates = sorted(set().union(*(by_plan[(row["domain"], plan)] for plan in row["plans"])) - {row["prompt_id"]})
        rng = random.Random(f"{seed}:clips-xscore:{row['domain']}:{row['prompt_id']}")
        found[(row["domain"], row["prompt_id"])] = sorted(rng.sample(candidates, min(count, len(candidates))))
    return found


def usable(row: dict) -> bool:
    return row.get("S") is not None and bool(row["output"].strip())


# ---------------------------------------------------------------- GPU


def _model(root: Path, model_key: str, device: str | None, tokenizer, model):
    from robust_likelihood.clips.score import load_clips_config
    from robust_likelihood.lmcore import load_model, pick_device

    config = load_clips_config(root)
    spec, settings = config["models"][model_key], config["score"]
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"])
    if model is None:
        model = load_model(spec["id"], spec["revision"], settings["dtype"], pick_device(device))
    model.eval()
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    return spec, settings, tokenizer, model, pad if pad is not None else 0


def _versions() -> dict:
    import platform

    import torch
    import transformers

    return {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__}


def _run_dir(root: Path, out_root: Path | None, started: datetime, kind: str, model_key: str, smoke: bool) -> Path:
    name = f"{started.strftime('%Y%m%dT%H%M%SZ')}-{kind}-{model_key}" + ("-smoke" if smoke else "")
    return (out_root or root / RESULTS) / name


def score_rows(tokenizer, model, pad: int, items: list[tuple[str, str]], max_tokens: int, batch_size: int
               ) -> list[float | None]:
    """S (surprisal, nats) of each (prompt, output) as CLIPS scores a key; None past max_tokens."""
    from robust_likelihood.clips.score import encode
    from robust_likelihood.lmcore import surprisals

    encoded = [encode(tokenizer, prompt, output, max_tokens) for prompt, output in items]
    where = [index for index, found in enumerate(encoded) if found is not None]
    values = surprisals(model, [encoded[index] for index in where], batch_size, pad) if where else []
    found: list[float | None] = [None] * len(items)
    for index, value in zip(where, values):
        found[index] = value
    return found


def draw(model, tokenizer, prompt: str, count: int, config, seed: int) -> list[dict]:
    """count samples of one prompt, each cut at the first newline (stop string, not a warper)."""
    import torch

    from robust_likelihood.lmcore import with_settings

    device = next(model.parameters()).device
    prefix = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    torch.manual_seed(seed)
    ids = torch.tensor([prefix], dtype=torch.long, device=device)
    extra = {"tokenizer": tokenizer} if getattr(config, "stop_strings", None) else {}
    output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                            generation_config=with_settings(config, num_return_sequences=count), **extra)
    found = []
    eos = tokenizer.eos_token or ""
    for row in output[:, len(prefix):].tolist():
        raw = tokenizer.decode(row, skip_special_tokens=False)
        cut = [index for index in (raw.find(STOP), raw.find(eos) if eos else -1) if index >= 0]
        found.append({"output": raw[:min(cut)] if cut else raw, "ended": bool(cut)})
    return found


def run_hsample(root: Path, model_key: str = "qwen3_8b", *, out_root: Path | None = None, limit: int | None = None,
                device: str | None = None, tokenizer=None, model=None, now: datetime | None = None,
                count: int = SAMPLES, batch_size: int | None = None, stop_strings: bool = True) -> dict:
    """D1 samples: count per (domain, command), with S under their own prompt and S_null under the empty one.
    limit keeps the first N commands of each domain (smoke runs). stop_strings False (tests: a tokenizer
    without a vocabulary) generates every token and cuts at the first newline after, the same samples in
    distribution."""
    from robust_likelihood.lmcore import sampling_config, sampling_is_exact, text_seed, with_settings
    from robust_likelihood.multiwoz.jev_run import git_state
    from robust_likelihood.multiwoz.sim import use_config

    started = now or datetime.now(timezone.utc)
    clock = time.monotonic()
    spec, settings, tokenizer, model, pad = _model(root, model_key, device, tokenizer, model)
    batch_size = batch_size or int(settings["batch_size"])
    rows = commands(root)
    if limit:
        rows = [row for domain in DOMAINS for row in [found for found in rows if found["domain"] == domain][:limit]]
    config = with_settings(sampling_config(SAMPLING, tokenizer.eos_token_id, pad),
                           stop_strings=[STOP] if stop_strings else None)
    # As Phase 2: the newline stop is a stopping rule, not a logits processor, so the check runs while the model's
    # own config is the same sampling without it (generate fills a probe's unset fields from the model's config,
    # and a stop string there needs the tokenizer). The stop string is set for the draws after.
    exact = sampling_is_exact(model, list(tokenizer(rows[0]["prompt"], add_special_tokens=False)["input_ids"]),
                              use_config(model, with_settings(config, stop_strings=None)))
    use_config(model, config)
    run_dir = _run_dir(root, out_root, started, "hsample", model_key, bool(limit))
    found, stage = [], time.monotonic()
    for row in rows:
        seed = text_seed(SEED, f"clips-hsample:{row['domain']}:{row['prompt_id']}")
        for index, sample in enumerate(draw(model, tokenizer, row["prompt"], count, config, seed)):
            found.append({"domain": row["domain"], "prompt_id": row["prompt_id"], "command": row["command"],
                          "sample": index, "seed": seed, **sample})
    sampling_seconds = time.monotonic() - stage
    max_tokens = int(SAMPLING["max_new_tokens"])
    prompts = {row["prompt_id"]: row["prompt"] for row in rows}
    ended = [row for row in found if row["ended"]]
    own = score_rows(tokenizer, model, pad, [(prompts[row["prompt_id"]], row["output"]) for row in ended],
                     max_tokens, batch_size)
    null = score_rows(tokenizer, model, pad, [(EMPTY_PROMPT, row["output"]) for row in ended], max_tokens, batch_size)
    for row, s_own, s_null in zip(ended, own, null):
        row["S"], row["S_null"] = s_own, s_null
    for row in found:
        row.setdefault("S", None)
        row.setdefault("S_null", None)
    write_jsonl(run_dir / "samples.jsonl", found)
    counts = {domain: {"commands": sum(1 for row in rows if row["domain"] == domain),
                       "samples": sum(1 for row in found if row["domain"] == domain),
                       "ended": sum(1 for row in found if row["domain"] == domain and row["ended"]),
                       "usable": sum(1 for row in found if row["domain"] == domain and usable(row)),
                       "empty": sum(1 for row in found if row["domain"] == domain and row["ended"]
                                    and not row["output"].strip())}
              for domain in DOMAINS}
    manifest = {"kind": "clips-hsample", "model_key": model_key, "model": spec["id"], "revision": spec["revision"],
                "dtype": settings["dtype"], "device": str(next(model.parameters()).device), "git": git_state(root),
                "versions": _versions(), "sampling": SAMPLING, "stop": STOP, "stop_strings": stop_strings,
                "seed": SEED, "per_command": count,
                "limit": limit, "sampling_is_exact": exact, "counts": counts,
                "sampling_seconds": round(sampling_seconds, 1),
                "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "elapsed_seconds": round(time.monotonic() - clock, 1)}
    write_json(run_dir / "manifest.json", manifest)
    return {"run_dir": run_dir.as_posix(), "counts": counts, "sampling_is_exact": exact,
            "sampling_seconds": manifest["sampling_seconds"], "elapsed_seconds": manifest["elapsed_seconds"]}


def xscore_items(rows: list[dict], samples: list[dict], plan: dict[tuple[str, str], list[str]],
                 count: int = CROSS_SAMPLES) -> list[dict]:
    """Every (sample of a command among its first count, other command) to score."""
    by_command: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in samples:
        if row["sample"] < count and usable(row):
            by_command[(row["domain"], row["prompt_id"])].append(row)
    found = []
    for (domain, prompt), others in sorted(plan.items()):
        for sample in sorted(by_command.get((domain, prompt), []), key=lambda row: row["sample"]):
            found += [{"domain": domain, "prompt_from": prompt, "sample": sample["sample"], "prompt_id": other,
                       "output": sample["output"]} for other in others]
    return found


def run_xscore(root: Path, samples_dir: Path, model_key: str = "qwen3_8b", *, out_root: Path | None = None,
               device: str | None = None, tokenizer=None, model=None, now: datetime | None = None,
               batch_size: int | None = None) -> dict:
    """D1 cross pairs: the first 32 usable samples of each command under its drawn other commands."""
    from robust_likelihood.multiwoz.jev_run import git_state

    started = now or datetime.now(timezone.utc)
    clock = time.monotonic()
    spec, settings, tokenizer, model, pad = _model(root, model_key, device, tokenizer, model)
    batch_size = batch_size or int(settings["batch_size"])
    rows = commands(root)
    samples = read_jsonl(samples_dir / "samples.jsonl")
    sampled = {(row["domain"], row["prompt_id"]) for row in samples}
    plan = {key: others for key, others in cross_plan(rows).items() if key in sampled}
    items = xscore_items(rows, samples, plan)
    prompts = {row["prompt_id"]: row["prompt"] for row in rows}
    stage = time.monotonic()
    values = score_rows(tokenizer, model, pad, [(prompts[item["prompt_id"]], item["output"]) for item in items],
                        int(SAMPLING["max_new_tokens"]), batch_size)
    seconds = time.monotonic() - stage
    smoke = samples_dir.name.endswith("-smoke")
    run_dir = _run_dir(root, out_root, started, "xscore", model_key, smoke)
    write_jsonl(run_dir / "xscore.jsonl", [{key: value for key, value in item.items() if key != "output"} | {"S": value}
                                           for item, value in zip(items, values)])
    counts = {domain: {"commands": sum(1 for key in plan if key[0] == domain),
                       "pairs": sum(1 for item in items if item["domain"] == domain),
                       "over_max_tokens": sum(1 for item, value in zip(items, values)
                                              if item["domain"] == domain and value is None),
                       "commands_with_fewer_than_15": sum(1 for key, others in plan.items()
                                                          if key[0] == domain and len(others) < CROSS_COMMANDS)}
              for domain in DOMAINS}
    manifest = {"kind": "clips-xscore", "model_key": model_key, "model": spec["id"], "revision": spec["revision"],
                "dtype": settings["dtype"], "device": str(next(model.parameters()).device), "git": git_state(root),
                "versions": _versions(), "samples_dir": samples_dir.as_posix(), "seed": SEED,
                "cross_samples": CROSS_SAMPLES, "cross_commands": CROSS_COMMANDS, "counts": counts,
                "scoring_seconds": round(seconds, 1), "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "elapsed_seconds": round(time.monotonic() - clock, 1)}
    write_json(run_dir / "manifest.json", manifest)
    return {"run_dir": run_dir.as_posix(), "counts": counts, "scoring_seconds": manifest["scoring_seconds"]}


# ---------------------------------------------------------------- CPU: statistics and pairs


REFS = ("none", "chat")


def reference_value(row: dict, ref: str) -> float | None:
    return 0.0 if ref == "none" else row.get("S_null")


def domain_stats(samples: list[dict]) -> dict[str, dict[str, dict]]:
    """domain -> ref -> H, sigma, clip (and the noise cancellation) over the domain's usable samples."""
    from robust_likelihood.multiwoz.dec_refs import reference_stats

    found: dict[str, dict[str, dict]] = {}
    for domain in DOMAINS:
        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in samples:
            if row["domain"] == domain and usable(row):
                grouped[row["prompt_id"]].append({"S": row["S"], "ref": {ref: reference_value(row, ref) for ref in REFS}})
        if grouped:
            found[domain] = {ref: reference_stats(dict(grouped), ref) for ref in REFS}
    return found


def domain_scheme(stats: dict, edges: list[float], centres: list[float]) -> dict:
    """A domain's target scheme: its own H, sigma and clip, the restaurant run's bin edges."""
    return {"H": stats["H"], "sigma": stats["sigma"], "clip": stats["clip"], "edges": list(edges),
            "centres": list(centres)}


def clips_pairs(samples: list[dict], xscore: list[dict], schemes: dict[str, dict], ref: str,
                domains: list[str], seed: int = SEED) -> tuple[list[dict], dict]:
    """Every matched and cross pair of the given domains with its target and split (train or val)."""
    from robust_likelihood.multiwoz.wk_student_data import sample_split, target

    found_rows = {(row["domain"], row["prompt_id"], row["sample"]): row for row in samples
                  if row["domain"] in domains and usable(row)}
    commands_of = {(row["domain"], row["prompt_id"]): row["command"] for row in samples}
    pairs, counts = [], {"without_ref": 0, "xscore_without_sample": 0, "xscore_over_max_tokens": 0}

    def add(row: dict, prompt: str, s_value: float, kind: str) -> None:
        reference = reference_value(row, ref)
        if reference is None:
            counts["without_ref"] += 1
            return
        key = f"{row['domain']}:{row['prompt_id']}\x1f{row['sample']}"
        pairs.append({"h": commands_of[(row["domain"], prompt)], "x": row["output"].strip(), "kind": kind,
                      "domain": row["domain"], "text_from": f"{row['domain']}:{row['prompt_id']}",
                      "sample": row["sample"], "prompt_id": prompt, "split": sample_split(key, seed),
                      **target(s_value - reference, schemes[row["domain"]])})

    for key, row in sorted(found_rows.items()):
        add(row, row["prompt_id"], row["S"], "matched")
    for item in xscore:
        if item["domain"] not in domains:
            continue
        row = found_rows.get((item["domain"], item["prompt_from"], item["sample"]))
        if row is None:
            counts["xscore_without_sample"] += 1
            continue
        if item["S"] is None:
            counts["xscore_over_max_tokens"] += 1
            continue
        add(row, item["prompt_id"], item["S"], "cross")
    for domain in domains:
        for kind in ("matched", "cross"):
            for split in ("train", "val"):
                counts[f"{domain}_{kind}_{split}"] = sum(1 for pair in pairs if pair["domain"] == domain
                                                         and pair["kind"] == kind and pair["split"] == split)
    return pairs, counts


# ---------------------------------------------------------------- augmentation (if section 5.3 picks aug=on)


def unit_rewrites(root: Path) -> set[str]:
    """The CLIPS test units' perturbed texts (perturbations.jsonl): no training variant may be one."""
    return {unit["rewrite"].strip() for unit in read_jsonl(root / DERIVED / "perturbations.jsonl")
            if unit.get("rewrite")}


def paraphrase_check(protected: frozenset[str], excluded: set[str]):
    """C1's paraphrase check with clips.perturb's protected words in place of the restaurant slot tuple."""
    from robust_likelihood.clips.perturb import protected_tokens

    def check(x: str, para: str) -> str | None:
        if not para.strip():
            return "empty"
        if para.strip() == x.strip():
            return "same"
        if protected_tokens(para, protected) != protected_tokens(x, protected):
            return "protected"
        if para.strip() in excluded:
            return "test_unit"
        return None

    return check


def run_clips_aug_para(root: Path, samples_dir: Path, model_key: str = "qwen25_inst", *, limit: int | None = None,
                       batch_size: int = 128, device: str | None = None, model=None, tokenizer=None,
                       now: datetime | None = None, protected: frozenset[str] | None = None,
                       results_root: Path | None = None) -> dict:
    """C1's paraphraser on every usable CLIPS sample (sorted by domain, command, sample); the kept ones go to
    data/clips/derived/aug_para.jsonl (not for a smoke run with limit)."""
    from robust_likelihood.clips.perturb import protected_set
    from robust_likelihood.multiwoz.dec_augment import paraphrase_rows

    rows = sorted((f"{row['domain']}:{row['prompt_id']}", row["sample"], row["output"].strip())
                  for row in read_jsonl(samples_dir / "samples.jsonl") if usable(row))
    if limit:
        rows = rows[:limit]
    protected = protected or protected_set(root / "external" / "CLIPS.jl")
    return paraphrase_rows(root, model_key=model_key, rows=rows, check=paraphrase_check(protected, unit_rewrites(root)),
                           seed_label="clips-aug-para", run_root=results_root or root / RESULTS,
                           out_file=None if limit else root / DERIVED / "aug_para.jsonl", smoke=bool(limit),
                           batch_size=batch_size, device=device, model=model, tokenizer=tokenizer, now=now,
                           extra={"samples_dir": samples_dir.as_posix(), "check": "clips.perturb protected words"})


def appendix_counts(rows: list[dict]) -> dict:
    """Appendix A's CLIPS counts: commands per domain and per problem."""
    import statistics

    found = {}
    for domain in DOMAINS:
        mine = [row for row in rows if row["domain"] == domain]
        per_plan: dict[str, int] = defaultdict(int)
        for row in mine:
            for plan in row["plans"]:
                per_plan[plan] += 1
        found[domain] = {"commands": len(mine), "problems": len(per_plan),
                         "commands_per_problem": {"mean": statistics.fmean(per_plan.values()),
                                                  "max": max(per_plan.values())}}
    return found


def run_domain_stats(root: Path, *, samples: Path | None = None, xscore: Path | None = None, out: Path) -> dict:
    """D1's numbers: counts, each domain's H, sigma and clip under none and chat, and the pairs."""
    from robust_likelihood.multiwoz.jev_run import git_state

    samples = samples or newest(root, "hsample")
    xscore = xscore or newest(root, "xscore")
    sample_rows, cross = read_jsonl(root / samples / "samples.jsonl"), read_jsonl(root / xscore / "xscore.jsonl")
    stats = domain_stats(sample_rows)
    edges = [-2.0, -1.0, 0.0, 1.0, 2.0]
    pairs = {}
    for ref in REFS:
        schemes = {domain: domain_scheme(stats[domain][ref], edges, []) for domain in stats}
        found, counts = clips_pairs(sample_rows, cross, schemes, ref, list(stats))
        clipped = {domain: sum(1 for pair in found if pair["domain"] == domain and pair["T"] != pair["T_clip"])
                   for domain in stats}
        pairs[ref] = {"counts": counts, "clipped": clipped}
    result = {"appendix_a": appendix_counts(commands(root)), "samples": read_json_manifest(root / samples)["counts"],
              "xscore": read_json_manifest(root / xscore)["counts"], "stats": stats, "pairs": pairs,
              "inputs": {"samples": samples.as_posix(), "xscore": xscore.as_posix()}}
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics_d1.json", result)
    write_json(out / "manifest_d1.json", {"kind": "clips-domain-stats", "git": git_state(root), **result["inputs"],
                                          "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    return {"appendix_a": result["appendix_a"],
            "stats": {domain: {ref: {key: block[ref][key] for key in ("H", "sigma", "clip", "var_ratio")}
                               for ref in REFS} for domain, block in stats.items()},
            "pairs": {ref: block["counts"] for ref, block in pairs.items()}}


def read_json_manifest(run_dir: Path) -> dict:
    from robust_likelihood.storage import read_json

    return read_json(run_dir / "manifest.json")


def newest(root: Path, kind: str, model_key: str = "qwen3_8b") -> Path:
    """The newest finished, non-smoke run of a kind (hsample, xscore) in results/clips."""
    from robust_likelihood.storage import read_json

    for path in sorted((root / RESULTS).glob(f"*-{kind}-{model_key}"), reverse=True):
        if (path / "manifest.json").exists() and "finished_at" in read_json(path / "manifest.json"):
            return path.relative_to(root)
    raise FileNotFoundError(f"no finished {kind} run of {model_key} in {RESULTS}")
