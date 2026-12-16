"""Week of 15 Dec, Part D3 (docs/week_dec15_plan.md section 5): a trained student inside CLIPS.

- `clips student-score` (GPU): the student's T-hat for every pragmatic key of pairs.jsonl (h = the
  key's command, x = its output) and for every robustness batch of batches.jsonl, each batch predicted
  together (the original instruction and its perturbed ones), as the language models were scored.
- `clips student-swap` (CPU): the student's score for a key of domain d is -(H_d + sigma_d * T-hat) nats.
  clips.robustness's method swaps it into the qwen3_8b replays: at every instruction each particle's
  trace loses the 8B mixture term logsumexp_c(score_8B(u | c) + log w_c) and gains the student's, with the
  command weights w_c of the record pass. P(g) is the softmax over particles summed by goal; language-only
  IP uses the utterance trace the same way. H cancels within a domain; sigma does not, as it weighs
  language against action.
- Validation, on every call: qwen3_0p6b's table swapped in reproduces 0.6B's own replay, P(g_true) per
  problem within 1e-6; qwen3_8b's own table reproduces the 8B replay (to rounding, 1e-12).
- sigma of a domain: oracle, the domain's own teacher sigma under the run's reference (the hsample run);
  transferred, for a domain the run did not train on, the mean sigma of its training domains (restaurant's
  is the run's scheme sigma).
- Reported per domain: P(g_true) of CLIPS (action and utterance) and language-only IP, mean over problems
  with a bootstrap over problems; mDKG's goal r with the mean human ratings over the 30 x 4 cells; median
  |delta P(g_true)|, argmax flips and |delta log BF| under para1, para2, typo1 and fill1
  (clips.robustness.summarize). 2,000 replicates, seed 20261215.
"""

from __future__ import annotations

import math
import random
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from robust_likelihood.clips.dec_domains import DERIVED, DOMAINS, SEED, command_of, domain_stats, newest
from robust_likelihood.clips.record import prompt_id
from robust_likelihood.clips.robustness import (
    Problem,
    final_rows,
    goal_marginal,
    lse,
    summarize,
    true_goal_index,
    unit_effect,
)
from robust_likelihood.storage import read_json, read_jsonl, write_json, write_jsonl

REPLAY = "qwen3_8b"
VALIDATE = "qwen3_0p6b"
TOLERANCE = 1e-6
EXACT = 1e-12
KINDS = ("para1", "para2", "typo1", "fill1")
REPLICATES = 2000
KEYS_FILE = "clips_keys.jsonl"
BATCHES_FILE = "clips_batches.jsonl"


# ---------------------------------------------------------------- student-score (GPU)


def key_rows(root: Path, derived: Path | None = None) -> list[dict]:
    """Every pragmatic key with its domain, and the student's h (command) and x (output)."""
    derived = derived or root / DERIVED
    prompts = {row["prompt_id"]: row["prompt"] for row in read_jsonl(derived / "prompts.jsonl")}
    found = []
    for row in read_jsonl(derived / "pairs.jsonl"):
        domain = row["role"].split("_")[0]
        if row["role"] == f"{domain}_pragmatic":
            found.append({"domain": domain, "prompt_id": row["prompt_id"], "output": row["output"],
                          "h": command_of(prompts[row["prompt_id"]]), "x": row["output"].strip()})
    return found


def student_score(root: Path, run_dir: Path, *, device: str | None = None, derived: Path | None = None,
                  backbone=None, tokenizer=None) -> dict:
    """T-hat of every pragmatic key and every robustness batch (clips_keys.jsonl, clips_batches.jsonl)."""
    from robust_likelihood.multiwoz.dec_student import rebuild_student
    from robust_likelihood.multiwoz.wk_student import RUNS, encode, predict

    clock = time.monotonic()
    derived = derived or root / DERIVED
    student, tokenizer, manifest, pad, picked = rebuild_student(run_dir, device=device, backbone=backbone,
                                                                tokenizer=tokenizer)
    if RUNS[manifest["run"]]["loss"] != "mse":
        raise ValueError("student-score reads a regression student (T-hat); this run is a classifier")
    width = manifest["settings"]["max_tokens"]
    keys = key_rows(root, derived)
    for row in keys:
        row["ids"] = encode(tokenizer, row["h"], row["x"], width)
    values, _ = predict(student, keys, pad, picked)
    write_jsonl(run_dir / KEYS_FILE, [{key: row[key] for key in ("domain", "prompt_id", "output")} | {"T_hat": value}
                                      for row, value in zip(keys, values)])
    prompts = {row["prompt_id"]: row["prompt"] for row in read_jsonl(derived / "prompts.jsonl")}
    batches = read_jsonl(derived / "batches.jsonl")
    found = []
    for batch in batches:
        h = command_of(prompts[batch["prompt_id"]])
        rows = [{"ids": encode(tokenizer, h, output.strip(), width)} for output in batch["outputs"]]
        values, _ = predict(student, rows, pad, picked, size=len(rows))
        found.append({"utterance": batch["utterance"], "domain": batch["utterance"].split(":")[0],
                      "prompt_id": batch["prompt_id"], "outputs": batch["outputs"], "T_hat": values})
    write_jsonl(run_dir / BATCHES_FILE, found)
    report = {"run_dir": run_dir.as_posix(), "keys": len(keys), "batches": len(found),
              "sequences": sum(len(row["outputs"]) for row in found), "device": str(picked),
              "seconds": round(time.monotonic() - clock, 1)}
    write_json(run_dir / "clips_score.json", report)
    return report


# ---------------------------------------------------------------- the replays


class Replays:
    """The base model's replays: per domain and finished problem, its particles, final traces and true goal."""

    def __init__(self, root: Path, model: str = REPLAY):
        from robust_likelihood.clips.evaluate import run_rows

        self.model = model
        self.problems: dict[str, dict[str, Problem]] = {}
        self.terms: dict[str, dict[str, list[dict]]] = {}
        for domain in DOMAINS:
            inference, _ = run_rows(root, model, domain, "inferences_per_timestep")
            rows, _ = run_rows(root, model, domain, "experiments")
            done = {row["plan_id"] for row in rows if row["infer_method"] == "pragmatic"
                    and row["assist_method"] == "qmdp_act"}
            particles: dict[str, list[dict]] = defaultdict(list)
            for row in read_jsonl(root / "results" / "clips" / "record" / f"{domain}.particles.jsonl"):
                particles[row["plan_id"]].append(row)
            self.problems[domain] = {plan: Problem(plan, final, particles[plan], true_goal_index(root, domain, rows, plan))
                                     for plan, final in sorted(final_rows(inference).items()) if plan in done}
            self.terms[domain] = {plan: particles[plan] for plan in self.problems[domain]}

    def swapped(self, domain: str, plan: str, logged: dict, table: dict) -> tuple[dict, dict] | None:
        """(trace, utterance trace) per particle with every instruction's term moved from logged to table;
        None if a key is missing from either."""
        problem = self.problems[domain][plan]
        trace, utt = dict(problem.trace), dict(problem.utt)
        for row in self.terms[domain][plan]:
            old, new = mixture(row, logged), mixture(row, table)
            if old is None or new is None:
                return None
            trace[row["particle"]] += new - old
            utt[row["particle"]] += new - old
        return trace, utt


def mixture(row: dict, table: dict) -> float | None:
    values = [table.get((prompt_id(prompt), row["output"])) for prompt in row["prompts"]]
    if any(value is None for value in values):
        return None
    return lse([value + math.log(weight) for value, weight in zip(values, row["probs"])])


def posteriors(replays: Replays, logged: dict, tables: dict[str, dict]) -> dict[str, dict[str, dict]]:
    """domain -> plan -> CLIPS and language-only goal posteriors and the true goal, under tables[domain]."""
    found: dict[str, dict[str, dict]] = {}
    for domain in DOMAINS:
        found[domain] = {}
        for plan, problem in replays.problems[domain].items():
            pair = replays.swapped(domain, plan, logged, tables[domain])
            if pair is None:
                continue
            trace, utt = pair
            found[domain][plan] = {"clips": goal_marginal(trace, problem.goals),
                                   "language_only": goal_marginal(utt, problem.goals), "true": problem.true_goal,
                                   "trace": trace, "utt": utt}
    return found


def model_table(root: Path, model: str) -> dict[tuple[str, str], float]:
    return {(row["prompt_id"], row["output"]): row["score"]
            for row in read_jsonl(root / DERIVED / "scores" / f"{model}.jsonl")}


def validate(root: Path, replays: Replays, logged: dict) -> dict:
    """The swap reproduces the 0.6B replay (to 1e-6) and the 8B one (to 1e-12), per problem."""
    from robust_likelihood.clips.evaluate import fnum, method_rows, run_rows

    found = {}
    for model, tolerance in ((REPLAY, EXACT), (VALIDATE, TOLERANCE)):
        table = logged if model == REPLAY else model_table(root, model)
        posts = posteriors(replays, logged, {domain: table for domain in DOMAINS})
        block = {}
        for domain in DOMAINS:
            rows, _ = run_rows(root, model, domain, "experiments")
            theirs = method_rows(rows, domain)
            gaps = {name: [abs(post[name].get(post["true"], 0.0) - fnum(theirs[name][plan]["true_goal_probs"]))
                           for plan, post in posts[domain].items() if plan in theirs[name]]
                    for name in ("clips", "language_only")}
            block[domain] = {name: {"problems": len(values), "max_abs_gap": max(values) if values else None}
                             for name, values in gaps.items()}
        passed = all(block[domain][name]["problems"] == len(replays.problems[domain])
                     and block[domain][name]["max_abs_gap"] is not None
                     and block[domain][name]["max_abs_gap"] <= tolerance for domain in DOMAINS for name in block[domain])
        found[model] = {"tolerance": tolerance, "domains": block, "pass": passed}
    if not all(block["pass"] for block in found.values()):
        raise ValueError(f"the swap does not reproduce the replays: {found}")
    return found


# ---------------------------------------------------------------- metrics


def mean_block(values: dict[str, float], replicates: int, seed: int) -> dict:
    plans = sorted(values)
    if not plans:
        return {"mean": None, "ci95": None, "n": 0}
    rng = random.Random(seed)
    means = sorted(statistics.fmean(values[rng.choice(plans)] for _ in plans) for _ in range(replicates))
    return {"mean": statistics.fmean(values.values()), "ci95": [means[int(0.025 * (replicates - 1))],
                                                              means[int(0.975 * (replicates - 1))]], "n": len(plans)}


def goal_r(posts: dict[str, dict], humans: dict[str, dict], replicates: int, seed: int) -> dict | None:
    from robust_likelihood.clips.evaluate import fnum, pearson

    plans = sorted(plan for plan in posts if plan in humans)
    if len(plans) < 3:
        return None

    def r(chosen: list[str]) -> float | None:
        x = [posts[plan]["clips"].get(goal, 0.0) for plan in chosen for goal in range(1, 5)]
        y = [fnum(humans[plan][f"goal_probs_{goal}"]) for plan in chosen for goal in range(1, 5)]
        return pearson(x, y)

    rng = random.Random(seed)
    boot = sorted(value for value in (r([rng.choice(plans) for _ in plans]) for _ in range(replicates))
                  if value is not None)
    return {"r": r(plans), "ci95": [boot[int(0.025 * (len(boot) - 1))], boot[int(0.975 * (len(boot) - 1))]]
            if boot else None, "problems": len(plans)}


def effects(root: Path, replays: Replays, posts: dict[str, dict[str, dict]], key_table: dict, cobatched: dict,
            units: list[dict], utterances: list[dict]) -> list[dict]:
    """One row per valid unit of a reported kind: its effect on the posterior, the baseline being the
    student's own posterior (every instruction swapped)."""
    by_key = {f"{row['domain']}:{row['plan_id']}:{row['index']}": row for row in utterances}
    found = []
    for unit in units:
        if not unit["valid"] or unit["kind"] not in KINDS or unit["plan_id"] not in posts.get(unit["domain"], {}):
            continue
        domain, plan = unit["domain"], unit["plan_id"]
        base = replays.problems[domain][plan]
        problem = Problem.__new__(Problem)
        problem.plan, problem.true_goal, problem.goals, problem.terms = plan, base.true_goal, base.goals, base.terms
        problem.trace, problem.utt = posts[domain][plan]["trace"], posts[domain][plan]["utt"]
        utterance = by_key[unit["utterance"]]
        original, perturbed = " " + utterance["text"].strip(), " " + unit["rewrite"].strip()
        key = unit["utterance"]
        effect = unit_effect(problem, utterance["timestep"],
                             lambda found_id, output=original: key_table[domain].get((found_id, output)),
                             lambda found_id: cobatched.get((key, found_id), {}).get(original),
                             lambda found_id: cobatched.get((key, found_id), {}).get(perturbed))
        found.append({"unit_id": unit["unit_id"], "utterance": key, "domain": domain, "plan_id": plan,
                      "kind": unit["kind"], **effect})
    return found


def run_sigmas(root: Path, manifest: dict, samples_dir: Path | None) -> dict:
    """oracle and (for domains the run did not train on) transferred sigma, and H, per CLIPS domain."""
    ref = manifest.get("ref", "broad")
    if ref not in ("none", "chat"):
        raise ValueError(f"reference {ref} has no CLIPS counterpart")
    stats = (manifest.get("clips") or {}).get("stats")
    source = (manifest.get("clips") or {}).get("samples")
    if stats is None:
        samples_dir = samples_dir or newest(root, "hsample")
        stats, source = domain_stats(read_jsonl(samples_dir / "samples.jsonl")), samples_dir.as_posix()
    trained = manifest.get("domains", ["restaurant"])
    sigma_of = {"restaurant": manifest["scheme"]["sigma"], **{domain: stats[domain][ref]["sigma"] for domain in DOMAINS}}
    transferred = statistics.fmean(sigma_of[domain] for domain in trained)
    found = {"ref": ref, "trained": trained, "samples": source, "restaurant_sigma": sigma_of["restaurant"]}
    for domain in DOMAINS:
        found[domain] = {"H": stats[domain][ref]["H"], "oracle": stats[domain][ref]["sigma"],
                         "transferred": None if domain in trained else transferred}
    return found


def run_student_swap(root: Path, runs: list[Path], out: Path, *, samples_dir: Path | None = None,
                     name: str = "metrics_d3") -> dict:
    from robust_likelihood.clips.evaluate import read_humans
    from robust_likelihood.multiwoz.jev_run import git_state

    clock = time.monotonic()
    derived = root / DERIVED
    replays = Replays(root)
    logged = model_table(root, REPLAY)
    checks = validate(root, replays, logged)
    humans_path = root / "data" / "clips" / "raw" / "results" / "doors-keys-gems" / "mean_human_responses.csv"
    humans = read_humans(humans_path) if humans_path.exists() else {}
    units, utterances = read_jsonl(derived / "perturbations.jsonl"), read_jsonl(derived / "utterances.jsonl")
    result: dict = {"validation": checks, "runs": {}}
    for index, run_dir in enumerate(runs):
        manifest = read_json(run_dir / "manifest.json")
        label = manifest.get("label") or manifest["run"]
        sigmas = run_sigmas(root, manifest, samples_dir)
        keys = read_jsonl(run_dir / KEYS_FILE)
        batches = read_jsonl(run_dir / BATCHES_FILE)
        block = {"run_dir": run_dir.as_posix(), "sigma": sigmas, "variants": {}}
        for variant in ("oracle", "transferred"):
            used = {domain: sigmas[domain][variant] for domain in DOMAINS if sigmas[domain][variant] is not None}
            if not used:
                continue
            tables = {domain: {} for domain in DOMAINS}
            for row in keys:
                if row["domain"] in used:
                    tables[row["domain"]][(row["prompt_id"], row["output"])] = \
                        -(sigmas[row["domain"]]["H"] + used[row["domain"]] * row["T_hat"])
            cobatched = {}
            for row in batches:
                if row["domain"] in used:
                    cobatched[(row["utterance"], row["prompt_id"])] = {
                        output: -(sigmas[row["domain"]]["H"] + used[row["domain"]] * value)
                        for output, value in zip(row["outputs"], row["T_hat"])}
            posts = posteriors(replays, logged, {domain: tables[domain] if domain in used else logged
                                                 for domain in DOMAINS})
            seed = SEED + index
            found = {}
            for domain in used:
                mine = posts[domain]
                found[domain] = {
                    "problems": len(mine), "of": len(replays.problems[domain]),
                    "p_true": {name: mean_block({plan: post[name].get(post["true"], 0.0) for plan, post in mine.items()},
                                                REPLICATES, seed) for name in ("clips", "language_only")},
                    "goal_correlation": goal_r(mine, humans, REPLICATES, seed) if domain == "mdkg" else None}
            rows = effects(root, replays, {domain: posts[domain] for domain in used}, tables, cobatched, units,
                           utterances)
            summary = summarize(rows, humans or None, REPLICATES, seed)
            for domain in used:
                found[domain]["robustness"] = {kind: summary[domain][kind] for kind in KINDS
                                               if kind in summary.get(domain, {})}
            block["variants"][variant] = found
        result["runs"][label] = block
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"{name}.json", result)
    write_json(out / f"manifest_{name.removeprefix('metrics_')}.json", {
        "kind": "clips-student-swap", "runs": [path.as_posix() for path in runs], "replay": REPLAY,
        "validated_with": VALIDATE, "bootstrap": {"replicates": REPLICATES, "seed": SEED}, "git": git_state(root),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.monotonic() - clock, 1)})
    return result
