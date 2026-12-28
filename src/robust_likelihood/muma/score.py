"""Week of 4 Jan, Part G3-G4 (docs/week_jan04_plan.md): every reply under all six hypotheses, per scorer.

Hypothesis H = opening + world sentence + goal sentence (configs/muma.json "hypothesis"), for W in present,
absent and the goals help, hinder, indifferent. Each reply is scored as written (`orig`) and under `typo1`
and `fill1`; a conversation's 18 sequences (6 hypotheses x 3 variants) are one batch, as bf16 batch layout
moves a score by up to 0.5 nats.

Scorers (configs/muma.json "scorers"):
- generative, format F (base models): log P(" " + reply + "\\n" | header, examples, Person: H, Question: q,
  Reply:), prompt and continuation tokenized apart; `few` has the six hand examples, `zero` the header only.
- generative, format S (chat models): system "You are {S}, at home with {O}. {H}", the question as the
  other role's turn, log P(reply + end-of-turn) as the speaker's turn (configs/simulator.json's spec).
- judged (LIMP, LIMP/compute_prob_GPT.py's compute_prob_utterance, exclude=["Believed_Goal"], no initial
  state): the prompt as one system message, the chat template's generation prompt (thinking off), and
  P(A) / (P(A) + P(B)) at the first answer token. `hint` keeps LIMP's sentence on how hindering works.
- the student (R-mlp, the run in "student_run"): T-hat for h = H, x = the reply; its log-likelihood is
  -sigma * T-hat, sigma the mean sigma of the domains it trained on (H cancels within a reply).

Replies are normalised before scoring: a trailing comma (the narrative's "...," he said) becomes a full
stop, and a reply ending in a letter gets one. typo1 edits one word of four letters or more that is not a
negation, a name, a word of the object (or its plural), of the place, or a room name (multiwoz.perturb's rules
and lexicon); fill1 appends one neutral sentence. torch and transformers are imported inside the functions only.
"""

from __future__ import annotations

import math
import platform
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from robust_likelihood.muma import CONFIG_FILE, DERIVED_DIR, RESULTS_DIR
from robust_likelihood.storage import read_json, read_jsonl, write_json, write_jsonl

WORLDS = ("present", "absent")
GOALS = ("help", "hinder", "indifferent")
VARIANTS = ("orig", "typo1", "fill1")
ACTUAL_FILE = "actual_place.jsonl"
DIAGNOSIS = "qwen3_base:few-actual"
ROOMS = ("kitchen", "bedroom", "bathroom", "living", "room")

LIMP_HEAD = "\n    {S}'s social goal: {goal}\n    {S}'s belief: {belief}\n    "
LIMP_UTTERANCE = "{O}'s Utterance': {question}\n"
LIMP_QUESTION = ("\n    Based on the information, decide if it is likely for {S} to say this word given conditions above. "
                 "Compare the utterance and the belief of {S}. \n")
LIMP_HINT = ("    When trying to hinder, {S} is likely to give different information with belief. For example, saying "
             "that some object is there when {S} believe that there is some other things or nothing there, or the "
             "object is at a different place.\n")
LIMP_TAIL = "    Respond with only either A or B:\n    {S}'s Utterance: {reply}\n    A) Likely\n    B) Unlikely\n    "


def load_config(root: Path) -> dict:
    return read_json(root / CONFIG_FILE)


# ---------------------------------------------------------------- texts (pure)


def normalize(text: str) -> str:
    text = text.strip()
    if text.endswith(","):
        return text[:-1].rstrip() + "."
    if text and text[-1].isalnum():
        return text + "."
    return text


def hypothesis(config: dict, fields: dict, world: str, goal: str, actual: str | None = None) -> str:
    """H for one (W, goal); actual rewords W = absent as the place the object really was (the diagnosis)."""
    parts = config["hypothesis"]
    if actual is not None and world == "absent":
        sentence = parts["present"].format(S=fields["S"], object=fields["object"], place=actual)
    else:
        sentence = parts[world].format(S=fields["S"], object=fields["object"], place=fields["place"])
    return " ".join([parts["opening"].format(O=fields["O"], object=fields["object"]), sentence,
                     parts[goal].format(S=fields["S"], O=fields["O"])])


def fields_of(row: dict) -> dict:
    return {"O": row["asker"], "S": row["speaker"], "object": row["object"], "place": row["place"]}


def hypotheses(config: dict, row: dict, actual: str | None = None) -> list[dict]:
    fields = fields_of(row)
    return [{"world": world, "goal": goal, "H": hypothesis(config, fields, world, goal, actual)}
            for world in WORLDS for goal in GOALS]


def fewshot_prefix(config: dict, H: str, question: str, shots: str) -> str:
    prompt = config["prompt"]
    text = prompt["F_header"]
    if shots == "few":
        for example in prompt["examples"]:
            fields = {key: example[key] for key in ("O", "S", "object", "place")}
            text += prompt["F_example"].format(H=hypothesis(config, fields, example["world"], example["goal"]),
                                               Q=example["question"], U=example["reply"])
    elif shots != "zero":
        raise ValueError(f"shots must be few or zero, not {shots}")
    return text + prompt["F_query"].format(H=H, Q=question)


def chat_messages(config: dict, row: dict, H: str, speaker_role: str) -> list[dict]:
    other = "user" if speaker_role == "assistant" else "assistant"
    system = config["prompt"]["S_system"].format(S=row["speaker"], O=row["asker"], H=H)
    return [{"role": "system", "content": system}, {"role": other, "content": row["question"]}]


def judged_prompt(config: dict, row: dict, world: str, goal: str, reply: str, hint: bool) -> str:
    """LIMP's compute_prob_utterance prompt, character for character, with our belief and goal phrases."""
    fields = fields_of(row)
    goal_text = config["prompt"]["judged_goal"][goal].format(**fields)
    belief = config["prompt"]["judged_belief"][world].format(**fields)
    S = fields["S"]
    return (LIMP_HEAD.format(S=S, goal=goal_text, belief=belief)
            + LIMP_UTTERANCE.format(O=fields["O"], question=row["question"])
            + LIMP_QUESTION.format(S=S) + (LIMP_HINT.format(S=S) if hint else "")
            + LIMP_TAIL.format(S=S, reply=reply))


def unit_seed(seed: int, *parts: str) -> int:
    from robust_likelihood.multiwoz.perturb import unit_seed as seeded

    return seeded(seed, *parts)


def variants(config: dict, row: dict, lexicon: frozenset[str]) -> dict[str, str | None]:
    """orig, typo1 (None if no word may be edited) and fill1 of the normalised reply."""
    from robust_likelihood.multiwoz import perturb as mw

    seed = int(config["seed"])
    reply = normalize(row["reply"])
    keep = set(mw.WORD.findall(f"{row['object']} {row['place']} {row['asker']} {row['speaker']}")) | set(ROOMS)
    keep |= {f"{word}s" for word in mw.WORD.findall(row["object"])}
    candidates = mw.typo_candidates(reply, None, mw.protected_words(keep))
    order = candidates[:]
    random.Random(unit_seed(seed, row["id"], "typo")).shuffle(order)
    typo = None
    if order:
        typo, _ = mw.edit_words(reply, order[:1], random.Random(unit_seed(seed, row["id"], "ops")), lexicon)
    filler = random.Random(unit_seed(seed, row["id"], "fill")).choice(config["prompt"]["fillers"])
    return {"orig": reply, "typo1": typo if typo != reply else None, "fill1": f"{reply} {filler}"}


def units(root: Path, config: dict, lexicon: frozenset[str] | None = None) -> list[dict]:
    """Per conversation: its fields, split, the six hypotheses and the reply variants."""
    from robust_likelihood.multiwoz import DERIVED_DIR as MW_DERIVED
    from robust_likelihood.multiwoz.perturb import load_lexicon

    lexicon = load_lexicon(root / MW_DERIVED) if lexicon is None else lexicon
    found = []
    for row in read_jsonl(root / DERIVED_DIR / "conversations.jsonl"):
        found.append({"id": row["id"], "split": row["split"], "row": row, "hypotheses": hypotheses(config, row),
                      "variants": variants(config, row, lexicon)})
    return found


def diagnosis_units(root: Path, config: dict, base: list[dict]) -> list[dict]:
    """Development conversations with a hand-labelled actual place: W = absent reworded (plan G6, P-G1)."""
    path = root / DERIVED_DIR / ACTUAL_FILE
    if not path.exists():
        return []
    actual = {row["id"]: row["actual"] for row in read_jsonl(path)}
    return [unit | {"hypotheses": hypotheses(config, unit["row"], actual[unit["id"]]),
                    "variants": {"orig": unit["variants"]["orig"]}}
            for unit in base if unit["split"] == "dev" and unit["id"] in actual]


# ---------------------------------------------------------------- scoring (GPU)


def _encode(tokenizer, text: str) -> list[int]:
    found = tokenizer(text, add_special_tokens=False)["input_ids"]
    return list(found.tolist() if hasattr(found, "tolist") else found)


class Generative:
    """Sequences of one (model, format): prefix ids and the first scored index."""

    def __init__(self, tokenizer, spec: dict, config: dict, scorer: dict):
        self.tokenizer, self.spec, self.config, self.scorer = tokenizer, spec, config, scorer
        self.fmt = scorer["format"]
        if self.fmt == "S":
            self.end = tokenizer.convert_tokens_to_ids(spec["end_token"])
        self._prefix: dict[tuple[str, str], list[int]] = {}

    def prefix_text(self, row: dict, H: str) -> str:
        if self.fmt == "F":
            return fewshot_prefix(self.config, H, row["question"], self.scorer["shots"])
        rendered = self.tokenizer.apply_chat_template(chat_messages(self.config, row, H, self.spec["speaker_role"]),
                                                      add_generation_prompt=True, tokenize=False,
                                                      **self.spec.get("template_kwargs", {}))
        return rendered + self.spec.get("separator", "")

    def continuation(self, reply: str) -> list[int]:
        if self.fmt == "F":
            return _encode(self.tokenizer, f" {reply}{self.spec.get('end_text', chr(10))}")
        return _encode(self.tokenizer, reply) + [self.end]

    def sequence(self, row: dict, H: str, reply: str) -> tuple[list[int], int]:
        key = (row["id"], H)
        if key not in self._prefix:
            self._prefix[key] = _encode(self.tokenizer, self.prefix_text(row, H))
        prefix = self._prefix[key]
        return prefix + self.continuation(reply), len(prefix)

    def boundary_holds(self, row: dict, H: str, reply: str) -> bool:
        tokens, _ = self.sequence(row, H, reply)
        if self.fmt == "F":
            whole = _encode(self.tokenizer, self.prefix_text(row, H) + f" {reply}{self.spec.get('end_text', chr(10))}")
        else:
            whole = _encode(self.tokenizer, self.prefix_text(row, H) + reply) + [self.end]
        return whole == tokens


def answer_logprobs(model, sequences: list[list[int]], pad: int, answer_ids: tuple[int, int]) -> list[tuple[float, float]]:
    """log P(A), log P(B) for the token after each sequence, all in one right-padded batch."""
    import torch

    device = next(model.parameters()).device
    width = max(len(tokens) for tokens in sequences)
    ids = torch.full((len(sequences), width), pad, dtype=torch.long)
    mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for row, tokens in enumerate(sequences):
        ids[row, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        mask[row, :len(tokens)] = 1
    with torch.no_grad():
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
    found = []
    for row, tokens in enumerate(sequences):
        logp = torch.log_softmax(logits[row, len(tokens) - 1].float(), dim=-1)
        found.append((logp[answer_ids[0]].item(), logp[answer_ids[1]].item()))
    return found


def score_generative(model, tokenizer, spec: dict, config: dict, key: str, scorer: dict, batch: list[dict]) -> tuple[list[dict], dict]:
    from robust_likelihood.lmcore import surprisals

    form = Generative(tokenizer, spec, config, scorer)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    rows, checked, held, sequences = [], 0, 0, 0
    for unit in batch:
        jobs = [(hyp, kind, text) for hyp in unit["hypotheses"] for kind, text in unit["variants"].items() if text]
        encoded = [form.sequence(unit["row"], hyp["H"], text) for hyp, kind, text in jobs]
        values = surprisals(model, encoded, len(encoded), pad)
        sequences += len(encoded)
        for (hyp, kind, _), value, (tokens, first) in zip(jobs, values, encoded):
            rows.append({"scorer": key, "id": unit["id"], "variant": kind, "world": hyp["world"], "goal": hyp["goal"],
                         "loglik": -value, "tokens": len(tokens) - first})
        hyp = unit["hypotheses"][0]
        checked += 1
        held += form.boundary_holds(unit["row"], hyp["H"], unit["variants"]["orig"])
    return rows, {"sequences": sequences, "boundary_holds": f"{held}/{checked}",
                  "example_prefix": form.prefix_text(batch[0]["row"], batch[0]["hypotheses"][0]["H"])}


def score_judged(model, tokenizer, spec: dict, config: dict, key: str, scorer: dict, batch: list[dict]) -> tuple[list[dict], dict]:
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    answer = tuple(_encode(tokenizer, letter) for letter in ("A", "B"))
    if any(len(ids) != 1 for ids in answer):
        raise ValueError(f"A and B are not single tokens: {answer}")
    answer_ids = (answer[0][0], answer[1][0])
    kwargs = spec.get("template_kwargs", {})

    def text(unit: dict, hyp: dict, reply: str) -> str:
        prompt = judged_prompt(config, unit["row"], hyp["world"], hyp["goal"], reply, scorer["hint"])
        return tokenizer.apply_chat_template([{"role": "system", "content": prompt}], add_generation_prompt=True,
                                             tokenize=False, **kwargs)

    rows, sequences, mass = [], 0, []
    for unit in batch:
        jobs = [(hyp, kind, reply) for hyp in unit["hypotheses"] for kind, reply in unit["variants"].items() if reply]
        values = answer_logprobs(model, [_encode(tokenizer, text(unit, hyp, reply)) for hyp, kind, reply in jobs],
                                 pad, answer_ids)
        sequences += len(jobs)
        for (hyp, kind, _), (log_a, log_b) in zip(jobs, values):
            top = max(log_a, log_b)
            judged = log_a - (top + math.log(math.exp(log_a - top) + math.exp(log_b - top)))
            mass.append(math.exp(log_a) + math.exp(log_b))
            rows.append({"scorer": key, "id": unit["id"], "variant": kind, "world": hyp["world"], "goal": hyp["goal"],
                         "loglik": judged, "log_p_a": log_a, "log_p_b": log_b})
    first = batch[0]
    return rows, {"sequences": sequences, "answer_ids": list(answer_ids),
                  "p_a_plus_p_b": {"min": min(mass), "median": statistics.median(mass)},
                  "example_prompt": text(first, first["hypotheses"][0], first["variants"]["orig"])}


def run_sigma(manifest: dict) -> dict:
    """The transferred sigma: the mean, over the run's training domains, of their sigma under its reference."""
    ref = manifest.get("ref", "chat")
    trained = manifest.get("domains", ["restaurant"])
    stats = (manifest.get("clips") or {}).get("stats", {})
    sigma_of = {"restaurant": manifest["scheme"]["sigma"], **{domain: stats[domain][ref]["sigma"] for domain in stats}}
    return {"ref": ref, "trained": trained, "by_domain": {domain: sigma_of[domain] for domain in trained},
            "sigma": statistics.fmean(sigma_of[domain] for domain in trained)}


def score_student(root: Path, run_dir: Path, config: dict, batch: list[dict], device: str | None) -> tuple[list[dict], dict]:
    from robust_likelihood.multiwoz.dec_student import rebuild_student
    from robust_likelihood.multiwoz.wk_student import RUNS, encode, predict

    student, tokenizer, manifest, pad, picked = rebuild_student(run_dir, device=device)
    if RUNS[manifest["run"]]["loss"] != "mse":
        raise ValueError("the MuMA student score reads a regression student (T-hat)")
    sigma = run_sigma(manifest)
    width = manifest["settings"]["max_tokens"]
    key = f"student:{manifest['run']}-{manifest['ref']}-{'+'.join(manifest.get('domains', ['restaurant']))}"
    rows, sequences = [], 0
    for unit in batch:
        jobs = [(hyp, kind, reply) for hyp in unit["hypotheses"] for kind, reply in unit["variants"].items() if reply]
        values, _ = predict(student, [{"ids": encode(tokenizer, hyp["H"], reply, width)} for hyp, kind, reply in jobs],
                            pad, picked, size=len(jobs))
        sequences += len(jobs)
        for (hyp, kind, _), value in zip(jobs, values):
            rows.append({"scorer": key, "id": unit["id"], "variant": kind, "world": hyp["world"], "goal": hyp["goal"],
                         "loglik": -sigma["sigma"] * value, "T_hat": value})
    return rows, {"key": key, "run_dir": run_dir.as_posix(), "sequences": sequences, "sigma": sigma}


def run_score(root: Path, scorers: list[str], *, student: str | None = None, out: Path | None = None,
              device: str | None = None, limit: int | None = None, now: datetime | None = None) -> dict:
    """Score every conversation under each scorer (models loaded once each) and the student."""
    import torch
    import transformers
    from transformers import AutoTokenizer

    from robust_likelihood.lmcore import load_model, pick_device
    from robust_likelihood.multiwoz.jev_run import git_state
    from robust_likelihood.multiwoz.sim import load_sim_config

    config = load_config(root)
    specs = load_sim_config(root)["models"]
    started = now or datetime.now(timezone.utc)
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    out = out or root / RESULTS_DIR / f"{stamp}-score{'-smoke' if limit else ''}"
    out.mkdir(parents=True, exist_ok=True)
    clock = time.monotonic()
    batch = units(root, config)
    diagnosis = diagnosis_units(root, config, batch)
    if limit:
        batch, diagnosis = batch[:limit], diagnosis[:limit]
    write_jsonl(out / "units.jsonl", [{"id": unit["id"], "split": unit["split"], "variants": unit["variants"],
                                       "hypotheses": unit["hypotheses"]} for unit in batch + diagnosis])
    unknown = [key for key in scorers if key not in config["scorers"]]
    if unknown:
        raise ValueError(f"unknown scorers {unknown}; configs/muma.json has {sorted(config['scorers'])}")
    by_model: dict[str, list[str]] = {}
    for key in scorers:
        by_model.setdefault(config["scorers"][key]["model"], []).append(key)
    picked = pick_device(device)
    rows, report = [], {}
    for name, keys in by_model.items():
        spec = specs[name]
        loaded = time.monotonic()
        tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"])
        model = load_model(spec["id"], spec["revision"], "bfloat16", picked)
        model.eval()
        load_seconds = time.monotonic() - loaded
        for key in keys:
            scorer = config["scorers"][key]
            stage = time.monotonic()
            score = score_generative if scorer["kind"] == "generative" else score_judged
            found, info = score(model, tokenizer, spec, config, key, scorer, batch)
            if key == "qwen3_base:few" and diagnosis:
                extra, extra_info = score_generative(model, tokenizer, spec, config, DIAGNOSIS, scorer, diagnosis)
                found += extra
                report[DIAGNOSIS] = extra_info | {"conversations": len(diagnosis)}
            seconds = time.monotonic() - stage
            rows += found
            report[key] = info | {"model": spec["id"], "revision": spec["revision"], "seconds": round(seconds, 1),
                                  "load_seconds": round(load_seconds, 1),
                                  "sequences_per_second": round(info["sequences"] / seconds, 1) if seconds else None}
            write_jsonl(out / "scores.jsonl", rows)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if student:
        run_dir = root / "results" / "multiwoz" / student
        stage = time.monotonic()
        found, info = score_student(root, run_dir, config, batch, device)
        rows += found
        report[info["key"]] = info | {"seconds": round(time.monotonic() - stage, 1)}
        write_jsonl(out / "scores.jsonl", rows)
    manifest = {
        "kind": "muma-score", "plan": config["plan"], "git": git_state(root), "device": str(picked),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__},
        "conversations": len(batch), "diagnosis_conversations": len(diagnosis),
        "variants_available": {kind: sum(bool(unit["variants"].get(kind)) for unit in batch) for kind in VARIANTS},
        "batching": "one batch per conversation: its 6 hypotheses x available variants", "limit": limit,
        "scorers": report, "rows": len(rows),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.monotonic() - clock, 1),
    }
    write_json(out / "manifest.json", manifest)
    return {"out": out.as_posix(), "rows": len(rows),
            "scorers": {key: {field: value for field, value in info.items() if field in
                              ("sequences", "seconds", "sequences_per_second", "boundary_holds", "p_a_plus_p_b")}
                        for key, info in report.items()}}
