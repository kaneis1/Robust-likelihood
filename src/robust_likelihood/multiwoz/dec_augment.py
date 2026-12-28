"""Week of 15 Dec, Part C1 (docs/week_dec15_plan.md): augmented copies of the student's training samples.

Every usable Phase 2 sample x of qwen3_base·F (the x that its matched and cross pairs share) gets up to
five variants [Frozen]:
- typo1, typo2: perturb's typo ops on 1 or 2 different words of 3+ letters (letters only, so numbers and
  words with an apostrophe are left alone); slot words are allowed. perturb.edit_words applies them, so a
  typo that spells a lexicon word is redrawn, as for the test typos. unit_seed(20261215, text, sample,
  kind) seeds the choice of words and ops. A variant exists only if every chosen word was changed.
- fill1: one sentence of the 12 in the training bank, chosen at random; openers and lead-ins go before
  the message, thanks and closings after it.
- fill2: one opener before the message and one thanks after it.
- para: a paraphrase from qwen25_inst (chat template, the frozen prompt and sampling of
  configs/simulator.json week_dec15.augment), kept only if it is non-empty, differs from x, and has x's
  regex slot tuple (semantic.Extractor). Kept paraphrases are data/multiwoz/derived/aug_para.jsonl.
The fillers join the message with a space, as perturb's test fillers do. The typo and fill variants are
regenerated from the seed whenever they are needed and are not stored.

aug-para batches the prompts (left padding) in the samples' sorted order and seeds each batch with
lmcore.text_seed(20261215, "aug-para:<batch index>"), so a rerun with the same batch size draws the same
paraphrases.
"""

from __future__ import annotations

import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from robust_likelihood.multiwoz.perturb import edit_words, unit_seed, words
from robust_likelihood.storage import read_jsonl, write_json, write_jsonl

SEED = 20261215
KINDS = ("typo1", "typo2", "fill1", "fill2", "para")
MIN_LETTERS = 3
PARA_FILE = "aug_para.jsonl"


def augment_config(root: Path) -> dict:
    from robust_likelihood.multiwoz.sim import load_sim_config

    return load_sim_config(root)["week_dec15"]["augment"]


def sample_key(text: str, sample: int) -> str:
    return f"{text}\x1f{sample}"


def usable_samples(samples: list[dict], pool: set[str]) -> list[dict]:
    """The samples a student trains on (wk_student_data.build_pairs): a pool text, scored, not empty."""
    return [row for row in samples if row["text"] in pool and row.get("S") is not None and row["reply"].strip()]


def typo_variant(x: str, text: str, sample: int, kind: str, dose: int, lexicon: frozenset[str],
                 seed: int = SEED) -> tuple[str, list[dict]] | None:
    rng = random.Random(unit_seed(seed, text, str(sample), kind))
    candidates = [(start, end, word) for start, end, word in words(x) if len(word) >= MIN_LETTERS and word.isalpha()]
    if len(candidates) < dose:
        return None
    chosen = sorted(rng.sample(candidates, dose))
    new, edits = edit_words(x, chosen, rng, lexicon)
    if len(edits) < dose or new == x:
        return None
    return new, edits


def fill_variant(x: str, text: str, sample: int, kind: str, fillers: dict, seed: int = SEED) -> str:
    rng = random.Random(unit_seed(seed, text, str(sample), kind))
    if kind == "fill1":
        bank = [(sentence, group in ("openers", "leadins")) for group in ("openers", "leadins", "thanks", "closings")
                for sentence in fillers[group]]
        sentence, before = rng.choice(bank)
        return " ".join([sentence, x.strip()] if before else [x.strip(), sentence])
    if kind == "fill2":
        opener, thanks = rng.choice(fillers["openers"]), rng.choice(fillers["thanks"])
        return " ".join([opener, x.strip(), thanks])
    raise ValueError(kind)


def variants(x: str, text: str, sample: int, config: dict, lexicon: frozenset[str], paraphrase: str | None = None,
             seed: int = SEED) -> dict[str, str]:
    """kind -> the variant's text, for every valid variant of one sample."""
    found = {}
    for kind, dose in config["typo_doses"].items():
        typo = typo_variant(x, text, sample, kind, int(dose), lexicon, seed)
        if typo is not None:
            found[kind] = typo[0]
    for kind in ("fill1", "fill2"):
        found[kind] = fill_variant(x, text, sample, kind, config["fillers"], seed)
    if paraphrase is not None:
        found["para"] = paraphrase
    return found


def load_paraphrases(derived: Path) -> dict[str, str]:
    path = derived / PARA_FILE
    if not path.exists():
        return {}
    return {sample_key(row["text"], row["sample"]): row["para"] for row in read_jsonl(path)}


class Augmenter:
    """Every valid variant of every training sample, built once."""

    def __init__(self, root: Path, derived: Path, seed: int = SEED, with_para: bool = True):
        from robust_likelihood.multiwoz.perturb import load_lexicon

        self.config = augment_config(root)
        self.lexicon = load_lexicon(derived)
        self.paraphrases = load_paraphrases(derived) if with_para else {}
        self.seed = seed
        self._cache: dict[str, dict[str, str]] = {}

    def of(self, x: str, text: str, sample: int) -> dict[str, str]:
        key = sample_key(text, sample)
        if key not in self._cache:
            self._cache[key] = variants(x, text, sample, self.config, self.lexicon, self.paraphrases.get(key), self.seed)
        return self._cache[key]


def check_paraphrase(x: str, para: str, extractor) -> str | None:
    """Why a paraphrase is rejected, or None if it is kept (the plan's three checks)."""
    if not para.strip():
        return "empty"
    if para.strip() == x.strip():
        return "same"
    if extractor.extract(para) != extractor.extract(x):
        return "slots"
    return None


# ---------------------------------------------------------------- aug-build (CPU)


def run_aug_build(root: Path, *, phase2: Path, out: Path, derived: Path | None = None) -> dict:
    """Counts of every training variant, and the leakage checks of the filler bank."""
    from robust_likelihood.clips import perturb as clips_perturb
    from robust_likelihood.multiwoz import DERIVED_DIR
    from robust_likelihood.multiwoz import perturb as multiwoz_perturb
    from robust_likelihood.multiwoz.jev_run import git_state
    from robust_likelihood.multiwoz.semantic import Extractor, load_vocab

    clock = time.monotonic()
    derived = derived or root / DERIVED_DIR
    probe = read_jsonl(derived / "probe.jsonl")
    pool = {row["text"] for row in probe if row["set"] == "clean"}
    rows = usable_samples(read_jsonl(phase2 / "lm_samples.jsonl"), pool)
    augmenter = Augmenter(root, derived)
    extractor = Extractor(load_vocab(derived))
    counts: Counter = Counter()
    per_sample: Counter = Counter()
    slots_changed: Counter = Counter()
    ops: Counter = Counter()
    examples = []
    picked = set(random.Random(f"{SEED}:aug-build:examples").sample(range(len(rows)), min(8, len(rows))))
    for index, row in enumerate(rows):
        found = augmenter.of(row["reply"], row["text"], row["sample"])
        counts.update(found.keys())
        per_sample[len(found)] += 1
        before = extractor.extract(row["reply"])
        for kind, value in found.items():
            if kind != "para" and extractor.extract(value) != before:
                slots_changed[kind] += 1
        for kind, dose in augmenter.config["typo_doses"].items():
            typo = typo_variant(row["reply"], row["text"], row["sample"], kind, int(dose), augmenter.lexicon)
            if typo is not None:
                ops.update(f"{kind}:{edit['op']}" for edit in typo[1])
        if index in picked:
            examples.append({"text": row["text"], "sample": row["sample"], "x": row["reply"], "variants": found})
    bank = {sentence for group in augmenter.config["fillers"].values() for sentence in group}
    tests = {"multiwoz.perturb": set(multiwoz_perturb.GREETINGS + multiwoz_perturb.LEADINS + multiwoz_perturb.THANKS
                                     + multiwoz_perturb.CLOSINGS),
             "clips.perturb": set(clips_perturb.OPENERS + clips_perturb.THANKS)}
    result = {"usable_samples": len(rows), "variants": {kind: counts.get(kind, 0) for kind in KINDS},
              "variant_share": {kind: counts.get(kind, 0) / len(rows) for kind in KINDS} if rows else {},
              "variants_per_sample": dict(sorted(per_sample.items())),
              "regex_slots_changed": {kind: slots_changed.get(kind, 0) for kind in KINDS if kind != "para"},
              "typo_ops": dict(sorted(ops.items())),
              "filler_bank": sorted(bank), "bank_overlap": {name: sorted(bank & found) for name, found in tests.items()},
              "paraphrases_loaded": len(augmenter.paraphrases), "examples": examples}
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics_c1.json", result)
    write_json(out / "manifest_c1.json", {"kind": "aug-build", "git": git_state(root), "phase2": phase2.as_posix(),
                                          "seed": SEED, "config": augmenter.config,
                                          "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                          "elapsed_seconds": round(time.monotonic() - clock, 1)})
    return {key: result[key] for key in ("usable_samples", "variants", "variants_per_sample", "bank_overlap",
                                         "paraphrases_loaded")}


# ---------------------------------------------------------------- aug-para (GPU)


def sampling_is_tempered(model, prefix: list[int], config) -> bool:
    """The only processor is the temperature: every step's scores equal the logits divided by it, so no
    default of the model (Qwen ships top_p 0.8, top_k 20, repetition penalty 1.05) changes the draws."""
    import torch

    from robust_likelihood.lmcore import with_settings

    device = next(model.parameters()).device
    ids = torch.tensor([prefix], dtype=torch.long, device=device)
    probe = with_settings(config, max_new_tokens=3, num_return_sequences=2, output_scores=True, output_logits=True,
                          return_dict_in_generate=True)
    output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=probe)
    return len(output.scores) == len(output.logits) and all(
        torch.allclose(score.float(), logit.float() / float(config.temperature), rtol=1e-4, atol=1e-4)
        for score, logit in zip(output.scores, output.logits))


def generate_batch(model, prompts: list[list[int]], config, pad: int, end: int, seed: int) -> list[tuple[list[int], bool]]:
    """One left-padded batch: each prompt's new tokens up to the end-of-turn token, and whether it ended."""
    import torch

    device = next(model.parameters()).device
    width = max(len(prompt) for prompt in prompts)
    ids = torch.full((len(prompts), width), pad, dtype=torch.long)
    mask = torch.zeros((len(prompts), width), dtype=torch.long)
    for row, prompt in enumerate(prompts):
        ids[row, width - len(prompt):] = torch.tensor(prompt, dtype=torch.long)
        mask[row, width - len(prompt):] = 1
    torch.manual_seed(seed)
    output = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device), generation_config=config)
    found = []
    for row in output[:, width:].tolist():
        ended = end in row
        found.append((row[: row.index(end)] if ended else [token for token in row if token != pad], ended))
    return found


def run_aug_para(root: Path, *, model_key: str, phase2: Path, derived: Path | None = None,
                 results_root: Path | None = None, batch_size: int = 128, limit: int | None = None,
                 dtype: str = "bfloat16", device: str | None = None, model=None, tokenizer=None,
                 now: datetime | None = None) -> dict:
    """Paraphrase every usable training sample; write every draw to the run folder, and the kept ones to
    derived/aug_para.jsonl (a smoke run with limit writes only the run folder)."""
    from robust_likelihood.multiwoz import DERIVED_DIR, RESULTS_DIR
    from robust_likelihood.multiwoz.semantic import Extractor, load_vocab

    derived = derived or root / DERIVED_DIR
    pool = {row["text"] for row in read_jsonl(derived / "probe.jsonl") if row["set"] == "clean"}
    rows = sorted(usable_samples(read_jsonl(phase2 / "lm_samples.jsonl"), pool),
                  key=lambda row: (row["text"], row["sample"]))
    if limit:
        rows = rows[:limit]
    extractor = Extractor(load_vocab(derived))
    return paraphrase_rows(root, model_key=model_key, rows=[(row["text"], row["sample"], row["reply"]) for row in rows],
                           check=lambda x, para: check_paraphrase(x, para, extractor), seed_label="aug-para",
                           run_root=results_root or root / RESULTS_DIR, out_file=None if limit else derived / PARA_FILE,
                           smoke=bool(limit), batch_size=batch_size, dtype=dtype, device=device, model=model,
                           tokenizer=tokenizer, now=now, extra={"phase2": phase2.as_posix()})


def paraphrase_rows(root: Path, *, model_key: str, rows: list[tuple[str, int, str]], check, seed_label: str,
                    run_root: Path, out_file: Path | None, smoke: bool, batch_size: int = 128,
                    dtype: str = "bfloat16", device: str | None = None, model=None, tokenizer=None,
                    now: datetime | None = None, extra: dict | None = None, seed: int = SEED,
                    run_name: str | None = None) -> dict:
    """Paraphrase (text, sample, x) rows in their order, batches seeded text_seed(seed (20261215),
    "<seed_label>:<batch index>"); check(x, para) is the rejection reason or None. Every draw goes to the run
    folder (run_name, or <UTC>-augpara-<model>), the kept ones to out_file."""
    from robust_likelihood.lmcore import end_of_turn_id, load_model, pick_device, reply_ids, sampling_config, text_seed
    from robust_likelihood.multiwoz.jev_run import git_state
    from robust_likelihood.multiwoz.sim import load_sim_config, use_config

    config = load_sim_config(root)
    augment = config["week_dec15"]["augment"]
    if model_key != augment["paraphraser"]:
        raise ValueError(f"the plan paraphrases with {augment['paraphraser']}")
    spec = config["models"][model_key]
    started = now or datetime.now(timezone.utc)
    clock = time.monotonic()
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"])
    if model is None:
        model = load_model(spec["id"], spec["revision"], dtype, pick_device(device))
    model.eval()
    end = end_of_turn_id(tokenizer)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else end
    generation = use_config(model, sampling_config(augment["paraphrase_sampling"], end, pad))

    def prompt_ids(x: str) -> list[int]:
        # Rendered, then tokenized without special tokens: what apply_chat_template(tokenize=True) does.
        messages = [{"role": "user", "content": augment["paraphrase_prompt"].format(x=x)}]
        return reply_ids(tokenizer, tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                                                  **spec.get("template_kwargs", {})))

    prompts = [prompt_ids(x) for _, _, x in rows]
    tempered = sampling_is_tempered(model, prompts[0], generation) if prompts else None
    run_dir = run_root / (run_name or f"{started.strftime('%Y%m%dT%H%M%SZ')}-augpara-{model_key}" + ("-smoke" if smoke else ""))
    out, gen_clock = [], time.monotonic()
    for index, start in enumerate(range(0, len(rows), batch_size)):
        chunk = rows[start:start + batch_size]
        drawn = generate_batch(model, prompts[start:start + batch_size], generation, pad, end,
                               text_seed(seed, f"{seed_label}:{index}"))
        for (text, sample, x), (tokens, ended) in zip(chunk, drawn):
            para = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            reason = check(x, para)
            out.append({"text": text, "sample": sample, "x": x, "para": para, "ended": ended,
                        "kept": reason is None, "rejected": reason, "batch": index})
    seconds = time.monotonic() - gen_clock
    kept = [row for row in out if row["kept"]]
    write_jsonl(run_dir / "paraphrases.jsonl", out)
    if out_file is not None:
        write_jsonl(out_file, [{key: row[key] for key in ("text", "sample", "x", "para")} for row in kept])
    manifest = {"kind": "aug-para", "model_key": model_key, "model": spec["id"], "revision": spec["revision"],
                "git": git_state(root), **(extra or {}), "prompt": augment["paraphrase_prompt"],
                "sampling": augment["paraphrase_sampling"], "sampling_is_tempered": tempered, "seed": seed,
                "seed_rule": f"torch.manual_seed(text_seed({seed}, '{seed_label}:<batch index>')), samples sorted "
                             "by (text, sample)", "batch_size": batch_size, "dtype": dtype, "samples": len(rows),
                "kept": len(kept), "keep_rate": len(kept) / len(out) if out else None,
                "rejected": dict(Counter(row["rejected"] for row in out if row["rejected"])),
                "not_ended": sum(1 for row in out if not row["ended"]),
                "kept_not_ended": sum(1 for row in kept if not row["ended"]),
                "generation_seconds": round(seconds, 1),
                "samples_per_second": len(rows) / seconds if seconds > 0 else None,
                "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "elapsed_seconds": round(time.monotonic() - clock, 1)}
    write_json(run_dir / "manifest.json", manifest)
    return {"run_dir": str(run_dir), **{key: manifest[key] for key in ("samples", "kept", "keep_rate", "rejected",
                                                                      "not_ended", "sampling_is_tempered",
                                                                      "samples_per_second")}}
