"""Week of 15 Dec, Part C2 (docs/week_dec15_plan.md): the student's teacher under another reference, the
augmentation of its training pairs, and its predictions on the B2 negation set.

Reference [Frozen]: under `none`, s = S(x | h); under `chat`, s = S(x | h) - S(x | chat), with S(x | chat)
from qwen3_base's refscore run. Part F's `all` routes exactly as chat, from the refscore run that scored it. H, sigma and the clip are that reference's (dec_refs.reference_stats: the
463 clean texts' own samples, uniform weights, pooled 0.5% / 99.5% quantiles of T). The bin edges and
centres stay cent1B:6bins'. `broad` is wk_student_data's teacher unchanged.

Augmentation (aug = on): each time a training pair is drawn, its x is replaced with probability 0.5 by
one of its valid variants (dec_augment), chosen uniformly; the target stays the clean x's. The draws use
their own generator, random.Random(f"{seed}:aug"), so a seed's shuffle order is the same with and without
augmentation. Validation pairs are never augmented; the validation loss on augmented validation pairs
(each one's x replaced by one of its variants, chosen uniformly with random.Random(f"{seed}:aug-val")) is
reported next to it and plays no part in choosing the best state.
"""

from __future__ import annotations

import random
from pathlib import Path

from robust_likelihood.storage import read_json, read_jsonl, write_json, write_jsonl

REFS = ("none", "broad", "chat", "all")
AUG_PROBABILITY = 0.5


def ref_scores(refscore: Path | None, ref: str) -> tuple[dict, dict]:
    """(text, sample) -> S(x | ref) of every sample, and item -> S(x | ref) of every human turn; under none, 0."""
    if ref == "none":
        return _Zero(), _Zero()
    if refscore is None:
        raise ValueError(f"reference {ref} needs qwen3_base's refscore run")
    rows = [row for row in read_jsonl(refscore / "refscore.jsonl") if row["ref"] == ref]
    samples = {(row["text"], row["sample"]): row["S"] for row in rows if row["source"] == "sample"}
    human = {row["item_id"]: row["S"] for row in rows if row["source"] == "human"}
    return samples, human


class _Zero(dict):
    def __missing__(self, key):
        return 0.0

    def get(self, key, default=None):
        return 0.0


def ref_scheme(root: Path, phase2: Path, choice: str, ref: str, refscore: Path | None = None,
               derived: Path | None = None) -> tuple[dict, object, dict | None, dict | None]:
    """The scheme of the teacher under ref, typv0 Inputs, and the samples' and human turns' S(x | ref)
    (None and None under broad, whose teacher is wk_student_data.teacher unchanged)."""
    from robust_likelihood.multiwoz.dec_refs import reference_stats
    from robust_likelihood.multiwoz.wk_student_data import teacher

    if ref not in REFS:
        raise ValueError(f"unknown reference {ref}")
    base, inputs = teacher(root, phase2, choice, derived)
    if ref == "broad":
        return base, inputs, None, None
    if choice != "cent1B:6bins":
        raise ValueError("another reference keeps cent1B:6bins' edges; cent1Q's quantile edges would move")
    sample_ref, human_ref = ref_scores(None if ref == "none" else refscore, ref)
    pool = set(inputs.pool)
    samples: dict[str, list[dict]] = {}
    for row in read_jsonl(phase2 / "lm_samples.jsonl"):
        if row["text"] in pool and row.get("S") is not None:
            samples.setdefault(row["text"], []).append(
                {"S": row["S"], "ref": {ref: sample_ref.get((row["text"], row["sample"]))}})
    stats = reference_stats(samples, ref)
    scheme = dict(base, H=stats["H"], sigma=stats["sigma"], clip=stats["clip"], ref=ref,
                  ref_stats={key: stats[key] for key in ("texts", "samples", "var_ratio", "corr_S_ref")})
    return scheme, inputs, sample_ref, human_ref


def ref_human_targets(inputs, scheme: dict, human_ref: dict | None) -> dict[tuple[str, str], dict]:
    """(item, hyp_key) -> the teacher's target under the scheme's reference, for every clean human pair."""
    from robust_likelihood.multiwoz.wk_student_data import human_targets, target

    if human_ref is None:
        return human_targets(inputs, scheme)
    found = {}
    for cell in inputs.cells:
        item, key, hvar, uvar = cell["key"]
        if hvar == uvar == "original" and human_ref.get(item) is not None:
            found[(item, key)] = target(cell["S"] - human_ref[item], scheme)
    return found


# ---------------------------------------------------------------- augmentation


def pair_variants(pairs: list[dict], augmenter, excluded: set[str] | None = None) -> dict[str, list[str]]:
    """sample key -> the texts of its valid variants, in dec_augment.KINDS order; a variant whose text is in
    excluded (Part D: the CLIPS test units) is left out."""
    from robust_likelihood.multiwoz.dec_augment import KINDS, sample_key

    found = {}
    for pair in pairs:
        key = sample_key(pair["text_from"], pair["sample"])
        if key not in found:
            variants = augmenter.of(pair["x"], pair["text_from"], pair["sample"])
            found[key] = [variants[kind] for kind in KINDS if kind in variants
                          and not (excluded and variants[kind].strip() in excluded)]
    return found


def make_augment(variants: dict[str, list[str]], encode_pair, probability: float = AUG_PROBABILITY):
    """augment(row, rng) -> the ids the step trains on: the row's own, or a variant's with the probability."""
    from robust_likelihood.multiwoz.dec_augment import sample_key

    def augment(row: dict, rng: random.Random) -> list[int]:
        draw = rng.random()
        options = variants.get(sample_key(row["text_from"], row["sample"]), [])
        if draw >= probability or not options:
            return row["ids"]
        return encode_pair(row["h"], rng.choice(options))

    return augment


def augmented_validation(val: list[dict], variants: dict[str, list[str]], encode_pair, seed: int) -> list[dict]:
    """Every validation pair whose x has a variant, with x replaced by one chosen uniformly."""
    from robust_likelihood.multiwoz.dec_augment import sample_key

    rng = random.Random(f"{seed}:aug-val")
    found = []
    for row in val:
        options = variants.get(sample_key(row["text_from"], row["sample"]), [])
        if options:
            found.append(dict(row, ids=encode_pair(row["h"], rng.choice(options))))
    return found


# ---------------------------------------------------------------- negation predictions


def negation_rows(derived: Path) -> list[dict]:
    """Every (unit, variant, hypothesis) of the B2 negation set, as student prediction rows."""
    from robust_likelihood.multiwoz.dec_negation import UNITS_FILE, scoring_rows

    path = derived / UNITS_FILE
    if not path.exists():
        return []
    return [{"set": "negation", "unit_id": row["unit_id"], "item_id": row["item_id"], "slot": row["slot"],
             "variant": row["variant"], "hyp": row["hyp"], "h": row["text"], "x": row["utterance"]}
            for row in scoring_rows(read_jsonl(path))]


def write_negation_predictions(run_dir: Path, student, tokenizer, rows: list[dict], settings: dict, pad: int,
                               device) -> int:
    from robust_likelihood.multiwoz.wk_student import encode, predict

    if not rows:
        return 0
    for row in rows:
        row["ids"] = encode(tokenizer, row["h"], row["x"], settings["max_tokens"])
    found, _ = predict(student, rows, pad, device)
    write_jsonl(run_dir / "predictions_neg.jsonl",
                [dict({key: value for key, value in row.items() if key not in ("ids", "h", "x")}, output=output)
                 for row, output in zip(rows, found)])
    return len(rows)


def rebuild_student(run_dir: Path, *, device: str | None = None, backbone=None, tokenizer=None):
    """A trained student from its run folder: (student, tokenizer, manifest, pad, device)."""
    import torch

    from robust_likelihood.multiwoz.wk_student import RUNS, build_student

    manifest = read_json(run_dir / "manifest.json")
    spec, settings, scheme = RUNS[manifest["run"]], manifest["settings"], manifest["scheme"]
    picked = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(manifest["backbone"]["id"], revision=manifest["backbone"]["revision"])
    if backbone is None:
        from transformers import AutoModel

        backbone = AutoModel.from_pretrained(manifest["backbone"]["id"], revision=manifest["backbone"]["revision"],
                                             torch_dtype=torch.bfloat16).to(picked)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    outputs = 1 if spec["loss"] == "mse" else len(scheme["edges"]) + 1
    student, _ = build_student(backbone, backbone.config.hidden_size, spec["head"], outputs, settings)
    state = torch.load(run_dir / "checkpoint.pt", map_location=picked)
    missing, unexpected = student.load_state_dict(state, strict=False)
    if unexpected or any(name.startswith("head.") or name.endswith((".A", ".B")) for name in missing):
        raise ValueError(f"the checkpoint does not fit the student: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return student, tokenizer, manifest, pad, picked


def student_predict(root: Path, run_dir: Path, *, device: str | None = None, derived: Path | None = None,
                    check_pairs: int = 256, backbone=None, tokenizer=None) -> dict:
    """Rebuild a trained student from its checkpoint, check it against its own predictions on the first
    check_pairs human pairs, and predict the negation set (predictions_neg.jsonl)."""
    from robust_likelihood.multiwoz import DERIVED_DIR
    from robust_likelihood.multiwoz.wk_student import encode, predict

    derived = derived or root / DERIVED_DIR
    student, tokenizer, manifest, pad, picked = rebuild_student(run_dir, device=device, backbone=backbone,
                                                                tokenizer=tokenizer)
    settings = manifest["settings"]
    saved = [row for row in read_jsonl(run_dir / "predictions.jsonl") if row["set"] == "human"][:check_pairs]
    from robust_likelihood.multiwoz.wk_student import evaluation_rows

    texts = {(row["item_id"], row["hyp_key"]): row for row in evaluation_rows(root, derived) if row["set"] == "human"}
    check = [dict(texts[(row["item_id"], row["hyp_key"])]) for row in saved]
    for row in check:
        row["ids"] = encode(tokenizer, row["h"], row["x"], settings["max_tokens"])
    again, _ = predict(student, check, pad, picked)

    def gap(a, b):
        return max(abs(x - y) for x, y in zip(a, b)) if isinstance(a, list) else abs(a - b)

    gaps = [gap(row["output"], value) for row, value in zip(saved, again)]
    predicted = write_negation_predictions(run_dir, student, tokenizer, negation_rows(derived), settings, pad, picked)
    report = {"checked_pairs": len(gaps), "max_abs_gap": max(gaps) if gaps else None,
              "mean_abs_gap": sum(gaps) / len(gaps) if gaps else None, "negation_predicted": predicted,
              "device": str(picked)}
    write_json(run_dir / "predict_neg.json", report)
    return {"run_dir": str(run_dir), **report}
