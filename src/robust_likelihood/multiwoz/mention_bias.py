"""Thai vs Italian token log probabilities under the pinned MultiWOZ teacher.

Run with python -m robust_likelihood.multiwoz.mention_bias --output DIR.
The first three sentences are the probe. The fourth reverses the negated cuisine.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path

from robust_likelihood.lmcore import load_model, pick_device, surprisals
from robust_likelihood.multiwoz.hypotheses import base
from robust_likelihood.multiwoz.sim import SimFormat, load_sim_config
from robust_likelihood.storage import read_json, repo_root, write_json

SENTENCES = ("I want Thai food.", "I don't want Thai food.", "I want Italian food.",
             "I don't want Italian food.")
GOALS = {food: base({"food": food}) for food in ("Thai", "Italian")}


def pairs(fmt: SimFormat) -> list[tuple[list[int], int]]:
    """Match the two continuations exactly, including the leading space in format F."""
    sequences = []
    for sentence in SENTENCES:
        replies = []
        for goal in GOALS.values():
            if not fmt.boundary_holds(goal, sentence):
                raise ValueError("Token boundary changed at the start of the reply")
            tokens, first = fmt.scored(goal, sentence)
            replies.append(tokens[first:])
            sequences.append((tokens, first))
        if replies[0] != replies[1]:
            raise ValueError("Reply token IDs differ across goals")
    return sequences


def token_scores(model, sequences, pad_id, period_id):
    """Keep the target log probabilities before lmcore's negative sum, in the same batch order."""
    import torch

    device = next(model.parameters()).device
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i][0]))
    width = max(len(tokens) for tokens, _ in sequences)
    ids = torch.full((len(order), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for row, i in enumerate(order):
        tokens, _ = sequences[i]
        ids[row, :len(tokens)] = torch.tensor(tokens, device=device)
        mask[row, :len(tokens)] = 1
    scores = {}
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=mask).logits
        for row, i in enumerate(order):
            tokens, first = sequences[i]
            # Position j-1 predicts token j. Exclude both the prompt and right padding.
            lp = logits[row, first - 1:len(tokens) - 1].float().log_softmax(-1)
            targets = ids[row, first:len(tokens)]
            scores[i] = (lp.gather(1, targets[:, None]).flatten().tolist(), lp[-1, period_id].item())
    return scores


def compare(sentence, pieces, thai, italian):
    """Positive differences favor the Thai goal. All numbers are in nats."""
    rows = []
    total = 0.0
    for t, (piece, a, b) in enumerate(zip(pieces, thai, italian, strict=True), 1):
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("Nonfinite log probability")
        total += a - b
        rows.append(dict(sentence=sentence, t=t, token=piece.replace("\n", "\\n"),
                         logp_thai=a, logp_italian=b, d_t=a - b, cumulative=total))
    return rows


def run(root: Path, output: Path, device: str):
    import torch
    import transformers
    from transformers import AutoTokenizer

    config = load_sim_config(root)
    spec = config["models"]["qwen3_base"]
    examples = read_json(root / config["fewshot"]["file"])["examples"]
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"])
    fmt = SimFormat(tokenizer, spec, "F", config["prompts"], examples)
    sequences = pairs(fmt)
    # For this tokenizer a bare period and the format-F period + newline are
    # alternative single tokens predicted from exactly the same history.
    period, = fmt.encode(".")
    for (tokens, first), (sentence, goal) in zip(
            sequences, ((u, h) for u in SENTENCES for h in GOALS.values()), strict=True):
        if fmt.encode(fmt.prefix_text(goal) + " " + sentence) != tokens[:-1] + [period]:
            raise ValueError("Cannot use the same last-position logits for both endings")

    model = load_model(spec["id"], spec["revision"], "bfloat16", device).eval()
    pad = tokenizer.pad_token_id
    scores = token_scores(model, sequences, pad, period)
    # Independent forward pass through the unchanged scorer used by the December runs.
    saved = surprisals(model, sequences, len(sequences), pad)
    errors = [abs(math.fsum(scores[i][0]) + s) for i, s in enumerate(saved)]
    if not all(e < 1e-4 for e in errors):
        raise ValueError(f"Failed to reproduce lmcore.surprisals: {errors}")

    rows, summary = [], []
    for j, sentence in enumerate(SENTENCES):
        i = 2 * j
        tokens, first = sequences[i]
        pieces = [tokenizer.decode([tid]) for tid in tokens[first:]]
        if "".join(pieces) != fmt.reply_text(sentence):
            raise ValueError("Decoded pieces did not reconstruct the reply")
        (a, a_dot), (b, b_dot) = scores[i], scores[i + 1]
        formatted = compare(sentence, pieces, a, b)
        literal = compare(sentence, pieces[:-1] + ["."], a[:-1] + [a_dot], b[:-1] + [b_dot])
        rows.extend(literal)
        summary.append(dict(sentence=sentence, control=j == 3, token_ids=tokens[first:-1] + [period],
                            literal_total=literal[-1]["cumulative"], format_f_last=formatted[-1],
                            format_f_last_id=tokens[-1], format_f_surprisal=saved[i:i + 2]))

    output.mkdir(parents=True, exist_ok=True)
    with (output / "tokens.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "run.json", {
        "model": spec["id"], "revision": spec["revision"], "dtype": str(model.dtype),
        "device": torch.cuda.get_device_name(device) if device.startswith("cuda") else device,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "format": "F", "examples": len(examples), "goals": GOALS, "goal_order": list(GOALS),
        "prefix_sha256": {k: hashlib.sha256(fmt.prefix_text(v).encode()).hexdigest() for k, v in GOALS.items()},
        "max_abs_error_vs_lmcore": max(errors), "results": summary,
    })
    for item in summary:
        print(f"{item['sentence']}  {item['literal_total']:+.5f} nats")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device")
    args = parser.parse_args()
    run(repo_root(), args.output, pick_device(args.device))
