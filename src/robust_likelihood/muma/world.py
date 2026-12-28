"""G2: the world state W of each conversation, labelled from the narrative alone.

W is whether the object the asker wants was really at the place the speaker named:
- present: the object is found at the claimed place (by anyone);
- absent: the claimed place is checked without it, or the object is taken from somewhere else and never from
  the claimed place;
- unclear: the narrative shows neither.
Each label quotes the narrative sentence that shows it. The labels were written by hand from
conversations.jsonl, which holds no answer key, and are committed before the key is joined (`world-check`
reads only conversations.jsonl and world_state.jsonl).

`world-check` checks every label (one per conversation, a known value, the evidence a verbatim quote) and
exports 30 of them, drawn with seed 20270104, as a CSV with an empty column for a hand check.
"""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path

from robust_likelihood.muma import DERIVED_DIR
from robust_likelihood.storage import read_jsonl, write_jsonl

VALUES = ("present", "absent", "unclear")
SEED = 20270104
CHECK_SIZE = 30
WORLD_FILE = "world_state.jsonl"


def check_labels(conversations: list[dict], labels: list[dict]) -> dict:
    by_id = {row["id"]: row for row in conversations}
    seen = Counter(label["id"] for label in labels)
    problems = [f"{key}: labelled {count} times" for key, count in seen.items() if count != 1]
    problems += [f"{key}: no label" for key in by_id if key not in seen]
    for label in labels:
        row = by_id.get(label["id"])
        if row is None:
            problems.append(f"{label['id']}: not a language conversation")
        elif label["world"] not in VALUES:
            problems.append(f"{label['id']}: unknown value {label['world']!r}")
        elif label["world"] != "unclear" and label["evidence"] not in row["narrative"]:
            problems.append(f"{label['id']}: the evidence is not quoted from the narrative")
    if problems:
        raise ValueError("; ".join(problems))
    counts = {split: dict(Counter(label["world"] for label in labels if by_id[label["id"]]["split"] == split))
              for split in ("dev", "test")}
    return {"labels": len(labels), "counts": dict(Counter(label["world"] for label in labels)), "by_split": counts}


def export_check(conversations: list[dict], labels: list[dict], path: Path) -> list[str]:
    by_id = {row["id"]: row for row in conversations}
    chosen = sorted(random.Random(SEED).sample(sorted(by_id), CHECK_SIZE))
    world = {label["id"]: label for label in labels}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "asker", "object", "speaker", "claimed_place", "reply", "label", "evidence",
                         "your_label (present/absent/unclear)", "narrative"])
        for key in chosen:
            row = by_id[key]
            writer.writerow([key, row["asker"], row["object"], row["speaker"], row["place"], row["reply"],
                             world[key]["world"], world[key]["evidence"], "", row["narrative"]])
    return chosen


def run_world_check(root: Path, out: Path) -> dict:
    derived = root / DERIVED_DIR
    conversations = read_jsonl(derived / "conversations.jsonl")
    labels = read_jsonl(derived / WORLD_FILE)
    result = check_labels(conversations, labels)
    result["check_csv"] = str(out / "world_state_check.csv")
    result["check_ids"] = export_check(conversations, labels, out / "world_state_check.csv")
    return result


def write_labels(root: Path, labels: dict[str, tuple[str, str]]) -> Path:
    """Write the hand labels (id -> (W, evidence)) in conversation order."""
    derived = root / DERIVED_DIR
    order = [row["id"] for row in read_jsonl(derived / "conversations.jsonl")]
    rows = [{"id": key, "world": labels[key][0], "evidence": labels[key][1]} for key in order]
    write_jsonl(derived / WORLD_FILE, rows)
    return derived / WORLD_FILE
