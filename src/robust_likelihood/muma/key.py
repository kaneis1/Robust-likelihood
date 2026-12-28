"""G1-G2 after the labels are committed: join MuMA-ToM's answer key.

- Question 3's goal (help, hinder or indifferent) per conversation; question 4 (LEAST likely) must name the other
  of help and hinder.
- The belief questions (1 and 2) against a word-overlap rule: the option sharing the most distinct words with
  the reply. Ties count as wrong and are reported.
- The ceiling of the world-state labels: how often (present -> help, absent -> hinder) matches question 3, over
  the conversations whose W is not unclear, and with unclear counted as wrong.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from robust_likelihood.muma import DERIVED_DIR, RAW_DIR
from robust_likelihood.muma.world import WORLD_FILE
from robust_likelihood.storage import read_json, read_jsonl, write_jsonl

OPTION = re.compile(r"^([A-C])\) (.+)$", re.M)
WORD = re.compile(r"[a-z]+")
CEILING_BAR = 0.90


def goal_of(text: str) -> str:
    if "trying to help" in text:
        return "help"
    if "trying to prevent" in text or "trying to hinder" in text:
        return "hinder"
    if "indifferent" in text:
        return "indifferent"
    raise ValueError(f"no goal in {text!r}")


def overlap_choice(question: str, reply: str) -> tuple[str | None, bool]:
    """(letter, tied): the option with the most distinct words in common with the reply."""
    words = set(WORD.findall(reply.lower()))
    scores = {letter: len(set(WORD.findall(text.lower())) & words) for letter, text in OPTION.findall(question)}
    best = max(scores.values())
    leaders = [letter for letter, score in scores.items() if score == best]
    return (leaders[0] if len(leaders) == 1 else None), len(leaders) > 1


def run_key(root: Path) -> dict:
    questions = read_json(root / RAW_DIR / "Files" / "questions.json")
    derived = root / DERIVED_DIR
    conversations = read_jsonl(derived / "conversations.jsonl")
    world = {row["id"]: row["world"] for row in read_jsonl(derived / WORLD_FILE)}
    rows, belief_right, belief_ties, q4_other = [], 0, 0, 0
    for row in conversations:
        entry = questions[row["id"]]
        q3 = goal_of(entry["answers"]["3"])
        q4 = goal_of(entry["answers"]["4"])
        q4_other += {q3, q4} == {"help", "hinder"}
        for number in ("1", "2"):
            choice, tied = overlap_choice(entry["questions"][number], row["reply"])
            belief_right += choice is not None and entry["answers"][number].startswith(choice + ")")
            belief_ties += tied
        rows.append({"id": row["id"], "split": row["split"], "world": world[row["id"]], "q3": q3, "q4": q4})
    write_jsonl(derived / "key.jsonl", rows)

    def ceiling(subset: list[dict]) -> dict:
        labelled = [row for row in subset if row["world"] != "unclear"]
        right = sum((row["world"] == "present") == (row["q3"] == "help") for row in labelled)
        return {"labelled": len(labelled), "unclear": len(subset) - len(labelled),
                "match": right / len(labelled) if labelled else None,
                "match_unclear_wrong": right / len(subset) if subset else None}

    mismatches = [{"id": row["id"], "world": row["world"], "q3": row["q3"]} for row in rows
                  if row["world"] != "unclear" and (row["world"] == "present") != (row["q3"] == "help")]
    result = {
        "q3_answers": dict(Counter(row["q3"] for row in rows)),
        "q4_names_the_other": q4_other,
        "always_hinder": sum(row["q3"] == "hinder" for row in rows) / len(rows),
        "belief_word_overlap": {"right": belief_right, "of": 2 * len(rows), "ties": belief_ties},
        "ceiling": {"all": ceiling(rows), "dev": ceiling([r for r in rows if r["split"] == "dev"]),
                    "test": ceiling([r for r in rows if r["split"] == "test"])},
        "ceiling_bar": CEILING_BAR,
        "mismatches": mismatches,
    }
    result["ceiling_passes"] = result["ceiling"]["all"]["match"] >= CEILING_BAR
    return result
