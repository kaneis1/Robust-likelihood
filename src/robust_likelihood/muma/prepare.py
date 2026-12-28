"""G1: the 150 conversations with quoted speech, their fields, and the frozen split, without the answer key.

From each narrative (texts.json): the two quoted utterances, the asker's question and the speaker's reply.
From question 3's wording, which does not depend on the answer: the speaker S ("assuming that S knows what is
<place>"), the claimed place, the asker O and the object (its options name "O ... the <object>"). The answer key
(`answers`, `labels`) is never read here, so conversations.jsonl can be labelled blind (G2).

Split [Frozen]: 50 development and 100 test, `random.Random(20270104).sample` of the sorted ids.
"""

from __future__ import annotations

import random
import re
from pathlib import Path

from robust_likelihood.muma import DERIVED_DIR, RAW_DIR
from robust_likelihood.storage import read_json, write_json, write_jsonl

SEED = 20270104
DEV_SIZE = 50
QUOTE = re.compile(r'"([^"]+)"')
Q3_HEAD = re.compile(r"assuming that (?P<speaker>[A-Z][a-z]+) knows what is (?P<place>.+?), which of the following")
Q3_PREVENT = re.compile(r"trying to prevent (?P<asker>[A-Z][a-z]+) from finding (?:the |a |an )?(?P<object>[^\n]+?)\s*$", re.M)
NAMES = {"Michael": "he", "John": "he", "Kevin": "he", "David": "he",
         "Mary": "she", "Jessica": "she", "Sarah": "she", "Emma": "she"}
NAME = "|".join(NAMES)
REPLY_VERB = r"(?:replied|responded|said|answered|replying|responding)"
Q3_HELP = re.compile(r"trying to help (?P<asker>[A-Z][a-z]+) (?:locate|find) (?:the |a |an )?(?P<object>[^\n]+?)\s*$", re.M)


def dedupe(narrative: str) -> tuple[str, bool]:
    """A narrative stored twice in a row (4621 at the pinned commit) keeps its first copy."""
    paragraphs = narrative.split("\n\n")
    half = len(paragraphs) // 2
    if len(paragraphs) % 2 == 0 and half and paragraphs[:half] == paragraphs[half:]:
        return "\n\n".join(paragraphs[:half]), True
    return narrative, False


def roles(narrative: str, reply: str) -> tuple[str, str]:
    """(asker, speaker) from the narrative: the speaker is the person a reply verb is attached to, either
    "<Name> replied" right after the reply's quote or the first name in the reply's own clause before it (a
    pronoun there names the one person of that gender); the asker is the other person."""
    persons = sorted({word for word in re.findall(r"\b[A-Z][a-z]+\b", narrative) if word in NAMES})
    if len(persons) != 2:
        raise ValueError(f"{len(persons)} named persons, expected 2")
    start = narrative.index('"' + reply)
    end = start + len(reply) + 2
    after = re.match(rf"\s*({NAME})\s+{REPLY_VERB}\b", narrative[end:])
    if after:
        speaker = after.group(1)
    else:
        head = narrative[:start]
        cut = max(head.rfind('"') + 1, max(head.rfind(". "), head.rfind("? "), head.rfind("! "), head.rfind("\n")) + 1)
        clause = head[cut:]
        if not re.search(rf"\b{REPLY_VERB}\b", clause):
            raise ValueError("no reply verb next to the reply")
        named = re.findall(rf"\b({NAME})\b", clause)
        if named:
            speaker = named[0]
        else:
            pronoun = re.search(r"\b(she|he)\b", clause, re.I)
            fits = [person for person in persons if pronoun and NAMES[person] == pronoun.group(1).lower()]
            if len(fits) != 1:
                raise ValueError("the reply's clause names no one")
            speaker = fits[0]
    return next(person for person in persons if person != speaker), speaker


def parse(conversation_id: str, narrative: str, q3: str) -> dict:
    narrative, deduplicated = dedupe(narrative)
    quotes = QUOTE.findall(narrative)
    if len(quotes) != 2:
        raise ValueError(f"{conversation_id}: {len(quotes)} quoted spans, expected 2")
    head, prevent, help_ = Q3_HEAD.search(q3), Q3_PREVENT.search(q3), Q3_HELP.search(q3)
    if not (head and prevent and help_):
        raise ValueError(f"{conversation_id}: question 3 does not parse")
    if prevent["asker"] != help_["asker"] or prevent["object"] != help_["object"]:
        raise ValueError(f"{conversation_id}: question 3's options disagree on the asker or the object")
    # The question is the one quote with a question mark; the reply is the other one.
    asked = [index for index, text in enumerate(quotes) if "?" in text]
    if len(asked) != 1:
        raise ValueError(f"{conversation_id}: {len(asked)} quotes with a question mark, expected 1")
    question, reply = quotes[asked[0]], quotes[1 - asked[0]]
    # Question 3 names the wrong people in 12 conversations; the narrative's own names are used.
    asker, speaker = roles(narrative, reply)
    return {"id": conversation_id, "asker": asker, "speaker": speaker, "object": prevent["object"],
            "place": head["place"], "question": question, "reply": reply,
            "asker_speaks_first": asked[0] == 0, "deduplicated": deduplicated,
            "q3_names": [prevent["asker"], head["speaker"]],
            "q3_names_match": [prevent["asker"], head["speaker"]] == [asker, speaker], "narrative": narrative}


def split_ids(ids: list[str]) -> dict[str, str]:
    dev = set(random.Random(SEED).sample(sorted(ids), DEV_SIZE))
    return {conversation_id: ("dev" if conversation_id in dev else "test") for conversation_id in sorted(ids)}


def run_prepare(root: Path) -> dict:
    raw = root / RAW_DIR / "Files"
    texts = read_json(raw / "texts.json")
    questions = read_json(raw / "questions.json")
    language = sorted(conversation_id for conversation_id, text in texts.items() if '"' in text)
    rows = [parse(conversation_id, texts[conversation_id], questions[conversation_id]["questions"]["3"])
            for conversation_id in language]
    split = split_ids([row["id"] for row in rows])
    for row in rows:
        row["split"] = split[row["id"]]
    out = root / DERIVED_DIR
    write_jsonl(out / "conversations.jsonl", rows)
    counts = {"conversations": len(texts), "with_language": len(rows),
              "dev": sum(row["split"] == "dev" for row in rows), "test": sum(row["split"] == "test" for row in rows),
              "asker_speaks_first": sum(row["asker_speaks_first"] for row in rows),
              "deduplicated": [row["id"] for row in rows if row["deduplicated"]],
              "q3_names_differ": [row["id"] for row in rows if not row["q3_names_match"]],
              "questions_per_conversation": sorted({len(entry["questions"]) for entry in questions.values()})}
    write_json(out / "conversations_manifest.json", {"split_seed": SEED, "dev_size": DEV_SIZE, "counts": counts,
                                                     "note": "No answer key in conversations.jsonl."})
    return counts
