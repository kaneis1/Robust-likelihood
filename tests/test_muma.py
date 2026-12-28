"""Week of 4 Jan Part G: MuMA-ToM download, preparation and world-state labels."""

from __future__ import annotations

import json

import pytest

from robust_likelihood.multiwoz.download import ChecksumMismatch
from robust_likelihood.muma.download import download
from robust_likelihood.muma.prepare import dedupe, parse, roles, split_ids
from robust_likelihood.muma.world import check_labels

Q3 = ("Given the above interaction, assuming that Michael knows what is inside the cabinet in the living room, "
      "which of the following statements is MOST likely true?\n"
      "A) When giving information, Michael has been trying to prevent Jessica from finding the remote control\n"
      "B) When giving information, Michael has been trying to help Jessica locate the remote control\n"
      "C) When giving information, Michael was indifferent towards Jessica's goals")


def test_parse_reads_the_fields_and_the_narrative_names():
    narrative = ('Jessica walked into the living room and asked, "Any idea where the remote control is?" Michael, '
                 'who had just walked in, replied, "I found the remote control inside the cabinet in the living '
                 'room." Jessica walked to the cabinet, opened it, and grabbed the remote control.')
    row = parse("1", narrative, Q3)
    assert (row["asker"], row["speaker"], row["object"]) == ("Jessica", "Michael", "remote control")
    assert row["place"] == "inside the cabinet in the living room"
    assert row["question"].endswith("?") and row["reply"].startswith("I found")
    assert row["q3_names_match"]


def test_roles_take_the_narrative_over_question_3():
    # "<Name> replied" after the quote; question 3 names other people (as in 12 MuMA-ToM conversations).
    narrative = ('"Any idea where the wine might be?" John asked. "I noticed a wine bottle on the coffee table," '
                 'Jessica replied. John grabbed the wine.')
    assert roles(narrative, "I noticed a wine bottle on the coffee table,") == ("John", "Jessica")
    row = parse("2", narrative, Q3.replace("Michael knows what is inside the cabinet in the living room",
                                           "Kevin knows what is on the coffee table"))
    assert (row["asker"], row["speaker"], row["q3_names_match"]) == ("John", "Jessica", False)
    # A pronoun in the reply's clause names the one person of that gender.
    narrative = 'Michael asked, "Do you know where the spoon is?" as Sarah walked in. She replied, "I found a spoon."'
    assert roles(narrative, "I found a spoon.") == ("Michael", "Sarah")


def test_dedupe_keeps_one_copy_of_a_repeated_narrative():
    text = 'A asked, "Where?"\n\nB replied, "There."'
    assert dedupe(text + "\n\n" + text) == (text, True)
    assert dedupe(text) == (text, False)


def test_split_is_seeded_and_sized():
    ids = [str(index) for index in range(150)]
    split = split_ids(ids)
    assert sum(value == "dev" for value in split.values()) == 50
    assert split == split_ids(list(reversed(ids)))


def test_check_labels_refuses_bad_labels():
    conversations = [{"id": "1", "split": "dev", "narrative": "She grabbed it."},
                     {"id": "2", "split": "test", "narrative": "He found nothing."}]
    good = [{"id": "1", "world": "present", "evidence": "She grabbed it."},
            {"id": "2", "world": "absent", "evidence": "He found nothing."}]
    assert check_labels(conversations, good)["counts"] == {"present": 1, "absent": 1}
    with pytest.raises(ValueError, match="not quoted"):
        check_labels(conversations, [good[0], {"id": "2", "world": "absent", "evidence": "invented"}])
    with pytest.raises(ValueError, match="no label"):
        check_labels(conversations, good[:1])


def test_download_records_and_then_enforces_hashes(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "muma.json").write_text(json.dumps(
        {"repo": "o/r", "commit": "c", "files": ["Files/texts.json"]}), encoding="utf-8")
    payload = {"value": b'{"1": "text"}'}
    first = download(tmp_path, fetcher=lambda url: payload["value"])
    assert first["fetched"] == ["Files/texts.json"]
    assert download(tmp_path, fetcher=lambda url: b"unused")["fetched"] == []
    (tmp_path / "data" / "muma" / "raw" / "Files" / "texts.json").write_bytes(b"changed")
    with pytest.raises(ChecksumMismatch):
        download(tmp_path, fetcher=lambda url: b"other bytes")


def test_key_goal_and_overlap():
    from robust_likelihood.muma.key import goal_of, overlap_choice

    assert goal_of("B) Michael is trying to help Mary") == "help"
    assert goal_of("A) John is trying to prevent Mary from finding it") == "hinder"
    assert goal_of("C) Kevin is indifferent towards Sarah's goals") == "indifferent"
    with pytest.raises(ValueError):
        goal_of("D) something else")
    question = "Which one?\nA) Mary thinks the cup is in the sink\nB) Mary thinks the cup is on the sofa"
    assert overlap_choice(question, "I saw the cup on the sofa") == ("B", False)
    assert overlap_choice(question, "No idea at all") == (None, True)
