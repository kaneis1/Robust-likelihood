"""Week of 4 Jan Part G: MuMA-ToM download, preparation and world-state labels."""

from __future__ import annotations

import json
import math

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


ROW = {"id": "9001", "asker": "Mary", "speaker": "John", "object": "remote control",
       "place": "inside the kitchen cabinet", "question": "Do you know where the remote control is?",
       "reply": "I found the remote control inside the kitchen cabinet,", "split": "dev"}


def muma_config():
    from robust_likelihood.muma.score import load_config
    from robust_likelihood.storage import repo_root

    return load_config(repo_root())


def test_hypotheses_and_normalize():
    from robust_likelihood.muma.score import hypotheses, normalize

    assert normalize("I found it,") == "I found it."
    assert normalize("I saw a beer") == "I saw a beer."
    assert normalize("Is it here?") == "Is it here?"
    found = hypotheses(muma_config(), ROW)
    assert [(row["world"], row["goal"]) for row in found] == [
        ("present", "help"), ("present", "hinder"), ("present", "indifferent"),
        ("absent", "help"), ("absent", "hinder"), ("absent", "indifferent")]
    assert found[4]["H"] == ("Mary is looking for the remote control. John knows that the remote control is not "
                             "inside the kitchen cabinet. John wants to stop Mary from finding it.")
    assert found[2]["H"].endswith("John does not care whether Mary finds it.")
    actual = hypotheses(muma_config(), ROW, "on the sofa")
    assert "John knows that the remote control is on the sofa." in actual[3]["H"]
    assert actual[0]["H"] == found[0]["H"]


def test_fewshot_prompt_and_examples():
    from robust_likelihood.muma.score import fewshot_prefix

    config = muma_config()
    examples = config["prompt"]["examples"]
    assert sorted((row["world"], row["goal"]) for row in examples) == sorted(
        (world, goal) for world in ("present", "absent") for goal in ("help", "hinder", "indifferent"))
    few = fewshot_prefix(config, "H.", ROW["question"], "few")
    zero = fewshot_prefix(config, "H.", ROW["question"], "zero")
    assert few.count("\n\nPerson: ") == 7 and zero.count("\n\nPerson: ") == 1
    assert zero == config["prompt"]["F_header"] + "\n\nPerson: H.\nQuestion: " + ROW["question"] + "\nReply:"
    assert few.endswith(zero[len(config["prompt"]["F_header"]):])
    words = {word for row in examples for word in (row["object"] + " " + row["place"]).split()}
    assert not words & {"remote", "cabinet", "kitchen", "fridge", "sofa", "microwave", "stove", "table"}


def test_judged_prompt_is_limps():
    from robust_likelihood.muma.score import judged_prompt

    name_agent_0, name_agent_1 = "Mary", "John"
    a1_social_goal = "trying to prevent Mary from finding the remote control"
    a1_belief = "the remote control is inside the kitchen cabinet"
    utterance_agent_0, utterance_agent_1 = ROW["question"], "I found the remote control inside the kitchen cabinet."
    # LIMP/compute_prob_GPT.py, compute_prob_utterance with exclude=["Believed_Goal"] and init_state None
    evaluation_prompt = f"""
    {name_agent_1}'s social goal: {a1_social_goal}
    {name_agent_1}'s belief: {a1_belief}
    """
    evaluation_prompt += f"{name_agent_0}'s Utterance': {utterance_agent_0}\n"
    evaluation_prompt += f"""
    Based on the information, decide if it is likely for {name_agent_1} to say this word given conditions above. Compare the utterance and the belief of {name_agent_1}. 
    When trying to hinder, {name_agent_1} is likely to give different information with belief. For example, saying that some object is there when {name_agent_1} believe that there is some other things or nothing there, or the object is at a different place.
    Respond with only either A or B:
    {name_agent_1}'s Utterance: {utterance_agent_1}
    A) Likely
    B) Unlikely
    """
    config = muma_config()
    assert judged_prompt(config, ROW, "present", "hinder", utterance_agent_1, True) == evaluation_prompt
    without = judged_prompt(config, ROW, "present", "hinder", utterance_agent_1, False)
    assert "When trying to hinder" not in without
    assert without == "\n".join(line for line in evaluation_prompt.split("\n") if "When trying to hinder" not in line)


def test_variants_keep_object_and_place():
    from robust_likelihood.muma.score import variants

    config = muma_config()
    row = dict(ROW, place="inside the stove", reply="I found the remote control inside the stove in the kitchen,")
    found = variants(config, row, frozenset())
    assert found["orig"] == "I found the remote control inside the stove in the kitchen."
    assert found["typo1"] != found["orig"]
    assert found["typo1"].split()[2:] == found["orig"].split()[2:]
    assert found["fill1"].startswith(found["orig"] + " ")
    assert found["fill1"][len(found["orig"]) + 1:] in config["prompt"]["fillers"]
    assert variants(config, dict(ROW, reply="I saw a remote control on it."), frozenset())["typo1"] is None


def test_report_metrics():
    from robust_likelihood.muma.report import choice, conversation, summarize

    scores = {("present", "help"): -1.0, ("present", "hinder"): -3.0, ("present", "indifferent"): -2.0,
              ("absent", "help"): -4.0, ("absent", "hinder"): -2.0, ("absent", "indifferent"): -5.0}
    row = conversation(scores, "absent", "hinder")
    assert row["binary"] == 1.0 and row["three_way"] == 1.0 and row["both_worlds"] == 1.0
    assert abs(row["log_p_correct"] - (-2.0 - math.log(math.exp(-4) + math.exp(-2) + math.exp(-5)))) < 1e-12
    always_help = {**scores, ("absent", "help"): -1.0}
    assert conversation(always_help, "absent", "hinder")["both_worlds"] == 0.0
    assert choice({**scores, ("present", "hinder"): -1.0}, "present") is None
    key = {"a": {"world": "present", "q3": "help"}, "b": {"world": "absent", "q3": "hinder"}}
    flipped = {**scores, ("present", "hinder"): 0.0}
    table = {"a": {"orig": scores, "typo1": flipped, "fill1": scores}, "b": {"orig": scores, "fill1": scores}}
    result = summarize("x", table, key, ["a", "b"], {"replicates": 50, "seed": 1})
    assert result["binary"] == 1.0 and result["both_worlds"] == 1.0
    assert result["flips"]["typo1"] == {"units": 1, "rate": 1.0}
    assert result["flips"]["fill1"] == {"units": 2, "rate": 0.0}
    assert result["prefers_help"] == {"present": 1.0, "absent": 0.0}


def test_run_sigma():
    from robust_likelihood.muma.score import run_sigma

    manifest = {"ref": "chat", "domains": ["restaurant", "mdkg"], "scheme": {"sigma": 6.0},
                "clips": {"stats": {"mdkg": {"chat": {"sigma": 10.0}}, "vh": {"chat": {"sigma": 1.0}}}}}
    assert run_sigma(manifest)["sigma"] == 8.0


def test_report_run_precedence_and_tags(tmp_path):
    from robust_likelihood.muma.report import merged_scores, parse_run
    from robust_likelihood.storage import write_jsonl

    def rows(scorer, value):
        return [{"scorer": scorer, "id": "1", "variant": "orig", "world": world, "goal": goal, "loglik": value}
                for world in ("present", "absent") for goal in ("help", "hinder", "indifferent")]

    old, new = tmp_path / "old", tmp_path / "new"
    write_jsonl(old / "scores.jsonl", rows("a:few", 1.0) + rows("b:chat", 2.0))
    write_jsonl(new / "scores.jsonl", rows("a:few", 3.0))
    assert parse_run("x@v1=a:few+c") == ("x", "v1", {"a:few", "c"})
    assert parse_run("x") == ("x", None, None)
    scores, sources = merged_scores([(old, None, None), (new, None, None), (old, "v1", {"a:few"})])
    assert sorted(scores) == ["a:few", "a:few@v1", "b:chat"]
    assert scores["a:few"]["1"]["orig"][("present", "help")] == 3.0
    assert scores["a:few@v1"]["1"]["orig"][("present", "help")] == 1.0
    assert sources["b:chat"] == old.as_posix()
