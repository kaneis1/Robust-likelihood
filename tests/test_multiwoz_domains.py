"""Week of 4 Jan, Part A: the domain registry, the built domains, domain-score and domain-report."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from robust_likelihood.multiwoz import domains
from robust_likelihood.multiwoz.dec_negation import unit_gaps
from robust_likelihood.multiwoz.domain_build import APPENDIX_A, check_texts, domain_dir
from robust_likelihood.multiwoz.domain_report import Boot, difference, size_kept, top1_credit
from robust_likelihood.multiwoz.domain_score import (
    cosmetic,
    domain_prompts,
    first_kept,
    item_groups,
    load_domain,
    neg_groups,
    para_rows,
)
from robust_likelihood.multiwoz.hypotheses import base as restaurant_base
from robust_likelihood.multiwoz.sim import SimFormat, fewshot_prefix, load_sim_config
from robust_likelihood.storage import read_json, read_jsonl, repo_root

DERIVED = repo_root() / "data" / "multiwoz" / "derived"
NEW = ("hotel", "train", "taxi")


# ---------------------------------------------------------------- registry


def test_header_changes_only_the_assistant():
    prompts = load_sim_config(repo_root())["prompts"]
    assert domains.header("restaurant") == prompts["F_header"]
    assert domains.header("taxi") == prompts["F_header"].replace("a restaurant booking assistant",
                                                                 "a taxi booking assistant")
    assert domain_prompts(prompts, "restaurant") == prompts
    assert domain_prompts(prompts, "hotel")["F_header"] == domains.header("hotel")


def test_frozen_texts():
    assert domains.base("hotel", {"area": "east", "stars": "1"}) == \
        "The user wants to find a place to stay in the east of town with a rating of 1 star."
    assert domains.base("hotel", {"pricerange": "expensive", "parking": "yes", "internet": "yes", "stars": "4"}) == \
        "The user wants to find an expensive place to stay with a rating of 4 stars, free parking, and free wifi."
    assert domains.base("hotel", {"area": "north", "parking": "no", "internet": "no"}) == \
        "The user wants to find a place to stay in the north of town. The user does not need free parking or free wifi."
    assert domains.base("hotel", {"parking": "yes", "internet": "no"}) == \
        "The user wants to find a place to stay with free parking. The user does not need free wifi."
    assert domains.base("train", {"departure": "cambridge", "destination": "ely", "day": "monday", "leaveAt": "09:15"}) == \
        "The user wants to find a train from cambridge to ely on Monday, leaving after 09:15."
    assert domains.base("taxi", {"destination": "the gandhi", "arriveBy": "18:00"}) == \
        "The user wants to book a taxi to the gandhi, arriving by 18:00."
    goal = {"food": "thai", "area": "east"}
    assert domains.base("restaurant", goal) == restaurant_base(goal) == restaurant_base(goal, "restaurant")
    assert restaurant_base({"area": "east"}, "taxi") == domains.base("taxi", {"area": "east"})


def test_values_and_change_rules():
    assert domains.normalize_value("parking", "free") == "yes"
    assert domains.normalize_value("leaveAt", "9:30") == "09:30"
    assert not domains.valid_time("24:15")
    pool = ["08:00", "09:00", "10:00", "11:00", "12:00"]
    assert domains.change_options("taxi", "leaveAt", {"leaveAt": "10:00"}, pool) == ["08:00", "12:00"]
    places = ["cambridge", "ely", "norwich"]
    goal = {"departure": "cambridge", "destination": "ely"}
    assert domains.change_options("taxi", "departure", goal, places) == ["norwich"]
    assert domains.change_options("train", "destination", goal, places) == ["norwich"]
    assert not domains.changeable("train", "departure", goal) and domains.changeable("train", "destination", goal)


def test_tie2_never_repeats_tie_on_a_yes_no_slot():
    pools = {"area": list(domains.AREAS), "pricerange": list(domains.PRICES), "stars": ["2", "3", "4"],
             "parking": ["no", "yes"], "internet": ["no", "yes"]}
    for number in range(40):
        item = {"item_id": f"SNG{number:04d}", "goal": {"parking": "yes", "internet": "yes"},
                "slot_status": {"parking": "omitted", "internet": "omitted"}}
        texts = [row["text"] for row in domains.item_hypotheses("hotel", item, pools)]
        assert len(texts) == len(set(texts))


def test_extractor_reads_slots_and_ignores_typos():
    extractor = domains.DomainExtractor("taxi", {"departure": ["the gandhi"], "destination": ["the gandhi"],
                                                 "leaveAt": [], "arriveBy": []})
    turn = "I need a taxi from the gandhi, leaving after 5:30 pm."
    assert extractor.extract(turn) == extractor.extract(turn.replace("need", "nede"))
    assert extractor.extract(turn) != extractor.extract(turn.replace("5:30", "6:30"))
    assert extractor.extract(turn)[1] == (17 * 60 + 30,)


# ---------------------------------------------------------------- the built domains


@pytest.mark.parametrize("name", NEW)
def test_built_domain_counts(name):
    build = read_json(domain_dir(DERIVED, name) / "build.json")
    assert build["clean"] == APPENDIX_A["clean_items"][name]
    assert build["mismatched_named_slot"] == APPENDIX_A["mismatched_named_slot"][name]
    assert build["names_one_omits_another"] == APPENDIX_A["names_one_omits_another"][name]
    assert build["texts"]["items_with_a_repeated_text"] == []
    if name == "hotel":
        assert build["probe_rows"] == 1599 and build["by_n_constrained"] == APPENDIX_A["hotel_by_n_constrained"]
    else:
        assert build["probe_items"] == 235


@pytest.mark.parametrize("name", NEW)
def test_fewshot_examples(name):
    fewshot = read_json(domain_dir(DERIVED, name) / "fewshot.json")
    examples = fewshot["examples"]
    assert len(examples) == 8 and sum("omitted" in example["status"].values() for example in examples) >= 2
    probe_items = {item["item_id"] for item in read_jsonl(domain_dir(DERIVED, name) / "items.jsonl")}
    if name == "taxi":
        assert not probe_items & {example["dialogue_id"] for example in examples}
    if name == "train":
        assert {example["n_constrained"] for example in examples} == {4}


@pytest.mark.parametrize("name", NEW + ("restaurant",))
def test_probe_texts_distinct_and_keys(name):
    probe = read_jsonl(domain_dir(DERIVED, name) / "probe.jsonl")
    assert check_texts(probe)["items_with_a_repeated_text"] == []
    assert {row["hyp_key"].split(":")[0].split("|")[0] for row in probe} <= {"G", "minus", "broad", "ctrl"}


def test_negation_units_follow_a6():
    hotel = read_jsonl(domain_dir(DERIVED, "hotel") / "neg_units.jsonl")
    needs = [unit for unit in hotel if unit["slot"] in ("parking", "internet")]
    assert needs and all(unit["contrast"] == "B" and unit["value"] == "yes" and len(unit["hypotheses"]) == 2
                         for unit in needs)
    assert all(unit["variants"]["neg1"].endswith(("I don't need parking.", "I don't need wifi.")) for unit in needs)
    for name in ("train", "taxi"):
        for unit in read_jsonl(domain_dir(DERIVED, name) / "neg_units.jsonl"):
            assert len(unit["hypotheses"]) <= 8 and unit["value"] != unit["gold"]
            if unit["slot"] in domains.PLACE_SLOTS:
                other = "destination" if unit["slot"] == "departure" else "departure"
                ends = {hypothesis["values"].get(other) for hypothesis in unit["hypotheses"]} - {None}
                assert unit["value"] not in ends
                if name == "train" and "cambridge" in ends:
                    assert unit["value"] != "cambridge"


def test_hotel_reference():
    reference = read_json(domain_dir(DERIVED, "hotel") / "reference.json")
    for block in reference["slots"].values():
        assert 0 < block["b"] < block["a"] < 1 and block["named"] > 0 > block["omitted"]


def test_unit_gaps_with_contrast_b():
    unit = {"unit_id": "u", "item_id": "i", "slot": "parking", "contrast": "B",
            "hypotheses": [{"key": "B"}, {"key": "X"}]}
    scores = {("clean", "X"): -10.0, ("clean", "B"): -9.0, ("affirm", "X"): -8.0, ("affirm", "B"): -9.5,
              ("neg1", "X"): -12.0, ("neg1", "B"): -9.0, ("neg2", "X"): -9.0, ("neg2", "B"): -9.5}
    row = unit_gaps([unit], lambda unit_id, variant, key: scores[(variant, key)])[0]
    assert row["gap"]["clean"] == -1.0 and row["delta"]["affirm"] == 2.5 and row["delta"]["neg1"] == -2.0
    assert row["last"] == {"neg1": True, "neg2": False}


# ---------------------------------------------------------------- domain-score


def test_groups_cobatch_every_hypothesis_with_every_variant():
    data = load_domain(DERIVED, "restaurant", first_items=3)
    groups = item_groups(data)
    assert len(groups) == 3
    for group in groups:
        assert list(group["variants"])[0] == "orig" and set(group["variants"]) <= {"orig", "typo1", "fill1", "para1"}
        assert len(group["rows"]) == sum(row["item_id"] == group["item_id"] for row in data["probe"])
    for group in neg_groups(data):
        assert len(group["rows"]) == 4 * len(next(unit for unit in data["neg"] if unit["unit_id"] == group["unit_id"])
                                             ["hypotheses"])


def test_restaurant_prefix_is_sim_scores():
    config = load_sim_config(repo_root())
    examples = read_json(DERIVED / "fewshot_examples.json")["examples"]
    sim_format = SimFormat(None, config["models"]["qwen3_base"], "F", domain_prompts(config["prompts"], "restaurant"),
                           read_json(domain_dir(DERIVED, "restaurant") / "fewshot.json")["examples"])
    assert sim_format.prefix_text("H.") == fewshot_prefix(config["prompts"], examples, "H.")


def test_para_rows_and_first_kept():
    rows = para_rows([{"item_id": "B", "utterance": "b"}, {"item_id": "A", "utterance": "a"}], draws=2)
    assert rows == [("A", 0, "a"), ("A", 1, "a"), ("B", 0, "b"), ("B", 1, "b")]
    drawn = [{"text": "A", "sample": 1, "x": "a", "para": "a2", "kept": True},
             {"text": "A", "sample": 0, "x": "a", "para": "a1", "kept": False},
             {"text": "B", "sample": 0, "x": "b", "para": "", "kept": False}]
    assert first_kept(drawn, "qwen25_inst") == [{"unit_id": "A|para1", "item_id": "A", "kind": "para1", "original": "a",
                                                 "rewrite": "a2", "draw": 1, "source": "qwen25_inst", "valid": True}]
    assert cosmetic("I need a taxi.", "i need a taxi") and not cosmetic("I need a taxi.", "I need a cab.")


SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]


class TinyTokenizer:
    eos_token, eos_token_id, pad_token_id, unk_token_id = "<|endoftext|>", 2, None, None

    def __call__(self, text, add_special_tokens=False):
        ids = []
        for part in re.split("(" + "|".join(re.escape(token) for token in SPECIALS) + ")", text):
            ids.extend([SPECIALS.index(part)] if part in SPECIALS else [3 + ord(char) % 45 for char in part])
        return {"input_ids": ids}


def test_domain_score_and_report_end_to_end(tmp_path: Path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from robust_likelihood.multiwoz.domain_report import run_domain_report
    from robust_likelihood.multiwoz.domain_score import run_domain_score

    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=48, n_positions=2048, n_embd=16, n_layer=1, n_head=2)).eval()
    found = run_domain_score(repo_root(), model_keys=["qwen3_base", "qwen3_06_base"], domains=["hotel", "taxi"],
                             first_items=3, results_root=tmp_path, tokenizer=TinyTokenizer(), model=model, device="cpu")
    runs = [Path(block["run_dir"]) for block in found.values()]
    assert len(set(runs)) == 2
    for run in runs:
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["finished_at"] and manifest["smoke"]
        assert all(block["boundary_failures"] == 0 for block in manifest["checks"].values())
        scores = read_jsonl(run / "scores.jsonl")
        assert len(scores) == sum(manifest["counts"][name]["item_sequences"] for name in ("hotel", "taxi"))
        batches = Counter((row["domain"], row["item_id"]) for row in scores)
        assert all(row["batch"] == batches[(row["domain"], row["item_id"])] for row in scores)
        assert len(read_jsonl(run / "negscore.jsonl")) == sum(manifest["counts"][name]["neg_sequences"]
                                                              for name in ("hotel", "taxi"))
    report = run_domain_report(repo_root(), runs=runs, out=tmp_path / "out")
    metrics = json.loads((tmp_path / "out" / "metrics_a5.json").read_text(encoding="utf-8"))
    assert set(metrics["domains"]) == {"hotel", "taxi"} and [row[0] for row in report["predictions"]] == ["P-A1", "P-A2", "P-A3"]
    hotel = metrics["domains"]["hotel"]["all"]
    assert hotel["items"] == 3 and "size_kept" in hotel["models"]["qwen3_base"]
    assert hotel["difference"]["top1"]["value"] == pytest.approx(0.0)  # one model under two names
    assert (tmp_path / "out" / "part_a_table.md").read_text(encoding="utf-8").startswith("# Part A5")


# ---------------------------------------------------------------- domain-report


def test_top1_credit_and_boot_difference():
    assert top1_credit([1.0, 1.0, 0.0]) == 0.5 and top1_credit([0.0, 1.0]) == 0.0
    boot = Boot(["a", "b", "c"], replicates=50, seed=1)
    first = boot.mean(["a", "b", "c"], [1.0, 2.0, 3.0])
    second = boot.mean(["a", "b", "c"], [0.0, 1.0, 2.0])
    found = difference(first, second)
    assert found["value"] == 1.0 and found["ci95"] == pytest.approx([1.0, 1.0])
    median = boot.median(["a", "b", "c"], [3.0, 1.0, 2.0])
    assert median["value"] == 2.0 and len(median["reps"]) == 50


def test_size_kept_is_restaurants_slots_mean():
    reference = {"slots": {"area": {"named": 4.0, "omitted": -1.0}, "stars": {"named": 2.0, "omitted": -0.5}}}
    pairs = [{"slot": "area", "direction": "named", "L_J": 2.0}, {"slot": "stars", "direction": "named", "L_J": 4.0},
             {"slot": "area", "direction": "omitted", "L_J": -0.25}]
    found = size_kept(pairs, reference, ("area", "stars"))
    assert found["named"]["kept"] == pytest.approx(1.0)
    assert found["omitted"]["kept"] == pytest.approx(0.25)


def test_domain_para_smoke_on_a_tiny_model(tmp_path: Path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from test_multiwoz_sim_score import TinyTokenizer as ChatTokenizer

    from robust_likelihood.multiwoz.domain_score import PARA_DRAWS, run_domain_para

    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=48, n_positions=1024, n_embd=16, n_layer=1, n_head=2)).eval()
    found = run_domain_para(repo_root(), model_key="qwen25_inst", domains=["restaurant", "train"], results_root=tmp_path,
                            batch_size=4, first_items=2, model=model, tokenizer=ChatTokenizer(), device="cpu")
    assert isinstance(found["restaurant"], str)
    run = Path(found["train"]["run_dir"])
    rows = read_jsonl(run / "paraphrases.jsonl")
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert run.name.endswith("-dompara-train-smoke") and len(rows) == 2 * PARA_DRAWS
    assert manifest["seed"] == domains.SEED and manifest["domain"] == "train"
    assert [row["batch"] for row in rows] == [0] * 4 + [1] * 4
    assert found["train"]["para1"] == len({row["text"] for row in rows if row["kept"]})
