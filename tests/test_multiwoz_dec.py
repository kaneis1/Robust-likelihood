"""Week of 15 Dec (docs/week_dec15_plan.md): bin widths, outlier tags, references, negation units, augmentation."""

from __future__ import annotations

import math
import random

import pytest


def test_bin_widths_follow_the_frozen_rule_and_w1_is_six_bins():
    from robust_likelihood.multiwoz.dec_binning import centres_for, edges_for, scheme
    from robust_likelihood.multiwoz.typv0 import centres

    assert edges_for(1.0) == [-2.0, -1.0, 0.0, 1.0, 2.0]
    assert scheme(1.0)["centres"] == centres((-2.0, -1.0, 0.0, 1.0, 2.0)) == [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    assert edges_for(3.0) == [0.0] and centres_for([0.0], 3.0) == [-1.5, 1.5]
    assert edges_for(2.0) == [-2.0, 0.0, 2.0] and centres_for(edges_for(2.0), 2.0) == [-3.0, -1.0, 1.0, 3.0]
    assert len(edges_for(0.1)) == 41 and len(edges_for(0.25)) == 17
    shifted = scheme(0.5, 0.2)
    assert shifted["edges"][0] == pytest.approx(-1.8) and shifted["centres"][0] == pytest.approx(-2.05)


def test_tv_flip_is_the_zero_one_flip_without_ties_and_splits_tie_mass():
    from robust_likelihood.multiwoz.dec_binning import category, top_set, tv_flip

    assert tv_flip(frozenset({0}), frozenset({1})) == 1.0
    assert tv_flip(frozenset({0}), frozenset({0})) == 0.0
    assert tv_flip(frozenset({0}), frozenset({0, 1})) == pytest.approx(0.5)
    assert tv_flip(frozenset({0, 1}), frozenset({2, 3})) == pytest.approx(1.0)
    assert top_set([1.0, 3.0, 3.0]) == frozenset({1, 2})
    assert category(frozenset({0}), frozenset({1})) == "edge"
    assert category(frozenset({0}), frozenset({0, 1})) == "tie"
    assert category(frozenset({0, 1}), frozenset({2})) == "both"


def test_edge_probability_is_the_random_offset_expectation():
    from robust_likelihood.multiwoz.dec_binning import edge_probability, edges_for

    edges = edges_for(1.0)
    assert edge_probability(0.1, 0.4, 1.0, edges) == pytest.approx(0.3)
    assert edge_probability(0.0, 1.5, 1.0, edges) == pytest.approx(1.0)
    assert edge_probability(5.0, 5.5, 1.0, edges) == 0.0  # beyond every edge, whatever the offset
    rng = random.Random(0)
    low, high, width = -0.3, 0.45, 0.5
    shifted = edges_for(width)
    hits = 0
    for _ in range(20000):
        offset = rng.uniform(0, width)
        hits += any(low < edge + offset <= high for edge in shifted)
    assert edge_probability(low, high, width, shifted) == pytest.approx(hits / 20000, abs=0.02)


def test_outlier_tags_read_negations_typos_and_other_domains():
    from robust_likelihood.clips.perturb import NEGATIONS
    from robust_likelihood.multiwoz.dec_outliers import OTHER_DOMAIN, hyp_class, natural_typo, negates

    assert negates("I don't care about the price.", NEGATIONS) and not negates("Indian food please", NEGATIONS)
    lexicon = frozenset({"i", "want", "a", "cheap", "restaurant", "restuarant", "food"})
    assert natural_typo("I want a cheap restuarant", lexicon)  # in the lexicon, but a known misspelling
    assert natural_typo("I want a chaep restaurant", lexicon) and not natural_typo("I want a cheap restaurant", lexicon)
    assert OTHER_DOMAIN.search("I also need a taxi") and not OTHER_DOMAIN.search("I need a restaurant")
    assert [hyp_class(key) for key in ("G|expl", "minus:food|impl", "broad|impl", "ctrl:contra", "ctrl:tie2")] == [
        "G", "minus", "broad", "contra", "tie"]


def test_negation_units_follow_the_frozen_rules():
    from robust_likelihood.multiwoz.dec_negation import UNITS_FILE, build_units, extend, scoring_rows
    from robust_likelihood.storage import read_jsonl
    from test_multiwoz_sim_score import DERIVED

    assert extend("I want food", "Not in the north, though.") == "I want food. Not in the north, though."
    assert extend("Any ideas? ", "Nothing cheap, please.") == "Any ideas? Nothing cheap, please."
    units = read_jsonl(DERIVED / UNITS_FILE)
    assert len(units) == 272 and len(scoring_rows(units)) == 6584
    assert {slot: sum(unit["slot"] == slot for unit in units) for slot in ("area", "food", "pricerange")} == {
        "area": 97, "food": 91, "pricerange": 84}
    pools = {"food": ["a", "b", "c", "d", "e", "f", "g", "h", "i"], "area": ["centre", "east", "north", "south", "west"],
             "pricerange": ["cheap", "expensive", "moderate"]}
    item = {"item_id": "X1", "utterance": "Find me something in the east", "goal": {"area": "east", "food": "c"},
            "slot_status": {"area": "named", "food": "omitted", "pricerange": "omitted"}, "turn0_values": {}}
    built = build_units([item], pools)
    food = next(unit for unit in built if unit["slot"] == "food")
    keys = [hypothesis["key"] for hypothesis in food["hypotheses"]]
    assert food["value"] != "c" and keys[:2] == ["B", "X"] and len(keys) == 8 and "Y:c" in keys
    assert food["variants"]["neg1"] == f"Find me something in the east. I don't want {food['value']} food."
    price = next(unit for unit in built if unit["slot"] == "pricerange")
    assert len(price["hypotheses"]) == 4 and price["gold"] is None
    assert built == build_units([item], pools)  # seeded


def test_refscore_and_negscore_on_a_tiny_model(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    import json
    from pathlib import Path

    from robust_likelihood.multiwoz import sim_score as module
    from robust_likelihood.multiwoz.dec_negation import UNITS_FILE
    from robust_likelihood.multiwoz.wk_units import load_units
    from robust_likelihood.storage import read_jsonl, repo_root, write_jsonl
    from test_multiwoz_sim_score import DERIVED, TinyTokenizer

    config = module.load_sim_config(repo_root())
    config["week_dec15"]["refscore_models"] = ["osim_mid"]
    monkeypatch.setattr(module, "load_sim_config", lambda root: config)
    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=48, n_positions=1024, n_embd=16, n_layer=1, n_head=2)).eval()
    item = "SNG01165"
    probe = [row for row in read_jsonl(DERIVED / "probe.jsonl") if row["set"] == "clean" and row["item_id"] == item]
    texts = sorted({row["text"] for row in probe})
    phase2 = tmp_path / "phase2"
    write_jsonl(phase2 / "lm_samples.jsonl", [{"text": text, "sample": index, "S": None if index == 2 else 3.0,
                                               "reply": f"cheap {index}"} for text in texts for index in range(3)])
    summary = module.sim_score(repo_root(), "osim_mid", "S", parts=["refscore", "negscore"], items={item},
                               results_root=tmp_path, tokenizer=TinyTokenizer(), model=model, device="cpu",
                               samples_dir=phase2)
    run = Path(summary["run_dir"])
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert run.name.split("-", 1)[1].startswith("simdec-osim_mid-S") and manifest["kind"] == "sim-dec"
    rows = read_jsonl(run / "refscore.jsonl")
    samples =[row for row in rows if row["source"] == "sample"]
    human = {row["ref"]: row["S"] for row in rows if row["source"] == "human"}
    groups = [row for row in rows if row["source"] in ("uperturb", "urewrite")]
    assert len(samples) == 2 * 2 * len(texts) and set(human) == {"chat", "help"}
    units = load_units(DERIVED, {item})
    assert len([row for row in groups if row["source"] == "uperturb"]) == 2 * len(units)
    assert {row["kind"] for row in groups if row["source"] == "urewrite"} <= {"para1", "para2"}
    for row in groups:  # fp32 on CPU: the co-batched original matches the human part closely
        assert row["batch"] == 4 and row["S_orig"] == pytest.approx(human[row["ref"]], abs=1e-3)
    assert manifest["planned"]["refscore"] == len(samples) + len(human) + 2 * len(groups)
    neg = read_jsonl(run / "negscore.jsonl")
    mine = [unit for unit in read_jsonl(DERIVED / UNITS_FILE) if unit["item_id"] == item]
    assert len(neg) == manifest["planned"]["negscore"] == sum(4 * (len(unit["hypotheses"]) + 3) for unit in mine)
    assert {row["hyp"] for row in neg} >= {"B", "X", "ref:broad", "ref:chat", "ref:help"}
    with pytest.raises(ValueError):
        module.sim_score(repo_root(), "osim_mid", "S", parts=["refscore"])  # no samples_dir


def test_enrichment_ratio_compares_the_top_share_with_the_overall_share():
    from robust_likelihood.multiwoz.claim1 import ItemBoot
    from robust_likelihood.multiwoz.dec_outliers import enrichment, jaccard

    pairs = [(f"i{n}", "G|impl") for n in range(10)]
    tags = {pair: ({"x"} if n < 2 else set()) for n, pair in enumerate(pairs)}
    found = enrichment(pairs, set(pairs[:2]), tags, ItemBoot([item for item, _ in pairs], 50, 1))
    assert found["x"]["share_top"] == 1.0 and found["x"]["share_all"] == 0.2 and found["x"]["ratio"] == 5.0
    assert jaccard({1, 2, 3}, {2, 3, 4}) == 0.5 and math.isclose(jaccard(set(), set()), 0.0)
