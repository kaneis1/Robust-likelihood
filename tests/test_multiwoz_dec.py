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


def test_training_typos_and_fillers_are_seeded_and_follow_the_frozen_bank():
    from robust_likelihood.multiwoz.dec_augment import fill_variant, typo_variant, variants
    from robust_likelihood.multiwoz.perturb import words

    x = "I want a cheap place to eat in the north, any food is fine."
    one = typo_variant(x, "h", 3, "typo1", 1, frozenset())
    assert one == typo_variant(x, "h", 3, "typo1", 1, frozenset()) and one != typo_variant(x, "h", 4, "typo1", 1, frozenset())
    two, edits = typo_variant(x, "h", 3, "typo2", 2, frozenset())
    assert len(edits) == 2 and len({edit["start"] for edit in edits}) == 2
    assert all(len(edit["word"]) >= 3 and edit["typo"][0] == edit["word"][0] and edit["typo"][-1] == edit["word"][-1]
               for edit in edits)
    changed = [old for (_, _, old), (_, _, new) in zip(words(x), words(two)) if old != new]
    assert len(changed) == 2
    assert typo_variant("Hi to me", "h", 0, "typo2", 2, frozenset()) is None  # one word of 3+ letters
    fillers = {"openers": ["O1."], "leadins": ["L1."], "thanks": ["T1."], "closings": ["C1."]}
    assert fill_variant(" hello there ", "h", 0, "fill2", fillers) == "O1. hello there T1."
    seen = {fill_variant("hello", "h", sample, "fill1", fillers) for sample in range(60)}
    assert seen == {"O1. hello", "L1. hello", "hello T1.", "hello C1."}
    config = {"typo_doses": {"typo1": 1, "typo2": 2}, "fillers": fillers}
    assert set(variants(x, "h", 3, config, frozenset(), paraphrase="p")) == {"typo1", "typo2", "fill1", "fill2", "para"}


def test_paraphrase_check_and_augmentation_draws():
    from robust_likelihood.multiwoz.dec_augment import check_paraphrase, sample_key
    from robust_likelihood.multiwoz.dec_student import augmented_validation, make_augment
    from robust_likelihood.multiwoz.semantic import Extractor, load_vocab
    from test_multiwoz_sim_score import DERIVED

    extractor = Extractor(load_vocab(DERIVED))
    x = "I want cheap italian food in the north."
    assert check_paraphrase(x, "  ", extractor) == "empty" and check_paraphrase(x, x + " ", extractor) == "same"
    assert check_paraphrase(x, "I'd like expensive italian food in the north.", extractor) == "slots"
    assert check_paraphrase(x, "Looking for inexpensive Italian food up north, please.", extractor) in (None, "slots")
    assert check_paraphrase(x, "Cheap italian food in the north, please.", extractor) is None
    variants = {sample_key("t", 0): ["v1", "v2"]}
    row = {"text_from": "t", "sample": 0, "h": "h", "ids": [0]}
    augment = make_augment(variants, lambda h, x: [1 if x == "v1" else 2], 0.5)
    rng = random.Random(0)
    drawn = [augment(row, rng)[0] for _ in range(4000)]
    assert abs(drawn.count(0) / 4000 - 0.5) < 0.03 and abs(drawn.count(1) - drawn.count(2)) < 200
    lonely = dict(row, text_from="u")
    assert all(augment(lonely, rng) == [0] for _ in range(20))
    val = augmented_validation([row, lonely], variants, lambda h, x: [9], 1)
    assert len(val) == 1 and val[0]["ids"] == [9] and row["ids"] == [0]


def test_aug_para_smoke_on_a_tiny_model(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    import json
    from pathlib import Path

    from robust_likelihood.multiwoz.dec_augment import run_aug_para
    from robust_likelihood.storage import read_jsonl, repo_root, write_jsonl
    from test_multiwoz_sim_score import DERIVED, TinyTokenizer

    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=48, n_positions=1024, n_embd=16, n_layer=1, n_head=2)).eval()
    texts = sorted({row["text"] for row in read_jsonl(DERIVED / "probe.jsonl") if row["set"] == "clean"})[:2]
    phase2 = tmp_path / "phase2"
    write_jsonl(phase2 / "lm_samples.jsonl", [{"text": text, "sample": index, "S": None if index == 3 else 1.0,
                                               "reply": "" if index == 2 else f"cheap food {index}"}
                                              for text in texts for index in range(5)])
    summary = run_aug_para(repo_root(), model_key="qwen25_inst", phase2=phase2, results_root=tmp_path, batch_size=3,
                           limit=6, model=model, tokenizer=TinyTokenizer(), device="cpu")
    run = Path(summary["run_dir"])
    rows = read_jsonl(run / "paraphrases.jsonl")
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert run.name.endswith("-augpara-qwen25_inst-smoke") and len(rows) == manifest["samples"] == 6
    assert [row["batch"] for row in rows] == [0, 0, 0, 1, 1, 1] and manifest["sampling_is_tempered"]
    assert all(row["sample"] not in (2, 3) for row in rows)  # empty and unscored samples are not training samples
    assert all(row["kept"] == (row["rejected"] is None) for row in rows)
    with pytest.raises(ValueError):
        run_aug_para(repo_root(), model_key="osim_mid", phase2=phase2, model=model, tokenizer=TinyTokenizer())


def test_augmented_training_keeps_the_shuffle_and_reports_the_augmented_loss():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from robust_likelihood.multiwoz.wk_student import RUNS, SETTINGS, build_student, encode, train_student
    from test_multiwoz_sim_score import TinyTokenizer

    tokenizer = TinyTokenizer()
    settings = dict(SETTINGS, batch_size=8, epochs=1, eval_every=5, lr_lora=1e-2, lr_head=5e-2)
    rows = [{"h": "cheap" if n % 2 else "dear", "x": "aaaa" if n % 2 else "zzzz", "T_clip": float(n % 2), "bin": n % 2,
             "text_from": "t", "sample": n} for n in range(40)]
    for row in rows:
        row["ids"] = encode(tokenizer, row["h"], row["x"], 64)
    seen = []

    def augment(row, rng):
        seen.append(row["sample"])
        return row["ids"] if rng.random() < 0.5 else encode(tokenizer, row["h"], row["x"] + " please", 64)

    def run(hook):
        torch.manual_seed(0)
        config = transformers.Qwen3Config(vocab_size=48, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                          num_attention_heads=2, num_key_value_heads=1, head_dim=8)
        student, _ = build_student(transformers.Qwen3Model(config).eval(), 16, "linear", 1, settings)
        return train_student(student, rows[:32], rows[32:], RUNS["R-lin"], settings, 0, torch.device("cpu"),
                             log=lambda _: None, augment=hook, val_aug=rows[32:36] if hook else None)

    plain, augmented = run(None), run(augment)
    order = list(range(32))
    random.Random(settings["seed"]).shuffle(order)
    assert seen == order and plain["steps"] == augmented["steps"] == 4
    assert "val_loss_aug" in augmented["curve"][-1] and "val_loss_aug" not in plain["curve"][-1]


def test_grid_means_spreads_and_the_noise_floor():
    from robust_likelihood.multiwoz.dec_grid import cells, compare, predictions

    def block(ref, aug, seed, typo1, rho, neg):
        scores = {"all": {"size_kept": {"named": 1.1}, "contra_log_bf": 6.0, "mean_log_p_goal": {"mean": -1.3}},
                  "robustness": {"kinds": {"para1": {"argmax_flip": {"mean": 0.02}}},
                                 "posterior_hrewrite": {"argmax_flip_rate": {"mean": 0.07}}},
                  "part_a": {kind: {"argmax_flip": {"mean": typo1 if kind == "typo1" else 0.03}}
                             for kind in ("typo1", "typo2", "fill2")}}
        return {"setup": {"ref": ref, "augmentation": {"aug": aug}, "seed": seed}, "agreement": {"all": {"spearman": rho}},
                "forms": {"cont": scores}, "negation": {"cont": {"negation_respected": {"mean": neg}}}}

    students = {}
    for ref in ("none", "broad", "chat"):
        for aug in ("off", "on"):
            for seed, shift in ((20261124, 0.0), (20261216, 0.004)):
                typo1 = {"none": 0.09, "broad": 0.05, "chat": 0.05}[ref] - (0.02 if aug == "on" else 0.0) + shift
                key = "R-mlp" if (ref, aug, seed) == ("broad", "off", 20261124) else f"R-mlp {ref}-aug{aug}-{seed}"
                students[key] = block(ref, aug, seed, typo1, 0.94 + shift, 0.6)
    grid = cells({"students": students})
    assert sorted(grid) == ["broad|off", "broad|on", "chat|off", "chat|on", "none|off", "none|on"]
    assert grid["broad|off"]["runs"] == {"20261124": "R-mlp", "20261216": "R-mlp broad-augoff-20261216"}
    assert grid["none|off"]["mean"]["flip:typo1"] == pytest.approx(0.092)
    assert grid["none|off"]["spread"]["flip:typo1"] == pytest.approx(0.004)
    found = compare(grid, "none|off", "broad|off", "flip:typo1")
    assert found["difference"] == pytest.approx(0.04) and found["floor"] == pytest.approx(0.005) and found["counts"]
    small = compare(grid, "chat|off", "broad|off", "spearman")
    assert small["difference"] == pytest.approx(0.0) and small["floor"] == pytest.approx(0.02) and not small["counts"]
    verdicts = {row["id"]: row["pass"] for row in predictions(grid)}
    assert verdicts == {"P-C1": False, "P-C2": True, "P-C3": True, "P-C4": True, "P-C5": True}


def test_part_d_config_follows_section_5_3():
    from robust_likelihood.multiwoz.dec_grid import part_d_config

    def cell(flips, size=1.1, contra=6.0, rho=0.94):
        values = {seed: {"flip:para1": flip, "flip:typo1": flip, "flip:fill2": flip, "size_kept_named": size,
                         "contra_log_bf": contra, "spearman": rho} for seed, flip in zip(("1", "2"), flips)}
        mean = {metric: sum(found[metric] for found in values.values()) / 2 for metric in values["1"]}
        return {"values": values, "mean": mean, "spread": {}}

    grid = {"none|off": cell((0.060, 0.062)), "none|on": cell((0.040, 0.042)), "chat|off": cell((0.050, 0.050)),
            "chat|on": cell((0.030, 0.031)), "broad|on": cell((0.001, 0.001))}
    found = part_d_config(grid)
    assert found["choice"] == "chat|on" and found["tied"] == ["chat|on"] and "broad|on" not in found["candidates"]
    assert found["candidates"]["none|on"]["flip_spread"] == pytest.approx(0.002)
    # none + aug within 0.5 points of the lowest: the tie goes to none.
    grid["none|on"] = cell((0.033, 0.035))
    found = part_d_config(grid)
    assert found["lowest"] == "chat|on" and found["tied"] == ["chat|on", "none|on"] and found["choice"] == "none|on"
    # a seed spread wider than 0.5 points widens the tie.
    grid["none|off"] = cell((0.020, 0.060))
    assert part_d_config(grid)["choice"] == "none|on"
    grid["none|on"] = cell((0.033, 0.035), contra=4.0)
    found = part_d_config(grid)
    assert not found["candidates"]["none|on"]["passes"] and found["choice"] == "chat|on"
    assert part_d_config({name: cell((0.03, 0.03), rho=0.85) for name in grid})["choice"] == "chat|on"
    assert "rule 4" in part_d_config({name: cell((0.03, 0.03), rho=0.85) for name in grid})["reason"]


def test_student_predict_reloads_the_checkpoint_and_predicts_the_negation_set(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    import json

    from robust_likelihood.multiwoz.dec_student import student_predict
    from robust_likelihood.multiwoz.wk_student import RUNS, SETTINGS, build_student, encode, evaluation_rows, predict
    from robust_likelihood.storage import read_jsonl, repo_root, write_jsonl
    from test_multiwoz_sim_score import DERIVED, TinyTokenizer

    config = transformers.Qwen3Config(vocab_size=48, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                      num_attention_heads=2, num_key_value_heads=1, head_dim=8)

    def backbone():
        torch.manual_seed(0)
        return transformers.Qwen3Model(config).eval()

    tokenizer, settings = TinyTokenizer(), dict(SETTINGS)
    student, _ = build_student(backbone(), 16, "mlp", 1, settings)
    torch.manual_seed(1)
    with torch.no_grad():
        for name, parameter in student.named_parameters():
            if parameter.requires_grad:
                parameter.add_(0.1 * torch.randn_like(parameter))
    state = {name: tensor.clone() for name, tensor in student.state_dict().items()
             if name.startswith("head.") or name.endswith((".A", ".B"))}
    human = [row for row in evaluation_rows(repo_root(), DERIVED) if row["set"] == "human"][:6]
    for row in human:
        row["ids"] = encode(tokenizer, row["h"], row["x"], settings["max_tokens"])
    found, _ = predict(student, human, 2, torch.device("cpu"))
    run = tmp_path / "run"
    write_jsonl(run / "predictions.jsonl", [{"set": "human", "item_id": row["item_id"], "hyp_key": row["hyp_key"],
                                             "output": value} for row, value in zip(human, found)])
    torch.save(state, run / "checkpoint.pt")
    (run / "manifest.json").write_text(json.dumps({"run": "R-mlp", "settings": settings, "scheme": {"edges": [0.0]},
                                                   "backbone": {"id": "tiny", "revision": "x"}}))
    report = student_predict(repo_root(), run, device="cpu", check_pairs=6, backbone=backbone(), tokenizer=tokenizer)
    assert report["checked_pairs"] == 6 and report["max_abs_gap"] < 1e-5
    rows = read_jsonl(run / "predictions_neg.jsonl")
    assert len(rows) == report["negation_predicted"] == 6584 and all(row["set"] == "negation" for row in rows)
    assert {"unit_id", "variant", "hyp", "output"} <= set(rows[0])


def test_dec_report_joins_the_parts_and_scores_part_d(tmp_path):
    import shutil

    pytest.importorskip("matplotlib")
    from robust_likelihood.multiwoz.dec_grid import cells
    from robust_likelihood.multiwoz.dec_report import config_of, run_dec_report, run_role
    from robust_likelihood.storage import read_json, repo_root, write_json

    out = tmp_path / "docs" / "week_dec15_results"
    out.mkdir(parents=True)
    for name in ("metrics_a1.json", "metrics_a2.json", "metrics_b.json", "metrics_c1.json"):
        source = repo_root() / "docs" / "week_dec15_results" / name
        if not source.exists():
            pytest.skip(f"{name} not in the results folder")
        shutil.copy(source, out / name)

    def block(ref, aug, seed, typo1, rho):
        scores = {"all": {"size_kept": {"named": 1.1}, "contra_log_bf": 6.0, "mean_log_p_goal": {"mean": -1.3}},
                  "robustness": {"kinds": {"para1": {"argmax_flip": {"mean": 0.02}}},
                                 "posterior_hrewrite": {"argmax_flip_rate": {"mean": 0.07}}},
                  "part_a": {kind: {"argmax_flip": {"mean": typo1 if kind == "typo1" else 0.03}}
                             for kind in ("typo1", "typo2", "fill2")}}
        negation = read_json(out / "metrics_b.json")["negation"]["student R-mlp"]
        return {"setup": {"ref": ref, "augmentation": {"aug": aug}, "seed": seed}, "agreement": {"all": {"spearman": rho}},
                "forms": {"cont": scores}, "negation": {"cont": negation}}

    students = {}
    for ref in ("none", "broad", "chat"):
        for aug in ("off", "on"):
            for seed in (20261124, 20261216):
                key = "R-mlp" if (ref, aug, seed) == ("broad", "off", 20261124) else f"R-mlp {ref}-aug{aug}-{seed}"
                students[key] = block(ref, aug, seed, 0.05 + (0.003 if seed == 20261216 else 0.0), 0.94)
    # Both configurations (STOP 3, 21 Dec); chat's LODO-r reaches 0.6 and its LODO-v transfers (0.52).
    base, chat = "R-mlp none-augon-20261124", "R-mlp chat-augon-20261124"
    roles = {"": ("restaurant-only", 0.94), "-restaurant+mdkg+vh": ("ALL", 0.935), "-mdkg+vh": ("LODO-r", 0.42),
             "-restaurant+vh": ("LODO-m", 0.93), "-restaurant+mdkg": ("LODO-v", 0.93)}
    for suffix, (role, rho) in roles.items():
        if suffix:
            students[base + suffix] = block("none", "on", 20261124, 0.05, rho)
            students[chat + suffix] = block("chat", "on", 20261124, 0.05, 0.6 if role == "LODO-r" else rho)
    write_json(out / "metrics_c3.json", {"students": students})
    write_json(out / "metrics_c.json", {"cells": cells({"students": {key: value for key, value in students.items()
                                                                       if key.count("-") <= 2}}),
                                        "missing_cells": [], "predictions": [], "part_d_config": {"choice": "none|on"}})

    def clips(p_mdkg, p_vh, flip):
        mean = lambda value: {"mean": value, "ci95": [value - 0.1, value + 0.1]}
        return {domain: {"p_true": {"clips": mean(p), "language_only": mean(p - 0.2)},
                         "goal_correlation": {"r": 0.82} if domain == "mdkg" else None,
                         "robustness": {kind: {"argmax_flip": {"rate": flip}} for kind in ("para1", "typo1", "fill1")}}
                for domain, p in (("mdkg", p_mdkg), ("vh", p_vh))}

    runs = {}
    for config, vh in ((base, 0.48), (chat, 0.52)):  # none first: the report puts Part D's chat + aug on first
        for suffix, (role, _) in roles.items():
            oracle = clips(0.65, 0.62, 0.05)
            transferred = clips(0.58, vh, 0.05) if role in ("LODO-m", "LODO-v", "restaurant-only") else None
            runs[config + suffix] = {"run_dir": "x", "sigma": {},
                                     "variants": {"oracle": oracle, **({"transferred": transferred} if transferred else {})}}
    write_json(out / "metrics_d3.json", {"validation": {}, "runs": runs})
    phase = tmp_path / "docs" / "clips_results"
    phase.mkdir(parents=True)
    write_json(phase / "metrics_phase3.json", {"models": {model: {
        domain: {method: {"p_true": {"mean": value, "ci95": [value - 0.1, value + 0.1]},
                          **({"goal_correlation": {"r": 0.83}} if domain == "mdkg" else {})}
                 for method, value in (("clips", 0.66 if domain == "mdkg" else 0.63), ("language_only", 0.47))}
        for domain in ("mdkg", "vh")} for model in ("qwen3_8b", "qwen3_0p6b")}})
    write_json(phase / "metrics_phase4.json", {"models": {"qwen3_8b": {
        domain: {kind: {"argmax_flip": {"rate": 0.06}} for kind in ("para1", "typo1", "fill1")}
        for domain in ("mdkg", "vh")}}})

    assert [run_role(base + suffix) for suffix in roles] == [role for role, _ in roles.values()]
    assert {config_of(base + suffix) for suffix in roles} == {base}
    result = run_dec_report(tmp_path, out)
    verdicts = [(row["id"], row["pass"]) for row in result["part_d_predictions"]]
    # chat + aug on (Part D's, listed first) passes all five. none + aug on: P-D3 fails (LODO-v's transferred VH
    # P(g_true) is 0.48 < 0.50) and P-D4 fails (LODO-r's Spearman is 0.42).
    assert verdicts == [(f"P-D{n} (chat, aug on)", True) for n in range(1, 6)] \
        + [(f"P-D{n} (none, aug on)", n not in (3, 4)) for n in range(1, 6)]
    for stem in ("fig1_bin_width", "fig2_outliers", "fig3_negation", "fig4_grid", "fig5_clips"):
        assert all((out / f"{stem}.{suffix}").exists() for suffix in ("png", "pdf", "csv"))
    summary = (out / "summary.md").read_text(encoding="utf-8")
    for needle in ("## Part A", "## Part B", "## Part C", "## Part D", "| P-D3 (none, aug on) |", "| P-B4 |",
                   "LODO-m (chat, aug on)"):
        assert needle in summary
