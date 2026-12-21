"""Week of 15 Dec Part D (docs/week_dec15_plan.md section 5): CLIPS as the student's domains 2 and 3."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import pytest

from robust_likelihood.storage import read_jsonl, repo_root, write_jsonl

REPLAYS = repo_root() / "results" / "clips" / "qwen3_8b"
needs_replays = pytest.mark.skipif(not REPLAYS.exists() or not (repo_root() / "results" / "clips" / "qwen3_0p6b").exists(),
                                   reason="the CLIPS replays (results/clips) are not here")


def test_commands_and_the_cross_plan_follow_appendix_a():
    from robust_likelihood.clips.dec_domains import EMPTY, appendix_counts, command_of, commands, cross_plan

    rows = commands(repo_root())
    counts = appendix_counts(rows)
    assert counts["mdkg"]["commands"] == 48 and counts["vh"]["commands"] == 223
    assert counts["mdkg"]["commands_per_problem"]["mean"] == pytest.approx(10.0)
    assert counts["mdkg"]["commands_per_problem"]["max"] == 21
    assert counts["vh"]["commands_per_problem"]["mean"] == pytest.approx(57.12)
    assert counts["vh"]["commands_per_problem"]["max"] == 92
    assert sum(row["command"] == EMPTY for row in rows) == 2
    assert command_of("Input: (a)\nOutput: x\nInput: (pickup you key1)\nOutput:") == "(pickup you key1)"
    plan = cross_plan(rows)
    assert plan == cross_plan(list(reversed(rows)))
    plans = {(row["domain"], row["prompt_id"]): set(row["plans"]) for row in rows}
    for key, others in plan.items():
        assert len(others) <= 15 and key[1] not in others
        assert all(plans[key] & plans[(key[0], other)] for other in others)
    assert sum(32 * len(others) for others in plan.values()) <= 130_000


def test_hsample_and_xscore_on_a_tiny_model(tmp_path: Path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from robust_likelihood.clips.dec_domains import cross_plan, commands, run_hsample, run_xscore
    from test_multiwoz_sim_score import TinyTokenizer

    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=48, n_positions=4096, n_embd=16, n_layer=1, n_head=2)).eval()
    tokenizer = TinyTokenizer()
    summary = run_hsample(repo_root(), "qwen3_8b", out_root=tmp_path, limit=2, count=4, tokenizer=tokenizer,
                          model=model, device="cpu", stop_strings=False, batch_size=4)
    run = Path(summary["run_dir"])
    assert run.name.endswith("-hsample-qwen3_8b-smoke") and summary["sampling_is_exact"]
    samples = read_jsonl(run / "samples.jsonl")
    assert len(samples) == 2 * 2 * 4
    assert {row["command"] for row in samples if row["prompt_id"] == "01ba4719c80b6fe9"} == {"(none)"}
    for row in samples:
        assert (row["S"] is not None) <= row["ended"] and (row["S"] is None) == (row["S_null"] is None)
        assert "\n" not in row["output"]
    empty = [row for row in samples if row["prompt_id"] == "01ba4719c80b6fe9" and row["S"] is not None]
    assert all(row["S"] == pytest.approx(row["S_null"]) for row in empty)
    again = run_hsample(repo_root(), "qwen3_8b", out_root=tmp_path / "again", limit=2, count=4, tokenizer=tokenizer,
                        model=model, device="cpu", stop_strings=False, batch_size=4)
    assert [row["output"] for row in read_jsonl(Path(again["run_dir"]) / "samples.jsonl")] == \
        [row["output"] for row in samples]

    found = run_xscore(repo_root(), run, out_root=tmp_path, tokenizer=tokenizer, model=model, device="cpu",
                       batch_size=8)
    cross = read_jsonl(Path(found["run_dir"]) / "xscore.jsonl")
    plan = cross_plan(commands(repo_root()))
    usable = [row for row in samples if row["S"] is not None and row["output"].strip()]
    assert len(cross) == sum(len(plan[(row["domain"], row["prompt_id"])]) for row in usable)
    assert all(item["prompt_id"] in plan[(item["domain"], item["prompt_from"])] for item in cross)


def test_hsample_checks_sampling_before_it_sets_the_stop_string(tmp_path: Path, monkeypatch):
    # The real sampling check on a model whose own config carries a stop string fails in generate (no tokenizer):
    # the cluster smoke 1343928 stopped there. The draws themselves need a tokenizer with a vocabulary, so they
    # are replaced here; the check and the scoring are real.
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from robust_likelihood.clips import dec_domains
    from test_multiwoz_sim_score import TinyTokenizer

    seen = []

    def fake_draw(model, tokenizer, prompt, count, config, seed):
        seen.append((list(model.generation_config.stop_strings or []), list(config.stop_strings or [])))
        return [{"output": " a b", "ended": True} for _ in range(count)]

    monkeypatch.setattr(dec_domains, "draw", fake_draw)
    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=48, n_positions=4096, n_embd=16, n_layer=1, n_head=2)).eval()
    summary = dec_domains.run_hsample(repo_root(), "qwen3_8b", out_root=tmp_path, limit=1, count=2,
                                      tokenizer=TinyTokenizer(), model=model, device="cpu", batch_size=4)
    assert summary["sampling_is_exact"] and seen and all(pair == (["\n"], ["\n"]) for pair in seen)


def test_domain_statistics_and_pairs():
    from robust_likelihood.clips.dec_domains import clips_pairs, domain_scheme, domain_stats

    samples = []
    for domain, base in (("mdkg", 10.0), ("vh", 30.0)):
        for command, shift in (("a", 0.0), ("b", 4.0)):
            for sample in range(8):
                samples.append({"domain": domain, "prompt_id": f"{domain}-{command}", "command": f"({command})",
                                "sample": sample, "output": f" say {sample}", "ended": True,
                                "S": base + shift + sample, "S_null": base + 2.0 * sample})
    samples.append({"domain": "vh", "prompt_id": "vh-a", "command": "(a)", "sample": 8, "output": " ", "ended": True,
                    "S": 1.0, "S_null": 1.0})
    stats = domain_stats(samples)
    values = [base + shift + sample for base in (10.0,) for shift in (0.0, 4.0) for sample in range(8)]
    mean = sum(values) / len(values)
    assert stats["mdkg"]["none"]["H"] == pytest.approx(mean)
    within = statistics.variance(range(8))  # typv0.moments: each command's sample variance, then pooled
    assert stats["mdkg"]["none"]["sigma"] == pytest.approx(math.sqrt(within + 2.0 ** 2))
    assert stats["mdkg"]["chat"]["H"] == pytest.approx(2.0 - 3.5)  # mean of shift - sample
    assert stats["vh"]["none"]["samples"] == 16  # the empty output is left out
    schemes = {domain: domain_scheme(stats[domain]["chat"], [0.0], []) for domain in stats}
    cross = [{"domain": "mdkg", "prompt_from": "mdkg-a", "sample": 0, "prompt_id": "mdkg-b", "S": 50.0},
             {"domain": "mdkg", "prompt_from": "mdkg-a", "sample": 99, "prompt_id": "mdkg-b", "S": 50.0},
             {"domain": "vh", "prompt_from": "vh-a", "sample": 1, "prompt_id": "vh-b", "S": None}]
    pairs, counts = clips_pairs(samples, cross, schemes, "chat", ["mdkg", "vh"])
    assert counts["xscore_without_sample"] == 1 and counts["xscore_over_max_tokens"] == 1
    crossed = [pair for pair in pairs if pair["kind"] == "cross"]
    assert len(crossed) == 1 and crossed[0]["h"] == "(b)" and crossed[0]["x"] == "say 0"
    assert crossed[0]["T"] == pytest.approx((50.0 - 10.0 - schemes["mdkg"]["H"]) / schemes["mdkg"]["sigma"])
    assert sum(pair["kind"] == "matched" for pair in pairs) == 32
    assert {pair["split"] for pair in pairs} <= {"train", "val"}
    only, _ = clips_pairs(samples, cross, schemes, "chat", ["vh"])
    assert {pair["domain"] for pair in only} == {"vh"}


def test_student_train_refuses_domains_it_cannot_train():
    from robust_likelihood.multiwoz.wk_student import student_train

    common = {"scheme_choice": "cent1B:6bins", "phase2": Path("p"), "xscore_dir": Path("x")}
    with pytest.raises(ValueError):
        student_train(repo_root(), "R-mlp", domains=["restaurant", "hotel"], **common)
    with pytest.raises(ValueError):
        student_train(repo_root(), "R-mlp", domains=["mdkg"], ref="chat", **common)
    with pytest.raises(ValueError):
        student_train(repo_root(), "R-mlp", domains=["mdkg"], ref="broad", clips_samples=Path("s"),
                      clips_xscore=Path("x"), **common)


PHASE2 = repo_root() / "results" / "multiwoz" / "20261113T171734Z-sim-qwen3_base-F"


@pytest.mark.skipif(not PHASE2.exists(), reason="qwen3_base's Phase 2 run is not here")
def test_student_train_end_to_end_with_augmentation_and_a_clips_domain(tmp_path: Path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from robust_likelihood.multiwoz.wk_student import student_train
    from robust_likelihood.storage import read_json
    from test_multiwoz_sim_score import TinyTokenizer

    clips = tmp_path / "clips"
    samples = [{"domain": "mdkg", "prompt_id": f"p{command}", "command": f"(pickup you key{command})", "sample": sample,
                "output": f" Get key {command} now {sample}", "ended": True, "S": 20.0 + command + sample,
                "S_null": 25.0 + sample} for command in range(3) for sample in range(20)]
    write_jsonl(clips / "hs" / "samples.jsonl", samples)
    write_jsonl(clips / "xs" / "xscore.jsonl", [{"domain": "mdkg", "prompt_from": "p0", "sample": sample,
                                                 "prompt_id": "p1", "S": 40.0} for sample in range(10)])
    write_jsonl(tmp_path / "xscore" / "xscore.jsonl", [])
    config = transformers.Qwen3Config(vocab_size=48, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                      num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    torch.manual_seed(0)
    summary = student_train(repo_root(), "R-mlp", scheme_choice="cent1B:6bins", phase2=PHASE2,
                            xscore_dir=tmp_path / "xscore", results_root=tmp_path / "runs", device="cpu",
                            backbone=transformers.Qwen3Model(config).eval(), tokenizer=TinyTokenizer(), limit=48,
                            settings={"eval_every": 2, "batch_size": 16, "epochs": 1}, ref="none", aug="on",
                            seed=20261216, domains=["restaurant", "mdkg"], clips_samples=clips / "hs",
                            clips_xscore=clips / "xs")
    run = Path(summary["run_dir"])
    assert run.name.endswith("-student-R-mlp-none-augon-20261216-restaurant+mdkg-smoke")
    manifest = read_json(run / "manifest.json")
    assert manifest["domains"] == ["restaurant", "mdkg"] and manifest["ref"] == "none"
    assert manifest["clips"]["counts"]["mdkg_cross_train"] + manifest["clips"]["counts"]["mdkg_cross_val"] == 10
    assert set(manifest["clips"]["schemes"]) == {"mdkg"} and manifest["scheme"]["ref"] == "none"
    assert all("val_loss_aug" in row for row in manifest["curve"])
    assert (run / "checkpoint.pt").exists() and manifest["finished_at"]
    assert len(read_jsonl(run / "predictions_neg.jsonl")) == 6584


def test_student_score_on_a_tiny_student(tmp_path: Path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from robust_likelihood.clips.dec_student import student_score
    from robust_likelihood.multiwoz.wk_student import SETTINGS, build_student
    from test_multiwoz_sim_score import TinyTokenizer

    derived = repo_root() / "data" / "clips" / "derived"
    small = tmp_path / "derived"
    pairs = read_jsonl(derived / "pairs.jsonl")
    keep = [row for row in pairs if row["role"] == "mdkg_pragmatic"][:5] + \
        [row for row in pairs if row["role"] == "vh_pragmatic"][:5] + [row for row in pairs if "literal" in row["role"]][:3]
    write_jsonl(small / "pairs.jsonl", keep)
    write_jsonl(small / "prompts.jsonl", read_jsonl(derived / "prompts.jsonl"))
    write_jsonl(small / "batches.jsonl", read_jsonl(derived / "batches.jsonl")[:4])
    config = transformers.Qwen3Config(vocab_size=48, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                      num_attention_heads=2, num_key_value_heads=1, head_dim=8)

    def backbone():
        torch.manual_seed(0)
        return transformers.Qwen3Model(config).eval()

    settings = dict(SETTINGS)
    student, _ = build_student(backbone(), 16, "mlp", 1, settings)
    run = tmp_path / "run"
    run.mkdir()
    torch.save({name: tensor for name, tensor in student.state_dict().items()
                if name.startswith("head.") or name.endswith((".A", ".B"))}, run / "checkpoint.pt")
    (run / "manifest.json").write_text(json.dumps({"run": "R-mlp", "settings": settings, "scheme": {"edges": [0.0]},
                                                   "backbone": {"id": "tiny", "revision": "x"}}))
    report = student_score(repo_root(), run, device="cpu", derived=small, backbone=backbone(), tokenizer=TinyTokenizer())
    keys = read_jsonl(run / "clips_keys.jsonl")
    assert report["keys"] == len(keys) == 10 and {row["domain"] for row in keys} == {"mdkg", "vh"}
    assert all(isinstance(row["T_hat"], float) for row in keys)
    batches = read_jsonl(run / "clips_batches.jsonl")
    assert len(batches) == 4 and all(len(row["T_hat"]) == len(row["outputs"]) for row in batches)


@needs_replays
def test_the_swap_reproduces_the_replays_and_a_student_that_is_the_8b_model(tmp_path: Path):
    from robust_likelihood.clips.dec_student import BATCHES_FILE, KEYS_FILE, KINDS, run_student_swap
    from robust_likelihood.storage import read_json

    derived = repo_root() / "data" / "clips" / "derived"
    table = {(row["prompt_id"], row["output"]): row["score"] for row in read_jsonl(derived / "scores" / "qwen3_8b.jsonl")}
    stats = {"mdkg": {"chat": {"H": 1.5, "sigma": 2.0}}, "vh": {"chat": {"H": -3.0, "sigma": 0.5}}}
    from robust_likelihood.clips.dec_student import key_rows

    run = tmp_path / "run"
    keys = []
    for row in key_rows(repo_root()):
        found = stats[row["domain"]]["chat"]
        keys.append({"domain": row["domain"], "prompt_id": row["prompt_id"], "output": row["output"],
                     "T_hat": (-table[(row["prompt_id"], row["output"])] - found["H"]) / found["sigma"]})
    write_jsonl(run / KEYS_FILE, keys)
    batches = []
    for row in read_jsonl(derived / "scores_perturbed" / "qwen3_8b.jsonl"):
        domain = row["utterance"].split(":")[0]
        found = stats[domain]["chat"]
        batches.append({"utterance": row["utterance"], "domain": domain, "prompt_id": row["prompt_id"],
                        "outputs": row["outputs"],
                        "T_hat": [None if score is None else (-score - found["H"]) / found["sigma"]
                                  for score in row["scores"]]})
    for row in batches:
        row["T_hat"] = [0.0 if value is None else value for value in row["T_hat"]]
    write_jsonl(run / BATCHES_FILE, batches)
    (run / "manifest.json").write_text(json.dumps({
        "run": "R-mlp", "label": "R-mlp the-8b", "ref": "chat", "scheme": {"sigma": 1.0},
        "domains": ["restaurant", "mdkg", "vh"], "clips": {"stats": stats, "samples": "none"}}))
    result = run_student_swap(repo_root(), [run], tmp_path / "out")
    assert all(block["pass"] for block in result["validation"].values())
    oracle = result["runs"]["R-mlp the-8b"]["variants"]["oracle"]
    assert "transferred" not in result["runs"]["R-mlp the-8b"]["variants"]
    phase3 = read_json(repo_root() / "docs" / "clips_results" / "metrics_phase3.json")
    phase4 = read_json(repo_root() / "docs" / "clips_results" / "metrics_phase4.json")
    for domain in ("mdkg", "vh"):
        assert oracle[domain]["problems"] == oracle[domain]["of"]
        mine = phase3["models"]["qwen3_8b"][domain]["clips"]["p_true"]["mean"]
        assert oracle[domain]["p_true"]["clips"]["mean"] == pytest.approx(mine, abs=1e-12)
        theirs = phase4["models"]["qwen3_8b"][domain]
        for kind in KINDS:
            if kind not in theirs or kind not in oracle[domain]["robustness"]:
                continue
            ours = oracle[domain]["robustness"][kind]
            assert ours["units"] == theirs[kind]["units"]
            assert ours["argmax_flip"]["rate"] == pytest.approx(theirs[kind]["argmax_flip"]["rate"], abs=1e-12)
            assert ours["abs_delta_p_true"]["median"] == pytest.approx(theirs[kind]["abs_delta_p_true"]["median"],
                                                                       abs=1e-9)


def test_clips_paraphrases_keep_the_protected_words_and_skip_the_test_units():
    from robust_likelihood.clips.dec_domains import paraphrase_check
    from robust_likelihood.multiwoz.dec_student import pair_variants

    check = paraphrase_check(frozenset({"red", "key", "me", "you", "two"}), {"Can you pass me the red key? Thanks!"})
    assert check("Pass me the red key.", "Hand me the red key.") is None
    assert check("Pass me the red key.", " Pass me the red key. ") == "same"
    assert check("Pass me the red key.", "Hand me the key.") == "protected"
    assert check("Pass me the red key.", "Could you hand me the red key?") == "protected"
    assert check("Pass me the red key.", " ") == "empty"
    assert check("Could you pass me the red key?", "Can you pass me the red key? Thanks!") == "test_unit"

    class Fixed:
        def of(self, x, text, sample):
            return {"typo1": "Can you pass me the red key? Thanks!", "fill2": "Hi. " + x}

    pairs = [{"text_from": "mdkg:p", "sample": 0, "x": "Can you pass me the red key?"}]
    assert pair_variants(pairs, Fixed()) == {"mdkg:p\x1f0": ["Can you pass me the red key? Thanks!",
                                                             "Hi. Can you pass me the red key?"]}
    assert pair_variants(pairs, Fixed(), {"Can you pass me the red key? Thanks!"}) == \
        {"mdkg:p\x1f0": ["Hi. Can you pass me the red key?"]}


def test_clips_aug_para_on_a_tiny_model(tmp_path: Path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from robust_likelihood.clips.dec_domains import run_clips_aug_para
    from robust_likelihood.storage import read_json
    from test_multiwoz_sim_score import TinyTokenizer

    samples = [{"domain": "vh", "prompt_id": f"p{n % 2}", "command": "(grab you plate1)", "sample": n,
                "output": f" Get me a plate {n}", "ended": True, "S": 10.0, "S_null": 12.0} for n in range(5)]
    samples.append({"domain": "vh", "prompt_id": "p0", "command": "(grab you plate1)", "sample": 9, "output": " x",
                    "ended": False, "S": None, "S_null": None})
    write_jsonl(tmp_path / "hs" / "samples.jsonl", samples)
    derived = repo_root() / "data" / "clips" / "derived" / "aug_para.jsonl"
    before = derived.read_bytes() if derived.exists() else None
    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=48, n_positions=1024, n_embd=16, n_layer=1, n_head=2)).eval()
    summary = run_clips_aug_para(repo_root(), tmp_path / "hs", limit=4, batch_size=2, model=model,
                                 tokenizer=TinyTokenizer(), protected=frozenset({"plate", "me"}),
                                 results_root=tmp_path / "runs")
    run = Path(summary["run_dir"])
    rows = read_jsonl(run / "paraphrases.jsonl")
    assert [(row["text"], row["sample"]) for row in rows] == [("vh:p0", 0), ("vh:p0", 2), ("vh:p0", 4), ("vh:p1", 1)]
    assert rows[0]["x"] == "Get me a plate 0" and summary["sampling_is_tempered"]
    manifest = read_json(run / "manifest.json")
    assert "clips-aug-para" in manifest["seed_rule"] and manifest["check"] == "clips.perturb protected words"
    assert (derived.read_bytes() if derived.exists() else None) == before  # a --limit run leaves it alone
