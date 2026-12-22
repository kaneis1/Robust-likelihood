"""Week of 15 Dec, Part F (docs/week_dec15_plan_addendum_all.md): the "all" hypothesis as the reference."""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest


def test_all_text_names_every_food_alphabetically_with_or_before_the_last():
    from robust_likelihood.multiwoz.dec_all import all_text
    from robust_likelihood.storage import read_json, repo_root

    assert all_text(["thai", "british", "afghan"]) == (
        "The user wants to find a restaurant. The restaurant could serve any of these foods: afghan, british, or thai. "
        "It could be in the centre, north, south, east or west of town, and it could be cheap, moderately priced or "
        "expensive.")
    with pytest.raises(ValueError):
        all_text([])
    found = read_json(repo_root() / "data" / "multiwoz" / "derived" / "ref_all.json")
    assert found["foods"] == sorted(found["foods"]) and found["pool_size"] == len(found["foods"]) == 91
    assert found["text"] == all_text(found["foods"]) and found["characters"] == len(found["text"])
    assert found["text"].count(", or ") == 1 and f", or {found['foods'][-1]}." in found["text"]


def test_refs_all_scores_only_all_in_its_own_batches(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    import json

    from robust_likelihood.multiwoz import dec_all
    from robust_likelihood.multiwoz import sim_score as module
    from robust_likelihood.multiwoz.dec_negation import UNITS_FILE
    from robust_likelihood.storage import read_jsonl, repo_root, write_jsonl
    from test_multiwoz_sim_score import DERIVED, TinyTokenizer

    config = module.load_sim_config(repo_root())
    config["week_dec15"]["refscore_models"] = ["osim_mid"]
    monkeypatch.setattr(module, "load_sim_config", lambda root: config)
    monkeypatch.setattr(dec_all, "load_all_text", lambda derived: "The user wants any restaurant at all.")
    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=48, n_positions=1024, n_embd=16, n_layer=1, n_head=2)).eval()
    item = "SNG01165"
    probe = [row for row in read_jsonl(DERIVED / "probe.jsonl") if row["set"] == "clean" and row["item_id"] == item]
    texts = sorted({row["text"] for row in probe})
    phase2 = tmp_path / "phase2"
    write_jsonl(phase2 / "lm_samples.jsonl", [{"text": text, "sample": index, "S": 3.0, "reply": f"cheap {index}"}
                                              for text in texts for index in range(2)])
    summary = module.sim_score(repo_root(), "osim_mid", "S", parts=["refscore", "negscore"], items={item},
                               results_root=tmp_path, tokenizer=TinyTokenizer(), model=model, device="cpu",
                               samples_dir=phase2, refs=["all"])
    run = Path(summary["run_dir"])
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["references"] == {"all": "The user wants any restaurant at all."}
    assert manifest["reference_tokens"] == {"all": len("The user wants any restaurant at all.")}
    rows = read_jsonl(run / "refscore.jsonl")
    assert {row["ref"] for row in rows} == {"all"}
    groups = [row for row in rows if row["source"] in ("uperturb", "urewrite")]
    assert groups and all(row["batch"] == 2 for row in groups)  # the unit and its original under all only
    neg = read_jsonl(run / "negscore.jsonl")
    mine = [unit for unit in read_jsonl(DERIVED / UNITS_FILE) if unit["item_id"] == item]
    assert len(neg) == sum(4 * (len(unit["hypotheses"]) + 1) for unit in mine)
    assert {row["hyp"] for row in neg if row["hyp"].startswith("ref:")} == {"ref:all"}
    with pytest.raises(ValueError):
        dec_all.select_references({"chat": "x"}, ["nope"], DERIVED)


def _sim_dec(path: Path, refs: dict, parts=("refscore", "negscore"), finished=True, items=None):
    from robust_likelihood.storage import write_json

    manifest = {"kind": "sim-dec", "model_key": "qwen3_base", "format": "F", "parts": list(parts),
                "references": refs, "items": items}
    if finished:
        manifest["finished_at"] = "2026-12-22T00:00:00Z"
    write_json(path / "manifest.json", manifest)
    return path


def test_ref_all_routes_like_chat_from_the_run_that_scored_it(tmp_path):
    from robust_likelihood.multiwoz.dec_refs import dec_ref_runs
    from robust_likelihood.multiwoz.dec_student import REFS, ref_scores
    from robust_likelihood.storage import write_jsonl

    b = _sim_dec(tmp_path / "20261216T051402Z-simdec-qwen3_base-F", {"broad": "b", "chat": "c", "help": "h"})
    f = _sim_dec(tmp_path / "20261222T010000Z-simdec-qwen3_base-F", {"all": "a"})
    _sim_dec(tmp_path / "20261222T020000Z-simdec-qwen3_base-F-smoke", {"all": "a"})
    _sim_dec(tmp_path / "20261222T030000Z-simdec-qwen3_base-F", {"all": "a"}, finished=False)
    _sim_dec(tmp_path / "20261222T040000Z-simdec-qwen3_base-F", {"all": "a"}, items=["SNG01165"])
    found = dec_ref_runs(sorted(tmp_path.iterdir()))["qwen3_base|F"]
    assert found["refscore"] == {"chat": b, "help": b, "all": f}  # broad is Phase 2's own, never refscore's
    assert found["negscore"] == {"broad": b, "chat": b, "help": b, "all": f}
    rows = [{"source": "sample", "text": "t", "sample": 0, "S": 5.0}, {"source": "human", "item_id": "i", "S": 7.0}]
    write_jsonl(f / "refscore.jsonl", [dict(row, ref=ref) for ref in ("chat", "all") for row in rows])
    assert "all" in REFS and ref_scores(f, "all") == ref_scores(f, "chat") == ({("t", 0): 5.0}, {"i": 7.0})
    with pytest.raises(ValueError):
        ref_scores(None, "all")


def test_all_refuses_a_clips_domain():
    from robust_likelihood.multiwoz.wk_student import student_train

    with pytest.raises(ValueError, match="all has no CLIPS counterpart"):
        student_train(Path("."), "R-mlp", scheme_choice="cent1B:6bins", phase2=Path("x"), xscore_dir=Path("x"),
                      ref="all", domains=["restaurant", "mdkg"], clips_samples=Path("x"), clips_xscore=Path("x"))


def test_a_reference_that_ignores_h_leaves_the_continuous_posterior_unchanged():
    """P-F1 on a small fixture: broad and all shift every hypothesis of an utterance alike."""
    from robust_likelihood.multiwoz.dec_binning import binned, scheme
    from robust_likelihood.multiwoz.dec_refs import reference_stats, t_values

    rng = random.Random(0)
    samples = {f"h{j}": [{"S": rng.gauss(10, 3), "ref": {"broad": rng.gauss(12, 3), "all": rng.gauss(30, 5)}}
                         for _ in range(20)] for j in range(4)}
    cells = []
    for item in range(6):
        broad, every = rng.gauss(12, 3), rng.gauss(30, 5)
        cells += [{"key": (f"i{item}", f"h{j}", "original", "original"), "S": rng.gauss(10, 3),
                   "ref": {"none": 0.0, "broad": broad, "all": every}} for j in range(4)]
    logs, bins = {}, {}
    for ref in ("broad", "all"):
        stats = reference_stats(samples, ref)
        t_of = t_values(cells, ref, stats)
        scores, _ = binned(t_of, stats["H"], stats["sigma"], None)
        _, bins[ref] = binned(t_of, stats["H"], stats["sigma"], scheme(1.0))
        for item in range(6):
            values = [scores[(f"i{item}", f"h{j}", "original", "original")] for j in range(4)]
            top = max(values)
            total = math.log(sum(math.exp(value - top) for value in values)) + top
            logs[(ref, item)] = [value - total for value in values]
    assert max(abs(a - b) for item in range(6) for a, b in zip(logs[("broad", item)], logs[("all", item)])) < 1e-9
    assert bins["broad"] != bins["all"]  # the binned scores do depend on the reference: what F3 measures


def test_s_avg_ranks_and_agreement():
    from robust_likelihood.multiwoz.dec_all import agreement, ranks, s_avg

    assert s_avg([5.0]) == pytest.approx(5.0)
    assert s_avg([1.0, 1.0 + math.log(3)]) == pytest.approx(-math.log((math.exp(-1) + math.exp(-1 - math.log(3))) / 2))
    assert s_avg([1000.0, 1001.0]) == pytest.approx(1000.0 - math.log((1 + math.exp(-1)) / 2))  # no underflow
    assert ranks([3.0, 1.0, 3.0, 2.0]) == [3.5, 1.0, 3.5, 2.0]
    found = agreement([(1.0, 2.0), (2.0, 4.0), (3.0, 7.0), (4.0, 7.5)])
    assert found["spearman"] == pytest.approx(1.0) and found["mean_diff"] == pytest.approx(-2.625)
    assert agreement([(1.0, 2.0)])["spearman"] is None


def test_grid_reads_several_metrics_files_and_leaves_part_d_runs_out(tmp_path):
    from robust_likelihood.multiwoz.dec_grid import multi_domain, run_dec_grid
    from robust_likelihood.storage import read_json, write_json

    assert multi_domain("R-mlp chat-augon-20261124-restaurant+mdkg+vh") and multi_domain("R-mlp none-augon-20261124-mdkg+vh")
    assert not multi_domain("R-mlp chat-augon-20261124") and not multi_domain("R-mlp")

    def block(ref, aug, seed):
        return {"setup": {"ref": ref, "augmentation": {"aug": aug}, "seed": seed}, "agreement": {"all": {"spearman": 0.9}},
                "forms": {"cont": {"all": {"size_kept": {"named": 1.3}, "contra_log_bf": 6.0}}}}

    write_json(tmp_path / "c3.json", {"students": {f"R-mlp {ref}-aug{aug}-{seed}": block(ref, aug, seed)
                                                   for ref in ("none", "broad", "chat") for aug in ("off", "on")
                                                   for seed in (20261124, 20261216)}
                                      | {"R-mlp chat-augon-20261124-restaurant+mdkg+vh": block("chat", "on", 20261124)}})
    write_json(tmp_path / "f4.json", {"students": {f"R-mlp all-aug{aug}-{seed}": block("all", aug, seed)
                                                   for aug in ("off", "on") for seed in (20261124, 20261216)}})
    run_dec_grid(tmp_path, metrics=[tmp_path / "c3.json", tmp_path / "f4.json"], out=tmp_path)
    grid = read_json(tmp_path / "metrics_c.json")
    assert grid["missing_cells"] == [] and grid["cells"]["chat|on"]["runs"]["20261124"] == "R-mlp chat-augon-20261124"
    assert grid["cells"]["all|on"]["runs"] == {"20261124": "R-mlp all-augon-20261124", "20261216": "R-mlp all-augon-20261216"}
    with pytest.raises(ValueError):
        run_dec_grid(tmp_path, metrics=[tmp_path / "c3.json", tmp_path / "c3.json"], out=tmp_path)


def test_part_f_predictions_and_the_decision():
    from robust_likelihood.multiwoz.dec_all import decision, part_f_predictions

    def cell(flip, spread, kept=1.25, contra=5.8):
        metrics = {f"flip:{kind}": flip for kind in ("para1", "typo1", "typo2", "fill2", "hypothesis rewording")}
        metrics |= {"negation_respected": 0.25, "size_kept_named": kept, "contra_log_bf": contra}
        return {"mean": metrics, "spread": {key: spread for key in metrics}}

    f3 = {"references": {"continuous_posteriors_vs_broad": {"all": {"max_abs_delta_log_p": 3e-14}}}}
    teacher = {"all": {"var_ratio": 0.08, "bin_change:typo1": 0.12}, "broad": {"var_ratio": 0.0907, "bin_change:typo1": 0.105}}
    f2 = {"human": {"all": {"spearman": 0.95}, "broad": {"spearman": 0.9}, "chat": {"spearman": 0.5}}}
    grid = {"broad|off": cell(0.03, 0.01), "broad|on": cell(0.02, 0.004), "all|off": cell(0.035, 0.002),
            "all|on": cell(0.02, 0.003)}
    verdicts = {row["id"]: row["pass"] for row in part_f_predictions(f3, teacher, f2, grid)}
    assert verdicts == {"P-F1": True, "P-F2": True, "P-F3": True, "P-F4": True, "P-F5": True}
    assert decision(part_f_predictions(f3, teacher, f2, grid))["all_replaces_broad"]
    grid["all|on"] = cell(0.01, 0.003)  # 1 point below broad's, past the 0.5-point floor: no match, even in all's favour
    rows = part_f_predictions(f3, teacher, f2, grid)
    assert {row["id"]: row["pass"] for row in rows}["P-F5"] is False and not decision(rows)["all_replaces_broad"]
    teacher["all"]["bin_change:typo1"] = 0.13  # 2.5 points above broad
    assert {row["id"]: row["pass"] for row in part_f_predictions(f3, teacher, f2, grid)}["P-F4"] is False
